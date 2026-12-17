"""MARVEL-backed step evaluator and semantic-to-logit adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from kagami.core.common import softmax_policy_probs, validate_infoset_strs, validate_policy_eval_row, validate_temperature

from kagami.core.types import (
    PolicyActionProb,
    PolicyActionProbBatch,
    PolicyEval,
    PolicyModel,
    policy_action_prob_batch_from_rows,
    policy_action_prob_row_from_batch,
)
from marvel.device import autocast_context, is_tpu_device, resolve_device
from marvel.model import Agent
from marvel.model.tensordict import TensorDict
from marvel.policy_controls import (
    DouDiZhuActionAnalyzer,
    PolicyControlConfig,
    adjust_action_probs_batch,
    select_actions_batch,
)
from marvel.runtime.checkpoints import CheckpointManager, CheckpointStore
from marvel.runtime.rollout_conversion import history_batch_to_rollout


_MARVEL_TPU_B_BUCKETS = (1, 16, 64)
_MARVEL_TPU_T_BUCKETS = (48, 96, 177)


def _next_marvel_bucket(val: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if val <= b:
            return b
    return val


def _pad_agent_rollout_for_tpu(
    rollout: TensorDict,
    *,
    pad_token: int,
    target_b: int,
    target_t: int,
) -> TensorDict:
    cur_b = int(rollout.batch_size[0])
    cur_t = int(rollout["player_ids"].shape[1])
    if cur_b == target_b and cur_t == target_t:
        return rollout
    dev = rollout["player_ids"].device
    out: dict[str, torch.Tensor] = {}
    for key, val in rollout.items():
        t = val
        if t.ndim >= 2 and key != "num_steps" and target_t > cur_t:
            if key in {"obs_tokens", "avail_tokens"}:
                fill = int(pad_token)
            elif key == "player_ids":
                fill = -1
            else:
                fill = 0
            t = torch.cat(
                [t, torch.full((t.shape[0], target_t - cur_t, *t.shape[2:]), fill, dtype = t.dtype, device = dev)],
                dim = 1,
            )
        if target_b > cur_b:
            if key == "num_steps":
                fill = 1
            elif key in {"obs_tokens", "avail_tokens"}:
                fill = int(pad_token)
            elif key == "player_ids":
                fill = -1
            else:
                fill = 0
            t = torch.cat(
                [t, torch.full((target_b - cur_b, *t.shape[1:]), fill, dtype = t.dtype, device = dev)],
                dim = 0,
            )
        out[key] = t
    return TensorDict(out, batch_size = [target_b], device = dev)


@dataclass(frozen = True)
class ActionLogits:
    """One-step MARVEL policy evaluation for an infoset string."""

    action_strs: list[str]
    is_commit: list[bool]
    logits: "torch.Tensor"  # [A_valid] float32


class MarvelModel(PolicyModel):
    backend_kind: str = "marvel"

    """Load a MARVEL checkpoint as a bound Kagami step evaluator."""

    def __init__(
        self,
        *,
        checkpoint: str | Path | None = None,
        device: str | "torch.device" = "cuda",
        amp_dtype: str | "torch.dtype" | None = None,
        max_eval_batch_size: int = 128,
        policy_controls: PolicyControlConfig | None = None,
        _agent: Any | None = None,
        _game: Any | None = None,
        _device: "torch.device" | None = None,
    ) -> None:
        self._amp_dtype = amp_dtype
        self._max_eval_batch_size = max(1, int(max_eval_batch_size))
        self._policy_controls = policy_controls
        if checkpoint is None:
            if _agent is None or _game is None or _device is None:
                raise ValueError("MarvelModel requires checkpoint=... or internal bound components.")
            self._agent = _agent
            self._game = _game
            self._device = _device
            self._on_tpu = is_tpu_device(_device)
            self._agent_call: Any = _agent
            self._action_analyzer = DouDiZhuActionAnalyzer(_game)
            return
        if _agent is not None or _game is not None or _device is not None:
            raise ValueError("checkpoint cannot be combined with internal bound-component overrides.")

        resolved_checkpoint = CheckpointStore.resolve_checkpoint_file_path(checkpoint)
        if not resolved_checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resolved_checkpoint}")

        device_obj = resolve_device(device, allow_fallback = True)

        agent = CheckpointManager.load_model_from_checkpoint(
            resolved_checkpoint,
            model_cls = Agent,
            device = device_obj,
        )
        agent.eval()
        train_cfg = getattr(agent, "train_config", None)
        if train_cfg is None:
            raise RuntimeError("Checkpoint does not include TrainConfig; cannot resolve game module.")

        self._agent = agent
        self._game = train_cfg.game
        self._device = device_obj
        self._on_tpu = is_tpu_device(device_obj)
        self._action_analyzer = DouDiZhuActionAnalyzer(train_cfg.game)
        if hasattr(self._agent, "refresh_action_vocab_cache"):
            with torch.inference_mode():
                self._agent.refresh_action_vocab_cache()
        self._agent_call = (
            torch.compile(self._agent, backend = "tpu", dynamic = False)
            if self._on_tpu
            else self._agent
        )

    def evaluate(self, *, infoset_str: str, pending_action: str) -> PolicyEval:
        results = self.evaluate_batch(
            infoset_strs = [infoset_str],
            pending_actions = [pending_action],
        )
        if len(results) != 1:
            raise RuntimeError(f"Expected one evaluation result, got {len(results)}.")
        return results[0]

    def policy(
        self,
        *,
        infoset_str: str,
        pending_action: str,
        action_temp: float,
    ) -> PolicyActionProb:
        batch = self.policy_batch(
            infoset_strs = [infoset_str],
            pending_actions = [pending_action],
            action_temps = [float(action_temp)],
        )
        if len(batch.action_strs_batch) != 1:
            raise RuntimeError(f"Expected one policy-action row, got {len(batch.action_strs_batch)}.")
        return policy_action_prob_row_from_batch(batch, row_idx = 0)

    def policy_batch(
        self,
        *,
        infoset_strs: Sequence[str],
        pending_actions: Sequence[str],
        action_temps: Sequence[float],
    ) -> PolicyActionProbBatch:
        state_strings = validate_infoset_strs(infoset_strs)
        pending_list = [str(item).strip() for item in pending_actions]
        if len(pending_list) != len(state_strings):
            raise ValueError("pending_actions must match the number of infoset_strs.")
        temperatures = [float(value) for value in action_temps]
        if len(temperatures) != len(state_strings):
            raise ValueError("action_temps must match the number of infoset_strs.")
        for temp in temperatures:
            validate_temperature(float(temp), name = "action_temps")

        eval_rows = self.evaluate_batch(
            infoset_strs = state_strings,
            pending_actions = pending_list,
        )
        rows: list[PolicyActionProb] = []
        for row_idx, eval_row in enumerate(eval_rows):
            action_strs, is_commit, logits = validate_policy_eval_row(eval_row)
            probs = softmax_policy_probs(logits, temperature = float(temperatures[row_idx]))
            if tuple(probs.shape) != (len(action_strs),):
                raise RuntimeError(
                    "Policy probability row shape mismatch after softmax: "
                    f"expected {(len(action_strs),)}, got {tuple(probs.shape)}."
                )
            tensors = TensorDict(
                {
                    "probs": probs.detach().to(dtype = torch.float64),
                    "is_commit": torch.as_tensor(is_commit, dtype = torch.bool, device = probs.device),
                },
                batch_size = torch.Size([len(action_strs)]),
                device = probs.device,
            )
            rows.append(PolicyActionProb(action_strs = action_strs, tensors = tensors))
        return policy_action_prob_batch_from_rows(rows)

    def evaluate_batch(self, *, infoset_strs: Sequence[str], pending_actions: Sequence[str]) -> list[PolicyEval]:
        if len(pending_actions) != len(infoset_strs):
            raise ValueError("pending_actions must match the number of infoset_strs.")
        if not infoset_strs:
            return []

        state_strings = [str(infoset_str) for infoset_str in infoset_strs]
        pending_list = [str(pending_action) for pending_action in pending_actions]
        batch = self._game.parse_infoset_strs(state_strings, pending_list)
        infosets = list(batch)
        on_tpu = bool(getattr(self, "_on_tpu", False))
        rollout_dev = torch.device("cpu") if on_tpu else self._device
        rollout, num_steps_np, player_ids_np, is_commit_np, _avail_weights_np = history_batch_to_rollout(
            history_batch = batch,
            device = rollout_dev,
            pad_token_id = int(self._game.PAD_TOKEN),
            prefix_mode = "ignore",
        )
        batch_size = len(infosets)
        num_steps_t = torch.as_tensor(num_steps_np, dtype = torch.long, device = rollout_dev)
        if batch_size != int(num_steps_t.shape[0]):
            raise RuntimeError("parse_infoset_strs returned inconsistent history rows.")

        with torch.inference_mode(), autocast_context(self._device, amp_dtype = getattr(self, "_amp_dtype", None)):
            if on_tpu:
                cur_t = int(rollout["player_ids"].shape[1])
                target_t = _next_marvel_bucket(cur_t, _MARVEL_TPU_T_BUCKETS)
                max_chunk_b = _MARVEL_TPU_B_BUCKETS[-1]
                pad_tok = int(self._game.PAD_TOKEN)
                parts = []
                for start in range(0, batch_size, max_chunk_b):
                    end = min(start + max_chunk_b, batch_size)
                    sub = rollout[start:end] if (start > 0 or end < batch_size) else rollout
                    sub_b = end - start
                    target_b = _next_marvel_bucket(sub_b, _MARVEL_TPU_B_BUCKETS)
                    padded_cpu = _pad_agent_rollout_for_tpu(
                        sub,
                        pad_token = pad_tok,
                        target_b = target_b,
                        target_t = target_t,
                    )
                    padded_tpu = TensorDict(
                        {k: v.to(self._device) for k, v in padded_cpu.items()},
                        batch_size = [target_b],
                        device = self._device,
                    )
                    p_sub = self._agent_call(rollout = padded_tpu, use_cache = False).avail_probs
                    parts.append(p_sub.float().detach().cpu()[:sub_b, :cur_t])
                probs = torch.cat(parts, dim = 0) if len(parts) > 1 else parts[0]
            else:
                max_chunk_b = max(1, int(getattr(self, "_max_eval_batch_size", 512)))
                if batch_size > max_chunk_b:
                    parts = []
                    for start in range(0, batch_size, max_chunk_b):
                        end = min(start + max_chunk_b, batch_size)
                        parts.append(self._agent(rollout = rollout[start:end], use_cache = False).avail_probs)
                    probs = torch.cat(parts, dim = 0)
                else:
                    probs = self._agent(rollout = rollout, use_cache = False).avail_probs

        device = probs.device
        num_steps_t = num_steps_t.to(device = device)
        player_ids_t = torch.as_tensor(player_ids_np, dtype = torch.long, device = device)
        is_commit_t = torch.as_tensor(is_commit_np, dtype = torch.bool, device = device)

        last_steps_t = num_steps_t - 1
        invalid_steps = (last_steps_t < 0) | (last_steps_t >= int(probs.shape[1]))
        if bool(invalid_steps.any().item()):
            batch_idx = int(torch.nonzero(invalid_steps, as_tuple = False)[0].item())
            raise RuntimeError(
                f"HistoryBatch.num_steps contains an out-of-range timestep for batch_index={batch_idx}."
            )

        batch_idx_t = torch.arange(batch_size, device = device)
        probs_last = probs[batch_idx_t, last_steps_t]
        valid_mask = rollout["avail_weights"][batch_idx_t, last_steps_t] > 0

        if self._policy_controls is not None:
            idx_cpu = torch.arange(batch_size, dtype = torch.long)
            last_cpu = num_steps_t.detach().cpu() - 1
            avail_tokens_last = rollout["avail_tokens"][idx_cpu, last_cpu].detach().cpu().numpy()
            obs_channels_last = rollout["obs_channels"][idx_cpu, last_cpu].detach().cpu().numpy()
            avail_weights_last = rollout["avail_weights"][idx_cpu, last_cpu].detach().cpu().numpy()
            pids_last = player_ids_np[np.arange(batch_size), last_cpu.numpy()]
            adj_np = adjust_action_probs_batch(
                probs = probs_last.float().detach().cpu().numpy(),
                avail_weights = avail_weights_last,
                avail_tokens = avail_tokens_last,
                avail_is_commit = is_commit_np,
                obs_channels = obs_channels_last,
                player_ids = pids_last,
                analyzer = self._action_analyzer,
                config = self._policy_controls,
            )
            probs_last = torch.from_numpy(adj_np.astype(np.float32)).to(device = device)

        action_strings_rows = [self._last_available_action_strings(infoset = infoset) for infoset in infosets]
        action_lengths_t = torch.as_tensor(
            [len(row) for row in action_strings_rows],
            dtype = torch.long,
            device = device,
        )
        action_indices_t = torch.arange(valid_mask.shape[1], dtype = torch.long, device = device)
        action_overflow = valid_mask & (action_indices_t.unsqueeze(0) >= action_lengths_t.unsqueeze(1))
        if bool(action_overflow.any().item()):
            batch_idx = int(torch.nonzero(action_overflow.any(dim = 1), as_tuple = False)[0].item())
            raise RuntimeError(
                "infoset.last_available_action_strs do not align with policy action indices "
                f"(batch_index={batch_idx}, pending_action={pending_list[batch_idx]!r}, "
                f"infoset_str={state_strings[batch_idx]!r})."
            )

        acting_players_t = torch.as_tensor(
            [int(infoset.last_available_actions.player_id) for infoset in infosets],
            dtype = torch.long,
            device = device,
        )
        player_mismatch = player_ids_t[batch_idx_t, last_steps_t] != acting_players_t
        if bool(player_mismatch.any().item()):
            batch_idx = int(torch.nonzero(player_mismatch, as_tuple = False)[0].item())
            raise RuntimeError(
                "Final-step player_id mismatch between HistoryBatch.player_ids final row and last_available_actions.player_id "
                f"(batch_index={batch_idx}, pending_action={pending_list[batch_idx]!r}, "
                f"infoset_str={state_strings[batch_idx]!r})."
            )

        valid_counts_t = valid_mask.sum(dim = 1, dtype = torch.long)
        no_valid = valid_counts_t == 0
        if bool(no_valid.any().item()):
            batch_idx = int(torch.nonzero(no_valid, as_tuple = False)[0].item())
            raise RuntimeError(
                f"No available actions for acting player (player_id={int(acting_players_t[batch_idx].item())}, batch_index={batch_idx}, "
                f"pending_action={pending_list[batch_idx]!r}, infoset_str={state_strings[batch_idx]!r})."
            )

        counts = [int(value) for value in valid_counts_t.detach().cpu().tolist()]
        flat_valid_logits = probs_last.float().clamp(min = 1e-9).log()[valid_mask]
        logits_rows = flat_valid_logits.split(counts)
        flat_valid_indices_t = action_indices_t.unsqueeze(0).expand_as(valid_mask)[valid_mask]
        index_rows_t = flat_valid_indices_t.split(counts)

        return [
            ActionLogits(
                action_strs = [
                    action_strings_rows[batch_idx][int(idx)]
                    for idx in valid_indices.detach().cpu().tolist()
                ],
                is_commit = [
                    bool(is_commit_t[batch_idx, int(idx)].item())
                    for idx in valid_indices.detach().cpu().tolist()
                ],
                logits = logits_rows[batch_idx],
            )
            for batch_idx, valid_indices in enumerate(index_rows_t)
        ]

    def choose_actions_batch(
        self,
        infoset_strs: Sequence[str],
        pending_actions: Sequence[str],
        *,
        rng: np.random.Generator | None = None,
        policy_controls: PolicyControlConfig | None = None,
    ) -> list[str]:
        """Select one legal action string per infoset using shared ``PolicyControlConfig``."""
        if not infoset_strs:
            return []
        cfg = policy_controls if policy_controls is not None else (
            self._policy_controls if self._policy_controls is not None else PolicyControlConfig(force_one_move_win = False)
        )
        prev_ctrl = self._policy_controls
        try:
            self._policy_controls = None
            eval_rows = self.evaluate_batch(infoset_strs = infoset_strs, pending_actions = pending_actions)
        finally:
            self._policy_controls = prev_ctrl

        state_strings = [str(s) for s in infoset_strs]
        pending_list = [str(p) for p in pending_actions]
        batch = self._game.parse_infoset_strs(state_strings, pending_list)
        rollout, num_steps_np, player_ids_np, is_commit_np, avail_weights_np = history_batch_to_rollout(
            history_batch = batch,
            device = torch.device("cpu"),
            pad_token_id = int(self._game.PAD_TOKEN),
            prefix_mode = "ignore",
        )
        bsz = len(eval_rows)
        last_steps = num_steps_np - 1
        row_arange = np.arange(bsz)
        avail_tokens_last = rollout["avail_tokens"][row_arange, last_steps].numpy()
        obs_channels_last = rollout["obs_channels"][row_arange, last_steps].numpy()
        avail_weights_last = avail_weights_np[row_arange, last_steps]
        pids_last = player_ids_np[row_arange, last_steps]
        max_a = int(avail_weights_last.shape[1])

        probs_full = np.zeros((bsz, max_a), dtype = np.float64)
        valid_lists: list[list[int]] = []
        for i, ev in enumerate(eval_rows):
            valid_idx = np.flatnonzero(avail_weights_last[i] > 0.0).tolist()
            valid_lists.append(valid_idx)
            p_row = torch.softmax(ev.logits.float(), dim = -1).detach().cpu().numpy()
            for loc_j, full_j in enumerate(valid_idx):
                probs_full[i, full_j] = float(p_row[loc_j])

        chosen_full = select_actions_batch(
            probs = probs_full,
            avail_weights = avail_weights_last,
            avail_tokens = avail_tokens_last,
            avail_is_commit = is_commit_np,
            obs_channels = obs_channels_last,
            player_ids = pids_last,
            analyzer = self._action_analyzer,
            config = cfg,
            rng = rng,
        )
        out: list[str] = []
        for i, ev in enumerate(eval_rows):
            full_idx = int(chosen_full[i])
            loc_idx = valid_lists[i].index(full_idx)
            out.append(str(ev.action_strs[loc_idx]).strip())
        return out

    @staticmethod
    def _last_available_action_strings(*, infoset: Any) -> list[str]:
        raw_strings = getattr(infoset, "last_available_action_strs", None)
        if raw_strings is None:
            raise RuntimeError("parse_infoset_str output does not expose infoset.last_available_action_strs.")
        action_tokens = infoset.last_available_actions.tokens
        if action_tokens.ndim != 2:
            raise RuntimeError("infoset.last_available_actions.tokens must have shape [A, MAX_ACTION_TOKENS].")
        out = [str(action_str) for action_str in raw_strings]
        if len(out) != int(action_tokens.shape[0]):
            raise RuntimeError(
                "infoset.last_available_action_strs must align with infoset.last_available_actions.tokens along axis 0."
            )
        return out


class DualRoleMarvelModel(PolicyModel):
    """Role-routed MARVEL PolicyModel dispatching Landlord (pid=0) and Peasant (pid=1,2) to dedicated checkpoints."""

    backend_kind: str = "marvel_dual_role"

    def __init__(
        self,
        *,
        landlord_checkpoint: str | Path,
        peasant_checkpoint: str | Path,
        device: str | "torch.device" = "cuda",
        amp_dtype: str | "torch.dtype" | None = None,
        max_eval_batch_size: int = 128,
        policy_controls: PolicyControlConfig | None = None,
    ) -> None:
        self._landlord_model = MarvelModel(
            checkpoint = landlord_checkpoint,
            device = device,
            amp_dtype = amp_dtype,
            max_eval_batch_size = max_eval_batch_size,
            policy_controls = policy_controls,
        )
        ll_path = CheckpointStore.resolve_checkpoint_file_path(landlord_checkpoint).resolve()
        pe_path = CheckpointStore.resolve_checkpoint_file_path(peasant_checkpoint).resolve()
        if ll_path == pe_path:
            self._peasant_model = self._landlord_model
        else:
            self._peasant_model = MarvelModel(
                checkpoint = peasant_checkpoint,
                device = device,
                amp_dtype = amp_dtype,
                max_eval_batch_size = max_eval_batch_size,
                policy_controls = policy_controls,
            )
        self._game = self._landlord_model._game
        self._device = self._landlord_model._device
        self._agent = self._landlord_model._agent

    def _acting_player_ids(self, infoset_strs: Sequence[str], pending_actions: Sequence[str]) -> list[int]:
        # Fast-path for DouDiZhu infoset strings ("L+..." -> 0, "P1+..." -> 1, "P2+..." -> 2)
        pids: list[int] = []
        fallback_needed = False
        for s in infoset_strs:
            st = str(s)
            if st.startswith("L+"):
                pids.append(0)
            elif st.startswith("P1+"):
                pids.append(1)
            elif st.startswith("P2+"):
                pids.append(2)
            else:
                fallback_needed = True
                break
        if not fallback_needed:
            return pids
        batch = self._game.parse_infoset_strs([str(s) for s in infoset_strs], [str(p) for p in pending_actions])
        player_ids_np = np.asarray(batch.player_ids)
        num_steps_np = np.asarray(batch.num_steps)
        return [int(player_ids_np[i, int(num_steps_np[i]) - 1]) for i in range(len(infoset_strs))]

    def evaluate(self, *, infoset_str: str, pending_action: str) -> PolicyEval:
        return self.evaluate_batch(infoset_strs = [infoset_str], pending_actions = [pending_action])[0]

    def evaluate_batch(
        self,
        *,
        infoset_strs: Sequence[str],
        pending_actions: Sequence[str],
    ) -> list[ActionLogits]:
        n = len(infoset_strs)
        if n == 0:
            return []
        if self._peasant_model is self._landlord_model:
            return self._landlord_model.evaluate_batch(
                infoset_strs = infoset_strs,
                pending_actions = pending_actions,
            )
        pids = self._acting_player_ids(infoset_strs, pending_actions)
        ll_idx = [i for i, p in enumerate(pids) if p == 0]
        pe_idx = [i for i, p in enumerate(pids) if p != 0]
        out: list[ActionLogits | None] = [None] * n
        if ll_idx:
            ll_res = self._landlord_model.evaluate_batch(
                infoset_strs = [infoset_strs[i] for i in ll_idx],
                pending_actions = [pending_actions[i] for i in ll_idx],
            )
            for i, r in zip(ll_idx, ll_res):
                out[i] = r
        if pe_idx:
            pe_res = self._peasant_model.evaluate_batch(
                infoset_strs = [infoset_strs[i] for i in pe_idx],
                pending_actions = [pending_actions[i] for i in pe_idx],
            )
            for i, r in zip(pe_idx, pe_res):
                out[i] = r
        return [r for r in out if r is not None]

    def policy(
        self,
        *,
        infoset_str: str,
        pending_action: str,
        action_temp: float,
    ) -> PolicyActionProb:
        batch = self.policy_batch(
            infoset_strs = [infoset_str],
            pending_actions = [pending_action],
            action_temps = [float(action_temp)],
        )
        return policy_action_prob_row_from_batch(batch = batch, index = 0)

    def policy_batch(
        self,
        *,
        infoset_strs: Sequence[str],
        pending_actions: Sequence[str],
        action_temps: Sequence[float],
    ) -> PolicyActionProbBatch:
        evals = self.evaluate_batch(infoset_strs = infoset_strs, pending_actions = pending_actions)
        rows = []
        for ev, temp in zip(evals, action_temps):
            probs = softmax_policy_probs(ev.logits, temperature = float(temp))
            rows.append((list(ev.action_strs), list(ev.is_commit), probs))
        return policy_action_prob_batch_from_rows(rows = rows)

    def choose_actions_batch(
        self,
        infoset_strs: Sequence[str],
        pending_actions: Sequence[str],
        *,
        rng: np.random.Generator | None = None,
        policy_controls: PolicyControlConfig | None = None,
    ) -> list[str]:
        n = len(infoset_strs)
        if n == 0:
            return []
        if self._peasant_model is self._landlord_model:
            return self._landlord_model.choose_actions_batch(
                infoset_strs, pending_actions, rng = rng, policy_controls = policy_controls,
            )
        pids = self._acting_player_ids(infoset_strs, pending_actions)
        ll_idx = [i for i, p in enumerate(pids) if p == 0]
        pe_idx = [i for i, p in enumerate(pids) if p != 0]
        out: list[str] = [""] * n
        if ll_idx:
            ll_res = self._landlord_model.choose_actions_batch(
                [infoset_strs[i] for i in ll_idx],
                [pending_actions[i] for i in ll_idx],
                rng = rng,
                policy_controls = policy_controls,
            )
            for i, a in zip(ll_idx, ll_res):
                out[i] = a
        if pe_idx:
            pe_res = self._peasant_model.choose_actions_batch(
                [infoset_strs[i] for i in pe_idx],
                [pending_actions[i] for i in pe_idx],
                rng = rng,
                policy_controls = policy_controls,
            )
            for i, a in zip(pe_idx, pe_res):
                out[i] = a
        return out


MarvelConnector = MarvelModel


__all__ = [
    "ActionLogits",
    "DualRoleMarvelModel",
    "MarvelConnector",
    "MarvelModel",
]
