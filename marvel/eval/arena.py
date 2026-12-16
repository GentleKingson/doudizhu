"""Fast batched duplicate-deal DouDiZhu arena built directly on nanopokerlib.

Evaluates MARVEL checkpoints (loaded on CPU, CUDA, or native TorchTPU) and
built-in reference opponents (uniform-random, lowest-card heuristic) using
paired duplicate deals (both as Landlord and as Peasants on identical hands)
with standard error and confidence interval reporting matching
``evaluations.doudizhu.summary``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np
import torch

import nanopokerlib as npl
from marvel.device import autocast_context, is_tpu_device, parse_amp_dtype, resolve_device
from marvel.env_batch import EnvStepBatch
from marvel.model import Agent, KVCache
from marvel.model.action_vocab import ActionVocabSpec, build_doudizhu_action_vocab, lookup_action_vocab_ids_np
from marvel.model.tensordict import TensorDict
from marvel.policy_controls import (
    DouDiZhuActionAnalyzer,
    PolicyControlConfig,
    adjust_action_probs_batch,
    select_actions_batch,
)
from marvel.runtime.checkpoints import CheckpointManager, CheckpointStore


class ArenaPolicy(Protocol):
    name: str

    def prepare(self, *, batch_size: int, game: Any) -> None: ...

    def act_step(
        self,
        *,
        parsed_step: EnvStepBatch,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return chosen action index per environment: int64 array of shape ``[B]``."""
        ...

    def reset_envs(self, done_mask: np.ndarray) -> None: ...

    def close(self) -> None: ...


class UniformLegalPolicy:
    """Uniform random legal-action baseline (samples proportional to avail_weights)."""

    def __init__(self, name: str = "uniform_random") -> None:
        self.name = str(name)

    def prepare(self, *, batch_size: int, game: Any) -> None:
        del batch_size, game

    @staticmethod
    def _compute_top1_and_margin(probs_2d: np.ndarray, legal_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        masked = np.where(legal_mask, probs_2d, -1.0)
        if masked.shape[1] >= 2:
            top2 = np.partition(masked, -2, axis = 1)[:, -2:]
            t1 = np.maximum(np.max(top2, axis = 1), 0.0)
            t2 = np.maximum(np.min(top2, axis = 1), 0.0)
        else:
            t1 = np.maximum(masked[:, 0], 0.0)
            t2 = np.zeros_like(t1)
        return t1.astype(np.float64), np.maximum(t1 - t2, 0.0).astype(np.float64)

    def act_step(self, *, parsed_step: EnvStepBatch, rng: np.random.Generator) -> np.ndarray:
        weights = parsed_step["avail_weights"].detach().cpu().numpy().astype(np.float64)
        batch_size = weights.shape[0]
        chosen = np.zeros(batch_size, dtype = np.int64)
        for i in range(batch_size):
            w = np.maximum(weights[i], 0.0)
            s = float(w.sum())
            if s <= 0.0:
                chosen[i] = 0
            else:
                p = w / s
                chosen[i] = int(rng.choice(len(p), p = p))
        return chosen

    def reset_envs(self, done_mask: np.ndarray) -> None:
        del done_mask

    def close(self) -> None:
        return None


class GreedyNonPassHeuristicPolicy:
    """Deterministic heuristic baseline: plays lowest-index non-pass legal action when possible."""

    def __init__(self, name: str = "heuristic_nonpass") -> None:
        self.name = str(name)
        self._pass_token: int = -1

    def prepare(self, *, batch_size: int, game: Any) -> None:
        del batch_size
        self._pass_token = int(game.token.encode_pass())

    @staticmethod
    def _compute_top1_and_margin(probs_2d: np.ndarray, legal_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        masked = np.where(legal_mask, probs_2d, -1.0)
        if masked.shape[1] >= 2:
            top2 = np.partition(masked, -2, axis = 1)[:, -2:]
            t1 = np.maximum(np.max(top2, axis = 1), 0.0)
            t2 = np.maximum(np.min(top2, axis = 1), 0.0)
        else:
            t1 = np.maximum(masked[:, 0], 0.0)
            t2 = np.zeros_like(t1)
        return t1.astype(np.float64), np.maximum(t1 - t2, 0.0).astype(np.float64)

    def act_step(self, *, parsed_step: EnvStepBatch, rng: np.random.Generator) -> np.ndarray:
        del rng
        weights = parsed_step["avail_weights"].detach().cpu().numpy()
        tokens = parsed_step["avail_tokens"].detach().cpu().numpy()
        batch_size = weights.shape[0]
        chosen = np.zeros(batch_size, dtype = np.int64)
        for i in range(batch_size):
            legal = np.flatnonzero(weights[i] > 0)
            if legal.size == 0:
                chosen[i] = 0
                continue
            pick = int(legal[0])
            for idx in legal:
                if int(tokens[i, idx, 1]) != self._pass_token:
                    pick = int(idx)
                    break
            chosen[i] = pick
        return chosen

    def reset_envs(self, done_mask: np.ndarray) -> None:
        del done_mask

    def close(self) -> None:
        return None


class MarvelCheckpointPolicy:
    """KV-cached batched MARVEL policy loaded from a checkpoint file or live nn.Module."""

    def __init__(
        self,
        *,
        name: str,
        checkpoint: str | Path | None = None,
        agent: Agent | None = None,
        device: str | torch.device = "cpu",
        action_temp: float = 0.0,
        amp_dtype: str | torch.dtype | None = None,
        use_compile: bool | None = None,
        checkpoint_state_key: str = "agent_state_key_unset",
        tpu_matmul_precision: str | None = None,
        policy_controls: PolicyControlConfig | None = None,
    ) -> None:
        if checkpoint_state_key == "agent_state_key_unset":
            checkpoint_state_key = "agent_state_dict"
        self.name = str(name)
        self.device = resolve_device(device, allow_fallback = True)
        self.action_temp = float(action_temp)
        self.amp_dtype = amp_dtype
        self.policy_controls = policy_controls
        self._action_analyzer: DouDiZhuActionAnalyzer | None = None
        self._use_compile = is_tpu_device(self.device) if use_compile is None else bool(use_compile)
        if tpu_matmul_precision is not None:
            self.tpu_matmul_precision = str(tpu_matmul_precision).strip().lower()
        else:
            self.tpu_matmul_precision = "high" if parse_amp_dtype(amp_dtype) is None else "medium"

        if agent is not None:
            self.agent = agent.to(self.device).eval()
        elif checkpoint is not None:
            ckpt_path = CheckpointStore.resolve_checkpoint_file_path(checkpoint)
            self.agent = CheckpointManager.load_model_from_checkpoint(
                ckpt_path,
                model_cls = Agent,
                device = self.device,
                checkpoint_state_key = checkpoint_state_key,
                eval_mode = True,
                freeze_parameters = True,
            )
        else:
            raise ValueError("MarvelCheckpointPolicy requires either checkpoint or agent.")

        self._call_agent: Any = self.agent
        self._compiled_once: bool = False
        self._vocab_spec: ActionVocabSpec | None = None
        self._num_tokens: int = 0
        self._kv: KVCache | None = None
        self._batch_size: int = 0
        self._num_players: int = 3
        self._ones_steps: torch.Tensor | None = None
        self.last_top1_probs: np.ndarray | None = None
        self.last_top1_margin: np.ndarray | None = None
        self.last_probs: np.ndarray | None = None

    def prepare(self, *, batch_size: int, game: Any) -> None:
        self._batch_size = int(batch_size)
        self._num_players = int(game.NUM_PLAYERS)
        self._num_tokens = int(game.NUM_TOKENS)
        self._action_analyzer = (
            DouDiZhuActionAnalyzer(game)
            if self.policy_controls is not None
            else None
        )
        self._vocab_spec = (
            build_doudizhu_action_vocab(game)
            if getattr(self.agent, "_action_encoder_mode", None) == "vocab"
            else None
        )
        if is_tpu_device(self.device):
            if self.tpu_matmul_precision:
                torch.set_float32_matmul_precision(self.tpu_matmul_precision)
            if self._use_compile and not self._compiled_once:
                self._call_agent = torch.compile(self.agent, backend = "tpu", dynamic = False)
                self._compiled_once = True
        max_horizon = int(game.MAX_GAME_HORIZON)
        decoder_cfg = self.agent.decoder.config
        kv_heads = (
            decoder_cfg.num_key_value_heads
            if decoder_cfg.num_key_value_heads is not None
            else decoder_cfg.num_attention_heads
        )
        head_dim = decoder_cfg.hidden_size // decoder_cfg.num_attention_heads
        resolved_amp = parse_amp_dtype(self.amp_dtype)
        cache_dtype = resolved_amp if resolved_amp is not None else next(self.agent.parameters()).dtype
        self._kv = KVCache(
            self.agent.decoder_n_layers,
            self._batch_size * self._num_players,
            max_ctx_len = max_horizon,
            num_heads = kv_heads,
            head_dim = head_dim,
            value_heads = kv_heads,
            value_head_dim = head_dim,
            dtype = cache_dtype,
            device = self.device,
            sliding_window = False,
        )
        self._ones_steps = torch.ones(self._batch_size, dtype = torch.long, device = self.device)
        if hasattr(self.agent, "refresh_action_vocab_cache"):
            with torch.inference_mode(), autocast_context(self.device, amp_dtype = self.amp_dtype):
                self.agent.refresh_action_vocab_cache()

    @staticmethod
    def _compute_top1_and_margin(probs_2d: np.ndarray, legal_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        masked = np.where(legal_mask, probs_2d, -1.0)
        if masked.shape[1] >= 2:
            top2 = np.partition(masked, -2, axis = 1)[:, -2:]
            t1 = np.maximum(np.max(top2, axis = 1), 0.0)
            t2 = np.maximum(np.min(top2, axis = 1), 0.0)
        else:
            t1 = np.maximum(masked[:, 0], 0.0)
            t2 = np.zeros_like(t1)
        return t1.astype(np.float64), np.maximum(t1 - t2, 0.0).astype(np.float64)

    def act_step(self, *, parsed_step: EnvStepBatch, rng: np.random.Generator) -> np.ndarray:
        assert self._kv is not None and self._ones_steps is not None
        step_dict: dict[str, Any] = {
            "num_steps": self._ones_steps,
            "player_ids": parsed_step["player_ids"].unsqueeze(1),
            "obs_tokens": parsed_step["obs_tokens"].unsqueeze(1),
            "obs_channels": parsed_step["obs_channels"].unsqueeze(1),
            "avail_weights": parsed_step["avail_weights"].unsqueeze(1),
        }
        if self._vocab_spec is not None:
            avail_np = parsed_step["avail_tokens"].detach().cpu().numpy()
            ids_np = lookup_action_vocab_ids_np(avail_np, self._vocab_spec, self._num_tokens)
            step_dict["avail_action_ids"] = torch.from_numpy(ids_np).unsqueeze(1)
        else:
            step_dict["avail_tokens"] = parsed_step["avail_tokens"].unsqueeze(1)
        step_rollout = TensorDict(
            step_dict,
            batch_size = [self._batch_size],
            device = self.device,
        )
        with torch.inference_mode(), autocast_context(self.device, amp_dtype = self.amp_dtype):
            out = self._call_agent(
                rollout = step_rollout,
                use_cache = True,
                past_key_values = self._kv,
            )
        probs = out.avail_probs.squeeze(1).float().detach().cpu().numpy()
        weights = parsed_step["avail_weights"].detach().cpu().numpy()
        legal_mask = weights > 0

        if self.policy_controls is not None and self._action_analyzer is not None:
            avail_tokens = parsed_step["avail_tokens"].detach().cpu().numpy()
            avail_is_commit = parsed_step["avail_is_commit"].detach().cpu().numpy()
            obs_channels = parsed_step["obs_channels"].detach().cpu().numpy()
            player_ids = parsed_step["player_ids"].detach().cpu().numpy()
            adj_probs = adjust_action_probs_batch(
                probs = probs,
                avail_weights = weights,
                avail_tokens = avail_tokens,
                avail_is_commit = avail_is_commit,
                obs_channels = obs_channels,
                player_ids = player_ids,
                analyzer = self._action_analyzer,
                config = self.policy_controls,
            )
            self.last_probs = adj_probs.astype(np.float32, copy = False)
            self.last_top1_probs, self.last_top1_margin = self._compute_top1_and_margin(adj_probs, legal_mask)
            return select_actions_batch(
                probs = probs,
                avail_weights = weights,
                avail_tokens = avail_tokens,
                avail_is_commit = avail_is_commit,
                obs_channels = obs_channels,
                player_ids = player_ids,
                analyzer = self._action_analyzer,
                config = self.policy_controls,
                rng = rng,
            )

        masked_probs = np.where(legal_mask, probs, -1.0)
        self.last_probs = probs.astype(np.float32, copy = False)
        self.last_top1_probs, self.last_top1_margin = self._compute_top1_and_margin(probs, legal_mask)

        if self.action_temp <= 0.0:
            return np.argmax(masked_probs, axis = 1).astype(np.int64)

        log_p = np.log(np.clip(probs, 1e-9, 1.0))
        log_prior = np.log(np.clip(weights, 1e-9, 1.0))
        raw = log_p - log_prior
        scaled = raw / self.action_temp + log_prior
        scaled = np.where(legal_mask, scaled, -1e30)
        scaled = scaled - np.max(scaled, axis = 1, keepdims = True)
        exp_s = np.where(legal_mask, np.exp(scaled), 0.0)
        denom = np.clip(exp_s.sum(axis = 1, keepdims = True), 1e-12, None)
        dist = exp_s / denom
        chosen = np.zeros(self._batch_size, dtype = np.int64)
        for i in range(self._batch_size):
            chosen[i] = int(rng.choice(dist.shape[1], p = dist[i]))
        return chosen

    def reset_envs(self, done_mask: np.ndarray) -> None:
        if self._kv is None or not np.any(done_mask):
            return
        mask_t = torch.from_numpy(done_mask.astype(bool)).to(device = self.device)
        self._kv.reset(mask_t.repeat_interleave(self._num_players))

    def close(self) -> None:
        if hasattr(self.agent, "clear_action_vocab_cache"):
            self.agent.clear_action_vocab_cache()
        self._kv = None


@dataclass(frozen = True)
class MetricSummary:
    n: int
    mean: float
    std: float
    sem: float
    ci95: float


@dataclass(frozen = True)
class HeadToHeadResult:
    left_name: str
    right_name: str
    num_deals: int
    seed: int
    elapsed_sec: float
    games_per_sec: float
    as_landlord_win_rate: MetricSummary
    as_landlord_avg_gain: MetricSummary
    as_peasants_win_rate: MetricSummary
    as_peasants_avg_gain: MetricSummary
    role_avg_win_rate: MetricSummary
    role_avg_avg_gain: MetricSummary
    telemetry: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _summarize(values: np.ndarray) -> MetricSummary:
    arr = np.asarray(values, dtype = np.float64)
    n = int(arr.size)
    if n <= 0:
        raise ValueError("Cannot summarize empty sample array.")
    mean = float(arr.mean())
    std = float(arr.std(ddof = 1)) if n > 1 else 0.0
    sem = float(std / math.sqrt(n)) if n > 1 else 0.0
    ci95 = float(1.96 * sem)
    return MetricSummary(n = n, mean = mean, std = std, sem = sem, ci95 = ci95)


class _CpuDeviceCfg:
    device = torch.device("cpu")


def _play_role_pass(
    *,
    game: Any,
    landlord_policy: ArenaPolicy,
    peasants_policy: ArenaPolicy,
    peasant2_policy: ArenaPolicy | None = None,
    num_deals: int,
    batch_size: int,
    seed: int,
    track_role: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Play ``num_deals`` deterministic DouDiZhu deals and return (ll_wins, ll_scores, telemetry)."""
    rng = np.random.default_rng(int(seed) + 99173)
    wins = np.zeros(num_deals, dtype = np.float64)
    scores = np.zeros(num_deals, dtype = np.float64)
    bombs_per_deal = np.zeros(num_deals, dtype = np.float64)
    telemetry: dict[str, float] = {
        "steps": 0.0,
        "passes": 0.0,
        "bombs": 0.0,
        "bomb_games": 0.0,
        "omw_nontrivial_opps": 0.0,
        "omw_nontrivial_hits": 0.0,
        "omw_all_opps": 0.0,
        "omw_all_hits": 0.0,
    }
    analyzer = DouDiZhuActionAnalyzer(game)

    p2_pol = peasants_policy if peasant2_policy is None else peasant2_policy
    eff_batch = min(int(batch_size), int(num_deals))
    unique_policies: list[ArenaPolicy] = []
    for pol in (landlord_policy, peasants_policy, p2_pol):
        if all(pol is not u for u in unique_policies):
            unique_policies.append(pol)
    for pol in unique_policies:
        pol.prepare(batch_size = eff_batch, game = game)

    try:
        envs = game.EnvBatch(eff_batch)
        deal_offset = 0
        chunk_idx = 0
        row_arange = np.arange(eff_batch)
        while deal_offset < num_deals:
            chunk_count = min(eff_batch, num_deals - deal_offset)
            chunk_seed = int(seed) + chunk_idx * 100003
            chunk_idx += 1

            sb = envs.reset(chunk_seed)
            parsed = EnvStepBatch.from_env_step(sb, _CpuDeviceCfg())
            for pol in unique_policies:
                pol.reset_envs(np.ones(eff_batch, dtype = bool))

            completed = np.zeros(eff_batch, dtype = bool)
            if chunk_count < eff_batch:
                completed[chunk_count:] = True
            active_bombs = np.zeros(eff_batch, dtype = np.float64)

            while not bool(completed.all()):
                player_ids = parsed["player_ids"].numpy()
                weights = parsed["avail_weights"].numpy()
                avail_tokens = parsed["avail_tokens"].numpy()
                avail_is_commit = parsed["avail_is_commit"].numpy()
                obs_channels = parsed["obs_channels"].numpy()

                ll_actions = landlord_policy.act_step(parsed_step = parsed, rng = rng)
                p1_actions = ll_actions if peasants_policy is landlord_policy else peasants_policy.act_step(
                    parsed_step = parsed, rng = rng
                )
                if p2_pol is peasants_policy:
                    p2_actions = p1_actions
                elif p2_pol is landlord_policy:
                    p2_actions = ll_actions
                else:
                    p2_actions = p2_pol.act_step(parsed_step = parsed, rng = rng)

                chosen = np.where(player_ids == 0, ll_actions, np.where(player_ids == 1, p1_actions, p2_actions))
                chance_mask = player_ids < 0
                if np.any(chance_mask):
                    chosen[chance_mask] = 0

                # Track bombs played across all active non-completed deals
                chosen_toks = avail_tokens[row_arange, chosen]
                chosen_comm = avail_is_commit[row_arange, chosen]
                is_bomb_step = (~completed) & (player_ids >= 0) & analyzer.is_bomb_action(
                    chosen_toks[:, None, :], chosen_comm[:, None]
                )[:, 0]
                if np.any(is_bomb_step):
                    active_bombs[is_bomb_step] += 1.0

                # Track OMW & pass telemetry for the requested role
                if track_role is not None:
                    if track_role == "landlord":
                        tracked = (~completed) & (player_ids == 0)
                    elif track_role == "peasants":
                        tracked = (~completed) & (player_ids > 0)
                    else:
                        tracked = (~completed) & (player_ids >= 0)
                    if np.any(tracked):
                        t_idx = np.flatnonzero(tracked)
                        t_pids = player_ids[t_idx]
                        t_chosen = chosen[t_idx]
                        t_toks = avail_tokens[t_idx]
                        t_w = weights[t_idx]
                        t_comm = avail_is_commit[t_idx]
                        t_obs = obs_channels[t_idx]
                        legal_mask = t_w > 0
                        legal_counts = legal_mask.sum(axis = -1)
                        win_mask = analyzer.one_move_win_mask(t_toks, t_comm, t_w, t_obs, t_pids)
                        win_counts = win_mask.sum(axis = -1)
                        has_win = win_counts > 0
                        nontrivial = has_win & (legal_counts >= 2) & (win_counts < legal_counts)
                        chosen_is_win = win_mask[np.arange(t_idx.size), t_chosen]

                        telemetry["steps"] += float(t_idx.size)
                        telemetry["passes"] += float(
                            np.sum(t_toks[np.arange(t_idx.size), t_chosen, 1] == analyzer.t_pass)
                        )
                        telemetry["omw_all_opps"] += float(np.sum(has_win))
                        telemetry["omw_all_hits"] += float(np.sum(has_win & chosen_is_win))
                        telemetry["omw_nontrivial_opps"] += float(np.sum(nontrivial))
                        telemetry["omw_nontrivial_hits"] += float(np.sum(nontrivial & chosen_is_win))

                action_tokens = avail_tokens[row_arange, chosen]
                sb = envs.step(game.actions_from_np(action_tokens))
                next_parsed = EnvStepBatch.from_env_step(sb, _CpuDeviceCfg())

                is_term = next_parsed.outcome["is_terminal"].numpy().astype(bool)
                rewards = next_parsed.outcome["rewards"].numpy()
                newly_done = is_term & (~completed)
                if np.any(newly_done):
                    for idx in np.flatnonzero(newly_done):
                        ll_reward = float(rewards[idx, 0])
                        wins[deal_offset + idx] = 1.0 if ll_reward > 0.0 else 0.0
                        scores[deal_offset + idx] = ll_reward
                        bombs_per_deal[deal_offset + idx] = active_bombs[idx]
                    completed |= newly_done

                if np.any(is_term):
                    active_bombs[is_term] = 0.0
                    for pol in unique_policies:
                        pol.reset_envs(is_term)

                parsed = next_parsed

            deal_offset += chunk_count
    finally:
        for pol in unique_policies:
            pol.close()

    telemetry["bombs"] = float(bombs_per_deal.sum())
    telemetry["bomb_games"] = float(np.sum(bombs_per_deal > 0.0))
    return wins, scores, telemetry


def evaluate_head_to_head(
    *,
    left_policy: ArenaPolicy,
    right_policy: ArenaPolicy,
    game_name: str = "doudizhu",
    num_deals: int = 512,
    batch_size: int = 128,
    seed: int = 2026,
) -> HeadToHeadResult:
    """Run a paired duplicate-deal head-to-head match (2 * num_deals total games)."""
    game = getattr(npl, game_name)
    t0 = time.perf_counter()

    # Pass A: left = Landlord, right = Peasants
    ll_wins_a, ll_scores_a, tel_a = _play_role_pass(
        game = game,
        landlord_policy = left_policy,
        peasants_policy = right_policy,
        num_deals = num_deals,
        batch_size = batch_size,
        seed = seed,
        track_role = "landlord",
    )

    # Pass B: right = Landlord, left = Peasants (exact same deals!)
    ll_wins_b, ll_scores_b, tel_b = _play_role_pass(
        game = game,
        landlord_policy = right_policy,
        peasants_policy = left_policy,
        num_deals = num_deals,
        batch_size = batch_size,
        seed = seed,
        track_role = "peasants",
    )
    elapsed = time.perf_counter() - t0

    as_ll_win = ll_wins_a
    as_ll_gain = ll_scores_a
    as_ps_win = 1.0 - ll_wins_b
    as_ps_gain = -ll_scores_b
    role_avg_win = 0.5 * (as_ll_win + as_ps_win)
    role_avg_gain = 0.5 * (as_ll_gain + as_ps_gain)

    total_games = float(2 * num_deals)
    nt_opps = tel_a["omw_nontrivial_opps"] + tel_b["omw_nontrivial_opps"]
    nt_hits = tel_a["omw_nontrivial_hits"] + tel_b["omw_nontrivial_hits"]
    all_opps = tel_a["omw_all_opps"] + tel_b["omw_all_opps"]
    all_hits = tel_a["omw_all_hits"] + tel_b["omw_all_hits"]
    tot_steps = tel_a["steps"] + tel_b["steps"]
    tot_passes = tel_a["passes"] + tel_b["passes"]
    telemetry = {
        "bomb_game_rate": float((tel_a["bomb_games"] + tel_b["bomb_games"]) / max(total_games, 1.0)),
        "mean_bombs_per_game": float((tel_a["bombs"] + tel_b["bombs"]) / max(total_games, 1.0)),
        "left_pass_rate": float(tot_passes / max(tot_steps, 1.0)),
        "left_omw_nontrivial_opps": int(nt_opps),
        "left_omw_nontrivial_hits": int(nt_hits),
        "left_one_move_win_rate": float(nt_hits / nt_opps) if nt_opps > 0 else 1.0,
        "left_omw_all_opps": int(all_opps),
        "left_omw_all_hits": int(all_hits),
        "left_one_move_win_rate_all": float(all_hits / all_opps) if all_opps > 0 else 1.0,
    }

    return HeadToHeadResult(
        left_name = left_policy.name,
        right_name = right_policy.name,
        num_deals = int(num_deals),
        seed = int(seed),
        elapsed_sec = float(elapsed),
        games_per_sec = float((2 * num_deals) / max(elapsed, 1e-6)),
        as_landlord_win_rate = _summarize(as_ll_win),
        as_landlord_avg_gain = _summarize(as_ll_gain),
        as_peasants_win_rate = _summarize(as_ps_win),
        as_peasants_avg_gain = _summarize(as_ps_gain),
        role_avg_win_rate = _summarize(role_avg_win),
        role_avg_avg_gain = _summarize(role_avg_gain),
        telemetry = telemetry,
    )


def evaluate_asymmetric_table(
    *,
    landlord_policy: ArenaPolicy,
    peasant1_policy: ArenaPolicy,
    peasant2_policy: ArenaPolicy,
    game_name: str = "doudizhu",
    num_deals: int = 512,
    batch_size: int = 128,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate a 3-seat asymmetric DouDiZhu table (distinct Landlord, Peasant-1, Peasant-2).

    Used to verify P2 anti-bad-teammate pairing (e.g., weak player seat paired with a stronger
    AI peasant teammate vs a target Landlord tier).
    """
    game = getattr(npl, game_name)
    t0 = time.perf_counter()
    ll_wins, ll_scores, tel = _play_role_pass(
        game = game,
        landlord_policy = landlord_policy,
        peasants_policy = peasant1_policy,
        peasant2_policy = peasant2_policy,
        num_deals = num_deals,
        batch_size = batch_size,
        seed = seed,
        track_role = "all",
    )
    elapsed = time.perf_counter() - t0
    ps_wins = 1.0 - ll_wins
    ps_scores = -ll_scores
    nt_opps = tel["omw_nontrivial_opps"]
    all_opps = tel["omw_all_opps"]
    return {
        "landlord_name": landlord_policy.name,
        "peasant1_name": peasant1_policy.name,
        "peasant2_name": peasant2_policy.name,
        "num_deals": int(num_deals),
        "seed": int(seed),
        "elapsed_sec": float(elapsed),
        "games_per_sec": float(num_deals / max(elapsed, 1e-6)),
        "landlord_win_rate": asdict(_summarize(ll_wins)),
        "landlord_avg_gain": asdict(_summarize(ll_scores)),
        "peasants_win_rate": asdict(_summarize(ps_wins)),
        "peasants_avg_gain": asdict(_summarize(ps_scores)),
        "bomb_game_rate": float(tel["bomb_games"] / max(float(num_deals), 1.0)),
        "mean_bombs_per_game": float(tel["bombs"] / max(float(num_deals), 1.0)),
        "table_one_move_win_rate": float(tel["omw_nontrivial_hits"] / nt_opps) if nt_opps > 0 else 1.0,
        "table_one_move_win_rate_all": float(tel["omw_all_hits"] / all_opps) if all_opps > 0 else 1.0,
    }


def format_head_to_head(res: HeadToHeadResult) -> str:
    return (
        f"{res.left_name} vs {res.right_name} ({res.num_deals} paired deals = {2 * res.num_deals} games, "
        f"seed={res.seed}, {res.games_per_sec:.1f} games/s):\n"
        f"  Role-Avg Win Rate : {res.role_avg_win_rate.mean:.4f} ± {res.role_avg_win_rate.ci95:.4f} (95% CI)\n"
        f"  Role-Avg Avg Gain : {res.role_avg_avg_gain.mean:+.4f} ± {res.role_avg_avg_gain.ci95:.4f} (95% CI)\n"
        f"  As Landlord       : WR={res.as_landlord_win_rate.mean:.4f} ± {res.as_landlord_win_rate.ci95:.4f} | "
        f"Gain={res.as_landlord_avg_gain.mean:+.4f} ± {res.as_landlord_avg_gain.ci95:.4f}\n"
        f"  As Peasants       : WR={res.as_peasants_win_rate.mean:.4f} ± {res.as_peasants_win_rate.ci95:.4f} | "
        f"Gain={res.as_peasants_avg_gain.mean:+.4f} ± {res.as_peasants_avg_gain.ci95:.4f}"
    )


__all__ = [
    "ArenaPolicy",
    "GreedyNonPassHeuristicPolicy",
    "HeadToHeadResult",
    "MarvelCheckpointPolicy",
    "MetricSummary",
    "UniformLegalPolicy",
    "evaluate_asymmetric_table",
    "evaluate_head_to_head",
    "format_head_to_head",
]
