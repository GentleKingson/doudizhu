"""Historical opponent pool (PFSP / anti-forgetting anchor mix) for MARVEL VRPO post-training.

Supports mixing self-play iterations with mixed-seat games against:
  1. Frozen external anchor checkpoints (e.g., `ckpt_26411.pt`, even with a different model size), and
  2. Rolling EMA snapshots of the current model saved periodically during training.

On opponent-pool iterations, half the collected games assign the learning Agent to Landlord
(seat 0) and the frozen opponent to Peasants (seats 1, 2), and half swap roles. Every trajectory
carries a static-shape `[B, T]` boolean `trainable_seat_mask` so:
  - PPO policy gradients update ONLY on seats controlled by the learning Agent;
  - CentralCritic computes exact mixed-policy expected value using the learning Agent's policy on
    trainable seats and the opponent's recorded `avail_probs` on opponent seats.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from marvel.buffer import (
    BufferConfig,
    BufferFieldSpec,
    TrajectoryBuffer,
    pack_obs_channels_bits,
    slice_rollout_dynamic,
    slice_rollout_to_bucket,
    supports_bitpacked_channels,
    trajectory_field_specs,
)
from marvel.device import autocast_context, is_tpu_device, parse_amp_dtype
from marvel.env_batch import EnvStepBatch
from marvel.model import Agent
from marvel.model.action_vocab import build_doudizhu_action_vocab
from marvel.model.cache import KVCache
from marvel.model.tensordict import TensorDict
from marvel.runtime.checkpoints import CheckpointManager, CheckpointStore
from marvel.utils import get_game_attr, unwrap_distributed_module


class _PooledPolicyRunner:
    """KV-cached batched runner for a single Agent inside opponent-pool rollouts."""

    def __init__(
        self,
        *,
        name: str,
        agent: Any,
        device: torch.device,
        game: Any,
        amp_dtype: str | torch.dtype | None = None,
        use_compile: bool = False,
        is_anchor: bool = False,
    ) -> None:
        self.name = str(name)
        self.is_anchor = bool(is_anchor)
        self.base_agent = unwrap_distributed_module(agent)
        self.device = torch.device(device)
        self.game = game
        self.amp_dtype = amp_dtype
        self._resolved_amp = parse_amp_dtype(amp_dtype)
        self._on_tpu = is_tpu_device(self.device)
        self._call_agent: Any = (
            torch.compile(self.base_agent, backend = "tpu", dynamic = False)
            if (use_compile and self._on_tpu)
            else self.base_agent
        )
        self._vocab_spec = (
            build_doudizhu_action_vocab(game)
            if callable(getattr(self.base_agent, "_use_action_vocab", None))
            and self.base_agent._use_action_vocab()
            else None
        )
        self._num_tokens = int(get_game_attr(game, "num_tokens"))
        self._num_players = int(get_game_attr(game, "num_players"))
        self._max_horizon = int(get_game_attr(game, "max_game_horizon"))
        self._kv: KVCache | None = None
        self._batch_size: int = 0
        self._ones_steps: torch.Tensor | None = None

    def prepare(self, batch_size: int) -> None:
        batch_size = int(batch_size)
        if self._kv is None or self._batch_size != batch_size:
            self._batch_size = batch_size
            dec_cfg = self.base_agent.decoder.config
            kv_heads = (
                dec_cfg.num_key_value_heads
                if dec_cfg.num_key_value_heads is not None
                else dec_cfg.num_attention_heads
            )
            head_dim = dec_cfg.hidden_size // dec_cfg.num_attention_heads
            cache_dtype = self._resolved_amp or next(self.base_agent.parameters()).dtype
            self._kv = KVCache(
                self.base_agent.decoder_n_layers,
                batch_size * self._num_players,
                max_ctx_len = self._max_horizon,
                num_heads = kv_heads,
                head_dim = head_dim,
                value_heads = kv_heads,
                value_head_dim = head_dim,
                dtype = cache_dtype,
                device = self.device,
                sliding_window = False,
            )
            self._ones_steps = torch.ones(batch_size, dtype = torch.long, device = self.device)
        if hasattr(self.base_agent, "refresh_action_vocab_cache"):
            with torch.inference_mode(), autocast_context(self.device, amp_dtype = self.amp_dtype):
                self.base_agent.refresh_action_vocab_cache()

    def clear_vocab_cache(self) -> None:
        if hasattr(self.base_agent, "clear_action_vocab_cache"):
            self.base_agent.clear_action_vocab_cache()

    def reset_envs(self, reset_mask_env: np.ndarray) -> None:
        assert self._kv is not None
        if not bool(np.any(reset_mask_env)):
            return
        per_player = np.repeat(reset_mask_env.astype(bool), self._num_players)
        self._kv.reset(torch.from_numpy(per_player).to(self.device))

    def step_probs(self, parsed_step: EnvStepBatch) -> torch.Tensor:
        """Advance KV cache by 1 step and return CPU float32 [B, A] masked legal action probabilities."""
        assert self._kv is not None and self._ones_steps is not None
        obs_tokens = parsed_step["obs_tokens"].to(self.device, dtype = torch.long).unsqueeze(1)
        obs_channels = parsed_step["obs_channels"].to(self.device).unsqueeze(1)
        player_ids = parsed_step["player_ids"].to(self.device, dtype = torch.long).unsqueeze(1)
        avail_weights = parsed_step["avail_weights"].to(self.device).unsqueeze(1)

        fields: dict[str, torch.Tensor] = {
            "num_steps": self._ones_steps,
            "obs_tokens": obs_tokens,
            "obs_channels": obs_channels,
            "player_ids": player_ids,
            "avail_weights": avail_weights,
        }
        if self._vocab_spec is not None and "avail_action_ids" in parsed_step._observation.keys():
            fields["avail_action_ids"] = parsed_step["avail_action_ids"].to(self.device, dtype = torch.long).unsqueeze(1)
        else:
            fields["avail_tokens"] = parsed_step["avail_tokens"].to(self.device, dtype = torch.long).unsqueeze(1)

        rollout = TensorDict(fields, batch_size = [self._batch_size], device = self.device)
        with torch.inference_mode(), autocast_context(self.device, amp_dtype = self.amp_dtype):
            out = self._call_agent(rollout = rollout, use_cache = True, past_key_values = self._kv)
        return out.avail_probs.squeeze(1).detach().float().cpu()


class HistoricalOpponentPool:
    """Manages frozen anchor checkpoints + rolling EMA snapshots and collects mixed-seat trajectories."""

    def __init__(
        self,
        *,
        cfg: Any,
        game: Any,
        device: torch.device,
        anchor_checkpoints: tuple[str, ...] = (),
        max_rolling_snapshots: int = 8,
        opponent_temperature: float = 0.0,
        batch_size: int = 256,
        seed: int = 2026,
    ) -> None:
        self.cfg = cfg
        self.game = game
        self.device = torch.device(device)
        self._on_tpu = is_tpu_device(self.device)
        self._on_cuda = self.device.type == "cuda"
        self._amp_dtype = getattr(cfg, "amp_dtype", "none")
        raw_rollout_amp = getattr(cfg, "rollout_amp_dtype", "auto")
        if raw_rollout_amp is None or (isinstance(raw_rollout_amp, str) and raw_rollout_amp.strip().lower() in {"", "auto"}):
            self._rollout_amp_dtype = self._amp_dtype
        else:
            self._rollout_amp_dtype = raw_rollout_amp
        use_cuda_static_buckets = (
            self._on_cuda
            and bool(getattr(cfg, "use_compile", False))
            and (not bool(getattr(cfg, "compile_dynamic_shapes", False)))
        )
        self._use_compile = bool(getattr(cfg, "use_compile", False)) and self._on_tpu
        self._seq_buckets = (
            tuple(getattr(cfg, "tpu_seq_buckets", ()) or ())
            if (self._on_tpu or use_cuda_static_buckets)
            else ()
        )
        self._dynamic_seq_slice = (
            bool(getattr(cfg, "cuda_dynamic_seq_slice", True))
            and self._on_cuda
            and (not self._seq_buckets)
        )
        self._pack_channels_bits = (self._on_tpu or self._on_cuda) and supports_bitpacked_channels(game)
        self._action_vocab_spec = build_doudizhu_action_vocab(game)
        self._num_tokens = int(get_game_attr(game, "num_tokens"))
        self._T = int(get_game_attr(game, "max_game_horizon"))
        self._A = int(get_game_attr(game, "max_available_actions"))
        self._opponent_temperature = float(opponent_temperature)
        self._batch_size = max(1, int(batch_size))
        self._rng = np.random.default_rng(int(seed) + 31337)
        self._env_seed_cursor = int(seed) + 777123

        self._anchors: list[_PooledPolicyRunner] = []
        for idx, raw_path in enumerate(anchor_checkpoints):
            p = str(raw_path).strip()
            if not p:
                continue
            resolved = CheckpointStore.resolve_checkpoint_file_path(p)
            anchor_agent = CheckpointManager.load_model_from_checkpoint(
                resolved,
                model_cls = Agent,
                device = self.device,
                checkpoint_state_key = "agent_state_dict",
                eval_mode = True,
                freeze_parameters = True,
            )
            self._anchors.append(
                _PooledPolicyRunner(
                    name = f"anchor_{idx}:{Path(resolved).stem}",
                    agent = anchor_agent,
                    device = self.device,
                    game = game,
                    amp_dtype = self._rollout_amp_dtype,
                    use_compile = self._use_compile,
                    is_anchor = True,
                )
            )

        self._max_rolling = max(0, int(max_rolling_snapshots))
        self._rolling_snapshots: deque[tuple[str, dict[str, torch.Tensor]]] = deque(
            maxlen = max(1, self._max_rolling)
        )
        self._rolling_runner: _PooledPolicyRunner | None = None
        self._learner_runner: _PooledPolicyRunner | None = None

    @property
    def size(self) -> int:
        return len(self._anchors) + len(self._rolling_snapshots)

    def add_snapshot(self, model: torch.nn.Module, *, label: str) -> None:
        """Clone a frozen CPU state_dict snapshot into the rolling historical pool."""
        if self._max_rolling <= 0:
            return
        base = unwrap_distributed_module(model)
        assert base is not None
        cpu_sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
        self._rolling_snapshots.append((str(label), cpu_sd))

    def sample_opponent_spec(self) -> tuple[bool, int]:
        """Sample a deterministic (use_anchor, index) pair for cross-rank DDP broadcast."""
        if not self._anchors and not self._rolling_snapshots:
            raise RuntimeError("HistoricalOpponentPool is empty; provide anchors or add snapshots first.")
        use_anchor = bool(self._anchors) and (
            not self._rolling_snapshots or float(self._rng.random()) < 0.5
        )
        if use_anchor:
            return True, int(self._rng.integers(0, len(self._anchors)))
        return False, int(self._rng.integers(0, len(self._rolling_snapshots)))

    def _resolve_opponent(
        self,
        learner_template: torch.nn.Module,
        *,
        opponent_spec: tuple[bool, int] | None = None,
    ) -> _PooledPolicyRunner:
        if opponent_spec is None:
            use_anchor, idx = self.sample_opponent_spec()
        else:
            use_anchor, idx = bool(opponent_spec[0]), int(opponent_spec[1])
        if use_anchor:
            if not self._anchors:
                raise RuntimeError("Requested anchor opponent from pool with no anchors.")
            return self._anchors[idx % len(self._anchors)]

        if not self._rolling_snapshots:
            raise RuntimeError("Requested rolling snapshot opponent from pool with no snapshots.")
        label, cpu_sd = self._rolling_snapshots[idx % len(self._rolling_snapshots)]
        if self._rolling_runner is None:
            opp_agent = Agent(self.cfg, enable_value_head = False).to(self.device).eval()
            for p in opp_agent.parameters():
                p.requires_grad_(False)
            self._rolling_runner = _PooledPolicyRunner(
                name = label,
                agent = opp_agent,
                device = self.device,
                game = self.game,
                amp_dtype = self._rollout_amp_dtype,
                use_compile = self._use_compile,
                is_anchor = False,
            )
        self._rolling_runner.base_agent.load_state_dict(cpu_sd, strict = True)
        self._rolling_runner.name = label
        return self._rolling_runner

    def _sample_opponent(self, learner_template: torch.nn.Module) -> _PooledPolicyRunner:
        return self._resolve_opponent(learner_template, opponent_spec = None)

    def _make_step_cfg(self) -> Any:
        class _CpuStepCfg:
            device = torch.device("cpu")
            action_vocab_spec = self._action_vocab_spec
            action_vocab_num_tokens = self._num_tokens if self._action_vocab_spec is not None else None

        return _CpuStepCfg()

    def _sample_from_probs(
        self,
        probs: np.ndarray,
        weights: np.ndarray,
        *,
        temperature: float,
    ) -> tuple[int, np.ndarray]:
        legal = np.flatnonzero(weights > 0)
        if legal.size <= 1:
            idx = int(legal[0]) if legal.size == 1 else 0
            out_p = np.zeros_like(probs, dtype = np.float32)
            out_p[idx] = 1.0
            return idx, out_p

        p = np.maximum(probs.astype(np.float64), 0.0)
        p[weights <= 0] = 0.0
        s = float(p.sum())
        if s <= 0.0 or not np.isfinite(s):
            p = np.where(weights > 0, 1.0, 0.0)
            p /= float(p.sum())
        else:
            p /= s

        if temperature <= 0.0:
            best = int(legal[int(np.argmax(p[legal]))])
            out_p = np.zeros_like(probs, dtype = np.float32)
            out_p[best] = 1.0
            return best, out_p

        if abs(temperature - 1.0) > 1e-6:
            logits = np.log(np.maximum(p[legal], 1e-12)) / float(temperature)
            logits -= float(np.max(logits))
            ex = np.exp(logits)
            p_sample = ex / float(ex.sum())
            chosen_idx = int(legal[int(self._rng.choice(len(legal), p = p_sample))])
            out_p = np.zeros_like(probs, dtype = np.float32)
            out_p[legal] = p_sample.astype(np.float32)
            return chosen_idx, out_p

        chosen_idx = int(self._rng.choice(len(p), p = p))
        return chosen_idx, p.astype(np.float32)

    def _collect_role_half(
        self,
        *,
        learner: _PooledPolicyRunner,
        opponent: _PooledPolicyRunner,
        learner_is_landlord: bool,
        num_games: int,
        buffer_config: BufferConfig,
    ) -> tuple[TensorDict, np.ndarray, np.ndarray]:
        eff_batch = min(self._batch_size, int(num_games))
        learner.prepare(eff_batch)
        opponent.prepare(eff_batch)

        envs = self.game.EnvBatch(eff_batch)
        step_cfg = self._make_step_cfg()
        rollout_buf = TrajectoryBuffer(eff_batch, buffer_config)
        commit_buf = TrajectoryBuffer(int(num_games) + eff_batch, buffer_config)

        wins_list: list[float] = []
        gains_list: list[float] = []

        self._env_seed_cursor += 100003
        sb = envs.reset(self._env_seed_cursor)
        parsed = EnvStepBatch.from_env_step(sb, step_cfg)
        learner.reset_envs(np.ones(eff_batch, dtype = bool))
        opponent.reset_envs(np.ones(eff_batch, dtype = bool))
        rollout_buf.reset()

        committed = 0
        while committed < num_games:
            learner_probs = learner.step_probs(parsed).numpy()
            opp_probs = opponent.step_probs(parsed).numpy()

            player_ids = parsed["player_ids"].numpy()
            weights = parsed["avail_weights"].numpy()
            avail_tokens = parsed["avail_tokens"].numpy()

            chosen_idx = np.zeros(eff_batch, dtype = np.int64)
            behavior_probs = np.zeros((eff_batch, self._A), dtype = np.float32)
            trainable_mask = np.zeros(eff_batch, dtype = bool)

            for i in range(eff_batch):
                pid = int(player_ids[i])
                if pid < 0:
                    w = np.maximum(weights[i].astype(np.float64), 0.0)
                    s = float(w.sum())
                    p = (w / s) if s > 0.0 else np.eye(1, len(w))[0]
                    chosen_idx[i] = int(self._rng.choice(len(w), p = p))
                    behavior_probs[i] = p.astype(np.float32)
                    trainable_mask[i] = False
                else:
                    is_learner = (pid == 0) if learner_is_landlord else (pid > 0)
                    trainable_mask[i] = is_learner
                    if is_learner:
                        act, bp = self._sample_from_probs(learner_probs[i], weights[i], temperature = 1.0)
                    else:
                        act, bp = self._sample_from_probs(
                            opp_probs[i],
                            weights[i],
                            temperature = self._opponent_temperature,
                        )
                    chosen_idx[i] = act
                    behavior_probs[i] = bp

            chosen_tokens = avail_tokens[np.arange(eff_batch), chosen_idx]
            next_sb = envs.step(self.game.actions_from_np(chosen_tokens))
            rewards = torch.as_tensor(next_sb.rewards, dtype = torch.float32)
            is_terminal = torch.as_tensor(next_sb.is_terminal, dtype = torch.bool)

            step_fields: dict[str, torch.Tensor] = {
                "obs_tokens": parsed["obs_tokens"],
                "obs_channels": (
                    pack_obs_channels_bits(parsed["obs_channels"])
                    if self._pack_channels_bits
                    else parsed["obs_channels"]
                ),
                "player_ids": parsed["player_ids"],
                "avail_weights": parsed["avail_weights"],
                "avail_probs": torch.from_numpy(behavior_probs),
                "action_taken": torch.from_numpy(chosen_idx),
                "rewards": rewards,
                "trainable_seat_mask": torch.from_numpy(trainable_mask),
            }
            if "avail_action_ids" in buffer_config.field_specs:
                if "avail_action_ids" not in parsed._observation.keys():
                    raise RuntimeError("OpponentPool requires parsed['avail_action_ids'] when vocab mode is active.")
                step_fields["avail_action_ids"] = parsed["avail_action_ids"]
            if "avail_tokens" in buffer_config.field_specs:
                step_fields["avail_tokens"] = parsed["avail_tokens"]

            rollout_buf.add_step(
                torch.arange(eff_batch, dtype = torch.long),
                TensorDict(step_fields, batch_size = [eff_batch]),
            )

            done_mask = is_terminal.numpy()
            if bool(np.any(done_mask)):
                done_indices = np.flatnonzero(done_mask)
                done_td = rollout_buf.storage[torch.from_numpy(done_indices).long()].clone()
                # Record zero-sum win/ADP metrics for learner side
                ep_rewards = rewards.numpy()[done_indices]  # [K, 3]
                ll_scores = ep_rewards[:, 0]
                for sc in ll_scores:
                    if learner_is_landlord:
                        wins_list.append(1.0 if sc > 0 else 0.0)
                        gains_list.append(float(sc))
                    else:
                        wins_list.append(1.0 if sc < 0 else 0.0)
                        gains_list.append(float(-sc))

                take = min(int(done_indices.size), int(num_games) - committed)
                if take > 0:
                    commit_buf.add(done_td[:take])
                    committed += take

                rollout_buf.reset(is_terminal)
                learner.reset_envs(done_mask)
                opponent.reset_envs(done_mask)

            parsed = EnvStepBatch.from_env_step(next_sb, step_cfg)

        out_td = commit_buf.storage[: int(num_games)].clone()
        return out_td, np.asarray(wins_list[:num_games], dtype = np.float64), np.asarray(gains_list[:num_games], dtype = np.float64)

    def collect(
        self,
        *,
        agent_model: torch.nn.Module,
        collect_batch_size: int,
        opponent_spec: tuple[bool, int] | None = None,
    ) -> tuple[TensorDict, TensorDict, dict[str, Any]]:
        """Collect `collect_batch_size` mixed-seat games (50% Landlord, 50% Peasants) vs one pooled opponent."""
        base_learner = unwrap_distributed_module(agent_model)
        assert base_learner is not None
        if self._learner_runner is None or self._learner_runner.base_agent is not base_learner:
            self._learner_runner = _PooledPolicyRunner(
                name = "learner",
                agent = base_learner,
                device = self.device,
                game = self.game,
                amp_dtype = self._rollout_amp_dtype,
                use_compile = self._use_compile,
            )

        opponent = (
            self._sample_opponent(base_learner)
            if opponent_spec is None
            else self._resolve_opponent(base_learner, opponent_spec = opponent_spec)
        )
        use_vocab = (
            self._action_vocab_spec is not None
            and callable(getattr(base_learner, "_use_action_vocab", None))
            and base_learner._use_action_vocab()
        )
        keys = [
            "obs_tokens",
            "obs_channels",
            "player_ids",
            "avail_weights",
            "avail_probs",
            "action_taken",
            "rewards",
        ]
        if use_vocab:
            keys.append("avail_action_ids")
        else:
            keys.append("avail_tokens")

        specs = trajectory_field_specs(
            self.game,
            compact = self._on_tpu,
            keys = tuple(keys),
            include_action_ids = use_vocab,
            pack_channels_bits = self._pack_channels_bits,
        )
        specs["trainable_seat_mask"] = BufferFieldSpec(shape = (self._T,), dtype = torch.bool, fill = False)
        buffer_config = BufferConfig(
            game = self.game,
            device = torch.device("cpu"),
            field_specs = specs,
            compact = self._on_tpu,
        )

        n_ll = int(collect_batch_size) // 2
        n_ps = int(collect_batch_size) - n_ll

        try:
            td_ll, w_ll, g_ll = self._collect_role_half(
                learner = self._learner_runner,
                opponent = opponent,
                learner_is_landlord = True,
                num_games = n_ll,
                buffer_config = buffer_config,
            )
            td_ps, w_ps, g_ps = self._collect_role_half(
                learner = self._learner_runner,
                opponent = opponent,
                learner_is_landlord = False,
                num_games = n_ps,
                buffer_config = buffer_config,
            )
        finally:
            self._learner_runner.clear_vocab_cache()

        cpu_batch = TensorDict(
            {k: torch.cat([td_ll[k], td_ps[k]], dim = 0) for k in td_ll.keys()},
            batch_size = [n_ll + n_ps],
        )
        host_transfer = cpu_batch
        if self._seq_buckets:
            host_transfer = slice_rollout_to_bucket(
                host_transfer,
                horizon = self._T,
                bucket_lens = self._seq_buckets,
            )
        elif self._dynamic_seq_slice:
            host_transfer = slice_rollout_dynamic(
                host_transfer,
                horizon = self._T,
                align = 8,
                min_len = 16,
            )
        if self._on_cuda and host_transfer.device.type == "cpu":
            dev_batch = host_transfer.pin_memory().to(self.device, non_blocking = True)
        else:
            dev_batch = host_transfer.to(self.device)
        if buffer_config.compact and not self._on_tpu:
            for k in ("obs_tokens", "avail_tokens", "player_ids", "action_taken"):
                if k in dev_batch.keys() and dev_batch[k].dtype != torch.long:
                    dev_batch.set(k, dev_batch[k].to(dtype = torch.long))

        role_avg_wp = 0.5 * (float(w_ll.mean()) + float(w_ps.mean())) if (w_ll.size and w_ps.size) else 0.5
        role_avg_adp = 0.5 * (float(g_ll.mean()) + float(g_ps.mean())) if (g_ll.size and g_ps.size) else 0.0
        stats = {
            "opponent_name": opponent.name,
            "opponent_is_anchor": bool(opponent.is_anchor),
            "pool_size": self.size,
            "landlord_wp": float(w_ll.mean()) if w_ll.size else 0.0,
            "peasant_wp": float(w_ps.mean()) if w_ps.size else 0.0,
            "role_avg_wp": role_avg_wp,
            "role_avg_adp": role_avg_adp,
        }
        return dev_batch, cpu_batch, stats
