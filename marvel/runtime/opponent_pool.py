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
from concurrent.futures import ThreadPoolExecutor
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
    transfer_tensordict_packed,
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
        compiled_agent: Any | None = None,
    ) -> None:
        self.name = str(name)
        self.is_anchor = bool(is_anchor)
        self.base_agent = unwrap_distributed_module(agent)
        self.device = torch.device(device)
        self.game = game
        self.amp_dtype = amp_dtype
        self._resolved_amp = parse_amp_dtype(amp_dtype)
        self._on_tpu = is_tpu_device(self.device)
        if compiled_agent is not None:
            self._call_agent: Any = compiled_agent
        elif use_compile and self._on_tpu:
            dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
            if dynamo_cfg is not None:
                if hasattr(dynamo_cfg, "cache_size_limit") and int(dynamo_cfg.cache_size_limit) < 64:
                    dynamo_cfg.cache_size_limit = 64
                if hasattr(dynamo_cfg, "accumulated_cache_size_limit") and int(dynamo_cfg.accumulated_cache_size_limit) < 128:
                    dynamo_cfg.accumulated_cache_size_limit = 128
            self._call_agent = torch.compile(self.base_agent, backend = "tpu", dynamic = False)
        else:
            self._call_agent = self.base_agent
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
        self._stream_kvs: list[KVCache | None] = []
        self._stream_batch_size: int = 0
        self._stream_kv_ctx_len: int = 0

    def _alloc_kv(self, batch_size: int, max_ctx_len: int) -> KVCache:
        dec_cfg = self.base_agent.decoder.config
        kv_heads = (
            dec_cfg.num_key_value_heads
            if dec_cfg.num_key_value_heads is not None
            else dec_cfg.num_attention_heads
        )
        head_dim = dec_cfg.hidden_size // dec_cfg.num_attention_heads
        cache_dtype = self._resolved_amp or next(self.base_agent.parameters()).dtype
        return KVCache(
            self.base_agent.decoder_n_layers,
            int(batch_size) * self._num_players,
            max_ctx_len = int(max_ctx_len),
            num_heads = kv_heads,
            head_dim = head_dim,
            value_heads = kv_heads,
            value_head_dim = head_dim,
            dtype = cache_dtype,
            device = self.device,
            sliding_window = False,
        )

    def prepare(self, batch_size: int) -> None:
        batch_size = int(batch_size)
        if self._kv is None or self._batch_size != batch_size:
            self._batch_size = batch_size
            self._kv = self._alloc_kv(batch_size, self._max_horizon)
            self._ones_steps = torch.ones(batch_size, dtype = torch.long, device = self.device)
        if hasattr(self.base_agent, "refresh_action_vocab_cache"):
            with torch.inference_mode(), autocast_context(self.device, amp_dtype = self.amp_dtype):
                self.base_agent.refresh_action_vocab_cache()

    def prepare_streams(self, num_streams: int, stream_batch: int, max_ctx_len: int) -> None:
        num_streams = int(num_streams)
        stream_batch = int(stream_batch)
        max_ctx_len = int(max_ctx_len)
        if (
            len(self._stream_kvs) != num_streams
            or self._stream_batch_size != stream_batch
            or self._stream_kv_ctx_len != max_ctx_len
        ):
            self._stream_kvs = [self._alloc_kv(stream_batch, max_ctx_len) for _ in range(num_streams)]
            self._stream_batch_size = stream_batch
            self._stream_kv_ctx_len = max_ctx_len
        full_reset = torch.ones(stream_batch * self._num_players, dtype = torch.bool, device = self.device)
        for kv in self._stream_kvs:
            assert kv is not None
            kv.ensure_buffers()
            kv.reset(full_reset)
        if hasattr(self.base_agent, "refresh_action_vocab_cache"):
            with torch.inference_mode(), autocast_context(self.device, amp_dtype = self.amp_dtype):
                self.base_agent.refresh_action_vocab_cache()

    def release_streams(self) -> None:
        """Free idle stream KV tensor buffers (~2 GiB per runner on TPU) while keeping KVCache shells."""
        for kv in self._stream_kvs:
            if kv is not None:
                kv.release_buffers()

    def rebuild_stream_kv(self, s_idx: int, obs_tokens_cpu: torch.Tensor, num_steps_cpu: torch.Tensor) -> None:
        kv = self._stream_kvs[s_idx]
        assert kv is not None
        max_n = int(num_steps_cpu.max().item())
        if max_n <= 0:
            return
        obs_dev = obs_tokens_cpu[:, :max_n].contiguous().to(self.device)
        ns_dev = num_steps_cpu.to(self.device)
        roll = TensorDict({"num_steps": ns_dev, "obs_tokens": obs_dev}, batch_size = [int(ns_dev.shape[0])], device = self.device)
        with torch.inference_mode(), autocast_context(self.device, amp_dtype = self.amp_dtype):
            self._call_agent(rollout = roll, use_cache = True, past_key_values = kv, cache_only = True)

    def forward_packed_device(
        self,
        pkt_dev: torch.Tensor,
        s_idx: int,
        *,
        num_actions: int,
        obs_tokens: int,
        channel_dim: int,
    ) -> torch.Tensor:
        kv = self._stream_kvs[s_idx]
        assert kv is not None
        out = self._call_agent(
            rollout = None,
            use_cache = True,
            past_key_values = kv,
            packed_step = pkt_dev,
            packed_num_actions = num_actions,
            packed_obs_tokens = obs_tokens,
            packed_channel_dim = channel_dim,
        )
        probs = out.avail_probs.squeeze(1)
        return probs if probs.dtype == torch.float32 else probs.float()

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
        self._L_obs = int(get_game_attr(game, "max_observation_tokens"))
        self._C = int(get_game_attr(game, "num_channels"))
        self._ch_dim = (self._C // 8) if self._pack_channels_bits else self._C
        self._pkt_off_reset = self._A * 4 + self._A * 2 + 1
        self._kv_ctx_len = (
            int(max(self._seq_buckets))
            if (self._on_tpu and self._seq_buckets and 0 < int(max(self._seq_buckets)) < self._T)
            else self._T
        )
        self._opponent_temperature = float(opponent_temperature)
        self._batch_size = max(1, int(batch_size))
        self._rng = np.random.default_rng(int(seed) + 31337)
        self._torch_rng = torch.Generator(device = "cpu")
        self._torch_rng.manual_seed(int(seed) + 51517)
        self._env_seed_cursor = int(seed) + 777123
        self._cpu_worker: ThreadPoolExecutor | None = None
        self._packed_stream_envs: list[Any] = []
        self._packed_stream_batch: int = 0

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

    def close(self) -> None:
        if self._cpu_worker is not None:
            self._cpu_worker.shutdown(wait = True)
            self._cpu_worker = None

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

    def _configure_packed_envs(self, env_batch: Any) -> None:
        assert self._action_vocab_spec is not None
        slot_luts = [t.detach().cpu().to(dtype = torch.int32).tolist() for t in self._action_vocab_spec.slot_luts]
        strides = [int(s) for s in self._action_vocab_spec.strides]
        flat_table = self._action_vocab_spec.flat_table.detach().cpu().numpy().astype(np.int16, copy = False)
        env_batch.set_action_vocab_lut(slot_luts, strides, flat_table, int(self._num_tokens))

    def _sample_mixed_vectorized(
        self,
        learner_probs: torch.Tensor,
        opp_probs: torch.Tensor,
        parsed: EnvStepBatch,
        learner_is_ll: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized CPU action sampling for mixed-seat rollouts (zero Python per-env loop)."""
        player_ids = parsed["player_ids"]
        weights = parsed["avail_weights"].float()
        legal_mask = weights > 0.0
        chance_mask = player_ids < 0
        is_learner = (~chance_mask) & torch.where(learner_is_ll, player_ids == 0, player_ids > 0)
        is_opp = (~chance_mask) & (~is_learner)

        # Normalize legal uniform fallback once
        legal_f = legal_mask.to(dtype = torch.float32)
        legal_cnt = legal_f.sum(dim = -1, keepdim = True).clamp(min = 1.0)
        legal_unif = legal_f / legal_cnt

        def _clean_probs(raw_p: torch.Tensor) -> torch.Tensor:
            p = raw_p.clamp(min = 0.0) * legal_f
            p = torch.where(torch.isfinite(p), p, torch.zeros_like(p))
            s = p.sum(dim = -1, keepdim = True)
            return torch.where(s > 0.0, p / s.clamp(min = 1e-12), legal_unif)

        p_learn = _clean_probs(learner_probs)
        p_opp_raw = _clean_probs(opp_probs)

        if self._opponent_temperature <= 0.0:
            neg_inf = torch.finfo(torch.float32).min
            opp_best = torch.argmax(p_opp_raw.masked_fill(~legal_mask, neg_inf), dim = -1)
            p_opp = torch.nn.functional.one_hot(opp_best, num_classes = self._A).to(dtype = torch.float32)
        elif abs(self._opponent_temperature - 1.0) > 1e-6:
            neg_inf = torch.finfo(torch.float32).min
            logits = (p_opp_raw.clamp(min = 1e-12).log() / float(self._opponent_temperature)).masked_fill(~legal_mask, neg_inf)
            p_opp = torch.softmax(logits, dim = -1) * legal_f
            p_opp = p_opp / p_opp.sum(dim = -1, keepdim = True).clamp(min = 1e-12)
        else:
            p_opp = p_opp_raw

        w_pos = weights.clamp(min = 0.0)
        w_sum = w_pos.sum(dim = -1, keepdim = True)
        p_chance = torch.where(w_sum > 0.0, w_pos / w_sum.clamp(min = 1e-12), legal_unif)

        behavior_probs = torch.where(
            chance_mask.unsqueeze(-1),
            p_chance,
            torch.where(is_learner.unsqueeze(-1), p_learn, p_opp),
        )
        chosen_idx = torch.multinomial(behavior_probs, 1, generator = self._torch_rng).squeeze(1)
        if self._opponent_temperature <= 0.0 and bool(is_opp.any().item()):
            chosen_idx = torch.where(is_opp, opp_best, chosen_idx)
        return chosen_idx, behavior_probs, is_learner

    def _collect_packed_tpu(
        self,
        *,
        learner: _PooledPolicyRunner,
        opponent: _PooledPolicyRunner,
        n_ll: int,
        n_ps: int,
        buffer_config: BufferConfig,
    ) -> tuple[TensorDict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """TPU-native packed dual-stream ping-pong mixed-seat rollout collector."""
        total_games = n_ll + n_ps
        eff_batch = min(self._batch_size, total_games)
        # Ensure even batch split into 2 streams with even LL/PS split per stream.
        if eff_batch >= 8:
            num_streams = 2
            stream_batch = max(2, (eff_batch // 2) & ~1)
        else:
            num_streams = 1
            stream_batch = max(2, eff_batch & ~1)
        half_s = stream_batch // 2

        if len(self._packed_stream_envs) != num_streams or self._packed_stream_batch != stream_batch:
            self._packed_stream_envs = []
            for _ in range(num_streams):
                eb = self.game.EnvBatch(stream_batch)
                self._configure_packed_envs(eb)
                self._packed_stream_envs.append(eb)
            self._packed_stream_batch = stream_batch

        if num_streams == 2 and self._cpu_worker is None:
            self._cpu_worker = ThreadPoolExecutor(max_workers = 1)

        kv_ctx = self._kv_ctx_len
        learner.prepare_streams(num_streams, stream_batch, kv_ctx)
        opponent.prepare_streams(num_streams, stream_batch, kv_ctx)

        stream_steps: list[EnvStepBatch] = []
        stream_bufs: list[TrajectoryBuffer] = []
        stream_pending_reset: list[np.ndarray] = []
        for s_idx in range(num_streams):
            self._env_seed_cursor += 100003
            packed = self._packed_stream_envs[s_idx].reset_packed(
                self._env_seed_cursor,
                pack_channels_bits = self._pack_channels_bits,
                obs_tokens_u8 = True,
                include_avail_tokens = False,
                build_tpu_packet = True,
            )
            stream_steps.append(EnvStepBatch.from_packed_dict(packed, torch.device("cpu")))
            stream_bufs.append(TrajectoryBuffer(stream_batch, buffer_config))
            stream_pending_reset.append(np.zeros(stream_batch, dtype = np.uint8))

        commit_ll = TrajectoryBuffer(n_ll + stream_batch, buffer_config)
        commit_ps = TrajectoryBuffer(n_ps + stream_batch, buffer_config)
        wins_ll: list[float] = []
        gains_ll: list[float] = []
        wins_ps: list[float] = []
        gains_ps: list[float] = []
        done_ll = 0
        done_ps = 0

        learner_is_ll = torch.zeros(stream_batch, dtype = torch.bool)
        if n_ps == 0:
            learner_is_ll.fill_(True)
        elif n_ll > 0:
            learner_is_ll[:half_s] = True
        stream_range = torch.arange(stream_batch, dtype = torch.long)

        def _decode_both(s_idx: int) -> torch.Tensor:
            nonlocal kv_ctx
            # Auto-grow safety guard if an unusually long episode approaches kv_ctx
            if kv_ctx < self._T and int(stream_bufs[s_idx]["num_steps"].max().item()) >= kv_ctx - 1:
                kv_ctx = self._T
                self._kv_ctx_len = self._T
                learner.prepare_streams(num_streams, stream_batch, kv_ctx)
                opponent.prepare_streams(num_streams, stream_batch, kv_ctx)
                for rs in range(num_streams):
                    learner.rebuild_stream_kv(rs, stream_bufs[rs]["obs_tokens"], stream_bufs[rs]["num_steps"])
                    opponent.rebuild_stream_kv(rs, stream_bufs[rs]["obs_tokens"], stream_bufs[rs]["num_steps"])
            parsed = stream_steps[s_idx]
            pkt = parsed.tpu_packet
            assert pkt is not None
            pkt[:, self._pkt_off_reset] = stream_pending_reset[s_idx]
            stream_pending_reset[s_idx].fill(0)
            pkt_dev = torch.from_numpy(pkt).to(self.device)
            with torch.inference_mode(), autocast_context(self.device, amp_dtype = self._rollout_amp_dtype):
                p_l = learner.forward_packed_device(
                    pkt_dev,
                    s_idx,
                    num_actions = self._A,
                    obs_tokens = self._L_obs,
                    channel_dim = self._ch_dim,
                )
                p_o = opponent.forward_packed_device(
                    pkt_dev,
                    s_idx,
                    num_actions = self._A,
                    obs_tokens = self._L_obs,
                    channel_dim = self._ch_dim,
                )
                both = torch.stack((p_l, p_o), dim = 0)
            return both.cpu()

        def _cpu_step(s_idx: int, both_probs: torch.Tensor) -> None:
            nonlocal done_ll, done_ps
            parsed = stream_steps[s_idx]
            chosen_idx, behavior_probs, trainable_mask = self._sample_mixed_vectorized(
                both_probs[0],
                both_probs[1],
                parsed,
                learner_is_ll,
            )
            act_np = chosen_idx.numpy().astype(np.int32, copy = False)
            next_packed = self._packed_stream_envs[s_idx].step_packed(
                act_np,
                pack_channels_bits = self._pack_channels_bits,
                obs_tokens_u8 = True,
                include_avail_tokens = False,
                build_tpu_packet = True,
            )
            next_parsed = EnvStepBatch.from_packed_dict(next_packed, torch.device("cpu"))
            outcome = next_parsed.outcome
            step_done = outcome["is_terminal"].to(dtype = torch.bool)
            rewards = outcome["rewards"].to(dtype = torch.float32)

            step_fields: dict[str, torch.Tensor] = {
                "obs_tokens": parsed["obs_tokens"],
                "obs_channels": parsed["obs_channels"],
                "player_ids": parsed["player_ids"],
                "avail_action_ids": parsed["avail_action_ids"],
                "avail_weights": parsed["avail_weights"],
                "avail_probs": behavior_probs,
                "action_taken": chosen_idx.to(dtype = torch.int16) if buffer_config.compact else chosen_idx,
                "rewards": rewards,
                "trainable_seat_mask": trainable_mask,
            }
            buf = stream_bufs[s_idx]
            buf.add_step(stream_range, TensorDict(step_fields, batch_size = [stream_batch]))

            if bool(step_done.any().item()):
                done_idx = step_done.nonzero(as_tuple = False).squeeze(-1)
                done_np = done_idx.numpy()
                ll_sub = done_idx[done_idx < half_s]
                ps_sub = done_idx[done_idx >= half_s]
                if ll_sub.numel() > 0 and done_ll < n_ll:
                    take = min(int(ll_sub.numel()), n_ll - done_ll)
                    sel = ll_sub[:take]
                    commit_ll.add(buf.storage[sel].clone())
                    sc_np = rewards[sel, 0].numpy()
                    wins_ll.extend((sc_np > 0).astype(np.float64).tolist())
                    gains_ll.extend(sc_np.astype(np.float64).tolist())
                    done_ll += take
                if ps_sub.numel() > 0 and done_ps < n_ps:
                    take = min(int(ps_sub.numel()), n_ps - done_ps)
                    sel = ps_sub[:take]
                    commit_ps.add(buf.storage[sel].clone())
                    sc_np = rewards[sel, 0].numpy()
                    wins_ps.extend((sc_np < 0).astype(np.float64).tolist())
                    gains_ps.extend((-sc_np).astype(np.float64).tolist())
                    done_ps += take
                buf.reset(step_done)
                stream_pending_reset[s_idx][done_np] = 1

            stream_steps[s_idx] = next_parsed

        try:
            if num_streams == 2 and self._cpu_worker is not None:
                b0 = _decode_both(0)
                f0 = self._cpu_worker.submit(_cpu_step, 0, b0)
                while True:
                    b1 = _decode_both(1)
                    f0.result()
                    if done_ll >= n_ll and done_ps >= n_ps:
                        _cpu_step(1, b1)
                        break
                    f1 = self._cpu_worker.submit(_cpu_step, 1, b1)
                    b0 = _decode_both(0)
                    f1.result()
                    if done_ll >= n_ll and done_ps >= n_ps:
                        _cpu_step(0, b0)
                        break
                    f0 = self._cpu_worker.submit(_cpu_step, 0, b0)
            else:
                while done_ll < n_ll or done_ps < n_ps:
                    b0 = _decode_both(0)
                    _cpu_step(0, b0)
        finally:
            learner.release_streams()
            opponent.release_streams()

        if n_ps == 0:
            cpu_batch = commit_ll.storage[:n_ll]
        elif n_ll == 0:
            cpu_batch = commit_ps.storage[:n_ps]
        else:
            td_ll = commit_ll.storage[:n_ll]
            td_ps = commit_ps.storage[:n_ps]
            cpu_batch = TensorDict(
                {k: torch.cat([td_ll[k], td_ps[k]], dim = 0) for k in td_ll.keys()},
                batch_size = [n_ll + n_ps],
            )
        return (
            cpu_batch,
            np.asarray(wins_ll[:n_ll], dtype = np.float64),
            np.asarray(gains_ll[:n_ll], dtype = np.float64),
            np.asarray(wins_ps[:n_ps], dtype = np.float64),
            np.asarray(gains_ps[:n_ps], dtype = np.float64),
        )

    def collect(
        self,
        *,
        agent_model: torch.nn.Module,
        collect_batch_size: int,
        opponent_spec: tuple[bool, int] | None = None,
        trainable_role: str = "all",
    ) -> tuple[TensorDict, TensorDict, dict[str, Any]]:
        """Collect `collect_batch_size` mixed-seat games (or role-focused games when trainable_role != 'all')."""
        base_learner = unwrap_distributed_module(agent_model)
        assert base_learner is not None
        infer_learner = (
            agent_model.module
            if isinstance(agent_model, torch.nn.parallel.DistributedDataParallel)
            else agent_model
        )
        if self._learner_runner is None or self._learner_runner.base_agent is not base_learner:
            self._learner_runner = _PooledPolicyRunner(
                name = "learner",
                agent = base_learner,
                device = self.device,
                game = self.game,
                amp_dtype = self._rollout_amp_dtype,
                use_compile = self._use_compile,
                compiled_agent = infer_learner if (infer_learner is not base_learner) else None,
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
        use_packed_fast = (
            self._on_tpu
            and use_vocab
            and self._num_tokens <= 255
            and hasattr(self.game.EnvBatch, "step_packed")
            and callable(getattr(opponent.base_agent, "_use_action_vocab", None))
            and opponent.base_agent._use_action_vocab()
            and int(collect_batch_size) >= 2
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

        role_key = str(trainable_role or "all").strip().lower()
        if role_key == "landlord":
            n_ll = int(collect_batch_size)
            n_ps = 0
        elif role_key == "peasant":
            n_ll = 0
            n_ps = int(collect_batch_size)
        else:
            n_ll = int(collect_batch_size) // 2
            n_ps = int(collect_batch_size) - n_ll

        try:
            if use_packed_fast:
                cpu_batch, w_ll, g_ll, w_ps, g_ps = self._collect_packed_tpu(
                    learner = self._learner_runner,
                    opponent = opponent,
                    n_ll = n_ll,
                    n_ps = n_ps,
                    buffer_config = buffer_config,
                )
            else:
                if n_ll > 0:
                    td_ll, w_ll, g_ll = self._collect_role_half(
                        learner = self._learner_runner,
                        opponent = opponent,
                        learner_is_landlord = True,
                        num_games = n_ll,
                        buffer_config = buffer_config,
                    )
                else:
                    td_ll = None
                    w_ll = np.empty(0, dtype = np.float64)
                    g_ll = np.empty(0, dtype = np.float64)
                if n_ps > 0:
                    td_ps, w_ps, g_ps = self._collect_role_half(
                        learner = self._learner_runner,
                        opponent = opponent,
                        learner_is_landlord = False,
                        num_games = n_ps,
                        buffer_config = buffer_config,
                    )
                else:
                    td_ps = None
                    w_ps = np.empty(0, dtype = np.float64)
                    g_ps = np.empty(0, dtype = np.float64)
                if td_ll is not None and td_ps is not None:
                    cpu_batch = TensorDict(
                        {k: torch.cat([td_ll[k], td_ps[k]], dim = 0) for k in td_ll.keys()},
                        batch_size = [n_ll + n_ps],
                    )
                elif td_ll is not None:
                    cpu_batch = td_ll
                else:
                    assert td_ps is not None
                    cpu_batch = td_ps
        finally:
            self._learner_runner.clear_vocab_cache()
            opponent.clear_vocab_cache()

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
        elif self._on_tpu and host_transfer.device.type == "cpu":
            dev_batch = transfer_tensordict_packed(host_transfer, self.device)
        else:
            dev_batch = host_transfer.to(self.device)
        if buffer_config.compact and not self._on_tpu:
            for k in ("obs_tokens", "avail_tokens", "player_ids", "action_taken"):
                if k in dev_batch.keys() and dev_batch[k].dtype != torch.long:
                    dev_batch.set(k, dev_batch[k].to(dtype = torch.long))

        if w_ll.size and w_ps.size:
            role_avg_wp = 0.5 * (float(w_ll.mean()) + float(w_ps.mean()))
            role_avg_adp = 0.5 * (float(g_ll.mean()) + float(g_ps.mean()))
        elif w_ll.size:
            role_avg_wp = float(w_ll.mean())
            role_avg_adp = float(g_ll.mean())
        elif w_ps.size:
            role_avg_wp = float(w_ps.mean())
            role_avg_adp = float(g_ps.mean())
        else:
            role_avg_wp = 0.5
            role_avg_adp = 0.0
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
