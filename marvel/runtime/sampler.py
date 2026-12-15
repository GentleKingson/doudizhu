from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch
from marvel.model.tensordict import TensorDict

from marvel.buffer import (
    BufferConfig,
    FieldSpecLike,
    TrajectoryBuffer,
    select_dynamic_seq_len,
    select_seq_bucket,
    slice_rollout_dynamic,
    slice_rollout_to_bucket,
    supports_bitpacked_channels,
    trajectory_field_specs,
    transfer_tensordict_packed,
)
from marvel.device import autocast_context, is_tpu_device, parse_amp_dtype
from marvel.env_batch import EnvStepBatch
from marvel.model import KVCache
from marvel.model.action_vocab import build_doudizhu_action_vocab
from marvel.utils import unwrap_distributed_module


@dataclass(frozen = True)
class SamplerConfig:
    """Configuration subset required by the sampler and trajectory buffers."""

    game: Any
    device: torch.device | str
    rollout_batch_size: int
    collect_batch_size: int
    sampling_temperature: float = 1.0
    cache_dtype: torch.dtype | None = None
    field_specs: Optional[Mapping[str, FieldSpecLike]] = None
    env_seed: int | None = 0
    state_logger: Optional[Callable[[Any, int], None]] = None
    buffer_device: torch.device | str | None = None
    amp_dtype: str | torch.dtype | None = None
    rollout_amp_dtype: str | torch.dtype | None = None
    seq_buckets: tuple[int, ...] = ()
    dynamic_seq_slice: bool = False
    dynamic_seq_align: int = 8
    dynamic_seq_min_len: int = 16
    rollout_streams: int = 1
    use_action_vocab: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", torch.device(self.device))
        resolved_buf_dev = self.device if self.buffer_device is None else torch.device(self.buffer_device)
        object.__setattr__(self, "buffer_device", resolved_buf_dev)
        temperature = float(self.sampling_temperature)
        if not math.isfinite(temperature):
            raise ValueError("sampling_temperature must be finite.")
        if self.field_specs is None:
            include_ids = build_doudizhu_action_vocab(self.game) is not None
            specs = trajectory_field_specs(self.game, include_action_ids = include_ids)
            object.__setattr__(self, "field_specs", specs)


class Sampler:
    """Collect trajectories from the environment and manage commit/no-commit rollout modes."""

    def __init__(
        self,
        *,
        config: SamplerConfig,
        envs: Any | None = None,
        rollout_buffer: TrajectoryBuffer | None = None,
        parsed_envs_step: EnvStepBatch | None = None,
    ) -> None:
        self.config = config
        self.game = config.game
        self.device = config.device
        self.buffer_device = torch.device(config.buffer_device) if config.buffer_device is not None else self.device
        self._amp_dtype = parse_amp_dtype(config.amp_dtype)
        raw_rollout_amp = config.rollout_amp_dtype
        if raw_rollout_amp is None or (isinstance(raw_rollout_amp, str) and raw_rollout_amp.strip().lower() in {"", "auto"}):
            self._rollout_amp_dtype = self._amp_dtype
        else:
            self._rollout_amp_dtype = parse_amp_dtype(raw_rollout_amp)
        self._cache_dtype = config.cache_dtype or self._rollout_amp_dtype
        self._sampling_temperature = float(config.sampling_temperature)
        self._env_seed = config.env_seed
        self._on_tpu = is_tpu_device(self.device)
        self._on_cuda = self.device.type == "cuda"
        self._seq_buckets = tuple(config.seq_buckets) if (self._on_tpu or self._on_cuda) else ()
        self._dynamic_seq_slice = bool(config.dynamic_seq_slice) and (not self._on_tpu) and (not self._seq_buckets)
        self._dynamic_seq_align = max(1, int(config.dynamic_seq_align))
        self._dynamic_seq_min_len = max(1, int(config.dynamic_seq_min_len))

        def game_attr(name: str) -> int:
            if hasattr(self.game, name):
                return int(getattr(self.game, name))
            upper_name = name.upper()
            if hasattr(self.game, upper_name):
                return int(getattr(self.game, upper_name))
            raise AttributeError(f"Game module missing expected attribute '{name}'/'{upper_name}'.")

        self.T = game_attr("max_game_horizon")
        self._kv_ctx_len = (
            int(max(self._seq_buckets))
            if (self._on_tpu and self._seq_buckets and 0 < int(max(self._seq_buckets)) < self.T)
            else self.T
        )
        self.P = game_attr("num_players")
        self.A = game_attr("max_available_actions")
        self.L_obs = game_attr("max_observation_tokens")
        self.C = game_attr("num_channels")
        self._num_tokens = game_attr("num_tokens")
        self.rollout_batch_size = config.rollout_batch_size
        self.collect_batch_size = config.collect_batch_size
        if self.collect_batch_size < 0:
            raise ValueError("collect_batch_size must be non-negative.")
        self._use_commit_buffer = self.collect_batch_size > 0

        self._action_vocab_spec = build_doudizhu_action_vocab(self.game)
        self._action_vocab_num_tokens = (
            self._num_tokens if self._action_vocab_spec is not None else None
        )
        self._use_action_vocab = (
            bool(config.use_action_vocab)
            if config.use_action_vocab is not None
            else (self._on_tpu and self._action_vocab_spec is not None)
        ) and (self._action_vocab_spec is not None)

        self._use_packed_env = (
            envs is None
            and parsed_envs_step is None
            and rollout_buffer is None
            and self.buffer_device.type == "cpu"
            and self._use_action_vocab
            and self._action_vocab_spec is not None
            and self._num_tokens <= 255
            and hasattr(self.game.EnvBatch, "step_packed")
        )
        self._use_packed_tpu_step = self._use_packed_env and (self._on_tpu or self._on_cuda)
        self._use_packed_device_step = self._use_packed_tpu_step
        self._pack_channels_bits = self._use_packed_tpu_step and supports_bitpacked_channels(self.game)
        self._ch_dim = (self.C // 8) if self._pack_channels_bits else self.C
        self._pkt_off_reset = self.A * 4 + self.A * 2 + 1

        self._rollout_streams = (
            2
            if (
                self._use_packed_tpu_step
                and self._use_commit_buffer
                and int(config.rollout_streams) >= 2
                and self.rollout_batch_size >= 64
                and (self.rollout_batch_size % 2 == 0)
                and config.state_logger is None
            )
            else 1
        )
        self._stream_pinned_pkts: list[torch.Tensor | None] = [None] * self._rollout_streams

        specs = dict(config.field_specs)
        compact_host_buffers = (self.buffer_device != self.device) and self._on_tpu
        if self._use_packed_env:
            packed_keys = (
                "obs_tokens",
                "obs_channels",
                "player_ids",
                "avail_action_ids",
                "avail_weights",
                "avail_is_commit",
                "avail_probs",
                "action_taken",
                "rewards",
                "is_terminal",
            )
            specs = trajectory_field_specs(
                self.game,
                compact = True,
                keys = packed_keys,
                include_action_ids = True,
                pack_channels_bits = self._pack_channels_bits,
            )
            compact_host_buffers = True
        elif compact_host_buffers:
            specs = trajectory_field_specs(
                self.game,
                compact = True,
                include_action_ids = self._action_vocab_spec is not None,
            )
        elif self._action_vocab_spec is not None and "avail_action_ids" not in specs:
            specs["avail_action_ids"] = trajectory_field_specs(
                self.game,
                include_action_ids = True,
                keys = ("avail_action_ids",),
            )["avail_action_ids"]

        buffer_config = BufferConfig(
            game = self.game,
            device = self.buffer_device,
            field_specs = specs,
            compact = compact_host_buffers,
        )
        self._buffer_config = buffer_config

        class _EnvDeviceCfg:
            def __init__(self, device: torch.device, vocab_spec: Any, num_tokens: int | None) -> None:
                self.device = device
                self.action_vocab_spec = vocab_spec
                self.action_vocab_num_tokens = num_tokens

        self._env_step_cfg = _EnvDeviceCfg(
            self.buffer_device,
            self._action_vocab_spec,
            self._action_vocab_num_tokens,
        )
        self.last_collect_batch_cpu: TensorDict | None = None

        seed = self._env_seed if self._env_seed is not None else 0
        self._cpu_worker: ThreadPoolExecutor | None = None
        self._stream_batch = self.rollout_batch_size // self._rollout_streams
        self._stream_envs: list[Any] = []
        self._stream_buffers: list[TrajectoryBuffer] = []
        self._stream_steps: list[EnvStepBatch] = []
        self._stream_pending_kv_reset: list[np.ndarray | None] = []
        self._stream_kvs: list[KVCache | None] = []
        self._stream_reset_masks_full: list[torch.Tensor | None] = []
        self._stream_range = torch.arange(
            self._stream_batch,
            dtype = torch.long,
            device = self.buffer_device,
        )

        if self._rollout_streams == 2:
            for s_idx in range(2):
                env_s = self.game.EnvBatch(self._stream_batch)
                self._configure_packed_envs(env_s)
                packed_s = env_s.reset_packed(
                    seed + s_idx * 1000003,
                    pack_channels_bits = self._pack_channels_bits,
                    obs_tokens_u8 = True,
                    include_avail_tokens = False,
                    build_tpu_packet = self._use_packed_tpu_step,
                )
                self._stream_envs.append(env_s)
                self._stream_steps.append(EnvStepBatch.from_packed_dict(packed_s, self.buffer_device))
                self._stream_buffers.append(TrajectoryBuffer(self._stream_batch, buffer_config))
                self._stream_pending_kv_reset.append(np.zeros(self._stream_batch, dtype = np.uint8))
                self._stream_kvs.append(None)
                self._stream_reset_masks_full.append(None)
            self._cpu_worker = ThreadPoolExecutor(max_workers = 1)
            self.envs = self._stream_envs[0]
            self.parsed_envs_step = self._stream_steps[0]
            self.rollout_buffer = self._stream_buffers[0]
        else:
            self.envs = envs if envs is not None else self.game.EnvBatch(self.rollout_batch_size)
            if self._use_packed_env:
                self._configure_packed_envs(self.envs)
                packed = self.envs.reset_packed(
                    seed,
                    pack_channels_bits = self._pack_channels_bits,
                    obs_tokens_u8 = True,
                    include_avail_tokens = False,
                    build_tpu_packet = self._use_packed_tpu_step,
                )
                parsed_envs_step = EnvStepBatch.from_packed_dict(packed, self.buffer_device)
            elif parsed_envs_step is None:
                reset_result = self.envs.reset(seed)
                parsed_envs_step = EnvStepBatch.from_env_step(reset_result, self._env_step_cfg)
            self.parsed_envs_step = parsed_envs_step
            self.rollout_buffer = rollout_buffer or TrajectoryBuffer(
                self.rollout_batch_size,
                buffer_config,
            )
            self._stream_envs = [self.envs]
            self._stream_steps = [self.parsed_envs_step]
            self._stream_buffers = [self.rollout_buffer]
            self._stream_pending_kv_reset = [
                np.zeros(self.rollout_batch_size, dtype = np.uint8) if self._use_packed_tpu_step else None
            ]
            self._stream_kvs = [None]
            self._stream_reset_masks_full = [None]

        self.commit_buffer: TrajectoryBuffer | None = None
        self._commit_cap = self.rollout_batch_size + self.collect_batch_size
        self._commit_head = 0
        self._commit_tail = 0
        if self._use_commit_buffer:
            self.commit_buffer = TrajectoryBuffer(
                self._commit_cap,
                buffer_config,
            )

        self.commit_buffer_size = 0
        self.total_env_steps = 0
        self.total_game_steps = 0
        self.last_step_rewards: torch.Tensor | None = None
        self.last_step_is_terminal: torch.Tensor | None = None

        self.agent_kv: KVCache | None = None
        self._reset_mask_full: torch.Tensor | None = None
        self._rebuild_chunk_kv: KVCache | None = None
        self._micro_buffer_range = torch.arange(
            self.rollout_batch_size,
            dtype = torch.long,
            device = self.buffer_device,
        )
        self._ones_step_device = torch.ones(
            self.rollout_batch_size,
            dtype = torch.long,
            device = self.device,
        )

    def close(self) -> None:
        if self._cpu_worker is not None:
            self._cpu_worker.shutdown(wait = True)
            self._cpu_worker = None

    def _configure_packed_envs(self, env_batch: Any) -> None:
        assert self._action_vocab_spec is not None
        assert self._action_vocab_num_tokens is not None
        slot_luts = [t.detach().cpu().to(dtype = torch.int32).tolist() for t in self._action_vocab_spec.slot_luts]
        strides = [int(s) for s in self._action_vocab_spec.strides]
        flat_table = self._action_vocab_spec.flat_table.detach().cpu().numpy().astype(np.int16, copy = False)
        env_batch.set_action_vocab_lut(slot_luts, strides, flat_table, int(self._action_vocab_num_tokens))

    def prepare_agent_cache(self, *, agent_model: Any) -> None:
        """Ensure the decoder KV cache is initialized and aligned with rollout history."""
        with torch.inference_mode():
            self._ensure_agent_cache(agent_model)
            self._rebuild_agent_cache(agent_model)

    @staticmethod
    def _unwrap_ddp_only(agent_model: Any) -> Any:
        """Bypass DistributedDataParallel wrapper during inference_mode while preserving torch.compile."""
        if isinstance(agent_model, torch.nn.parallel.DistributedDataParallel):
            return agent_model.module
        return agent_model

    def _maybe_grow_kv_ctx_len(self, agent_model: Any, s_idx: int) -> None:
        """Losslessly expand KVCache to full horizon T if any active episode approaches _kv_ctx_len."""
        if self._kv_ctx_len >= self.T:
            return
        buf = self._stream_buffers[s_idx]
        if int(buf["num_steps"].max().item()) >= self._kv_ctx_len - 1:
            self._kv_ctx_len = self.T
            self._ensure_agent_cache(agent_model)
            self._rebuild_agent_cache(agent_model)

    def _tpu_decode_stream(self, agent_model: Any, s_idx: int) -> torch.Tensor:
        """Run single-transfer packed T=1 decode on TPU/CUDA for stream *s_idx* and return host avail_probs."""
        self._maybe_grow_kv_ctx_len(agent_model, s_idx)
        parsed = self._stream_steps[s_idx]
        kv_cache = self._stream_kvs[s_idx]
        pending_reset = self._stream_pending_kv_reset[s_idx]
        assert kv_cache is not None
        assert parsed.tpu_packet is not None
        assert pending_reset is not None

        pkt = parsed.tpu_packet
        pkt[:, self._pkt_off_reset] = pending_reset
        pending_reset.fill(0)
        pkt_t = torch.from_numpy(pkt)
        if self._on_cuda:
            pin_buf = self._stream_pinned_pkts[s_idx]
            if pin_buf is None or pin_buf.shape != pkt_t.shape:
                pin_buf = torch.empty(pkt_t.shape, dtype = pkt_t.dtype, pin_memory = True)
                self._stream_pinned_pkts[s_idx] = pin_buf
            pin_buf.copy_(pkt_t)
            pkt_dev = pin_buf.to(self.device, non_blocking = True)
        else:
            pkt_dev = pkt_t.to(self.device)
        infer_agent = self._unwrap_ddp_only(agent_model)
        with autocast_context(self.device, amp_dtype = self._rollout_amp_dtype):
            per_env_output = infer_agent(
                rollout = None,
                use_cache = True,
                past_key_values = kv_cache,
                packed_step = pkt_dev,
                packed_num_actions = self.A,
                packed_obs_tokens = self.L_obs,
                packed_channel_dim = self._ch_dim,
            )
        avail_probs = per_env_output.avail_probs.squeeze(1)
        if avail_probs.dtype != torch.float32:
            avail_probs = avail_probs.float()
        if avail_probs.device != self.buffer_device:
            avail_probs = avail_probs.to(device = self.buffer_device)
        return avail_probs

    def _sample_actions(
        self,
        avail_probs: torch.Tensor,
        parsed_step: EnvStepBatch,
        forced_action_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_n = int(avail_probs.shape[0])
        if forced_action_indices is not None:
            forced = forced_action_indices.to(dtype = torch.long, device = self.buffer_device)
            if tuple(forced.shape) != (batch_n,):
                raise ValueError(
                    "forced_action_indices must have shape [rollout_batch_size]: "
                    f"expected {(batch_n,)}, got {tuple(forced.shape)}."
                )
            action_taken = forced
        elif self._sampling_temperature == 1.0:
            # Fast path for standard temp=1.0 RL rollouts: Agent.forward already outputs exact
            # masked prior-preserving softmax probabilities, avoiding log/log_prior/softmax on CPU.
            action_taken = torch.multinomial(avail_probs.clamp(min = 0.0), 1).squeeze(1)
        else:
            avail_weights_f = parsed_step["avail_weights"].float()
            avail_mask = avail_weights_f > 0
            log_probs = avail_probs.clamp(min = 1e-9).log()
            log_prior = avail_weights_f.clamp(min = 1e-9).log()
            raw_logits = log_probs - log_prior
            neg_inf = torch.finfo(raw_logits.dtype).min
            if self._sampling_temperature <= 0.0:
                action_taken = torch.argmax(raw_logits.masked_fill(~avail_mask, neg_inf), dim = 1)
            else:
                scaled_logits = (
                    raw_logits / self._sampling_temperature + log_prior
                ).masked_fill(~avail_mask, neg_inf)
                sampling_probs = torch.softmax(scaled_logits, dim = 1)
                action_taken = torch.multinomial(sampling_probs, 1).squeeze(1)

        player_ids_step = parsed_step["player_ids"]
        chance_mask = player_ids_step < 0
        avail_probs_used = avail_probs
        if bool(chance_mask.any().item()):
            chance_weights = parsed_step["avail_weights"].float()
            sampled = torch.multinomial(chance_weights[chance_mask], 1).squeeze(1)
            action_taken = action_taken.clone()
            action_taken[chance_mask] = sampled
            norm = chance_weights[chance_mask].sum(dim = 1, keepdim = True).clamp(min = 1e-9)
            avail_probs_used = avail_probs.clone()
            avail_probs_used[chance_mask] = chance_weights[chance_mask] / norm

        return action_taken, avail_probs_used

    def _append_done_to_commit_ring(self, rollout_buf: TrajectoryBuffer, done_idx: torch.Tensor) -> None:
        if self.commit_buffer is None:
            return
        num_done = int(done_idx.numel())
        if num_done == 0:
            return
        cap = self._commit_cap
        tail = self._commit_tail
        first = min(num_done, cap - tail)
        src_storage = rollout_buf.storage
        dst_storage = self.commit_buffer.storage
        if first == num_done:
            dst_slice = slice(tail, tail + num_done)
            for key in dst_storage.keys():
                dst_storage[key][dst_slice] = src_storage[key].index_select(0, done_idx)
        else:
            idx_a = done_idx[:first]
            idx_b = done_idx[first:]
            rem = num_done - first
            for key in dst_storage.keys():
                dst_storage[key][tail:cap] = src_storage[key].index_select(0, idx_a)
                dst_storage[key][0:rem] = src_storage[key].index_select(0, idx_b)
        self._commit_tail = (tail + num_done) % cap
        self.commit_buffer_size += num_done

    def _take_from_commit_ring(self, count: int) -> TensorDict:
        assert self.commit_buffer is not None
        if count > self.commit_buffer_size:
            raise ValueError("Cannot take more trajectories than are stored in the commit buffer.")
        cap = self._commit_cap
        head = self._commit_head
        storage = self.commit_buffer.storage
        if head + count <= cap:
            batch = self.commit_buffer[head : head + count].clone()
        else:
            first = cap - head
            rem = count - first
            fields = {
                key: torch.cat([storage[key][head:cap], storage[key][0:rem]], dim = 0)
                for key in storage.keys()
            }
            batch = TensorDict(fields, batch_size = [count], device = self.buffer_device)
        self._commit_head = (head + count) % cap
        self.commit_buffer_size -= count
        return batch

    def _cpu_step_stream(self, s_idx: int, avail_probs: torch.Tensor) -> None:
        """Sample actions, step C++ packed envs, accumulate buffer, and commit done games for stream *s_idx*."""
        parsed = self._stream_steps[s_idx]
        env_batch = self._stream_envs[s_idx]
        buf = self._stream_buffers[s_idx]
        pending_reset = self._stream_pending_kv_reset[s_idx]
        assert pending_reset is not None

        self.total_env_steps += self._stream_batch
        action_taken, avail_probs_used = self._sample_actions(avail_probs, parsed)
        action_is_commit = parsed["avail_is_commit"][self._stream_range, action_taken]
        self.total_game_steps += int(action_is_commit.sum().item())

        parsed.record_agent_outputs(
            avail_probs = avail_probs_used,
            action_taken = action_taken,
        )
        act_idx_np = action_taken.numpy().astype(np.int32, copy = False)
        next_packed = env_batch.step_packed(
            act_idx_np,
            pack_channels_bits = self._pack_channels_bits,
            obs_tokens_u8 = True,
            include_avail_tokens = False,
            build_tpu_packet = self._use_packed_tpu_step,
        )
        next_parsed = EnvStepBatch.from_packed_dict(next_packed, self.buffer_device)
        outcome = next_parsed.outcome
        step_done_mask = outcome["is_terminal"].to(dtype = torch.bool)

        transition = parsed.build_transition(outcome)
        buf.add_step(self._stream_range, transition)
        if bool(step_done_mask.any().item()):
            done_idx = step_done_mask.nonzero(as_tuple = False).squeeze(-1)
            self._append_done_to_commit_ring(buf, done_idx)
            buf.reset(step_done_mask)
            pending_reset[done_idx.numpy()] = 1

        self._stream_steps[s_idx] = next_parsed
        if s_idx == 0:
            self.parsed_envs_step = next_parsed

    def collect(
        self,
        *,
        agent_model: Any,
    ) -> TensorDict:
        """Roll out trajectories until `collect_batch_size` games finish and return that batch."""
        if not self._use_commit_buffer or self.commit_buffer is None:
            raise RuntimeError(
                "Sampler.collect() requires collect_batch_size > 0 (commit mode). "
                "Use rollout_step() and read sampler.envs/parsed_envs_step directly in no-commit mode."
            )
        base_agent = unwrap_distributed_module(agent_model)
        infer_agent = self._unwrap_ddp_only(agent_model)
        refresh_vocab = getattr(base_agent, "refresh_action_vocab_cache", None)
        clear_vocab = getattr(base_agent, "clear_action_vocab_cache", None)
        try:
            with torch.inference_mode():
                if callable(refresh_vocab):
                    with autocast_context(self.device, amp_dtype = self._rollout_amp_dtype):
                        refresh_vocab()
                self.prepare_agent_cache(agent_model = infer_agent)
                if self._rollout_streams == 2 and self._cpu_worker is not None:
                    if self.commit_buffer_size < self.collect_batch_size:
                        # Ping-pong double-buffered async rollout: overlap TPU/CUDA decode of Stream B
                        # with CPU sampling + C++ OpenMP step_packed + buffer commit of Stream A!
                        probs_0 = self._tpu_decode_stream(infer_agent, 0)
                        fut_0 = self._cpu_worker.submit(self._cpu_step_stream, 0, probs_0)
                        while True:
                            probs_1 = self._tpu_decode_stream(infer_agent, 1)
                            fut_0.result()
                            if self.commit_buffer_size >= self.collect_batch_size:
                                self._cpu_step_stream(1, probs_1)
                                break
                            fut_1 = self._cpu_worker.submit(self._cpu_step_stream, 1, probs_1)
                            probs_0 = self._tpu_decode_stream(infer_agent, 0)
                            fut_1.result()
                            if self.commit_buffer_size >= self.collect_batch_size:
                                self._cpu_step_stream(0, probs_0)
                                break
                            fut_0 = self._cpu_worker.submit(self._cpu_step_stream, 0, probs_0)
                else:
                    while self.commit_buffer_size < self.collect_batch_size:
                        self.rollout_step(agent_model = infer_agent, sync_step_outputs_to_device = False)
        finally:
            if callable(clear_vocab):
                clear_vocab()
            if self._on_tpu:
                for kv in self._stream_kvs:
                    if kv is not None:
                        kv.release_buffers()
                if self._rebuild_chunk_kv is not None:
                    self._rebuild_chunk_kv.release_buffers()

        collect_batch = self._take_from_commit_ring(self.collect_batch_size)
        if collect_batch.device != self.device:
            # Keep a reference to the full-horizon host CPU copy so VRPOTrainer can insert directly
            # into a CPU replay buffer without a redundant device->host copy.
            self.last_collect_batch_cpu = collect_batch
            transfer_keys = tuple(collect_batch.keys())
            if (
                (self._on_tpu or self._on_cuda)
                and "avail_action_ids" in collect_batch.keys()
                and callable(getattr(base_agent, "_use_action_vocab", None))
                and base_agent._use_action_vocab()
            ):
                transfer_keys = tuple(
                    k for k in transfer_keys if k not in {"avail_tokens", "avail_is_commit", "is_terminal"}
                )
            host_transfer = collect_batch.select(*transfer_keys)
            if self._seq_buckets:
                # Slice to static T-bucket (e.g. T=128) on CPU BEFORE H2D transfer (1.38x less PCIe + 2.95x faster decoder!).
                host_transfer = slice_rollout_to_bucket(
                    host_transfer,
                    horizon = self.T,
                    bucket_lens = self._seq_buckets,
                )
            elif self._dynamic_seq_slice:
                host_transfer = slice_rollout_dynamic(
                    host_transfer,
                    horizon = self.T,
                    align = self._dynamic_seq_align,
                    min_len = self._dynamic_seq_min_len,
                )
            if self._on_cuda and host_transfer.device.type == "cpu":
                collect_batch = host_transfer.pin_memory().to(self.device, non_blocking = True)
            elif self._on_tpu and host_transfer.device.type == "cpu":
                collect_batch = transfer_tensordict_packed(host_transfer, self.device)
            else:
                collect_batch = host_transfer.to(self.device)
            if self._buffer_config.compact and not self._on_tpu:
                for k in ("obs_tokens", "avail_tokens", "player_ids", "action_taken"):
                    if k in collect_batch.keys() and collect_batch[k].dtype != torch.long:
                        collect_batch.set(k, collect_batch[k].to(dtype = torch.long))
        else:
            self.last_collect_batch_cpu = None
        return collect_batch

    def consume(self, batch_size: int) -> None:
        """Drop the oldest `batch_size` trajectories from the commit buffer."""
        if self.commit_buffer is None:
            raise RuntimeError("consume() is unavailable when collect_batch_size == 0.")
        if batch_size <= 0:
            return
        if batch_size > self.commit_buffer_size:
            raise ValueError("Cannot consume more trajectories than are stored in the commit buffer.")
        self._commit_head = (self._commit_head + batch_size) % self._commit_cap
        self.commit_buffer_size -= batch_size

    def _allocate_kv(self, agent_model: Any, batch_envs: int) -> tuple[KVCache, torch.Tensor]:
        decoder_config = agent_model.decoder.config
        kv_heads = (
            decoder_config.num_key_value_heads
            if decoder_config.num_key_value_heads is not None
            else decoder_config.num_attention_heads
        )
        head_dim = decoder_config.hidden_size // decoder_config.num_attention_heads
        cache_dtype = self._cache_dtype or next(agent_model.parameters()).dtype
        player_batch_size = batch_envs * self.P
        kv = KVCache(
            agent_model.decoder_n_layers,
            player_batch_size,
            max_ctx_len = self._kv_ctx_len,
            num_heads = kv_heads,
            head_dim = head_dim,
            value_heads = kv_heads,
            value_head_dim = head_dim,
            dtype = cache_dtype,
            device = self.device,
            sliding_window = False,
        )
        reset_mask_full = torch.ones(
            kv.batch_size,
            dtype = torch.bool,
            device = self.device,
        )
        return kv, reset_mask_full

    def _ensure_agent_cache(self, agent_model: Any) -> None:
        agent_model = unwrap_distributed_module(agent_model)
        if agent_model is None:
            raise TypeError("agent_model must be a torch.nn.Module.")
        decoder_config = agent_model.decoder.config
        kv_heads = (
            decoder_config.num_key_value_heads
            if decoder_config.num_key_value_heads is not None
            else decoder_config.num_attention_heads
        )
        head_dim = decoder_config.hidden_size // decoder_config.num_attention_heads
        expected_layers = int(agent_model.decoder_n_layers)
        expected_batch = self._stream_batch * self.P
        for s_idx in range(self._rollout_streams):
            kv = self._stream_kvs[s_idx]
            if (
                kv is not None
                and kv.batch_size == expected_batch
                and kv.max_ctx_len == self._kv_ctx_len
                and kv.n_layers == expected_layers
                and kv.num_heads == int(kv_heads)
                and kv.head_dim == int(head_dim)
            ):
                kv.ensure_buffers()
                continue
            # Release any mismatched cache before allocating a new shape to avoid peak HBM doubling.
            self._stream_kvs[s_idx] = None
            self._stream_reset_masks_full[s_idx] = None
            if s_idx == 0:
                self.agent_kv = None
                self._reset_mask_full = None
            new_kv, reset_mask = self._allocate_kv(agent_model, self._stream_batch)
            self._stream_kvs[s_idx] = new_kv
            self._stream_reset_masks_full[s_idx] = reset_mask
        self.agent_kv = self._stream_kvs[0]
        self._reset_mask_full = self._stream_reset_masks_full[0]

    def _rebuild_single_cache(self, agent_model: Any, s_idx: int) -> None:
        kv = self._stream_kvs[s_idx]
        reset_mask = self._stream_reset_masks_full[s_idx]
        buf = self._stream_buffers[s_idx]
        pending_reset = self._stream_pending_kv_reset[s_idx]
        if kv is None or reset_mask is None:
            raise RuntimeError("Agent KV cache must be initialized before rebuilding.")
        kv.reset(reset_mask)
        if pending_reset is not None:
            pending_reset.fill(0)

        num_steps = buf["num_steps"]
        if not torch.any(num_steps > 0):
            return
        if int(num_steps.max().item()) >= self._kv_ctx_len and self._kv_ctx_len < self.T:
            self._kv_ctx_len = self.T
            self._ensure_agent_cache(agent_model)
            kv = self._stream_kvs[s_idx]
            reset_mask = self._stream_reset_masks_full[s_idx]
            assert kv is not None and reset_mask is not None
            kv.reset(reset_mask)

        if self._seq_buckets:
            target_t = select_seq_bucket(num_steps, horizon = self.T, bucket_lens = self._seq_buckets)
        elif self._dynamic_seq_slice:
            target_t = select_dynamic_seq_len(
                num_steps,
                horizon = self.T,
                align = self._dynamic_seq_align,
                min_len = 1,
            )
        else:
            target_t = self.T
        obs_tok_src = buf["obs_tokens"]
        if target_t < int(obs_tok_src.shape[1]):
            obs_tok_src = obs_tok_src[:, :target_t].contiguous()
        if self._on_cuda and obs_tok_src.device.type == "cpu":
            obs_tok_rebuild = obs_tok_src.pin_memory().to(self.device, non_blocking = True)
            num_steps_dev = num_steps.pin_memory().to(self.device, non_blocking = True)
        else:
            obs_tok_rebuild = obs_tok_src.to(self.device)
            num_steps_dev = num_steps.to(self.device)
        if not self._on_tpu and obs_tok_rebuild.dtype != torch.long:
            obs_tok_rebuild = obs_tok_rebuild.to(dtype = torch.long)
        infer_agent = self._unwrap_ddp_only(agent_model)
        # On TPU, full-sequence prefill for large stream batches (>256 envs, e.g. R=1024)
        # builds [stream_batch*P, H, T, T] attention scores that spill 16 MiB VMEM.
        # Chunking prefill into static 128-env slices avoids VMEM spill with exact KV parity.
        rebuild_chunk_envs = 128
        if self._on_tpu and self._stream_batch > 256 and (self._stream_batch % rebuild_chunk_envs == 0):
            base_agent = unwrap_distributed_module(agent_model)
            chunk_kv = self._rebuild_chunk_kv
            expected_chunk_batch = rebuild_chunk_envs * self.P
            if (
                chunk_kv is None
                or chunk_kv.batch_size != expected_chunk_batch
                or chunk_kv.max_ctx_len != self._kv_ctx_len
                or chunk_kv.n_layers != kv.n_layers
            ):
                self._rebuild_chunk_kv = None
                chunk_kv, _ = self._allocate_kv(base_agent, rebuild_chunk_envs)
                self._rebuild_chunk_kv = chunk_kv
            else:
                chunk_kv.ensure_buffers()
            n_layers = kv.n_layers
            k_chunks: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
            v_chunks: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
            with autocast_context(self.device, amp_dtype = self._rollout_amp_dtype):
                for b0 in range(0, self._stream_batch, rebuild_chunk_envs):
                    b1 = b0 + rebuild_chunk_envs
                    # Clone slices so storage_offset == 0 (single compiled graph across all chunks).
                    c_ns = num_steps_dev[b0:b1].clone() if b0 > 0 else num_steps_dev[b0:b1]
                    c_obs = obs_tok_rebuild[b0:b1].clone() if b0 > 0 else obs_tok_rebuild[b0:b1]
                    chunk_rollout = TensorDict(
                        {
                            "num_steps": c_ns,
                            "obs_tokens": c_obs,
                        },
                        batch_size = [rebuild_chunk_envs],
                        device = self.device,
                    )
                    infer_agent(
                        rollout = chunk_rollout,
                        use_cache = True,
                        past_key_values = chunk_kv,
                        cache_only = True,
                    )
                    for l_idx in range(n_layers):
                        k_chunks[l_idx].append(chunk_kv.key_cache[l_idx][:, :, :target_t, :].clone())
                        v_chunks[l_idx].append(chunk_kv.value_cache[l_idx][:, :, :target_t, :].clone())
            for l_idx in range(n_layers):
                kv.key_cache[l_idx][:, :, :target_t, :].copy_(torch.cat(k_chunks[l_idx], dim = 0))
                kv.value_cache[l_idx][:, :, :target_t, :].copy_(torch.cat(v_chunks[l_idx], dim = 0))
            kv.set_lengths(num_steps_dev.repeat_interleave(self.P))
            return

        rollout = TensorDict(
            {
                "num_steps": num_steps_dev,
                "obs_tokens": obs_tok_rebuild,
            },
            batch_size = [self._stream_batch],
            device = self.device,
        )
        with autocast_context(self.device, amp_dtype = self._rollout_amp_dtype):
            infer_agent(
                rollout = rollout,
                use_cache = True,
                past_key_values = kv,
                cache_only = True,
            )

    def _rebuild_agent_cache(self, agent_model: Any) -> None:
        """Reconstruct the decoder KV cache(s) from partial trajectories."""
        for s_idx in range(self._rollout_streams):
            self._rebuild_single_cache(agent_model, s_idx)

    def _commit_done(self, mask: torch.Tensor) -> None:
        mask_buf = mask.to(dtype = torch.bool, device = self.buffer_device)
        if self.agent_kv is None:
            raise RuntimeError("Agent KV cache must be initialized before committing rollouts.")

        done_idx = mask_buf.nonzero(as_tuple = False).squeeze(-1)
        if self.commit_buffer is not None:
            self._append_done_to_commit_ring(self.rollout_buffer, done_idx)

        self.rollout_buffer.reset(mask_buf)
        pending_reset = self._stream_pending_kv_reset[0]
        if pending_reset is not None:
            pending_reset[done_idx.numpy()] = 1
        else:
            mask_dev = mask_buf if self.buffer_device == self.device else mask_buf.to(device = self.device)
            self.agent_kv.reset(mask_dev.repeat_interleave(self.P))

    def rollout_step(
        self,
        *,
        agent_model: Any,
        forced_action_indices: torch.Tensor | None = None,
        sync_step_outputs_to_device: bool = True,
    ) -> torch.Tensor:
        """Advance environments by one step and return the per-env is_terminal mask for that step."""
        if self.agent_kv is None or self._reset_mask_full is None:
            raise RuntimeError(
                "Sampler cache is not initialized. "
                "Call sampler.prepare_agent_cache(agent_model=...) before rollout_step()."
            )

        if self.config.state_logger is not None:
            self.config.state_logger(self.envs, self.total_env_steps)

        self.total_env_steps += self.rollout_batch_size

        if self._use_packed_tpu_step and self._rollout_streams == 1 and self.parsed_envs_step.tpu_packet is not None:
            avail_probs = self._tpu_decode_stream(agent_model, 0)
        else:
            step_fields = {
                "num_steps": self._ones_step_device,
                "player_ids": self.parsed_envs_step["player_ids"].unsqueeze(1),
                "obs_tokens": self.parsed_envs_step["obs_tokens"].unsqueeze(1),
                "obs_channels": self.parsed_envs_step["obs_channels"].unsqueeze(1),
                "avail_weights": self.parsed_envs_step["avail_weights"].unsqueeze(1),
            }
            base_agent = unwrap_distributed_module(agent_model)
            use_vocab_ids = (
                "avail_action_ids" in self.parsed_envs_step._observation.keys()
                and callable(getattr(base_agent, "_use_action_vocab", None))
                and base_agent._use_action_vocab()
            )
            if use_vocab_ids:
                step_fields["avail_action_ids"] = self.parsed_envs_step["avail_action_ids"].unsqueeze(1)
            else:
                step_fields["avail_tokens"] = self.parsed_envs_step["avail_tokens"].unsqueeze(1)
            step_rollout = TensorDict(
                step_fields,
                batch_size = [self.rollout_batch_size],
                device = self.device,
            )
            infer_agent = self._unwrap_ddp_only(agent_model)
            with autocast_context(self.device, amp_dtype = self._rollout_amp_dtype):
                per_env_output = infer_agent(
                    rollout = step_rollout,
                    use_cache = True,
                    past_key_values = self.agent_kv,
                )
            avail_probs = per_env_output.avail_probs.squeeze(1).float()
            if avail_probs.device != self.buffer_device:
                avail_probs = avail_probs.to(device = self.buffer_device)

        action_taken, avail_probs_used = self._sample_actions(
            avail_probs,
            self.parsed_envs_step,
            forced_action_indices = forced_action_indices,
        )

        action_is_commit = self.parsed_envs_step["avail_is_commit"][
            self._micro_buffer_range,
            action_taken,
        ].to(torch.bool)
        self.total_game_steps += int(action_is_commit.sum().item())
        self.parsed_envs_step.record_agent_outputs(
            avail_probs = avail_probs_used,
            action_taken = action_taken,
        )

        if self._use_packed_env:
            act_idx_np = action_taken.detach().cpu().numpy().astype(np.int32, copy = False)
            next_packed = self.envs.step_packed(
                act_idx_np,
                pack_channels_bits = self._pack_channels_bits,
                obs_tokens_u8 = True,
                include_avail_tokens = False,
                build_tpu_packet = self._use_packed_tpu_step,
            )
            next_parsed_envs_step = EnvStepBatch.from_packed_dict(next_packed, self.buffer_device)
        else:
            action_tokens = self.parsed_envs_step["avail_tokens"][self._micro_buffer_range, action_taken]
            actions = self.game.actions_from_np(action_tokens.detach().cpu().numpy())
            envs_step = self.envs.step(actions)
            next_parsed_envs_step = EnvStepBatch.from_env_step(envs_step, self._env_step_cfg)

        outcome = next_parsed_envs_step.outcome
        step_done_mask = outcome["is_terminal"].to(dtype = torch.bool)
        if sync_step_outputs_to_device:
            out_dev = self.buffer_device
            self.last_step_rewards = outcome["rewards"].to(dtype = torch.float32, device = out_dev).clone()
            self.last_step_is_terminal = step_done_mask.to(device = out_dev).clone()
        else:
            self.last_step_rewards = None
            self.last_step_is_terminal = None
        transition = self.parsed_envs_step.build_transition(outcome)
        self.rollout_buffer.add_step(self._micro_buffer_range, transition)
        if bool(step_done_mask.any().item()):
            self._commit_done(step_done_mask)

        self.parsed_envs_step = next_parsed_envs_step
        self._stream_steps[0] = next_parsed_envs_step
        return step_done_mask.to(device = self.buffer_device) if sync_step_outputs_to_device else step_done_mask
