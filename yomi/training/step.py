from __future__ import annotations

from contextlib import nullcontext
import queue
import threading
from typing import Callable, Iterator, Sequence

import torch

from marvel.device import autocast_context, is_tpu_device
from marvel.model.tensordict import TensorDict
from marvel.optim.common import MultiOptimizer

from yomi.training.loss import masked_belief_candidate_nll, masked_reward_to_go_huber


_TPU_BATCH_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
_TPU_OBS_BUCKETS = (32, 64, 96, 177)
_TPU_YOMI_MICRO_BATCH = 512


def _normalize_obs_buckets(obs_buckets: tuple[int, ...] | list[int], max_t: int) -> tuple[int, ...]:
    valid = sorted({int(b) for b in obs_buckets if 0 < int(b) < int(max_t)})
    valid.append(int(max_t))
    return tuple(valid)


def _next_bucket(size: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if size <= b:
            return b
    return size


def _pad_yomi_batch_for_tpu(
    batch: TensorDict,
    *,
    pad_token: int,
    fixed_batch: int | None = None,
    fixed_obs_len: int | None = None,
) -> tuple[TensorDict, torch.Tensor]:
    """Pad variable-size Yomi batch along B and T_obs to static TPU buckets."""
    B = int(batch.batch_size[0])
    target_B = int(fixed_batch) if fixed_batch is not None else _next_bucket(B, _TPU_BATCH_BUCKETS)
    T_obs = int(batch["obs_prefix_tokens"].shape[1])
    target_T = int(fixed_obs_len) if fixed_obs_len is not None else _next_bucket(T_obs, _TPU_OBS_BUCKETS)
    if target_B < B or target_T < T_obs:
        raise ValueError(f"Static pad targets ({target_B}, {target_T}) smaller than batch ({B}, {T_obs}).")

    seq_valid = torch.zeros(target_B, dtype = torch.bool, device = batch.device)
    seq_valid[:B] = True
    if target_B == B and target_T == T_obs:
        return batch, seq_valid

    padded: dict[str, torch.Tensor] = {}
    for key, val in batch.items():
        if key.startswith("collection_"):
            continue
        t = val
        if key in {"obs_prefix_tokens", "obs_prefix_mask"} and target_T > T_obs:
            fill = int(pad_token) if key == "obs_prefix_tokens" else 0
            pad_shape = (t.shape[0], target_T - T_obs, *t.shape[2:])
            t = torch.cat([t, torch.full(pad_shape, fill, dtype = t.dtype, device = t.device)], dim = 1)
        if target_B > B and t.dim() >= 1 and int(t.shape[0]) == B:
            if key in {"obs_prefix_tokens", "belief_input_tokens", "belief_target_tokens", "candidate_tokens"}:
                fill = int(pad_token)
            elif key == "belief_length":
                fill = 1
            elif key == "belief_target_index":
                fill = -1
            else:
                fill = 0
            pad_shape = (target_B - B, *t.shape[1:])
            t = torch.cat([t, torch.full(pad_shape, fill, dtype = t.dtype, device = t.device)], dim = 0)
        padded[key] = t
    return TensorDict(padded, batch_size = [target_B], device = batch.device), seq_valid


_MODEL_BATCH_FIELDS = (
    "obs_prefix_tokens",
    "obs_prefix_mask",
    "state_channels",
    "belief_input_tokens",
    "belief_target_tokens",
    "belief_length",
    "candidate_tokens",
    "candidate_valid",
)


def _ddp_sync_context(model: torch.nn.Module, *, should_sync: bool):
    if should_sync:
        return nullcontext()
    no_sync = getattr(model, "no_sync", None)
    return no_sync() if callable(no_sync) else nullcontext()


def _mark_axis_dynamic(tensor: torch.Tensor, dim: int) -> None:
    dynamo = getattr(torch, "_dynamo", None)
    mark_dynamic = getattr(dynamo, "maybe_mark_dynamic", None)
    if mark_dynamic is None:
        mark_dynamic = getattr(dynamo, "mark_dynamic", None)
    if mark_dynamic is None or tensor.ndim <= dim:
        return
    mark_dynamic(tensor, dim)


def _mark_batch_axis_dynamic(tensor: torch.Tensor) -> None:
    _mark_axis_dynamic(tensor, 0)


def _mark_model_batch_axis_dynamic(batch: TensorDict) -> None:
    for key in _MODEL_BATCH_FIELDS:
        _mark_batch_axis_dynamic(batch[key])
    for seq_key in ("obs_prefix_tokens", "obs_prefix_mask"):
        if seq_key in batch.keys():
            _mark_axis_dynamic(batch[seq_key], 1)


def _slice_yomi_obs_dynamic(
    batch: TensorDict,
    *,
    align: int = 8,
    min_len: int = 16,
) -> TensorDict:
    """Slice trailing zero-padded obs_prefix steps on CPU/CUDA (100% mathematically equivalent)."""
    if "obs_prefix_mask" not in batch.keys() or "obs_prefix_tokens" not in batch.keys():
        return batch
    obs_mask = batch["obs_prefix_mask"]
    cur_t = int(obs_mask.shape[1])
    if cur_t <= min_len:
        return batch
    max_len = int(obs_mask.sum(dim = 1).max().item())
    a = max(1, int(align))
    target_t = min(cur_t, max(int(min_len), ((max_len + a - 1) // a) * a))
    if target_t >= cur_t:
        return batch
    sliced = {k: v for k, v in batch.items()}
    sliced["obs_prefix_tokens"] = batch["obs_prefix_tokens"][:, :target_t].contiguous()
    sliced["obs_prefix_mask"] = obs_mask[:, :target_t].contiguous()
    return TensorDict(sliced, batch_size = list(batch.batch_size), device = batch.device)


def _move_yomi_batch(batch: TensorDict, target_device: torch.device) -> TensorDict:
    if batch.device == target_device:
        return batch
    if target_device.type == "cuda" and batch.device.type == "cpu":
        return batch.pin_memory().to(target_device, non_blocking = True)
    return batch.to(target_device)


def _build_reward_to_go_input_tokens(
    *,
    batch: TensorDict,
    pad_token: int,
    validate: bool = True,
) -> torch.Tensor:
    target_tokens = batch["belief_target_tokens"]
    if target_tokens.ndim != 3:
        raise RuntimeError(f"belief_target_tokens must be [B, S, E], got {tuple(target_tokens.shape)}")

    batch_size, max_rows, row_width = target_tokens.shape
    belief_length = batch["belief_length"].to(dtype = torch.long)
    if belief_length.shape != (batch_size,):
        raise RuntimeError(f"belief_length must be [B], got {tuple(belief_length.shape)} for B={batch_size}.")
    if validate and bool(((belief_length <= 0) | (belief_length > int(max_rows))).any().item()):
        raise RuntimeError(f"belief_length must be in [1, {int(max_rows)}] for reward-to-go prediction.")

    reward_input = torch.full(
        (batch_size, max_rows + 1, row_width),
        fill_value = int(pad_token),
        dtype = target_tokens.dtype,
        device = target_tokens.device,
    )
    reward_input[:, 1:, :] = target_tokens
    return reward_input


def make_tpu_compiled_loss_fn(
    *,
    reward_to_go_loss_weight: float,
    has_rtg: bool,
    compile_fn: bool = True,
) -> Callable[..., tuple[torch.Tensor, ...]]:
    """Build a static-shape TPU loss function (fuses NLL + RTG Huber + combined seq weighting)."""
    reward_weight = float(reward_to_go_loss_weight)

    if has_rtg:
        def _loss_with_rtg(
            logits: torch.Tensor,
            reward_pred: torch.Tensor,
            target_index: torch.Tensor,
            target_mask: torch.Tensor,
            candidate_valid: torch.Tensor,
            reward_targets: torch.Tensor,
            reward_mask: torch.Tensor,
            seq_valid: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            belief_loss = masked_belief_candidate_nll(
                logits = logits.float(),
                target_index = target_index.to(dtype = torch.long),
                target_mask = target_mask,
                candidate_valid = candidate_valid,
                validate = False,
                sequence_valid_mask = seq_valid,
            )
            eff_reward_mask = reward_mask.to(dtype = torch.bool) & seq_valid.to(dtype = torch.bool)
            reward_loss_out = masked_reward_to_go_huber(
                pred = reward_pred,
                target = reward_targets.to(dtype = torch.float32),
                mask = eff_reward_mask,
                validate = False,
            )
            total_loss = belief_loss.loss
            if reward_weight > 0.0:
                sequence_dtype = belief_loss.sequence_nll_sum.dtype
                reward_row_weight = reward_loss_out.active_mask.to(dtype = sequence_dtype) * reward_weight
                sequence_loss_sum = (
                    belief_loss.sequence_nll_sum
                    + reward_loss_out.per_sequence_loss.to(dtype = sequence_dtype) * reward_weight
                )
                sequence_rows = belief_loss.active_rows_per_sequence.to(dtype = sequence_dtype) + reward_row_weight
                per_seq_combined = sequence_loss_sum / sequence_rows.clamp(min = 1.0)
                seq_f = seq_valid.to(dtype = sequence_dtype)
                total_loss = (per_seq_combined * seq_f).sum() / seq_f.sum().clamp(min = 1.0)
            return (
                total_loss,
                belief_loss.loss,
                belief_loss.token_accuracy,
                reward_loss_out.loss,
                reward_loss_out.mae,
            )

        return torch.compile(_loss_with_rtg, backend = "tpu", dynamic = False) if compile_fn else _loss_with_rtg

    def _loss_belief_only(
        logits: torch.Tensor,
        target_index: torch.Tensor,
        target_mask: torch.Tensor,
        candidate_valid: torch.Tensor,
        seq_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        belief_loss = masked_belief_candidate_nll(
            logits = logits.float(),
            target_index = target_index.to(dtype = torch.long),
            target_mask = target_mask,
            candidate_valid = candidate_valid,
            validate = False,
            sequence_valid_mask = seq_valid,
        )
        return belief_loss.loss, belief_loss.loss, belief_loss.token_accuracy

    return torch.compile(_loss_belief_only, backend = "tpu", dynamic = False) if compile_fn else _loss_belief_only


class FusedYomiForwardLoss(torch.nn.Module):
    """Single-graph fused forward + RTG-input + belief/RTG loss for static-shape TPU compilation."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        pad_token: int,
        reward_to_go_loss_weight: float,
        has_rtg: bool,
        amp_dtype: str | torch.dtype | None = None,
        obs_pos_offset: int = 177,
    ) -> None:
        super().__init__()
        self.model = model
        self.pad_token = int(pad_token)
        self.reward_weight = float(reward_to_go_loss_weight)
        self.has_rtg = bool(has_rtg)
        self.amp_dtype = amp_dtype
        self.obs_pos_offset = int(obs_pos_offset)

    def forward(
        self,
        obs_prefix_tokens: torch.Tensor,
        obs_prefix_mask: torch.Tensor,
        state_channels: torch.Tensor,
        belief_input_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        candidate_valid: torch.Tensor,
        belief_target_index: torch.Tensor,
        belief_target_tokens: torch.Tensor,
        belief_target_mask: torch.Tensor,
        seq_valid: torch.Tensor,
        loss_weight: torch.Tensor,
        reward_to_go: torch.Tensor | None = None,
        reward_to_go_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        batch_size, _max_rows, row_width = belief_target_tokens.shape
        pad_col = torch.full(
            (batch_size, 1, row_width),
            fill_value = self.pad_token,
            dtype = belief_target_tokens.dtype,
            device = belief_target_tokens.device,
        )
        rtg_input_tokens = torch.cat([pad_col, belief_target_tokens], dim = 1)
        device = obs_prefix_tokens.device
        pos_offset = self.obs_pos_offset if self.obs_pos_offset > int(obs_prefix_tokens.shape[1]) else None
        with autocast_context(device, amp_dtype = self.amp_dtype):
            fwd_kwargs: dict[str, object] = {
                "obs_prefix_tokens": obs_prefix_tokens,
                "obs_prefix_mask": obs_prefix_mask,
                "state_channels": state_channels,
                "belief_input_tokens": belief_input_tokens,
                "candidate_tokens": candidate_tokens,
                "candidate_valid": candidate_valid,
                "reward_to_go_input_tokens": rtg_input_tokens,
            }
            if pos_offset is not None:
                fwd_kwargs["obs_pos_offset"] = pos_offset
            out = self.model(**fwd_kwargs)

        belief_loss = masked_belief_candidate_nll(
            logits = out.logits.float(),
            target_index = belief_target_index.to(dtype = torch.long),
            target_mask = belief_target_mask,
            candidate_valid = candidate_valid,
            validate = False,
            sequence_valid_mask = seq_valid,
        )
        total_loss = belief_loss.loss
        if self.has_rtg and out.reward_to_go is not None and reward_to_go is not None and reward_to_go_mask is not None:
            eff_reward_mask = reward_to_go_mask.to(dtype = torch.bool) & seq_valid.to(dtype = torch.bool)
            reward_loss_out = masked_reward_to_go_huber(
                pred = out.reward_to_go,
                target = reward_to_go.to(dtype = torch.float32),
                mask = eff_reward_mask,
                validate = False,
            )
            if self.reward_weight > 0.0:
                seq_dtype = belief_loss.sequence_nll_sum.dtype
                reward_row_weight = reward_loss_out.active_mask.to(dtype = seq_dtype) * self.reward_weight
                sequence_loss_sum = (
                    belief_loss.sequence_nll_sum
                    + reward_loss_out.per_sequence_loss.to(dtype = seq_dtype) * self.reward_weight
                )
                sequence_rows = belief_loss.active_rows_per_sequence.to(dtype = seq_dtype) + reward_row_weight
                per_seq_combined = sequence_loss_sum / sequence_rows.clamp(min = 1.0)
                seq_f = seq_valid.to(dtype = seq_dtype)
                total_loss = (per_seq_combined * seq_f).sum() / seq_f.sum().clamp(min = 1.0)
            scaled_loss = total_loss * loss_weight.to(dtype = total_loss.dtype)
            return (
                scaled_loss,
                total_loss.detach(),
                belief_loss.loss.detach(),
                belief_loss.token_accuracy.detach(),
                reward_loss_out.loss.detach(),
                reward_loss_out.mae.detach(),
            )
        scaled_loss = total_loss * loss_weight.to(dtype = total_loss.dtype)
        return scaled_loss, total_loss.detach(), belief_loss.loss.detach(), belief_loss.token_accuracy.detach()


def make_fused_tpu_forward_loss(
    model_base: torch.nn.Module,
    *,
    pad_token: int,
    reward_to_go_loss_weight: float,
    has_rtg: bool,
    amp_dtype: str | torch.dtype | None = None,
    obs_pos_offset: int = 177,
    compile_fn: bool = True,
) -> torch.nn.Module:
    mod = FusedYomiForwardLoss(
        model_base,
        pad_token = int(pad_token),
        reward_to_go_loss_weight = float(reward_to_go_loss_weight),
        has_rtg = bool(has_rtg),
        amp_dtype = amp_dtype,
        obs_pos_offset = int(obs_pos_offset),
    )
    return torch.compile(mod, backend = "tpu", dynamic = False) if compile_fn else mod


_FUSED_BATCH_KEYS = (
    "obs_prefix_tokens",
    "obs_prefix_mask",
    "state_channels",
    "belief_input_tokens",
    "candidate_tokens",
    "candidate_valid",
    "belief_target_index",
    "belief_target_tokens",
    "belief_target_mask",
)


def parse_bucket_micro_batches(raw: str | dict[int, int] | None) -> dict[int, int]:
    """Parse per-bucket micro-batch overrides, e.g. '32:1024,64:512,96:256,177:256'."""
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {int(k): max(1, int(v)) for k, v in raw.items()}
    out: dict[int, int] = {}
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        k_s, v_s = part.split(":", 1)
        out[int(k_s.strip())] = max(1, int(v_s.strip()))
    return out


class PureBucketBatchPlanner:
    """Partitions a refresh pool into pure obs_len buckets with per-bucket HBM-optimal micro-batch sizes."""

    def __init__(
        self,
        pool: TensorDict,
        *,
        obs_buckets: Sequence[int] = _TPU_OBS_BUCKETS,
        long_micro_batch: int = _TPU_YOMI_MICRO_BATCH,
        short_micro_batch: int = 0,
        short_obs_threshold: int = 64,
        bucket_micro_batches: str | dict[int, int] | None = None,
    ) -> None:
        self.pool = pool
        self.orig_t_obs = int(pool["obs_prefix_tokens"].shape[1])
        self.eff_buckets = _normalize_obs_buckets(list(obs_buckets), self.orig_t_obs)
        self.long_mb = max(1, int(long_micro_batch))
        self.short_mb = max(0, int(short_micro_batch))
        self.short_obs_threshold = int(short_obs_threshold)
        self.bucket_mb_map = parse_bucket_micro_batches(bucket_micro_batches)
        self.has_rtg = ("reward_to_go" in pool.keys()) and ("reward_to_go_mask" in pool.keys())

        obs_lens = pool["obs_prefix_mask"].to(dtype = torch.int32).sum(dim = 1)
        self.bucket_indices: dict[int, torch.Tensor] = {}
        prev_hi = -1
        for b in self.eff_buckets:
            mask = (obs_lens > prev_hi) & (obs_lens <= b)
            idxs = torch.nonzero(mask, as_tuple = False).squeeze(-1)
            if int(idxs.numel()) > 0:
                self.bucket_indices[int(b)] = idxs
            prev_hi = int(b)

    def _mb_for_bucket(self, target_t: int) -> int:
        if target_t in self.bucket_mb_map:
            return int(self.bucket_mb_map[target_t])
        if self.short_mb > 0 and target_t <= self.short_obs_threshold:
            return self.short_mb
        return self.long_mb

    def build_epoch_chunks(self, generator: torch.Generator) -> list[tuple[torch.Tensor, int, int]]:
        """Return globally shuffled pure-length micro-batch specs: (index_tensor, target_t, fixed_b)."""
        chunks: list[tuple[torch.Tensor, int, int]] = []
        for target_t, idxs in self.bucket_indices.items():
            n = int(idxs.numel())
            perm = torch.randperm(n, generator = generator)
            shuffled = idxs.index_select(0, perm)
            mb = self._mb_for_bucket(int(target_t))
            for start in range(0, n, mb):
                chunks.append((shuffled[start : min(start + mb, n)], int(target_t), int(mb)))
        if len(chunks) > 1:
            order = torch.randperm(len(chunks), generator = generator).tolist()
            chunks = [chunks[i] for i in order]
        return chunks

    def build_epoch_super_steps(
        self,
        generator: torch.Generator,
        *,
        grad_accum_steps: int,
        episode_disjoint: bool = True,
    ) -> list[list[tuple[torch.Tensor, int, int]]]:
        """Y18b + Y19: Episode-disjoint pure-length micro-batches grouped into balanced mixed-phase steps.

        When ``episode_disjoint=True`` (default), exact episode boundaries are recovered from
        ``obs_prefix_mask`` (within every flushed episode, prefix length strictly increases;
        a drop ``len[i] <= len[i-1]`` marks a new episode). Whole episodes are shuffled and
        packed into disjoint optimizer steps (~``grad_accum_steps * long_mb`` roots/step),
        then bucketed internally into pure-length VMEM-resident micro-batches. This eliminates
        intra-pool deal memorization (zero episodes cross optimizer step boundaries) while
        preserving full TPU VMEM throughput and natural opening/midgame/endgame phase balance.
        """
        accum = max(1, int(grad_accum_steps))
        if not episode_disjoint:
            chunks = self.build_epoch_chunks(generator)
            return [chunks[i : i + accum] for i in range(0, len(chunks), accum)]

        obs_lens = self.pool["obs_prefix_mask"].to(dtype = torch.int32).sum(dim = 1)
        total_n = int(obs_lens.numel())
        if total_n <= 0:
            return []

        # Recover exact episode spans from strictly-increasing intra-episode prefix lengths.
        if total_n > 1:
            breaks = (torch.nonzero(obs_lens[1:] <= obs_lens[:-1], as_tuple = False).squeeze(-1) + 1).tolist()
        else:
            breaks = []
        starts = [0] + breaks
        ends = breaks + [total_n]
        num_eps = len(starts)

        ep_order = torch.randperm(num_eps, generator = generator).tolist() if num_eps > 1 else [0]
        target_step_roots = max(1, accum * self.long_mb)

        # Group whole shuffled episodes into disjoint optimizer steps.
        step_ep_groups: list[list[tuple[int, int]]] = []
        cur_group: list[tuple[int, int]] = []
        cur_roots = 0
        for ep_i in ep_order:
            s, e = starts[ep_i], ends[ep_i]
            ep_len = e - s
            if cur_group and (cur_roots + ep_len > target_step_roots) and (cur_roots >= target_step_roots // 2):
                step_ep_groups.append(cur_group)
                cur_group = []
                cur_roots = 0
            cur_group.append((s, e))
            cur_roots += ep_len
        if cur_group:
            # Merge a tiny trailing tail (< 25% of target) into the previous step if one exists.
            if step_ep_groups and cur_roots < max(1, target_step_roots // 4):
                step_ep_groups[-1].extend(cur_group)
            else:
                step_ep_groups.append(cur_group)

        # Within each episode-disjoint step, bucket into pure-length VMEM micro-batches.
        super_steps: list[list[tuple[torch.Tensor, int, int]]] = []
        for group in step_ep_groups:
            step_idxs = torch.cat(
                [torch.arange(s, e, dtype = torch.long) for s, e in group],
                dim = 0,
            )
            step_lens = obs_lens.index_select(0, step_idxs)
            step_chunks: list[tuple[torch.Tensor, int, int]] = []
            prev_hi = -1
            for b in self.eff_buckets:
                mask = (step_lens > prev_hi) & (step_lens <= b)
                rel = torch.nonzero(mask, as_tuple = False).squeeze(-1)
                n_b = int(rel.numel())
                if n_b > 0:
                    b_idxs = step_idxs.index_select(0, rel)
                    if n_b > 1:
                        perm = torch.randperm(n_b, generator = generator)
                        b_idxs = b_idxs.index_select(0, perm)
                    mb = self._mb_for_bucket(int(b))
                    for start in range(0, n_b, mb):
                        step_chunks.append((b_idxs[start : min(start + mb, n_b)], int(b), int(mb)))
                prev_hi = int(b)
            if len(step_chunks) > 1:
                order = torch.randperm(len(step_chunks), generator = generator).tolist()
                step_chunks = [step_chunks[i] for i in order]
            if step_chunks:
                super_steps.append(step_chunks)
        return super_steps


def _materialize_super_step_tensors(
    pool: TensorDict,
    *,
    step_chunks: Sequence[tuple[torch.Tensor, int, int]],
    pad_token: int,
    has_rtg: bool,
    target_device: torch.device,
) -> tuple[tuple[tuple[torch.Tensor, ...], ...], tuple[int, ...]]:
    """Y18b: Materialize one balanced mixed-bucket optimizer step as base-storage VMEM micro-batches."""
    sub_batches_dev: list[tuple[torch.Tensor, ...]] = []
    sub_counts_list: list[int] = []
    for idx, target_t, fixed_b in step_chunks:
        sub_t, sub_n = _materialize_chunk_tensors(
            pool,
            idx = idx,
            target_t = target_t,
            fixed_b = fixed_b,
            pad_token = pad_token,
            has_rtg = has_rtg,
            target_device = target_device,
        )
        sub_batches_dev.append(sub_t)
        sub_counts_list.append(sub_n)
    return tuple(sub_batches_dev), tuple(sub_counts_list)


class TpuSuperStepPrefetcher:
    """Y18b: Double-buffered background prefetcher for balanced mixed-bucket optimizer steps."""

    _SENTINEL = object()

    def __init__(
        self,
        pool: TensorDict,
        super_steps: Sequence[Sequence[tuple[torch.Tensor, int, int]]],
        *,
        pad_token: int,
        has_rtg: bool,
        target_device: torch.device,
        max_prefetch: int = 2,
        enabled: bool = True,
    ) -> None:
        self._pool = pool
        self._steps = super_steps
        self._pad_token = int(pad_token)
        self._has_rtg = bool(has_rtg)
        self._target_device = target_device
        self._enabled = bool(enabled) and len(super_steps) > 1
        self._q: queue.Queue[object] = queue.Queue(maxsize = max(1, int(max_prefetch)))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _worker(self) -> None:
        try:
            for step_chunks in self._steps:
                if self._stop.is_set():
                    break
                item = _materialize_super_step_tensors(
                    self._pool,
                    step_chunks = step_chunks,
                    pad_token = self._pad_token,
                    has_rtg = self._has_rtg,
                    target_device = self._target_device,
                )
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout = 0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._q.put(exc)
        finally:
            self._q.put(self._SENTINEL)

    def __enter__(self) -> "TpuSuperStepPrefetcher":
        if self._enabled:
            self._thread = threading.Thread(target = self._worker, daemon = True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            try:
                while True:
                    self._q.get_nowait()
            except queue.Empty:
                pass
            self._thread.join(timeout = 2.0)
            self._thread = None

    def __iter__(self) -> Iterator[tuple[tuple[tuple[torch.Tensor, ...], ...], tuple[int, ...]]]:
        if not self._enabled:
            for step_chunks in self._steps:
                yield _materialize_super_step_tensors(
                    self._pool,
                    step_chunks = step_chunks,
                    pad_token = self._pad_token,
                    has_rtg = self._has_rtg,
                    target_device = self._target_device,
                )
            return

        while True:
            item = self._q.get()
            if item is self._SENTINEL:
                break
            if isinstance(item, BaseException):
                raise item
            yield item  # type: ignore[misc]


def run_super_tpu_training_step(
    *,
    fused_fwd_loss: torch.nn.Module,
    model_params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer | MultiOptimizer,
    super_tensors_dev: tuple[tuple[torch.Tensor, ...], ...],
    sub_counts: tuple[int, ...],
    grad_max_norm: float,
    clip_and_step_fn: Callable[[], None] | None = None,
    sync_metrics: bool = True,
) -> tuple[dict[str, float] | None, int]:
    """Y18: Run one TPU optimizer step over prefetched VMEM-resident base-storage micro-batches."""
    total_b = sum(int(c) for c in sub_counts)
    if total_b <= 0:
        raise RuntimeError("Total roots in super TPU step must be positive.")

    fused_fwd_loss.train()
    optimizer.zero_grad(set_to_none = True)

    target_device = super_tensors_dev[0][0].device
    num_sub = len(sub_counts)
    # Cache weight tensor by sub_n so full sub-batches reuse 1 single scalar tensor (zero inner-loop H2D)
    weight_cache: dict[int, torch.Tensor] = {}
    accum_tensors: dict[str, torch.Tensor] = {}
    for k in range(num_sub):
        sub_n = int(sub_counts[k])
        if sub_n <= 0:
            continue
        weight = float(sub_n) / float(total_b)
        weight_t = weight_cache.get(sub_n)
        if weight_t is None:
            weight_t = torch.tensor(weight, dtype = torch.float32, device = target_device)
            weight_cache[sub_n] = weight_t
        sub_t = super_tensors_dev[k]
        out = fused_fwd_loss(*sub_t[:10], weight_t, *sub_t[10:])
        out[0].backward()
        if sync_metrics:
            metric_map: dict[str, torch.Tensor | int | None] = {
                "loss": out[1],
                "belief_loss": out[2],
                "token_accuracy": out[3],
            }
            if len(out) >= 6:
                metric_map["reward_to_go_loss"] = out[4]
                metric_map["reward_to_go_mae"] = out[5]
            _accumulate_device_metrics(accum_tensors, metric_map, weight)

    if clip_and_step_fn is not None:
        clip_and_step_fn()
    else:
        torch.nn.utils.clip_grad_norm_(model_params, float(grad_max_norm))
        optimizer.step()

    if not sync_metrics:
        return None, total_b
    return _sync_device_metrics(accum_tensors), total_b


def _materialize_chunk_tensors(
    pool: TensorDict,
    *,
    idx: torch.Tensor,
    target_t: int,
    fixed_b: int,
    pad_token: int,
    has_rtg: bool,
    target_device: torch.device,
) -> tuple[tuple[torch.Tensor, ...], int]:
    """Slice one pure-bucket micro-batch from CPU pool, pad to (fixed_b, target_t), and transfer to device."""
    sub_n = int(idx.shape[0])
    orig_t = int(pool["obs_prefix_tokens"].shape[1])
    keys = _FUSED_BATCH_KEYS + (("reward_to_go", "reward_to_go_mask") if has_rtg else ())
    tensors_cpu: list[torch.Tensor] = []
    for key in keys:
        t = pool[key].index_select(0, idx)
        if key in {"obs_prefix_tokens", "obs_prefix_mask"} and target_t < orig_t:
            t = t[:, :target_t].contiguous()
        if fixed_b > sub_n:
            if key in {"obs_prefix_tokens", "belief_input_tokens", "belief_target_tokens", "candidate_tokens"}:
                fill = int(pad_token)
            elif key == "belief_target_index":
                fill = -1
            else:
                fill = 0
            pad_shape = (fixed_b - sub_n, *t.shape[1:])
            t = torch.cat([t, torch.full(pad_shape, fill, dtype = t.dtype, device = t.device)], dim = 0)
        tensors_cpu.append(t)

    seq_valid = torch.zeros(fixed_b, dtype = torch.bool, device = pool.device)
    seq_valid[:sub_n] = True

    # Order matches FusedYomiForwardLoss.forward signature:
    # (9 core tensors, seq_valid, [reward_to_go, reward_to_go_mask])
    if has_rtg:
        ordered_cpu = tensors_cpu[:9] + [seq_valid, tensors_cpu[9], tensors_cpu[10]]
    else:
        ordered_cpu = tensors_cpu[:9] + [seq_valid]
    ordered_dev = tuple(t.to(target_device) for t in ordered_cpu)
    return ordered_dev, sub_n


class TpuChunkPrefetcher:
    """Double-buffered background H2D prefetcher for pure-bucket TPU micro-batches."""

    _SENTINEL = object()

    def __init__(
        self,
        pool: TensorDict,
        chunks: Sequence[tuple[torch.Tensor, int, int]],
        *,
        pad_token: int,
        has_rtg: bool,
        target_device: torch.device,
        max_prefetch: int = 2,
        enabled: bool = True,
    ) -> None:
        self._pool = pool
        self._chunks = chunks
        self._pad_token = int(pad_token)
        self._has_rtg = bool(has_rtg)
        self._target_device = target_device
        self._enabled = bool(enabled) and len(chunks) > 1
        self._q: queue.Queue[object] = queue.Queue(maxsize = max(1, int(max_prefetch)))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _worker(self) -> None:
        try:
            for idx, target_t, fixed_b in self._chunks:
                if self._stop.is_set():
                    break
                item = _materialize_chunk_tensors(
                    self._pool,
                    idx = idx,
                    target_t = target_t,
                    fixed_b = fixed_b,
                    pad_token = self._pad_token,
                    has_rtg = self._has_rtg,
                    target_device = self._target_device,
                )
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout = 0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._q.put(exc)
        finally:
            self._q.put(self._SENTINEL)

    def __enter__(self) -> "TpuChunkPrefetcher":
        if self._enabled:
            self._thread = threading.Thread(target = self._worker, daemon = True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            try:
                while True:
                    self._q.get_nowait()
            except queue.Empty:
                pass
            self._thread.join(timeout = 2.0)
            self._thread = None

    def __iter__(self) -> Iterator[tuple[tuple[torch.Tensor, ...], int]]:
        if not self._enabled:
            for idx, target_t, fixed_b in self._chunks:
                yield _materialize_chunk_tensors(
                    self._pool,
                    idx = idx,
                    target_t = target_t,
                    fixed_b = fixed_b,
                    pad_token = self._pad_token,
                    has_rtg = self._has_rtg,
                    target_device = self._target_device,
                )
            return

        while True:
            item = self._q.get()
            if item is self._SENTINEL:
                break
            if isinstance(item, BaseException):
                raise item
            yield item  # type: ignore[misc]


def run_prebuilt_tpu_training_step(
    *,
    fused_fwd_loss: torch.nn.Module,
    model_params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer | MultiOptimizer,
    prepared_chunks: Sequence[tuple[tuple[torch.Tensor, ...], int]],
    grad_max_norm: float,
    clip_and_step_fn: Callable[[], None] | None = None,
    sync_metrics: bool = True,
) -> tuple[dict[str, float] | None, int]:
    """Run one fused TPU optimizer step over pre-materialized pure-bucket micro-batches."""
    if not prepared_chunks:
        raise RuntimeError("Prepared TPU chunk list is empty.")
    total_b = sum(int(sub_n) for _, sub_n in prepared_chunks)
    if total_b <= 0:
        raise RuntimeError("Total roots in prepared TPU step must be positive.")

    fused_fwd_loss.train()
    optimizer.zero_grad(set_to_none = True)

    num_chunks = len(prepared_chunks)
    accum_tensors: dict[str, torch.Tensor] = {}
    target_device = prepared_chunks[0][0][0].device
    for tensors_dev, sub_n in prepared_chunks:
        weight = float(sub_n) / float(total_b)
        weight_t = torch.tensor(weight, dtype = torch.float32, device = target_device)
        # Insert 0D loss_weight tensor at position 10 (after seq_valid, before optional reward_to_go)
        out = fused_fwd_loss(*tensors_dev[:10], weight_t, *tensors_dev[10:])
        scaled_loss = out[0]
        scaled_loss.backward()
        if sync_metrics:
            metric_map: dict[str, torch.Tensor | int | None] = {
                "loss": out[1],
                "belief_loss": out[2],
                "token_accuracy": out[3],
            }
            if len(out) >= 6:
                metric_map["reward_to_go_loss"] = out[4]
                metric_map["reward_to_go_mae"] = out[5]
            _accumulate_device_metrics(accum_tensors, metric_map, weight)

    if clip_and_step_fn is not None:
        clip_and_step_fn()
    else:
        torch.nn.utils.clip_grad_norm_(model_params, float(grad_max_norm))
        optimizer.step()

    if not sync_metrics:
        return None, total_b
    return _sync_device_metrics(accum_tensors), total_b


def _compute_loss_output_from_batch(
    *,
    model: torch.nn.Module,
    batch: TensorDict,
    pad_token: int,
    reward_to_go_loss_weight: float,
    amp_dtype: str | torch.dtype | None = None,
    sequence_valid_mask: torch.Tensor | None = None,
    validate: bool | None = None,
    obs_pos_offset: int | None = None,
    tpu_loss_fn: Callable[..., tuple[torch.Tensor, ...]] | None = None,
) -> dict[str, torch.Tensor | int | None]:
    reward_weight = float(reward_to_go_loss_weight)
    if reward_weight < 0.0:
        raise RuntimeError(f"reward_to_go_loss_weight must be non-negative, got {reward_weight}.")

    device = batch["obs_prefix_tokens"].device
    on_tpu = is_tpu_device(device)
    do_validate = (device.type == "cpu") if validate is None else bool(validate)
    if not on_tpu:
        _mark_model_batch_axis_dynamic(batch)
    reward_to_go_input_tokens = _build_reward_to_go_input_tokens(
        batch = batch,
        pad_token = int(pad_token),
        validate = do_validate,
    )
    if not on_tpu:
        _mark_batch_axis_dynamic(reward_to_go_input_tokens)
    with autocast_context(device, amp_dtype = amp_dtype):
        fwd_kwargs: dict[str, object] = {
            "obs_prefix_tokens": batch["obs_prefix_tokens"],
            "obs_prefix_mask": batch["obs_prefix_mask"],
            "state_channels": batch["state_channels"],
            "belief_input_tokens": batch["belief_input_tokens"],
            "candidate_tokens": batch["candidate_tokens"],
            "candidate_valid": batch["candidate_valid"],
            "reward_to_go_input_tokens": reward_to_go_input_tokens,
        }
        if obs_pos_offset is not None and int(obs_pos_offset) > int(batch["obs_prefix_tokens"].shape[1]):
            fwd_kwargs["obs_pos_offset"] = int(obs_pos_offset)
        out = model(**fwd_kwargs)

    if tpu_loss_fn is not None and sequence_valid_mask is not None and not do_validate:
        reward_targets = batch.get("reward_to_go")
        reward_mask = batch.get("reward_to_go_mask")
        reward_pred = getattr(out, "reward_to_go", None)
        if reward_pred is not None and reward_targets is not None and reward_mask is not None:
            total_l, belief_l, token_acc, rtg_l, rtg_mae = tpu_loss_fn(
                out.logits,
                reward_pred,
                batch["belief_target_index"],
                batch["belief_target_mask"],
                batch["candidate_valid"],
                reward_targets,
                reward_mask,
                sequence_valid_mask,
            )
            return {
                "loss": total_l,
                "belief_loss": belief_l,
                "token_accuracy": token_acc,
                "num_active_rows": -1,
                "reward_to_go_loss": rtg_l,
                "reward_to_go_mae": rtg_mae,
            }
        total_l, belief_l, token_acc = tpu_loss_fn(
            out.logits,
            batch["belief_target_index"],
            batch["belief_target_mask"],
            batch["candidate_valid"],
            sequence_valid_mask,
        )
        return {
            "loss": total_l,
            "belief_loss": belief_l,
            "token_accuracy": token_acc,
            "num_active_rows": -1,
            "reward_to_go_loss": None,
            "reward_to_go_mae": None,
        }

    target_index = batch["belief_target_index"].to(dtype = torch.long)
    if do_validate:
        row_has_tokens = batch["belief_target_tokens"][:, :, 0] != int(pad_token)
        target_mask_bool = batch["belief_target_mask"].to(dtype = torch.bool)
        if bool((row_has_tokens & ~target_mask_bool).any().item()):
            raise RuntimeError("belief_target_mask excludes non-PAD target rows.")
        if bool((target_mask_bool & ~row_has_tokens).any().item()):
            raise RuntimeError("belief_target_mask includes PAD target rows.")
        if bool((target_mask_bool & (target_index < 0)).any().item()):
            raise RuntimeError("belief_target_index must be non-negative for active belief rows.")
        if bool((~target_mask_bool & (target_index != -1)).any().item()):
            raise RuntimeError("belief_target_index must be -1 for inactive belief rows.")

    belief_loss = masked_belief_candidate_nll(
        logits = out.logits.float(),
        target_index = target_index,
        target_mask = batch["belief_target_mask"],
        candidate_valid = batch["candidate_valid"],
        validate = do_validate,
        sequence_valid_mask = sequence_valid_mask,
    )
    total_loss = belief_loss.loss

    reward_loss = None
    reward_mae = None
    reward_targets = batch.get("reward_to_go")
    reward_mask = batch.get("reward_to_go_mask")
    reward_pred = getattr(out, "reward_to_go", None)
    if reward_pred is not None and reward_targets is not None and reward_mask is not None:
        if sequence_valid_mask is not None:
            reward_mask = reward_mask.to(dtype = torch.bool) & sequence_valid_mask.to(dtype = torch.bool)
        reward_loss_out = masked_reward_to_go_huber(
            pred = reward_pred,
            target = reward_targets.to(dtype = torch.float32),
            mask = reward_mask,
            validate = do_validate,
        )
        if reward_weight > 0.0:
            sequence_dtype = belief_loss.sequence_nll_sum.dtype
            reward_row_weight = reward_loss_out.active_mask.to(dtype = sequence_dtype) * reward_weight
            sequence_loss_sum = (
                belief_loss.sequence_nll_sum
                + reward_loss_out.per_sequence_loss.to(dtype = sequence_dtype) * reward_weight
            )
            sequence_rows = belief_loss.active_rows_per_sequence.to(dtype = sequence_dtype) + reward_row_weight
            if do_validate:
                seq_zero = sequence_rows <= 0
                if sequence_valid_mask is not None:
                    seq_zero = seq_zero & sequence_valid_mask.to(dtype = torch.bool)
                if bool(seq_zero.any().item()):
                    raise RuntimeError("Combined loss normalization requires at least one active target per sequence.")
            per_seq_combined = sequence_loss_sum / sequence_rows.clamp(min = 1.0)
            if sequence_valid_mask is not None:
                seq_f = sequence_valid_mask.to(dtype = sequence_dtype)
                total_loss = (per_seq_combined * seq_f).sum() / seq_f.sum().clamp(min = 1.0)
            else:
                total_loss = per_seq_combined.mean()
        reward_loss = reward_loss_out.loss
        reward_mae = reward_loss_out.mae

    return {
        "loss": total_loss,
        "belief_loss": belief_loss.loss,
        "token_accuracy": belief_loss.token_accuracy,
        "num_active_rows": belief_loss.num_active_rows,
        "reward_to_go_loss": reward_loss,
        "reward_to_go_mae": reward_mae,
    }


def _metrics_from_loss_output(loss_out: dict[str, torch.Tensor | int | None]) -> dict[str, float]:
    metrics = {
        "loss": float(loss_out["loss"].detach().cpu().item()),  # type: ignore[union-attr]
        "belief_loss": float(loss_out["belief_loss"].detach().cpu().item()),  # type: ignore[union-attr]
        "token_accuracy": float(loss_out["token_accuracy"].detach().cpu().item()),  # type: ignore[union-attr]
    }
    reward_loss = loss_out.get("reward_to_go_loss")
    reward_mae = loss_out.get("reward_to_go_mae")
    if reward_loss is not None:
        metrics["reward_to_go_loss"] = float(reward_loss.detach().cpu().item())
    if reward_mae is not None:
        metrics["reward_to_go_mae"] = float(reward_mae.detach().cpu().item())
    return metrics


def _yield_tpu_static_chunks(
    batch: TensorDict,
    *,
    pad_token: int,
    target_device: torch.device,
    micro_batch: int = _TPU_YOMI_MICRO_BATCH,
    obs_buckets: tuple[int, ...] = _TPU_OBS_BUCKETS,
    sort_by_obs_len: bool = True,
):
    """Stream static-shape TPU micro-batches one at a time, length-sorted into static T_obs buckets."""
    total_b = int(batch.batch_size[0])
    orig_t_obs = int(batch["obs_prefix_tokens"].shape[1])
    eff_buckets = _normalize_obs_buckets(obs_buckets, orig_t_obs)
    fixed_b = max(1, int(micro_batch))

    non_meta_keys = tuple(k for k in batch.keys() if not k.startswith("collection_"))
    order: torch.Tensor | None = None
    sorted_lens: torch.Tensor | None = None
    if sort_by_obs_len and total_b > 1 and len(eff_buckets) > 1:
        obs_lens = batch["obs_prefix_mask"].to(dtype = torch.int32).sum(dim = 1)
        order = torch.argsort(obs_lens, stable = True)
        sorted_lens = obs_lens.index_select(0, order)

    for start in range(0, total_b, fixed_b):
        end = min(start + fixed_b, total_b)
        sub_n = end - start
        if order is not None:
            idx = order[start:end]
            sub_data = {k: batch[k].index_select(0, idx) for k in non_meta_keys}
            chunk_max_len = int(sorted_lens[end - 1].item()) if sorted_lens is not None else orig_t_obs
        else:
            sub_data = {k: batch[k][start:end] for k in non_meta_keys}
            chunk_max_len = int(sub_data["obs_prefix_mask"].to(dtype = torch.int32).sum(dim = 1).max().item())

        target_t = _next_bucket(max(1, chunk_max_len), eff_buckets)
        if target_t < orig_t_obs:
            sub_data["obs_prefix_tokens"] = sub_data["obs_prefix_tokens"][:, :target_t].contiguous()
            sub_data["obs_prefix_mask"] = sub_data["obs_prefix_mask"][:, :target_t].contiguous()

        sub_td = TensorDict(sub_data, batch_size = [sub_n], device = batch.device)
        padded, seq_valid = _pad_yomi_batch_for_tpu(
            sub_td,
            pad_token = int(pad_token),
            fixed_batch = fixed_b,
            fixed_obs_len = target_t,
        )
        yield padded.to(target_device), seq_valid.to(target_device), sub_n, orig_t_obs


def _iter_tpu_static_chunks(
    batch: TensorDict,
    *,
    pad_token: int,
    target_device: torch.device,
    micro_batch: int = _TPU_YOMI_MICRO_BATCH,
    obs_buckets: tuple[int, ...] = _TPU_OBS_BUCKETS,
) -> list[tuple[TensorDict, torch.Tensor, int]]:
    """Backward-compatible helper returning static-shape TPU micro-batches as a list."""
    return [
        (chunk_batch, seq_valid, sub_n)
        for chunk_batch, seq_valid, sub_n, _orig_t in _yield_tpu_static_chunks(
            batch,
            pad_token = pad_token,
            target_device = target_device,
            micro_batch = micro_batch,
            obs_buckets = obs_buckets,
        )
    ]


def _accumulate_device_metrics(
    accum_tensors: dict[str, torch.Tensor],
    loss_out: dict[str, torch.Tensor | int | None],
    weight: float,
) -> None:
    """Accumulate detached scalar metrics on-device to avoid per-microbatch TPU host syncs."""
    for key in ("loss", "belief_loss", "token_accuracy", "reward_to_go_loss", "reward_to_go_mae"):
        val = loss_out.get(key)
        if isinstance(val, torch.Tensor):
            term = val.detach().float() * float(weight)
            if key in accum_tensors:
                accum_tensors[key] = accum_tensors[key] + term
            else:
                accum_tensors[key] = term


def _sync_device_metrics(accum_tensors: dict[str, torch.Tensor]) -> dict[str, float]:
    """Transfer all accumulated device metric scalars in a single host sync."""
    if not accum_tensors:
        return {}
    keys = list(accum_tensors.keys())
    vals = torch.stack([accum_tensors[k] for k in keys]).detach().cpu().tolist()
    return {k: float(v) for k, v in zip(keys, vals)}


def compute_batch_metrics(
    *,
    model: torch.nn.Module,
    batch: TensorDict,
    pad_token: int,
    reward_to_go_loss_weight: float = 1.0,
    amp_dtype: str | torch.dtype | None = None,
    micro_batch_size: int = 0,
    dynamic_seq_slice: bool = True,
    tpu_micro_batch_size: int = _TPU_YOMI_MICRO_BATCH,
    tpu_obs_buckets: tuple[int, ...] = _TPU_OBS_BUCKETS,
    tpu_loss_fn: Callable[..., tuple[torch.Tensor, ...]] | None = None,
) -> dict[str, float]:
    target_device = next(model.parameters()).device
    total_b = int(batch.batch_size[0])
    if total_b <= 0:
        raise RuntimeError("Training batch is empty.")

    was_training = bool(model.training)
    model.eval()
    eval_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    try:
        if is_tpu_device(target_device):
            accum_tensors: dict[str, torch.Tensor] = {}
            with torch.inference_mode():
                for chunk_batch, seq_valid, sub_n, orig_t_obs in _yield_tpu_static_chunks(
                    batch,
                    pad_token = int(pad_token),
                    target_device = target_device,
                    micro_batch = int(tpu_micro_batch_size),
                    obs_buckets = tpu_obs_buckets,
                ):
                    loss_out = _compute_loss_output_from_batch(
                        model = eval_model,
                        batch = chunk_batch,
                        pad_token = pad_token,
                        reward_to_go_loss_weight = float(reward_to_go_loss_weight),
                        amp_dtype = amp_dtype,
                        sequence_valid_mask = seq_valid,
                        obs_pos_offset = orig_t_obs,
                        tpu_loss_fn = tpu_loss_fn,
                    )
                    _accumulate_device_metrics(accum_tensors, loss_out, float(sub_n) / float(total_b))
            return _sync_device_metrics(accum_tensors)

        eff_mb = int(micro_batch_size) if int(micro_batch_size) > 0 else total_b
        use_dyn = bool(dynamic_seq_slice) and (target_device.type == "cuda")
        if eff_mb < total_b:
            accum_c: dict[str, float] = {}
            with torch.inference_mode():
                for start in range(0, total_b, eff_mb):
                    end = min(start + eff_mb, total_b)
                    sub = batch[start:end]
                    orig_t_obs = int(sub["obs_prefix_tokens"].shape[1]) if use_dyn else None
                    if use_dyn:
                        sub = _slice_yomi_obs_dynamic(sub, align = 16, min_len = 16)
                    sub = _move_yomi_batch(sub, target_device)
                    loss_out = _compute_loss_output_from_batch(
                        model = eval_model,
                        batch = sub,
                        pad_token = pad_token,
                        reward_to_go_loss_weight = float(reward_to_go_loss_weight),
                        amp_dtype = amp_dtype,
                        obs_pos_offset = orig_t_obs,
                    )
                    m = _metrics_from_loss_output(loss_out)
                    w = float(end - start) / float(total_b)
                    for k, v in m.items():
                        accum_c[k] = accum_c.get(k, 0.0) + v * w
            return accum_c

        orig_t_obs = int(batch["obs_prefix_tokens"].shape[1]) if use_dyn else None
        if use_dyn:
            batch = _slice_yomi_obs_dynamic(batch, align = 16, min_len = 16)
        batch = _move_yomi_batch(batch, target_device)
        with torch.inference_mode():
            loss_out = _compute_loss_output_from_batch(
                model = eval_model,
                batch = batch,
                pad_token = pad_token,
                reward_to_go_loss_weight = float(reward_to_go_loss_weight),
                amp_dtype = amp_dtype,
                obs_pos_offset = orig_t_obs,
            )
        return _metrics_from_loss_output(loss_out)
    finally:
        if was_training:
            model.train()


def run_training_step(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | MultiOptimizer,
    batch: TensorDict,
    pad_token: int,
    grad_max_norm: float,
    reward_to_go_loss_weight: float = 1.0,
    amp_dtype: str | torch.dtype | None = None,
    clip_and_step_fn: Callable[[], None] | None = None,
    micro_batch_size: int = 0,
    dynamic_seq_slice: bool = True,
    tpu_micro_batch_size: int = _TPU_YOMI_MICRO_BATCH,
    tpu_obs_buckets: tuple[int, ...] = _TPU_OBS_BUCKETS,
    tpu_loss_fn: Callable[..., tuple[torch.Tensor, ...]] | None = None,
) -> dict[str, float]:
    target_device = next(model.parameters()).device
    total_b = int(batch.batch_size[0])
    if total_b <= 0:
        raise RuntimeError("Training batch is empty.")
    model.train()
    optimizer.zero_grad(set_to_none = True)

    if is_tpu_device(target_device):
        fixed_b = max(1, int(tpu_micro_batch_size))
        num_chunks = (total_b + fixed_b - 1) // fixed_b
        accum_tensors: dict[str, torch.Tensor] = {}
        for chunk_batch, seq_valid, sub_n, orig_t_obs in _yield_tpu_static_chunks(
            batch,
            pad_token = int(pad_token),
            target_device = target_device,
            micro_batch = fixed_b,
            obs_buckets = tpu_obs_buckets,
        ):
            loss_out = _compute_loss_output_from_batch(
                model = model,
                batch = chunk_batch,
                pad_token = pad_token,
                reward_to_go_loss_weight = float(reward_to_go_loss_weight),
                amp_dtype = amp_dtype,
                sequence_valid_mask = seq_valid,
                obs_pos_offset = orig_t_obs,
                tpu_loss_fn = tpu_loss_fn,
            )
            loss_tensor = loss_out["loss"]
            if not isinstance(loss_tensor, torch.Tensor):
                raise RuntimeError("Training loss must be a tensor.")
            weight = float(sub_n) / float(total_b)
            if num_chunks == 1:
                scaled_loss = loss_tensor
            else:
                weight_t = torch.tensor(weight, dtype = loss_tensor.dtype, device = target_device)
                scaled_loss = loss_tensor * weight_t
            scaled_loss.backward()
            _accumulate_device_metrics(accum_tensors, loss_out, weight)
        if clip_and_step_fn is not None:
            clip_and_step_fn()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_max_norm))
            optimizer.step()
        return _sync_device_metrics(accum_tensors)

    eff_mb = int(micro_batch_size) if int(micro_batch_size) > 0 else total_b
    use_dyn = bool(dynamic_seq_slice) and (target_device.type == "cuda")
    starts = list(range(0, total_b, eff_mb))
    num_chunks = len(starts)
    accum_cuda: dict[str, float] = {}
    for c_idx, start in enumerate(starts):
        end = min(start + eff_mb, total_b)
        sub_n = end - start
        is_last = (c_idx == num_chunks - 1)
        sub = batch if num_chunks == 1 else batch[start:end]
        orig_t_obs = int(sub["obs_prefix_tokens"].shape[1]) if use_dyn else None
        if use_dyn:
            sub = _slice_yomi_obs_dynamic(sub, align = 16, min_len = 16)
        sub = _move_yomi_batch(sub, target_device)
        with _ddp_sync_context(model, should_sync = is_last):
            loss_out = _compute_loss_output_from_batch(
                model = model,
                batch = sub,
                pad_token = pad_token,
                reward_to_go_loss_weight = float(reward_to_go_loss_weight),
                amp_dtype = amp_dtype,
                obs_pos_offset = orig_t_obs,
            )
            loss_tensor = loss_out["loss"]
            if not isinstance(loss_tensor, torch.Tensor):
                raise RuntimeError("Training loss must be a tensor.")
            weight = float(sub_n) / float(total_b)
            scaled_loss = loss_tensor if num_chunks == 1 else (loss_tensor * weight)
            scaled_loss.backward()
        m = _metrics_from_loss_output(loss_out)
        for k, v in m.items():
            accum_cuda[k] = accum_cuda.get(k, 0.0) + v * weight

    if clip_and_step_fn is not None:
        clip_and_step_fn()
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_max_norm))
        optimizer.step()
    return accum_cuda


__all__ = [
    "FusedYomiForwardLoss",
    "PureBucketBatchPlanner",
    "TpuChunkPrefetcher",
    "TpuSuperStepPrefetcher",
    "compute_batch_metrics",
    "make_fused_tpu_forward_loss",
    "make_tpu_compiled_loss_fn",
    "run_prebuilt_tpu_training_step",
    "run_super_tpu_training_step",
    "run_training_step",
]
