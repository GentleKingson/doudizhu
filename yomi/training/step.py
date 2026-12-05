from __future__ import annotations

from contextlib import nullcontext
from typing import Callable

import torch

from marvel.device import autocast_context, is_tpu_device
from marvel.model.tensordict import TensorDict
from marvel.optim.common import MultiOptimizer

from yomi.training.loss import masked_belief_candidate_nll, masked_reward_to_go_huber


_TPU_BATCH_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
_TPU_OBS_BUCKETS = (32, 64, 128, 177)
_TPU_YOMI_MICRO_BATCH = 512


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


def _iter_tpu_static_chunks(
    batch: TensorDict,
    *,
    pad_token: int,
    target_device: torch.device,
    micro_batch: int = _TPU_YOMI_MICRO_BATCH,
) -> list[tuple[TensorDict, torch.Tensor, int]]:
    """Split a variable-size batch into uniform static-shape TPU micro-batches."""
    total_b = int(batch.batch_size[0])
    t_obs = int(batch["obs_prefix_tokens"].shape[1])
    target_t = _next_bucket(t_obs, _TPU_OBS_BUCKETS)
    # Use fixed static micro_batch (default 512) so XLA compiles a single graph regardless of root count.
    fixed_b = int(micro_batch)
    chunks: list[tuple[TensorDict, torch.Tensor, int]] = []
    for start in range(0, total_b, fixed_b):
        end = min(start + fixed_b, total_b)
        sub = batch[start:end]
        sub_n = end - start
        padded, seq_valid = _pad_yomi_batch_for_tpu(
            sub,
            pad_token = int(pad_token),
            fixed_batch = fixed_b,
            fixed_obs_len = target_t,
        )
        chunks.append((padded.to(target_device), seq_valid.to(target_device), sub_n))
    return chunks


def compute_batch_metrics(
    *,
    model: torch.nn.Module,
    batch: TensorDict,
    pad_token: int,
    reward_to_go_loss_weight: float = 1.0,
    amp_dtype: str | torch.dtype | None = None,
    micro_batch_size: int = 0,
    dynamic_seq_slice: bool = True,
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
            chunks = _iter_tpu_static_chunks(batch, pad_token = int(pad_token), target_device = target_device)
            accum: dict[str, float] = {}
            with torch.inference_mode():
                for chunk_batch, seq_valid, sub_n in chunks:
                    loss_out = _compute_loss_output_from_batch(
                        model = eval_model,
                        batch = chunk_batch,
                        pad_token = pad_token,
                        reward_to_go_loss_weight = float(reward_to_go_loss_weight),
                        amp_dtype = amp_dtype,
                        sequence_valid_mask = seq_valid,
                    )
                    m = _metrics_from_loss_output(loss_out)
                    w = float(sub_n) / float(total_b)
                    for k, v in m.items():
                        accum[k] = accum.get(k, 0.0) + v * w
            return accum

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
) -> dict[str, float]:
    target_device = next(model.parameters()).device
    total_b = int(batch.batch_size[0])
    if total_b <= 0:
        raise RuntimeError("Training batch is empty.")
    model.train()
    optimizer.zero_grad(set_to_none = True)

    if is_tpu_device(target_device):
        chunks = _iter_tpu_static_chunks(batch, pad_token = int(pad_token), target_device = target_device)
        accum: dict[str, float] = {}
        for chunk_batch, seq_valid, sub_n in chunks:
            loss_out = _compute_loss_output_from_batch(
                model = model,
                batch = chunk_batch,
                pad_token = pad_token,
                reward_to_go_loss_weight = float(reward_to_go_loss_weight),
                amp_dtype = amp_dtype,
                sequence_valid_mask = seq_valid,
            )
            loss_tensor = loss_out["loss"]
            if not isinstance(loss_tensor, torch.Tensor):
                raise RuntimeError("Training loss must be a tensor.")
            weight = float(sub_n) / float(total_b)
            scaled_loss = loss_tensor if len(chunks) == 1 else (loss_tensor * weight)
            scaled_loss.backward()
            m = _metrics_from_loss_output(loss_out)
            for k, v in m.items():
                accum[k] = accum.get(k, 0.0) + v * weight
        if clip_and_step_fn is not None:
            clip_and_step_fn()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_max_norm))
            optimizer.step()
        return accum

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


__all__ = ["compute_batch_metrics", "run_training_step"]
