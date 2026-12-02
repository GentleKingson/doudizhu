from __future__ import annotations

from typing import Callable

import torch

from marvel.device import autocast_context, is_tpu_device
from marvel.model.tensordict import TensorDict
from marvel.optim.common import MultiOptimizer

from yomi.training.loss import masked_belief_candidate_nll, masked_reward_to_go_huber


_TPU_BATCH_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
_TPU_OBS_BUCKETS = (32, 64, 128, 177)


def _next_bucket(size: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if size <= b:
            return b
    return size


def _pad_yomi_batch_for_tpu(batch: TensorDict, *, pad_token: int) -> tuple[TensorDict, torch.Tensor]:
    """Pad variable-size Yomi batch along B and T_obs to static TPU buckets on CPU."""
    B = int(batch.batch_size[0])
    target_B = _next_bucket(B, _TPU_BATCH_BUCKETS)
    T_obs = int(batch["obs_prefix_tokens"].shape[1])
    target_T = _next_bucket(T_obs, _TPU_OBS_BUCKETS)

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


def _mark_batch_axis_dynamic(tensor: torch.Tensor) -> None:
    dynamo = getattr(torch, "_dynamo", None)
    mark_dynamic = getattr(dynamo, "maybe_mark_dynamic", None)
    if mark_dynamic is None:
        mark_dynamic = getattr(dynamo, "mark_dynamic", None)
    if mark_dynamic is None or tensor.ndim <= 0:
        return
    mark_dynamic(tensor, 0)


def _mark_model_batch_axis_dynamic(batch: TensorDict) -> None:
    for key in _MODEL_BATCH_FIELDS:
        _mark_batch_axis_dynamic(batch[key])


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
) -> dict[str, torch.Tensor | int | None]:
    reward_weight = float(reward_to_go_loss_weight)
    if reward_weight < 0.0:
        raise RuntimeError(f"reward_to_go_loss_weight must be non-negative, got {reward_weight}.")

    device = batch["obs_prefix_tokens"].device
    on_tpu = is_tpu_device(device)
    do_validate = (not on_tpu) if validate is None else bool(validate)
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
        out = model(
            obs_prefix_tokens = batch["obs_prefix_tokens"],
            obs_prefix_mask = batch["obs_prefix_mask"],
            state_channels = batch["state_channels"],
            belief_input_tokens = batch["belief_input_tokens"],
            candidate_tokens = batch["candidate_tokens"],
            candidate_valid = batch["candidate_valid"],
            reward_to_go_input_tokens = reward_to_go_input_tokens,
        )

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


def compute_batch_metrics(
    *,
    model: torch.nn.Module,
    batch: TensorDict,
    pad_token: int,
    reward_to_go_loss_weight: float = 1.0,
    amp_dtype: str | torch.dtype | None = None,
) -> dict[str, float]:
    target_device = next(model.parameters()).device
    if int(batch.batch_size[0]) <= 0:
        raise RuntimeError("Training batch is empty.")
    seq_valid: torch.Tensor | None = None
    if is_tpu_device(target_device):
        batch, seq_valid = _pad_yomi_batch_for_tpu(batch, pad_token = int(pad_token))
        seq_valid = seq_valid.to(target_device)
    batch = batch.to(target_device)

    was_training = bool(model.training)
    model.eval()
    with torch.inference_mode():
        loss_out = _compute_loss_output_from_batch(
            model = model,
            batch = batch,
            pad_token = pad_token,
            reward_to_go_loss_weight = float(reward_to_go_loss_weight),
            amp_dtype = amp_dtype,
            sequence_valid_mask = seq_valid,
        )
    if was_training:
        model.train()
    return _metrics_from_loss_output(loss_out)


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
) -> dict[str, float]:
    target_device = next(model.parameters()).device
    if int(batch.batch_size[0]) <= 0:
        raise RuntimeError("Training batch is empty.")
    seq_valid: torch.Tensor | None = None
    if is_tpu_device(target_device):
        batch, seq_valid = _pad_yomi_batch_for_tpu(batch, pad_token = int(pad_token))
        seq_valid = seq_valid.to(target_device)
    batch = batch.to(target_device)
    model.train()
    optimizer.zero_grad(set_to_none = True)

    loss_out = _compute_loss_output_from_batch(
        model = model,
        batch = batch,
        pad_token = pad_token,
        reward_to_go_loss_weight = float(reward_to_go_loss_weight),
        amp_dtype = amp_dtype,
        sequence_valid_mask = seq_valid,
    )
    loss_tensor = loss_out["loss"]
    if not isinstance(loss_tensor, torch.Tensor):
        raise RuntimeError("Training loss must be a tensor.")
    loss_tensor.backward()
    if clip_and_step_fn is not None:
        clip_and_step_fn()
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_max_norm))
        optimizer.step()
    return _metrics_from_loss_output(loss_out)


__all__ = ["compute_batch_metrics", "run_training_step"]
