from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from marvel.device import is_tpu_device


@dataclass(frozen = True)
class BeliefCandidateLoss:
    loss: torch.Tensor
    sequence_nll_sum: torch.Tensor
    active_rows_per_sequence: torch.Tensor
    num_active_rows: int
    token_accuracy: torch.Tensor


@dataclass(frozen = True)
class RewardToGoLoss:
    loss: torch.Tensor
    per_sequence_loss: torch.Tensor
    active_mask: torch.Tensor
    mae: torch.Tensor
    num_active: int


def masked_belief_candidate_nll(
    *,
    logits: torch.Tensor,
    target_index: torch.Tensor,
    target_mask: torch.Tensor,
    candidate_valid: torch.Tensor,
    validate: bool | None = None,
    sequence_valid_mask: torch.Tensor | None = None,
) -> BeliefCandidateLoss:
    if logits.ndim != 3:
        raise RuntimeError(f"logits must be [B, S, A], got {tuple(logits.shape)}")
    if target_index.shape != logits.shape[:2]:
        raise RuntimeError(
            "target_index shape mismatch: "
            f"{tuple(target_index.shape)} vs {tuple(logits.shape[:2])}"
        )
    if target_mask.shape != logits.shape[:2]:
        raise RuntimeError(
            "target_mask shape mismatch: "
            f"{tuple(target_mask.shape)} vs {tuple(logits.shape[:2])}"
        )
    if candidate_valid.shape != logits.shape:
        raise RuntimeError(
            "candidate_valid shape mismatch: "
            f"{tuple(candidate_valid.shape)} vs {tuple(logits.shape)}"
        )

    do_validate = (not is_tpu_device(logits.device)) if validate is None else bool(validate)
    active_rows = target_mask.to(dtype = torch.bool)
    if sequence_valid_mask is not None:
        seq_valid = sequence_valid_mask.to(device = logits.device, dtype = torch.bool)
        active_rows = active_rows & seq_valid.unsqueeze(1)
    else:
        seq_valid = None

    active_rows_per_sequence = active_rows.to(dtype = torch.int64).sum(dim = 1)
    target_index_long = target_index.to(dtype = torch.long)
    num_candidates = int(logits.shape[-1])
    safe_target_index = target_index_long.clamp(min = 0, max = max(num_candidates - 1, 0))

    if do_validate:
        num_active_rows = int(active_rows.sum().item())
        seq_check = active_rows_per_sequence <= 0
        if seq_valid is not None:
            seq_check = seq_check & seq_valid
        if bool(seq_check.any().item()):
            raise RuntimeError(
                "Per-sequence normalization requires at least one active belief row per sequence."
            )
        active_has_candidates = candidate_valid.to(dtype = torch.bool).any(dim = -1)
        if bool((active_rows & ~active_has_candidates).any().item()):
            raise RuntimeError("Active belief rows must have at least one valid candidate.")
        if bool((active_rows & (target_index_long < 0)).any().item()):
            raise RuntimeError("Active belief rows must have non-negative target_index.")
        if bool((active_rows & (target_index_long >= num_candidates)).any().item()):
            raise RuntimeError(
                f"target_index out of bounds for candidate axis: num_candidates={num_candidates}."
            )
        active_target_valid = candidate_valid.to(dtype = torch.bool).gather(
            dim = -1,
            index = safe_target_index.unsqueeze(-1),
        ).squeeze(-1)
        if bool((active_rows & ~active_target_valid).any().item()):
            raise RuntimeError("target_index must point to a valid candidate for every active belief row.")
    else:
        num_active_rows = -1

    flat_logits = logits.reshape(-1, num_candidates)
    flat_targets = safe_target_index.reshape(-1)
    row_nll = F.cross_entropy(flat_logits, flat_targets, reduction = "none").reshape_as(target_index_long)
    active_rows_float = active_rows.to(dtype = row_nll.dtype)
    sequence_nll_sum = (row_nll * active_rows_float).sum(dim = 1)
    row_denom = active_rows_float.sum(dim = 1).clamp(min = 1.0)
    sequence_nll = sequence_nll_sum / row_denom
    if seq_valid is not None:
        seq_f = seq_valid.to(dtype = sequence_nll.dtype)
        seq_denom = seq_f.sum().clamp(min = 1.0)
        loss = (sequence_nll * seq_f).sum() / seq_denom
    else:
        loss = sequence_nll.mean()

    with torch.no_grad():
        pred_rows = torch.argmax(logits, dim = -1)
        row_acc = (pred_rows == safe_target_index).to(dtype = logits.dtype)
        sequence_acc = (row_acc * active_rows_float).sum(dim = 1) / row_denom.to(dtype = logits.dtype)
        if seq_valid is not None:
            seq_f_acc = seq_valid.to(dtype = logits.dtype)
            acc = (sequence_acc * seq_f_acc).sum() / seq_f_acc.sum().clamp(min = 1.0)
        else:
            acc = sequence_acc.mean()

    return BeliefCandidateLoss(
        loss = loss,
        sequence_nll_sum = sequence_nll_sum,
        active_rows_per_sequence = active_rows_per_sequence,
        num_active_rows = num_active_rows,
        token_accuracy = acc,
    )


def masked_reward_to_go_huber(
    *,
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    delta: float = 10.0,
    validate: bool | None = None,
) -> RewardToGoLoss:
    if pred.ndim != 1:
        raise RuntimeError(f"reward_to_go pred must be [B], got {tuple(pred.shape)}")
    if target.shape != pred.shape:
        raise RuntimeError(
            "reward_to_go target shape mismatch: "
            f"{tuple(target.shape)} vs {tuple(pred.shape)}"
        )
    if mask.shape != pred.shape:
        raise RuntimeError(
            "reward_to_go mask shape mismatch: "
            f"{tuple(mask.shape)} vs {tuple(pred.shape)}"
        )

    do_validate = (not is_tpu_device(pred.device)) if validate is None else bool(validate)
    active = mask.to(dtype = torch.bool)
    if do_validate:
        num_active = int(active.sum().item())
        if num_active <= 0:
            raise RuntimeError("reward_to_go loss requires at least one active target.")
    else:
        num_active = -1
    if float(delta) <= 0.0:
        raise RuntimeError(f"reward_to_go Huber delta must be positive, got {float(delta)}.")

    diff = pred.to(dtype = torch.float32) - target.to(dtype = torch.float32)
    abs_diff = diff.abs()
    delta_f = float(delta)
    # Primitive-op Huber loss: matches F.huber_loss(..., reduction="none", delta=delta) while
    # remaining supported on native TorchTPU where aten::huber_loss is unimplemented.
    per_sequence_loss = torch.where(
        abs_diff < delta_f,
        0.5 * diff * diff,
        delta_f * (abs_diff - 0.5 * delta_f),
    )
    active_f = active.to(dtype = torch.float32)
    denom = active_f.sum().clamp(min = 1.0)
    return RewardToGoLoss(
        loss = (per_sequence_loss * active_f).sum() / denom,
        per_sequence_loss = per_sequence_loss * active_f,
        active_mask = active,
        mae = (diff.abs() * active_f).sum() / denom,
        num_active = num_active,
    )


__all__ = [
    "BeliefCandidateLoss",
    "RewardToGoLoss",
    "masked_belief_candidate_nll",
    "masked_reward_to_go_huber",
]
