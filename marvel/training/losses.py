"""Loss computation functions for MARVEL training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from marvel.model.tensordict import TensorDict


@dataclass(frozen = True)
class ClippedPGLossOutput:
    pg_loss_mean: torch.Tensor
    clip_frac: torch.Tensor
    kl_unif_mean: torch.Tensor
    kl_ref_mean: torch.Tensor
    adv_mean: torch.Tensor
    adv_std: torch.Tensor
    kl_anchor_mean: torch.Tensor | None = None


@dataclass(frozen = True)
class ValueLossOutput:
    value_loss_mean: torch.Tensor


@dataclass(frozen = True)
class QValueLossOutput:
    qv_lbd_loss_mean: torch.Tensor
    qv_td1_loss_mean: torch.Tensor


def compute_clipped_pg_loss(
    rollout: TensorDict,
    *,
    clip_coef: float | torch.Tensor,
    avail_probs_new: torch.Tensor,
    player_advantage: torch.Tensor,
    role_balanced_advantage: bool = False,
    seat_mask: torch.Tensor | None = None,
    adv_norm_mean: torch.Tensor | None = None,
    adv_norm_std: torch.Tensor | None = None,
    anchor_probs: torch.Tensor | None = None,
) -> ClippedPGLossOutput:
    """Compute the PPO clipped policy gradient objective terms.

    Derives `action_prob_new`/`action_prob_ref` from the rollout's taken actions, reference
    probabilities from `rollout['avail_probs']`, and the regularization KL term from
    `rollout['avail_weights']`.

    Loss terms
    ----------
    pg_loss_mean:
        PPO clipped surrogate objective, averaged over valid acting-player timesteps:
        ``mean(max(-A_t * r_t, -A_t * clip(r_t, 1-eps, 1+eps)))``.
    clip_frac:
        Fraction of valid samples where ``|r_t - 1| > clip_coef``.
    kl_unif_mean:
        Batch-local-normalized mean ``KL(pi_new || pi_unif_on_legal_actions)``.
    kl_ref_mean:
        Batch-local-normalized mean ``KL(pi_new || pi_ref)``.
    adv_mean / adv_std:
        Mean/std of masked advantages before the internal z-score normalization used by PPO.
    """
    player_ids = rollout["player_ids"]
    num_steps = rollout["num_steps"]
    action_taken = rollout["action_taken"].to(dtype = torch.long)
    avail_weights = rollout["avail_weights"]
    avail_probs_ref = rollout["avail_probs"].to(dtype = avail_probs_new.dtype)

    B, T = player_ids.shape
    if avail_probs_new.shape[:2] != (B, T):
        raise ValueError("avail_probs_new leading dims must match rollout [B, T].")
    if avail_probs_ref.shape != avail_probs_new.shape:
        raise ValueError("avail_probs_ref must have the same shape as avail_probs_new.")
    if player_advantage.shape != (B, T):
        raise ValueError("player_advantage must have shape [B, T].")
    if action_taken.shape != (B, T):
        raise ValueError("rollout['action_taken'] must have shape [B, T].")

    A = avail_probs_new.shape[-1]
    if avail_weights.shape != (B, T, A):
        raise ValueError("rollout['avail_weights'] must have shape [B, T, A].")

    time_range = torch.arange(T, device = player_ids.device).unsqueeze(0)
    history_mask = time_range < num_steps.unsqueeze(1)
    player_mask = history_mask & (player_ids >= 0)
    if seat_mask is not None:
        player_mask = player_mask & seat_mask.to(dtype = torch.bool, device = player_ids.device)
    mask_f = player_mask.to(dtype = avail_probs_new.dtype)
    valid_count = mask_f.sum().clamp(min = 1.0)

    action_oh = F.one_hot(action_taken.clamp(min = 0, max = A - 1), num_classes = A).to(
        dtype = avail_probs_new.dtype
    )
    action_prob_new = (avail_probs_new * action_oh).sum(dim = 2)
    action_prob_ref = (avail_probs_ref * action_oh).sum(dim = 2)

    avail_probs_unif = avail_weights / avail_weights.sum(dim = -1, keepdim = True).clamp(min = 1e-8)

    # Static-shape masked formulation (avoids data-dependent boolean indexing on TPU/XLA).
    ones_bt = torch.ones_like(action_prob_new)
    safe_action_prob_new = torch.where(player_mask, action_prob_new, ones_bt)
    safe_action_prob_ref = torch.where(player_mask, action_prob_ref, ones_bt)

    logratio = safe_action_prob_new.log() - safe_action_prob_ref.log()
    ratio = logratio.exp()

    eps = 1e-9
    avail_probs_new_safe = avail_probs_new + eps
    log_avail_probs_new_safe = avail_probs_new_safe.log()
    kl_unif = (
        avail_probs_new_safe
        * (log_avail_probs_new_safe - (avail_probs_unif + eps).log())
    ).sum(dim = -1)

    kl_ref = (
        avail_probs_new_safe
        * (log_avail_probs_new_safe - (avail_probs_ref + eps).log())
    ).sum(dim = -1)

    kl_unif_mean = (kl_unif * mask_f).sum() / valid_count
    kl_ref_mean = (kl_ref * mask_f).sum() / valid_count
    kl_anchor_mean: torch.Tensor | None = None
    if anchor_probs is not None:
        anchor_safe = anchor_probs.to(dtype = avail_probs_new.dtype) + eps
        kl_anchor = (
            avail_probs_new_safe
            * (log_avail_probs_new_safe - anchor_safe.log())
        ).sum(dim = -1)
        kl_anchor_mean = (kl_anchor * mask_f).sum() / valid_count

    clip_t = clip_coef.to(dtype = ratio.dtype, device = ratio.device) if isinstance(clip_coef, torch.Tensor) else clip_coef
    clipped = ((ratio - 1.0).abs() > clip_t).to(dtype = mask_f.dtype)
    clip_frac = (clipped * mask_f).sum() / valid_count

    adv = player_advantage.to(dtype = avail_probs_new.dtype)
    if (not role_balanced_advantage) and (adv_norm_mean is not None) and (adv_norm_std is not None):
        adv_mean = adv_norm_mean.to(dtype = adv.dtype, device = adv.device)
        adv_std = adv_norm_std.to(dtype = adv.dtype, device = adv.device)
        norm_adv = (adv - adv_mean) / (adv_std + 1e-8)
    else:
        adv_mean = (adv * mask_f).sum() / valid_count
        adv_centered = (adv - adv_mean) * mask_f
        var_denom = (mask_f.sum() - 1.0).clamp(min = 1.0)
        adv_std = torch.sqrt((adv_centered * adv_centered).sum() / var_denom)
        if role_balanced_advantage:
            # Normalize landlord (player 0, payoff ±2) and peasants (players >0, payoff ±1) separately
            # using static-shape masked ops so both roles contribute balanced policy gradient scale.
            landlord_mask = player_mask & (player_ids == 0)
            peasant_mask = player_mask & (player_ids > 0)
            ll_f = landlord_mask.to(dtype = adv.dtype)
            pe_f = peasant_mask.to(dtype = adv.dtype)

            ll_cnt = ll_f.sum().clamp(min = 1.0)
            ll_mean = (adv * ll_f).sum() / ll_cnt
            ll_cent = (adv - ll_mean) * ll_f
            ll_std = torch.sqrt((ll_cent * ll_cent).sum() / (ll_f.sum() - 1.0).clamp(min = 1.0))
            norm_ll = (adv - ll_mean) / (ll_std + 1e-8)

            pe_cnt = pe_f.sum().clamp(min = 1.0)
            pe_mean = (adv * pe_f).sum() / pe_cnt
            pe_cent = (adv - pe_mean) * pe_f
            pe_std = torch.sqrt((pe_cent * pe_cent).sum() / (pe_f.sum() - 1.0).clamp(min = 1.0))
            norm_pe = (adv - pe_mean) / (pe_std + 1e-8)

            norm_adv = torch.where(landlord_mask, norm_ll, norm_pe)
        else:
            norm_adv = (adv - adv_mean) / (adv_std + 1e-8)

    pg_loss1 = -norm_adv * ratio
    pg_loss2 = -norm_adv * torch.clamp(
        ratio,
        1.0 - clip_t,
        1.0 + clip_t,
    )
    pg_loss_mean = (torch.max(pg_loss1, pg_loss2) * mask_f).sum() / valid_count

    return ClippedPGLossOutput(
        pg_loss_mean = pg_loss_mean,
        clip_frac = clip_frac,
        kl_unif_mean = kl_unif_mean,
        kl_ref_mean = kl_ref_mean,
        adv_mean = adv_mean,
        adv_std = adv_std,
        kl_anchor_mean = kl_anchor_mean,
    )


def _huber_loss_elementwise(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    delta: float = 10.0,
) -> torch.Tensor:
    """Elementwise Huber loss using TPU-native primitive ops (aten::huber_loss is unsupported on torch_tpu)."""
    diff = pred - target
    abs_diff = diff.abs()
    return torch.where(
        abs_diff < delta,
        0.5 * diff * diff,
        delta * (abs_diff - 0.5 * delta),
    )


def compute_value_loss(
    rollout: TensorDict,
    *,
    player_state_value_pred: torch.Tensor,
    player_state_value_target: torch.Tensor,
) -> ValueLossOutput:
    """Compute value-function regression loss for acting-player states.

    Loss terms
    ----------
    value_loss_mean:
        Mean Huber loss of ``V_pred`` vs ``V_target`` over valid acting-player timesteps.
    """
    player_ids = rollout["player_ids"]
    num_steps = rollout["num_steps"]

    B, T = player_ids.shape
    if player_state_value_pred.shape != (B, T):
        raise ValueError("player_state_value_pred must have shape [B, T].")
    if player_state_value_target.shape != (B, T):
        raise ValueError("player_state_value_target must have shape [B, T].")

    time_range = torch.arange(T, device = player_ids.device).unsqueeze(0)
    history_mask = time_range < num_steps.unsqueeze(1)
    player_mask = history_mask & (player_ids >= 0)

    per_elem = _huber_loss_elementwise(
        player_state_value_pred,
        player_state_value_target,
        delta = 10.0,
    )
    mask_f = player_mask.to(dtype = per_elem.dtype)
    value_loss_mean = (per_elem * mask_f).sum() / mask_f.sum().clamp(min = 1.0)

    return ValueLossOutput(value_loss_mean = value_loss_mean)


def compute_qvalue_loss_from_pred(
    rollout: TensorDict,
    qvalue_pred: torch.Tensor,
    *,
    qvalue_lbd_true: torch.Tensor,
    qvalue_td1_true: torch.Tensor,
) -> QValueLossOutput:
    """Compute critic regression losses directly from taken-action predictions [B, T, P]."""
    num_steps = rollout["num_steps"]
    player_ids = rollout["player_ids"]

    B, T = player_ids.shape
    if qvalue_pred.dim() != 3 or qvalue_pred.shape[:2] != (B, T):
        raise ValueError("qvalue_pred must have shape [B, T, P].")
    P = qvalue_pred.shape[2]
    if qvalue_lbd_true.shape != (B, T, P):
        raise ValueError("qvalue_lbd_true must have shape [B, T, P].")
    if qvalue_td1_true.shape != (B, T, P):
        raise ValueError("qvalue_td1_true must have shape [B, T, P].")

    time_range = torch.arange(T, device = player_ids.device).unsqueeze(0)
    history_mask = time_range < num_steps.unsqueeze(1)
    # Include trainer-controlled chance (-1) and acting players (>=0), but exclude
    # environment-controlled prefix chance (-2) from critic loss.
    train_mask = history_mask & (player_ids >= -1)

    per_elem_lbd = _huber_loss_elementwise(qvalue_pred, qvalue_lbd_true, delta = 10.0)
    per_elem_td1 = _huber_loss_elementwise(qvalue_pred, qvalue_td1_true, delta = 10.0)
    mask_f = train_mask.to(dtype = per_elem_lbd.dtype).unsqueeze(-1)
    denom = (mask_f.sum() * float(P)).clamp(min = 1.0)
    qv_lbd_loss_mean = (per_elem_lbd * mask_f).sum() / denom
    qv_td1_loss_mean = (per_elem_td1 * mask_f).sum() / denom

    return QValueLossOutput(
        qv_lbd_loss_mean = qv_lbd_loss_mean,
        qv_td1_loss_mean = qv_td1_loss_mean,
    )


def compute_qvalue_loss(
    rollout: TensorDict,
    state_qvalues: torch.Tensor,
    *,
    qvalue_lbd_true: torch.Tensor,
    qvalue_td1_true: torch.Tensor,
) -> QValueLossOutput:
    """Compute critic regression losses for taken-action Q-values.

    Loss terms
    ----------
    qv_lbd_loss_mean:
        Mean Huber loss of Q_pred vs Q_lambda_target over valid critic-training timesteps.
    qv_td1_loss_mean:
        Mean Huber loss of Q_pred vs Q_td1_target over the same mask.
    """
    player_ids = rollout["player_ids"]
    action_taken = rollout["action_taken"].to(dtype = torch.long)

    B, T = player_ids.shape
    if state_qvalues.shape[:2] != (B, T):
        raise ValueError("state_qvalues leading dims must match rollout [B, T].")
    if action_taken.shape != (B, T):
        raise ValueError("rollout['action_taken'] must have shape [B, T].")

    A = state_qvalues.shape[2]
    action_oh = F.one_hot(action_taken.clamp(min = 0, max = A - 1), num_classes = A).to(
        dtype = state_qvalues.dtype
    ).unsqueeze(-1)
    qvalue_pred = (state_qvalues * action_oh).sum(dim = 2)  # [B, T, P]
    return compute_qvalue_loss_from_pred(
        rollout,
        qvalue_pred,
        qvalue_lbd_true = qvalue_lbd_true,
        qvalue_td1_true = qvalue_td1_true,
    )

__all__ = [
    "ClippedPGLossOutput",
    "ValueLossOutput",
    "QValueLossOutput",
    "compute_clipped_pg_loss",
    "compute_value_loss",
    "compute_qvalue_loss_from_pred",
    "compute_qvalue_loss",
]
