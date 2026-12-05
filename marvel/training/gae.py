"""Generalized advantage estimation for MARVEL training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from marvel.model.tensordict import TensorDict


@dataclass(frozen = True)
class GAEFromValueOutput:
    player_advantage: torch.Tensor  # [B, T]
    player_state_value: torch.Tensor  # [B, T]


@dataclass(frozen = True)
class GAEFromQValueOutput:
    player_advantage: torch.Tensor  # [B, T]
    qvalue_lbd_true: torch.Tensor  # [B, T, P]
    qvalue_td1_true: torch.Tensor  # [B, T, P]


def mix_doudizhu_win_rewards(
    rewards: torch.Tensor,
    win_reward_weight: float = 0.0,
) -> torch.Tensor:
    """Blend raw DouDiZhu bomb-multiplied rewards with fixed zero-sum win/loss rewards `(±2, ∓1, ∓1)`.

    Leaves the underlying rollout/replay rewards unmodified; intended solely for GAE target
    computation when ``0 < win_reward_weight <= 1``.
    """
    w = float(win_reward_weight)
    if w <= 0.0:
        return rewards
    if rewards.shape[-1] != 3:
        raise ValueError(f"mix_doudizhu_win_rewards expects 3 players, got shape {tuple(rewards.shape)}.")
    role_scale = rewards.new_tensor((2.0, 1.0, 1.0))
    return (1.0 - w) * rewards + w * (rewards.sign() * role_scale)


def compute_gae_from_value(
    rollout: TensorDict,
    state_values: torch.Tensor,
    *,
    discount_gamma: float = 1.0,
    gae_lambda: float = 0.95,
    rewards_override: torch.Tensor | None = None,
) -> GAEFromValueOutput:
    """Compute GAE advantages/value targets from rollout rewards and predicted values.

    Parameters
    ----------
    rollout:
        Rollout TensorDict containing ``num_steps``, ``player_ids``, and ``rewards``.
    state_values:
        Value estimates shaped like ``rollout['rewards']`` (typically
        ``agent_model(...).state_values``).
    discount_gamma:
        Discount factor for bootstrapping.
    gae_lambda:
        Lambda parameter for generalized advantage estimation.
    """
    num_steps = rollout["num_steps"]
    player_ids = rollout["player_ids"]
    rewards = rollout["rewards"] if rewards_override is None else rewards_override

    B, T, P = rewards.shape
    device = rewards.device

    if state_values.shape != (B, T, P):
        raise ValueError(
            f"state_values must have shape {(B, T, P)}, received {tuple(state_values.shape)}."
        )
    if player_ids.shape != (B, T):
        raise ValueError(
            f"player_ids must have shape {(B, T)}, received {tuple(player_ids.shape)}."
        )
    if player_ids.device != device:
        player_ids = player_ids.to(device)

    if T == 0:
        empty = torch.zeros((B, 0), device = device, dtype = state_values.dtype)
        return GAEFromValueOutput(player_advantage = empty, player_state_value = empty)

    dtype = state_values.dtype
    rewards = rewards.to(dtype = dtype)
    time_range = torch.arange(T, device = device)
    history_mask = time_range.unsqueeze(0) < num_steps.unsqueeze(1)  # [B, T]
    player_mask = history_mask & (player_ids >= 0)  # [B, T]

    history_mask_f = history_mask.to(dtype = dtype).unsqueeze(-1)  # [B, T, 1]
    rewards = rewards * history_mask_f
    state_values = state_values * history_mask_f

    player_range = torch.arange(P, device = device).view(1, 1, P)
    acting_mask = (
        (player_ids.unsqueeze(-1) == player_range)
        & (player_ids.unsqueeze(-1) >= 0)
        & history_mask.unsqueeze(-1)
    )  # [B, T, P]
    acting_mask_f = acting_mask.to(dtype = dtype)

    # Vectorized exact equivalence of the backward per-player GAE recurrence (zero Python loop!).
    # For each acting step t of player p, let next_t = min{s > t : acting_mask[b, s, p]} (or T if none).
    #   reward_seg[b, t, p] = sum_{s=t}^{next_t - 1} gamma^(s - t) * rewards[b, s, p]
    #   delta[b, t, p] = reward_seg[b, t, p] + gamma^(next_t - t) * V[b, next_t, p] - V[b, t, p]
    #   gae[b, t, p] = sum_{s=t}^{T - 1} (gamma * lambda)^(s - t) * (acting_mask[b, s, p] * delta[b, s, p])
    acting_bpt = acting_mask.transpose(1, 2)  # [B, P, T]
    s_idx = time_range.view(1, 1, 1, T)
    t_idx = time_range.view(1, 1, T, 1)
    strict_upper = s_idx > t_idx  # [1, 1, T, T]
    t_sentinel = torch.full((1, 1, 1, 1), T, device = device, dtype = torch.long)
    cand = torch.where(
        strict_upper & acting_bpt.unsqueeze(2),
        s_idx.expand(B, P, T, T),
        t_sentinel,
    )
    next_t = cand.amin(dim = -1)  # [B, P, T] in 1..T

    diff = time_range.unsqueeze(0) - time_range.unsqueeze(1)  # [T, T]: s - t
    upper_mask = diff >= 0
    gamma_f = float(discount_gamma)
    if gamma_f == 0.0:
        gamma_matrix = torch.eye(T, device = device, dtype = dtype)
    else:
        gamma_matrix = torch.where(
            upper_mask,
            torch.pow(
                torch.as_tensor(gamma_f, device = device, dtype = torch.float32),
                diff.clamp(min = 0).to(dtype = torch.float32),
            ),
            torch.zeros((T, T), device = device, dtype = torch.float32),
        ).to(dtype = dtype)

    seg_mask = (s_idx >= t_idx) & (s_idx < next_t.unsqueeze(-1))  # [B, P, T, T]
    seg_weights = gamma_matrix.view(1, 1, T, T) * seg_mask.to(dtype = dtype)
    rewards_bpt = rewards.transpose(1, 2)  # [B, P, T]
    reward_seg = torch.matmul(seg_weights, rewards_bpt.unsqueeze(-1)).squeeze(-1).transpose(1, 2)  # [B, T, P]

    values_padded = torch.cat(
        [
            state_values.transpose(1, 2),
            torch.zeros((B, P, 1), device = device, dtype = dtype),
        ],
        dim = -1,
    )  # [B, P, T + 1]
    next_val = torch.gather(values_padded, dim = -1, index = next_t)  # [B, P, T]
    if gamma_f == 0.0:
        discounted_next_value = torch.zeros((B, T, P), device = device, dtype = dtype)
    else:
        dt = (next_t - time_range.view(1, 1, T)).clamp(min = 1)
        gamma_dt = torch.pow(
            torch.as_tensor(gamma_f, device = device, dtype = torch.float32),
            dt.to(dtype = torch.float32),
        ).to(dtype = dtype)
        discounted_next_value = (next_val * gamma_dt).transpose(1, 2)  # [B, T, P]

    delta_masked = (reward_seg + discounted_next_value - state_values) * acting_mask_f
    decay = gamma_f * float(gae_lambda)
    if decay == 0.0:
        gae_all = delta_masked
    else:
        decay_matrix = torch.where(
            upper_mask,
            torch.pow(
                torch.as_tensor(decay, device = device, dtype = torch.float32),
                diff.clamp(min = 0).to(dtype = torch.float32),
            ),
            torch.zeros((T, T), device = device, dtype = torch.float32),
        ).to(dtype = dtype)
        gae_all = torch.einsum("ts,bsp->btp", decay_matrix, delta_masked)

    masked_gae = gae_all * acting_mask_f
    player_mask_f = player_mask.to(dtype = dtype)
    player_advantage = masked_gae.sum(dim = -1) * player_mask_f
    player_state_value = ((state_values + masked_gae) * acting_mask_f).sum(dim = -1) * player_mask_f

    return GAEFromValueOutput(
        player_advantage = player_advantage,
        player_state_value = player_state_value,
    )


def compute_gae_from_value_and_qpred(
    rollout: TensorDict,
    *,
    value: torch.Tensor,
    qvalue_pred: torch.Tensor,
    discount_gamma: float = 1.0,
    gae_lambda: float = 0.95,
    rewards_override: torch.Tensor | None = None,
) -> GAEFromQValueOutput:
    """Compute TD(lambda)/TD(1) targets and advantages directly from [B, T, P] V_pi and Q_taken."""
    num_steps = rollout["num_steps"]
    player_ids = rollout["player_ids"]
    dtype = qvalue_pred.dtype
    device = qvalue_pred.device
    rewards = (rollout["rewards"] if rewards_override is None else rewards_override).to(dtype = dtype)

    B, T = player_ids.shape
    P = rewards.shape[-1]
    if value.shape != (B, T, P):
        raise ValueError(f"value must have shape {(B, T, P)}, received {tuple(value.shape)}.")
    if qvalue_pred.shape != (B, T, P):
        raise ValueError(f"qvalue_pred must have shape {(B, T, P)}, received {tuple(qvalue_pred.shape)}.")

    time_range = torch.arange(T, device = device).unsqueeze(0)
    history_mask = time_range < num_steps.unsqueeze(1)
    history_mask_f = history_mask.to(dtype = dtype).unsqueeze(-1)  # [B, T, 1]

    value = value.to(dtype = dtype) * history_mask_f
    qvalue_pred = qvalue_pred * history_mask_f
    rewards = rewards * history_mask_f

    next_value = torch.cat(
        [
            value[:, 1:, :],
            torch.zeros((B, 1, P), device = device, dtype = dtype),
        ],
        dim = 1,
    )
    qvalue_td1_true = next_value * discount_gamma + rewards
    delta = qvalue_td1_true - qvalue_pred

    decay = float(discount_gamma) * float(gae_lambda)
    if decay == 0.0:
        qvalue_lbd_true = qvalue_td1_true
    else:
        idx = torch.arange(T, device = device)
        diff = idx.unsqueeze(0) - idx.unsqueeze(1)  # [T, T]: s - t
        upper_mask = diff >= 0
        discount_matrix = torch.where(
            upper_mask,
            torch.pow(
                torch.as_tensor(decay, device = device, dtype = torch.float32),
                diff.clamp(min = 0).to(dtype = torch.float32),
            ),
            torch.zeros((T, T), device = device, dtype = torch.float32),
        ).to(dtype = dtype)
        qerror = torch.einsum("ts,bsp->btp", discount_matrix, delta)
        qvalue_lbd_true = qvalue_pred + qerror

    advantages = qvalue_lbd_true - value
    player_mask = history_mask & (player_ids >= 0)
    acting_players = player_ids.clamp(min = 0)
    player_oh = F.one_hot(acting_players.to(dtype = torch.long), num_classes = P).to(
        dtype = advantages.dtype
    )
    player_advantage = (advantages * player_oh).sum(dim = 2)
    player_advantage = player_advantage * player_mask.to(player_advantage.dtype)

    return GAEFromQValueOutput(
        player_advantage = player_advantage,
        qvalue_lbd_true = qvalue_lbd_true,
        qvalue_td1_true = qvalue_td1_true,
    )


def compute_gae_from_qvalue(
    rollout: TensorDict,
    state_qvalues: torch.Tensor,
    *,
    avail_probs_new: torch.Tensor | None = None,
    discount_gamma: float = 1.0,
    gae_lambda: float = 0.95,
    rewards_override: torch.Tensor | None = None,
) -> GAEFromQValueOutput:
    """Compute GAE-style lambda advantages from rollout rewards and predicted Q-values.

    This helper is used by the VRPO Q-critic trainer:

    - `V_pi(s)` is computed as the on-policy expectation `E_a[Q(s, a)]`
      using `avail_probs_new`.
    - `Q_lambda(s, a)` is computed via TD(lambda) bootstrapping using
      `V_pi(s_{t+1})`.
    - `A_pi(s, a) = Q_lambda(s, a) - V_pi(s)` is gathered for the acting
      player at each step.

    Parameters
    ----------
    rollout:
        Rollout TensorDict containing ``num_steps``, ``player_ids``, ``rewards``,
        ``action_taken``, and optionally ``avail_probs``.
    state_qvalues:
        Q-value estimates shaped ``[B, T, A, P]`` (typically critic_model(...).qvalues).
    avail_probs_new:
        Action probabilities shaped ``[B, T, A]`` used to form `V_pi(s)` and
        bootstrap targets. If omitted, the rollout-time `avail_probs` are used.
    discount_gamma:
        Discount factor for bootstrapping.
    gae_lambda:
        Lambda parameter for TD(lambda).
    """
    num_steps = rollout["num_steps"]
    player_ids = rollout["player_ids"]
    rewards = (rollout["rewards"] if rewards_override is None else rewards_override).to(dtype = state_qvalues.dtype)
    action_taken = rollout["action_taken"].to(dtype = torch.long)
    if avail_probs_new is None:
        avail_probs_new = rollout["avail_probs"]

    B, T = player_ids.shape
    if state_qvalues.shape[:2] != (B, T):
        raise ValueError("state_qvalues leading dims must match rollout [B, T].")
    if avail_probs_new.shape[:2] != (B, T):
        raise ValueError("avail_probs_new leading dims must match rollout [B, T].")
    if action_taken.shape != (B, T):
        raise ValueError("rollout['action_taken'] must have shape [B, T].")

    A = avail_probs_new.shape[-1]
    if state_qvalues.shape[2] != A:
        raise ValueError("state_qvalues action dim must match avail_probs_new.")

    P = rewards.shape[-1]
    if state_qvalues.shape[-1] != P:
        raise ValueError("state_qvalues player dim must match rollout rewards.")

    value = (state_qvalues * avail_probs_new.unsqueeze(-1)).sum(dim = 2)  # [B, T, P]
    action_oh = F.one_hot(action_taken.clamp(min = 0, max = A - 1), num_classes = A).to(
        dtype = state_qvalues.dtype
    ).unsqueeze(-1)
    qvalue_pred = (state_qvalues * action_oh).sum(dim = 2)  # [B, T, P]

    return compute_gae_from_value_and_qpred(
        rollout,
        value = value,
        qvalue_pred = qvalue_pred,
        discount_gamma = discount_gamma,
        gae_lambda = gae_lambda,
        rewards_override = rewards,
    )


__all__ = [
    "GAEFromValueOutput",
    "GAEFromQValueOutput",
    "compute_gae_from_value",
    "compute_gae_from_value_and_qpred",
    "compute_gae_from_qvalue",
    "mix_doudizhu_win_rewards",
]
