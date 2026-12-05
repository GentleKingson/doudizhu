"""Shared DouDiZhu utility shaping and top-K action filtering helpers for Kagami search."""

from __future__ import annotations

from typing import Sequence

import numpy as np


DOUDIZHU_ROLE_SCALE = np.asarray((2.0, 1.0, 1.0), dtype = np.float64)


def shape_doudizhu_utility(
    rewards: np.ndarray,
    *,
    win_reward_weight: float = 0.5,
) -> np.ndarray:
    """Map raw DouDiZhu rewards ``[..., 3]`` to ``u(r; w) = (1 - w) * r + w * sign(r) * (2, 1, 1)``.

    Matches :func:`marvel.training.gae.mix_doudizhu_win_rewards` exactly:
    - ``w = 0.0``: pure bomb-multiplied score (ADP)
    - ``w = 0.5``: balanced WP+ADP utility matching EXP009_SEG2_SWA3 CentralCritic
    - ``w = 1.0``: pure zero-sum win/loss ``(±2, ∓1, ∓1)``
    """
    arr = np.asarray(rewards, dtype = np.float64)
    w = float(win_reward_weight)
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"win_reward_weight must be in [0.0, 1.0], got {w}.")
    if w == 0.0:
        return arr.copy()
    if arr.ndim == 0 or int(arr.shape[-1]) != 3:
        raise ValueError(f"shape_doudizhu_utility expects trailing dim 3, got shape {tuple(arr.shape)}.")
    return (1.0 - w) * arr + w * (np.sign(arr) * DOUDIZHU_ROLE_SCALE)


def shape_doudizhu_player_utility(
    player_rewards: np.ndarray | float,
    *,
    player_id: int,
    win_reward_weight: float = 0.5,
) -> np.ndarray:
    """Map scalar/1D raw rewards for ``player_id`` (0=Landlord, 1/2=Peasant) to ``u(r; w)``."""
    pid = int(player_id)
    if pid not in (0, 1, 2):
        raise ValueError(f"player_id must be in (0, 1, 2), got {pid}.")
    w = float(win_reward_weight)
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"win_reward_weight must be in [0.0, 1.0], got {w}.")
    arr = np.asarray(player_rewards, dtype = np.float64)
    if w == 0.0:
        return arr.copy()
    scale = 2.0 if pid == 0 else 1.0
    return (1.0 - w) * arr + w * (np.sign(arr) * scale)


def select_top_k_action_indices(
    priors: Sequence[float] | np.ndarray,
    *,
    max_actions: int = 8,
    top_p: float = 0.98,
    min_actions: int = 2,
) -> list[int]:
    """Select Top-K candidate action indices by prior probability (cumulative >= top_p, capped at max_actions)."""
    probs = np.asarray(priors, dtype = np.float64).reshape(-1)
    n = int(probs.size)
    if n == 0:
        return []
    probs = np.maximum(probs, 0.0)
    total = float(probs.sum())
    if total > 0.0:
        probs = probs / total
    else:
        probs = np.full((n,), 1.0 / float(n), dtype = np.float64)

    order = sorted(range(n), key = lambda idx: (-float(probs[idx]), int(idx)))
    cap = n if int(max_actions) <= 0 else min(n, int(max_actions))
    floor_k = min(n, max(1, int(min_actions)), cap)
    threshold = float(top_p)

    selected: list[int] = []
    cum = 0.0
    for idx in order:
        if len(selected) >= cap:
            break
        selected.append(int(idx))
        cum += float(probs[idx])
        if len(selected) >= floor_k and cum >= threshold:
            break
    return selected


def count_remaining_cards_from_history_or_infoset(state_str: str) -> tuple[int, int, int]:
    """Compute exact remaining card counts ``(L_rem, P1_rem, P2_rem)`` from a DouDiZhu infoset or history string.

    Works for both ``doudizhu`` (20/17/17) and ``doudizhu_tiny`` (8/5/5), and for both
    infoset strings (``P+...|L+...|moves...``) and full history strings
    (``L+...|P1+...|P2+...|L+...|moves...``).
    """
    plus_lens: list[int] = []
    played = [0, 0, 0]
    for seg in str(state_str).split("|"):
        seg = seg.strip()
        if not seg:
            continue
        if "+" in seg:
            _tag, payload = seg.split("+", 1)
            pay_u = payload.strip().upper()
            if pay_u:
                plus_lens.append(len(pay_u))
            continue
        if "-" not in seg:
            continue
        tag, payload = seg.split("-", 1)
        tag_u = tag.strip().upper()
        pay_u = payload.strip().upper()
        if not pay_u or pay_u == "PASS":
            continue
        if tag_u == "L":
            played[0] += len(pay_u)
        elif tag_u == "P1":
            played[1] += len(pay_u)
        elif tag_u == "P2":
            played[2] += len(pay_u)

    if len(plus_lens) >= 2:
        deal_size = plus_lens[0]
        bottom_size = plus_lens[-1]
        init_rem = (deal_size + bottom_size, deal_size, deal_size)
    else:
        init_rem = (20, 17, 17)
    return (
        max(0, int(init_rem[0] - played[0])),
        max(0, int(init_rem[1] - played[1])),
        max(0, int(init_rem[2] - played[2])),
    )


def count_bombs_from_history(history_str: str) -> int:
    """Count exact DouDiZhu multiplier-doubling bombs (pure 4-of-a-kind + BR rocket) in a history string."""
    bombs = 0
    for seg in str(history_str).split("|"):
        seg = seg.strip()
        if "-" not in seg:
            continue
        _tag, payload = seg.split("-", 1)
        pay_u = payload.strip().upper()
        if pay_u in {"BR", "RB"}:
            bombs += 1
        elif len(pay_u) == 4 and len(set(pay_u)) == 1:
            bombs += 1
    return int(bombs)


__all__ = [
    "DOUDIZHU_ROLE_SCALE",
    "count_bombs_from_history",
    "count_remaining_cards_from_history_or_infoset",
    "select_top_k_action_indices",
    "shape_doudizhu_player_utility",
    "shape_doudizhu_utility",
]
