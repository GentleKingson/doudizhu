"""Bayesian history-likelihood particle reweighting for Yomi belief samples.

Given determinized histories sampled by Yomi for a root infoset, reweights each
particle according to how likely the opponents' recent observed actions were under
their full-hand infoset policy:

    log w_i = tau * sum_{t in recent_opp_steps(K)} log pi_prior(a_t^obs | I_opp(h_i, t))

This filters out physically legal but behaviorally implausible particles (e.g.,
hypotheses assigning a rocket/bomb to an opponent who passed on a decisive turn)
with zero extra training and batched policy evaluation.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Sequence

import numpy as np
import torch


_TAG_TO_PID = {"L": 0, "P1": 1, "P2": 2}


def extract_recent_opponent_transitions(
    history_str: str,
    *,
    root_player_id: int,
    max_steps: int = 4,
) -> list[tuple[str, str]]:
    """Return up to *max_steps* recent ``(prefix_history_str, action_payload)`` pairs played by opponents."""
    k = int(max_steps)
    if k <= 0:
        return []
    segments = [seg.strip() for seg in str(history_str).split("|") if seg.strip()]
    if len(segments) <= 3:
        return []

    transitions: list[tuple[str, str]] = []
    # Scan backwards through action segments (those containing '-')
    for idx in range(len(segments) - 1, -1, -1):
        seg = segments[idx]
        if "-" not in seg:
            continue
        tag, payload = seg.split("-", 1)
        pid = _TAG_TO_PID.get(tag.strip().upper(), -1)
        if pid < 0 or pid == int(root_player_id):
            continue
        act = payload.strip()
        if not act:
            continue
        prefix_h = "|".join(segments[:idx])
        if prefix_h:
            transitions.append((prefix_h, act))
            if len(transitions) >= k:
                break
    return transitions


def reweight_particles_batch(
    *,
    game: Any,
    policy_model: Any,
    belief_histories_batch: Sequence[Sequence[str]],
    root_player_ids: Sequence[int],
    likelihood_temp: float = 0.5,
    max_history_steps: int = 4,
    min_weight_ratio: float = 0.05,
) -> list[np.ndarray]:
    """Compute normalized Bayesian particle weights for a batch of root infosets.

    Returns one float64 1D array of shape ``[len(belief_histories_batch[i])]`` per item,
    summing to 1.0. When ``likelihood_temp <= 0`` or ``max_history_steps <= 0``, returns
    exact uniform weights without invoking ``policy_model``.
    """
    n_items = len(belief_histories_batch)
    if n_items == 0:
        return []

    tau = float(likelihood_temp)
    max_k = int(max_history_steps)
    if tau <= 0.0 or max_k <= 0:
        return [
            np.full(len(h_list), 1.0 / max(len(h_list), 1), dtype = np.float64)
            for h_list in belief_histories_batch
        ]

    # Deduplicate (prefix_history -> opp_infoset) queries across all particles and batch items.
    item_particle_trans: list[list[list[tuple[str, str]]]] = []
    prefix_to_idx: OrderedDict[str, int] = OrderedDict()
    for item_i in range(n_items):
        r_pid = int(root_player_ids[item_i])
        p_trans_list: list[list[tuple[str, str]]] = []
        for h_s in belief_histories_batch[item_i]:
            trans = extract_recent_opponent_transitions(
                h_s,
                root_player_id = r_pid,
                max_steps = max_k,
            )
            p_trans_list.append(trans)
            for pref_h, _act in trans:
                if pref_h not in prefix_to_idx:
                    prefix_to_idx[pref_h] = len(prefix_to_idx)
        item_particle_trans.append(p_trans_list)

    if not prefix_to_idx:
        return [
            np.full(len(h_list), 1.0 / max(len(h_list), 1), dtype = np.float64)
            for h_list in belief_histories_batch
        ]

    uniq_prefixes = list(prefix_to_idx.keys())
    opp_infosets = [str(x) for x in game.infoset_str_from_history_strs(uniq_prefixes)]

    # Deduplicate identical opponent infosets before policy forward
    inf_to_uid: OrderedDict[str, int] = OrderedDict()
    pref_to_uid: list[int] = []
    for inf_s in opp_infosets:
        uid = inf_to_uid.get(inf_s)
        if uid is None:
            uid = len(inf_to_uid)
            inf_to_uid[inf_s] = uid
        pref_to_uid.append(uid)

    uniq_infs = list(inf_to_uid.keys())
    evals = policy_model.evaluate_batch(
        infoset_strs = uniq_infs,
        pending_actions = [""] * len(uniq_infs),
    )

    # Map each unique infoset -> {action_str: log_prob}
    uid_logprobs: list[dict[str, float]] = []
    for ev in evals:
        lp = torch.log_softmax(ev.logits.detach().float(), dim = -1).cpu().numpy()
        uid_logprobs.append({str(a).strip(): float(v) for a, v in zip(ev.action_strs, lp)})

    floor_ratio = float(np.clip(min_weight_ratio, 0.0, 1.0))
    out_weights: list[np.ndarray] = []
    for item_i in range(n_items):
        p_trans_list = item_particle_trans[item_i]
        m = len(p_trans_list)
        if m == 0:
            out_weights.append(np.zeros((0,), dtype = np.float64))
            continue
        log_w = np.zeros((m,), dtype = np.float64)
        for p_idx, trans in enumerate(p_trans_list):
            if not trans:
                continue
            acc = 0.0
            for pref_h, act_s in trans:
                uid = pref_to_uid[prefix_to_idx[pref_h]]
                # Fallback mild floor (-8.0 nats) if an action string is non-commit/canonicalized differently
                acc += uid_logprobs[uid].get(act_s, -8.0)
            log_w[p_idx] = tau * acc

        log_w -= float(np.max(log_w))
        w = np.exp(np.clip(log_w, -30.0, 0.0))
        if floor_ratio > 0.0:
            max_w = float(np.max(w))
            w = np.maximum(w, max_w * floor_ratio)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0 or not np.isfinite(w_sum):
            w = np.full((m,), 1.0 / float(m), dtype = np.float64)
        else:
            w = w / w_sum
        out_weights.append(w)
    return out_weights


__all__ = [
    "extract_recent_opponent_transitions",
    "reweight_particles_batch",
]
