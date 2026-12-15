"""Rollout-backed action-value estimation with Top-K prior pruning and CRN particles."""

from __future__ import annotations

from typing import Any
from zlib import crc32

import numpy as np

from kagami.core.common import softmax_policy_probs
from kagami.search.pending_policy import PendingPolicyEval
from kagami.search.utility import select_top_k_action_indices
from kagami.search.value_estimator import PolicyActionValueEstimator


class RolloutActionValueEstimator:
    """Yomi belief sampling plus CRN Top-K batched rollout Q estimation for legal actions."""

    def __init__(
        self,
        *,
        game: Any,
        policy_model: Any,
        belief_model: Any,
        belief_temp: float,
        rollout_temp: float,
        rollout_budget: int,
        particles_per_action: int | None = None,
        max_actions: int = 0,
        top_p: float = 1.0,
        win_reward_weight: float = 0.0,
        rollout_horizon: int | None = None,
        critic_model: Any | None = None,
    ) -> None:
        self._belief_model = belief_model
        self._belief_temp = float(belief_temp)
        self._rollout_budget = int(rollout_budget)
        self._particles_per_action = None if particles_per_action is None else int(particles_per_action)
        self._max_actions = int(max_actions)
        self._top_p = float(top_p)
        if self._rollout_budget <= 0:
            raise ValueError("rollout_budget must be positive.")
        if self._particles_per_action is not None and self._particles_per_action <= 0:
            raise ValueError("particles_per_action must be positive when set.")
        self._value_estimator = PolicyActionValueEstimator(
            game = game,
            policy_model = policy_model,
            rollout_temp = float(rollout_temp),
            win_reward_weight = float(win_reward_weight),
            rollout_horizon = rollout_horizon,
            critic_model = critic_model,
        )

    def estimate_action_qvalues(
        self,
        *,
        infoset_str: str,
        root_player_id: int,
        pending_action: str,
        pending_eval: PendingPolicyEval,
        seed: int,
        belief_samples: list[Any] | tuple[Any, ...] | None = None,
    ) -> dict[str, float]:
        all_actions = [str(a).strip() for a in pending_eval.action_strs]
        all_tokens = np.asarray(pending_eval.action_token_rows, dtype = np.int64)

        if self._max_actions > 0 or self._top_p < 1.0:
            priors = softmax_policy_probs(pending_eval.logits, temperature = 1.0).detach().cpu().numpy()
            sel_indices = select_top_k_action_indices(
                priors,
                max_actions = self._max_actions,
                top_p = self._top_p,
                min_actions = 2,
            )
        else:
            sel_indices = list(range(len(all_actions)))

        sel_actions = [all_actions[i] for i in sel_indices]
        sel_tokens = all_tokens[sel_indices]

        if self._particles_per_action is not None:
            rollout_counts = [int(self._particles_per_action)] * len(sel_actions)
        else:
            rollout_counts = self._value_estimator.allocate_rollout_counts(
                rollout_budget = int(self._rollout_budget),
                action_count = len(sel_actions),
            )

        if belief_samples is None:
            resolved_samples: Any = self._belief_model.sample_determinized_histories(
                infoset_strs = [str(infoset_str)],
                num_samples = int(max(rollout_counts)),
                temperature = float(self._belief_temp),
                seed = self._mix_seed(int(seed), "belief"),
            )[0]
        else:
            resolved_samples = belief_samples
            if len(resolved_samples) < int(max(rollout_counts)):
                rollout_counts = [len(resolved_samples)] * len(sel_actions)

        sel_q = self._value_estimator.estimate_policy_action_values_batch(
            root_player_id = int(root_player_id),
            pending_action = str(pending_action),
            action_strs = sel_actions,
            action_token_rows = sel_tokens,
            rollout_counts = rollout_counts,
            belief_samples = resolved_samples,
            seed = self._mix_seed(int(seed), "rollout"),
        )
        if len(sel_actions) == len(all_actions):
            return sel_q

        # Assign pruned tail actions a strict floor below the lowest evaluated action so they are never selected.
        floor_q = min(sel_q.values()) - 10.0 if sel_q else -100.0
        out = {a: float(floor_q) for a in all_actions}
        out.update(sel_q)
        return out

    def estimate_action_qvalues_batch(
        self,
        *,
        infoset_strs: list[str],
        root_player_ids: list[int],
        pending_actions: list[str],
        pending_evals: list[PendingPolicyEval],
        seeds: list[int],
        belief_samples_batch: list[list[Any]],
    ) -> list[dict[str, float]]:
        """Cross-infoset batched CRN rollout Q estimation saturating TPU 512-trajectory buckets."""
        m = len(infoset_strs)
        if m == 0:
            return []
        if m == 1:
            return [
                self.estimate_action_qvalues(
                    infoset_str = infoset_strs[0],
                    root_player_id = root_player_ids[0],
                    pending_action = pending_actions[0],
                    pending_eval = pending_evals[0],
                    seed = seeds[0],
                    belief_samples = belief_samples_batch[0],
                )
            ]

        flat_histories: list[str] = []
        flat_pendings: list[str] = []
        flat_rpids: list[int] = []
        flat_tokens: list[np.ndarray] = []
        flat_pids: list[int] = []
        flat_weights: list[float] = []
        meta: list[tuple[list[str], list[str], list[tuple[int, int]]]] = []
        dedup_greedy = float(self._value_estimator._rollout_temp) <= 0.0

        for i in range(m):
            pe = pending_evals[i]
            all_actions = [str(a).strip() for a in pe.action_strs]
            all_tokens = np.asarray(pe.action_token_rows, dtype = np.int64)
            if self._max_actions > 0 or self._top_p < 1.0:
                priors = softmax_policy_probs(pe.logits, temperature = 1.0).detach().cpu().numpy()
                sel_indices = select_top_k_action_indices(
                    priors,
                    max_actions = self._max_actions,
                    top_p = self._top_p,
                    min_actions = 2,
                )
            else:
                sel_indices = list(range(len(all_actions)))

            sel_actions = [all_actions[k] for k in sel_indices]
            sel_tokens = all_tokens[sel_indices]
            if self._particles_per_action is not None:
                rollout_counts = [int(self._particles_per_action)] * len(sel_actions)
            else:
                rollout_counts = self._value_estimator.allocate_rollout_counts(
                    rollout_budget = int(self._rollout_budget),
                    action_count = len(sel_actions),
                )
            pool = [
                str(item) if isinstance(item, str) else str(item.history_str)
                for item in belief_samples_batch[i]
            ]
            if len(pool) < int(max(rollout_counts)):
                rollout_counts = [len(pool)] * len(sel_actions)

            ranges: list[tuple[int, int]] = []
            pend_i = str(pending_actions[i])
            rpid_i = int(root_player_ids[i])
            for a_pos, r_cnt in enumerate(rollout_counts):
                s0 = len(flat_histories)
                if dedup_greedy:
                    uniq_counts: dict[str, int] = {}
                    for h_s in pool[:r_cnt]:
                        uniq_counts[h_s] = uniq_counts.get(h_s, 0) + 1
                    uniq_list = list(uniq_counts.keys())
                    flat_histories.extend(uniq_list)
                    flat_pendings.extend([pend_i] * len(uniq_list))
                    flat_rpids.extend([rpid_i] * len(uniq_list))
                    flat_tokens.extend([sel_tokens[a_pos]] * len(uniq_list))
                    flat_pids.extend(range(len(uniq_list)))
                    flat_weights.extend(float(uniq_counts[h_s]) for h_s in uniq_list)
                else:
                    flat_histories.extend(pool[:r_cnt])
                    flat_pendings.extend([pend_i] * r_cnt)
                    flat_rpids.extend([rpid_i] * r_cnt)
                    flat_tokens.extend([sel_tokens[a_pos]] * r_cnt)
                    flat_pids.extend(range(r_cnt))
                    flat_weights.extend([1.0] * r_cnt)
                ranges.append((s0, len(flat_histories)))
            meta.append((all_actions, sel_actions, ranges))

        session = self._value_estimator._lookup_rollout_session(root_player_id = int(root_player_ids[0]))
        rewards = session.rollout_multi_root_rows(
            root_history_strs = flat_histories,
            pending_actions = flat_pendings,
            root_player_ids = flat_rpids,
            action_token_rows = np.asarray(flat_tokens, dtype = np.int64),
            seed = self._mix_seed(int(seeds[0]), "rollout_batch", str(m)),
            particle_ids = flat_pids,
        )
        w_arr = np.asarray(flat_weights, dtype = np.float64)

        out_list: list[dict[str, float]] = []
        for all_actions, sel_actions, ranges in meta:
            sel_q: dict[str, float] = {}
            for a_str, (s0, s1) in zip(sel_actions, ranges, strict = False):
                seg_w = w_arr[s0:s1]
                w_sum = float(seg_w.sum())
                sel_q[a_str] = float(np.dot(rewards[s0:s1], seg_w) / max(w_sum, 1e-12))
            if len(sel_actions) == len(all_actions):
                out_list.append(sel_q)
            else:
                floor_q = min(sel_q.values()) - 10.0 if sel_q else -100.0
                full_q = {a: float(floor_q) for a in all_actions}
                full_q.update(sel_q)
                out_list.append(full_q)
        return out_list

    @staticmethod
    def _mix_seed(seed: int, *parts: str) -> int:
        mixed = int(seed) & 0xFFFFFFFF
        for part in parts:
            mixed ^= int(crc32(str(part).encode("utf-8")) & 0xFFFFFFFF)
        return int(mixed & 0x7FFFFFFF)


__all__ = ["RolloutActionValueEstimator"]
