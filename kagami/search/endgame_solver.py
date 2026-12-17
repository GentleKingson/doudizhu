"""Route 3: Endgame Exact Alpha-Beta + Yomi 2.0 PIMC Solver & Hybrid Router.

Features:
  - Triggers when DouDiZhu enters mid-endgame / endgame (configurable total remaining
    cards threshold or min single-player card threshold).
  - Deduplicates Yomi 2.0 belief particles with exact frequency weights so identical
    endgame hands are solved only once.
  - Invokes native C++ multi-threaded exact two-team zero-sum Alpha-Beta solver
    ``game.solve_endgame_histories(..., win_reward_weight=w)``.
  - Gracefully fills any node-budget-aborted particles using ``CentralCritic`` (or falls
    back cleanly to base policy if too few particles solved).
  - Supports both ``expected`` (argmax E[u] with prior tie-break) and ``kl_anchored``
    (log pi_prior + beta * E[u]) aggregation to guard against PIMC over-pessimism.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence
from zlib import crc32

import numpy as np
import torch

from kagami.core.common import softmax_policy_probs
from kagami.core.types import PolicyActionProb
from kagami.search.critic_value_estimator import CriticActionValueEstimator
from kagami.search.pending_policy import PendingPolicyEval, PendingPolicyQueryService
from kagami.search.utility import count_remaining_cards_from_history_or_infoset
from marvel.model.tensordict import TensorDict


@dataclass(frozen = True)
class EndgameSolveResult:
    policy_prob: PolicyActionProb
    action_values: dict[str, float]
    solved_weight_fraction: float
    num_unique_particles: int
    total_particles: int
    total_nodes: int
    used_fallback: bool


class EndgameExactSearchEngine:
    """PIMC exact Alpha-Beta endgame solver backed by Yomi 2.0 + C++ nanopokerlib."""

    def __init__(
        self,
        *,
        game: Any,
        policy_model: Any,
        belief_model: Any,
        critic_model: Any | None = None,
        device: str | torch.device = "cpu",
        policy_query_service: PendingPolicyQueryService | None = None,
        critic_estimator: CriticActionValueEstimator | None = None,
        num_particles: int = 32,
        belief_temp: float = 1.0,
        win_reward_weight: float = 0.5,
        aggregation: str = "kl_anchored",
        search_beta: float = 2.0,
        action_temp: float = 0.0,
        max_nodes: int = 150000,
        max_depth: int = 64,
        num_threads: int = 8,
        min_solved_weight: float = 0.4,
        endgame_total_cards: int = 20,
        endgame_min_player_cards: int = 0,
        seed: int = 0,
    ) -> None:
        self._game = game
        self._policy_model = policy_model
        self._belief_model = belief_model
        self._critic_model = critic_model
        self._device = torch.device(device)
        self._num_particles = int(num_particles)
        self._belief_temp = float(belief_temp)
        self._win_reward_weight = float(win_reward_weight)
        self._aggregation = str(aggregation).strip().lower()
        self._search_beta = float(search_beta)
        self._action_temp = float(action_temp)
        self._max_nodes = int(max_nodes)
        self._max_depth = int(max_depth)
        self._num_threads = int(num_threads)
        self._min_solved_weight = float(min_solved_weight)
        self._endgame_total_cards = int(endgame_total_cards)
        self._endgame_min_player_cards = int(endgame_min_player_cards)
        self._seed = int(seed)

        if self._aggregation not in {"expected", "kl_anchored"}:
            raise ValueError(f"aggregation must be 'expected' or 'kl_anchored', got {aggregation!r}.")
        if not callable(getattr(game, "solve_endgame_histories", None)):
            raise RuntimeError("EndgameExactSearchEngine requires nanopokerlib game.solve_endgame_histories(...).")

        self._policy_query_service = (
            PendingPolicyQueryService(game = game, policy_model = policy_model)
            if policy_query_service is None
            else policy_query_service
        )
        if critic_estimator is not None:
            self._critic_estimator: CriticActionValueEstimator | None = critic_estimator
        elif critic_model is not None:
            self._critic_estimator = CriticActionValueEstimator(
                game = game,
                belief_model = belief_model,
                critic_model = critic_model,
                device = self._device,
                belief_temp = self._belief_temp,
                belief_sample_count = self._num_particles,
            )
        else:
            self._critic_estimator = None

    def should_trigger(self, infoset_str: str) -> bool:
        rem_l, rem_p1, rem_p2 = count_remaining_cards_from_history_or_infoset(infoset_str)
        tot = rem_l + rem_p1 + rem_p2
        if self._endgame_total_cards > 0 and tot <= self._endgame_total_cards:
            return True
        if self._endgame_min_player_cards > 0 and min(rem_l, rem_p1, rem_p2) <= self._endgame_min_player_cards:
            return True
        return False

    @staticmethod
    def _mix_seed(seed: int, *parts: str) -> int:
        mixed = int(seed) & 0xFFFFFFFF
        for part in parts:
            mixed ^= int(crc32(str(part).encode("utf-8")) & 0xFFFFFFFF)
        return int(mixed & 0x7FFFFFFF)

    @staticmethod
    def deduplicate_weighted_histories(
        histories: Sequence[str],
        particle_weights: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[list[str], np.ndarray]:
        sums: OrderedDict[str, float] = OrderedDict()
        if particle_weights is None:
            for h in histories:
                s = str(h)
                sums[s] = sums.get(s, 0.0) + 1.0
        else:
            w_arr = np.asarray(particle_weights, dtype = np.float64)
            if w_arr.shape[0] != len(histories):
                raise ValueError(f"particle_weights length {w_arr.shape[0]} != histories length {len(histories)}.")
            for h, w in zip(histories, w_arr):
                s = str(h)
                sums[s] = sums.get(s, 0.0) + max(float(w), 0.0)
        uniq = list(sums.keys())
        total = float(sum(sums.values()))
        weights = np.asarray([float(sums[u]) / max(total, 1e-12) for u in uniq], dtype = np.float64)
        return uniq, weights

    def solve_with_particles(
        self,
        *,
        infoset_str: str,
        pending_action: str,
        pending_eval: PendingPolicyEval,
        root_player_id: int,
        belief_histories: Sequence[str],
        seed: int,
        particle_weights: Sequence[float] | np.ndarray | None = None,
    ) -> EndgameSolveResult:
        all_actions = [str(a).strip() for a in pending_eval.action_strs]
        all_commits = [bool(c) for c in pending_eval.is_commit]
        priors = softmax_policy_probs(pending_eval.logits, temperature = 1.0).detach().cpu().numpy()
        priors = np.asarray(priors, dtype = np.float64)
        priors = priors / max(float(priors.sum()), 1e-12)

        uniq_h, weights = self.deduplicate_weighted_histories(belief_histories, particle_weights = particle_weights)
        norm_pend = str(pending_action).strip()

        cpp_items = self._game.solve_endgame_histories(
            uniq_h,
            norm_pend,
            float(self._win_reward_weight),
            int(self._max_nodes),
            int(self._max_depth),
            int(self._num_threads),
        )

        val_sums = np.zeros(len(all_actions), dtype = np.float64)
        solved_weight = 0.0
        total_nodes = 0
        unsolved_indices: list[int] = []

        act_to_idx = {a: i for i, a in enumerate(all_actions)}
        for u_idx, item in enumerate(cpp_items):
            total_nodes += int(item["nodes"])
            if bool(item["solved"]):
                w_u = float(weights[u_idx])
                solved_weight += w_u
                for a_s, a_v in zip(item["action_strs"], item["action_values"]):
                    pos = act_to_idx.get(str(a_s).strip())
                    if pos is not None:
                        val_sums[pos] += w_u * float(a_v)
            else:
                unsolved_indices.append(u_idx)

        used_fallback = False
        eff_weight = solved_weight

        # Optionally fill unsolved particles with CentralCritic (aligned at w=0.5) if available
        if unsolved_indices and self._critic_estimator is not None and abs(self._win_reward_weight - 0.5) < 0.25:
            unsolved_h = [uniq_h[i] for i in unsolved_indices]
            try:
                q_last, _aw_last, _ = self._critic_estimator.evaluate_histories_last_step_qvalues(
                    history_rows = unsolved_h,
                    pending_actions = [norm_pend] * len(unsolved_h),
                    seed = self._mix_seed(seed, "unsolved_critic"),
                )
                roll_tmp, ns_tmp = self._critic_estimator._build_critic_rollout(
                    history_rows = unsolved_h[:1],
                    pending_action = norm_pend,
                    seed = self._mix_seed(seed, "unsolved_map"),
                )
                legal_slots = self._critic_estimator._select_legal_action_indices(
                    rollout = roll_tmp,
                    num_steps_np = ns_tmp,
                    action_token_rows = np.asarray(pending_eval.action_token_rows, dtype = np.int64),
                )[0]
                for loc_i, u_idx in enumerate(unsolved_indices):
                    w_u = float(weights[u_idx])
                    eff_weight += w_u
                    for a_pos in range(len(all_actions)):
                        val_sums[a_pos] += w_u * float(q_last[loc_i, int(legal_slots[a_pos]), root_player_id])
            except Exception:
                pass

        if eff_weight < self._min_solved_weight or eff_weight <= 0.0:
            # Insufficient exact solve coverage -> clean fallback to prior policy
            used_fallback = True
            q_mean = np.zeros(len(all_actions), dtype = np.float64)
            probs = softmax_policy_probs(pending_eval.logits, temperature = self._action_temp)
        else:
            q_mean = val_sums / eff_weight
            if self._aggregation == "expected":
                # Exact expected value maximization with gentle prior tie-breaking for equal-value moves
                scores = q_mean + 1e-4 * priors
                probs = softmax_policy_probs(torch.as_tensor(scores, dtype = torch.float64), temperature = self._action_temp)
            else:
                # KL-anchored aggregation: log pi_prior(a) + beta * E[u(a)]
                centered_q = q_mean - float(np.max(q_mean))
                logits_np = np.log(np.clip(priors, 1e-30, 1.0)) + self._search_beta * centered_q
                probs = softmax_policy_probs(torch.as_tensor(logits_np, dtype = torch.float64), temperature = self._action_temp)

        probs_list = probs.detach().cpu().tolist()
        tuples = [
            (all_actions[i], all_commits[i], float(probs_list[i]))
            for i in range(len(all_actions))
            if float(probs_list[i]) > 0.0
        ]
        tuples.sort(key = lambda item: (-item[2], item[0], int(item[1])))
        tensors = TensorDict(
            {
                "probs": torch.as_tensor([x[2] for x in tuples], dtype = torch.float64),
                "is_commit": torch.as_tensor([x[1] for x in tuples], dtype = torch.bool),
            },
            batch_size = torch.Size([len(tuples)]),
            device = torch.device("cpu"),
        )
        return EndgameSolveResult(
            policy_prob = PolicyActionProb(action_strs = [x[0] for x in tuples], tensors = tensors),
            action_values = {all_actions[i]: float(q_mean[i]) for i in range(len(all_actions))},
            solved_weight_fraction = float(solved_weight),
            num_unique_particles = len(uniq_h),
            total_particles = len(belief_histories),
            total_nodes = int(total_nodes),
            used_fallback = used_fallback,
        )

    def solve_batch_with_particles(
        self,
        *,
        infoset_strs: Sequence[str],
        pending_actions: Sequence[str],
        pending_evals: Sequence[PendingPolicyEval],
        root_player_ids: Sequence[int],
        belief_histories_batch: Sequence[Sequence[str]],
        seeds: Sequence[int],
        particle_weights_batch: Sequence[Sequence[float] | np.ndarray | None] | None = None,
    ) -> list[EndgameSolveResult]:
        """Cross-infoset batched exact endgame solve saturating C++ threads and batching Critic fallbacks.

        Mathematically bit-identical to per-infoset ``solve_with_particles`` for all exact C++ solves,
        and batches all node-budget-aborted particles across the batch into a single GPU Critic forward.
        """
        n_items = len(infoset_strs)
        if n_items == 0:
            return []
        if n_items == 1:
            return [
                self.solve_with_particles(
                    infoset_str = str(infoset_strs[0]),
                    pending_action = str(pending_actions[0]),
                    pending_eval = pending_evals[0],
                    root_player_id = int(root_player_ids[0]),
                    belief_histories = belief_histories_batch[0],
                    seed = int(seeds[0]),
                    particle_weights = None if particle_weights_batch is None else particle_weights_batch[0],
                )
            ]

        all_actions_list: list[list[str]] = []
        all_commits_list: list[list[bool]] = []
        priors_list: list[np.ndarray] = []
        uniq_h_list: list[list[str]] = []
        weights_list: list[np.ndarray] = []
        norm_pends: list[str] = []

        # Group items by normalized pending_action (nearly all share "")
        pend_groups: OrderedDict[str, list[int]] = OrderedDict()
        for i in range(n_items):
            pe = pending_evals[i]
            all_actions_list.append([str(a).strip() for a in pe.action_strs])
            all_commits_list.append([bool(c) for c in pe.is_commit])
            p_arr = np.asarray(
                softmax_policy_probs(pe.logits, temperature = 1.0).detach().cpu().numpy(),
                dtype = np.float64,
            )
            priors_list.append(p_arr / max(float(p_arr.sum()), 1e-12))
            pw_i = None if particle_weights_batch is None else particle_weights_batch[i]
            u_h, w_arr = self.deduplicate_weighted_histories(belief_histories_batch[i], particle_weights = pw_i)
            uniq_h_list.append(u_h)
            weights_list.append(w_arr)
            np_str = str(pending_actions[i]).strip()
            norm_pends.append(np_str)
            pend_groups.setdefault(np_str, []).append(i)

        # Single C++ parallel dispatch per distinct pending_action with global history deduplication
        item_cpp_results: list[list[dict[str, Any]]] = [[] for _ in range(n_items)]
        for norm_pend, grp_items in pend_groups.items():
            global_map: OrderedDict[str, int] = OrderedDict()
            item_to_global: dict[int, list[int]] = {}
            for i in grp_items:
                g_indices: list[int] = []
                for h_s in uniq_h_list[i]:
                    g_idx = global_map.get(h_s)
                    if g_idx is None:
                        g_idx = len(global_map)
                        global_map[h_s] = g_idx
                    g_indices.append(g_idx)
                item_to_global[i] = g_indices

            global_uniq_h = list(global_map.keys())
            cpp_all = self._game.solve_endgame_histories(
                global_uniq_h,
                norm_pend,
                float(self._win_reward_weight),
                int(self._max_nodes),
                int(self._max_depth),
                int(self._num_threads),
            )
            for i in grp_items:
                item_cpp_results[i] = [cpp_all[g_idx] for g_idx in item_to_global[i]]

        # Accumulate exact C++ solutions and collect unsolved particles across all items
        val_sums_list: list[np.ndarray] = []
        solved_weights = np.zeros(n_items, dtype = np.float64)
        eff_weights = np.zeros(n_items, dtype = np.float64)
        total_nodes_arr = np.zeros(n_items, dtype = np.int64)

        flat_unsolved_h: list[str] = []
        flat_unsolved_p: list[str] = []
        flat_unsolved_meta: list[tuple[int, int]] = []  # (item_idx, u_idx)
        first_unsolved_row_by_item: dict[int, int] = {}

        for i in range(n_items):
            all_acts = all_actions_list[i]
            val_sums = np.zeros(len(all_acts), dtype = np.float64)
            act_to_idx = {a: idx for idx, a in enumerate(all_acts)}
            weights_i = weights_list[i]
            solved_w = 0.0
            t_nodes = 0
            for u_idx, item in enumerate(item_cpp_results[i]):
                t_nodes += int(item["nodes"])
                if bool(item["solved"]):
                    w_u = float(weights_i[u_idx])
                    solved_w += w_u
                    for a_s, a_v in zip(item["action_strs"], item["action_values"]):
                        pos = act_to_idx.get(str(a_s).strip())
                        if pos is not None:
                            val_sums[pos] += w_u * float(a_v)
                else:
                    row_pos = len(flat_unsolved_h)
                    if i not in first_unsolved_row_by_item:
                        first_unsolved_row_by_item[i] = row_pos
                    flat_unsolved_h.append(uniq_h_list[i][u_idx])
                    flat_unsolved_p.append(norm_pends[i])
                    flat_unsolved_meta.append((i, u_idx))
            val_sums_list.append(val_sums)
            solved_weights[i] = solved_w
            eff_weights[i] = solved_w
            total_nodes_arr[i] = t_nodes

        # Single batched GPU CentralCritic fallback across all unsolved particles in the batch
        if flat_unsolved_h and self._critic_estimator is not None and abs(self._win_reward_weight - 0.5) < 0.25:
            try:
                batch_seed = self._mix_seed(int(seeds[0]), "batch_unsolved_critic", str(len(flat_unsolved_h)))
                eval_with_tok = getattr(self._critic_estimator, "evaluate_histories_last_step_qvalues_and_tokens", None)
                if callable(eval_with_tok):
                    q_last, aw_last, _pid_last, at_last = eval_with_tok(
                        history_rows = flat_unsolved_h,
                        pending_actions = flat_unsolved_p,
                        seed = batch_seed,
                    )
                    legal_slots_by_item: dict[int, np.ndarray] = {}
                    for i, first_row in first_unsolved_row_by_item.items():
                        try:
                            legal_slots_by_item[i] = self._critic_estimator.match_action_token_rows_to_legal_slots(
                                legal_token_rows = at_last[first_row],
                                legal_weight_row = aw_last[first_row],
                                action_token_rows = np.asarray(pending_evals[i].action_token_rows, dtype = np.int64),
                            )
                        except Exception:
                            pass
                    for loc_row, (i, u_idx) in enumerate(flat_unsolved_meta):
                        slots_i = legal_slots_by_item.get(i)
                        if slots_i is None:
                            continue
                        w_u = float(weights_list[i][u_idx])
                        r_pid = int(root_player_ids[i])
                        eff_weights[i] += w_u
                        val_sums_i = val_sums_list[i]
                        for a_pos in range(len(all_actions_list[i])):
                            val_sums_i[a_pos] += w_u * float(q_last[loc_row, int(slots_i[a_pos]), r_pid])
                else:
                    # Fallback compatibility for mock estimators without *_and_tokens helper
                    q_last, _aw_last, _ = self._critic_estimator.evaluate_histories_last_step_qvalues(
                        history_rows = flat_unsolved_h,
                        pending_actions = flat_unsolved_p,
                        seed = batch_seed,
                    )
                    legal_slots_by_item = {}
                    for i, first_row in first_unsolved_row_by_item.items():
                        try:
                            roll_tmp, ns_tmp = self._critic_estimator._build_critic_rollout(
                                history_rows = [flat_unsolved_h[first_row]],
                                pending_action = norm_pends[i],
                                seed = self._mix_seed(int(seeds[i]), "unsolved_map"),
                            )
                            legal_slots_by_item[i] = self._critic_estimator._select_legal_action_indices(
                                rollout = roll_tmp,
                                num_steps_np = ns_tmp,
                                action_token_rows = np.asarray(pending_evals[i].action_token_rows, dtype = np.int64),
                            )[0]
                        except Exception:
                            pass
                    for loc_row, (i, u_idx) in enumerate(flat_unsolved_meta):
                        slots_i = legal_slots_by_item.get(i)
                        if slots_i is None:
                            continue
                        w_u = float(weights_list[i][u_idx])
                        r_pid = int(root_player_ids[i])
                        eff_weights[i] += w_u
                        val_sums_i = val_sums_list[i]
                        for a_pos in range(len(all_actions_list[i])):
                            val_sums_i[a_pos] += w_u * float(q_last[loc_row, int(slots_i[a_pos]), r_pid])
            except Exception:
                pass

        # Finalize policies per infoset identically to solve_with_particles
        out_results: list[EndgameSolveResult] = []
        for i in range(n_items):
            all_actions = all_actions_list[i]
            all_commits = all_commits_list[i]
            priors = priors_list[i]
            eff_w = float(eff_weights[i])
            used_fallback = False
            if eff_w < self._min_solved_weight or eff_w <= 0.0:
                used_fallback = True
                q_mean = np.zeros(len(all_actions), dtype = np.float64)
                probs = softmax_policy_probs(pending_evals[i].logits, temperature = self._action_temp)
            else:
                q_mean = val_sums_list[i] / eff_w
                if self._aggregation == "expected":
                    scores = q_mean + 1e-4 * priors
                    probs = softmax_policy_probs(torch.as_tensor(scores, dtype = torch.float64), temperature = self._action_temp)
                else:
                    centered_q = q_mean - float(np.max(q_mean))
                    logits_np = np.log(np.clip(priors, 1e-30, 1.0)) + self._search_beta * centered_q
                    probs = softmax_policy_probs(torch.as_tensor(logits_np, dtype = torch.float64), temperature = self._action_temp)

            probs_list = probs.detach().cpu().tolist()
            tuples = [
                (all_actions[j], all_commits[j], float(probs_list[j]))
                for j in range(len(all_actions))
                if float(probs_list[j]) > 0.0
            ]
            tuples.sort(key = lambda item: (-item[2], item[0], int(item[1])))
            tensors = TensorDict(
                {
                    "probs": torch.as_tensor([x[2] for x in tuples], dtype = torch.float64),
                    "is_commit": torch.as_tensor([x[1] for x in tuples], dtype = torch.bool),
                },
                batch_size = torch.Size([len(tuples)]),
                device = torch.device("cpu"),
            )
            out_results.append(
                EndgameSolveResult(
                    policy_prob = PolicyActionProb(action_strs = [x[0] for x in tuples], tensors = tensors),
                    action_values = {all_actions[j]: float(q_mean[j]) for j in range(len(all_actions))},
                    solved_weight_fraction = float(solved_weights[i]),
                    num_unique_particles = len(uniq_h_list[i]),
                    total_particles = len(belief_histories_batch[i]),
                    total_nodes = int(total_nodes_arr[i]),
                    used_fallback = used_fallback,
                )
            )
        return out_results

    def compute_policy_action_prob(self, *, infoset_str: str, pending_action: str) -> PolicyActionProb:
        decoded = self._game.parse_infoset_str(str(infoset_str), "")
        root_player_id = int(np.asarray(decoded.player_ids, dtype = np.int64)[-1])
        if root_player_id < 0:
            raise RuntimeError("EndgameExactSearchEngine requires an active-player infoset_str.")
        norm_pend = str(pending_action).strip()
        root_seed = self._mix_seed(self._seed, str(infoset_str), norm_pend)
        pending_eval = self._policy_query_service.evaluate_pending_policy(
            infoset_str = str(infoset_str),
            pending_action = norm_pend,
        )
        belief_samples = self._belief_model.sample_determinized_histories(
            infoset_strs = [str(infoset_str)],
            num_samples = self._num_particles,
            temperature = self._belief_temp,
            seed = self._mix_seed(root_seed, "belief"),
        )[0]
        res = self.solve_with_particles(
            infoset_str = str(infoset_str),
            pending_action = norm_pend,
            pending_eval = pending_eval,
            root_player_id = root_player_id,
            belief_histories = [str(s.history_str) for s in belief_samples],
            seed = root_seed,
        )
        return res.policy_prob


__all__ = [
    "EndgameExactSearchEngine",
    "EndgameSolveResult",
]
