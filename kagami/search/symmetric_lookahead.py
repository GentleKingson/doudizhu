"""Route 2: Fixed Symmetric Multi-Step Critic-Lookahead Search Engine.

Eliminates both structural defects of legacy asymmetric local-subgame PCFR:
  1. **100% Symmetric Root Expansion + No Omniscient Single-Particle Opponent**:
     Every Top-K root action is expanded identically across the exact same ``B`` CRN
     Yomi belief particles. Non-root players act strictly according to their infoset-legal
     prior ``pi_prior(. | I(s'))`` (no single-particle peeking / counter-exploitation).
  2. **Aligned Utility Scaling**:
     Terminal rewards are mapped via ``shape_doudizhu_player_utility(r, w)`` to match
     the exact scale on which ``CentralCritic`` was trained (default ``w = 0.5``).
  3. **Batched Evaluation**:
     All ``K * B`` expanded children at each ply are stepped and evaluated in single
     batched ``reconstruct_envs``, ``Agent``, and ``CentralCritic`` calls (TPU static buckets).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
from zlib import crc32

import numpy as np
import torch

from kagami.core.common import softmax_policy_probs
from kagami.core.types import PolicyActionProb
from kagami.search.critic_value_estimator import CriticActionValueEstimator
from kagami.search.pending_policy import PendingPolicyEval, PendingPolicyQueryService
from kagami.search.utility import select_top_k_action_indices, shape_doudizhu_player_utility, shape_doudizhu_utility
from marvel.model.tensordict import TensorDict


@dataclass(frozen = True)
class SymmetricLookaheadResult:
    policy_prob: PolicyActionProb
    action_qvalues: dict[str, float]
    selected_actions: tuple[str, ...]
    num_particles: int
    depth: int


class SymmetricCriticLookaheadEngine:
    """Symmetric D-ply Critic-Lookahead (D in {0, 1, 2}) over CRN Yomi particles."""

    def __init__(
        self,
        *,
        game: Any,
        policy_model: Any,
        belief_model: Any,
        critic_model: Any,
        device: str | torch.device,
        policy_query_service: PendingPolicyQueryService | None = None,
        critic_estimator: CriticActionValueEstimator | None = None,
        num_particles: int = 32,
        max_actions: int = 6,
        top_p: float = 0.98,
        lookahead_depth: int = 1,
        search_beta: float = 1.0,
        belief_temp: float = 1.0,
        child_policy_temp: float = 1.0,
        action_temp: float = 0.0,
        win_reward_weight: float = 0.5,
        greedy_q: bool = False,
        seed: int = 0,
    ) -> None:
        self._game = game
        self._policy_model = policy_model
        self._belief_model = belief_model
        self._critic_model = critic_model
        self._device = torch.device(device)
        self._num_particles = int(num_particles)
        self._max_actions = int(max_actions)
        self._top_p = float(top_p)
        self._lookahead_depth = int(lookahead_depth)
        self._search_beta = float(search_beta)
        self._belief_temp = float(belief_temp)
        self._child_policy_temp = float(child_policy_temp)
        self._action_temp = float(action_temp)
        self._win_reward_weight = float(win_reward_weight)
        self._greedy_q = bool(greedy_q)
        self._seed = int(seed)

        if self._num_particles <= 0:
            raise ValueError("num_particles must be positive.")
        if self._lookahead_depth < 0 or self._lookahead_depth > 2:
            raise ValueError(f"lookahead_depth must be 0, 1, or 2; got {self._lookahead_depth}.")
        if self._search_beta < 0.0:
            raise ValueError("search_beta must be non-negative.")

        self._policy_query_service = (
            PendingPolicyQueryService(game = game, policy_model = policy_model)
            if policy_query_service is None
            else policy_query_service
        )
        self._critic_estimator = (
            CriticActionValueEstimator(
                game = game,
                belief_model = belief_model,
                critic_model = critic_model,
                device = self._device,
                belief_temp = self._belief_temp,
                belief_sample_count = self._num_particles,
            )
            if critic_estimator is None
            else critic_estimator
        )

    @staticmethod
    def _mix_seed(seed: int, *parts: str) -> int:
        mixed = int(seed) & 0xFFFFFFFF
        for part in parts:
            mixed ^= int(crc32(str(part).encode("utf-8")) & 0xFFFFFFFF)
        return int(mixed & 0x7FFFFFFF)

    def _compute_expected_child_values_multi(
        self,
        *,
        histories: list[str],
        pending_actions: list[str],
        root_player_ids: np.ndarray,
        seed: int,
    ) -> np.ndarray:
        """Compute E_{a' ~ pi_prior(.|I(s'))}[Q_critic(s', a')[root_player_i]] across multiple infosets."""
        n = len(histories)
        if n == 0:
            return np.zeros((0,), dtype = np.float64)

        infosets = [str(x) for x in self._game.infoset_str_from_history_strs(histories)]
        uniq_map: dict[tuple[str, str], int] = {}
        uniq_infs: list[str] = []
        uniq_pends: list[str] = []
        row_to_uniq: list[int] = []
        for inf_s, pend_s in zip(infosets, pending_actions):
            key = (inf_s, pend_s)
            idx = uniq_map.get(key)
            if idx is None:
                idx = len(uniq_infs)
                uniq_map[key] = idx
                uniq_infs.append(inf_s)
                uniq_pends.append(pend_s)
            row_to_uniq.append(idx)

        pol_evals = self._policy_model.evaluate_batch(
            infoset_strs = uniq_infs,
            pending_actions = uniq_pends,
        )
        uniq_probs: list[np.ndarray] = []
        for ev in pol_evals:
            p = softmax_policy_probs(ev.logits, temperature = self._child_policy_temp).detach().cpu().numpy()
            uniq_probs.append(np.asarray(p, dtype = np.float64))

        q_last, aw_last, _ = self._critic_estimator.evaluate_histories_last_step_qvalues(
            history_rows = histories,
            pending_actions = pending_actions,
            seed = int(seed),
        )

        vals = np.zeros(n, dtype = np.float64)
        for i in range(n):
            legal = np.flatnonzero(aw_last[i] > 0.0)
            q_root = q_last[i, legal, int(root_player_ids[i])]
            probs = uniq_probs[row_to_uniq[i]]
            if legal.size == probs.size and legal.size > 0:
                vals[i] = float(np.sum(probs * q_root))
            elif legal.size > 0:
                vals[i] = float(np.mean(q_root))
        return vals

    def _compute_expected_child_values(
        self,
        *,
        histories: list[str],
        pending_actions: list[str],
        root_player_id: int,
        seed: int,
    ) -> np.ndarray:
        """Compute E_{a' ~ pi_prior(.|I(s'))}[Q_critic(s', a')[root_player]] in batched passes."""
        return self._compute_expected_child_values_multi(
            histories = histories,
            pending_actions = pending_actions,
            root_player_ids = np.full((len(histories),), int(root_player_id), dtype = np.int64),
            seed = seed,
        )

    def _advance_batch_one_ply_multi(
        self,
        *,
        histories: list[str],
        pending_actions: list[str],
        action_token_rows: np.ndarray,
        action_strs_taken: list[str],
        is_commit_taken: list[bool],
        root_player_ids: np.ndarray,
        seed: int,
        max_step_batch: int = 1024,
    ) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
        """Batch-step ``N`` concrete states by one action each across arbitrary root_player_ids."""
        n = len(histories)
        if n == 0:
            return [], [], np.zeros((0,), dtype = bool), np.zeros((0,), dtype = np.float64)
        if n > max_step_batch:
            all_nh: list[str] = []
            all_np: list[str] = []
            all_t: list[np.ndarray] = []
            all_u: list[np.ndarray] = []
            for s0 in range(0, n, max_step_batch):
                s1 = min(s0 + max_step_batch, n)
                nh, np_, t_, u_ = self._advance_batch_one_ply_multi(
                    histories = histories[s0:s1],
                    pending_actions = pending_actions[s0:s1],
                    action_token_rows = action_token_rows[s0:s1],
                    action_strs_taken = action_strs_taken[s0:s1],
                    is_commit_taken = is_commit_taken[s0:s1],
                    root_player_ids = root_player_ids[s0:s1],
                    seed = int(seed) + s0,
                    max_step_batch = max_step_batch,
                )
                all_nh.extend(nh)
                all_np.extend(np_)
                all_t.append(t_)
                all_u.append(u_)
            return all_nh, all_np, np.concatenate(all_t, axis = 0), np.concatenate(all_u, axis = 0)

        envs, _step0 = self._game.reconstruct_envs(
            histories,
            pending_actions = pending_actions,
            seed = int(seed),
        )
        action_batch = self._game.actions_from_np(np.asarray(action_token_rows, dtype = np.int64))
        next_step = envs.step(action_batch)
        next_histories = [str(x) for x in envs.advance_history_strs(histories)]
        is_term = np.asarray(next_step.is_terminal, dtype = bool)
        raw_rewards_3 = np.asarray(next_step.rewards, dtype = np.float64)
        shaped_3 = shape_doudizhu_utility(raw_rewards_3, win_reward_weight = self._win_reward_weight)
        term_util = shaped_3[np.arange(n, dtype = np.int64), np.asarray(root_player_ids, dtype = np.int64)]
        next_pending: list[str] = []
        for i in range(n):
            if is_term[i] or bool(is_commit_taken[i]):
                next_pending.append("")
            else:
                next_pending.append(str(action_strs_taken[i]).strip())
        return next_histories, next_pending, is_term, term_util

    def _advance_batch_one_ply(
        self,
        *,
        histories: list[str],
        pending_actions: list[str],
        action_token_rows: np.ndarray,
        action_strs_taken: list[str],
        is_commit_taken: list[bool],
        root_player_id: int,
        seed: int,
    ) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
        """Batch-step ``N`` concrete states by one action each.

        Returns ``(next_histories, next_pending, is_terminal [N], terminal_utility [N])``.
        """
        return self._advance_batch_one_ply_multi(
            histories = histories,
            pending_actions = pending_actions,
            action_token_rows = action_token_rows,
            action_strs_taken = action_strs_taken,
            is_commit_taken = is_commit_taken,
            root_player_ids = np.full((len(histories),), int(root_player_id), dtype = np.int64),
            seed = seed,
        )

    def search_with_particles(
        self,
        *,
        infoset_str: str,
        pending_action: str,
        pending_eval: PendingPolicyEval,
        root_player_id: int,
        belief_histories: Sequence[str],
        seed: int,
        particle_weights: Sequence[float] | np.ndarray | None = None,
    ) -> SymmetricLookaheadResult:
        """Run symmetric D-ply lookahead given pre-sampled CRN belief particles."""
        all_actions = [str(a).strip() for a in pending_eval.action_strs]
        all_commits = [bool(c) for c in pending_eval.is_commit]
        all_tokens = np.asarray(pending_eval.action_token_rows, dtype = np.int64)
        priors = softmax_policy_probs(pending_eval.logits, temperature = 1.0).detach().cpu().numpy()
        priors = np.asarray(priors, dtype = np.float64)

        particles = [str(h) for h in belief_histories]
        if not particles:
            raise RuntimeError("SymmetricCriticLookaheadEngine requires at least one belief particle.")
        if particle_weights is not None:
            pw = np.asarray(particle_weights, dtype = np.float64)
            pw_sum = float(np.sum(pw))
            pw = (pw / pw_sum) if pw_sum > 0.0 else np.full((len(particles),), 1.0 / len(particles), dtype = np.float64)
        else:
            pw = None

        sel_indices = select_top_k_action_indices(
            priors,
            max_actions = self._max_actions,
            top_p = self._top_p,
            min_actions = 2,
        )
        sel_actions = [all_actions[i] for i in sel_indices]
        k_act = len(sel_indices)
        b_cnt = len(particles)

        if self._lookahead_depth == 0:
            # Fixed 1-step Yomi + CentralCritic on real 3-player parsed histories!
            q_last, aw_last, _ = self._critic_estimator.evaluate_histories_last_step_qvalues(
                history_rows = particles,
                pending_actions = [str(pending_action).strip()] * b_cnt,
                seed = self._mix_seed(seed, "d0_critic"),
            )
            # Map pending_eval action indices cleanly onto legal slots of aw_last
            rollout_tmp, ns_tmp = self._critic_estimator._build_critic_rollout(
                history_rows = particles[:1],
                pending_action = str(pending_action).strip(),
                seed = self._mix_seed(seed, "d0_map"),
            )
            legal_map = self._critic_estimator._select_legal_action_indices(
                rollout = rollout_tmp,
                num_steps_np = ns_tmp,
                action_token_rows = all_tokens[sel_indices],
            )[0]  # [K]
            q_by_action: dict[str, float] = {}
            for pos, act_str in enumerate(sel_actions):
                slot = int(legal_map[pos])
                vals = q_last[:, slot, root_player_id]
                q_by_action[act_str] = float(np.sum(pw * vals) if pw is not None else np.mean(vals, dtype = np.float64))
        else:
            # Depth 1 or 2: 100% symmetric expansion across ALL K_act actions x ALL B particles!
            exp_histories: list[str] = []
            exp_pending: list[str] = []
            exp_tokens: list[np.ndarray] = []
            exp_act_strs: list[str] = []
            exp_commits: list[bool] = []
            exp_action_slot: list[int] = []

            norm_pend = str(pending_action).strip()
            for pos, act_idx in enumerate(sel_indices):
                tok_row = all_tokens[act_idx]
                act_s = all_actions[act_idx]
                is_c = all_commits[act_idx]
                for h_str in particles:
                    exp_histories.append(h_str)
                    exp_pending.append(norm_pend)
                    exp_tokens.append(tok_row)
                    exp_act_strs.append(act_s)
                    exp_commits.append(is_c)
                    exp_action_slot.append(pos)

            # Ply 1: step ALL K*B states symmetrically
            h1, p1, term1, util1 = self._advance_batch_one_ply(
                histories = exp_histories,
                pending_actions = exp_pending,
                action_token_rows = np.asarray(exp_tokens, dtype = np.int64),
                action_strs_taken = exp_act_strs,
                is_commit_taken = exp_commits,
                root_player_id = root_player_id,
                seed = self._mix_seed(seed, "ply1"),
            )

            values_kb = np.zeros(k_act * b_cnt, dtype = np.float64)
            values_kb[term1] = util1[term1]
            alive1 = np.flatnonzero(~term1)

            if alive1.size > 0:
                alive_h1 = [h1[int(i)] for i in alive1]
                alive_p1 = [p1[int(i)] for i in alive1]
                if self._lookahead_depth == 1:
                    vals_alive = self._compute_expected_child_values(
                        histories = alive_h1,
                        pending_actions = alive_p1,
                        root_player_id = root_player_id,
                        seed = self._mix_seed(seed, "ply1_critic"),
                    )
                    values_kb[alive1] = vals_alive
                else:
                    # Ply 2: acting player at depth 1 plays greedy infoset-legal prior pi_prior(.|I(s'))
                    infs1 = [str(x) for x in self._game.infoset_str_from_history_strs(alive_h1)]
                    uniq_map: dict[tuple[str, str], int] = {}
                    uniq_infs: list[str] = []
                    uniq_pends: list[str] = []
                    row_to_u: list[int] = []
                    for inf_s, pend_s in zip(infs1, alive_p1):
                        key = (inf_s, pend_s)
                        u = uniq_map.get(key)
                        if u is None:
                            u = len(uniq_infs)
                            uniq_map[key] = u
                            uniq_infs.append(inf_s)
                            uniq_pends.append(pend_s)
                        row_to_u.append(u)

                    evals1 = self._policy_model.evaluate_batch(
                        infoset_strs = uniq_infs,
                        pending_actions = uniq_pends,
                    )
                    # Extract greedy action token row for each unique (infoset, pending)
                    uniq_best_tok: list[np.ndarray] = []
                    uniq_best_str: list[str] = []
                    uniq_best_com: list[bool] = []
                    for u_idx, ev in enumerate(evals1):
                        best_i = int(ev.logits.detach().float().argmax().item())
                        dec = self._game.parse_infoset_str(uniq_infs[u_idx], uniq_pends[u_idx])
                        w_u = np.asarray(dec.last_available_actions.weights, dtype = np.float64)
                        legal_u = np.flatnonzero(w_u > 0.0)
                        toks_u = np.asarray(dec.last_available_actions.tokens, dtype = np.int64)[legal_u]
                        uniq_best_tok.append(toks_u[best_i])
                        uniq_best_str.append(str(ev.action_strs[best_i]).strip())
                        uniq_best_com.append(bool(ev.is_commit[best_i]))

                    ply2_tokens = np.asarray([uniq_best_tok[u] for u in row_to_u], dtype = np.int64)
                    ply2_strs = [uniq_best_str[u] for u in row_to_u]
                    ply2_coms = [uniq_best_com[u] for u in row_to_u]

                    h2, p2, term2, util2 = self._advance_batch_one_ply(
                        histories = alive_h1,
                        pending_actions = alive_p1,
                        action_token_rows = ply2_tokens,
                        action_strs_taken = ply2_strs,
                        is_commit_taken = ply2_coms,
                        root_player_id = root_player_id,
                        seed = self._mix_seed(seed, "ply2"),
                    )
                    vals2 = np.zeros(alive1.size, dtype = np.float64)
                    vals2[term2] = util2[term2]
                    alive2 = np.flatnonzero(~term2)
                    if alive2.size > 0:
                        vals2[alive2] = self._compute_expected_child_values(
                            histories = [h2[int(i)] for i in alive2],
                            pending_actions = [p2[int(i)] for i in alive2],
                            root_player_id = root_player_id,
                            seed = self._mix_seed(seed, "ply2_critic"),
                        )
                    values_kb[alive1] = vals2

            q_by_action = {}
            for pos, act_str in enumerate(sel_actions):
                chunk_vals = values_kb[pos * b_cnt : (pos + 1) * b_cnt]
                q_by_action[act_str] = float(np.sum(pw * chunk_vals) if pw is not None else np.mean(chunk_vals, dtype = np.float64))

        # Compute final policy distribution over all legal actions (pruned tail gets strict negative floor)
        floor_q = min(q_by_action.values()) - 10.0 if q_by_action else -100.0
        q_full = np.asarray([q_by_action.get(a, floor_q) for a in all_actions], dtype = np.float64)
        if self._greedy_q:
            # Break exact ties by prior
            scores = q_full + 1e-6 * priors
            logits = torch.as_tensor(scores, dtype = torch.float64)
            probs = softmax_policy_probs(logits, temperature = self._action_temp)
        else:
            norm_priors = priors / max(float(priors.sum()), 1e-12)
            logits_np = np.log(np.clip(norm_priors, 1e-30, 1.0)) + self._search_beta * (q_full - float(np.max(q_full)))
            # Mask out unevaluated tail actions so they cannot win
            eval_mask = np.asarray([a in q_by_action for a in all_actions], dtype = bool)
            logits_np = np.where(eval_mask, logits_np, -1e9)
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
        return SymmetricLookaheadResult(
            policy_prob = PolicyActionProb(action_strs = [x[0] for x in tuples], tensors = tensors),
            action_qvalues = q_by_action,
            selected_actions = tuple(sel_actions),
            num_particles = b_cnt,
            depth = self._lookahead_depth,
        )

    def _finalize_result(
        self,
        *,
        all_actions: list[str],
        all_commits: list[bool],
        priors: np.ndarray,
        sel_actions: list[str],
        q_by_action: dict[str, float],
        num_particles: int,
    ) -> SymmetricLookaheadResult:
        floor_q = min(q_by_action.values()) - 10.0 if q_by_action else -100.0
        q_full = np.asarray([q_by_action.get(a, floor_q) for a in all_actions], dtype = np.float64)
        if self._greedy_q:
            scores = q_full + 1e-6 * priors
            logits = torch.as_tensor(scores, dtype = torch.float64)
            probs = softmax_policy_probs(logits, temperature = self._action_temp)
        else:
            norm_priors = priors / max(float(priors.sum()), 1e-12)
            logits_np = np.log(np.clip(norm_priors, 1e-30, 1.0)) + self._search_beta * (q_full - float(np.max(q_full)))
            eval_mask = np.asarray([a in q_by_action for a in all_actions], dtype = bool)
            logits_np = np.where(eval_mask, logits_np, -1e9)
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
        return SymmetricLookaheadResult(
            policy_prob = PolicyActionProb(action_strs = [x[0] for x in tuples], tensors = tensors),
            action_qvalues = q_by_action,
            selected_actions = tuple(sel_actions),
            num_particles = int(num_particles),
            depth = self._lookahead_depth,
        )

    def search_batch_with_particles(
        self,
        *,
        infoset_strs: Sequence[str],
        pending_actions: Sequence[str],
        pending_evals: Sequence[PendingPolicyEval],
        root_player_ids: Sequence[int],
        belief_histories_batch: Sequence[Sequence[str]],
        seeds: Sequence[int],
        particle_weights_batch: Sequence[Sequence[float] | np.ndarray | None] | None = None,
    ) -> list[SymmetricLookaheadResult]:
        """Cross-infoset batched symmetric D-ply lookahead saturating GPU Agent/Critic forwards."""
        m = len(infoset_strs)
        if m == 0:
            return []
        if m == 1:
            return [
                self.search_with_particles(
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
        all_tokens_list: list[np.ndarray] = []
        priors_list: list[np.ndarray] = []
        particles_list: list[list[str]] = []
        sel_indices_list: list[list[int]] = []
        sel_actions_list: list[list[str]] = []
        norm_pends: list[str] = []

        for idx in range(m):
            pe = pending_evals[idx]
            acts = [str(a).strip() for a in pe.action_strs]
            coms = [bool(c) for c in pe.is_commit]
            toks = np.asarray(pe.action_token_rows, dtype = np.int64)
            pri = np.asarray(softmax_policy_probs(pe.logits, temperature = 1.0).detach().cpu().numpy(), dtype = np.float64)
            parts = [str(h) for h in belief_histories_batch[idx]]
            if not parts:
                raise RuntimeError("SymmetricCriticLookaheadEngine requires at least one belief particle.")
            sel_idx = select_top_k_action_indices(
                pri,
                max_actions = self._max_actions,
                top_p = self._top_p,
                min_actions = 2,
            )
            all_actions_list.append(acts)
            all_commits_list.append(coms)
            all_tokens_list.append(toks)
            priors_list.append(pri)
            particles_list.append(parts)
            sel_indices_list.append(sel_idx)
            sel_actions_list.append([acts[i] for i in sel_idx])
            norm_pends.append(str(pending_actions[idx]).strip())

        q_by_action_list: list[dict[str, float]] = [{} for _ in range(m)]
        batch_seed = self._mix_seed(int(seeds[0]), "batch_la", str(m))

        if self._lookahead_depth == 0:
            flat_h: list[str] = []
            flat_p: list[str] = []
            offsets: list[tuple[int, int]] = []
            for idx in range(m):
                s0 = len(flat_h)
                parts = particles_list[idx]
                flat_h.extend(parts)
                flat_p.extend([norm_pends[idx]] * len(parts))
                offsets.append((s0, len(flat_h)))

            eval_with_tok = getattr(self._critic_estimator, "evaluate_histories_last_step_qvalues_and_tokens", None)
            if callable(eval_with_tok):
                q_last, aw_last, _pid_last, at_last = eval_with_tok(
                    history_rows = flat_h,
                    pending_actions = flat_p,
                    seed = self._mix_seed(batch_seed, "d0_critic"),
                )
                for idx in range(m):
                    s0, s1 = offsets[idx]
                    legal_map = self._critic_estimator.match_action_token_rows_to_legal_slots(
                        legal_token_rows = at_last[s0],
                        legal_weight_row = aw_last[s0],
                        action_token_rows = all_tokens_list[idx][sel_indices_list[idx]],
                    )
                    r_pid = int(root_player_ids[idx])
                    q_map: dict[str, float] = {}
                    for pos, act_str in enumerate(sel_actions_list[idx]):
                        vals = q_last[s0:s1, int(legal_map[pos]), r_pid]
                        pw_i = None if particle_weights_batch is None else particle_weights_batch[idx]
                        if pw_i is not None:
                            w_arr = np.asarray(pw_i, dtype = np.float64)
                            w_arr = w_arr / max(float(np.sum(w_arr)), 1e-12)
                            q_map[act_str] = float(np.sum(w_arr * vals))
                        else:
                            q_map[act_str] = float(np.mean(vals, dtype = np.float64))
                    q_by_action_list[idx] = q_map
            else:
                q_last, _aw_last, _ = self._critic_estimator.evaluate_histories_last_step_qvalues(
                    history_rows = flat_h,
                    pending_actions = flat_p,
                    seed = self._mix_seed(batch_seed, "d0_critic"),
                )
                for idx in range(m):
                    s0, s1 = offsets[idx]
                    roll_tmp, ns_tmp = self._critic_estimator._build_critic_rollout(
                        history_rows = particles_list[idx][:1],
                        pending_action = norm_pends[idx],
                        seed = self._mix_seed(int(seeds[idx]), "d0_map"),
                    )
                    legal_map = self._critic_estimator._select_legal_action_indices(
                        rollout = roll_tmp,
                        num_steps_np = ns_tmp,
                        action_token_rows = all_tokens_list[idx][sel_indices_list[idx]],
                    )[0]
                    r_pid = int(root_player_ids[idx])
                    q_map = {}
                    for pos, act_str in enumerate(sel_actions_list[idx]):
                        vals = q_last[s0:s1, int(legal_map[pos]), r_pid]
                        pw_i = None if particle_weights_batch is None else particle_weights_batch[idx]
                        if pw_i is not None:
                            w_arr = np.asarray(pw_i, dtype = np.float64)
                            w_arr = w_arr / max(float(np.sum(w_arr)), 1e-12)
                            q_map[act_str] = float(np.sum(w_arr * vals))
                        else:
                            q_map[act_str] = float(np.mean(vals, dtype = np.float64))
                    q_by_action_list[idx] = q_map
        else:
            exp_histories: list[str] = []
            exp_pending: list[str] = []
            exp_tokens: list[np.ndarray] = []
            exp_act_strs: list[str] = []
            exp_commits: list[bool] = []
            exp_root_pids: list[int] = []
            slice_ranges: list[list[tuple[int, int]]] = []

            for idx in range(m):
                parts = particles_list[idx]
                acts = all_actions_list[idx]
                coms = all_commits_list[idx]
                toks = all_tokens_list[idx]
                np_str = norm_pends[idx]
                r_pid = int(root_player_ids[idx])
                item_ranges: list[tuple[int, int]] = []
                for act_idx in sel_indices_list[idx]:
                    s0 = len(exp_histories)
                    tok_row = toks[act_idx]
                    act_s = acts[act_idx]
                    is_c = coms[act_idx]
                    for h_str in parts:
                        exp_histories.append(h_str)
                        exp_pending.append(np_str)
                        exp_tokens.append(tok_row)
                        exp_act_strs.append(act_s)
                        exp_commits.append(is_c)
                        exp_root_pids.append(r_pid)
                    item_ranges.append((s0, len(exp_histories)))
                slice_ranges.append(item_ranges)

            exp_root_pids_np = np.asarray(exp_root_pids, dtype = np.int64)
            h1, p1, term1, util1 = self._advance_batch_one_ply_multi(
                histories = exp_histories,
                pending_actions = exp_pending,
                action_token_rows = np.asarray(exp_tokens, dtype = np.int64),
                action_strs_taken = exp_act_strs,
                is_commit_taken = exp_commits,
                root_player_ids = exp_root_pids_np,
                seed = self._mix_seed(batch_seed, "ply1"),
            )

            values_all = np.zeros(len(exp_histories), dtype = np.float64)
            values_all[term1] = util1[term1]
            alive1 = np.flatnonzero(~term1)

            if alive1.size > 0:
                alive_h1 = [h1[int(i)] for i in alive1]
                alive_p1 = [p1[int(i)] for i in alive1]
                alive_rp1 = exp_root_pids_np[alive1]
                if self._lookahead_depth == 1:
                    vals_alive = self._compute_expected_child_values_multi(
                        histories = alive_h1,
                        pending_actions = alive_p1,
                        root_player_ids = alive_rp1,
                        seed = self._mix_seed(batch_seed, "ply1_critic"),
                    )
                    values_all[alive1] = vals_alive
                else:
                    infs1 = [str(x) for x in self._game.infoset_str_from_history_strs(alive_h1)]
                    uniq_map: dict[tuple[str, str], int] = {}
                    uniq_infs: list[str] = []
                    uniq_pends: list[str] = []
                    row_to_u: list[int] = []
                    for inf_s, pend_s in zip(infs1, alive_p1):
                        key = (inf_s, pend_s)
                        u = uniq_map.get(key)
                        if u is None:
                            u = len(uniq_infs)
                            uniq_map[key] = u
                            uniq_infs.append(inf_s)
                            uniq_pends.append(pend_s)
                        row_to_u.append(u)

                    evals1 = self._policy_model.evaluate_batch(
                        infoset_strs = uniq_infs,
                        pending_actions = uniq_pends,
                    )
                    uniq_best_tok: list[np.ndarray] = []
                    uniq_best_str: list[str] = []
                    uniq_best_com: list[bool] = []
                    for u_idx, ev in enumerate(evals1):
                        best_i = int(ev.logits.detach().float().argmax().item())
                        dec = self._game.parse_infoset_str(uniq_infs[u_idx], uniq_pends[u_idx])
                        w_u = np.asarray(dec.last_available_actions.weights, dtype = np.float64)
                        legal_u = np.flatnonzero(w_u > 0.0)
                        toks_u = np.asarray(dec.last_available_actions.tokens, dtype = np.int64)[legal_u]
                        uniq_best_tok.append(toks_u[best_i])
                        uniq_best_str.append(str(ev.action_strs[best_i]).strip())
                        uniq_best_com.append(bool(ev.is_commit[best_i]))

                    ply2_tokens = np.asarray([uniq_best_tok[u] for u in row_to_u], dtype = np.int64)
                    ply2_strs = [uniq_best_str[u] for u in row_to_u]
                    ply2_coms = [uniq_best_com[u] for u in row_to_u]

                    h2, p2, term2, util2 = self._advance_batch_one_ply_multi(
                        histories = alive_h1,
                        pending_actions = alive_p1,
                        action_token_rows = ply2_tokens,
                        action_strs_taken = ply2_strs,
                        is_commit_taken = ply2_coms,
                        root_player_ids = alive_rp1,
                        seed = self._mix_seed(batch_seed, "ply2"),
                    )
                    vals2 = np.zeros(alive1.size, dtype = np.float64)
                    vals2[term2] = util2[term2]
                    alive2 = np.flatnonzero(~term2)
                    if alive2.size > 0:
                        vals2[alive2] = self._compute_expected_child_values_multi(
                            histories = [h2[int(i)] for i in alive2],
                            pending_actions = [p2[int(i)] for i in alive2],
                            root_player_ids = alive_rp1[alive2],
                            seed = self._mix_seed(batch_seed, "ply2_critic"),
                        )
                    values_all[alive1] = vals2

            for idx in range(m):
                q_map = {}
                pw_i = None if particle_weights_batch is None else particle_weights_batch[idx]
                w_arr = None
                if pw_i is not None:
                    w_arr = np.asarray(pw_i, dtype = np.float64)
                    w_arr = w_arr / max(float(np.sum(w_arr)), 1e-12)
                for pos, act_str in enumerate(sel_actions_list[idx]):
                    s0, s1 = slice_ranges[idx][pos]
                    vals = values_all[s0:s1]
                    q_map[act_str] = float(np.sum(w_arr * vals) if w_arr is not None else np.mean(vals, dtype = np.float64))
                q_by_action_list[idx] = q_map

        return [
            self._finalize_result(
                all_actions = all_actions_list[idx],
                all_commits = all_commits_list[idx],
                priors = priors_list[idx],
                sel_actions = sel_actions_list[idx],
                q_by_action = q_by_action_list[idx],
                num_particles = len(particles_list[idx]),
            )
            for idx in range(m)
        ]

    def compute_policy_action_prob(self, *, infoset_str: str, pending_action: str) -> PolicyActionProb:
        decoded = self._game.parse_infoset_str(str(infoset_str), "")
        root_player_id = int(np.asarray(decoded.player_ids, dtype = np.int64)[-1])
        if root_player_id < 0:
            raise RuntimeError("SymmetricCriticLookaheadEngine requires an active-player infoset_str.")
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
        res = self.search_with_particles(
            infoset_str = str(infoset_str),
            pending_action = norm_pend,
            pending_eval = pending_eval,
            root_player_id = root_player_id,
            belief_histories = [str(s.history_str) for s in belief_samples],
            seed = root_seed,
        )
        return res.policy_prob


__all__ = [
    "SymmetricCriticLookaheadEngine",
    "SymmetricLookaheadResult",
]
