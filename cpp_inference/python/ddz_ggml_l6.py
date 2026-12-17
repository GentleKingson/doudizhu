"""Zero-PyTorch L6_V3 Hybrid Search Engine backed 100% by C++/ggml (Agent + Yomi + Critic) + nanopokerlib.

Implements the exact L6_V3 recipe from runs/release_7tier_v3/gguf_q8_0/tiers_manifest_gguf.json:
  - Dual-role L5 root policy (policy_landlord.gguf + policy_peasant.gguf) with 1-ply OMW guard
  - Early Endgame PIMC Exact Alpha-Beta (tot<=24 or min_p<=6, B=32, kl_anchored beta=4.0, Critic fallback)
  - Midgame D=1 Sharpened Critic-Lookahead (top1<0.75, B=16, K<=6, top_p=0.98, child_T=0.4, beta=2.0)
  - Hard max_wall_ms timeout falling back cleanly to L5_DUAL
"""

from __future__ import annotations

from collections import OrderedDict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_BUILD_DIR = Path(__file__).resolve().parents[1] / "build"
if str(_BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(_BUILD_DIR))

import ddz_ggml
import nanopokerlib as npl


def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    finite = np.isfinite(x)
    if not np.any(finite):
        return np.zeros_like(x, dtype=np.float64)
    if temp <= 0.0:
        out = np.zeros_like(x, dtype=np.float64)
        out[int(np.argmax(np.where(finite, x, -1e30)))] = 1.0
        return out
    scaled = np.where(finite, x / float(temp), -1e30)
    m = float(np.max(scaled))
    e = np.where(finite, np.exp(scaled - m), 0.0)
    s = float(np.sum(e))
    return (e / s) if s > 0.0 else np.zeros_like(x, dtype=np.float64)


def _select_top_k_indices(
    probs: np.ndarray,
    *,
    max_actions: int = 6,
    top_p: float = 0.98,
    min_actions: int = 2,
) -> list[int]:
    order = np.argsort(-probs, kind="mergesort")
    sel: list[int] = []
    cum = 0.0
    for idx in order.tolist():
        p = float(probs[idx])
        if p <= 0.0 and len(sel) >= min_actions:
            break
        sel.append(int(idx))
        cum += p
        if len(sel) >= max_actions:
            break
        if len(sel) >= min_actions and cum >= top_p:
            break
    return sel


def _shape_doudizhu_utility(raw_rewards: np.ndarray, win_reward_weight: float = 0.5) -> np.ndarray:
    """Matches kagami.search.utility.shape_doudizhu_utility exactly."""
    r = np.asarray(raw_rewards, dtype=np.float64)
    w = float(win_reward_weight)
    win_sign = np.sign(r)
    return (1.0 - w) * r + w * win_sign


def _remaining_cards_from_channels(obs_channels_acting: np.ndarray) -> tuple[int, int, int]:
    """Exact remaining cards (rem_L, rem_P1, rem_P2) directly from obs_channels[108..269]."""
    rem = []
    for p in range(3):
        base = 108 + p * 54
        played = int(np.sum(obs_channels_acting[base : base + 54] > 0.5))
        init = 20 if p == 0 else 17
        rem.append(max(init - played, 0))
    return rem[0], rem[1], rem[2]


class GgmlL6HybridEngine:
    """Production zero-PyTorch L6_V3 Hybrid Search Engine on CPU via ggml."""

    def __init__(
        self,
        gguf_dir: str | Path,
        *,
        n_threads: int = 4,
        max_wall_ms: float = 0.0,
        seed: int = 20261217,
        endgame_threads: int = 4,
    ) -> None:
        self.gguf_dir = Path(gguf_dir)
        self.n_threads = int(n_threads)
        self.max_wall_ms = float(max_wall_ms)
        self.seed = int(seed)
        self.game = npl.doudizhu

        manifest_path = self.gguf_dir / "tiers_manifest_gguf.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            inf = manifest["tiers"]["L6"]["inference"]
            pctrl = manifest["tiers"]["L6"]["policy_controls"]
        else:
            inf = {}
            pctrl = {"force_one_move_win": True, "sampling_mode": "greedy"}

        self.search_budget = int(inf.get("search_budget", 16))
        self.search_beta = float(inf.get("search_beta", 2.0))
        self.max_actions = int(inf.get("max_actions", 6))
        self.top_p = float(inf.get("top_p", 0.98))
        self.child_policy_temp = float(inf.get("child_policy_temp", 0.4))
        self.trigger_top1_thresh = float(inf.get("trigger_top1_thresh", 0.75))
        self.endgame_cards_thresh = int(inf.get("endgame_cards_thresh", 24))
        self.endgame_min_player_cards = int(inf.get("endgame_min_player_cards", 6))
        self.endgame_trigger_top1_thresh = float(inf.get("endgame_trigger_top1_thresh", 1.0))
        self.endgame_aggregation = str(inf.get("endgame_aggregation", "kl_anchored"))
        self.endgame_max_nodes = int(inf.get("endgame_max_nodes", 300000))
        self.endgame_threads = int(endgame_threads)
        self.endgame_budget = int(inf.get("endgame_budget", 32))
        self.endgame_beta = float(inf.get("endgame_beta", 4.0))
        self.endgame_use_critic_fallback = bool(inf.get("endgame_use_critic_fallback", True))
        self.win_reward_weight = float(inf.get("win_reward_weight", 0.5))

        ctrl_json = json.dumps(pctrl)
        # Dual-role L5 root + batched child policy session (shared weights, persistent threadpool)
        self.policy = ddz_ggml.AgentSession(
            str(self.gguf_dir / "policy_landlord.gguf"),
            str(self.gguf_dir / "policy_peasant.gguf"),
            n_threads=self.n_threads,
            rng_seed=self.seed,
            controls_json=ctrl_json,
        )
        self.yomi = ddz_ggml.YomiSession(str(self.gguf_dir / "yomi.gguf"), n_threads=self.n_threads)
        self.critic = ddz_ggml.CriticSession(str(self.gguf_dir / "critic.gguf"), n_threads=self.n_threads)
        self._step_counter = 0

    def reset(self) -> None:
        self.policy.reset()
        self._step_counter = 0

    def _deadline_exceeded(self, t0: float, margin_ms: float = 0.0) -> bool:
        if self.max_wall_ms <= 0.0:
            return False
        return ((time.perf_counter() - t0) * 1000.0 + margin_ms) >= self.max_wall_ms

    def _remaining_wall_ms(self, t0: float) -> float:
        if self.max_wall_ms <= 0.0:
            return 0.0
        return max(self.max_wall_ms - (time.perf_counter() - t0) * 1000.0, 0.1)

    def _sample_unique_determinized_histories(
        self,
        *,
        infoset_str: str,
        view_player_id: int,
        obs_prefix_tokens: np.ndarray,
        state_channels: np.ndarray,
        num_samples: int,
        seed: int,
        max_wall_ms: float = 0.0,
    ) -> tuple[list[str], np.ndarray, float, bool]:
        """Sample B beliefs via C++ YomiSession, deduplicate, and determinize unique pairs."""
        y_res = self.yomi.sample_beliefs(
            int(view_player_id),
            obs_prefix_tokens,
            None,
            state_channels,
            num_samples=int(num_samples),
            temperature=1.0,
            seed=int(seed),
            short_circuit_forced=True,
            max_wall_ms=float(max_wall_ms),
        )
        if bool(y_res.get("timed_out", False)):
            return [], np.zeros((0,), dtype=np.float64), float(y_res["total_ms"]), True
        counts: OrderedDict[str, int] = OrderedDict()
        for bs in y_res["belief_strs"]:
            counts[bs] = counts.get(bs, 0) + 1
        uniq_b = list(counts.keys())
        det_h = [str(x) for x in self.game.determinize_history_strs([infoset_str] * len(uniq_b), uniq_b)]
        h_weights: OrderedDict[str, float] = OrderedDict()
        for h_s, bs in zip(det_h, uniq_b):
            h_weights[h_s] = h_weights.get(h_s, 0.0) + float(counts[bs])
        uniq_h = list(h_weights.keys())
        w_arr = np.asarray([h_weights[h] for h in uniq_h], dtype=np.float64)
        w_arr /= max(float(w_arr.sum()), 1e-12)
        return uniq_h, w_arr, float(y_res["total_ms"]), False

    def _eval_critic_histories(
        self,
        histories: list[str],
        pending_actions: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Parse histories via nanopokerlib and evaluate last-step Q-values via C++ CriticSession.

        Returns (q_last [B, A, 3], avail_tokens_last [B, A, 5], avail_weights_last [B, A]).
        """
        # Support optional pending_actions via parse_history_strs (note: if any pending_action non-empty,
        # parse_history_strs handles committed history; pending mid-sequence states are rare in D=1).
        hb = self.game.parse_history_strs(histories)
        obs_tok = np.asarray(hb.observations.tokens, dtype=np.int32)
        obs_ch = np.asarray(hb.observations.channels, dtype=np.float32)
        num_steps = np.asarray(hb.num_steps, dtype=np.int32)

        B = len(histories)
        last_idx = np.clip(num_steps - 1, 0, obs_tok.shape[1] - 1)
        row_ar = np.arange(B, dtype=np.int64)
        last_ch = np.ascontiguousarray(obs_ch[row_ar, last_idx])  # [B, 3, 288]
        last_at = np.ascontiguousarray(hb.last_available_actions.tokens, dtype=np.int32)   # [B, A, 5]
        last_aw = np.ascontiguousarray(hb.last_available_actions.weights, dtype=np.float32)  # [B, A]

        # If any pending_action is non-empty, reconstruct env to get exact current-stage channels/avail
        if any(p for p in pending_actions):
            for i, p_act in enumerate(pending_actions):
                if not p_act:
                    continue
                _, step0 = self.game.reconstruct_envs([histories[i]], pending_actions=[p_act], seed=0)
                last_ch[i] = np.asarray(step0.observations.channels[0], dtype=np.float32)
                last_at[i] = np.asarray(step0.available_actions.tokens[0], dtype=np.int32)
                last_aw[i] = np.asarray(step0.available_actions.weights[0], dtype=np.float32)

        q_last = self.critic.eval_last_step_qvalues(obs_tok, num_steps, last_ch, last_at, last_aw)
        return q_last, last_at, last_aw

    def _eval_child_policies_batch(
        self,
        infosets: list[str],
        pending_actions: list[str],
    ) -> list[np.ndarray]:
        """Evaluate sharpened child prior probabilities pi_prior(. | I(s')) via C++ AgentSession."""
        pb = self.game.parse_infoset_strs(infosets, pending_actions)
        obs_tok_all = np.asarray(pb.observations.tokens, dtype=np.int32)     # [B, T, 3, L]
        obs_ch_all = np.asarray(pb.observations.channels, dtype=np.float32)  # [B, T, 3, 288]
        num_steps = np.asarray(pb.num_steps, dtype=np.int32)
        pids_all = np.asarray(pb.player_ids, dtype=np.int32)

        B, T, _, L = obs_tok_all.shape
        last_idx = np.clip(num_steps - 1, 0, T - 1)
        row_ar = np.arange(B, dtype=np.int64)
        acting_pids = np.ascontiguousarray(pids_all[row_ar, last_idx], dtype=np.int32)

        obs_acting = np.empty((B, T, L), dtype=np.int32)
        ch_acting = np.empty((B, obs_ch_all.shape[-1]), dtype=np.float32)
        for i in range(B):
            p = int(acting_pids[i])
            obs_acting[i] = obs_tok_all[i, :, p, :]
            ch_acting[i] = obs_ch_all[i, int(last_idx[i]), p, :]
        at_last = np.ascontiguousarray(pb.last_available_actions.tokens, dtype=np.int32)
        aw_last = np.ascontiguousarray(pb.last_available_actions.weights, dtype=np.float32)

        logits = self.policy.eval_prefix_batch_acting(
            acting_pids, obs_acting, num_steps, ch_acting, at_last, aw_last
        )
        probs_list: list[np.ndarray] = []
        for i in range(B):
            legal = np.flatnonzero(aw_last[i] > 0.0)
            p_leg = _softmax_np(logits[i, legal], temp=self.child_policy_temp)
            probs_list.append(p_leg)
        return probs_list

    def act_step(
        self,
        *,
        player_id: int,
        obs_tokens: np.ndarray,         # [3, L]
        obs_channels: np.ndarray,       # [3, 288]
        avail_tokens: np.ndarray,       # [A, 5]
        avail_weights: np.ndarray,      # [A]
        avail_is_commit: np.ndarray | None,
        infoset_str: str | None = None,
        pending_action: str = "",
        avail_action_strs: list[str] | None = None,
        obs_prefix_acting: np.ndarray | None = None,  # [T_obs, L] for Yomi (optional; parsed if None)
        allow_search: bool = True,
    ) -> dict[str, Any]:
        """Advance stateful KV-Cache and execute L6 Hybrid Search when triggered."""
        t0 = time.perf_counter()

        # 1. Always step L5_DUAL incremental KV-Cache first (~0.9-1.9 ms)
        root_res = self.policy.step(
            int(player_id), obs_tokens, obs_channels, avail_tokens, avail_weights,
            avail_is_commit, apply_controls=True,
        )
        self._step_counter += 1

        chosen_idx = int(root_res["chosen_idx"])
        top1_prob = float(root_res["top1_prob"])
        used_omw = bool(root_res["used_omw"])
        probs = np.asarray(root_res["probs"], dtype=np.float64)
        legal_indices = np.flatnonzero(avail_weights > 0.0)

        out = {
            "chosen_idx": chosen_idx,
            "top1_prob": top1_prob,
            "used_omw": used_omw,
            "used_search": False,
            "search_mode": "policy",
            "timed_out": False,
            "yomi_ms": 0.0,
            "child_pol_ms": 0.0,
            "critic_ms": 0.0,
            "ab_ms": 0.0,
            "elapsed_ms": 0.0,
        }

        if (
            not allow_search
            or player_id < 0
            or used_omw
            or legal_indices.size <= 1
            or not infoset_str
            or avail_action_strs is None
        ):
            out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

        act_ch = obs_channels[int(player_id)]
        rem_l, rem_p1, rem_p2 = _remaining_cards_from_channels(act_ch)
        tot_rem = rem_l + rem_p1 + rem_p2
        min_rem = min(rem_l, rem_p1, rem_p2)

        is_endgame = (
            (self.endgame_cards_thresh > 0 and tot_rem <= self.endgame_cards_thresh)
            or (self.endgame_min_player_cards > 0 and min_rem <= self.endgame_min_player_cards)
        )
        want_endgame = is_endgame and (top1_prob <= self.endgame_trigger_top1_thresh)
        want_midgame = (not want_endgame) and (top1_prob < self.trigger_top1_thresh)

        if not (want_endgame or want_midgame):
            out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

        if self._deadline_exceeded(t0, margin_ms=10.0):
            out["timed_out"] = True
            out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

        # Prepare Yomi obs prefix if caller didn't pass cached sequence
        if obs_prefix_acting is None:
            pb0 = self.game.parse_infoset_strs([infoset_str], [pending_action])
            n_st = int(pb0.num_steps[0])
            obs_prefix_acting = np.ascontiguousarray(
                np.asarray(pb0.observations.tokens[0, :n_st, int(player_id), :], dtype=np.int32)
            )

        step_seed = (self.seed ^ (self._step_counter * 0x9E3779B1)) & 0x7FFFFFFF

        # Map legal action indices <-> action strings
        legal_strs = [str(avail_action_strs[i]).strip() for i in legal_indices.tolist()]
        legal_priors = probs[legal_indices]
        legal_priors = legal_priors / max(float(legal_priors.sum()), 1e-12)

        # ==================================================================
        # Branch A: Early Endgame Exact Alpha-Beta + Yomi 2.3 PIMC + Critic fallback
        # ==================================================================
        if want_endgame:
            uniq_h, weights, y_ms, y_to = self._sample_unique_determinized_histories(
                infoset_str=infoset_str,
                view_player_id=int(player_id),
                obs_prefix_tokens=obs_prefix_acting,
                state_channels=act_ch,
                num_samples=self.endgame_budget,
                seed=step_seed,
                max_wall_ms=self._remaining_wall_ms(t0),
            )
            out["yomi_ms"] = y_ms
            if y_to or self._deadline_exceeded(t0, margin_ms=5.0):
                out["timed_out"] = True
                out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
                return out

            t_ab0 = time.perf_counter()
            cpp_items = self.game.solve_endgame_histories(
                uniq_h,
                str(pending_action).strip(),
                float(self.win_reward_weight),
                int(self.endgame_max_nodes),
                64,
                int(self.endgame_threads),
            )
            out["ab_ms"] = (time.perf_counter() - t_ab0) * 1000.0
            val_sums = np.zeros(len(legal_strs), dtype=np.float64)
            solved_w = 0.0
            unsolved_idx: list[int] = []
            str_to_pos = {s: i for i, s in enumerate(legal_strs)}

            for u_i, item in enumerate(cpp_items):
                if bool(item["solved"]):
                    w_u = float(weights[u_i])
                    solved_w += w_u
                    for a_s, a_v in zip(item["action_strs"], item["action_values"]):
                        pos = str_to_pos.get(str(a_s).strip())
                        if pos is not None:
                            val_sums[pos] += w_u * float(a_v)
                else:
                    unsolved_idx.append(u_i)

            eff_w = solved_w
            if unsolved_idx and self.endgame_use_critic_fallback and not self._deadline_exceeded(t0, margin_ms=5.0):
                t_c0 = time.perf_counter()
                uns_h = [uniq_h[i] for i in unsolved_idx]
                q_last, at_last, _aw_last = self._eval_critic_histories(uns_h, [pending_action] * len(uns_h))
                out["critic_ms"] = (time.perf_counter() - t_c0) * 1000.0
                # Match legal action tokens onto critic action slots
                tok_map = {tuple(at_last[0, a].tolist()): a for a in range(at_last.shape[1])}
                slots = [tok_map.get(tuple(avail_tokens[li].tolist()), -1) for li in legal_indices.tolist()]
                if all(s >= 0 for s in slots):
                    for loc_i, u_i in enumerate(unsolved_idx):
                        w_u = float(weights[u_i])
                        eff_w += w_u
                        for pos, sl in enumerate(slots):
                            val_sums[pos] += w_u * float(q_last[loc_i, sl, int(player_id)])

            if eff_w >= 0.4:
                q_mean = val_sums / eff_w
                if self.endgame_aggregation == "expected":
                    scores = q_mean + 1e-4 * legal_priors
                else:
                    scores = np.log(np.clip(legal_priors, 1e-30, 1.0)) + self.endgame_beta * (q_mean - float(np.max(q_mean)))
                best_pos = int(np.argmax(scores))
                out["chosen_idx"] = int(legal_indices[best_pos])
                out["used_search"] = True
                out["search_mode"] = "endgame"
            out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

        # ==================================================================
        # Branch B: Midgame D=1 Sharpened Critic-Lookahead
        # ==================================================================
        sel_pos = _select_top_k_indices(
            legal_priors,
            max_actions=self.max_actions,
            top_p=self.top_p,
            min_actions=2,
        )
        if len(sel_pos) <= 1:
            out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

        uniq_h, weights, y_ms, y_to = self._sample_unique_determinized_histories(
            infoset_str=infoset_str,
            view_player_id=int(player_id),
            obs_prefix_tokens=obs_prefix_acting,
            state_channels=act_ch,
            num_samples=self.search_budget,
            seed=step_seed,
            max_wall_ms=self._remaining_wall_ms(t0),
        )
        out["yomi_ms"] = y_ms
        if y_to or self._deadline_exceeded(t0, margin_ms=10.0):
            out["timed_out"] = True
            out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
            return out

        K_act = len(sel_pos)
        U_part = len(uniq_h)
        exp_h: list[str] = []
        exp_pend: list[str] = []
        exp_toks: list[np.ndarray] = []
        exp_strs: list[str] = []
        exp_comm: list[bool] = []
        exp_k_idx: list[int] = []
        exp_u_idx: list[int] = []

        for k_i, pos in enumerate(sel_pos):
            li = int(legal_indices[pos])
            tok = avail_tokens[li]
            astr = legal_strs[pos]
            comm = bool(avail_is_commit[li]) if avail_is_commit is not None else True
            for u_i, h_s in enumerate(uniq_h):
                exp_h.append(h_s)
                exp_pend.append(pending_action)
                exp_toks.append(tok)
                exp_strs.append(astr)
                exp_comm.append(comm)
                exp_k_idx.append(k_i)
                exp_u_idx.append(u_i)

        # Batch step all K_act * U_part children 1 ply via C++ nanopokerlib
        envs, _ = self.game.reconstruct_envs(exp_h, pending_actions=exp_pend, seed=step_seed)
        next_step = envs.step(self.game.actions_from_np(np.asarray(exp_toks, dtype=np.int64)))
        next_h = [str(x) for x in envs.advance_history_strs(exp_h)]
        is_term = np.asarray(next_step.is_terminal, dtype=bool)
        raw_rew = np.asarray(next_step.rewards, dtype=np.float64)
        term_u = _shape_doudizhu_utility(raw_rew, win_reward_weight=self.win_reward_weight)[:, int(player_id)]

        child_vals = np.zeros(len(exp_h), dtype=np.float64)
        child_vals[is_term] = term_u[is_term]

        non_term_indices = np.flatnonzero(~is_term).tolist()
        if non_term_indices:
            if self._deadline_exceeded(t0, margin_ms=5.0):
                out["timed_out"] = True
                out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
                return out

            nt_h = [next_h[i] for i in non_term_indices]
            nt_pend = [
                "" if exp_comm[i] else exp_strs[i]
                for i in non_term_indices
            ]

            use_fast_prefix = False
            if not pending_action:
                hb_par = self.game.parse_history_strs(uniq_h)
                par_obs = np.ascontiguousarray(hb_par.observations.tokens, dtype=np.int32)
                par_ns = np.asarray(hb_par.num_steps, dtype=np.int32)
                if int(np.min(par_ns)) == int(np.max(par_ns)):
                    use_fast_prefix = True
                    tp = int(par_ns[0])
                    par_obs_trim = np.ascontiguousarray(par_obs[:, :tp, :, :], dtype=np.int32)
                    nt_idx_arr = np.asarray(non_term_indices, dtype=np.int64)
                    c_pidx = np.asarray([exp_u_idx[i] for i in non_term_indices], dtype=np.int32)
                    c_pids = np.ascontiguousarray(np.asarray(next_step.player_ids, dtype=np.int32)[nt_idx_arr])
                    c_obs = np.ascontiguousarray(np.asarray(next_step.observations.tokens, dtype=np.int32)[nt_idx_arr])
                    c_ch = np.ascontiguousarray(np.asarray(next_step.observations.channels, dtype=np.float32)[nt_idx_arr])
                    c_at = np.ascontiguousarray(np.asarray(next_step.available_actions.tokens, dtype=np.int32)[nt_idx_arr])
                    aw_last = np.ascontiguousarray(np.asarray(next_step.available_actions.weights, dtype=np.float32)[nt_idx_arr])

                    M_nt = len(non_term_indices)
                    row_m = np.arange(M_nt, dtype=np.int64)
                    c_obs_act = np.ascontiguousarray(c_obs[row_m, c_pids])  # [M, L]
                    c_ch_act = np.ascontiguousarray(c_ch[row_m, c_pids])    # [M, 288]

                    # 1. Fast shared-parent KV-Cache child policy (zero parse_infoset_strs!)
                    t_cp0 = time.perf_counter()
                    c_logits = self.policy.eval_children_from_parent_prefixes(
                        par_obs_trim, c_pidx, c_pids, c_obs_act, c_ch_act, c_at, aw_last
                    )
                    out["child_pol_ms"] = (time.perf_counter() - t_cp0) * 1000.0
                    if self._deadline_exceeded(t0, margin_ms=5.0):
                        out["timed_out"] = True
                        out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
                        return out

                    # 2. Fast shared-parent KV-Cache Critic (with root_pid dedup!)
                    t_cr0 = time.perf_counter()
                    q_last = self.critic.eval_children_from_parent_prefixes(
                        par_obs_trim, c_pidx, c_obs, c_ch, c_at, aw_last
                    )
                    out["critic_ms"] = (time.perf_counter() - t_cr0) * 1000.0

                    for loc_i, orig_i in enumerate(non_term_indices):
                        leg = np.flatnonzero(aw_last[loc_i] > 0.0)
                        if leg.size > 0:
                            p_child = _softmax_np(c_logits[loc_i, leg], temp=self.child_policy_temp)
                            q_root = q_last[loc_i, leg, int(player_id)]
                            child_vals[orig_i] = float(np.sum(p_child * q_root))

            if not use_fast_prefix:
                # General fallback path (when root has pending_action != "")
                child_infs = [str(x) for x in self.game.infoset_str_from_history_strs(nt_h)]
                uniq_map: dict[tuple[str, str], int] = {}
                u_infs: list[str] = []
                u_pends: list[str] = []
                row_to_u: list[int] = []
                for inf_s, p_s in zip(child_infs, nt_pend):
                    key = (inf_s, p_s)
                    idx = uniq_map.get(key)
                    if idx is None:
                        idx = len(u_infs)
                        uniq_map[key] = idx
                        u_infs.append(inf_s)
                        u_pends.append(p_s)
                    row_to_u.append(idx)

                t_cp0 = time.perf_counter()
                u_probs = self._eval_child_policies_batch(u_infs, u_pends)
                out["child_pol_ms"] = (time.perf_counter() - t_cp0) * 1000.0
                t_cr0 = time.perf_counter()
                q_last, _at_last, aw_last = self._eval_critic_histories(nt_h, nt_pend)
                out["critic_ms"] = (time.perf_counter() - t_cr0) * 1000.0

                for loc_i, orig_i in enumerate(non_term_indices):
                    leg = np.flatnonzero(aw_last[loc_i] > 0.0)
                    q_root = q_last[loc_i, leg, int(player_id)]
                    p_child = u_probs[row_to_u[loc_i]]
                    if leg.size == p_child.size and leg.size > 0:
                        child_vals[orig_i] = float(np.sum(p_child * q_root))
                    elif leg.size > 0:
                        child_vals[orig_i] = float(np.mean(q_root))

        # Weighted mean over unique particles per candidate action
        q_sel = np.zeros(K_act, dtype=np.float64)
        for idx in range(len(exp_h)):
            q_sel[exp_k_idx[idx]] += float(weights[exp_u_idx[idx]]) * float(child_vals[idx])

        sel_priors = np.asarray([legal_priors[pos] for pos in sel_pos], dtype=np.float64)
        scores = np.log(np.clip(sel_priors, 1e-30, 1.0)) + self.search_beta * (q_sel - float(np.max(q_sel)))
        best_k = int(np.argmax(scores))
        out["chosen_idx"] = int(legal_indices[sel_pos[best_k]])
        out["used_search"] = True
        out["search_mode"] = "critic_lookahead_d1"
        out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return out
