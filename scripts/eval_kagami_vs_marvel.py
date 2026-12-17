#!/usr/bin/env python3
"""Single-process paired duplicate-deal evaluator for MARVEL vs MARVEL+Yomi+Kagami.

Runs all policies inside ONE Python process so single-chip TPU v5e-1 (exclusive device lock)
can evaluate MARVEL direct vs Kagami search cleanly with exact duplicate-deal seat swapping,
strict FP32 ``high`` precision guarding, WP + ADP + 95% CIs, bomb telemetry, decision latency
(amortized and true single-call p50/p95), and optional divergence diagnostics.

Supported Kagami search routines:
  - ``rollout-crn``     : Route 1 — Batched CRN variance-reduced PIMC Policy Rollout (+ Top-K pruning, optional H-step Critic leaf)
  - ``critic-lookahead``: Route 2 — Fixed Symmetric D-ply Critic-Lookahead (D in {0, 1, 2}, CRN particles, aligned u(r; w))
  - ``endgame-exact``   : Route 3 — C++ multi-threaded exact Alpha-Beta + Yomi PIMC endgame solver
  - ``hybrid``          : Midgame (Route 1 or Route 2) + Endgame (Route 3) combined router
  - Legacy baselines    : ``local-subgame``, ``critic-1step``, ``update-equiv``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any, Sequence
from zlib import crc32

import numpy as np
import torch

from kagami.connectors.marvel import DualRoleMarvelModel, MarvelModel
from kagami.connectors.yomi import YomiBeliefModel
from kagami.core.common import softmax_policy_probs
from kagami.games import DoudizhuInferenceEngine, DoudizhuInferenceEngineConfig
from kagami.search.critic_value_estimator import CriticActionValueEstimator
from kagami.search.endgame_solver import EndgameExactSearchEngine
from kagami.search.particle_reweight import reweight_particles_batch
from kagami.search.pending_policy import PendingPolicyEval, PendingPolicyQueryService
from kagami.search.rollout_value_estimator import RolloutActionValueEstimator
from kagami.search.routines import default_local_search_floor
from kagami.search.symmetric_lookahead import SymmetricCriticLookaheadEngine
from kagami.search.update_equivalent import UpdateEquivalentSearchEngine
from kagami.search.utility import count_bombs_from_history, count_remaining_cards_from_history_or_infoset
from marvel.device import import_tpu_if_available, is_tpu_device, resolve_device
from marvel.env_batch import EnvStepBatch
from marvel.eval.arena import MarvelCheckpointPolicy, MetricSummary, _summarize
from marvel.game_identity import resolve_nanopokerlib_game_module
from marvel.model import CentralCritic
from marvel.policy_controls import (
    DouDiZhuActionAnalyzer,
    PolicyControlConfig,
    SUPPORTED_PERSONAS,
    resolve_search_persona_win_weight,
)
from marvel.runtime.checkpoints import CheckpointManager


ALL_ROUTINES = (
    "rollout-crn",
    "critic-lookahead",
    "endgame-exact",
    "hybrid",
    "local-subgame",
    "critic-1step",
    "update-equiv",
)


@dataclass(frozen = True)
class KagamiEvalResult:
    left_name: str
    right_name: str
    routine: str
    num_deals: int
    seed: int
    search_budget: int
    search_floor: int | None
    search_beta: float
    belief_temp: float
    search_temp: float
    min_top1_uncertainty: float
    elapsed_sec: float
    search_calls: int
    skipped_forced_calls: int
    skipped_confident_calls: int
    mean_search_ms: float
    as_landlord_win_rate: MetricSummary
    as_landlord_avg_gain: MetricSummary
    as_peasants_win_rate: MetricSummary
    as_peasants_avg_gain: MetricSummary
    role_avg_win_rate: MetricSummary
    role_avg_avg_gain: MetricSummary
    # Extended telemetry (EXP011)
    win_reward_weight: float = 0.5
    total_decision_moves: int = 0
    midgame_search_calls: int = 0
    endgame_search_calls: int = 0
    skipped_phase_calls: int = 0
    search_trigger_rate: float = 0.0
    p95_search_ms: float = 0.0
    avg_ms_per_move: float = 0.0
    single_call_samples: int = 0
    single_call_mean_ms: float = 0.0
    single_call_p95_ms: float = 0.0
    endgame_exact_solve_rate: float = 0.0
    endgame_fallback_rate: float = 0.0
    bomb_game_rate: float = 0.0
    mean_bombs_per_game: float = 0.0
    as_landlord_bomb_game_rate: float = 0.0
    as_landlord_mean_bombs: float = 0.0
    as_peasants_bomb_game_rate: float = 0.0
    as_peasants_mean_bombs: float = 0.0
    matmul_precision: str = "high"
    config: dict[str, Any] = field(default_factory = dict)
    divergences: list[dict[str, Any]] = field(default_factory = list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _CpuDeviceCfg:
    device = torch.device("cpu")


def decide_search_trigger(
    *,
    routine: str,
    player_id: int,
    tot_rem: int,
    min_rem: int,
    top1_prob: float,
    top1_margin: float,
    trigger_top1_thresh: float,
    trigger_margin_thresh: float,
    endgame_cards_thresh: int,
    landlord_endgame_cards_thresh: int | None,
    endgame_min_player_cards: int,
    endgame_trigger_top1_thresh: float,
) -> tuple[str | None, str]:
    """Decide whether to trigger 'endgame', 'midgame', or skip ('phase' / 'confident').

    Supports role-aware endgame threshold (tighter threshold for Landlord pid==0 to curb
    PIMC over-pessimism) and top1-top2 margin gating to skip non-ambiguous midgame moves.
    """
    eff_eg_thresh = (
        int(landlord_endgame_cards_thresh)
        if (int(player_id) == 0 and landlord_endgame_cards_thresh is not None)
        else int(endgame_cards_thresh)
    )
    in_endgame = (
        (eff_eg_thresh > 0 and int(tot_rem) <= eff_eg_thresh)
        or (int(endgame_min_player_cards) > 0 and int(min_rem) <= int(endgame_min_player_cards))
    )

    if routine == "endgame-exact":
        if not in_endgame:
            return None, "phase"
        if endgame_trigger_top1_thresh < 1.0 and top1_prob >= endgame_trigger_top1_thresh:
            return None, "confident"
        return "endgame", "trigger"

    if routine == "hybrid":
        if in_endgame:
            if endgame_trigger_top1_thresh < 1.0 and top1_prob >= endgame_trigger_top1_thresh:
                return None, "confident"
            return "endgame", "trigger"
        if (trigger_top1_thresh < 1.0 and top1_prob >= trigger_top1_thresh) or (
            trigger_margin_thresh < 1.0 and top1_margin >= trigger_margin_thresh
        ):
            return None, "confident"
        return "midgame", "trigger"

    if (trigger_top1_thresh < 1.0 and top1_prob >= trigger_top1_thresh) or (
        trigger_margin_thresh < 1.0 and top1_margin >= trigger_margin_thresh
    ):
        return None, "confident"
    return "midgame", "trigger"


@dataclass
class _ActionChoiceInfo:
    action_str: str
    action_values: dict[str, float]
    search_kind: str
    call_ms: float
    endgame_solved_frac: float | None = None
    endgame_used_fallback: bool = False
    action_probs: dict[str, float] = field(default_factory = dict)
    action_strs: tuple[str, ...] = ()


class SingleProcessKagamiSearcher:
    """In-process Kagami search wrapper sharing the active accelerator with MARVEL."""

    def __init__(
        self,
        *,
        game: Any,
        policy_checkpoint: str | Path,
        belief_checkpoint: str | Path,
        device: torch.device,
        routine: str = "local-subgame",
        search_budget: int = 16,
        search_floor: int | None = None,
        search_beta: float = 1.0,
        belief_temp: float = 1.0,
        search_temp: float = 1.0,
        action_temp: float = 0.0,
        seed: int = 0,
        win_reward_weight: float = 0.5,
        max_actions: int = 6,
        top_p: float = 0.98,
        lookahead_depth: int = 1,
        rollout_horizon: int | None = None,
        child_policy_temp: float = 1.0,
        greedy_q: bool = False,
        endgame_cards_thresh: int = 20,
        endgame_min_player_cards: int = 0,
        endgame_aggregation: str = "kl_anchored",
        endgame_max_nodes: int = 150000,
        endgame_threads: int = 8,
        endgame_budget: int | None = None,
        endgame_beta: float | None = None,
        endgame_use_critic_fallback: bool = True,
        hybrid_midgame_routine: str = "critic-lookahead",
        yomi_batch_max_particles: int = 256,
        search_amp_dtype: str | None = None,
        persona: str | None = None,
        force_one_move_win: bool = False,
        landlord_search_beta: float | None = None,
        landlord_endgame_cards_thresh: int | None = None,
        landlord_endgame_beta: float | None = None,
        max_wall_ms: float = 0.0,
        landlord_checkpoint: str | Path | None = None,
        peasant_checkpoint: str | Path | None = None,
        particle_likelihood_temp: float = 0.0,
        particle_likelihood_steps: int = 4,
    ) -> None:
        self.game = game
        self.device = device
        self.routine = str(routine).strip().lower()
        self.search_budget = int(search_budget)
        self.search_beta = float(search_beta)
        self.belief_temp = float(belief_temp)
        self.search_temp = float(search_temp)
        self.action_temp = float(action_temp)
        self.seed = int(seed)
        self.persona = None if persona is None else str(persona).strip().lower()
        self.win_reward_weight = (
            resolve_search_persona_win_weight(self.persona)
            if self.persona is not None
            else float(win_reward_weight)
        )
        self.force_one_move_win = bool(force_one_move_win)
        self.landlord_search_beta = None if landlord_search_beta is None else float(landlord_search_beta)
        self.landlord_endgame_cards_thresh = (
            None if landlord_endgame_cards_thresh is None else int(landlord_endgame_cards_thresh)
        )
        self.landlord_endgame_beta = None if landlord_endgame_beta is None else float(landlord_endgame_beta)
        self.max_wall_ms = max(0.0, float(max_wall_ms))
        self.particle_likelihood_temp = float(particle_likelihood_temp)
        self.particle_likelihood_steps = max(0, int(particle_likelihood_steps))
        self._action_analyzer = DouDiZhuActionAnalyzer(game)
        self.max_actions = int(max_actions)
        self.top_p = float(top_p)
        self.lookahead_depth = int(lookahead_depth)
        self.rollout_horizon = None if rollout_horizon is None else int(rollout_horizon)
        self.child_policy_temp = float(child_policy_temp)
        self.greedy_q = bool(greedy_q)
        self.endgame_cards_thresh = int(endgame_cards_thresh)
        self.endgame_min_player_cards = int(endgame_min_player_cards)
        self.endgame_aggregation = str(endgame_aggregation).strip().lower()
        self.endgame_max_nodes = int(endgame_max_nodes)
        self.endgame_threads = int(endgame_threads)
        self.endgame_budget = int(search_budget) if endgame_budget is None else int(endgame_budget)
        self.endgame_beta = float(search_beta) if endgame_beta is None else float(endgame_beta)
        self.endgame_use_critic_fallback = bool(endgame_use_critic_fallback)
        self.hybrid_midgame_routine = str(hybrid_midgame_routine).strip().lower()
        self.yomi_batch_max_particles = max(1, int(yomi_batch_max_particles))
        self.search_amp_dtype = search_amp_dtype

        self.search_floor = (
            default_local_search_floor(self.search_budget)
            if (self.routine == "local-subgame" and search_floor is None)
            else search_floor
        )

        self._legacy_engine: DoudizhuInferenceEngine | None = None
        self._policy_model: MarvelModel | None = None
        self._belief_model: YomiBeliefModel | None = None
        self._critic_model: CentralCritic | None = None
        self._query_svc: PendingPolicyQueryService | None = None
        self._critic_estimator: CriticActionValueEstimator | None = None

        self._rollout_crn_estimator: RolloutActionValueEstimator | None = None
        self._lookahead_engine: SymmetricCriticLookaheadEngine | None = None
        self._endgame_engine: EndgameExactSearchEngine | None = None
        self._landlord_endgame_engine: EndgameExactSearchEngine | None = None

        if self.routine not in ALL_ROUTINES:
            raise ValueError(f"Unsupported routine '{routine}'. Expected one of: {', '.join(ALL_ROUTINES)}.")

        if self.routine in {"local-subgame", "update-equiv"}:
            ue_cfg = DoudizhuInferenceEngineConfig.UpdateEquivalent(
                enabled = True,
                routine = self.routine,
                rollout_budget = self.search_budget,
                search_floor = self.search_floor if self.routine == "local-subgame" else None,
                search_beta = self.search_beta,
                seed = self.seed,
            )
            cfg = DoudizhuInferenceEngineConfig(
                belief_temp = self.belief_temp,
                search_temp = self.search_temp,
                action_temp = self.action_temp,
                update_equivalent = ue_cfg,
            )
            engine = DoudizhuInferenceEngine(cfg = cfg, game = game)
            engine.bind_marvel_model(checkpoint = str(policy_checkpoint), device = device)
            if self.routine == "local-subgame":
                engine.bind_marvel_critic(checkpoint = str(policy_checkpoint), device = device)
            engine.bind_yomi_model(checkpoint = str(belief_checkpoint), device = device)
            self._legacy_engine = engine
            return

        # Shared models for EXP011 routes + critic-1step (supports Dual-Role Landlord/Peasant routing)
        ll_ckpt = Path(landlord_checkpoint).resolve() if landlord_checkpoint is not None else Path(policy_checkpoint).resolve()
        pe_ckpt = Path(peasant_checkpoint).resolve() if peasant_checkpoint is not None else Path(policy_checkpoint).resolve()
        pc_ctrl = PolicyControlConfig(force_one_move_win = True) if self.force_one_move_win else None
        if ll_ckpt != pe_ckpt:
            self._policy_model = DualRoleMarvelModel(
                landlord_checkpoint = str(ll_ckpt),
                peasant_checkpoint = str(pe_ckpt),
                device = device,
                amp_dtype = self.search_amp_dtype,
                policy_controls = pc_ctrl,
            )
        else:
            self._policy_model = MarvelModel(
                checkpoint = str(ll_ckpt),
                device = device,
                amp_dtype = self.search_amp_dtype,
                policy_controls = pc_ctrl,
            )
        self._belief_model = YomiBeliefModel.load_from_checkpoint(
            checkpoint = str(belief_checkpoint),
            device = device,
            game = game,
            amp_dtype = self.search_amp_dtype,
        )
        self._query_svc = PendingPolicyQueryService(
            game = game,
            policy_model = self._policy_model,
        )

        needs_critic = (
            self.routine in {"critic-1step", "critic-lookahead"}
            or (self.routine == "rollout-crn" and self.rollout_horizon is not None)
            or (self.routine == "endgame-exact" and self.endgame_use_critic_fallback)
            or (self.routine == "hybrid" and (
                self.hybrid_midgame_routine == "critic-lookahead"
                or (self.hybrid_midgame_routine == "rollout-crn" and self.rollout_horizon is not None)
                or self.endgame_use_critic_fallback
            ))
        )
        if needs_critic:
            self._critic_model = CheckpointManager.load_model_from_checkpoint(
                policy_checkpoint,
                model_cls = CentralCritic,
                device = device,
                model_kwargs = {"output_mode": "qvalue"},
                eval_mode = True,
                freeze_parameters = True,
            )
            self._critic_estimator = CriticActionValueEstimator(
                game = game,
                belief_model = self._belief_model,
                critic_model = self._critic_model,
                device = device,
                belief_temp = self.belief_temp,
                belief_sample_count = self.search_budget,
                amp_dtype = self.search_amp_dtype,
            )

        mid_kind = self.hybrid_midgame_routine if self.routine == "hybrid" else self.routine

        if mid_kind == "rollout-crn":
            self._rollout_crn_estimator = RolloutActionValueEstimator(
                game = game,
                policy_model = self._policy_model,
                belief_model = self._belief_model,
                belief_temp = self.belief_temp,
                rollout_temp = self.search_temp,
                rollout_budget = max(1, self.search_budget * max(1, self.max_actions)),
                particles_per_action = self.search_budget,
                max_actions = self.max_actions,
                top_p = self.top_p,
                win_reward_weight = self.win_reward_weight,
                rollout_horizon = self.rollout_horizon,
                critic_model = self._critic_model if self.rollout_horizon is not None else None,
            )
        elif mid_kind == "critic-lookahead":
            assert self._critic_model is not None and self._critic_estimator is not None
            self._lookahead_engine = SymmetricCriticLookaheadEngine(
                game = game,
                policy_model = self._policy_model,
                belief_model = self._belief_model,
                critic_model = self._critic_model,
                device = device,
                policy_query_service = self._query_svc,
                critic_estimator = self._critic_estimator,
                num_particles = self.search_budget,
                max_actions = self.max_actions,
                top_p = self.top_p,
                lookahead_depth = self.lookahead_depth,
                search_beta = self.search_beta,
                belief_temp = self.belief_temp,
                child_policy_temp = self.child_policy_temp,
                action_temp = self.action_temp,
                win_reward_weight = self.win_reward_weight,
                greedy_q = self.greedy_q,
                seed = self.seed,
            )

        if self.routine in {"endgame-exact", "hybrid"}:
            self._endgame_engine = EndgameExactSearchEngine(
                game = game,
                policy_model = self._policy_model,
                belief_model = self._belief_model,
                critic_model = self._critic_model if self.endgame_use_critic_fallback else None,
                device = device,
                policy_query_service = self._query_svc,
                critic_estimator = self._critic_estimator if self.endgame_use_critic_fallback else None,
                num_particles = self.endgame_budget,
                belief_temp = self.belief_temp,
                win_reward_weight = self.win_reward_weight,
                aggregation = self.endgame_aggregation,
                search_beta = self.endgame_beta,
                action_temp = self.action_temp,
                max_nodes = self.endgame_max_nodes,
                num_threads = self.endgame_threads,
                endgame_total_cards = self.endgame_cards_thresh,
                endgame_min_player_cards = self.endgame_min_player_cards,
                seed = self.seed,
            )
            if self.landlord_endgame_beta is not None and abs(self.landlord_endgame_beta - self.endgame_beta) > 1e-9:
                self._landlord_endgame_engine = EndgameExactSearchEngine(
                    game = game,
                    policy_model = self._policy_model,
                    belief_model = self._belief_model,
                    critic_model = self._critic_model if self.endgame_use_critic_fallback else None,
                    device = device,
                    policy_query_service = self._query_svc,
                    critic_estimator = self._critic_estimator if self.endgame_use_critic_fallback else None,
                    num_particles = self.endgame_budget,
                    belief_temp = self.belief_temp,
                    win_reward_weight = self.win_reward_weight,
                    aggregation = self.endgame_aggregation,
                    search_beta = self.landlord_endgame_beta,
                    action_temp = self.action_temp,
                    max_nodes = self.endgame_max_nodes,
                    num_threads = self.endgame_threads,
                    endgame_total_cards = (
                        self.landlord_endgame_cards_thresh
                        if self.landlord_endgame_cards_thresh is not None
                        else self.endgame_cards_thresh
                    ),
                    endgame_min_player_cards = self.endgame_min_player_cards,
                    seed = self.seed,
                )

    def _item_seed(self, infoset_str: str, pending_action: str) -> int:
        return int((int(self.seed) ^ int(crc32(f"{infoset_str}|{pending_action}".encode("utf-8")) & 0xFFFFFFFF)) & 0x7FFFFFFF)

    def _rollout_q_posterior(
        self,
        pending_eval: PendingPolicyEval,
        q_map: dict[str, float],
        *,
        root_player_id: int | None = None,
    ) -> tuple[str, dict[str, float], tuple[str, ...]]:
        all_actions = [str(a).strip() for a in pending_eval.action_strs]
        priors = softmax_policy_probs(pending_eval.logits, temperature = 1.0).detach().cpu().numpy()
        priors = np.asarray(priors, dtype = np.float64)
        priors = priors / max(float(priors.sum()), 1e-12)
        q_arr = np.asarray([float(q_map[a]) for a in all_actions], dtype = np.float64)
        eff_beta = (
            self.landlord_search_beta
            if (root_player_id == 0 and self.landlord_search_beta is not None)
            else self.search_beta
        )
        q_centered = q_arr - float(np.max(q_arr))
        logits = np.log(np.clip(priors, 1e-30, 1.0)) + max(float(eff_beta), 1e-6) * q_centered
        l_shift = logits - float(np.max(logits))
        probs = np.exp(l_shift)
        probs = probs / max(float(probs.sum()), 1e-12)
        if self.greedy_q:
            scores = q_arr + 1e-6 * priors
            best_act = str(all_actions[int(np.argmax(scores))])
        else:
            best_act = str(all_actions[int(np.argmax(logits))])
        action_probs = {a: float(p) for a, p in zip(all_actions, probs, strict = False)}
        return best_act, action_probs, tuple(all_actions)

    def _select_from_rollout_q(
        self,
        pending_eval: PendingPolicyEval,
        q_map: dict[str, float],
        *,
        root_player_id: int | None = None,
    ) -> str:
        best_act, _, _ = self._rollout_q_posterior(pending_eval, q_map, root_player_id = root_player_id)
        return best_act

    def choose_action_str(self, infoset_str: str, pending_action: str = "", *, search_kind: str | None = None) -> str:
        info = self.choose_actions_batch(
            infoset_strs = [infoset_str],
            pending_actions = [pending_action],
            search_kinds = [search_kind or ("endgame" if self.routine == "endgame-exact" else "midgame")],
            force_single_batch = True,
        )[0]
        return info.action_str

    def choose_actions_batch(
        self,
        *,
        infoset_strs: Sequence[str],
        pending_actions: Sequence[str],
        search_kinds: Sequence[str],
        force_single_batch: bool = False,
    ) -> list[_ActionChoiceInfo]:
        n = len(infoset_strs)
        if n == 0:
            return []

        if self._legacy_engine is not None:
            out_legacy: list[_ActionChoiceInfo] = []
            for inf_s, pend_s, kind in zip(infoset_strs, pending_actions, search_kinds, strict = False):
                t0 = time.perf_counter()
                batch = self._legacy_engine.infer_batch([str(inf_s)], pending_actions = [str(pend_s)])
                dt_ms = (time.perf_counter() - t0) * 1000.0
                action_strs = batch.action_strs_batch[0]
                probs = batch.probs[0, : len(action_strs)].float()
                best_idx = int(probs.argmax().item())
                out_legacy.append(_ActionChoiceInfo(
                    action_str = str(action_strs[best_idx]),
                    action_values = {},
                    search_kind = kind,
                    call_ms = dt_ms,
                ))
            return out_legacy

        if self.routine == "critic-1step":
            assert self._critic_estimator is not None
            assert self._policy_model is not None
            assert self._query_svc is not None
            out_c1: list[_ActionChoiceInfo] = []
            for inf_s, pend_s, kind in zip(infoset_strs, pending_actions, search_kinds, strict = False):
                t0 = time.perf_counter()
                seed = self._item_seed(str(inf_s), str(pend_s))
                search_engine = UpdateEquivalentSearchEngine(
                    game = self.game,
                    policy_model = self._policy_model,
                    action_value_estimator = self._critic_estimator,
                    policy_query_service = self._query_svc,
                    search_beta = self.search_beta,
                    seed = seed,
                    action_temp = self.action_temp,
                )
                res = search_engine.compute_policy_action_prob(
                    infoset_str = str(inf_s),
                    pending_action = str(pend_s),
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                best_idx = int(res.probs.float().argmax().item())
                out_c1.append(_ActionChoiceInfo(
                    action_str = str(res.action_strs[best_idx]),
                    action_values = {},
                    search_kind = kind,
                    call_ms = dt_ms,
                ))
            return out_c1

        assert self._query_svc is not None and self._belief_model is not None

        # Step 1: Batched prior evaluation for all N active infosets
        t_batch_start = time.perf_counter()
        t_prior0 = t_batch_start
        pending_evals_and_pids = self._query_svc.evaluate_pending_policies_batch(
            infoset_strs = infoset_strs,
            pending_actions = pending_actions,
        )
        prior_ms_each = ((time.perf_counter() - t_prior0) * 1000.0) / float(n)

        def _fallback_prior_choice(idx_i: int, elapsed_ms: float) -> _ActionChoiceInfo:
            peval_i = pending_evals_and_pids[idx_i][0]
            best_i = int(peval_i.logits.float().argmax().item())
            return _ActionChoiceInfo(
                action_str = str(peval_i.action_strs[best_i]),
                action_values = {},
                search_kind = str(search_kinds[idx_i]),
                call_ms = elapsed_ms,
                endgame_used_fallback = (str(search_kinds[idx_i]) == "endgame"),
            )

        def _wall_expired() -> bool:
            return self.max_wall_ms > 0.0 and ((time.perf_counter() - t_batch_start) * 1000.0) >= self.max_wall_ms

        # Short-circuit direct 1-ply one-move-win infosets when force_one_move_win=True
        results: list[_ActionChoiceInfo | None] = [None] * n
        active_indices = list(range(n))
        if self.force_one_move_win:
            remaining_indices: list[int] = []
            for idx in active_indices:
                peval, root_pid = pending_evals_and_pids[idx]
                if len(peval.action_strs) <= 1:
                    results[idx] = _ActionChoiceInfo(
                        action_str = str(peval.action_strs[0]),
                        action_values = {},
                        search_kind = str(search_kinds[idx]),
                        call_ms = prior_ms_each,
                    )
                    continue
                probs_row = torch.softmax(peval.logits.float(), dim = -1)
                if float(probs_row.max().item()) >= 0.99999:
                    rem_cards = count_remaining_cards_from_history_or_infoset(str(infoset_strs[idx]))[int(root_pid)]
                    cards = self._action_analyzer.commit_cards_played(
                        peval.action_token_rows[None, :, :],
                        np.asarray(peval.is_commit, dtype = np.int64)[None, :],
                    )[0]
                    win_pos = np.flatnonzero((cards > 0) & (cards == int(rem_cards)))
                    if win_pos.size > 0:
                        best_w = int(win_pos[int(torch.argmax(probs_row[win_pos]).item())])
                        results[idx] = _ActionChoiceInfo(
                            action_str = str(peval.action_strs[best_w]),
                            action_values = {},
                            search_kind = str(search_kinds[idx]),
                            call_ms = prior_ms_each,
                        )
                        continue
                remaining_indices.append(idx)
            active_indices = remaining_indices
            if not active_indices:
                return [r for r in results if r is not None]

        # Anytime wall-clock guard before expensive Yomi belief sampling
        if _wall_expired():
            dt_now = (time.perf_counter() - t_batch_start) * 1000.0
            for idx in active_indices:
                results[idx] = _fallback_prior_choice(idx, dt_now / max(1, len(active_indices)))
            return [r for r in results if r is not None]

        # Step 2: Batched Yomi 2.0 belief sampling grouped by particle count
        belief_histories_by_idx: list[list[str]] = [[] for _ in range(n)]
        yomi_ms_by_idx = [0.0] * n

        groups: dict[int, list[int]] = {}
        for idx in active_indices:
            kind = search_kinds[idx]
            num_p = self.endgame_budget if kind == "endgame" else self.search_budget
            groups.setdefault(int(num_p), []).append(idx)

        for num_p, grp_indices in groups.items():
            chunk_infs = 1 if force_single_batch else max(1, self.yomi_batch_max_particles // max(1, num_p))
            for start in range(0, len(grp_indices), chunk_infs):
                sub_indices = grp_indices[start : start + chunk_infs]
                sub_infs = [str(infoset_strs[i]) for i in sub_indices]
                chunk_seed = self._item_seed(sub_infs[0], f"yomi_chunk_{start}_{num_p}")
                t_y0 = time.perf_counter()
                sampled_rows = self._belief_model.sample_determinized_histories(
                    infoset_strs = sub_infs,
                    num_samples = int(num_p),
                    temperature = self.belief_temp,
                    seed = chunk_seed,
                )
                y_ms_each = ((time.perf_counter() - t_y0) * 1000.0) / float(len(sub_indices))
                for loc_i, orig_i in enumerate(sub_indices):
                    belief_histories_by_idx[orig_i] = [str(s.history_str) for s in sampled_rows[loc_i]]
                    yomi_ms_by_idx[orig_i] = y_ms_each

        # Optional Step 2b: Bayesian history-likelihood particle reweighting (zero training)
        particle_weights_by_idx: list[np.ndarray | None] = [None] * n
        if self.particle_likelihood_temp > 0.0 and self.particle_likelihood_steps > 0 and active_indices:
            assert self._policy_model is not None
            rw_list = reweight_particles_batch(
                game = self.game,
                policy_model = self._policy_model,
                belief_histories_batch = [belief_histories_by_idx[i] for i in active_indices],
                root_player_ids = [pending_evals_and_pids[i][1] for i in active_indices],
                likelihood_temp = self.particle_likelihood_temp,
                max_history_steps = self.particle_likelihood_steps,
            )
            for idx, w_arr in zip(active_indices, rw_list):
                particle_weights_by_idx[idx] = w_arr

        # Step 3: Route-specific search execution — cross-infoset batched for Route 3 (endgame) & Route 2 (lookahead)
        eg_indices: list[int] = []
        la_indices: list[int] = []
        ro_indices: list[int] = []

        use_lookahead = self._lookahead_engine is not None and (
            self.routine == "critic-lookahead"
            or (self.routine == "hybrid" and self.hybrid_midgame_routine == "critic-lookahead")
        )
        for idx in active_indices:
            kind = search_kinds[idx]
            if kind == "endgame":
                eg_indices.append(idx)
            elif use_lookahead:
                la_indices.append(idx)
            elif self._rollout_crn_estimator is not None:
                ro_indices.append(idx)
            else:
                raise RuntimeError(f"No search engine configured for routine={self.routine!r}, kind={kind!r}.")

        if eg_indices:
            assert self._endgame_engine is not None
            if _wall_expired():
                dt_now = (time.perf_counter() - t_batch_start) * 1000.0
                for idx in eg_indices:
                    results[idx] = _fallback_prior_choice(idx, dt_now / max(1, len(eg_indices)))
                eg_indices = []
        if eg_indices:
            assert self._endgame_engine is not None
            t_eg0 = time.perf_counter()
            if force_single_batch or len(eg_indices) == 1:
                eg_res_list = [
                    (
                        self._landlord_endgame_engine
                        if (self._landlord_endgame_engine is not None and int(pending_evals_and_pids[i][1]) == 0)
                        else self._endgame_engine
                    ).solve_with_particles(
                        infoset_str = str(infoset_strs[i]),
                        pending_action = str(pending_actions[i]),
                        pending_eval = pending_evals_and_pids[i][0],
                        root_player_id = pending_evals_and_pids[i][1],
                        belief_histories = belief_histories_by_idx[i],
                        seed = self._item_seed(str(infoset_strs[i]), str(pending_actions[i])),
                        particle_weights = particle_weights_by_idx[i],
                    )
                    for i in eg_indices
                ]
            else:
                if self._landlord_endgame_engine is not None:
                    eg_res_map: dict[int, Any] = {}
                    ll_eg = [i for i in eg_indices if int(pending_evals_and_pids[i][1]) == 0]
                    pe_eg = [i for i in eg_indices if int(pending_evals_and_pids[i][1]) != 0]
                    for sub_eng, sub_idx in ((self._landlord_endgame_engine, ll_eg), (self._endgame_engine, pe_eg)):
                        if not sub_idx:
                            continue
                        sub_res = sub_eng.solve_batch_with_particles(
                            infoset_strs = [str(infoset_strs[i]) for i in sub_idx],
                            pending_actions = [str(pending_actions[i]) for i in sub_idx],
                            pending_evals = [pending_evals_and_pids[i][0] for i in sub_idx],
                            root_player_ids = [pending_evals_and_pids[i][1] for i in sub_idx],
                            belief_histories_batch = [belief_histories_by_idx[i] for i in sub_idx],
                            seeds = [self._item_seed(str(infoset_strs[i]), str(pending_actions[i])) for i in sub_idx],
                            particle_weights_batch = [particle_weights_by_idx[i] for i in sub_idx],
                        )
                        for idx_i, r_i in zip(sub_idx, sub_res, strict = False):
                            eg_res_map[idx_i] = r_i
                    eg_res_list = [eg_res_map[i] for i in eg_indices]
                else:
                    eg_res_list = self._endgame_engine.solve_batch_with_particles(
                        infoset_strs = [str(infoset_strs[i]) for i in eg_indices],
                        pending_actions = [str(pending_actions[i]) for i in eg_indices],
                        pending_evals = [pending_evals_and_pids[i][0] for i in eg_indices],
                        root_player_ids = [pending_evals_and_pids[i][1] for i in eg_indices],
                        belief_histories_batch = [belief_histories_by_idx[i] for i in eg_indices],
                        seeds = [self._item_seed(str(infoset_strs[i]), str(pending_actions[i])) for i in eg_indices],
                        particle_weights_batch = [particle_weights_by_idx[i] for i in eg_indices],
                    )
            eg_ms_each = ((time.perf_counter() - t_eg0) * 1000.0) / float(len(eg_indices))
            for orig_i, eg_res in zip(eg_indices, eg_res_list, strict = False):
                probs_np = eg_res.policy_prob.probs.detach().float().cpu().numpy()
                prob_strs = tuple(str(s).strip() for s in eg_res.policy_prob.action_strs)
                legal_strs = tuple(str(s).strip() for s in pending_evals_and_pids[orig_i][0].action_strs)
                best_idx = int(np.argmax(probs_np))
                results[orig_i] = _ActionChoiceInfo(
                    action_str = prob_strs[best_idx],
                    action_values = eg_res.action_values,
                    search_kind = "endgame",
                    call_ms = prior_ms_each + yomi_ms_by_idx[orig_i] + eg_ms_each,
                    endgame_solved_frac = eg_res.solved_weight_fraction,
                    endgame_used_fallback = eg_res.used_fallback,
                    action_probs = {a: float(p) for a, p in zip(prob_strs, probs_np, strict = False)},
                    action_strs = legal_strs,
                )

        if la_indices:
            assert self._lookahead_engine is not None
            t_la0 = time.perf_counter()
            if force_single_batch or len(la_indices) == 1:
                la_res_list = [
                    self._lookahead_engine.search_with_particles(
                        infoset_str = str(infoset_strs[i]),
                        pending_action = str(pending_actions[i]),
                        pending_eval = pending_evals_and_pids[i][0],
                        root_player_id = pending_evals_and_pids[i][1],
                        belief_histories = belief_histories_by_idx[i],
                        seed = self._item_seed(str(infoset_strs[i]), str(pending_actions[i])),
                        particle_weights = particle_weights_by_idx[i],
                    )
                    for i in la_indices
                ]
            else:
                la_res_list = self._lookahead_engine.search_batch_with_particles(
                    infoset_strs = [str(infoset_strs[i]) for i in la_indices],
                    pending_actions = [str(pending_actions[i]) for i in la_indices],
                    pending_evals = [pending_evals_and_pids[i][0] for i in la_indices],
                    root_player_ids = [pending_evals_and_pids[i][1] for i in la_indices],
                    belief_histories_batch = [belief_histories_by_idx[i] for i in la_indices],
                    seeds = [self._item_seed(str(infoset_strs[i]), str(pending_actions[i])) for i in la_indices],
                    particle_weights_batch = [particle_weights_by_idx[i] for i in la_indices],
                )
            la_ms_each = ((time.perf_counter() - t_la0) * 1000.0) / float(len(la_indices))
            for orig_i, la_res in zip(la_indices, la_res_list, strict = False):
                probs_np = la_res.policy_prob.probs.detach().float().cpu().numpy()
                prob_strs = tuple(str(s).strip() for s in la_res.policy_prob.action_strs)
                legal_strs = tuple(str(s).strip() for s in pending_evals_and_pids[orig_i][0].action_strs)
                best_idx = int(np.argmax(probs_np))
                results[orig_i] = _ActionChoiceInfo(
                    action_str = prob_strs[best_idx],
                    action_values = la_res.action_qvalues,
                    search_kind = "midgame",
                    call_ms = prior_ms_each + yomi_ms_by_idx[orig_i] + la_ms_each,
                    action_probs = {a: float(p) for a, p in zip(prob_strs, probs_np, strict = False)},
                    action_strs = legal_strs,
                )

        if ro_indices:
            assert self._rollout_crn_estimator is not None
            if _wall_expired():
                dt_now = (time.perf_counter() - t_batch_start) * 1000.0
                for idx in ro_indices:
                    results[idx] = _fallback_prior_choice(idx, dt_now / max(1, len(ro_indices)))
                ro_indices = []
        if ro_indices:
            assert self._rollout_crn_estimator is not None
            t_ro0 = time.perf_counter()
            if force_single_batch or len(ro_indices) == 1:
                q_maps = [
                    self._rollout_crn_estimator.estimate_action_qvalues(
                        infoset_str = str(infoset_strs[idx]),
                        root_player_id = pending_evals_and_pids[idx][1],
                        pending_action = str(pending_actions[idx]),
                        pending_eval = pending_evals_and_pids[idx][0],
                        seed = self._item_seed(str(infoset_strs[idx]), str(pending_actions[idx])),
                        belief_samples = belief_histories_by_idx[idx],
                    )
                    for idx in ro_indices
                ]
            else:
                q_maps = self._rollout_crn_estimator.estimate_action_qvalues_batch(
                    infoset_strs = [str(infoset_strs[idx]) for idx in ro_indices],
                    root_player_ids = [pending_evals_and_pids[idx][1] for idx in ro_indices],
                    pending_actions = [str(pending_actions[idx]) for idx in ro_indices],
                    pending_evals = [pending_evals_and_pids[idx][0] for idx in ro_indices],
                    seeds = [self._item_seed(str(infoset_strs[idx]), str(pending_actions[idx])) for idx in ro_indices],
                    belief_samples_batch = [belief_histories_by_idx[idx] for idx in ro_indices],
                )
            ro_ms_each = ((time.perf_counter() - t_ro0) * 1000.0) / float(len(ro_indices))
            for idx, q_map in zip(ro_indices, q_maps, strict = False):
                pending_eval, rpid = pending_evals_and_pids[idx]
                best_act, action_probs, legal_strs = self._rollout_q_posterior(
                    pending_eval,
                    q_map,
                    root_player_id = int(rpid),
                )
                results[idx] = _ActionChoiceInfo(
                    action_str = best_act,
                    action_values = q_map,
                    search_kind = "midgame",
                    call_ms = prior_ms_each + yomi_ms_by_idx[idx] + ro_ms_each,
                    action_probs = action_probs,
                    action_strs = legal_strs,
                )

        return [r for r in results if r is not None]


def _play_paired_pass(
    *,
    game: Any,
    search_base_policy: MarvelCheckpointPolicy,
    opponent_policy: MarvelCheckpointPolicy,
    searcher: SingleProcessKagamiSearcher,
    search_is_landlord: bool,
    num_deals: int,
    batch_size: int,
    seed: int,
    min_top1_uncertainty: float = 0.0,
    trigger_top1_thresh: float = 1.0,
    trigger_margin_thresh: float = 1.0,
    endgame_cards_thresh: int = 20,
    landlord_endgame_cards_thresh: int | None = None,
    endgame_min_player_cards: int = 0,
    endgame_trigger_top1_thresh: float = 1.0,
    dump_divergences: int = 0,
    measure_single_latency: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(int(seed) + 99173)
    wins = np.zeros(num_deals, dtype = np.float64)
    scores = np.zeros(num_deals, dtype = np.float64)
    bombs = np.zeros(num_deals, dtype = np.float64)

    eff_batch = min(int(batch_size), int(num_deals))
    same_policy = opponent_policy is search_base_policy
    search_base_policy.prepare(batch_size = eff_batch, game = game)
    if not same_policy:
        opponent_policy.prepare(batch_size = eff_batch, game = game)

    total_decision_moves = 0
    search_calls = 0
    midgame_search_calls = 0
    endgame_search_calls = 0
    skipped_forced = 0
    skipped_confident = 0
    skipped_phase = 0
    call_ms_samples: list[float] = []
    single_ms_samples: list[float] = []
    endgame_solved_fracs: list[float] = []
    endgame_fallbacks = 0
    divergences: list[dict[str, Any]] = []

    routine = searcher.routine
    eff_top1_thresh = float(trigger_top1_thresh)
    if float(min_top1_uncertainty) > 0.0:
        eff_top1_thresh = min(eff_top1_thresh, 1.0 - float(min_top1_uncertainty))
    pass_t0 = time.perf_counter()
    last_print_t = pass_t0

    try:
        envs = game.EnvBatch(eff_batch)
        deal_offset = 0
        chunk_idx = 0
        while deal_offset < num_deals:
            chunk_count = min(eff_batch, num_deals - deal_offset)
            chunk_seed = int(seed) + chunk_idx * 100003
            chunk_idx += 1

            sb = envs.reset(chunk_seed)
            parsed = EnvStepBatch.from_env_step(sb, _CpuDeviceCfg())
            history_strs = envs.advance_history_strs([""] * eff_batch)
            pending_actions = [""] * eff_batch
            search_base_policy.reset_envs(np.ones(eff_batch, dtype = bool))
            if not same_policy:
                opponent_policy.reset_envs(np.ones(eff_batch, dtype = bool))

            completed = np.zeros(eff_batch, dtype = bool)
            if chunk_count < eff_batch:
                completed[chunk_count:] = True

            while not bool(completed.all()):
                player_ids = parsed["player_ids"].numpy()
                weights = parsed["avail_weights"].numpy()
                avail_tokens = parsed["avail_tokens"].numpy()
                avail_is_commit = np.asarray(sb.available_actions.is_commit, dtype = bool)

                # Always step base policies to keep KV caches synchronized on every env step.
                base_actions = search_base_policy.act_step(parsed_step = parsed, rng = rng)
                top1_probs = (
                    search_base_policy.last_top1_probs
                    if search_base_policy.last_top1_probs is not None
                    else np.zeros(eff_batch, dtype = np.float64)
                )
                top1_margins = (
                    search_base_policy.last_top1_margin
                    if search_base_policy.last_top1_margin is not None
                    else np.zeros(eff_batch, dtype = np.float64)
                )
                if same_policy:
                    chosen = base_actions.copy()
                else:
                    opp_actions = opponent_policy.act_step(parsed_step = parsed, rng = rng)
                    chosen = opp_actions.copy()
                    for i in range(eff_batch):
                        pid = int(player_ids[i])
                        if pid >= 0:
                            is_search_turn = (pid == 0) if search_is_landlord else (pid > 0)
                            if is_search_turn:
                                chosen[i] = base_actions[i]

                # Gate which active search-side envs trigger midgame vs endgame search.
                need_search_indices: list[int] = []
                need_search_kinds: list[str] = []
                need_tot_rem: list[int] = []

                for i in range(chunk_count):
                    if completed[i]:
                        continue
                    pid = int(player_ids[i])
                    if pid < 0:
                        continue
                    is_search_turn = (pid == 0) if search_is_landlord else (pid > 0)
                    if not is_search_turn:
                        continue

                    total_decision_moves += 1
                    legal = np.flatnonzero(weights[i] > 0)
                    if legal.size <= 1:
                        skipped_forced += 1
                        continue

                    rem_l, rem_p1, rem_p2 = count_remaining_cards_from_history_or_infoset(history_strs[i])
                    tot_rem = rem_l + rem_p1 + rem_p2
                    min_rem = min(rem_l, rem_p1, rem_p2)
                    t1_prob = float(top1_probs[i])
                    t1_margin = float(top1_margins[i])

                    trig_kind, trig_reason = decide_search_trigger(
                        routine = routine,
                        player_id = pid,
                        tot_rem = tot_rem,
                        min_rem = min_rem,
                        top1_prob = t1_prob,
                        top1_margin = t1_margin,
                        trigger_top1_thresh = eff_top1_thresh,
                        trigger_margin_thresh = float(trigger_margin_thresh),
                        endgame_cards_thresh = endgame_cards_thresh,
                        landlord_endgame_cards_thresh = landlord_endgame_cards_thresh,
                        endgame_min_player_cards = endgame_min_player_cards,
                        endgame_trigger_top1_thresh = endgame_trigger_top1_thresh,
                    )
                    if trig_kind is None:
                        if trig_reason == "phase":
                            skipped_phase += 1
                        else:
                            skipped_confident += 1
                        continue
                    need_search_indices.append(i)
                    need_search_kinds.append(trig_kind)
                    need_tot_rem.append(tot_rem)

                if need_search_indices:
                    active_histories = [history_strs[i] for i in need_search_indices]
                    active_infosets = [str(x) for x in game.infoset_str_from_history_strs(active_histories)]
                    active_pendings = [pending_actions[i] for i in need_search_indices]

                    # Optionally measure true unbatched single-decision latency for the first N search calls
                    if len(single_ms_samples) < int(measure_single_latency):
                        choice_infos: list[_ActionChoiceInfo] = []
                        for pos_i in range(len(need_search_indices)):
                            if len(single_ms_samples) < int(measure_single_latency):
                                t_one = time.perf_counter()
                                one_info = searcher.choose_actions_batch(
                                    infoset_strs = [active_infosets[pos_i]],
                                    pending_actions = [active_pendings[pos_i]],
                                    search_kinds = [need_search_kinds[pos_i]],
                                    force_single_batch = True,
                                )[0]
                                single_ms_samples.append((time.perf_counter() - t_one) * 1000.0)
                                choice_infos.append(one_info)
                            else:
                                rest = searcher.choose_actions_batch(
                                    infoset_strs = active_infosets[pos_i:],
                                    pending_actions = active_pendings[pos_i:],
                                    search_kinds = need_search_kinds[pos_i:],
                                    force_single_batch = False,
                                )
                                choice_infos.extend(rest)
                                break
                    else:
                        choice_infos = searcher.choose_actions_batch(
                            infoset_strs = active_infosets,
                            pending_actions = active_pendings,
                            search_kinds = need_search_kinds,
                            force_single_batch = False,
                        )

                    for idx_pos, (env_i, info) in enumerate(zip(need_search_indices, choice_infos, strict = False)):
                        legal = np.flatnonzero(weights[env_i] > 0)
                        infoset_i = active_infosets[idx_pos]
                        parsed_info = game.parse_infoset_str(infoset_i, pending_actions[env_i])
                        act_strs_all = [str(s).strip() for s in parsed_info.last_available_action_strs]
                        w_info = np.asarray(parsed_info.last_available_actions.weights, dtype = np.float64)
                        valid_info = np.flatnonzero(w_info > 0.0)
                        act_strs = [act_strs_all[int(k)] for k in valid_info]

                        call_ms_samples.append(float(info.call_ms))
                        search_calls += 1
                        if info.search_kind == "endgame":
                            endgame_search_calls += 1
                            if info.endgame_solved_frac is not None:
                                endgame_solved_fracs.append(float(info.endgame_solved_frac))
                            if info.endgame_used_fallback:
                                endgame_fallbacks += 1
                        else:
                            midgame_search_calls += 1

                        try:
                            pos = act_strs.index(info.action_str.strip())
                            new_slot = int(legal[pos]) if len(act_strs) == int(legal.size) else int(pos)
                        except ValueError as exc:
                            raise RuntimeError(
                                f"Kagami returned action {info.action_str!r} not in legal actions {act_strs} "
                                f"(pending={pending_actions[env_i]!r})."
                            ) from exc

                        if dump_divergences > 0 and len(divergences) < dump_divergences and new_slot != int(chosen[env_i]):
                            base_pos_arr = np.nonzero(legal == int(chosen[env_i]))[0]
                            base_act_str = act_strs[int(base_pos_arr[0])] if base_pos_arr.size > 0 and int(base_pos_arr[0]) < len(act_strs) else "?"
                            top_vals = sorted(info.action_values.items(), key = lambda kv: -kv[1])[:6]
                            divergences.append({
                                "deal_idx": int(deal_offset + env_i),
                                "role": "landlord" if search_is_landlord else f"peasant_{int(player_ids[env_i])}",
                                "search_kind": info.search_kind,
                                "tot_rem_cards": int(need_tot_rem[idx_pos]),
                                "base_top1_prob": round(float(top1_probs[env_i]), 4),
                                "base_action": base_act_str,
                                "search_action": info.action_str,
                                "pending_action": pending_actions[env_i],
                                "top_action_values": [[k, round(float(v), 4)] for k, v in top_vals],
                                "infoset_str": infoset_i,
                            })

                        chosen[env_i] = new_slot

                # Override chance steps cleanly (sample proportional to avail_weights).
                for i in range(eff_batch):
                    if int(player_ids[i]) < 0:
                        w = np.maximum(weights[i].astype(np.float64), 0.0)
                        s = float(w.sum())
                        if s > 0.0:
                            chosen[i] = int(rng.choice(len(w), p = w / s))
                        else:
                            chosen[i] = 0

                # Track pending_actions for multi-step (non-commit) moves such as 'AAA?'.
                non_commit_indices: list[int] = []
                for i in range(chunk_count):
                    if completed[i] or int(player_ids[i]) < 0 or bool(avail_is_commit[i, chosen[i]]):
                        pending_actions[i] = ""
                    else:
                        non_commit_indices.append(i)
                if non_commit_indices:
                    nc_infosets = list(
                        game.infoset_str_from_history_strs([history_strs[i] for i in non_commit_indices])
                    )
                    for idx_pos, env_i in enumerate(non_commit_indices):
                        legal = np.flatnonzero(weights[env_i] > 0)
                        parsed_info = game.parse_infoset_str(str(nc_infosets[idx_pos]), pending_actions[env_i])
                        act_strs_all = [str(s).strip() for s in parsed_info.last_available_action_strs]
                        w_info = np.asarray(parsed_info.last_available_actions.weights, dtype = np.float64)
                        valid_info = np.flatnonzero(w_info > 0.0)
                        act_strs = [act_strs_all[int(k)] for k in valid_info]
                        if len(act_strs) == int(legal.size):
                            slot_pos = int(np.nonzero(legal == chosen[env_i])[0][0])
                            pending_actions[env_i] = act_strs[slot_pos]
                        else:
                            pending_actions[env_i] = act_strs[int(chosen[env_i])]

                chosen_tokens = avail_tokens[np.arange(eff_batch), chosen]
                sb = envs.step(game.actions_from_np(chosen_tokens))
                parsed = EnvStepBatch.from_env_step(sb, _CpuDeviceCfg())
                next_histories = envs.advance_history_strs(history_strs)

                is_term = np.asarray(sb.is_terminal, dtype = bool)
                rewards = np.asarray(sb.rewards, dtype = np.float64)
                for i in range(eff_batch):
                    if is_term[i]:
                        if i < chunk_count and not completed[i]:
                            ll_score = float(rewards[i, 0])
                            wins[deal_offset + i] = 1.0 if ll_score > 0.0 else 0.0
                            scores[deal_offset + i] = ll_score
                            bombs[deal_offset + i] = float(count_bombs_from_history(next_histories[i]))
                            completed[i] = True
                        next_histories[i] = ""
                        pending_actions[i] = ""
                history_strs = next_histories
                if bool(is_term.any()):
                    search_base_policy.reset_envs(is_term)
                    if not same_policy:
                        opponent_policy.reset_envs(is_term)

            deal_offset += chunk_count
            now_t = time.perf_counter()
            if num_deals >= 32 and (deal_offset == num_deals or (now_t - last_print_t) >= 20.0):
                last_print_t = now_t
                role_lbl = "LL" if search_is_landlord else "PE"
                cur_wp = float(np.mean(wins[:deal_offset])) * 100.0 if search_is_landlord else float(np.mean(1.0 - wins[:deal_offset])) * 100.0
                cur_adp = float(np.mean(scores[:deal_offset])) if search_is_landlord else float(np.mean(-scores[:deal_offset]))
                print(
                    f"[EvalPass] {role_lbl} deals={deal_offset}/{num_deals} "
                    f"wp={cur_wp:.2f}% adp={cur_adp:+.4f} calls={search_calls} "
                    f"(mid={midgame_search_calls}, eg={endgame_search_calls}) "
                    f"elapsed={now_t - pass_t0:.1f}s",
                    flush = True,
                )
    finally:
        search_base_policy.close()
        if not same_policy:
            opponent_policy.close()

    stats: dict[str, Any] = {
        "total_decision_moves": int(total_decision_moves),
        "search_calls": int(search_calls),
        "midgame_search_calls": int(midgame_search_calls),
        "endgame_search_calls": int(endgame_search_calls),
        "skipped_forced": int(skipped_forced),
        "skipped_confident": int(skipped_confident),
        "skipped_phase": int(skipped_phase),
        "call_ms_samples": call_ms_samples,
        "single_ms_samples": single_ms_samples,
        "endgame_solved_fracs": endgame_solved_fracs,
        "endgame_fallbacks": int(endgame_fallbacks),
        "divergences": divergences,
    }
    return wins, scores, bombs, stats


def _eval_worker_chunk(kwargs: dict[str, Any]) -> dict[str, Any]:
    threads = max(1, int(kwargs.pop("worker_threads", 2)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    dev: torch.device | None = None
    try:
        game = resolve_nanopokerlib_game_module(kwargs["game_name"])
        dev = resolve_device(kwargs["device"], allow_fallback = True)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        pol_ckpt = Path(kwargs["policy_checkpoint"]).resolve()
        opp_ckpt_raw = kwargs.get("opponent_checkpoint")
        opp_ckpt = Path(opp_ckpt_raw).resolve() if opp_ckpt_raw is not None else pol_ckpt
        use_compile_arg = kwargs.get("use_compile")
        eff_compile = is_tpu_device(dev) if use_compile_arg is None else bool(use_compile_arg)

        w_force_omw = bool(kwargs.get("force_one_move_win", False))
        base_policy = MarvelCheckpointPolicy(
            name = f"marvel_direct({pol_ckpt.name})",
            checkpoint = pol_ckpt,
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = eff_compile,
            tpu_matmul_precision = "high",
            policy_controls = PolicyControlConfig(force_one_move_win = True) if w_force_omw else None,
        )
        if opp_ckpt == pol_ckpt and not w_force_omw:
            opp_policy = base_policy
        else:
            opp_policy = MarvelCheckpointPolicy(
                name = f"marvel_direct({opp_ckpt.name})",
                checkpoint = opp_ckpt,
                device = dev,
                action_temp = 0.0,
                amp_dtype = "none",
                use_compile = eff_compile,
                tpu_matmul_precision = "high",
            )
        searcher = SingleProcessKagamiSearcher(
            game = game,
            policy_checkpoint = pol_ckpt,
            belief_checkpoint = kwargs["belief_checkpoint"],
            device = dev,
            routine = kwargs["routine"],
            search_budget = kwargs["search_budget"],
            search_floor = kwargs["search_floor"],
            search_beta = kwargs["search_beta"],
            belief_temp = kwargs["belief_temp"],
            search_temp = kwargs["search_temp"],
            action_temp = 0.0,
            seed = kwargs["seed"],
            win_reward_weight = kwargs["win_reward_weight"],
            max_actions = kwargs["max_actions"],
            top_p = kwargs["top_p"],
            lookahead_depth = kwargs["lookahead_depth"],
            rollout_horizon = kwargs["rollout_horizon"],
            child_policy_temp = kwargs["child_policy_temp"],
            greedy_q = kwargs["greedy_q"],
            endgame_cards_thresh = kwargs["endgame_cards_thresh"],
            endgame_min_player_cards = kwargs["endgame_min_player_cards"],
            endgame_aggregation = kwargs["endgame_aggregation"],
            endgame_max_nodes = kwargs["endgame_max_nodes"],
            endgame_threads = kwargs["endgame_threads"],
            endgame_budget = kwargs["endgame_budget"],
            endgame_beta = kwargs["endgame_beta"],
            endgame_use_critic_fallback = kwargs["endgame_use_critic_fallback"],
            hybrid_midgame_routine = kwargs["hybrid_midgame_routine"],
            yomi_batch_max_particles = kwargs["yomi_batch_max_particles"],
            search_amp_dtype = kwargs.get("search_amp_dtype"),
            persona = kwargs.get("persona"),
            force_one_move_win = w_force_omw,
            landlord_search_beta = kwargs.get("landlord_search_beta"),
            landlord_endgame_cards_thresh = kwargs.get("landlord_endgame_cards_thresh"),
            landlord_endgame_beta = kwargs.get("landlord_endgame_beta"),
            max_wall_ms = float(kwargs.get("max_wall_ms", 0.0)),
        )
        ll_wins, ll_scores, ll_bombs, stats_a = _play_paired_pass(
            game = game,
            search_base_policy = base_policy,
            opponent_policy = opp_policy,
            searcher = searcher,
            search_is_landlord = True,
            num_deals = kwargs["num_deals"],
            batch_size = kwargs["batch_size"],
            seed = kwargs["seed"],
            min_top1_uncertainty = kwargs["min_top1_uncertainty"],
            trigger_top1_thresh = kwargs["trigger_top1_thresh"],
            trigger_margin_thresh = float(kwargs.get("trigger_margin_thresh", 1.0)),
            endgame_cards_thresh = kwargs["endgame_cards_thresh"],
            landlord_endgame_cards_thresh = kwargs.get("landlord_endgame_cards_thresh"),
            endgame_min_player_cards = kwargs["endgame_min_player_cards"],
            endgame_trigger_top1_thresh = kwargs["endgame_trigger_top1_thresh"],
            dump_divergences = kwargs["dump_divergences"],
            measure_single_latency = kwargs["measure_single_latency"],
        )
        opp_ll_wins, opp_ll_scores, pe_bombs, stats_b = _play_paired_pass(
            game = game,
            search_base_policy = base_policy,
            opponent_policy = opp_policy,
            searcher = searcher,
            search_is_landlord = False,
            num_deals = kwargs["num_deals"],
            batch_size = kwargs["batch_size"],
            seed = kwargs["seed"],
            min_top1_uncertainty = kwargs["min_top1_uncertainty"],
            trigger_top1_thresh = kwargs["trigger_top1_thresh"],
            trigger_margin_thresh = float(kwargs.get("trigger_margin_thresh", 1.0)),
            endgame_cards_thresh = kwargs["endgame_cards_thresh"],
            landlord_endgame_cards_thresh = kwargs.get("landlord_endgame_cards_thresh"),
            endgame_min_player_cards = kwargs["endgame_min_player_cards"],
            endgame_trigger_top1_thresh = kwargs["endgame_trigger_top1_thresh"],
            dump_divergences = max(0, int(kwargs["dump_divergences"]) - len(stats_a["divergences"])),
            measure_single_latency = 0,
        )
        assert torch.get_float32_matmul_precision() == "high"
        return {
            "ll_wins": ll_wins,
            "ll_scores": ll_scores,
            "ll_bombs": ll_bombs,
            "opp_ll_wins": opp_ll_wins,
            "opp_ll_scores": opp_ll_scores,
            "pe_bombs": pe_bombs,
            "stats_a": stats_a,
            "stats_b": stats_b,
            "search_floor": searcher.search_floor,
            "right_name": opp_policy.name,
        }
    finally:
        if dev is not None and dev.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        torch.set_float32_matmul_precision(prev_prec)


def _parse_device_list(devices: str | Sequence[str] | None) -> list[str]:
    if devices is None:
        return []
    if isinstance(devices, str):
        return [d.strip() for d in devices.split(",") if d.strip()]
    return [str(d).strip() for d in devices if str(d).strip()]


def evaluate_kagami_vs_marvel(
    *,
    policy_checkpoint: str | Path,
    belief_checkpoint: str | Path,
    game_name: str = "doudizhu",
    device: str | torch.device = "auto",
    devices: str | Sequence[str] | None = None,
    routine: str = "local-subgame",
    num_deals: int = 128,
    batch_size: int = 32,
    seed: int = 20261201,
    search_budget: int = 16,
    search_floor: int | None = None,
    search_beta: float = 1.0,
    belief_temp: float = 1.0,
    search_temp: float = 1.0,
    min_top1_uncertainty: float = 0.0,
    num_workers: int = 1,
    worker_threads: int | None = None,
    use_compile: bool | None = None,
    search_amp_dtype: str | None = None,
    opponent_checkpoint: str | Path | None = None,
    win_reward_weight: float = 0.5,
    max_actions: int = 6,
    top_p: float = 0.98,
    lookahead_depth: int = 1,
    rollout_horizon: int | None = None,
    child_policy_temp: float = 1.0,
    greedy_q: bool = False,
    trigger_top1_thresh: float = 1.0,
    endgame_cards_thresh: int = 20,
    endgame_min_player_cards: int = 0,
    endgame_trigger_top1_thresh: float = 1.0,
    endgame_aggregation: str = "kl_anchored",
    endgame_max_nodes: int = 150000,
    endgame_threads: int = 8,
    endgame_budget: int | None = None,
    endgame_beta: float | None = None,
    endgame_use_critic_fallback: bool = True,
    hybrid_midgame_routine: str = "critic-lookahead",
    dump_divergences: int = 0,
    measure_single_latency: int = 0,
    yomi_batch_max_particles: int = 256,
    persona: str | None = None,
    force_one_move_win: bool = False,
    trigger_margin_thresh: float = 1.0,
    landlord_search_beta: float | None = None,
    landlord_endgame_cards_thresh: int | None = None,
    landlord_endgame_beta: float | None = None,
    max_wall_ms: float = 0.0,
    landlord_checkpoint: str | Path | None = None,
    peasant_checkpoint: str | Path | None = None,
    opponent_peasant_checkpoint: str | Path | None = None,
    particle_likelihood_temp: float = 0.0,
    particle_likelihood_steps: int = 4,
) -> KagamiEvalResult:
    if persona is not None:
        win_reward_weight = resolve_search_persona_win_weight(persona)
    parsed_devices = _parse_device_list(devices)
    workers = max(1, int(num_workers))
    if parsed_devices and workers == 1 and len(parsed_devices) > 1:
        workers = len(parsed_devices)

    has_tpu_explicit = any(d.lower().startswith("tpu") for d in parsed_devices)
    if not parsed_devices and str(device).lower() != "cpu":
        import_tpu_if_available()

    # Determine worker device assignments without initializing a parent CUDA context when spawning CUDA workers
    worker_devices: list[str] = []
    use_multiprocess = False
    dev: torch.device | None = None

    if parsed_devices:
        if workers > 1 and not has_tpu_explicit and int(num_deals) >= 2:
            workers = min(workers, int(num_deals))
            worker_devices = [parsed_devices[w_idx % len(parsed_devices)] for w_idx in range(workers)]
            use_multiprocess = True
        else:
            dev = resolve_device(parsed_devices[0], allow_fallback = True)
    else:
        dev_str = str(device).strip().lower()
        if workers > 1 and int(num_deals) >= 2 and (dev_str == "cpu" or dev_str == "cuda" or dev_str.startswith("cuda:") or (dev_str == "auto" and torch.cuda.is_available())):
            workers = min(workers, int(num_deals))
            if dev_str == "cpu":
                worker_devices = ["cpu"] * workers
            elif dev_str in {"cuda", "auto"}:
                n_gpus = max(1, int(torch.cuda.device_count()))
                worker_devices = [f"cuda:{w_idx % n_gpus}" for w_idx in range(workers)]
            else:
                worker_devices = [str(device).strip()] * workers
            use_multiprocess = True
        else:
            dev = resolve_device(device, allow_fallback = True)

    if dev is not None and dev.type == "tpu":
        try:
            torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 128)
            torch._dynamo.config.accumulated_cache_size_limit = max(
                int(torch._dynamo.config.accumulated_cache_size_limit), 256
            )
        except Exception:
            pass

    prev_matmul_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    t0 = time.perf_counter()

    total_cpus = os.cpu_count() or 4
    resolved_worker_threads = 0
    resolved_endgame_threads = int(endgame_threads)

    try:
        pol_ckpt = Path(policy_checkpoint).resolve()
        ll_pol_ckpt = Path(landlord_checkpoint).resolve() if landlord_checkpoint is not None else pol_ckpt
        pe_pol_ckpt = Path(peasant_checkpoint).resolve() if peasant_checkpoint is not None else pol_ckpt
        opp_ckpt = Path(opponent_checkpoint).resolve() if opponent_checkpoint is not None else pol_ckpt
        opp_pe_ckpt = Path(opponent_peasant_checkpoint).resolve() if opponent_peasant_checkpoint is not None else opp_ckpt

        if use_multiprocess:
            base_chunk = int(num_deals) // workers
            rem = int(num_deals) % workers
            has_cuda_workers = any(d.lower().startswith("cuda") for d in worker_devices)
            if worker_threads is not None and int(worker_threads) > 0:
                threads_per_worker = int(worker_threads)
            elif has_cuda_workers:
                threads_per_worker = max(1, min(4, total_cpus // workers))
            else:
                threads_per_worker = max(1, total_cpus // workers)
            resolved_worker_threads = threads_per_worker
            eff_eg_threads = int(endgame_threads) if int(endgame_threads) > 0 else max(1, total_cpus // workers)
            resolved_endgame_threads = eff_eg_threads

            chunk_args: list[dict[str, Any]] = []
            for w_idx in range(workers):
                w_deals = base_chunk + (1 if w_idx < rem else 0)
                chunk_args.append({
                    "policy_checkpoint": str(pol_ckpt),
                    "opponent_checkpoint": str(opp_ckpt),
                    "belief_checkpoint": str(belief_checkpoint),
                    "game_name": game_name,
                    "device": worker_devices[w_idx],
                    "routine": routine,
                    "num_deals": w_deals,
                    "batch_size": min(batch_size, w_deals),
                    "seed": int(seed) + w_idx * 10000019,
                    "search_budget": search_budget,
                    "search_floor": search_floor,
                    "search_beta": search_beta,
                    "belief_temp": belief_temp,
                    "search_temp": search_temp,
                    "min_top1_uncertainty": min_top1_uncertainty,
                    "win_reward_weight": win_reward_weight,
                    "max_actions": max_actions,
                    "top_p": top_p,
                    "lookahead_depth": lookahead_depth,
                    "rollout_horizon": rollout_horizon,
                    "child_policy_temp": child_policy_temp,
                    "greedy_q": greedy_q,
                    "trigger_top1_thresh": trigger_top1_thresh,
                    "endgame_cards_thresh": endgame_cards_thresh,
                    "endgame_min_player_cards": endgame_min_player_cards,
                    "endgame_trigger_top1_thresh": endgame_trigger_top1_thresh,
                    "endgame_aggregation": endgame_aggregation,
                    "endgame_max_nodes": endgame_max_nodes,
                    "endgame_threads": eff_eg_threads,
                    "endgame_budget": endgame_budget,
                    "endgame_beta": endgame_beta,
                    "endgame_use_critic_fallback": endgame_use_critic_fallback,
                    "hybrid_midgame_routine": hybrid_midgame_routine,
                    "dump_divergences": dump_divergences if w_idx == 0 else 0,
                    "measure_single_latency": measure_single_latency if w_idx == 0 else 0,
                    "yomi_batch_max_particles": yomi_batch_max_particles,
                    "worker_threads": threads_per_worker,
                    "use_compile": use_compile,
                    "search_amp_dtype": search_amp_dtype,
                    "persona": persona,
                    "force_one_move_win": force_one_move_win,
                    "trigger_margin_thresh": trigger_margin_thresh,
                    "landlord_search_beta": landlord_search_beta,
                    "landlord_endgame_cards_thresh": landlord_endgame_cards_thresh,
                    "landlord_endgame_beta": landlord_endgame_beta,
                    "max_wall_ms": max_wall_ms,
                })
            with ProcessPoolExecutor(max_workers = workers, mp_context = mp.get_context("spawn")) as pool:
                parts = list(pool.map(_eval_worker_chunk, chunk_args))
            ll_wins = np.concatenate([p["ll_wins"] for p in parts], axis = 0)
            ll_scores = np.concatenate([p["ll_scores"] for p in parts], axis = 0)
            ll_bombs = np.concatenate([p["ll_bombs"] for p in parts], axis = 0)
            opp_ll_wins = np.concatenate([p["opp_ll_wins"] for p in parts], axis = 0)
            opp_ll_scores = np.concatenate([p["opp_ll_scores"] for p in parts], axis = 0)
            pe_bombs = np.concatenate([p["pe_bombs"] for p in parts], axis = 0)

            def _merge_stats(key_stats: str) -> dict[str, Any]:
                out: dict[str, Any] = {}
                for k in (
                    "total_decision_moves",
                    "search_calls",
                    "midgame_search_calls",
                    "endgame_search_calls",
                    "skipped_forced",
                    "skipped_confident",
                    "skipped_phase",
                    "endgame_fallbacks",
                ):
                    out[k] = sum(int(p[key_stats][k]) for p in parts)
                for k in ("call_ms_samples", "single_ms_samples", "endgame_solved_fracs", "divergences"):
                    merged: list[Any] = []
                    for p in parts:
                        merged.extend(p[key_stats][k])
                    out[k] = merged
                return out

            stats_a = _merge_stats("stats_a")
            stats_b = _merge_stats("stats_b")
            resolved_floor = parts[0]["search_floor"]
            right_name = parts[0]["right_name"]
        else:
            assert dev is not None
            game = resolve_nanopokerlib_game_module(game_name)
            eff_compile = is_tpu_device(dev) if use_compile is None else bool(use_compile)
            eff_eg_threads = int(endgame_threads) if int(endgame_threads) > 0 else total_cpus
            resolved_endgame_threads = eff_eg_threads
            worker_devices = [str(dev)]

            base_policy = MarvelCheckpointPolicy(
                name = f"marvel_direct({ll_pol_ckpt.name})",
                checkpoint = ll_pol_ckpt,
                device = dev,
                action_temp = 0.0,
                amp_dtype = "none",
                use_compile = eff_compile,
                tpu_matmul_precision = "high",
                policy_controls = PolicyControlConfig(force_one_move_win = True) if force_one_move_win else None,
            )
            pe_base_policy = (
                base_policy
                if pe_pol_ckpt == ll_pol_ckpt
                else MarvelCheckpointPolicy(
                    name = f"marvel_direct_pe({pe_pol_ckpt.name})",
                    checkpoint = pe_pol_ckpt,
                    device = dev,
                    action_temp = 0.0,
                    amp_dtype = "none",
                    use_compile = eff_compile,
                    tpu_matmul_precision = "high",
                    policy_controls = PolicyControlConfig(force_one_move_win = True) if force_one_move_win else None,
                )
            )
            if opp_ckpt == ll_pol_ckpt and not force_one_move_win:
                opp_policy = base_policy
            else:
                opp_policy = MarvelCheckpointPolicy(
                    name = f"marvel_direct({opp_ckpt.name})",
                    checkpoint = opp_ckpt,
                    device = dev,
                    action_temp = 0.0,
                    amp_dtype = "none",
                    use_compile = eff_compile,
                    tpu_matmul_precision = "high",
                )
            opp_pe_policy = (
                opp_policy
                if opp_pe_ckpt == opp_ckpt
                else MarvelCheckpointPolicy(
                    name = f"marvel_direct_pe({opp_pe_ckpt.name})",
                    checkpoint = opp_pe_ckpt,
                    device = dev,
                    action_temp = 0.0,
                    amp_dtype = "none",
                    use_compile = eff_compile,
                    tpu_matmul_precision = "high",
                )
            )
            searcher = SingleProcessKagamiSearcher(
                game = game,
                policy_checkpoint = pol_ckpt,
                belief_checkpoint = belief_checkpoint,
                device = dev,
                routine = routine,
                search_budget = search_budget,
                search_floor = search_floor,
                search_beta = search_beta,
                belief_temp = belief_temp,
                search_temp = search_temp,
                action_temp = 0.0,
                seed = seed,
                win_reward_weight = win_reward_weight,
                max_actions = max_actions,
                top_p = top_p,
                lookahead_depth = lookahead_depth,
                rollout_horizon = rollout_horizon,
                child_policy_temp = child_policy_temp,
                greedy_q = greedy_q,
                endgame_cards_thresh = endgame_cards_thresh,
                endgame_min_player_cards = endgame_min_player_cards,
                endgame_aggregation = endgame_aggregation,
                endgame_max_nodes = endgame_max_nodes,
                endgame_threads = eff_eg_threads,
                endgame_budget = endgame_budget,
                endgame_beta = endgame_beta,
                endgame_use_critic_fallback = endgame_use_critic_fallback,
                hybrid_midgame_routine = hybrid_midgame_routine,
                yomi_batch_max_particles = yomi_batch_max_particles,
                search_amp_dtype = search_amp_dtype,
                persona = persona,
                force_one_move_win = force_one_move_win,
                landlord_search_beta = landlord_search_beta,
                landlord_endgame_cards_thresh = landlord_endgame_cards_thresh,
                landlord_endgame_beta = landlord_endgame_beta,
                max_wall_ms = max_wall_ms,
                landlord_checkpoint = ll_pol_ckpt,
                peasant_checkpoint = pe_pol_ckpt,
                particle_likelihood_temp = particle_likelihood_temp,
                particle_likelihood_steps = particle_likelihood_steps,
            )

            # Pass A: Search = Landlord, Opponent = Peasants
            ll_wins, ll_scores, ll_bombs, stats_a = _play_paired_pass(
                game = game,
                search_base_policy = base_policy,
                opponent_policy = opp_pe_policy,
                searcher = searcher,
                search_is_landlord = True,
                num_deals = num_deals,
                batch_size = batch_size,
                seed = seed,
                min_top1_uncertainty = min_top1_uncertainty,
                trigger_top1_thresh = trigger_top1_thresh,
                trigger_margin_thresh = trigger_margin_thresh,
                endgame_cards_thresh = endgame_cards_thresh,
                landlord_endgame_cards_thresh = landlord_endgame_cards_thresh,
                endgame_min_player_cards = endgame_min_player_cards,
                endgame_trigger_top1_thresh = endgame_trigger_top1_thresh,
                dump_divergences = dump_divergences,
                measure_single_latency = measure_single_latency,
            )
            # Pass B: Opponent = Landlord, Search = Peasants (exact same deals!)
            rem_div = max(0, int(dump_divergences) - len(stats_a["divergences"]))
            rem_lat = max(0, int(measure_single_latency) - len(stats_a["single_ms_samples"]))
            opp_ll_wins, opp_ll_scores, pe_bombs, stats_b = _play_paired_pass(
                game = game,
                search_base_policy = pe_base_policy,
                opponent_policy = opp_policy,
                searcher = searcher,
                search_is_landlord = False,
                num_deals = num_deals,
                batch_size = batch_size,
                seed = seed,
                min_top1_uncertainty = min_top1_uncertainty,
                trigger_top1_thresh = trigger_top1_thresh,
                trigger_margin_thresh = trigger_margin_thresh,
                endgame_cards_thresh = endgame_cards_thresh,
                landlord_endgame_cards_thresh = landlord_endgame_cards_thresh,
                endgame_min_player_cards = endgame_min_player_cards,
                endgame_trigger_top1_thresh = endgame_trigger_top1_thresh,
                dump_divergences = rem_div,
                measure_single_latency = rem_lat,
            )
            resolved_floor = searcher.search_floor
            right_name = opp_policy.name
            del searcher, base_policy, opp_policy
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

        final_prec = torch.get_float32_matmul_precision()
        if final_prec != "high":
            raise RuntimeError(
                f"FP32 precision invariant violated during Kagami eval: expected 'high', got {final_prec!r}."
            )
    finally:
        torch.set_float32_matmul_precision(prev_matmul_precision)

    elapsed = max(time.perf_counter() - t0, 1e-9)

    ps_wins = 1.0 - opp_ll_wins
    ps_scores = -opp_ll_scores
    role_avg_wins = 0.5 * (ll_wins + ps_wins)
    role_avg_scores = 0.5 * (ll_scores + ps_scores)

    total_moves = int(stats_a["total_decision_moves"] + stats_b["total_decision_moves"])
    total_calls = int(stats_a["search_calls"] + stats_b["search_calls"])
    mid_calls = int(stats_a["midgame_search_calls"] + stats_b["midgame_search_calls"])
    eg_calls = int(stats_a["endgame_search_calls"] + stats_b["endgame_search_calls"])
    skip_forced = int(stats_a["skipped_forced"] + stats_b["skipped_forced"])
    skip_conf = int(stats_a["skipped_confident"] + stats_b["skipped_confident"])
    skip_phase = int(stats_a["skipped_phase"] + stats_b["skipped_phase"])

    all_call_ms = list(stats_a["call_ms_samples"]) + list(stats_b["call_ms_samples"])
    if all_call_ms:
        call_arr = np.asarray(all_call_ms, dtype = np.float64)
        mean_ms = float(np.mean(call_arr))
        p95_ms = float(np.percentile(call_arr, 95))
        total_search_ms = float(np.sum(call_arr))
    else:
        mean_ms = 0.0
        p95_ms = 0.0
        total_search_ms = 0.0

    trigger_rate = (float(total_calls) / float(total_moves)) if total_moves > 0 else 0.0
    avg_ms_per_move = (total_search_ms / float(total_moves)) if total_moves > 0 else 0.0

    all_single_ms = list(stats_a["single_ms_samples"]) + list(stats_b["single_ms_samples"])
    if all_single_ms:
        s_arr = np.asarray(all_single_ms, dtype = np.float64)
        single_mean_ms = float(np.mean(s_arr))
        single_p95_ms = float(np.percentile(s_arr, 95))
    else:
        single_mean_ms = 0.0
        single_p95_ms = 0.0

    eg_solved_list = list(stats_a["endgame_solved_fracs"]) + list(stats_b["endgame_solved_fracs"])
    eg_solve_rate = float(np.mean(eg_solved_list)) if eg_solved_list else 0.0
    eg_fallback_rate = (
        float(stats_a["endgame_fallbacks"] + stats_b["endgame_fallbacks"]) / float(eg_calls)
        if eg_calls > 0
        else 0.0
    )

    all_bombs = np.concatenate([ll_bombs, pe_bombs], axis = 0)
    bomb_game_rate = float(np.mean(all_bombs > 0.0)) if all_bombs.size > 0 else 0.0
    mean_bombs_per_game = float(np.mean(all_bombs)) if all_bombs.size > 0 else 0.0
    ll_bomb_rate = float(np.mean(ll_bombs > 0.0)) if ll_bombs.size > 0 else 0.0
    ll_mean_bombs = float(np.mean(ll_bombs)) if ll_bombs.size > 0 else 0.0
    pe_bomb_rate = float(np.mean(pe_bombs > 0.0)) if pe_bombs.size > 0 else 0.0
    pe_mean_bombs = float(np.mean(pe_bombs)) if pe_bombs.size > 0 else 0.0

    divergences = (list(stats_a["divergences"]) + list(stats_b["divergences"]))[: max(0, int(dump_divergences))]
    cfg_meta = {
        "policy_checkpoint": str(policy_checkpoint),
        "opponent_checkpoint": str(opponent_checkpoint or policy_checkpoint),
        "belief_checkpoint": str(belief_checkpoint),
        "win_reward_weight": float(win_reward_weight),
        "max_actions": int(max_actions),
        "top_p": float(top_p),
        "lookahead_depth": int(lookahead_depth),
        "rollout_horizon": rollout_horizon,
        "child_policy_temp": float(child_policy_temp),
        "greedy_q": bool(greedy_q),
        "trigger_top1_thresh": float(trigger_top1_thresh),
        "endgame_cards_thresh": int(endgame_cards_thresh),
        "endgame_min_player_cards": int(endgame_min_player_cards),
        "endgame_trigger_top1_thresh": float(endgame_trigger_top1_thresh),
        "endgame_aggregation": str(endgame_aggregation),
        "endgame_max_nodes": int(endgame_max_nodes),
        "endgame_threads": int(resolved_endgame_threads),
        "endgame_budget": int(search_budget) if endgame_budget is None else int(endgame_budget),
        "endgame_beta": float(search_beta) if endgame_beta is None else float(endgame_beta),
        "endgame_use_critic_fallback": bool(endgame_use_critic_fallback),
        "hybrid_midgame_routine": str(hybrid_midgame_routine),
        "devices": list(worker_devices),
        "num_workers": int(workers if use_multiprocess else 1),
        "worker_threads": int(resolved_worker_threads),
        "batch_size": int(batch_size),
        "yomi_batch_max_particles": int(yomi_batch_max_particles),
        "search_amp_dtype": search_amp_dtype,
    }

    return KagamiEvalResult(
        left_name = f"kagami_{routine}(B={search_budget},beta={search_beta},w={win_reward_weight})",
        right_name = right_name,
        routine = routine,
        num_deals = int(num_deals),
        seed = int(seed),
        search_budget = int(search_budget),
        search_floor = resolved_floor,
        search_beta = float(search_beta),
        belief_temp = float(belief_temp),
        search_temp = float(search_temp),
        min_top1_uncertainty = float(min_top1_uncertainty),
        elapsed_sec = float(elapsed),
        search_calls = total_calls,
        skipped_forced_calls = skip_forced,
        skipped_confident_calls = skip_conf,
        mean_search_ms = float(mean_ms),
        as_landlord_win_rate = _summarize(ll_wins),
        as_landlord_avg_gain = _summarize(ll_scores),
        as_peasants_win_rate = _summarize(ps_wins),
        as_peasants_avg_gain = _summarize(ps_scores),
        role_avg_win_rate = _summarize(role_avg_wins),
        role_avg_avg_gain = _summarize(role_avg_scores),
        win_reward_weight = float(win_reward_weight),
        total_decision_moves = total_moves,
        midgame_search_calls = mid_calls,
        endgame_search_calls = eg_calls,
        skipped_phase_calls = skip_phase,
        search_trigger_rate = float(trigger_rate),
        p95_search_ms = float(p95_ms),
        avg_ms_per_move = float(avg_ms_per_move),
        single_call_samples = len(all_single_ms),
        single_call_mean_ms = float(single_mean_ms),
        single_call_p95_ms = float(single_p95_ms),
        endgame_exact_solve_rate = float(eg_solve_rate),
        endgame_fallback_rate = float(eg_fallback_rate),
        bomb_game_rate = float(bomb_game_rate),
        mean_bombs_per_game = float(mean_bombs_per_game),
        as_landlord_bomb_game_rate = float(ll_bomb_rate),
        as_landlord_mean_bombs = float(ll_mean_bombs),
        as_peasants_bomb_game_rate = float(pe_bomb_rate),
        as_peasants_mean_bombs = float(pe_mean_bombs),
        matmul_precision = "high",
        config = cfg_meta,
        divergences = divergences,
    )


def format_result(res: KagamiEvalResult) -> str:
    single_str = (
        f", single_mean={res.single_call_mean_ms:.1f}ms, single_p95={res.single_call_p95_ms:.1f}ms (n={res.single_call_samples})"
        if res.single_call_samples > 0
        else ""
    )
    eg_str = (
        f", eg_solve={res.endgame_exact_solve_rate * 100:.1f}%, eg_fallback={res.endgame_fallback_rate * 100:.1f}%"
        if res.endgame_search_calls > 0
        else ""
    )
    return (
        f"[Kagami Paired Eval] {res.left_name} vs {res.right_name} "
        f"({res.num_deals} deals = {2 * res.num_deals} games, seed={res.seed}, {res.elapsed_sec:.1f}s, prec={res.matmul_precision})\n"
        f"  Role-Avg WP : {res.role_avg_win_rate.mean * 100:.2f}% ± {res.role_avg_win_rate.ci95 * 100:.2f}%\n"
        f"  Role-Avg ADP: {res.role_avg_avg_gain.mean:+.4f} ± {res.role_avg_avg_gain.ci95:.4f}\n"
        f"  Landlord    : WP {res.as_landlord_win_rate.mean * 100:.2f}% ± {res.as_landlord_win_rate.ci95 * 100:.2f}% | "
        f"ADP {res.as_landlord_avg_gain.mean:+.4f} ± {res.as_landlord_avg_gain.ci95:.4f} | "
        f"Bombs {res.as_landlord_bomb_game_rate * 100:.1f}% ({res.as_landlord_mean_bombs:.3f}/g)\n"
        f"  Peasants    : WP {res.as_peasants_win_rate.mean * 100:.2f}% ± {res.as_peasants_win_rate.ci95 * 100:.2f}% | "
        f"ADP {res.as_peasants_avg_gain.mean:+.4f} ± {res.as_peasants_avg_gain.ci95:.4f} | "
        f"Bombs {res.as_peasants_bomb_game_rate * 100:.1f}% ({res.as_peasants_mean_bombs:.3f}/g)\n"
        f"  Search Ops  : moves={res.total_decision_moves}, calls={res.search_calls} "
        f"(mid={res.midgame_search_calls}, eg={res.endgame_search_calls}, trig={res.search_trigger_rate * 100:.1f}%), "
        f"skip(forced={res.skipped_forced_calls}, conf={res.skipped_confident_calls}, phase={res.skipped_phase_calls})\n"
        f"  Latency     : mean={res.mean_search_ms:.2f} ms/call, p95={res.p95_search_ms:.2f} ms/call, "
        f"avg={res.avg_ms_per_move:.2f} ms/move{single_str}{eg_str}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description = "Single-process paired duplicate-deal Kagami vs MARVEL evaluator.")
    parser.add_argument("--policy-checkpoint", type = Path, required = True)
    parser.add_argument("--opponent-checkpoint", type = Path, default = None)
    parser.add_argument("--belief-checkpoint", type = Path, required = True)
    parser.add_argument("--game-name", type = str, default = "doudizhu")
    parser.add_argument("--device", type = str, default = "auto")
    parser.add_argument("--devices", type = str, default = None, help = "Comma-separated worker devices, e.g. cuda:0,cuda:1,cuda:2,cuda:3")
    parser.add_argument("--routine", type = str, default = "critic-lookahead", choices = list(ALL_ROUTINES))
    parser.add_argument("--num-deals", type = int, default = 128)
    parser.add_argument("--batch-size", type = int, default = 32)
    parser.add_argument("--seed", type = int, default = 20261201)
    parser.add_argument("--search-budget", type = int, default = 16)
    parser.add_argument("--search-floor", type = int, default = None)
    parser.add_argument("--search-beta", type = float, default = 1.0)
    parser.add_argument("--belief-temp", type = float, default = 1.0)
    parser.add_argument("--search-temp", type = float, default = 0.0)
    parser.add_argument("--min-top1-uncertainty", type = float, default = 0.0)
    parser.add_argument("--win-reward-weight", type = float, default = 0.5)
    parser.add_argument("--max-actions", type = int, default = 6)
    parser.add_argument("--top-p", type = float, default = 0.98)
    parser.add_argument("--lookahead-depth", type = int, default = 1)
    parser.add_argument("--rollout-horizon", type = int, default = None)
    parser.add_argument("--child-policy-temp", type = float, default = 1.0)
    parser.add_argument("--greedy-q", action = "store_true", default = False)
    parser.add_argument("--trigger-top1-thresh", type = float, default = 1.0)
    parser.add_argument("--endgame-cards-thresh", type = int, default = 20)
    parser.add_argument("--endgame-min-player-cards", type = int, default = 0)
    parser.add_argument("--endgame-trigger-top1-thresh", type = float, default = 1.0)
    parser.add_argument("--endgame-aggregation", type = str, default = "kl_anchored", choices = ["kl_anchored", "expected"])
    parser.add_argument("--endgame-max-nodes", type = int, default = 150000)
    parser.add_argument("--endgame-threads", type = int, default = 8)
    parser.add_argument("--endgame-budget", type = int, default = None)
    parser.add_argument("--endgame-beta", type = float, default = None)
    parser.add_argument("--no-endgame-critic-fallback", action = "store_true", default = False)
    parser.add_argument("--hybrid-midgame-routine", type = str, default = "critic-lookahead", choices = ["critic-lookahead", "rollout-crn"])
    parser.add_argument("--dump-divergences", type = int, default = 0)
    parser.add_argument("--measure-single-latency", type = int, default = 0)
    parser.add_argument("--yomi-batch-max-particles", type = int, default = 256)
    parser.add_argument("--num-workers", type = int, default = 1)
    parser.add_argument("--worker-threads", type = int, default = None)
    parser.add_argument("--no-compile", action = "store_true", default = False)
    parser.add_argument("--search-amp-dtype", type = str, default = None)
    parser.add_argument("--persona", type = str, default = None, choices = sorted(SUPPORTED_PERSONAS))
    parser.add_argument("--force-one-move-win", action = "store_true", default = False)
    parser.add_argument("--trigger-margin-thresh", type = float, default = 1.0)
    parser.add_argument("--landlord-search-beta", type = float, default = None)
    parser.add_argument("--landlord-endgame-cards-thresh", type = int, default = None)
    parser.add_argument("--landlord-endgame-beta", type = float, default = None)
    parser.add_argument("--max-wall-ms", type = float, default = 0.0)
    parser.add_argument("--landlord-checkpoint", type = Path, default = None)
    parser.add_argument("--peasant-checkpoint", type = Path, default = None)
    parser.add_argument("--opponent-peasant-checkpoint", type = Path, default = None)
    parser.add_argument("--particle-likelihood-temp", type = float, default = 0.0)
    parser.add_argument("--particle-likelihood-steps", type = int, default = 4)
    parser.add_argument("--output-json", type = Path, default = None)
    args = parser.parse_args()

    res = evaluate_kagami_vs_marvel(
        policy_checkpoint = args.policy_checkpoint,
        opponent_checkpoint = args.opponent_checkpoint,
        belief_checkpoint = args.belief_checkpoint,
        game_name = args.game_name,
        device = args.device,
        devices = args.devices,
        routine = args.routine,
        num_deals = args.num_deals,
        batch_size = args.batch_size,
        seed = args.seed,
        search_budget = args.search_budget,
        search_floor = args.search_floor,
        search_beta = args.search_beta,
        belief_temp = args.belief_temp,
        search_temp = args.search_temp,
        min_top1_uncertainty = args.min_top1_uncertainty,
        num_workers = args.num_workers,
        worker_threads = args.worker_threads,
        use_compile = False if args.no_compile else None,
        search_amp_dtype = args.search_amp_dtype,
        win_reward_weight = args.win_reward_weight,
        max_actions = args.max_actions,
        top_p = args.top_p,
        lookahead_depth = args.lookahead_depth,
        rollout_horizon = args.rollout_horizon,
        child_policy_temp = args.child_policy_temp,
        greedy_q = args.greedy_q,
        trigger_top1_thresh = args.trigger_top1_thresh,
        endgame_cards_thresh = args.endgame_cards_thresh,
        endgame_min_player_cards = args.endgame_min_player_cards,
        endgame_trigger_top1_thresh = args.endgame_trigger_top1_thresh,
        endgame_aggregation = args.endgame_aggregation,
        endgame_max_nodes = args.endgame_max_nodes,
        endgame_threads = args.endgame_threads,
        endgame_budget = args.endgame_budget,
        endgame_beta = args.endgame_beta,
        endgame_use_critic_fallback = not args.no_endgame_critic_fallback,
        hybrid_midgame_routine = args.hybrid_midgame_routine,
        dump_divergences = args.dump_divergences,
        measure_single_latency = args.measure_single_latency,
        yomi_batch_max_particles = args.yomi_batch_max_particles,
        persona = args.persona,
        force_one_move_win = args.force_one_move_win,
        trigger_margin_thresh = args.trigger_margin_thresh,
        landlord_search_beta = args.landlord_search_beta,
        landlord_endgame_cards_thresh = args.landlord_endgame_cards_thresh,
        landlord_endgame_beta = args.landlord_endgame_beta,
        max_wall_ms = args.max_wall_ms,
        landlord_checkpoint = args.landlord_checkpoint,
        peasant_checkpoint = args.peasant_checkpoint,
        opponent_peasant_checkpoint = args.opponent_peasant_checkpoint,
        particle_likelihood_temp = args.particle_likelihood_temp,
        particle_likelihood_steps = args.particle_likelihood_steps,
    )
    print(format_result(res), flush = True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents = True, exist_ok = True)
        args.output_json.write_text(json.dumps(res.to_dict(), indent = 2) + "\n", encoding = "utf-8")


if __name__ == "__main__":
    main()
