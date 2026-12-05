"""EXP011 Phase 2 parity, exactness, and regression tests for all 3 search routes.

Covers:
  1. DouDiZhu ``parse_history_strs`` + ``reconstruct_envs`` + ``SearchRolloutSession`` 100% parity vs native ``EnvBatch``.
  2. Unified ``u(r; w)`` utility shaping parity with ``marvel.training.gae.mix_doudizhu_win_rewards``, Top-K pruning,
     remaining-card counter (full + tiny), and bomb counter.
  3. Route 1 (``rollout-crn``): CRN shared particle alignment, Top-K tail floor, and truncated Critic leaf bootstrap.
  4. Route 2 (``critic-lookahead``): symmetric Top-K expansion + infoset-legal prior child policy eliminates legacy
     asymmetric single-particle omniscient-opponent bias, across depths 0, 1, and 2.
  5. Route 3 (``endgame-exact``): C++ exact Alpha-Beta minimax 0.00 error vs brute-force Python minimax for
     ``w in {0.0, 0.5, 1.0}``, synthetic bomb-decision & forced-win tests on full DouDiZhu, and particle deduplication.
  6. End-to-end ``scripts/eval_kagami_vs_marvel.py`` test across ``rollout-crn``, ``critic-lookahead``, ``endgame-exact``,
     and ``hybrid``, verifying gating, distinct opponent checkpoint, latency/bomb telemetry, and FP32 ``high`` invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

from kagami.connectors.marvel import MarvelModel
from kagami.connectors.yomi import CurrentBeliefSample, YomiBeliefModel
from kagami.search.endgame_solver import EndgameExactSearchEngine
from kagami.search.pending_policy import PendingPolicyEval, PendingPolicyQueryService
from kagami.search.rollout_session import SearchRolloutSession
from kagami.search.rollout_value_estimator import RolloutActionValueEstimator
from kagami.search.symmetric_lookahead import SymmetricCriticLookaheadEngine
from kagami.search.utility import (
    count_bombs_from_history,
    count_remaining_cards_from_history_or_infoset,
    select_top_k_action_indices,
    shape_doudizhu_player_utility,
    shape_doudizhu_utility,
)
from marvel.config import ModelConfig, TrainConfig
from marvel.env_batch import EnvStepBatch
from marvel.eval.arena import MarvelCheckpointPolicy
from marvel.model import Agent, CentralCritic
from marvel.runtime.checkpoints import CheckpointManager
from marvel.training.gae import mix_doudizhu_win_rewards
from marvel.training.vrpo import VRPOTrainer
from nanopokerlib import doudizhu, doudizhu_tiny
from yomi.config import ModelConfig as YomiModelConfig, TrainConfig as YomiTrainConfig
from yomi.training.trainer import BeliefTrainer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eval_kagami_vs_marvel import evaluate_kagami_vs_marvel  # noqa: E402


class _CpuCfg:
    device = torch.device("cpu")


def _build_tiny_marvel_and_yomi(tmp_path: Path, *, game_name: str = "doudizhu_tiny") -> tuple[Path, Path]:
    m_dir = tmp_path / f"marvel_{game_name}"
    mcfg = TrainConfig(
        algo_name = "vrpo",
        game_name = game_name,
        device = "cpu",
        use_compile = False,
        seed = 101,
        logging_dir = str(m_dir),
        total_iterations = 1,
        checkpoint_interval = 1,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_batch_size = 4,
        mini_batches = 2,
        replay_buffer_scale = 2,
        doudizhu_win_reward_weight = 0.5,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 32,
            feature_dim = 32,
            decoder_layers = 1,
            decoder_heads = 2,
            state_layers = 1,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    mcfg.ppo.agent_epoch = 1
    mcfg.vrpo.aux_epoch = 1
    mcfg.vrpo.replay_buffer_device = "cpu"
    VRPOTrainer(mcfg).run()
    marvel_ckpt = m_dir / "checkpoints" / "ckpt_1.pt"

    y_dir = tmp_path / f"yomi_{game_name}"
    ycfg = YomiTrainConfig(
        game_name = game_name,
        device = "cpu",
        policy_checkpoint_path = str(marvel_ckpt),
        logging_dir = str(y_dir),
        run_name = f"yomi_{game_name}",
        total_iterations = 1,
        checkpoint_interval = 1,
        validation_interval = 1,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_interval = 4,
        collect_warmup_steps = 0,
        use_compile = False,
        model = YomiModelConfig(
            architecture = "v1.3",
            history_dim = 32,
            decoder_layers = 1,
            decoder_heads = 2,
            belief_layers = 1,
            enable_reward_to_go_head = True,
        ),
    )
    BeliefTrainer(ycfg).run()
    yomi_ckpt = y_dir / "checkpoints" / "ckpt_1.pt"
    return marvel_ckpt, yomi_ckpt


def test_utility_shaping_top_k_and_remaining_cards_helpers() -> None:
    # 1. Exact parity with marvel.training.gae.mix_doudizhu_win_rewards
    raw = np.array(
        [
            [2.0, -1.0, -1.0],     # 0 bombs, LL win
            [8.0, -4.0, -4.0],     # 2 bombs, LL win
            [-4.0, 2.0, 2.0],      # 1 bomb, PE win
            [-16.0, 8.0, 8.0],     # 3 bombs, PE win
        ],
        dtype = np.float64,
    )
    raw_t = torch.as_tensor(raw, dtype = torch.float32).unsqueeze(0)
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        expected = mix_doudizhu_win_rewards(raw_t, w).squeeze(0).numpy().astype(np.float64)
        got = shape_doudizhu_utility(raw, win_reward_weight = w)
        np.testing.assert_allclose(got, expected, atol = 1e-6, rtol = 0.0)
        for pid in (0, 1, 2):
            got_p = shape_doudizhu_player_utility(raw[:, pid], player_id = pid, win_reward_weight = w)
            np.testing.assert_allclose(got_p, expected[:, pid], atol = 1e-6, rtol = 0.0)

    # 2. Top-K selection respects top_p, max_actions, min_actions
    priors = np.array([0.01, 0.70, 0.20, 0.07, 0.015, 0.005], dtype = np.float64)
    assert select_top_k_action_indices(priors, max_actions = 6, top_p = 0.95, min_actions = 2) == [1, 2, 3]
    assert select_top_k_action_indices(priors, max_actions = 2, top_p = 0.99, min_actions = 2) == [1, 2]
    assert select_top_k_action_indices(np.array([0.999, 0.001, 0.0]), max_actions = 6, top_p = 0.98, min_actions = 2) == [0, 1]

    # 3. Remaining cards counter works on BOTH full doudizhu (20/17/17) and doudizhu_tiny (8/5/5)
    h_full = "L+334678899TTJJQ2BR|P1+344556677JQQKKAA2|P2+34557899TTJQKKA22|L+68A|L-33|P1-44|P2-PASS|L-66"
    assert count_remaining_cards_from_history_or_infoset(h_full) == (16, 15, 17)
    inf_full = "P1+344556677JQQKKAA2|L+68A|L-33|P1-44|P2-PASS|L-66"
    assert count_remaining_cards_from_history_or_infoset(inf_full) == (16, 15, 17)

    inf_tiny = "L+QKA2B|L+QQK|L-QQQ|P1-PASS|P2-AAA"
    assert count_remaining_cards_from_history_or_infoset(inf_tiny) == (5, 5, 2)

    # 4. Bomb counter counts pure 4-of-a-kind and rocket only (NOT 4+2 attachments)
    h_bombs = "L+3333456789TJQKA2B|P1+44445566778899TTJ|P2+5566778899TTJJQKR|L+222|L-333345|P1-4444|P2-PASS|L-BR"
    assert count_bombs_from_history(h_bombs) == 2


def test_doudizhu_reconstruct_envs_and_rollout_session_exact_parity(tmp_path: Path) -> None:
    """Verify full DouDiZhu parse_history_strs + reconstruct_envs + SearchRolloutSession == native EnvBatch."""
    marvel_ckpt, _ = _build_tiny_marvel_and_yomi(tmp_path, game_name = "doudizhu")

    batch = 6
    pol_native = MarvelCheckpointPolicy(
        name = "native",
        checkpoint = marvel_ckpt,
        device = "cpu",
        action_temp = 0.0,
        amp_dtype = "none",
        use_compile = False,
    )
    pol_native.prepare(batch_size = batch, game = doudizhu)
    pol_kagami = MarvelModel(checkpoint = str(marvel_ckpt), device = "cpu")

    envs = doudizhu.EnvBatch(batch)
    sb = envs.reset(20261201)
    parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
    pol_native.reset_envs(np.ones(batch, dtype = bool))
    rng = np.random.default_rng(777)

    history_strs = envs.advance_history_strs([""] * batch)
    pending_actions = [""] * batch
    snapshots: dict[int, tuple[str, str, int, np.ndarray, np.ndarray]] = {}
    native_rewards = np.zeros((batch, 3), dtype = np.float64)
    completed = np.zeros(batch, dtype = bool)
    decision_steps = np.zeros(batch, dtype = np.int64)

    try:
        while not bool(completed.all()):
            pids = parsed["player_ids"].numpy()
            weights = parsed["avail_weights"].numpy()
            avail_tokens = parsed["avail_tokens"].numpy()
            avail_is_commit = np.asarray(sb.available_actions.is_commit, dtype = bool)

            chosen = pol_native.act_step(parsed_step = parsed, rng = rng)
            for i in range(batch):
                if int(pids[i]) < 0:
                    w = np.maximum(weights[i].astype(np.float64), 0.0)
                    chosen[i] = int(rng.choice(len(w), p = w / w.sum())) if w.sum() > 0 else 0
                elif not completed[i]:
                    decision_steps[i] += 1
                    # Capture mid-game snapshot around step 8 (even with pending action if it occurs)
                    if i not in snapshots and decision_steps[i] >= 8:
                        snapshots[i] = (
                            history_strs[i],
                            pending_actions[i],
                            int(pids[i]),
                            avail_tokens[i, chosen[i]].copy(),
                            np.asarray(sb.observations.tokens[i]).copy(),
                        )

            # Track pending_actions cleanly
            nc_idx = [
                i for i in range(batch)
                if not completed[i] and int(pids[i]) >= 0 and not bool(avail_is_commit[i, chosen[i]])
            ]
            for i in range(batch):
                if completed[i] or int(pids[i]) < 0 or bool(avail_is_commit[i, chosen[i]]):
                    pending_actions[i] = ""
            if nc_idx:
                nc_infs = list(doudizhu.infoset_str_from_history_strs([history_strs[i] for i in nc_idx]))
                for pos, i in enumerate(nc_idx):
                    legal = np.flatnonzero(weights[i] > 0)
                    dec = doudizhu.parse_infoset_str(str(nc_infs[pos]), pending_actions[i])
                    act_strs = [str(s).strip() for s in dec.last_available_action_strs]
                    w_d = np.asarray(dec.last_available_actions.weights, dtype = np.float64)
                    valid_d = np.flatnonzero(w_d > 0.0)
                    valid_strs = [act_strs[int(k)] for k in valid_d]
                    slot_pos = int(np.nonzero(legal == chosen[i])[0][0])
                    pending_actions[i] = valid_strs[slot_pos]

            sb = envs.step(doudizhu.actions_from_np(avail_tokens[np.arange(batch), chosen]))
            parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
            next_h = envs.advance_history_strs(history_strs)
            is_term = np.asarray(sb.is_terminal, dtype = bool)
            rews = np.asarray(sb.rewards, dtype = np.float64)
            for i in range(batch):
                if is_term[i]:
                    if not completed[i]:
                        native_rewards[i] = rews[i]
                        completed[i] = True
                    next_h[i] = ""
                    pending_actions[i] = ""
            history_strs = next_h
            if bool(is_term.any()):
                pol_native.reset_envs(is_term)
    finally:
        pol_native.close()

    assert len(snapshots) == batch

    # Verify parse_history_strs exact 3-player observation parity AND SearchRolloutSession exact reward parity
    for i in range(batch):
        h_s, pend_s, root_pid, first_tok_row, native_obs_tok = snapshots[i]
        parsed_h = doudizhu.parse_history_str(h_s, pend_s)
        last_t = int(parsed_h.num_steps) - 1
        np.testing.assert_array_equal(
            np.asarray(parsed_h.observations.tokens)[last_t],
            native_obs_tok,
            err_msg = f"Env {i}: parse_history_str last-step obs_tokens diverged from native EnvBatch!",
        )

        for w in (0.0, 0.5, 1.0):
            sess = SearchRolloutSession(
                game = doudizhu,
                policy_model = pol_kagami,
                root_player_id = root_pid,
                rollout_temp = 0.0,
                max_horizon = int(doudizhu.MAX_GAME_HORIZON),
                win_reward_weight = w,
            )
            got_u = sess.rollout_selected_action_rows(
                root_history_strs = [h_s],
                pending_action = pend_s,
                action_token_rows = first_tok_row[None, :],
                seed = 42,
            )
            expected_u = shape_doudizhu_player_utility(
                native_rewards[i, root_pid],
                player_id = root_pid,
                win_reward_weight = w,
            )
            np.testing.assert_allclose(
                got_u[0],
                expected_u,
                atol = 1e-12,
                rtol = 0.0,
                err_msg = f"Env {i} (w={w}): SearchRolloutSession reward diverged from native EnvBatch!",
            )


def test_route1_crn_shared_particles_and_horizon_bootstrap(tmp_path: Path) -> None:
    """Verify Route 1 shares CRN particles across Top-K actions, floors pruned tail, and supports Critic bootstrap."""
    marvel_ckpt, yomi_ckpt = _build_tiny_marvel_and_yomi(tmp_path, game_name = "doudizhu_tiny")
    pol = MarvelModel(checkpoint = str(marvel_ckpt), device = "cpu")
    belief = YomiBeliefModel.load_from_checkpoint(checkpoint = str(yomi_ckpt), device = "cpu", game = doudizhu_tiny)
    critic = CheckpointManager.load_model_from_checkpoint(
        marvel_ckpt,
        model_cls = CentralCritic,
        device = "cpu",
        model_kwargs = {"output_mode": "qvalue"},
        eval_mode = True,
        freeze_parameters = True,
    )
    qsvc = PendingPolicyQueryService(game = doudizhu_tiny, policy_model = pol)

    # Sample a non-forced root state in doudizhu_tiny
    envs = doudizhu_tiny.EnvBatch(1)
    sb = envs.reset(55)
    h = envs.advance_history_strs([""])
    while int(np.asarray(sb.player_ids)[0]) < 0:
        w = np.asarray(sb.available_actions.weights)[0]
        a = int(np.flatnonzero(w > 0)[0])
        tok = np.asarray(sb.available_actions.tokens)[:, a]
        sb = envs.step(doudizhu_tiny.actions_from_np(tok))
        h = envs.advance_history_strs(h)
    inf_s = str(doudizhu_tiny.infoset_str_from_history_strs(h)[0])
    root_pid = int(np.asarray(sb.player_ids)[0])
    pe = qsvc.evaluate_pending_policy(infoset_str = inf_s, pending_action = "")
    assert len(pe.action_strs) >= 3

    # Test Top-K pruning (max_actions=2) with pre-sampled CRN particles
    particles = [str(s.history_str) for s in belief.sample_determinized_histories(
        infoset_strs = [inf_s], num_samples = 4, temperature = 1.0, seed = 9,
    )[0]]
    est_full = RolloutActionValueEstimator(
        game = doudizhu_tiny,
        policy_model = pol,
        belief_model = belief,
        belief_temp = 1.0,
        rollout_temp = 0.0,
        rollout_budget = 8,
        particles_per_action = 4,
        max_actions = 2,
        top_p = 1.0,
        win_reward_weight = 0.5,
    )
    q_full = est_full.estimate_action_qvalues(
        infoset_str = inf_s,
        root_player_id = root_pid,
        pending_action = "",
        pending_eval = pe,
        seed = 123,
        belief_samples = particles,
    )
    assert set(q_full.keys()) == set(pe.action_strs)
    assert all(np.isfinite(v) for v in q_full.values())
    # Pruned actions must sit strictly below the evaluated actions by ~10.0
    sorted_vals = sorted(q_full.values(), reverse = True)
    assert sorted_vals[1] - sorted_vals[2] >= 9.0

    # Test truncated horizon + CentralCritic leaf bootstrap
    est_trunc = RolloutActionValueEstimator(
        game = doudizhu_tiny,
        policy_model = pol,
        belief_model = belief,
        belief_temp = 1.0,
        rollout_temp = 0.0,
        rollout_budget = 8,
        particles_per_action = 4,
        max_actions = 3,
        top_p = 0.98,
        win_reward_weight = 0.5,
        rollout_horizon = 3,
        critic_model = critic,
    )
    q_trunc = est_trunc.estimate_action_qvalues(
        infoset_str = inf_s,
        root_player_id = root_pid,
        pending_action = "",
        pending_eval = pe,
        seed = 123,
        belief_samples = particles,
    )
    assert set(q_trunc.keys()) == set(pe.action_strs)
    assert all(np.isfinite(v) for v in q_trunc.values())


def test_route2_symmetric_lookahead_eliminates_asymmetric_bias_and_runs_depths(tmp_path: Path) -> None:
    """Verify Route 2 evaluates ALL Top-K actions symmetrically with infoset-legal prior children across D=0,1,2."""
    marvel_ckpt, yomi_ckpt = _build_tiny_marvel_and_yomi(tmp_path, game_name = "doudizhu_tiny")
    pol = MarvelModel(checkpoint = str(marvel_ckpt), device = "cpu")
    belief = YomiBeliefModel.load_from_checkpoint(checkpoint = str(yomi_ckpt), device = "cpu", game = doudizhu_tiny)
    critic = CheckpointManager.load_model_from_checkpoint(
        marvel_ckpt,
        model_cls = CentralCritic,
        device = "cpu",
        model_kwargs = {"output_mode": "qvalue"},
        eval_mode = True,
        freeze_parameters = True,
    )
    qsvc = PendingPolicyQueryService(game = doudizhu_tiny, policy_model = pol)

    envs = doudizhu_tiny.EnvBatch(1)
    sb = envs.reset(88)
    h = envs.advance_history_strs([""])
    while int(np.asarray(sb.player_ids)[0]) < 0:
        w = np.asarray(sb.available_actions.weights)[0]
        a = int(np.flatnonzero(w > 0)[0])
        tok = np.asarray(sb.available_actions.tokens)[:, a]
        sb = envs.step(doudizhu_tiny.actions_from_np(tok))
        h = envs.advance_history_strs(h)
    inf_s = str(doudizhu_tiny.infoset_str_from_history_strs(h)[0])
    root_pid = int(np.asarray(sb.player_ids)[0])
    pe = qsvc.evaluate_pending_policy(infoset_str = inf_s, pending_action = "")
    particles = [str(s.history_str) for s in belief.sample_determinized_histories(
        infoset_strs = [inf_s], num_samples = 4, temperature = 1.0, seed = 7,
    )[0]]

    for depth in (0, 1, 2):
        eng = SymmetricCriticLookaheadEngine(
            game = doudizhu_tiny,
            policy_model = pol,
            belief_model = belief,
            critic_model = critic,
            device = "cpu",
            policy_query_service = qsvc,
            num_particles = 4,
            max_actions = 4,
            top_p = 0.99,
            lookahead_depth = depth,
            search_beta = 1.0,
            win_reward_weight = 0.5,
            seed = 19,
        )
        res = eng.search_with_particles(
            infoset_str = inf_s,
            pending_action = "",
            pending_eval = pe,
            root_player_id = root_pid,
            belief_histories = particles,
            seed = 19,
        )
        assert res.depth == depth
        assert res.num_particles == 4
        assert len(res.action_qvalues) == len(res.selected_actions)
        assert all(np.isfinite(v) for v in res.action_qvalues.values())
        assert abs(float(res.policy_prob.probs.sum().item()) - 1.0) < 1e-6

    # Symmetry regression check: with a constant Critic returning +1.0 for every non-terminal leaf,
    # ALL non-terminal Top-K actions MUST receive identical expected Q = +1.0 (zero asymmetric expansion drift),
    # so KL-anchored search MUST keep the exact base prior argmax!
    class _ConstCriticEst:
        def evaluate_histories_last_step_qvalues(self, *, history_rows: Any, pending_actions: Any = None, seed: int = 0) -> Any:
            n = len(history_rows)
            q = np.ones((n, 64, 3), dtype = np.float64)
            aw = np.ones((n, 64), dtype = np.float64)
            pids = np.zeros((n,), dtype = np.int64)
            return q, aw, pids

    eng_sym = SymmetricCriticLookaheadEngine(
        game = doudizhu_tiny,
        policy_model = pol,
        belief_model = belief,
        critic_model = critic,
        device = "cpu",
        policy_query_service = qsvc,
        critic_estimator = _ConstCriticEst(),  # type: ignore[arg-type]
        num_particles = 4,
        max_actions = 4,
        top_p = 1.0,
        lookahead_depth = 1,
        search_beta = 5.0,
        win_reward_weight = 0.5,
        seed = 19,
    )
    res_sym = eng_sym.search_with_particles(
        infoset_str = inf_s,
        pending_action = "",
        pending_eval = pe,
        root_player_id = root_pid,
        belief_histories = particles,
        seed = 19,
    )
    # No single action can win immediately on turn 0 of doudizhu_tiny, so ALL expanded Q values must be exactly 1.0
    for a_s, q_v in res_sym.action_qvalues.items():
        assert abs(q_v - 1.0) < 1e-9, f"Asymmetric Q drift detected on action {a_s}: {q_v}"
    prior_best = pe.action_strs[int(pe.logits.argmax().item())]
    assert res_sym.policy_prob.action_strs[0] == prior_best


def test_route3_cpp_endgame_exact_minimax_and_synthetic_bomb_decisions() -> None:
    """Verify C++ exact solver matches brute-force Python minimax (0.00 error) and handles bomb/win tradeoffs."""

    # 1. Brute-force reference minimax on doudizhu_tiny for w in {0.0, 0.5, 1.0}
    def _ref_minimax(h_str: str, pend: str, w: float, memo: dict[tuple[str, str], float]) -> float:
        key = (h_str, pend)
        if key in memo:
            return memo[key]
        env, sb = doudizhu_tiny.reconstruct_env(h_str, pending_action = pend, seed = 1)
        if sb.is_terminal:
            raw_l = float(sb.rewards[0])
            val = float(shape_doudizhu_player_utility(raw_l, player_id = 0, win_reward_weight = w))
            memo[key] = val
            return val
        pid = int(sb.player_id)
        is_max = (pid == 0)
        best = -1e18 if is_max else 1e18
        dec = doudizhu_tiny.parse_history_str(h_str, pend)
        a_strs_all = [str(s).strip() for s in dec.last_available_action_strs]
        w_all = np.asarray(dec.last_available_actions.weights, dtype = np.float64)
        valid_a = [a_strs_all[i] for i in np.flatnonzero(w_all > 0.0)]
        for idx_a, act in enumerate(sb.available_actions):
            env_c, _ = doudizhu_tiny.reconstruct_env(h_str, pending_action = pend, seed = 1)
            nxt = env_c.step(doudizhu_tiny.Action(act.tokens))
            if nxt.is_terminal:
                v = float(shape_doudizhu_player_utility(float(nxt.rewards[0]), player_id = 0, win_reward_weight = w))
            else:
                nxt_h = env_c.advance_history_str(h_str)
                nxt_p = "" if bool(act.is_commit) else valid_a[idx_a]
                v = _ref_minimax(nxt_h, nxt_p, w, memo)
            best = max(best, v) if is_max else min(best, v)
        memo[key] = best
        return best

    # Generate 8 real doudizhu_tiny endgame states (<= 10 remaining cards)
    endgames: list[str] = []
    envs = doudizhu_tiny.EnvBatch(1)
    rng = np.random.default_rng(2026)
    for seed_i in range(1, 30):
        if len(endgames) >= 8:
            break
        sb = envs.reset(seed_i)
        h = envs.advance_history_strs([""])
        while True:
            pids = np.asarray(sb.player_ids)
            weights = np.asarray(sb.available_actions.weights)
            tokens = np.asarray(sb.available_actions.tokens)
            commits = np.asarray(sb.available_actions.is_commit, dtype = bool)
            if pids[0] >= 0 and sum(count_remaining_cards_from_history_or_infoset(h[0])) <= 10:
                endgames.append(h[0])
                break
            legal = np.flatnonzero(weights[0] > 0)
            commit_legal = [int(k) for k in legal if commits[0, k]]
            pick = int(rng.choice(commit_legal if commit_legal else legal))
            sb = envs.step(doudizhu_tiny.actions_from_np(tokens[:, pick]))
            if bool(sb.is_terminal[0]):
                break
            h = envs.advance_history_strs(h)
    assert len(endgames) == 8

    for w in (0.0, 0.5, 1.0):
        res_cpp = doudizhu_tiny.solve_endgame_histories(endgames, "", w, 200000, 64, 4)
        for h_s, item in zip(endgames, res_cpp, strict = False):
            assert bool(item["solved"]), f"Failed to solve doudizhu_tiny endgame: {h_s}"
            pid = int(item["root_player"])
            ref_l = _ref_minimax(h_s, "", w, {})
            expected_root = ref_l if pid == 0 else (-0.5 * ref_l)
            got_root = float(max(item["action_values"]))
            assert abs(got_root - expected_root) < 1e-12, (
                f"w={w} pid={pid} mismatch: cpp={got_root} vs ref={expected_root} on {h_s}"
            )

    # 2. Synthetic full DouDiZhu forced-win + winning-bomb test:
    # Construct a real deal and play until Landlord has a 4-of-a-kind bomb + 1 single card (goes out in 2 moves,
    # unbeatable!), OR construct a canonical history directly:
    # Landlord holds '3333A' remaining, P1 holds 'K' remaining, P2 holds 'Q' remaining (Landlord to lead!).
    # Full DouDiZhu initial hands: L=17+3=20, P1=17, P2=17.
    # Let's construct a valid canonical full-deck history where only L has 3333A, P1 has K, P2 has Q!
    # Wait: even cleaner, verify via `solve_endgame_histories` on a valid reconstructed full DouDiZhu deal played down!
    # Let's construct a valid canonical 54-card deal directly:
    # Deck = 4x(3..2) + B + R = 54 cards.
    # Remaining: L={3333A}, P1={K}, P2={Q}. Played cleanly so each player played 15/16/16 cards via legal singles/pairs!
    # Actually `doudizhu_tiny` also has 4-of-a-kind bombs! Deck in tiny = 18 cards (Q,K,A,2 x4 + B + R).
    # In doudizhu_tiny (L=5+3=8, P1=5, P2=5):
    # Deal: L+QQQQA|P1+KKAA2|P2+KK22B|L+22R -> wait exact counts: Q:4, K:4, A:4, 2:4, B:1, R:1!
    # Check counts:
    #   L init = QQQQA + 22R = Q:4, A:1, 2:2, R:1 (8 cards)
    #   P1 init = KKAA2 = K:2, A:2, 2:1 (5 cards)
    #   P2 init = KK2AB -> let's count carefully:
    #   Q:4 -> L:4
    #   K:4 -> P1:2, P2:2
    #   A:4 -> L:1, P1:2, P2:1
    #   2:4 -> L:2, P1:1, P2:1
    #   B:1 -> P2:1
    #   R:1 -> L:1
    #   Total: L=8 (QQQQA + 22R), P1=5 (KKAA2), P2=5 (KKAB2).
    # Now play: L-22 | P1-PASS | P2-PASS | L-R | P1-PASS | P2-PASS (now L has QQQQA, P1 has KKAA2, P2 has KKAB2, L to lead!)
    # Wait: if L leads QQQQ (bomb!) -> nobody can beat QQQQ, L leads A -> L wins with 1 bomb!
    # If L leads QQQQA (4+1? no, 4+1 isn't legal; L leads A -> P1 plays 2 -> P2 plays B -> L can still bomb QQQQ!)
    # Better: L has QQQQK (and P1 has 2, P2 has A):
    #   Play down so L has QQQQA, P1 has 2, P2 has K -> wait if L leads A, P1 plays 2 and P1 WINS IMMEDIATELY!
    #   Whereas if L bombs QQQQ -> P1 PASS, P2 PASS -> L leads A -> L WINS WITH BOMB!
    # Even better: test BOTH:
    # (A) Guaranteed win where bombing doubles reward vs not bombing:
    #     L has QQQQ2 (remaining), P1 has K, P2 has K.
    #     - L plays 2 (no bomb) -> P1 PASS, P2 PASS -> L plays QQQQ (bomb!) -> still 1 bomb.
    #     - To compare 0 bombs vs 1 bomb on guaranteed win: L has BR + A (remaining), P1 has K, P2 has K!
    #       * Play BR (rocket, 1 bomb) -> PASS, PASS -> play A -> L WINS with 1 bomb (raw=+4, w=0.5 -> +3.0, w=1.0 -> +2.0)!
    #       * Play R (no bomb) -> PASS, PASS -> play B -> PASS, PASS -> play A -> L WINS with 0 bombs (raw=+2, w=0.5 -> +2.0, w=1.0 -> +2.0)!
    #       LET'S BUILD THAT EXACT STATE IN doudizhu_tiny!
    #   Deck (18 cards): Q:4, K:4, A:4, 2:4, B:1, R:1
    #   L = QQQQA (5) + 2BR (3) = QQQQA2BR (8 cards)
    #   P1 = KKA22 (5) -> wait counts: K:2, A:1, 2:2
    #   P2 = KKAA2 (5) -> K:2, A:2, 2:1
    #   Check deck: Q=4, K=4, A=1+1+2=4, 2=1+2+1=4, B=1, R=1 -> EXACT 18 cards!
    #   Moves to leave L={A, B, R}, P1={K}, P2={K}:
    #     L-QQQQ (wait don't bomb yet -> play QQQ2 so 0 bombs? L has QQQQ2 -> play QQQ2? 3+1 is legal!)
    #     L-QQQ2 | P1-PASS | P2-PASS | L-Q | P1-2 | P2-PASS | L-PASS | P1-A | P2-2 | L-PASS | P1-2 | P2-PASS | L-PASS | P1-K | P2-A | L-PASS | P1-PASS | P2-A | L-PASS | P1-PASS | P2-K
    #     Wait check P1 hand after P1-2, P1-A, P1-2, P1-K -> P1 has K left!
    #     Check P2 hand after P2-2, P2-A, P2-A, P2-K -> P2 has K left!
    #     And last play was P2-K -> L must beat K (with A, B, R, or BR) or PASS (then P1 plays K and wins? No, P1 has K, P2 has K).
    #     So after P2-K, let L play A? Wait if L plays B -> P1 PASS, P2 PASS -> L plays R -> PASS, PASS -> L plays A -> WIN (0 bombs, raw=+2)!
    #     If L plays BR (rocket!) -> P1 PASS, P2 PASS -> L plays A -> WIN (1 bomb, raw=+4)!
    h_bomb_win = (
        "L+QQQQA|P1+KKA22|P2+KKAA2|L+2BR|"
        "L-QQQ2|P1-PASS|P2-PASS|"
        "L-Q|P1-2|P2-PASS|L-PASS|"
        "P1-A|P2-2|L-PASS|P1-PASS|"
        "P2-AA|L-PASS|P1-PASS|"
        "P2-K|L-PASS|P1-2|P2-PASS|L-PASS|P1-K|P2-PASS"
    )
    # Wait check cards left after that sequence:
    # L played: QQQ2, Q -> left: A, B, R (3 cards).
    # P1 played: 2, A, 2, K -> left: K (1 card).
    # P2 played: 2, AA, K -> left: K (1 card).
    # Current trick: P1 played K, P2 passed, so L is to act against single K!
    # Options for L:
    #  - BR (rocket): beats K, 1 bomb -> P1 PASS, P2 PASS -> L plays A -> L wins with +4!
    #  - B (single): beats K, 0 bombs -> P1 PASS, P2 PASS -> L plays R (0 bombs) -> PASS, PASS -> L plays A -> L wins with +2!
    #  - A (single): beats K, 0 bombs -> P1 PASS, P2 PASS -> L plays BR -> wins with +4! (Wait L could ALSO bomb later after A or B!
    #    That's right — optimal minimax after A still plays BR for +4! To test strictly non-bombing vs bombing,
    #    test a GUARANTEED LOSS where Landlord has BR+Q vs P1={A} and P1 leads A -> if L passes, P1 wins immediately with 0 bombs (-2);
    #    if L rockets BR, P1 PASS, P2 PASS, L leads Q, P1 beats with A? No, P1 already played A and won? Wait if P1 has AA and leads A,
    #    if L passes P1 plays A and wins (-2); if L rockets BR, P1 PASS, P2 PASS, L leads Q, P1 plays A and wins (-4)!)
    # Let's verify BOTH:
    # Case 1 (Forced win with rocket doubles under w=0.0/0.5):
    res_w0 = doudizhu_tiny.solve_endgame_histories([h_bomb_win], "", 0.0, 100000, 64, 2)[0]
    res_w05 = doudizhu_tiny.solve_endgame_histories([h_bomb_win], "", 0.5, 100000, 64, 2)[0]
    res_w1 = doudizhu_tiny.solve_endgame_histories([h_bomb_win], "", 1.0, 100000, 64, 2)[0]
    assert res_w0["solved"] and res_w05["solved"] and res_w1["solved"]
    vals_w0 = dict(zip(res_w0["action_strs"], res_w0["action_values"]))
    vals_w05 = dict(zip(res_w05["action_strs"], res_w05["action_values"]))
    vals_w1 = dict(zip(res_w1["action_strs"], res_w1["action_values"]))
    # Under w=0.0, optimal winning with rocket = +4.0, whereas passing loses (-2.0)
    assert abs(vals_w0["BR"] - 4.0) < 1e-9
    assert vals_w0["PASS"] < 0.0
    # Under w=0.5, rocket win = 0.5*4 + 0.5*2 = +3.0
    assert abs(vals_w05["BR"] - 3.0) < 1e-9
    # Under w=1.0 (pure win/loss), rocket win == non-rocket win == +2.0
    assert abs(vals_w1["BR"] - 2.0) < 1e-9
    assert abs(vals_w1["R"] - 2.0) < 1e-9

    # Case 2 (Guaranteed loss bomb-avoidance):
    # Deck (18): Q:4, K:4, A:4, 2:4, B:1, R:1
    # L = QQQKA + ABR (8), P1 = QKK22 (5), P2 = KAA22 (5)
    # After L-QQ | P1-KK | P2-22 | L-PASS | P1-PASS | P2-A | L-PASS | P1-2 | P2-PASS | L-PASS | P1-Q | P2-K:
    #   L holds {Q, K, A, A, B, R} (6 cards), P1 holds {2} (1 card), P2 holds {A} (1 card), facing P2-K!
    #   - If L plays PASS -> P1 plays 2 and wins (0 bombs, raw L = -2.0, w=0.5 -> -2.0).
    #   - If L plays BR   -> P1 PASS, P2 PASS -> L still has {Q, K, A, A} and CANNOT go out before playing a single
    #                        that P1 beats with 2 -> L loses with 1 bomb (raw L = -4.0, w=0.5 -> -3.0)!
    h_bomb_loss = (
        "L+QQQKA|P1+QKK22|P2+KAA22|L+ABR|"
        "L-QQ|P1-KK|P2-22|L-PASS|P1-PASS|"
        "P2-A|L-PASS|P1-2|P2-PASS|L-PASS|"
        "P1-Q|P2-K"
    )
    loss_w0 = doudizhu_tiny.solve_endgame_histories([h_bomb_loss], "", 0.0, 100000, 64, 2)[0]
    loss_w05 = doudizhu_tiny.solve_endgame_histories([h_bomb_loss], "", 0.5, 100000, 64, 2)[0]
    assert loss_w0["solved"] and loss_w05["solved"]
    lvals_w0 = dict(zip(loss_w0["action_strs"], loss_w0["action_values"]))
    lvals_w05 = dict(zip(loss_w05["action_strs"], loss_w05["action_values"]))
    assert abs(lvals_w0["PASS"] - (-2.0)) < 1e-9
    assert abs(lvals_w0["BR"] - (-4.0)) < 1e-9
    assert lvals_w0["PASS"] > lvals_w0["BR"]
    assert abs(lvals_w05["PASS"] - (-2.0)) < 1e-9
    assert abs(lvals_w05["BR"] - (-3.0)) < 1e-9
    assert lvals_w05["PASS"] > lvals_w05["BR"]

    # 3. Particle deduplication produces exact weighted mean
    uniq, wts = EndgameExactSearchEngine.deduplicate_weighted_histories([h_bomb_win, h_bomb_loss, h_bomb_win, h_bomb_win])
    assert uniq == [h_bomb_win, h_bomb_loss]
    np.testing.assert_allclose(wts, np.array([0.75, 0.25]), atol = 1e-12)


def test_eval_kagami_vs_marvel_all_routes_gating_opponent_and_fp32_precision(tmp_path: Path) -> None:
    """End-to-end verification of all 4 new routines, gating, opponent ckpt, telemetry, and FP32 precision guard."""
    marvel_ckpt, yomi_ckpt = _build_tiny_marvel_and_yomi(tmp_path, game_name = "doudizhu_tiny")
    # Make a second distinct checkpoint path to exercise the separate opponent_policy branch
    opp_ckpt = tmp_path / "opp_copy.pt"
    opp_ckpt.write_bytes(marvel_ckpt.read_bytes())

    # Deliberately set caller matmul precision to "medium" to verify try/finally locks "high" and restores cleanly!
    orig_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("medium")
    try:
        # 1. Route 1: rollout-crn with top1 gating + distinct opponent + single-call latency measurement
        res_r1 = evaluate_kagami_vs_marvel(
            policy_checkpoint = marvel_ckpt,
            opponent_checkpoint = opp_ckpt,
            belief_checkpoint = yomi_ckpt,
            game_name = "doudizhu_tiny",
            device = "cpu",
            routine = "rollout-crn",
            num_deals = 2,
            batch_size = 2,
            seed = 20261201,
            search_budget = 2,
            search_beta = 1.0,
            win_reward_weight = 0.5,
            max_actions = 3,
            trigger_top1_thresh = 0.99,
            measure_single_latency = 2,
            dump_divergences = 4,
        )
        assert res_r1.num_deals == 2
        assert res_r1.matmul_precision == "high"
        assert res_r1.total_decision_moves > 0
        assert res_r1.search_calls > 0
        assert res_r1.single_call_samples > 0
        assert res_r1.single_call_mean_ms > 0.0
        assert torch.get_float32_matmul_precision() == "medium"

        # 2. Route 2: critic-lookahead (depth=1) with w=0.0 ablation
        res_r2 = evaluate_kagami_vs_marvel(
            policy_checkpoint = marvel_ckpt,
            belief_checkpoint = yomi_ckpt,
            game_name = "doudizhu_tiny",
            device = "cpu",
            routine = "critic-lookahead",
            num_deals = 2,
            batch_size = 2,
            seed = 20261201,
            search_budget = 2,
            lookahead_depth = 1,
            win_reward_weight = 0.0,
            max_actions = 3,
        )
        assert res_r2.search_calls > 0
        assert res_r2.win_reward_weight == 0.0
        assert res_r2.matmul_precision == "high"

        # 3. Route 3: endgame-exact (triggers only <= 12 cards on tiny, skips earlier phase!)
        res_r3 = evaluate_kagami_vs_marvel(
            policy_checkpoint = marvel_ckpt,
            belief_checkpoint = yomi_ckpt,
            game_name = "doudizhu_tiny",
            device = "cpu",
            routine = "endgame-exact",
            num_deals = 3,
            batch_size = 3,
            seed = 20261201,
            search_budget = 4,
            endgame_cards_thresh = 12,
            endgame_aggregation = "expected",
            endgame_threads = 2,
            win_reward_weight = 0.5,
        )
        assert res_r3.endgame_search_calls > 0
        assert res_r3.midgame_search_calls == 0
        assert res_r3.skipped_phase_calls > 0
        assert res_r3.endgame_exact_solve_rate > 0.99

        # 4. Hybrid (midgame critic-lookahead + endgame exact)
        res_hyb = evaluate_kagami_vs_marvel(
            policy_checkpoint = marvel_ckpt,
            belief_checkpoint = yomi_ckpt,
            game_name = "doudizhu_tiny",
            device = "cpu",
            routine = "hybrid",
            hybrid_midgame_routine = "critic-lookahead",
            num_deals = 3,
            batch_size = 3,
            seed = 20261201,
            search_budget = 2,
            endgame_budget = 4,
            endgame_cards_thresh = 12,
            endgame_threads = 2,
            trigger_top1_thresh = 0.99,
            win_reward_weight = 0.5,
        )
        assert res_hyb.midgame_search_calls > 0
        assert res_hyb.endgame_search_calls > 0
        assert res_hyb.search_calls == res_hyb.midgame_search_calls + res_hyb.endgame_search_calls
        assert 0.0 <= res_hyb.search_trigger_rate <= 1.0
    finally:
        torch.set_float32_matmul_precision(orig_prec)


def test_cross_infoset_batching_parity_and_multiworker_sharding(tmp_path: Path) -> None:
    """Verify Route 2 & Route 3 cross-infoset batching matches single-item calls and multi-worker sharding is deterministic."""
    marvel_ckpt, yomi_ckpt = _build_tiny_marvel_and_yomi(tmp_path, game_name = "doudizhu_tiny")
    pol = MarvelModel(checkpoint = str(marvel_ckpt), device = "cpu")
    belief = YomiBeliefModel.load_from_checkpoint(checkpoint = str(yomi_ckpt), device = "cpu", game = doudizhu_tiny)
    critic = CheckpointManager.load_model_from_checkpoint(
        marvel_ckpt,
        model_cls = CentralCritic,
        device = "cpu",
        model_kwargs = {"output_mode": "qvalue"},
        eval_mode = True,
        freeze_parameters = True,
    )
    qsvc = PendingPolicyQueryService(game = doudizhu_tiny, policy_model = pol)

    # Collect 4 distinct non-forced endgame states on doudizhu_tiny
    infs: list[str] = []
    pids: list[int] = []
    envs = doudizhu_tiny.EnvBatch(1)
    rng = np.random.default_rng(31415)
    for s_i in range(1, 40):
        if len(infs) >= 4:
            break
        sb = envs.reset(s_i)
        h = envs.advance_history_strs([""])
        while True:
            p_arr = np.asarray(sb.player_ids)
            w_arr = np.asarray(sb.available_actions.weights)
            t_arr = np.asarray(sb.available_actions.tokens)
            c_arr = np.asarray(sb.available_actions.is_commit, dtype = bool)
            legal = np.flatnonzero(w_arr[0] > 0)
            if p_arr[0] >= 0 and legal.size >= 2 and sum(count_remaining_cards_from_history_or_infoset(h[0])) <= 11:
                inf_s = str(doudizhu_tiny.infoset_str_from_history_strs(h)[0])
                try:
                    doudizhu_tiny.parse_infoset_str(inf_s, "")
                    infs.append(inf_s)
                    pids.append(int(p_arr[0]))
                    break
                except Exception:
                    pass
            commit_legal = [int(k) for k in legal if c_arr[0, k]]
            pick = int(rng.choice(commit_legal if commit_legal else legal))
            sb = envs.step(doudizhu_tiny.actions_from_np(t_arr[:, pick]))
            if bool(sb.is_terminal[0]):
                break
            h = envs.advance_history_strs(h)
    assert len(infs) == 4

    pe_and_pids = qsvc.evaluate_pending_policies_batch(infoset_strs = infs, pending_actions = [""] * 4)
    pes = [x[0] for x in pe_and_pids]
    root_pids = [x[1] for x in pe_and_pids]
    particles_batch = [
        [str(s.history_str) for s in row]
        for row in belief.sample_determinized_histories(infoset_strs = infs, num_samples = 4, temperature = 1.0, seed = 99)
    ]
    seeds = [100 + i for i in range(4)]

    # 1. Route 3 exact parity: solve_batch_with_particles == solve_with_particles (100% bit-exact!)
    eg_eng = EndgameExactSearchEngine(
        game = doudizhu_tiny,
        policy_model = pol,
        belief_model = belief,
        critic_model = critic,
        device = "cpu",
        policy_query_service = qsvc,
        num_particles = 4,
        win_reward_weight = 0.5,
        aggregation = "kl_anchored",
        search_beta = 2.0,
        max_nodes = 150000,
        num_threads = 2,
        seed = 42,
    )
    eg_seq = [
        eg_eng.solve_with_particles(
            infoset_str = infs[i],
            pending_action = "",
            pending_eval = pes[i],
            root_player_id = root_pids[i],
            belief_histories = particles_batch[i],
            seed = seeds[i],
        )
        for i in range(4)
    ]
    eg_bat = eg_eng.solve_batch_with_particles(
        infoset_strs = infs,
        pending_actions = [""] * 4,
        pending_evals = pes,
        root_player_ids = root_pids,
        belief_histories_batch = particles_batch,
        seeds = seeds,
    )
    for i in range(4):
        assert eg_bat[i].solved_weight_fraction == eg_seq[i].solved_weight_fraction
        assert eg_bat[i].total_nodes == eg_seq[i].total_nodes
        assert eg_bat[i].policy_prob.action_strs == eg_seq[i].policy_prob.action_strs
        for a_k, v_seq in eg_seq[i].action_values.items():
            assert abs(eg_bat[i].action_values[a_k] - v_seq) < 1e-12

    # 2. Route 2 parity across depths 0, 1, 2
    for depth in (0, 1, 2):
        la_eng = SymmetricCriticLookaheadEngine(
            game = doudizhu_tiny,
            policy_model = pol,
            belief_model = belief,
            critic_model = critic,
            device = "cpu",
            policy_query_service = qsvc,
            num_particles = 4,
            max_actions = 4,
            top_p = 0.98,
            lookahead_depth = depth,
            search_beta = 1.0,
            win_reward_weight = 0.5,
            seed = 42,
        )
        la_seq = [
            la_eng.search_with_particles(
                infoset_str = infs[i],
                pending_action = "",
                pending_eval = pes[i],
                root_player_id = root_pids[i],
                belief_histories = particles_batch[i],
                seed = seeds[i],
            )
            for i in range(4)
        ]
        la_bat = la_eng.search_batch_with_particles(
            infoset_strs = infs,
            pending_actions = [""] * 4,
            pending_evals = pes,
            root_player_ids = root_pids,
            belief_histories_batch = particles_batch,
            seeds = seeds,
        )
        for i in range(4):
            assert la_bat[i].selected_actions == la_seq[i].selected_actions
            assert la_bat[i].policy_prob.action_strs[0] == la_seq[i].policy_prob.action_strs[0]
            for a_k, q_seq in la_seq[i].action_qvalues.items():
                assert abs(la_bat[i].action_qvalues[a_k] - q_seq) < 1e-4

    # 3. Multi-worker sharding determinism & devices list parsing
    res_mp1 = evaluate_kagami_vs_marvel(
        policy_checkpoint = marvel_ckpt,
        belief_checkpoint = yomi_ckpt,
        game_name = "doudizhu_tiny",
        devices = "cpu,cpu",
        routine = "endgame-exact",
        num_deals = 4,
        batch_size = 2,
        seed = 20261201,
        search_budget = 4,
        endgame_cards_thresh = 12,
        endgame_threads = 2,
        num_workers = 2,
    )
    res_mp2 = evaluate_kagami_vs_marvel(
        policy_checkpoint = marvel_ckpt,
        belief_checkpoint = yomi_ckpt,
        game_name = "doudizhu_tiny",
        devices = "cpu,cpu",
        routine = "endgame-exact",
        num_deals = 4,
        batch_size = 2,
        seed = 20261201,
        search_budget = 4,
        endgame_cards_thresh = 12,
        endgame_threads = 2,
        num_workers = 2,
    )
    assert res_mp1.num_deals == 4
    assert res_mp1.config["num_workers"] == 2
    assert res_mp1.matmul_precision == "high"
    assert res_mp1.role_avg_win_rate.mean == res_mp2.role_avg_win_rate.mean
    assert res_mp1.role_avg_avg_gain.mean == res_mp2.role_avg_avg_gain.mean
    assert res_mp1.endgame_search_calls == res_mp2.endgame_search_calls
    assert res_mp1.endgame_exact_solve_rate == res_mp2.endgame_exact_solve_rate
