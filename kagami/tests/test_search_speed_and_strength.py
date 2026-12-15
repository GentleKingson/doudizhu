"""Tests for Kagami search lossless speedups (dedup, shared prefill, TPU buckets) and role-aware routing."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import nanopokerlib as npl
from kagami.search.pending_policy import PendingPolicyEval
from kagami.search.rollout_session import _ROLLOUT_TPU_B_BUCKETS
from kagami.search.rollout_value_estimator import RolloutActionValueEstimator
from kagami.search.value_estimator import PolicyActionValueEstimator
from marvel.model.cache import KVCache
from scripts.eval_kagami_vs_marvel import SingleProcessKagamiSearcher, decide_search_trigger


class _CountingFakeSession:
    """Deterministic fake rollout session that records how many trajectories were executed."""

    def __init__(self) -> None:
        self.total_rows_executed = 0

    def rollout_selected_action_rows(
        self,
        *,
        root_history_strs: list[str],
        pending_action: str,
        action_token_rows: np.ndarray,
        seed: int,
        particle_ids: list[int] | None = None,
    ) -> np.ndarray:
        del pending_action, seed, particle_ids
        self.total_rows_executed += len(root_history_strs)
        # Deterministic reward purely a function of (history_str, action_token_row[2])
        out = np.zeros(len(root_history_strs), dtype = np.float64)
        for i, (h, tok) in enumerate(zip(root_history_strs, action_token_rows)):
            out[i] = (len(h) * 0.13) + (int(tok[2]) * 0.07)
        return out

    def rollout_multi_root_rows(
        self,
        *,
        root_history_strs: list[str],
        pending_actions: list[str],
        root_player_ids: list[int],
        action_token_rows: np.ndarray,
        seed: int,
        particle_ids: list[int] | None = None,
    ) -> np.ndarray:
        del pending_actions, root_player_ids, seed, particle_ids
        self.total_rows_executed += len(root_history_strs)
        out = np.zeros(len(root_history_strs), dtype = np.float64)
        for i, (h, tok) in enumerate(zip(root_history_strs, action_token_rows)):
            out[i] = (len(h) * 0.13) + (int(tok[2]) * 0.07)
        return out


def test_greedy_rollout_deduplicates_duplicate_particles_with_exact_weighted_mean() -> None:
    est = PolicyActionValueEstimator(
        game = npl.doudizhu,
        policy_model = object(),  # type: ignore[arg-type]
        rollout_temp = 0.0,
    )
    fake_session = _CountingFakeSession()
    est._rollout_sessions[0] = fake_session  # type: ignore[assignment]

    # 8 particles containing only 3 unique histories (weights: 4/8, 3/8, 1/8)
    samples = ["hist_a", "hist_a", "hist_a", "hist_a", "hist_bb", "hist_bb", "hist_bb", "hist_ccc"]
    tokens = np.array([[2, 5, 10, 0, 0], [2, 5, 20, 0, 0]], dtype = np.int64)

    q = est.estimate_policy_action_values_batch(
        root_player_id = 0,
        pending_action = "",
        action_strs = ["A1", "A2"],
        action_token_rows = tokens,
        rollout_counts = [8, 8],
        belief_samples = samples,
        seed = 42,
    )
    # Must execute only 3 unique particles * 2 actions = 6 rows (NOT 16!)
    assert fake_session.total_rows_executed == 6

    # Exact weighted mean must match full 8-particle average bit-for-bit
    exp_a1 = (4 * (len("hist_a") * 0.13 + 10 * 0.07) + 3 * (len("hist_bb") * 0.13 + 10 * 0.07) + 1 * (len("hist_ccc") * 0.13 + 10 * 0.07)) / 8.0
    exp_a2 = (4 * (len("hist_a") * 0.13 + 20 * 0.07) + 3 * (len("hist_bb") * 0.13 + 20 * 0.07) + 1 * (len("hist_ccc") * 0.13 + 20 * 0.07)) / 8.0
    assert q["A1"] == pytest.approx(exp_a1, abs = 1e-12)
    assert q["A2"] == pytest.approx(exp_a2, abs = 1e-12)


def test_batched_rollout_estimator_deduplicates_greedy_particles() -> None:
    ro = RolloutActionValueEstimator(
        game = npl.doudizhu,
        policy_model = object(),
        belief_model = object(),
        belief_temp = 1.0,
        rollout_temp = 0.0,
        rollout_budget = 16,
        particles_per_action = 4,
        max_actions = 2,
    )
    fake_session = _CountingFakeSession()
    ro._value_estimator._rollout_sessions[0] = fake_session  # type: ignore[assignment]

    tokens = np.array([[2, 5, 10, 0, 0], [2, 5, 20, 0, 0]], dtype = np.int64)
    pe = PendingPolicyEval(
        action_strs = ["A1", "A2"],
        is_commit = [True, True],
        action_token_rows = tokens,
        logits = torch.tensor([0.5, 0.4]),
    )
    q_list = ro.estimate_action_qvalues_batch(
        infoset_strs = ["inf0", "inf1"],
        root_player_ids = [0, 0],
        pending_actions = ["", ""],
        pending_evals = [pe, pe],
        seeds = [1, 2],
        belief_samples_batch = [
            ["h1", "h1", "h1", "h2"],  # 2 unique
            ["h3", "h3", "h3", "h3"],  # 1 unique
        ],
    )
    # Only (2 + 1) * 2 actions = 6 trajectories instead of (4 + 4) * 2 = 16!
    assert fake_session.total_rows_executed == 6
    exp0_a1 = (3 * (len("h1") * 0.13 + 10 * 0.07) + 1 * (len("h2") * 0.13 + 10 * 0.07)) / 4.0
    assert q_list[0]["A1"] == pytest.approx(exp0_a1, abs = 1e-12)


def test_kv_cache_copy_from_indexed_and_small_tpu_buckets() -> None:
    assert 32 in _ROLLOUT_TPU_B_BUCKETS and 64 in _ROLLOUT_TPU_B_BUCKETS

    src = KVCache(2, 6, max_ctx_len = 16, num_heads = 2, head_dim = 4, dtype = torch.float32, device = "cpu")
    dst = KVCache(2, 12, max_ctx_len = 16, num_heads = 2, head_dim = 4, dtype = torch.float32, device = "cpu")
    src.key_cache[0].copy_(torch.arange(src.key_cache[0].numel(), dtype = torch.float32).view_as(src.key_cache[0]))
    src.value_cache[1].copy_(torch.arange(src.value_cache[1].numel(), dtype = torch.float32).view_as(src.value_cache[1]) + 100.0)
    src._seq_lens.copy_(torch.tensor([3, 3, 3, 5, 5, 5]))
    src._position_ids.copy_(torch.tensor([3, 3, 3, 5, 5, 5]))

    # Expand 2 unique histories (3 players each) -> 4 trajectories (each repeated twice)
    idx = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5], dtype = torch.long)
    dst.copy_from_indexed(src, idx)

    assert torch.equal(dst.key_cache[0][0:3], src.key_cache[0][0:3])
    assert torch.equal(dst.key_cache[0][3:6], src.key_cache[0][0:3])
    assert torch.equal(dst.value_cache[1][6:9], src.value_cache[1][3:6])
    assert torch.equal(dst.value_cache[1][9:12], src.value_cache[1][3:6])
    assert dst._seq_lens.tolist() == [3, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5]


def test_role_aware_trigger_routing_and_margin_gating() -> None:
    # Landlord (pid=0) uses tighter endgame threshold (16) while Peasant (pid=1) uses 22
    kind_ll, reason_ll = decide_search_trigger(
        routine = "hybrid",
        player_id = 0,
        tot_rem = 20,
        min_rem = 6,
        top1_prob = 0.50,
        top1_margin = 0.10,
        trigger_top1_thresh = 0.65,
        trigger_margin_thresh = 0.25,
        endgame_cards_thresh = 22,
        landlord_endgame_cards_thresh = 16,
        endgame_min_player_cards = 0,
        endgame_trigger_top1_thresh = 0.95,
    )
    assert kind_ll == "midgame"

    kind_pe, _ = decide_search_trigger(
        routine = "hybrid",
        player_id = 1,
        tot_rem = 20,
        min_rem = 6,
        top1_prob = 0.50,
        top1_margin = 0.10,
        trigger_top1_thresh = 0.65,
        trigger_margin_thresh = 0.25,
        endgame_cards_thresh = 22,
        landlord_endgame_cards_thresh = 16,
        endgame_min_player_cards = 0,
        endgame_trigger_top1_thresh = 0.95,
    )
    assert kind_pe == "endgame"

    # Wide top1-top2 margin skips midgame search even when top1 < 0.65
    kind_skip, reason_skip = decide_search_trigger(
        routine = "hybrid",
        player_id = 1,
        tot_rem = 34,
        min_rem = 10,
        top1_prob = 0.58,
        top1_margin = 0.40,
        trigger_top1_thresh = 0.65,
        trigger_margin_thresh = 0.25,
        endgame_cards_thresh = 22,
        landlord_endgame_cards_thresh = 16,
        endgame_min_player_cards = 0,
        endgame_trigger_top1_thresh = 0.95,
    )
    assert kind_skip is None and reason_skip == "confident"

    # High-confidence endgame (top1 >= 0.95) skips endgame solve
    kind_eg_skip, reason_eg_skip = decide_search_trigger(
        routine = "hybrid",
        player_id = 1,
        tot_rem = 14,
        min_rem = 4,
        top1_prob = 0.97,
        top1_margin = 0.94,
        trigger_top1_thresh = 0.65,
        trigger_margin_thresh = 0.25,
        endgame_cards_thresh = 22,
        landlord_endgame_cards_thresh = 16,
        endgame_min_player_cards = 0,
        endgame_trigger_top1_thresh = 0.95,
    )
    assert kind_eg_skip is None and reason_eg_skip == "confident"


def test_single_process_searcher_accepts_role_params_and_max_wall_ms() -> None:
    policy_pt = _REPO_ROOT / "runs/compshare_4x4090_p2b_yomi21_release/export/policy.pt"
    yomi_pt = _REPO_ROOT / "runs/compshare_4x4090_p2b_yomi21_release/export/yomi.pt"
    if not (policy_pt.exists() and yomi_pt.exists()):
        pytest.skip("Release policy.pt/yomi.pt not present.")

    searcher = SingleProcessKagamiSearcher(
        game = npl.doudizhu,
        policy_checkpoint = policy_pt,
        belief_checkpoint = yomi_pt,
        device = torch.device("cpu"),
        routine = "hybrid",
        hybrid_midgame_routine = "rollout-crn",
        search_budget = 4,
        max_actions = 3,
        top_p = 0.88,
        greedy_q = False,
        search_beta = 2.5,
        landlord_search_beta = 1.5,
        landlord_endgame_cards_thresh = 16,
        landlord_endgame_beta = 1.2,
        endgame_cards_thresh = 22,
        endgame_budget = 8,
        endgame_beta = 2.0,
        endgame_use_critic_fallback = False,
        force_one_move_win = True,
        max_wall_ms = 0.0001,  # tiny deadline -> forces clean immediate prior fallback!
    )
    # Build one real opening infoset and confirm max_wall_ms fallback returns a valid legal move cleanly
    game = npl.doudizhu
    env = game.EnvBatch(1)
    sb = env.reset(2026)
    hist = env.advance_history_strs([""])
    while int(np.asarray(sb.player_ids)[0]) < 0:
        sb = env.step(game.actions_from_np(np.asarray(sb.available_actions.tokens)[:, 0]))
        hist = env.advance_history_strs(hist)
    inf_str = game.format_infoset_strs([game.parse_history_str(hist[0])])[0]
    legal_strs = {str(s).strip() for s in game.parse_infoset_str(inf_str, "").last_available_action_strs}

    chosen = searcher.choose_action_str(inf_str)
    assert chosen in legal_strs
