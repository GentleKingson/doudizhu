"""Tests for PolicyControlConfig integration and asymmetric table evaluation in marvel.eval.arena."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import nanopokerlib as npl
from marvel.config import ModelConfig, TrainConfig
from marvel.eval.arena import (
    MarvelCheckpointPolicy,
    UniformLegalPolicy,
    evaluate_asymmetric_table,
    evaluate_head_to_head,
)
from marvel.model import Agent
from marvel.policy_controls import PolicyControlConfig


def _tiny_agent(seed: int = 7) -> Agent:
    torch.manual_seed(seed)
    cfg = TrainConfig(
        game_name = "doudizhu",
        action_encoder_mode = "vocab",
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 32,
            feature_dim = 48,
            decoder_layers = 1,
            decoder_heads = 4,
            state_layers = 1,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    return Agent(cfg).eval()


def test_default_policy_controls_none_matches_legacy_greedy_exact() -> None:
    agent = _tiny_agent(11)
    p_legacy = MarvelCheckpointPolicy(name = "legacy", agent = agent, device = "cpu", action_temp = 0.0)
    p_ctrl = MarvelCheckpointPolicy(
        name = "ctrl_off",
        agent = agent,
        device = "cpu",
        action_temp = 0.0,
        policy_controls = PolicyControlConfig(force_one_move_win = False, sampling_mode = "greedy"),
    )
    opp = UniformLegalPolicy("rand")
    r1 = evaluate_head_to_head(left_policy = p_legacy, right_policy = opp, num_deals = 6, batch_size = 6, seed = 101)
    r2 = evaluate_head_to_head(left_policy = p_ctrl, right_policy = opp, num_deals = 6, batch_size = 6, seed = 101)
    assert r1.role_avg_win_rate.mean == pytest.approx(r2.role_avg_win_rate.mean)
    assert r1.role_avg_avg_gain.mean == pytest.approx(r2.role_avg_avg_gain.mean)


def test_force_one_move_win_achieves_100_percent_omw_even_on_untrained_agent() -> None:
    agent = _tiny_agent(23)
    policy = MarvelCheckpointPolicy(
        name = "guarded",
        agent = agent,
        device = "cpu",
        policy_controls = PolicyControlConfig(
            force_one_move_win = True,
            sampling_mode = "bounded_regret",
            min_prob_ratio = 0.65,
            top_k = 3,
        ),
    )
    opp = UniformLegalPolicy("rand")
    res = evaluate_head_to_head(
        left_policy = policy,
        right_policy = opp,
        num_deals = 12,
        batch_size = 12,
        seed = 2026,
    )
    assert res.telemetry is not None
    assert res.telemetry["left_omw_all_opps"] >= 1
    assert res.telemetry["left_one_move_win_rate_all"] == pytest.approx(1.0)
    if res.telemetry["left_omw_nontrivial_opps"] > 0:
        assert res.telemetry["left_one_move_win_rate"] == pytest.approx(1.0)


def test_bounded_regret_is_deterministic_for_same_seed() -> None:
    agent = _tiny_agent(31)
    cfg = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "bounded_regret",
        min_prob_ratio = 0.50,
        top_k = 4,
        action_temp = 1.0,
    )
    p1 = MarvelCheckpointPolicy(name = "s1", agent = agent, device = "cpu", policy_controls = cfg)
    p2 = MarvelCheckpointPolicy(name = "s2", agent = agent, device = "cpu", policy_controls = cfg)
    opp = UniformLegalPolicy("rand")
    r1 = evaluate_head_to_head(left_policy = p1, right_policy = opp, num_deals = 8, batch_size = 8, seed = 777)
    r2 = evaluate_head_to_head(left_policy = p2, right_policy = opp, num_deals = 8, batch_size = 8, seed = 777)
    assert r1.as_landlord_avg_gain.mean == pytest.approx(r2.as_landlord_avg_gain.mean)
    assert r1.as_peasants_avg_gain.mean == pytest.approx(r2.as_peasants_avg_gain.mean)


def test_evaluate_asymmetric_table_runs_distinct_peasant_seats() -> None:
    a_ll = _tiny_agent(1)
    a_p1 = _tiny_agent(2)
    a_p2 = _tiny_agent(3)
    res = evaluate_asymmetric_table(
        landlord_policy = MarvelCheckpointPolicy(
            name = "ll", agent = a_ll, device = "cpu", policy_controls = PolicyControlConfig(force_one_move_win = True)
        ),
        peasant1_policy = MarvelCheckpointPolicy(
            name = "p1", agent = a_p1, device = "cpu", policy_controls = PolicyControlConfig(force_one_move_win = True)
        ),
        peasant2_policy = MarvelCheckpointPolicy(
            name = "p2", agent = a_p2, device = "cpu", policy_controls = PolicyControlConfig(force_one_move_win = True)
        ),
        num_deals = 8,
        batch_size = 8,
        seed = 555,
    )
    assert res["num_deals"] == 8
    assert res["peasant1_name"] == "p1"
    assert res["peasant2_name"] == "p2"
    assert 0.0 <= res["peasants_win_rate"]["mean"] <= 1.0
    assert res["landlord_win_rate"]["mean"] + res["peasants_win_rate"]["mean"] == pytest.approx(1.0)
