"""Unit tests for Stage 0 v2 upgrades (Colab TPU + CPU-speed 7-tier upgrade)."""

from __future__ import annotations

import numpy as np
import torch

import nanopokerlib as npl
from marvel.config import ModelConfig, TrainConfig
from marvel.distill import compute_policy_distill_loss
from marvel.model.tensordict import TensorDict
from marvel.policy_controls import (
    DouDiZhuActionAnalyzer,
    PolicyControlConfig,
    adjust_action_probs_batch,
    select_actions_batch,
)
from marvel.training.losses import compute_clipped_pg_loss


def test_policy_controls_v2_endgame_greedy_no_random_bomb_and_teammate_pass() -> None:
    game = npl.doudizhu
    analyzer = DouDiZhuActionAnalyzer(game)
    A = 4
    toks = np.zeros((1, A, 4), dtype = np.int64)
    # slot 0: solo 3 (non-bomb), slot 1: rocket bomb, slot 2: PASS
    toks[0, 0, 1] = analyzer.c_solo
    toks[0, 1, 1] = analyzer.c_rocket
    toks[0, 2, 1] = analyzer.t_pass
    is_com = np.array([[1, 1, 1, 0]], dtype = np.int32)
    weights = np.array([[1.0, 1.0, 1.0, 0.0]], dtype = np.float64)

    # Peasant 1 acting with 4 cards left; Peasant 2 has 1 card left (16 discards in channels 216..269).
    obs_ch = np.zeros((1, 3, 288), dtype = np.float32)
    obs_ch[0, 1, :4] = 1.0        # P1 self hand = 4 cards
    obs_ch[0, 1, 216:232] = 1.0   # P2 discarded 16 -> 1 card remaining
    pids = np.array([1], dtype = np.int64)

    rem = analyzer.all_players_remaining_cards(obs_ch, pids)
    assert rem.tolist() == [[20, 17, 1]]

    # 1) endgame_greedy_self_cards=4 forces deterministic greedy even in bounded_regret mode.
    cfg_eg = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "bounded_regret",
        min_prob_ratio = 0.5,
        top_k = 3,
        endgame_greedy_self_cards = 4,
    )
    probs = np.array([[0.50, 0.45, 0.05, 0.0]], dtype = np.float64)
    rng = np.random.default_rng(123)
    for _ in range(20):
        act = select_actions_batch(
            probs = probs,
            avail_weights = weights,
            avail_tokens = toks,
            avail_is_commit = is_com,
            obs_channels = obs_ch,
            player_ids = pids,
            analyzer = analyzer,
            config = cfg_eg,
            rng = rng,
        )
        assert int(act[0]) == 0

    # 2) no_random_bomb_in_sampling excludes non-greedy bomb from sampling pool.
    obs_ch_mid = obs_ch.copy()
    obs_ch_mid[0, 1, :10] = 1.0  # 10 cards left -> not in endgame_greedy
    cfg_nobomb = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "bounded_regret",
        min_prob_ratio = 0.5,
        top_k = 3,
        no_random_bomb_in_sampling = True,
    )
    probs_bomb = np.array([[0.52, 0.46, 0.02, 0.0]], dtype = np.float64)
    picks = set()
    for s in range(30):
        act = select_actions_batch(
            probs = probs_bomb,
            avail_weights = weights,
            avail_tokens = toks,
            avail_is_commit = is_com,
            obs_channels = obs_ch_mid,
            player_ids = pids,
            analyzer = analyzer,
            config = cfg_nobomb,
            rng = np.random.default_rng(s),
        )
        picks.add(int(act[0]))
    assert picks == {0}  # Bomb (slot 1) excluded, PASS (slot 2) below window -> always slot 0

    # 3) teammate_finish_pass_bias boosts PASS when teammate has <= 2 cards and PASS is in safe band.
    cfg_tm = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "greedy",
        teammate_finish_pass_bias = 0.8,
        persona_max_prob_drop_ratio = 0.5,
    )
    probs_tm = np.array([[0.52, 0.02, 0.46, 0.0]], dtype = np.float64)
    adj = adjust_action_probs_batch(
        probs = probs_tm,
        avail_weights = weights,
        avail_tokens = toks,
        avail_is_commit = is_com,
        obs_channels = obs_ch_mid,
        player_ids = pids,
        analyzer = analyzer,
        config = cfg_tm,
    )
    assert adj[0, 2] > adj[0, 0]

    # Round-trip serialization
    cfg_rt = PolicyControlConfig.from_dict(cfg_tm.to_dict())
    assert cfg_rt == cfg_tm


def test_clipped_pg_loss_kl_anchor_and_train_config_validation() -> None:
    cfg = TrainConfig(trainable_role = "landlord", kl_anchor_coef = 0.01)
    assert cfg.trainable_role == "landlord"

    B, T, A = 2, 4, 3
    rollout = TensorDict(
        {
            "player_ids": torch.tensor([[0, 1, 2, 0], [0, 1, 2, 0]], dtype = torch.long),
            "num_steps": torch.tensor([4, 4], dtype = torch.long),
            "action_taken": torch.zeros((B, T), dtype = torch.long),
            "avail_weights": torch.ones((B, T, A), dtype = torch.float32),
            "avail_probs": torch.full((B, T, A), 1.0 / A, dtype = torch.float32),
        },
        batch_size = [B],
    )
    probs_new = torch.tensor([[[0.7, 0.2, 0.1]] * T] * B, dtype = torch.float32)
    anchor_same = probs_new.clone()
    anchor_diff = torch.tensor([[[0.1, 0.2, 0.7]] * T] * B, dtype = torch.float32)
    adv = torch.zeros((B, T), dtype = torch.float32)

    out_same = compute_clipped_pg_loss(
        rollout,
        clip_coef = 0.02,
        avail_probs_new = probs_new,
        player_advantage = adv,
        anchor_probs = anchor_same,
    )
    out_diff = compute_clipped_pg_loss(
        rollout,
        clip_coef = 0.02,
        avail_probs_new = probs_new,
        player_advantage = adv,
        anchor_probs = anchor_diff,
    )
    assert out_same.kl_anchor_mean is not None and float(out_same.kl_anchor_mean.item()) < 1e-6
    assert out_diff.kl_anchor_mean is not None and float(out_diff.kl_anchor_mean.item()) > 0.5


def test_distill_landlord_loss_weight() -> None:
    B, T, A = 1, 2, 2
    rollout = TensorDict(
        {
            "num_steps": torch.tensor([2], dtype = torch.long),
            "player_ids": torch.tensor([[0, 1]], dtype = torch.long),
            "avail_weights": torch.ones((B, T, A), dtype = torch.float32),
        },
        batch_size = [B],
    )
    # Step 0 (landlord): higher KL; Step 1 (peasant): zero KL
    t_probs = torch.tensor([[[0.9, 0.1], [0.5, 0.5]]], dtype = torch.float32)
    s_probs = torch.tensor([[[0.5, 0.5], [0.5, 0.5]]], dtype = torch.float32)
    kl_eq, _ = compute_policy_distill_loss(
        rollout, student_probs = s_probs, teacher_probs = t_probs, landlord_loss_weight = 1.0
    )
    kl_ll, _ = compute_policy_distill_loss(
        rollout, student_probs = s_probs, teacher_probs = t_probs, landlord_loss_weight = 3.0
    )
    assert float(kl_ll.item()) > float(kl_eq.item()) * 1.4
