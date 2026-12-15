"""Unit tests for shared DouDiZhu inference policy controls (P0 + P2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import nanopokerlib as npl
from marvel.policy_controls import (
    DouDiZhuActionAnalyzer,
    PolicyControlConfig,
    adjust_action_probs_batch,
    resolve_search_persona_win_weight,
    select_actions_batch,
)


def _make_action_row(tokens: list[int], pad_token: int) -> list[int]:
    return tokens + [pad_token] * (5 - len(tokens))


def _make_obs_channels_with_hand_count(batch_size: int, player_ids: list[int], hand_counts: list[int]) -> np.ndarray:
    obs = np.zeros((batch_size, 3, 288), dtype = np.uint8)
    for i, (pid, cnt) in enumerate(zip(player_ids, hand_counts)):
        if pid >= 0 and cnt > 0:
            obs[i, pid, :cnt] = 1
    return obs


class TestPolicyControlConfig:
    def test_defaults_and_roundtrip(self) -> None:
        cfg = PolicyControlConfig()
        assert cfg.force_one_move_win is True
        assert cfg.sampling_mode == "greedy"
        assert cfg.persona == "balanced"

        rebuilt = PolicyControlConfig.from_dict(cfg.to_dict())
        assert rebuilt == cfg

    def test_as_deterministic_preserves_guard_and_persona(self) -> None:
        cfg = PolicyControlConfig(
            force_one_move_win = True,
            sampling_mode = "bounded_regret",
            min_prob_ratio = 0.70,
            top_k = 3,
            action_temp = 1.1,
            persona = "aggressive",
        )
        det = cfg.as_deterministic()
        assert det.sampling_mode == "greedy"
        assert det.force_one_move_win is True
        assert det.persona == "aggressive"

    def test_invalid_values_raise(self) -> None:
        with pytest.raises(ValueError):
            PolicyControlConfig(sampling_mode = "invalid")
        with pytest.raises(ValueError):
            PolicyControlConfig(persona = "chaotic")
        with pytest.raises(ValueError):
            PolicyControlConfig(min_prob_ratio = 0.0)
        with pytest.raises(ValueError):
            PolicyControlConfig(min_prob_ratio = 1.5)
        with pytest.raises(ValueError):
            PolicyControlConfig(top_k = 0)

    def test_search_persona_win_weights(self) -> None:
        assert resolve_search_persona_win_weight("aggressive") == pytest.approx(0.0)
        assert resolve_search_persona_win_weight("balanced") == pytest.approx(0.5)
        assert resolve_search_persona_win_weight("conservative") == pytest.approx(0.85)
        with pytest.raises(ValueError):
            resolve_search_persona_win_weight("unknown")


class TestOneMoveWinGuard:
    def test_forces_direct_winning_move_even_when_pass_has_higher_prob(self) -> None:
        game = npl.doudizhu
        tok = game.token
        ac = tok.ActionClass
        pad = int(game.PAD_TOKEN)
        analyzer = DouDiZhuActionAnalyzer(game)

        p0 = int(tok.encode_player(0))
        a_pass = _make_action_row([p0, int(tok.encode_pass())], pad)
        a_pair = _make_action_row([p0, int(tok.encode_action_class(ac.DISCARD_PAIR)), int(tok.encode_rank(5))], pad)
        a_solo = _make_action_row([p0, int(tok.encode_action_class(ac.DISCARD_SOLO)), int(tok.encode_rank(5))], pad)

        avail_tokens = np.array([[a_pass, a_pair, a_solo]], dtype = np.int64)
        avail_is_commit = np.array([[1, 1, 1]], dtype = np.int64)
        avail_weights = np.array([[1.0, 1.0, 1.0]], dtype = np.float32)
        obs_channels = _make_obs_channels_with_hand_count(1, [0], [2])
        player_ids = np.array([0], dtype = np.int64)
        # Model mistakenly puts 0.92 on PASS and only 0.05 on winning pair
        probs = np.array([[0.92, 0.05, 0.03]], dtype = np.float32)

        cfg_guard = PolicyControlConfig(
            force_one_move_win = True,
            sampling_mode = "bounded_regret",
            min_prob_ratio = 0.1,
            top_k = 3,
            persona = "conservative",
        )
        rng = np.random.default_rng(123)
        chosen = select_actions_batch(
            probs = probs,
            avail_weights = avail_weights,
            avail_tokens = avail_tokens,
            avail_is_commit = avail_is_commit,
            obs_channels = obs_channels,
            player_ids = player_ids,
            analyzer = analyzer,
            config = cfg_guard,
            rng = rng,
        )
        assert int(chosen[0]) == 1

        # With guard disabled, greedy picks PASS (idx 0)
        cfg_no_guard = PolicyControlConfig(force_one_move_win = False, sampling_mode = "greedy")
        chosen_raw = select_actions_batch(
            probs = probs,
            avail_weights = avail_weights,
            avail_tokens = avail_tokens,
            avail_is_commit = avail_is_commit,
            obs_channels = obs_channels,
            player_ids = player_ids,
            analyzer = analyzer,
            config = cfg_no_guard,
            rng = rng,
        )
        assert int(chosen_raw[0]) == 0

    def test_ignores_non_commit_prefix_actions_for_one_move_win(self) -> None:
        game = npl.doudizhu
        tok = game.token
        ac = tok.ActionClass
        pad = int(game.PAD_TOKEN)
        analyzer = DouDiZhuActionAnalyzer(game)

        p0 = int(tok.encode_player(0))
        # Trio prefix (not commit!) when hand has 3 cards must NOT be misclassified as a commit win
        a_pass = _make_action_row([p0, int(tok.encode_pass())], pad)
        a_trio_prefix = _make_action_row([p0, int(tok.encode_action_class(ac.DISCARD_TRIO)), int(tok.encode_rank(3))], pad)
        avail_tokens = np.array([[a_pass, a_trio_prefix]], dtype = np.int64)
        avail_is_commit = np.array([[1, 0]], dtype = np.int64)
        avail_weights = np.array([[1.0, 1.0]], dtype = np.float32)
        obs_channels = _make_obs_channels_with_hand_count(1, [0], [3])
        player_ids = np.array([0], dtype = np.int64)

        win_mask = analyzer.one_move_win_mask(avail_tokens, avail_is_commit, avail_weights, obs_channels, player_ids)
        assert not bool(win_mask.any())


class TestBoundedRegretSampling:
    def test_only_samples_inside_safety_window_and_is_seed_reproducible(self) -> None:
        game = npl.doudizhu
        tok = game.token
        ac = tok.ActionClass
        pad = int(game.PAD_TOKEN)
        analyzer = DouDiZhuActionAnalyzer(game)

        p0 = int(tok.encode_player(0))
        actions = [
            _make_action_row([p0, int(tok.encode_action_class(ac.DISCARD_SOLO)), int(tok.encode_rank(r))], pad)
            for r in range(4)
        ]
        avail_tokens = np.array([actions], dtype = np.int64)
        avail_is_commit = np.array([[1, 1, 1, 1]], dtype = np.int64)
        avail_weights = np.array([[1.0, 1.0, 1.0, 1.0]], dtype = np.float32)
        obs_channels = _make_obs_channels_with_hand_count(1, [0], [10])
        player_ids = np.array([0], dtype = np.int64)
        # Actions 0 (0.48) and 1 (0.40) are inside ratio >= 0.75 * 0.48 = 0.36;
        # Actions 2 (0.10) and 3 (0.02) MUST NEVER be sampled!
        probs = np.array([[0.48, 0.40, 0.10, 0.02]], dtype = np.float32)

        cfg = PolicyControlConfig(
            force_one_move_win = True,
            sampling_mode = "bounded_regret",
            min_prob_ratio = 0.75,
            top_k = 3,
            action_temp = 1.0,
        )

        rng1 = np.random.default_rng(2026)
        rng2 = np.random.default_rng(2026)
        draws1 = []
        draws2 = []
        for _ in range(200):
            draws1.append(
                int(
                    select_actions_batch(
                        probs = probs,
                        avail_weights = avail_weights,
                        avail_tokens = avail_tokens,
                        avail_is_commit = avail_is_commit,
                        obs_channels = obs_channels,
                        player_ids = player_ids,
                        analyzer = analyzer,
                        config = cfg,
                        rng = rng1,
                    )[0]
                )
            )
            draws2.append(
                int(
                    select_actions_batch(
                        probs = probs,
                        avail_weights = avail_weights,
                        avail_tokens = avail_tokens,
                        avail_is_commit = avail_is_commit,
                        obs_channels = obs_channels,
                        player_ids = player_ids,
                        analyzer = analyzer,
                        config = cfg,
                        rng = rng2,
                    )[0]
                )
            )

        assert draws1 == draws2
        assert set(draws1) == {0, 1}


class TestPersonaBias:
    def test_aggressive_promotes_close_bomb_conservative_prefers_close_pass_and_never_blunders(self) -> None:
        game = npl.doudizhu
        tok = game.token
        ac = tok.ActionClass
        pad = int(game.PAD_TOKEN)
        analyzer = DouDiZhuActionAnalyzer(game)

        p0 = int(tok.encode_player(0))
        a_pass = _make_action_row([p0, int(tok.encode_pass())], pad)
        a_bomb = _make_action_row(
            [p0, int(tok.encode_action_class(ac.DISCARD_QUAD)), int(tok.encode_rank(4)), int(tok.encode_no_kicker())],
            pad,
        )
        a_solo = _make_action_row([p0, int(tok.encode_action_class(ac.DISCARD_SOLO)), int(tok.encode_rank(2))], pad)
        avail_tokens = np.array([[a_pass, a_bomb, a_solo]], dtype = np.int64)
        avail_is_commit = np.array([[1, 1, 1]], dtype = np.int64)
        avail_weights = np.array([[1.0, 1.0, 1.0]], dtype = np.float32)
        obs_channels = _make_obs_channels_with_hand_count(1, [0], [10])
        player_ids = np.array([0], dtype = np.int64)

        # Close decision: solo=0.38, bomb=0.33 (ratio 0.87 >= 0.50), pass=0.29 (ratio 0.76 >= 0.50)
        close_probs = np.array([[0.29, 0.33, 0.38]], dtype = np.float32)
        p_bal = adjust_action_probs_batch(
            probs = close_probs,
            avail_weights = avail_weights,
            avail_tokens = avail_tokens,
            avail_is_commit = avail_is_commit,
            obs_channels = obs_channels,
            player_ids = player_ids,
            analyzer = analyzer,
            config = PolicyControlConfig(persona = "balanced"),
        )
        p_agg = adjust_action_probs_batch(
            probs = close_probs,
            avail_weights = avail_weights,
            avail_tokens = avail_tokens,
            avail_is_commit = avail_is_commit,
            obs_channels = obs_channels,
            player_ids = player_ids,
            analyzer = analyzer,
            config = PolicyControlConfig(persona = "aggressive"),
        )
        p_con = adjust_action_probs_batch(
            probs = close_probs,
            avail_weights = avail_weights,
            avail_tokens = avail_tokens,
            avail_is_commit = avail_is_commit,
            obs_channels = obs_channels,
            player_ids = player_ids,
            analyzer = analyzer,
            config = PolicyControlConfig(persona = "conservative"),
        )
        assert int(np.argmax(p_bal[0])) == 2  # solo
        assert int(np.argmax(p_agg[0])) == 1  # aggressive tilts close decision to bomb
        assert p_con[0, 0] > p_bal[0, 0] and p_con[0, 1] < p_bal[0, 1]

        # Safety guard: when bomb has tiny raw prob (0.05 vs solo 0.90), aggressive MUST NOT promote it
        blunder_probs = np.array([[0.05, 0.05, 0.90]], dtype = np.float32)
        p_agg_safe = adjust_action_probs_batch(
            probs = blunder_probs,
            avail_weights = avail_weights,
            avail_tokens = avail_tokens,
            avail_is_commit = avail_is_commit,
            obs_channels = obs_channels,
            player_ids = player_ids,
            analyzer = analyzer,
            config = PolicyControlConfig(persona = "aggressive", persona_bomb_logit_delta = 5.0),
        )
        assert int(np.argmax(p_agg_safe[0])) == 2
