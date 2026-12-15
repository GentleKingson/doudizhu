"""Tests for PolicyControlConfig integration in kagami.connectors.marvel and SingleProcessKagamiSearcher."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import nanopokerlib as npl
from kagami.connectors.marvel import MarvelModel
from marvel.config import ModelConfig, TrainConfig
from marvel.env_batch import EnvStepBatch
from marvel.eval.arena import MarvelCheckpointPolicy
from marvel.model import Agent
from marvel.policy_controls import PolicyControlConfig
from scripts.eval_kagami_vs_marvel import SingleProcessKagamiSearcher


def _tiny_agent(seed: int = 17) -> Agent:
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


class _CpuDev:
    device = torch.device("cpu")


def _sample_infoset_and_step(seed: int = 42, target_steps: int = 2) -> tuple[str, EnvStepBatch]:
    game = npl.doudizhu
    env = game.EnvBatch(1)
    sb = env.reset(seed)
    hist = env.advance_history_strs([""])
    player_steps = 0
    while True:
        pid = int(np.asarray(sb.player_ids)[0])
        if pid >= 0:
            if player_steps >= target_steps:
                h_obj = game.parse_history_str(hist[0])
                inf_str = game.format_infoset_strs([h_obj])[0]
                return inf_str, EnvStepBatch.from_env_step(sb, _CpuDev())
            player_steps += 1
        aa = sb.available_actions
        sb = env.step(game.actions_from_np(np.asarray(aa.tokens)[:, 0]))
        hist = env.advance_history_strs(hist)


def test_marvel_model_and_arena_policy_agree_under_controls() -> None:
    game = npl.doudizhu
    agent = _tiny_agent(19)
    cfg = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "greedy",
        persona = "aggressive",
    )
    inf_str, parsed_step = _sample_infoset_and_step(seed = 123, target_steps = 0)

    arena_pol = MarvelCheckpointPolicy(name = "arena", agent = agent, device = "cpu", policy_controls = cfg)
    arena_pol.prepare(batch_size = 1, game = game)
    arena_pol.reset_envs(np.array([True]))
    arena_idx = int(arena_pol.act_step(parsed_step = parsed_step, rng = np.random.default_rng(0))[0])

    dec = game.parse_infoset_str(inf_str, "")
    valid_indices = [
        i for i, w in enumerate(np.asarray(dec.last_available_actions.weights).tolist()) if float(w) > 0.0
    ]
    arena_action_str = str(dec.last_available_action_strs[arena_idx]).strip()

    kagami_model = MarvelModel(
        _agent = agent,
        _game = game,
        _device = torch.device("cpu"),
        policy_controls = cfg,
    )
    kagami_action_str = kagami_model.choose_actions_batch(
        infoset_strs = [inf_str],
        pending_actions = [""],
        rng = np.random.default_rng(0),
    )[0]
    assert arena_idx in valid_indices
    assert kagami_action_str == arena_action_str


def test_marvel_model_one_move_win_guard_forces_winning_action_in_real_endgame() -> None:
    """Play a real game until a 1-move-win state is reached and verify MarvelModel forces the win."""
    game = npl.doudizhu
    agent = _tiny_agent(99)
    guarded = MarvelModel(
        _agent = agent,
        _game = game,
        _device = torch.device("cpu"),
        policy_controls = PolicyControlConfig(force_one_move_win = True, sampling_mode = "greedy"),
    )

    found_nontrivial_omw = False
    rng = np.random.default_rng(2026)
    pass_tok = int(game.token.encode_pass())
    for deal_seed in range(1, 50):
        env = game.EnvBatch(1)
        sb = env.reset(deal_seed)
        hist = env.advance_history_strs([""])
        for _ in range(200):
            parsed = EnvStepBatch.from_env_step(sb, _CpuDev())
            pid = int(np.asarray(sb.player_ids)[0])
            aa = sb.available_actions
            tokens = np.asarray(aa.tokens)
            weights = np.asarray(aa.weights)[0]
            legal = np.flatnonzero(weights > 0)
            if pid >= 0 and legal.size >= 2:
                win_mask = guarded._action_analyzer.one_move_win_mask(
                    tokens,
                    np.asarray(aa.is_commit),
                    np.asarray(aa.weights),
                    parsed["obs_channels"].numpy(),
                    np.array([pid]),
                )[0]
                if bool(win_mask.any()) and not bool(win_mask[legal].all()):
                    h_obj = game.parse_history_str(hist[0])
                    inf_str = game.format_infoset_strs([h_obj])[0]
                    found_nontrivial_omw = True
                    chosen_str = guarded.choose_actions_batch([inf_str], [""])[0]
                    dec = game.parse_infoset_str(inf_str, "")
                    win_strs = {
                        str(dec.last_available_action_strs[i]).strip() for i in np.flatnonzero(win_mask)
                    }
                    assert chosen_str in win_strs
                    break
            non_pass = [int(i) for i in legal if int(tokens[0, i, 1]) != pass_tok]
            chosen_idx = int(rng.choice(non_pass)) if non_pass else int(legal[0])
            sb = env.step(game.actions_from_np(tokens[:, chosen_idx]))
            hist = env.advance_history_strs(hist)
            if bool(EnvStepBatch.from_env_step(sb, _CpuDev()).outcome["is_terminal"][0].item()):
                break
        if found_nontrivial_omw:
            break
    assert found_nontrivial_omw, "Expected to encounter at least one nontrivial 1-move-win state."


def test_single_process_kagami_searcher_persona_maps_win_reward_weight() -> None:
    policy_pt = _REPO_ROOT / "runs/compshare_4x4090_p2b_yomi21_release/export/policy.pt"
    yomi_pt = _REPO_ROOT / "runs/compshare_4x4090_p2b_yomi21_release/export/yomi.pt"
    if not (policy_pt.exists() and yomi_pt.exists()):
        pytest.skip("Release policy.pt/yomi.pt not present.")

    s_agg = SingleProcessKagamiSearcher(
        game = npl.doudizhu,
        policy_checkpoint = policy_pt,
        belief_checkpoint = yomi_pt,
        device = torch.device("cpu"),
        routine = "hybrid",
        hybrid_midgame_routine = "rollout-crn",
        search_budget = 8,
        endgame_cards_thresh = 22,
        endgame_budget = 16,
        endgame_use_critic_fallback = False,
        persona = "aggressive",
        force_one_move_win = True,
    )
    assert s_agg.win_reward_weight == pytest.approx(0.0)
    assert s_agg.force_one_move_win is True
    assert s_agg.persona == "aggressive"

    s_con = SingleProcessKagamiSearcher(
        game = npl.doudizhu,
        policy_checkpoint = policy_pt,
        belief_checkpoint = yomi_pt,
        device = torch.device("cpu"),
        routine = "endgame-exact",
        endgame_cards_thresh = 24,
        endgame_budget = 8,
        endgame_use_critic_fallback = False,
        persona = "conservative",
        force_one_move_win = True,
    )
    assert s_con.win_reward_weight == pytest.approx(0.85)
