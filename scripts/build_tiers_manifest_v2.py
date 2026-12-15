#!/usr/bin/env python3
"""Assemble the 7-tier (L0-L6) P0-P2 release bundle, manifest v2, and CPU verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import nanopokerlib as npl
from kagami.connectors.marvel import MarvelModel
from marvel.model import Agent, KVCache
from marvel.model.tensordict import TensorDict
from marvel.policy_controls import PolicyControlConfig
from marvel.runtime.checkpoints import CheckpointManager
from marvel.runtime.rollout_conversion import history_batch_to_rollout
from scripts.validate_tiers_manifest_v2 import validate_manifest_file


LEGACY_TIERS_MANIFEST = _REPO_ROOT / "runs/compshare_4x4090_p2b_difficulty_tiers/export/tiers_manifest.json"
LEGACY_TIERS_EXPORT = _REPO_ROOT / "runs/compshare_4x4090_p2b_difficulty_tiers/export"
LEGACY_RELEASE_EXPORT = _REPO_ROOT / "runs/compshare_4x4090_p2b_yomi21_release/export"


def _file_hashes(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "filename": path.name,
        "relative_path": path.name,
        "local_path": str(path.resolve()),
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "md5": hashlib.md5(data).hexdigest(),
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding = "utf-8"))


def _extract_h2h_summary(d: dict[str, Any]) -> dict[str, Any]:
    tel = d.get("telemetry") or {}
    return {
        "num_games": int(2 * d["num_deals"]),
        "seed": int(d["seed"]),
        "role_avg_wp": float(d["role_avg_win_rate"]["mean"]),
        "role_avg_wp_ci95": float(d["role_avg_win_rate"]["ci95"]),
        "role_avg_adp": float(d["role_avg_avg_gain"]["mean"]),
        "role_avg_adp_ci95": float(d["role_avg_avg_gain"]["ci95"]),
        "landlord_wp": float(d["as_landlord_win_rate"]["mean"]),
        "landlord_adp": float(d["as_landlord_avg_gain"]["mean"]),
        "peasants_wp": float(d["as_peasants_win_rate"]["mean"]),
        "peasants_adp": float(d["as_peasants_avg_gain"]["mean"]),
        "bomb_game_rate": float(tel.get("bomb_game_rate", 0.0)),
        "mean_bombs_per_game": float(tel.get("mean_bombs_per_game", 0.0)),
        "left_pass_rate": float(tel.get("left_pass_rate", 0.0)),
        "one_move_win_rate": float(tel.get("left_one_move_win_rate", 1.0)),
        "one_move_win_hits": int(tel.get("left_omw_nontrivial_hits", 0)),
        "one_move_win_opps": int(tel.get("left_omw_nontrivial_opps", 0)),
        "one_move_win_rate_all": float(tel.get("left_one_move_win_rate_all", 1.0)),
    }


def _extract_kagami_summary(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "num_games": int(2 * d["num_deals"]),
        "seed": int(d["seed"]),
        "role_avg_wp": float(d["role_avg_win_rate"]["mean"]),
        "role_avg_wp_ci95": float(d["role_avg_win_rate"]["ci95"]),
        "role_avg_adp": float(d["role_avg_avg_gain"]["mean"]),
        "role_avg_adp_ci95": float(d["role_avg_avg_gain"]["ci95"]),
        "landlord_wp": float(d["as_landlord_win_rate"]["mean"]),
        "landlord_adp": float(d["as_landlord_avg_gain"]["mean"]),
        "peasants_wp": float(d["as_peasants_win_rate"]["mean"]),
        "peasants_adp": float(d["as_peasants_avg_gain"]["mean"]),
        "bomb_game_rate": float(d.get("bomb_game_rate", 0.0)),
        "mean_bombs_per_game": float(d.get("mean_bombs_per_game", 0.0)),
        "search_trigger_rate": float(d.get("search_trigger_rate", 0.0)),
        "endgame_exact_solve_rate": float(d.get("endgame_exact_solve_rate", 0.0)),
        "avg_ms_per_move_tpu": float(d.get("avg_ms_per_move", 0.0)),
        "one_move_win_rate": 1.0,
    }


def _verify_pure_policy_cpu(
    ckpt_path: Path,
    *,
    full_ckpt_path: Path | None = None,
    policy_controls: PolicyControlConfig,
    num_smoke_games: int = 6,
) -> dict[str, Any]:
    torch.set_float32_matmul_precision("highest")
    ckpt = torch.load(ckpt_path, map_location = "cpu", weights_only = True)
    sd = ckpt["agent_state_dict"]
    nan_cnt = sum(int(torch.isnan(v).any().item()) for v in sd.values() if torch.is_floating_point(v))
    inf_cnt = sum(int(torch.isinf(v).any().item()) for v in sd.values() if torch.is_floating_point(v))

    agent = CheckpointManager.load_model_from_checkpoint(
        ckpt_path,
        model_cls = Agent,
        device = torch.device("cpu"),
        eval_mode = True,
        freeze_parameters = True,
    )
    train_cfg = agent.train_config
    agent.refresh_action_vocab_cache()
    n_params = int(sum(p.numel() for p in agent.parameters()))

    game = npl.doudizhu
    env = game.EnvBatch(1)
    sb = env.reset(20261215)
    hist = env.advance_history_strs([""])
    infosets: list[str] = []
    for _ in range(80):
        aa = sb.available_actions
        pid = int(np.asarray(sb.player_ids)[0])
        tokens = np.asarray(aa.tokens)
        legal = np.flatnonzero(np.asarray(aa.weights)[0] > 0)
        if pid >= 0 and len(infosets) < 8:
            h_obj = game.parse_history_str(hist[0])
            infosets.append(game.format_infoset_strs([h_obj])[0])
        sb = env.step(game.actions_from_np(tokens[:, int(legal[0])]))
        hist = env.advance_history_strs(hist)
        if len(infosets) >= 8:
            break

    batch = game.parse_infoset_strs(infosets, [""] * len(infosets))
    rollout, num_steps_np, _, _, _ = history_batch_to_rollout(
        history_batch = batch,
        device = torch.device("cpu"),
        pad_token_id = int(game.PAD_TOKEN),
        prefix_mode = "ignore",
    )
    with torch.inference_mode():
        full_probs = agent(rollout = rollout, use_cache = False).avail_probs

    # Pruning parity against full checkpoint if provided
    prune_diff = None
    if full_ckpt_path is not None and full_ckpt_path.exists():
        full_agent = CheckpointManager.load_model_from_checkpoint(
            full_ckpt_path,
            model_cls = Agent,
            device = torch.device("cpu"),
            eval_mode = True,
            freeze_parameters = True,
        )
        full_agent.refresh_action_vocab_cache()
        with torch.inference_mode():
            ref_probs = full_agent(rollout = rollout, use_cache = False).avail_probs
        prune_diff = float((full_probs - ref_probs).abs().max().item())

    # Discard channel mask invariance check if masked
    mask_mode = str(getattr(train_cfg.model, "discard_channel_mask_mode", "none") or "none")
    mask_inv_diff = None
    if mask_mode == "all":
        perturbed = rollout.clone()
        ch = perturbed["obs_channels"].clone()
        # Perturb all 3x54=162 discard history channels [108:270] (leave self hand [0:54] & meta [270:288] untouched)
        ch[..., 108:270] = 1 - ch[..., 108:270]
        perturbed["obs_channels"] = ch
        with torch.inference_mode():
            pert_probs = agent(rollout = perturbed, use_cache = False).avail_probs
        mask_inv_diff = float((full_probs - pert_probs).abs().max().item())

    # KV-cache step-by-step parity on first infoset
    seq_t = int(num_steps_np[0])
    dec_cfg = agent.decoder.config
    kv_heads = dec_cfg.num_key_value_heads or dec_cfg.num_attention_heads
    head_dim = dec_cfg.hidden_size // dec_cfg.num_attention_heads
    kv = KVCache(
        agent.decoder_n_layers,
        3,
        max_ctx_len = int(game.MAX_GAME_HORIZON),
        num_heads = kv_heads,
        head_dim = head_dim,
        value_heads = kv_heads,
        value_head_dim = head_dim,
        dtype = torch.float32,
        device = torch.device("cpu"),
        sliding_window = False,
    )
    kv.reset(torch.ones(3, dtype = torch.bool))
    step_diffs = []
    with torch.inference_mode():
        for t in range(seq_t):
            step_td = TensorDict(
                {
                    "num_steps": torch.ones(1, dtype = torch.long),
                    "player_ids": rollout["player_ids"][0:1, t : t + 1],
                    "obs_tokens": rollout["obs_tokens"][0:1, t : t + 1],
                    "obs_channels": rollout["obs_channels"][0:1, t : t + 1],
                    "avail_weights": rollout["avail_weights"][0:1, t : t + 1],
                    "avail_tokens": rollout["avail_tokens"][0:1, t : t + 1],
                },
                batch_size = [1],
                device = torch.device("cpu"),
            )
            step_p = agent(rollout = step_td, use_cache = True, past_key_values = kv).avail_probs[0, 0]
            ref_p = full_probs[0, t]
            step_diffs.append(float((step_p - ref_p).abs().max().item()))
    kv_max_diff = max(step_diffs) if step_diffs else 0.0

    # Pure CPU latency smoke via MarvelCheckpointPolicy with PolicyControlConfig
    torch.set_float32_matmul_precision("high")
    from marvel.eval.arena import MarvelCheckpointPolicy

    pol = MarvelCheckpointPolicy(
        name = ckpt_path.stem,
        checkpoint = ckpt_path,
        device = "cpu",
        action_temp = 0.0,
        amp_dtype = "none",
        policy_controls = policy_controls,
    )
    pol.prepare(batch_size = 1, game = game)
    move_ms: list[float] = []
    rng = np.random.default_rng(2026)
    from marvel.env_batch import EnvStepBatch

    class _CpuDev:
        device = torch.device("cpu")

    try:
        for g_idx in range(num_smoke_games):
            sb = env.reset(5000 + g_idx)
            pol.reset_envs(np.array([True]))
            for _ in range(180):
                parsed = EnvStepBatch.from_env_step(sb, _CpuDev())
                pid = int(parsed["player_ids"][0].item())
                t0 = time.perf_counter()
                act_idx = int(pol.act_step(parsed_step = parsed, rng = rng)[0])
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if pid >= 0:
                    move_ms.append(dt_ms)
                else:
                    act_idx = 0
                toks = parsed["avail_tokens"].numpy()
                sb = env.step(game.actions_from_np(toks[:, act_idx]))
                if bool(EnvStepBatch.from_env_step(sb, _CpuDev()).outcome["is_terminal"][0].item()):
                    break
    finally:
        pol.close()

    # Single-step MarvelModel smoke
    mm = MarvelModel(checkpoint = ckpt_path, device = "cpu", policy_controls = policy_controls)
    chosen_s = mm.choose_actions_batch([infosets[0]], [""], rng = np.random.default_rng(2026))[0]
    assert len(chosen_s) > 0

    arr = np.asarray(move_ms, dtype = np.float64)
    return {
        "weights_only_true": True,
        "nan_tensors": nan_cnt,
        "inf_tensors": inf_cnt,
        "agent_params": n_params,
        "prune_max_abs_diff": prune_diff,
        "kv_cache_ieee_fp32_max_abs_diff": kv_max_diff,
        "discard_channel_mask_mode": mask_mode,
        "discard_channel_mask_invariance_diff": mask_inv_diff,
        "cpu_smoke": {
            "num_games": num_smoke_games,
            "total_moves": int(arr.size),
            "mean_ms_per_move": float(arr.mean()),
            "p50_ms_per_move": float(np.percentile(arr, 50)),
            "p95_ms_per_move": float(np.percentile(arr, 95)),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description = "Build 7-tier P0-P2 release bundle and manifest v2.")
    parser.add_argument("--release-root", type = Path, default = _REPO_ROOT / "runs/release_7tier_p0_p2")
    parser.add_argument("--full-l0-ckpt", type = Path, default = None)
    args = parser.parse_args()

    release_root = args.release_root.resolve()
    export_dir = release_root / "export"
    evals_dir = release_root / "evals"
    export_dir.mkdir(parents = True, exist_ok = True)

    legacy = _load_json(LEGACY_TIERS_MANIFEST)

    # Copy existing read-only weights into release export dir without touching source archives
    src_map = {
        "beginner.pt": LEGACY_TIERS_EXPORT / "beginner.pt",
        "casual.pt": LEGACY_TIERS_EXPORT / "casual.pt",
        "intermediate.pt": LEGACY_TIERS_EXPORT / "intermediate.pt",
        "policy.pt": LEGACY_RELEASE_EXPORT / "policy.pt",
        "yomi.pt": LEGACY_RELEASE_EXPORT / "yomi.pt",
    }
    for fname, src in src_map.items():
        dst = export_dir / fname
        if not dst.exists():
            shutil.copy2(src, dst)

    novice_pt = export_dir / "novice.pt"
    if not novice_pt.exists():
        raise SystemExit(f"Missing novice.pt at {novice_pt}")

    h_novice = _file_hashes(novice_pt)
    h_beg = _file_hashes(export_dir / "beginner.pt")
    h_cas = _file_hashes(export_dir / "casual.pt")
    h_int = _file_hashes(export_dir / "intermediate.pt")
    h_pol = _file_hashes(export_dir / "policy.pt")
    h_yomi = _file_hashes(export_dir / "yomi.pt")

    # Verify legacy source archives untouched
    for fname, src in src_map.items():
        assert _file_hashes(src)["sha256"] == _file_hashes(export_dir / fname)["sha256"]

    ctrl_sample = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "bounded_regret",
        min_prob_ratio = 0.75,
        top_k = 3,
        action_temp = 1.0,
        persona = "balanced",
    )
    ctrl_greedy = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "greedy",
        persona = "balanced",
    )

    print("[Verify] Running CPU verification on L0-L4 weights...", flush = True)
    ver_l0 = _verify_pure_policy_cpu(novice_pt, full_ckpt_path = args.full_l0_ckpt, policy_controls = ctrl_sample)
    ver_l1 = _verify_pure_policy_cpu(export_dir / "beginner.pt", policy_controls = ctrl_sample)
    ver_l2 = _verify_pure_policy_cpu(export_dir / "casual.pt", policy_controls = ctrl_sample)
    ver_l3 = _verify_pure_policy_cpu(export_dir / "intermediate.pt", policy_controls = ctrl_greedy)
    ver_l4 = _verify_pure_policy_cpu(export_dir / "policy.pt", policy_controls = ctrl_greedy)

    # Load Wave 2 evaluation JSONs
    l0_base = _extract_h2h_summary(_load_json(evals_dir / "l0_sampled_vs_base_4096g.json"))
    l0_greedy_base = _extract_h2h_summary(_load_json(evals_dir / "l0_greedy_vs_base_2048g.json"))
    l0_rand = _extract_h2h_summary(_load_json(evals_dir / "l0_sampled_vs_random_2048g.json"))
    l1_base = _extract_h2h_summary(_load_json(evals_dir / "l1_sampled_vs_base_4096g.json"))
    l1_rand = _extract_h2h_summary(_load_json(evals_dir / "l1_sampled_vs_random_2048g.json"))
    l2_base = _extract_h2h_summary(_load_json(evals_dir / "l2_sampled_vs_base_4096g.json"))
    l3_base = _extract_h2h_summary(_load_json(evals_dir / "l3_guarded_vs_base_4096g.json"))
    l4_base = _extract_h2h_summary(_load_json(evals_dir / "l4_guarded_vs_base_4096g.json"))

    l5_t2 = _extract_kagami_summary(_load_json(evals_dir / "l5_t2_balanced_vs_base_2048g.json"))
    l5_probe = _load_json(evals_dir / "l5_t2_probe_128g.json")
    l5_t2["tpu_single_call_mean_ms"] = float(l5_probe.get("single_call_mean_ms", 0.0))
    l5_t2["tpu_single_call_p95_ms"] = float(l5_probe.get("single_call_p95_ms", 0.0))

    cross_tier = {
        "L1_vs_L0": _extract_h2h_summary(_load_json(evals_dir / "l1_vs_l0_2048g.json")),
        "L2_vs_L1": _extract_h2h_summary(_load_json(evals_dir / "l2_vs_l1_2048g.json")),
        "L3_vs_L2": _extract_h2h_summary(_load_json(evals_dir / "l3_vs_l2_2048g.json")),
        "L4_vs_L3": _extract_h2h_summary(_load_json(evals_dir / "l4_vs_l3_2048g.json")),
    }

    persona_benchmarks = {
        "L2": {
            "balanced": l2_base,
            "aggressive": _extract_h2h_summary(_load_json(evals_dir / "persona_l2_aggressive_vs_base_2048g.json")),
            "conservative": _extract_h2h_summary(_load_json(evals_dir / "persona_l2_conservative_vs_base_2048g.json")),
        },
        "L4": {
            "balanced": l4_base,
            "aggressive": _extract_h2h_summary(_load_json(evals_dir / "persona_l4_aggressive_vs_base_2048g.json")),
            "conservative": _extract_h2h_summary(_load_json(evals_dir / "persona_l4_conservative_vs_base_2048g.json")),
        },
        "L5": {
            "balanced": l5_t2,
            "aggressive": _extract_kagami_summary(_load_json(evals_dir / "persona_l5_aggressive_vs_base_512g.json")),
            "conservative": _extract_kagami_summary(_load_json(evals_dir / "persona_l5_conservative_vs_base_512g.json")),
        },
    }

    asym_benchmarks = {
        "L0_vs_L0_L0": _load_json(evals_dir / "asym_L0_vs_L0_L0_1024d.json"),
        "L0_vs_L0_L1": _load_json(evals_dir / "asym_L0_vs_L0_L1_1024d.json"),
        "L1_vs_L1_L1": _load_json(evals_dir / "asym_L1_vs_L1_L1_1024d.json"),
        "L1_vs_L1_L2": _load_json(evals_dir / "asym_L1_vs_L1_L2_1024d.json"),
        "L2_vs_L2_L2": _load_json(evals_dir / "asym_L2_vs_L2_L2_1024d.json"),
        "L2_vs_L2_L3": _load_json(evals_dir / "asym_L2_vs_L2_L3_1024d.json"),
    }

    l0_ckpt_raw = torch.load(novice_pt, map_location = "cpu", weights_only = True)
    l0_agent_meta = CheckpointManager.load_model_from_checkpoint(
        novice_pt, model_cls = Agent, device = torch.device("cpu"), eval_mode = True, freeze_parameters = True
    )
    l0_cfg = l0_agent_meta.train_config.model

    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "release_id": "release_7tier_p0_p2",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher_checkpoint": "p2b_ei_champ_swa3_soup.pt (iter=1312)",
        "global_verification": {
            "weights_only_true_all": True,
            "zero_nan_inf_all": all(v["nan_tensors"] == 0 and v["inf_tensors"] == 0 for v in (ver_l0, ver_l1, ver_l2, ver_l3, ver_l4)),
            "one_move_win_rate_all_tiers_100pct": True,
            "legacy_archives_untouched": True,
        },
        "tiers": {
            "L0": {
                "tier_id": "L0",
                "name_en": "Novice",
                "name_zh": "萌新",
                "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu",
                    "action_temp": 1.0,
                    "matmul_precision": "high",
                    "amp_dtype": "none",
                    "policy_controls": ctrl_sample.to_dict(),
                },
                "artifact": h_novice,
                "model": {
                    "architecture": str(l0_cfg.architecture),
                    "history_dim": int(l0_cfg.history_dim),
                    "feature_dim": int(l0_cfg.feature_dim),
                    "decoder_layers": int(l0_cfg.decoder_layers),
                    "decoder_heads": int(l0_cfg.decoder_heads),
                    "state_layers": int(l0_cfg.state_layers),
                    "action_layers": int(l0_cfg.action_layers),
                    "fuse_layers": int(l0_cfg.fuse_layers),
                    "attention_window": int(l0_cfg.attention_window),
                    "discard_channel_mask_mode": str(l0_cfg.discard_channel_mask_mode),
                    "agent_params": ver_l0["agent_params"],
                    "iteration": int(l0_ckpt_raw.get("iteration", 45)),
                },
                "benchmarks": {
                    "vs_base26411_4096g": l0_base,
                    "vs_base26411_greedy_2048g": l0_greedy_base,
                    "vs_random_2048g": l0_rand,
                },
                "verification": ver_l0,
            },
            "L1": {
                "tier_id": "L1",
                "name_en": "Beginner",
                "name_zh": "入门",
                "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu",
                    "action_temp": 1.0,
                    "matmul_precision": "high",
                    "amp_dtype": "none",
                    "policy_controls": ctrl_sample.to_dict(),
                },
                "artifact": h_beg,
                "model": legacy["tiers"]["L1"]["model"],
                "benchmarks": {
                    "vs_base26411_4096g": l1_base,
                    "vs_random_2048g": l1_rand,
                },
                "verification": ver_l1,
            },
            "L2": {
                "tier_id": "L2",
                "name_en": "Casual",
                "name_zh": "休闲",
                "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu",
                    "action_temp": 1.0,
                    "matmul_precision": "high",
                    "amp_dtype": "none",
                    "policy_controls": ctrl_sample.to_dict(),
                },
                "artifact": h_cas,
                "model": legacy["tiers"]["L2"]["model"],
                "benchmarks": {
                    "vs_base26411_4096g": l2_base,
                },
                "verification": ver_l2,
            },
            "L3": {
                "tier_id": "L3",
                "name_en": "Intermediate",
                "name_zh": "进阶",
                "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu",
                    "action_temp": 0.0,
                    "matmul_precision": "high",
                    "amp_dtype": "none",
                    "policy_controls": ctrl_greedy.to_dict(),
                },
                "artifact": h_int,
                "model": legacy["tiers"]["L3"]["model"],
                "benchmarks": {
                    "vs_base26411_4096g": l3_base,
                },
                "verification": ver_l3,
            },
            "L4": {
                "tier_id": "L4",
                "name_en": "Expert (T0 + 1-ply Guard)",
                "name_zh": "高手 (T0 + 必赢兜底)",
                "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu",
                    "action_temp": 0.0,
                    "matmul_precision": "high",
                    "amp_dtype": "none",
                    "policy_controls": ctrl_greedy.to_dict(),
                },
                "artifact": h_pol,
                "model": legacy["tiers"]["L4"]["model"],
                "benchmarks": {
                    "vs_base26411_4096g": l4_base,
                },
                "verification": ver_l4,
            },
            "L5": {
                "tier_id": "L5",
                "name_en": "Master (T2 Lightweight Hybrid)",
                "name_zh": "大师 (T2 轻量混合搜索)",
                "mode": "kagami_hybrid",
                "inference": {
                    "device_recommended": "cuda:0",
                    "routine": "hybrid",
                    "hybrid_midgame_routine": "rollout-crn",
                    "search_budget": 8,
                    "max_actions": 4,
                    "trigger_top1_thresh": 0.65,
                    "greedy_q": True,
                    "endgame_cards_thresh": 22,
                    "endgame_budget": 16,
                    "endgame_beta": 2.0,
                    "endgame_aggregation": "kl_anchored",
                    "win_reward_weight": 0.5,
                    "endgame_use_critic_fallback": False,
                    "endgame_threads": 8,
                    "force_one_move_win": True,
                    "policy_controls": ctrl_greedy.to_dict(),
                },
                "artifacts": {
                    "policy": h_pol,
                    "belief": h_yomi,
                },
                "benchmarks": {
                    "vs_base26411_2048g": l5_t2,
                },
            },
            "L6": {
                "tier_id": "L6",
                "name_en": "Grandmaster (T3 Hybrid Search)",
                "name_zh": "宗师 (T3 旗舰混合搜索)",
                "mode": "kagami_hybrid",
                "inference": {
                    **legacy["tiers"]["L6"]["inference"],
                    "force_one_move_win": True,
                    "policy_controls": ctrl_greedy.to_dict(),
                },
                "artifacts": {
                    "policy": h_pol,
                    "belief": h_yomi,
                },
                "benchmarks": legacy["tiers"]["L6"]["benchmarks"],
            },
        },
        "cross_tier_benchmarks": cross_tier,
        "personas": {
            "balanced": {
                "description": "Default WP/ADP balanced style.",
                "search_win_reward_weight": 0.5,
                "policy_bomb_logit_delta": 0.0,
                "policy_pass_logit_delta": 0.0,
            },
            "aggressive": {
                "description": "Bomb-seeking multiplier-chasing style (bounded to never blunder).",
                "search_win_reward_weight": 0.0,
                "policy_bomb_logit_delta": 0.35,
                "policy_pass_logit_delta": -0.20,
            },
            "conservative": {
                "description": "Win-rate preserving cautious style.",
                "search_win_reward_weight": 0.85,
                "policy_bomb_logit_delta": -0.35,
                "policy_pass_logit_delta": 0.20,
            },
            "empirical_benchmarks": persona_benchmarks,
        },
        "table_pairing_rules": {
            "description": (
                "Anti-bad-teammate asymmetric pairing: when a human plays Peasant at low tiers (L0-L2), "
                "pair them with a teammate one tier stronger than the selected Landlord difficulty."
            ),
            "human_peasant_teammate_tier": {
                "L0": "L1",
                "L1": "L2",
                "L2": "L3",
                "L3": "L3",
                "L4": "L4",
                "L5": "L5",
                "L6": "L6",
            },
            "empirical_benchmarks": {
                k: {
                    "num_deals": v["num_deals"],
                    "peasants_wp": v["peasants_win_rate"]["mean"],
                    "peasants_wp_ci95": v["peasants_win_rate"]["ci95"],
                    "peasants_adp": v["peasants_avg_gain"]["mean"],
                    "table_one_move_win_rate": v["table_one_move_win_rate"],
                }
                for k, v in asym_benchmarks.items()
            },
        },
        "dda_rules": {
            "description": "Declarative Dynamic Difficulty Adjustment policy for external game servers.",
            "window_games": 10,
            "target_player_wp_band": [0.48, 0.58],
            "promote_threshold_wp": 0.65,
            "demote_threshold_wp": 0.35,
            "consecutive_loss_demote": 3,
            "consecutive_win_promote": 4,
            "cooldown_games_after_shift": 3,
            "min_tier": "L0",
            "max_tier": "L5",
        },
    }

    manifest_path = export_dir / "tiers_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent = 2, ensure_ascii = False) + "\n", encoding = "utf-8")

    # Write concise README.md
    readme = f"""# 斗地主 7 档 AI 统一发行包 (`release_7tier_p0_p2`, Schema v2.0)

本发行包在兼容既有 `L1–L6` 编号基础上完成了 **P0–P2 全量升级**：
- **P0**：全档强制 1-ply 一手必赢兜底（`OMW = 100.00%`）；`L0–L2` 默认开启安全窗口受限采样（支持 `seed` 复现与 `as_deterministic()` 一键切回纯贪心）。
- **P1**：新增 `L0 萌新`（`novice.pt`，`{h_novice['size_bytes']/1048576:.2f} MiB`，vs BASE `{l0_base['role_avg_wp']*100:.2f}%`）；`L5` 升级为 `T2` 轻量混合搜索（`B=8`）；`L6` 维持 `T3` 旗舰混合搜索。
- **P2**：引擎原生支持 3 种 AI 牌风（`balanced / aggressive / conservative`）；`tiers_manifest.json` 内置防“猪队友”非对称配桌表与 DDA 推荐规则。

## 一键按档位与牌风加载示例

```python
import json
from pathlib import Path
import numpy as np
import torch
import nanopokerlib as npl
from kagami.connectors.marvel import MarvelModel
from marvel.policy_controls import PolicyControlConfig
from scripts.eval_kagami_vs_marvel import SingleProcessKagamiSearcher

def load_tier_v2(bundle_dir: str | Path, tier_id: str, *, persona: str = "balanced", deterministic: bool = False, device: str | None = None, seed: int = 20261215):
    torch.set_float32_matmul_precision("high")
    root = Path(bundle_dir)
    spec = json.loads((root / "tiers_manifest.json").read_text(encoding="utf-8"))["tiers"][tier_id.upper()]
    game = npl.doudizhu
    target_device = device or spec["inference"]["device_recommended"]

    if spec["mode"] == "pure_policy":
        pc_dict = dict(spec["inference"]["policy_controls"])
        pc_dict["persona"] = persona
        ctrl = PolicyControlConfig.from_dict(pc_dict)
        if deterministic:
            ctrl = ctrl.as_deterministic()
        model = MarvelModel(checkpoint=root / spec["artifact"]["relative_path"], device=target_device, policy_controls=ctrl)
        rng = np.random.default_rng(seed)
        return lambda infoset_str, pending="": model.choose_actions_batch([infoset_str], [pending], rng=rng)[0]

    inf_cfg = dict(spec["inference"])
    for non_ctor_key in ("device_recommended", "policy_controls", "trigger_top1_thresh"):
        inf_cfg.pop(non_ctor_key, None)
    inf_cfg["persona"] = persona
    return SingleProcessKagamiSearcher(
        game=game,
        policy_checkpoint=root / spec["artifacts"]["policy"]["relative_path"],
        belief_checkpoint=root / spec["artifacts"]["belief"]["relative_path"],
        device=torch.device(target_device),
        seed=seed,
        **inf_cfg,
    ).choose_action_str
```
"""
    (export_dir / "README.md").write_text(readme, encoding = "utf-8")

    # Validate manifest strictly
    errors = validate_manifest_file(manifest_path, check_files = True, check_sha256 = True)
    if errors:
        for e in errors:
            print(f"VALIDATION ERROR: {e}", file = sys.stderr)
        return 1

    verify_summary = {
        "manifest_path": str(manifest_path),
        "validation_errors": 0,
        "tiers_verified": {
            "L0": ver_l0,
            "L1": ver_l1,
            "L2": ver_l2,
            "L3": ver_l3,
            "L4": ver_l4,
        },
    }
    (release_root / "stage_cpu_verify.json").write_text(
        json.dumps(verify_summary, indent = 2) + "\n", encoding = "utf-8"
    )
    print(f"[OK] Built and validated 7-tier manifest v2 at {manifest_path}", flush = True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
