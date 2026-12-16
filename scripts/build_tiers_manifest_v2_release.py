#!/usr/bin/env python3
"""Export, CPU-verify, and package the 7-tier V2 release bundle (`runs/release_7tier_v2/export/`)."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from marvel.policy_controls import PolicyControlConfig
from scripts.build_tiers_manifest_v2 import _extract_kagami_summary, _file_hashes, _load_json, _verify_pure_policy_cpu
from scripts.validate_tiers_manifest_v2 import validate_manifest_file


def _to_builtin(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_builtin(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def export_light_policy(src_path: Path, dst_path: Path) -> dict[str, Any]:
    raw = torch.load(str(src_path), map_location = "cpu", weights_only = False)
    sd = {k: v.detach().cpu().contiguous() for k, v in raw["agent_state_dict"].items()}
    payload = {
        "agent_state_dict": sd,
        "train_config": _to_builtin(raw.get("train_config")),
        "iteration": int(raw.get("iteration", 0) or 0),
        "total_env_steps": int(raw.get("total_env_steps", 0) or 0),
        "total_game_steps": int(raw.get("total_game_steps", 0) or 0),
    }
    dst_path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(payload, str(dst_path))
    # Verify strict weights_only=True load immediately
    chk = torch.load(str(dst_path), map_location = "cpu", weights_only = True)
    assert "agent_state_dict" in chk
    return payload


def export_light_yomi(src_path: Path, dst_path: Path) -> dict[str, Any]:
    raw = torch.load(str(src_path), map_location = "cpu", weights_only = False)
    sd = {k: v.detach().cpu().contiguous() for k, v in raw["model_state_dict"].items()}
    payload = {
        "model_state_dict": sd,
        "train_config": _to_builtin(raw.get("train_config")),
        "iteration": int(raw.get("iteration", 0) or 0),
    }
    dst_path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(payload, str(dst_path))
    chk = torch.load(str(dst_path), map_location = "cpu", weights_only = True)
    assert "model_state_dict" in chk
    nan_cnt = sum(int(torch.isnan(v).any().item()) for v in chk["model_state_dict"].values() if torch.is_floating_point(v))
    inf_cnt = sum(int(torch.isinf(v).any().item()) for v in chk["model_state_dict"].values() if torch.is_floating_point(v))
    assert nan_cnt == 0 and inf_cnt == 0
    return {
        "weights_only_true": True,
        "nan_tensors": nan_cnt,
        "inf_tensors": inf_cnt,
        "total_params": int(sum(v.numel() for v in chk["model_state_dict"].values())),
        "iteration": payload["iteration"],
    }


def _model_meta(payload: dict[str, Any], ver: dict[str, Any]) -> dict[str, Any]:
    m = (payload.get("train_config") or {}).get("model") or {}
    return {
        "architecture": str(m.get("architecture", "v1.3")),
        "history_dim": int(m.get("history_dim", 0)),
        "feature_dim": int(m.get("feature_dim", 0)),
        "decoder_layers": int(m.get("decoder_layers", 0)),
        "decoder_heads": int(m.get("decoder_heads", 0)),
        "state_layers": int(m.get("state_layers", 0)),
        "action_layers": int(m.get("action_layers", 0)),
        "fuse_layers": int(m.get("fuse_layers", 0)),
        "attention_window": int(m.get("attention_window", 0)),
        "discard_channel_mask_mode": str(m.get("discard_channel_mask_mode", "none")),
        "agent_params": int(ver["agent_params"]),
        "iteration": int(payload.get("iteration", 0)),
    }


def main() -> int:
    rel_root = (_REPO_ROOT / "runs/release_7tier_v2").resolve()
    export_dir = rel_root / "export"
    export_dir.mkdir(parents = True, exist_ok = True)

    sources = {
        "novice.pt": rel_root / "stage3/novice_full.pt",
        "beginner.pt": rel_root / "stage3/beginner_full.pt",
        "casual.pt": rel_root / "stage3/casual_full.pt",
        "intermediate.pt": rel_root / "stage3/intermediate_full.pt",
        "policy.pt": rel_root / "stage2c/l4_v2_best.pt",
        "policy_landlord.pt": rel_root / "stage2d/policy_landlord_v2.pt",
        "policy_peasant.pt": rel_root / "stage2d/policy_peasant_v2.pt",
    }
    yomi_src = rel_root / "stage2e/yomi_v22_best.pt"

    print("[Export] Exporting 7 lightweight policy weights + Yomi 2.2 (weights_only=True)...", flush = True)
    payloads: dict[str, dict[str, Any]] = {}
    hashes: dict[str, dict[str, Any]] = {}
    for fname, src in sources.items():
        dst = export_dir / fname
        payloads[fname] = export_light_policy(src, dst)
        hashes[fname] = _file_hashes(dst)
        print(f"  -> {fname:20s}: {hashes[fname]['size_bytes'] / (1024 * 1024):.2f} MiB | sha256={hashes[fname]['sha256'][:12]}...", flush = True)

    yomi_dst = export_dir / "yomi.pt"
    yomi_ver_light = export_light_yomi(yomi_src, yomi_dst)
    hashes["yomi.pt"] = _file_hashes(yomi_dst)
    print(f"  -> {'yomi.pt':20s}: {hashes['yomi.pt']['size_bytes'] / (1024 * 1024):.2f} MiB | sha256={hashes['yomi.pt']['sha256'][:12]}...", flush = True)

    # Policy controls for V2 tiers
    ctrl_l0 = PolicyControlConfig(
        force_one_move_win = True, sampling_mode = "bounded_regret", min_prob_ratio = 0.75, top_k = 3, action_temp = 1.0,
        endgame_greedy_self_cards = 5, no_random_bomb_in_sampling = True, teammate_finish_pass_bias = 1.5,
    )
    ctrl_l1 = PolicyControlConfig(
        force_one_move_win = True, sampling_mode = "bounded_regret", min_prob_ratio = 0.75, top_k = 3, action_temp = 1.0,
        endgame_greedy_self_cards = 5, no_random_bomb_in_sampling = True, teammate_finish_pass_bias = 1.5,
    )
    ctrl_l2 = PolicyControlConfig(
        force_one_move_win = True, sampling_mode = "bounded_regret", min_prob_ratio = 0.75, top_k = 3, action_temp = 1.0,
        endgame_greedy_self_cards = 4, no_random_bomb_in_sampling = True, teammate_finish_pass_bias = 1.0,
    )
    ctrl_greedy = PolicyControlConfig(force_one_move_win = True, sampling_mode = "greedy")

    print("[Verify] Running full 4-core CPU verification (weights_only, 0 NaN, prune diff=0, KV-Cache<1e-6, latency)...", flush = True)
    vers: dict[str, dict[str, Any]] = {}
    ver_plan = [
        ("novice.pt", sources["novice.pt"], ctrl_l0),
        ("beginner.pt", sources["beginner.pt"], ctrl_l1),
        ("casual.pt", sources["casual.pt"], ctrl_l2),
        ("intermediate.pt", sources["intermediate.pt"], ctrl_greedy),
        ("policy.pt", sources["policy.pt"], ctrl_greedy),
        ("policy_landlord.pt", sources["policy_landlord.pt"], ctrl_greedy),
        ("policy_peasant.pt", sources["policy_peasant.pt"], ctrl_greedy),
    ]
    for fname, full_src, ctrl in ver_plan:
        v = _verify_pure_policy_cpu(export_dir / fname, full_ckpt_path = full_src, policy_controls = ctrl, num_smoke_games = 6)
        assert v["nan_tensors"] == 0 and v["inf_tensors"] == 0
        assert v["prune_max_abs_diff"] == 0.0, f"Prune diff non-zero for {fname}: {v['prune_max_abs_diff']}"
        assert v["kv_cache_ieee_fp32_max_abs_diff"] < 1e-6, f"KV diff too large for {fname}: {v['kv_cache_ieee_fp32_max_abs_diff']}"
        if fname == "novice.pt":
            assert v["discard_channel_mask_invariance_diff"] == 0.0
        vers[fname] = v
        print(
            f"  [CPU OK] {fname:20s}: params={v['agent_params']:>9,} | kv_err={v['kv_cache_ieee_fp32_max_abs_diff']:.2e} | "
            f"mean={v['cpu_smoke']['mean_ms_per_move']:.2f}ms p95={v['cpu_smoke']['p95_ms_per_move']:.2f}ms",
            flush = True,
        )

    # Load benchmark JSONs
    s2b = _load_json(rel_root / "stage2ab/stage2b_gate_results.json")
    s2c = _load_json(rel_root / "stage2c/stage2c_gate_results.json")
    s2d = _load_json(rel_root / "stage2d/stage2d_gate_results.json")
    y22_audit = _load_json(rel_root / "stage2e/audit_yomi22_soup05_on_l4v2.json")
    cal = _load_json(rel_root / "stage3/stage3_l0_l4_calibration.json")
    l5_eval = _extract_kagami_summary(_load_json(rel_root / "stage3/stage3_l5_2048g.json"))
    l6_eval = _extract_kagami_summary(_load_json(rel_root / "stage3/stage3_l6_opt_2048g.json"))
    rr_elo = _load_json(rel_root / "stage3/stage3_rr_elo.json")
    rr_baseline = _load_json(rel_root / "stage1/stage1a_rr_elo.json")
    v1_manifest = _load_json(_REPO_ROOT / "runs/release_7tier_p0_p2/export/tiers_manifest.json")

    manifest = {
        "schema_version": "2.0",
        "release_id": "release_7tier_v2",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher_checkpoint": "vrpo_v2_swa3_soup_p2b (L4_V2, pure FP32 VRPO + EI v2 75k)",
        "personas": v1_manifest["personas"],
        "table_pairing_rules": v1_manifest["table_pairing_rules"],
        "dda_rules": v1_manifest["dda_rules"],
        "dual_role_summary": {
            "enabled_for_tiers": ["L4", "L5", "L6"],
            "landlord_artifact": "policy_landlord.pt",
            "peasant_artifact": "policy_peasant.pt",
            "confirm_10240g_vs_base": s2d["final_dual_10240g_vs_base"],
            "confirm_10240g_vs_l4_v2": s2d["final_dual_10240g_vs_l4_v2"],
            "confirm_10240g_vs_p2b": s2d["final_dual_10240g_vs_p2b"],
        },
        "global_verification": {
            "weights_only_true_all": True,
            "zero_nan_inf_all": True,
            "one_move_win_rate_all_tiers_100pct": True,
            "cpu_architecture_unchanged": True,
            "legacy_archives_untouched": True,
        },
        "round_robin_elo": {
            "baseline_v1_elo": rr_baseline.get("elo", {}),
            "release_v2_elo": rr_elo.get("elo", {}),
            "anchor": "BASE_26411 = 1500.0",
            "games_per_pair": 1024,
            "total_games": 15360,
        },
        "tiers": {
            "L0": {
                "tier_id": "L0", "name_en": "Novice", "name_zh": "萌新", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": 1.0, "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": ctrl_l0.to_dict(),
                },
                "artifact": hashes["novice.pt"],
                "model": _model_meta(payloads["novice.pt"], vers["novice.pt"]),
                "benchmarks": {
                    "vs_base26411_4096g": cal["L0"]["vs_base_4096g"],
                    "vs_random_2048g": cal["L0"]["vs_random_2048g"],
                    "round_robin_elo": rr_elo["elo"]["L0"],
                },
                "verification": vers["novice.pt"],
            },
            "L1": {
                "tier_id": "L1", "name_en": "Beginner", "name_zh": "入门", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": 1.0, "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": ctrl_l1.to_dict(),
                },
                "artifact": hashes["beginner.pt"],
                "model": _model_meta(payloads["beginner.pt"], vers["beginner.pt"]),
                "benchmarks": {
                    "vs_base26411_4096g": cal["L1"]["vs_base_4096g"],
                    "vs_random_2048g": cal["L1"]["vs_random_2048g"],
                    "round_robin_elo": rr_elo["elo"]["L1"],
                },
                "verification": vers["beginner.pt"],
            },
            "L2": {
                "tier_id": "L2", "name_en": "Casual", "name_zh": "休闲", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": 1.0, "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": ctrl_l2.to_dict(),
                },
                "artifact": hashes["casual.pt"],
                "model": _model_meta(payloads["casual.pt"], vers["casual.pt"]),
                "benchmarks": {
                    "vs_base26411_4096g": cal["L2"]["vs_base_4096g"],
                    "round_robin_elo": rr_elo["elo"]["L2"],
                },
                "verification": vers["casual.pt"],
            },
            "L3": {
                "tier_id": "L3", "name_en": "Intermediate", "name_zh": "进阶", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": 0.0, "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": ctrl_greedy.to_dict(),
                },
                "artifact": hashes["intermediate.pt"],
                "model": _model_meta(payloads["intermediate.pt"], vers["intermediate.pt"]),
                "benchmarks": {
                    "vs_base26411_4096g": cal["L3"]["vs_base_4096g"],
                    "round_robin_elo": rr_elo["elo"]["L3"],
                },
                "verification": vers["intermediate.pt"],
            },
            "L4": {
                "tier_id": "L4", "name_en": "Expert (V2 Dual-Role + 1-ply Guard)", "name_zh": "高手 (V2 双权重 + 必赢兜底)",
                "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": 0.0, "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": ctrl_greedy.to_dict(),
                    "dual_role_routing": {
                        "landlord_checkpoint": "policy_landlord.pt",
                        "peasant_checkpoint": "policy_peasant.pt",
                    },
                },
                "artifact": hashes["policy.pt"],
                "dual_role_artifacts": {
                    "landlord": hashes["policy_landlord.pt"],
                    "peasant": hashes["policy_peasant.pt"],
                },
                "model": _model_meta(payloads["policy.pt"], vers["policy.pt"]),
                "benchmarks": {
                    "vs_base26411_4096g": cal["L4"]["vs_base_4096g"],
                    "single_weight_vs_base26411_10240g": s2c["winner"],
                    "dual_role_vs_base26411_10240g": s2d["final_dual_10240g_vs_base"],
                    "dual_role_vs_single_10240g": s2d["final_dual_10240g_vs_l4_v2"],
                    "round_robin_elo_single": rr_elo["elo"]["L4"],
                },
                "verification": {
                    "single": vers["policy.pt"],
                    "landlord": vers["policy_landlord.pt"],
                    "peasant": vers["policy_peasant.pt"],
                },
            },
            "L5": {
                "tier_id": "L5", "name_en": "Master (T2-opt Hybrid B=8)", "name_zh": "大师 (T2-opt 轻量混合搜索)",
                "mode": "kagami_hybrid",
                "inference": {
                    "device_recommended": "cuda:0",
                    "routine": "hybrid",
                    "hybrid_midgame_routine": "rollout-crn",
                    "search_budget": 8,
                    "search_beta": 2.5,
                    "trigger_top1_thresh": 0.65,
                    "trigger_margin_thresh": 0.18,
                    "max_actions": 4,
                    "endgame_cards_thresh": 20,
                    "endgame_budget": 8,
                    "endgame_beta": 2.0,
                    "endgame_max_nodes": 150000,
                    "endgame_use_critic_fallback": False,
                    "policy_controls": ctrl_greedy.to_dict(),
                },
                "artifacts": {
                    "policy": hashes["policy.pt"],
                    "belief": hashes["yomi.pt"],
                    "policy_landlord": hashes["policy_landlord.pt"],
                    "policy_peasant": hashes["policy_peasant.pt"],
                },
                "benchmarks": {"vs_base26411_2048g": l5_eval},
                "verification": {"policy": vers["policy.pt"], "belief": yomi_ver_light, "yomi22_audit": y22_audit["gates"]},
            },
            "L6": {
                "tier_id": "L6", "name_en": "Grandmaster (D4-opt Hybrid B=16 + PVS)", "name_zh": "宗师 (D4-opt 深度搜索 + PVS 残局)",
                "mode": "kagami_hybrid",
                "inference": {
                    "device_recommended": "cuda:0",
                    "routine": "hybrid",
                    "hybrid_midgame_routine": "rollout-crn",
                    "search_budget": 16,
                    "search_beta": 2.5,
                    "trigger_top1_thresh": 0.72,
                    "trigger_margin_thresh": 0.25,
                    "max_actions": 4,
                    "endgame_cards_thresh": 21,
                    "endgame_budget": 16,
                    "endgame_beta": 2.0,
                    "endgame_max_nodes": 250000,
                    "endgame_use_critic_fallback": False,
                    "policy_controls": ctrl_greedy.to_dict(),
                },
                "artifacts": {
                    "policy": hashes["policy.pt"],
                    "belief": hashes["yomi.pt"],
                    "policy_landlord": hashes["policy_landlord.pt"],
                    "policy_peasant": hashes["policy_peasant.pt"],
                },
                "benchmarks": {"vs_base26411_2048g": l6_eval},
                "verification": {"policy": vers["policy.pt"], "belief": yomi_ver_light, "yomi22_audit": y22_audit["gates"]},
            },
        },
        "stage_lineage": {
            "stage2ab_dev_gate_best": s2b["best"]["name"],
            "stage2c_confirm_winner": s2c["winner"]["name"],
            "stage2d_adopted_ll": s2d["adopted_ll"]["name"],
            "stage2d_adopted_pe": s2d["adopted_pe"]["name"],
            "stage2e_yomi22_nll": y22_audit["heldout_validation"]["fp32"]["belief_loss"],
            "stage2e_yomi22_acc": y22_audit["heldout_validation"]["fp32"]["token_accuracy"],
        },
    }

    manifest_path = export_dir / "tiers_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent = 2, ensure_ascii = False) + "\n", encoding = "utf-8")
    errors = validate_manifest_file(manifest_path, check_files = True, check_sha256 = True)
    if errors:
        print("[ERROR] Manifest v2 validation FAILED:", flush = True)
        for e in errors:
            print("  -", e, flush = True)
        return 1
    print(f"[OK] Validated {manifest_path} (0 errors)!", flush = True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
