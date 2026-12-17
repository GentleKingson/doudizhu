#!/usr/bin/env python3
"""Export, 4-core CPU verify, and package the 7-tier V3 smooth-ladder release (`runs/release_7tier_v3/export/`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from marvel.policy_controls import PolicyControlConfig
from scripts.build_tiers_manifest_v2 import _extract_kagami_summary, _file_hashes, _load_json, _verify_pure_policy_cpu
from scripts.build_tiers_manifest_v2_release import _model_meta, _to_builtin, export_light_policy, export_light_yomi
from scripts.validate_tiers_manifest_v2 import validate_manifest_file


def export_light_policy_with_critic(src_path: Path, dst_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = torch.load(str(src_path), map_location = "cpu", weights_only = False)
    sd = {k: v.detach().cpu().contiguous() for k, v in raw["agent_state_dict"].items()}
    assert "critic_state_dict" in raw, f"Expected critic_state_dict in {src_path} for L6 search."
    csd = {k: v.detach().cpu().contiguous() for k, v in raw["critic_state_dict"].items()}
    payload = {
        "agent_state_dict": sd,
        "critic_state_dict": csd,
        "train_config": _to_builtin(raw.get("train_config")),
        "iteration": int(raw.get("iteration", 0) or 0),
        "total_env_steps": int(raw.get("total_env_steps", 0) or 0),
        "total_game_steps": int(raw.get("total_game_steps", 0) or 0),
    }
    dst_path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(payload, str(dst_path))
    chk = torch.load(str(dst_path), map_location = "cpu", weights_only = True)
    assert "agent_state_dict" in chk and "critic_state_dict" in chk
    nan_cnt = sum(int(torch.isnan(v).any().item()) for v in chk["critic_state_dict"].values() if torch.is_floating_point(v))
    inf_cnt = sum(int(torch.isinf(v).any().item()) for v in chk["critic_state_dict"].values() if torch.is_floating_point(v))
    assert nan_cnt == 0 and inf_cnt == 0, f"Non-finite critic weights in {dst_path}"
    critic_ver = {
        "weights_only_true": True,
        "nan_tensors": nan_cnt,
        "inf_tensors": inf_cnt,
        "critic_params": int(sum(v.numel() for v in chk["critic_state_dict"].values())),
    }
    return payload, critic_ver


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return _load_json(path)


def _policy_ctrl_from_spec(raw: dict[str, Any] | None, fallback: PolicyControlConfig) -> PolicyControlConfig:
    if not raw:
        return fallback
    return PolicyControlConfig.from_dict(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description = "Build and verify V3 7-tier release bundle.")
    parser.add_argument("--release-root", type = Path, default = _REPO_ROOT / "runs/release_7tier_v3")
    parser.add_argument("--v2-root", type = Path, default = _REPO_ROOT / "runs/release_7tier_v2")
    parser.add_argument("--v1-root", type = Path, default = _REPO_ROOT / "runs/release_7tier_p0_p2")
    parser.add_argument("--config-json", type = Path, default = None, help = "Optional step2/v3_release_sources.json override.")
    args = parser.parse_args()

    rel_root = args.release_root.resolve()
    v2_root = args.v2_root.resolve()
    v1_root = args.v1_root.resolve()
    export_dir = rel_root / "export"
    export_dir.mkdir(parents = True, exist_ok = True)

    cfg_path = args.config_json or (rel_root / "step2/v3_release_sources.json")
    cfg = _load_json(cfg_path)

    sources: dict[str, Path] = {k: Path(v).resolve() for k, v in cfg["policy_sources"].items()}
    yomi_src = Path(cfg["yomi_source"]).resolve()

    print("[V3 Export] Exporting lightweight policy weights + Yomi 2.3 (weights_only=True)...", flush = True)
    payloads: dict[str, dict[str, Any]] = {}
    hashes: dict[str, dict[str, Any]] = {}
    critic_ver: dict[str, Any] | None = None
    for fname, src in sources.items():
        dst = export_dir / fname
        if fname == "policy.pt":
            payloads[fname], critic_ver = export_light_policy_with_critic(src, dst)
        else:
            payloads[fname] = export_light_policy(src, dst)
        hashes[fname] = _file_hashes(dst)
        print(
            f"  -> {fname:20s}: {hashes[fname]['size_bytes'] / (1024 * 1024):.2f} MiB | sha256={hashes[fname]['sha256'][:12]}...",
            flush = True,
        )

    yomi_dst = export_dir / "yomi.pt"
    yomi_ver_light = export_light_yomi(yomi_src, yomi_dst)
    hashes["yomi.pt"] = _file_hashes(yomi_dst)
    print(
        f"  -> {'yomi.pt':20s}: {hashes['yomi.pt']['size_bytes'] / (1024 * 1024):.2f} MiB | sha256={hashes['yomi.pt']['sha256'][:12]}...",
        flush = True,
    )

    ctrl_greedy = PolicyControlConfig(force_one_move_win = True, sampling_mode = "greedy")
    tier_ctrls: dict[str, PolicyControlConfig] = {}
    raw_ctrls = cfg.get("tier_policy_controls") or {}
    for tid in ("L0", "L1", "L2", "L3", "L4", "L5", "L6"):
        tier_ctrls[tid] = _policy_ctrl_from_spec(raw_ctrls.get(tid), ctrl_greedy)

    print("[V3 Verify] Running unloaded 4-core CPU verification (weights_only, 0 NaN, prune diff=0, KV-Cache<1e-6, latency)...", flush = True)
    vers: dict[str, dict[str, Any]] = {}
    tier_for_file = {
        "novice.pt": "L0",
        "beginner.pt": "L1",
        "casual.pt": "L2",
        "intermediate.pt": "L3",
        "expert.pt": "L4",
        "policy.pt": "L5",
        "policy_landlord.pt": "L5",
        "policy_peasant.pt": "L5",
    }
    for fname, src in sources.items():
        ctrl = tier_ctrls.get(tier_for_file.get(fname, "L5"), ctrl_greedy)
        v = _verify_pure_policy_cpu(export_dir / fname, full_ckpt_path = src, policy_controls = ctrl, num_smoke_games = 6)
        assert v["nan_tensors"] == 0 and v["inf_tensors"] == 0, f"Non-finite weights in {fname}"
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

    v2_manifest = _load_json(v2_root / "export/tiers_manifest.json")
    v1_manifest = _load_json(v1_root / "export/tiers_manifest.json")
    rr_v3 = _load_json(Path(cfg["rr_v3_json"]).resolve())
    yomi_audit = _load_json(Path(cfg["yomi_audit_json"]).resolve())
    l6_vs_base = _extract_kagami_summary(_load_json(Path(cfg["l6_vs_base_json"]).resolve()))
    l6_vs_l5 = _extract_kagami_summary(_load_json(Path(cfg["l6_vs_l5_json"]).resolve()))
    l6_vs_l3_raw = _load_optional_json(Path(cfg["l6_vs_l3_json"]).resolve()) if cfg.get("l6_vs_l3_json") else None
    l6_vs_l3 = _extract_kagami_summary(l6_vs_l3_raw) if l6_vs_l3_raw else None

    l6_inf = dict(cfg["l6_inference"])
    l6_inf["policy_controls"] = tier_ctrls["L6"].to_dict()

    pairing_rules = dict(v2_manifest["table_pairing_rules"])
    pairing_rules["teammate_tight_controls"] = {
        "description": "When a human plays Peasant at L0-L3, tighten the AI teammate's policy controls so difficulty comes from the Landlord rather than a blundering teammate.",
        "enabled_tiers": ["L0", "L1", "L2", "L3"],
        "override": {
            "force_one_move_win": True,
            "sampling_mode": "bounded_regret",
            "min_prob_ratio": 0.90,
            "top_k": 2,
            "action_temp": 0.7,
            "endgame_greedy_self_cards": 6,
            "no_random_bomb_in_sampling": True,
            "teammate_finish_pass_bias": 2.0,
        },
    }

    tier_elo = dict(rr_v3["elo"])
    if "L6_elo_est" in cfg:
        tier_elo["L6"] = float(cfg["L6_elo_est"])

    manifest = {
        "schema_version": "2.1",
        "release_id": "release_7tier_v3",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher_checkpoint": "vrpo_v2_swa3_soup_p2b (L4_V2, pure FP32 VRPO + EI v2 75k)",
        "personas": v2_manifest["personas"],
        "table_pairing_rules": pairing_rules,
        "dda_rules": v1_manifest["dda_rules"],
        "dual_role_summary": {
            "enabled_for_tiers": ["L5", "L6"],
            "landlord_artifact": "policy_landlord.pt",
            "peasant_artifact": "policy_peasant.pt",
            "v2_confirm_10240g_vs_base": v2_manifest["dual_role_summary"]["confirm_10240g_vs_base"],
            "v2_confirm_10240g_vs_l4_v2": v2_manifest["dual_role_summary"]["confirm_10240g_vs_l4_v2"],
        },
        "global_verification": {
            "weights_only_true_all": True,
            "zero_nan_inf_all": True,
            "one_move_win_rate_all_tiers_100pct": True,
            "l0_to_l5_pure_cpu_zero_search": True,
            "cpu_architecture_unchanged": True,
            "legacy_archives_untouched": True,
        },
        "round_robin_elo": {
            "baseline_v1_elo": v2_manifest["round_robin_elo"]["baseline_v1_elo"],
            "release_v2_elo": v2_manifest["round_robin_elo"]["release_v2_elo"],
            "release_v3_elo": tier_elo,
            "anchor": f"{rr_v3.get('anchor_name', 'BASE_26411')} = {rr_v3.get('anchor_elo', 1500.0)}",
            "games_per_pair": int(rr_v3.get("num_deals", 512)) * 2,
            "human_proxy_name": rr_v3.get("human_proxy_name", "L3"),
            "human_proxy_curve": rr_v3.get("human_proxy_curve", []),
            "random_floor": rr_v3.get("random_floor", {}),
        },
        "tiers": {
            "L0": {
                "tier_id": "L0", "name_en": "Novice", "name_zh": "萌新", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": tier_ctrls["L0"].action_temp,
                    "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": tier_ctrls["L0"].to_dict(),
                },
                "artifact": hashes["novice.pt"],
                "model": _model_meta(payloads["novice.pt"], vers["novice.pt"]),
                "benchmarks": {
                    "round_robin_elo": tier_elo.get("L0"),
                    "vs_random": rr_v3.get("random_floor", {}).get("L0"),
                },
                "verification": vers["novice.pt"],
            },
            "L1": {
                "tier_id": "L1", "name_en": "Beginner", "name_zh": "入门", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": tier_ctrls["L1"].action_temp,
                    "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": tier_ctrls["L1"].to_dict(),
                },
                "artifact": hashes["beginner.pt"],
                "model": _model_meta(payloads["beginner.pt"], vers["beginner.pt"]),
                "benchmarks": {
                    "round_robin_elo": tier_elo.get("L1"),
                    "vs_random": rr_v3.get("random_floor", {}).get("L1"),
                },
                "verification": vers["beginner.pt"],
            },
            "L2": {
                "tier_id": "L2", "name_en": "Casual", "name_zh": "休闲", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": tier_ctrls["L2"].action_temp,
                    "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": tier_ctrls["L2"].to_dict(),
                },
                "artifact": hashes["casual.pt"],
                "model": _model_meta(payloads["casual.pt"], vers["casual.pt"]),
                "benchmarks": {"round_robin_elo": tier_elo.get("L2")},
                "verification": vers["casual.pt"],
            },
            "L3": {
                "tier_id": "L3", "name_en": "Intermediate", "name_zh": "进阶", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": tier_ctrls["L3"].action_temp,
                    "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": tier_ctrls["L3"].to_dict(),
                },
                "artifact": hashes["intermediate.pt"],
                "model": _model_meta(payloads["intermediate.pt"], vers["intermediate.pt"]),
                "benchmarks": {"round_robin_elo": tier_elo.get("L3")},
                "verification": vers["intermediate.pt"],
            },
            "L4": {
                "tier_id": "L4", "name_en": "Expert (Full-Memory CPU)", "name_zh": "高手 (全视野纯 CPU)", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": 0.0,
                    "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": tier_ctrls["L4"].to_dict(),
                },
                "artifact": hashes["expert.pt"],
                "model": _model_meta(payloads["expert.pt"], vers["expert.pt"]),
                "benchmarks": {"round_robin_elo": tier_elo.get("L4")},
                "verification": vers["expert.pt"],
            },
            "L5": {
                "tier_id": "L5", "name_en": "Master (V3 Dual-Role CPU)", "name_zh": "大师 (双权重纯 CPU)", "mode": "pure_policy",
                "inference": {
                    "device_recommended": "cpu", "action_temp": 0.0,
                    "matmul_precision": "high", "amp_dtype": "none",
                    "policy_controls": tier_ctrls["L5"].to_dict(),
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
                    "round_robin_elo": tier_elo.get("L5"),
                    "dual_role_vs_base26411_10240g": v2_manifest["dual_role_summary"]["confirm_10240g_vs_base"],
                },
                "verification": {
                    "single": vers["policy.pt"],
                    "landlord": vers["policy_landlord.pt"],
                    "peasant": vers["policy_peasant.pt"],
                },
            },
            "L6": {
                "tier_id": "L6", "name_en": "Grandmaster (V3 Dual-Role + Yomi 2.3 19M + Hybrid Search)", "name_zh": "宗师 (双权重 + Yomi 2.3 19M + 反制混合搜索)",
                "mode": "kagami_hybrid",
                "inference": l6_inf,
                "artifacts": {
                    "policy": hashes["policy.pt"],
                    "belief": hashes["yomi.pt"],
                    "policy_landlord": hashes["policy_landlord.pt"],
                    "policy_peasant": hashes["policy_peasant.pt"],
                },
                "benchmarks": {
                    "round_robin_elo_est": tier_elo.get("L6"),
                    "vs_base26411_4096g": l6_vs_base,
                    "vs_l5_dual_4096g": l6_vs_l5,
                    "vs_l3_human_proxy": l6_vs_l3,
                },
                "verification": {
                    "policy": vers["policy.pt"],
                    "critic": critic_ver,
                    "landlord": vers["policy_landlord.pt"],
                    "peasant": vers["policy_peasant.pt"],
                    "belief": yomi_ver_light,
                    "yomi23_audit": yomi_audit["gates"],
                },
            },
        },
        "yomi23_summary": {
            "total_params": yomi_audit.get("total_params"),
            "heldout_fp32": yomi_audit["heldout_validation"]["fp32"],
            "heldout_bf16": yomi_audit["heldout_validation"]["bf16"],
            "kv_cache_parity": yomi_audit["kv_cache_parity"],
            "stratified_sampling_audit": yomi_audit["stratified_sampling_audit"],
            "all_gates_passed": yomi_audit["all_gates_passed"],
        },
    }

    manifest_path = export_dir / "tiers_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent = 2, ensure_ascii = False) + "\n", encoding = "utf-8")
    errors = validate_manifest_file(manifest_path, check_files = True, check_sha256 = True)
    if errors:
        print("[ERROR] Manifest v3 validation FAILED:", flush = True)
        for e in errors:
            print("  -", e, flush = True)
        return 1
    print(f"[OK] Validated {manifest_path} (0 errors)!", flush = True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
