"""Unit tests for tiers_manifest.json v2 schema validation (L0-L6 + P0/P2 fields)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.validate_tiers_manifest_v2 import validate_manifest_dict, validate_manifest_file


def _write_dummy_weight(path: Path, payload: bytes) -> dict[str, object]:
    path.write_bytes(payload)
    return {
        "filename": path.name,
        "relative_path": path.name,
        "local_path": str(path),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _build_valid_manifest(tmp_path: Path) -> dict[str, object]:
    w_novice = _write_dummy_weight(tmp_path / "novice.pt", b"novice-bytes")
    w_beg = _write_dummy_weight(tmp_path / "beginner.pt", b"beginner-bytes")
    w_cas = _write_dummy_weight(tmp_path / "casual.pt", b"casual-bytes")
    w_int = _write_dummy_weight(tmp_path / "intermediate.pt", b"intermediate-bytes")
    w_pol = _write_dummy_weight(tmp_path / "policy.pt", b"policy-bytes")
    w_yomi = _write_dummy_weight(tmp_path / "yomi.pt", b"yomi-bytes")

    def _pure_tier(tid: str, zh: str, art: dict[str, object], sampled: bool) -> dict[str, object]:
        return {
            "tier_id": tid,
            "name_en": tid,
            "name_zh": zh,
            "mode": "pure_policy",
            "inference": {
                "device_recommended": "cpu",
                "action_temp": 1.0 if sampled else 0.0,
                "matmul_precision": "high",
                "amp_dtype": "none",
                "policy_controls": {
                    "force_one_move_win": True,
                    "sampling_mode": "bounded_regret" if sampled else "greedy",
                    "min_prob_ratio": 0.75,
                    "top_k": 3,
                    "action_temp": 1.0,
                    "persona": "balanced",
                },
            },
            "artifact": art,
            "benchmarks": {"vs_base26411_4096g": {"role_avg_wp": 0.2, "one_move_win_rate": 1.0}},
        }

    return {
        "schema_version": "2.0",
        "release_id": "release_7tier_p0_p2_test",
        "tiers": {
            "L0": _pure_tier("L0", "萌新", w_novice, True),
            "L1": _pure_tier("L1", "入门", w_beg, True),
            "L2": _pure_tier("L2", "休闲", w_cas, True),
            "L3": _pure_tier("L3", "进阶", w_int, False),
            "L4": _pure_tier("L4", "高手", w_pol, False),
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
                    "endgame_cards_thresh": 22,
                    "endgame_budget": 16,
                    "win_reward_weight": 0.5,
                    "policy_controls": {
                        "force_one_move_win": True,
                        "sampling_mode": "greedy",
                        "persona": "balanced",
                    },
                },
                "artifacts": {"policy": w_pol, "belief": w_yomi},
                "benchmarks": {"vs_base26411_4096g": {"role_avg_wp": 0.515, "one_move_win_rate": 1.0}},
            },
            "L6": {
                "tier_id": "L6",
                "name_en": "Grandmaster (T3 Hybrid Search)",
                "name_zh": "宗师 (T3 旗舰混合搜索)",
                "mode": "kagami_hybrid",
                "inference": {
                    "device_recommended": "cuda:0",
                    "routine": "hybrid",
                    "hybrid_midgame_routine": "rollout-crn",
                    "search_budget": 16,
                    "max_actions": 4,
                    "trigger_top1_thresh": 0.65,
                    "endgame_cards_thresh": 22,
                    "endgame_budget": 16,
                    "win_reward_weight": 0.5,
                    "policy_controls": {
                        "force_one_move_win": True,
                        "sampling_mode": "greedy",
                        "persona": "balanced",
                    },
                },
                "artifacts": {"policy": w_pol, "belief": w_yomi},
                "benchmarks": {"vs_base26411_4096g": {"role_avg_wp": 0.516, "one_move_win_rate": 1.0}},
            },
        },
        "personas": {
            "balanced": {"search_win_reward_weight": 0.5, "policy_bomb_logit_delta": 0.0, "policy_pass_logit_delta": 0.0},
            "aggressive": {"search_win_reward_weight": 0.0, "policy_bomb_logit_delta": 0.35, "policy_pass_logit_delta": -0.2},
            "conservative": {"search_win_reward_weight": 0.85, "policy_bomb_logit_delta": -0.35, "policy_pass_logit_delta": 0.2},
        },
        "table_pairing_rules": {
            "description": "Anti-bad-teammate asymmetric pairing for human peasant games",
            "human_peasant_teammate_tier": {
                "L0": "L1",
                "L1": "L2",
                "L2": "L3",
                "L3": "L3",
                "L4": "L4",
                "L5": "L5",
                "L6": "L6",
            },
        },
        "dda_rules": {
            "window_games": 10,
            "target_player_wp_band": [0.48, 0.58],
            "promote_threshold_wp": 0.65,
            "demote_threshold_wp": 0.35,
            "consecutive_loss_demote": 3,
            "min_tier": "L0",
            "max_tier": "L5",
        },
    }


def test_valid_manifest_passes(tmp_path: Path) -> None:
    manifest = _build_valid_manifest(tmp_path)
    p = tmp_path / "tiers_manifest.json"
    p.write_text(json.dumps(manifest), encoding = "utf-8")
    errors = validate_manifest_file(p, check_files = True, check_sha256 = True)
    assert errors == []


def test_missing_tier_or_corrupt_sha_fails(tmp_path: Path) -> None:
    manifest = _build_valid_manifest(tmp_path)
    del manifest["tiers"]["L0"]  # type: ignore[index]
    errors = validate_manifest_dict(manifest, base_dir = tmp_path, check_files = False, check_sha256 = False)
    assert any("L0" in e for e in errors)

    manifest2 = _build_valid_manifest(tmp_path)
    manifest2["tiers"]["L1"]["artifact"]["sha256"] = "0" * 64  # type: ignore[index]
    errors2 = validate_manifest_dict(manifest2, base_dir = tmp_path, check_files = True, check_sha256 = True)
    assert any("sha256" in e.lower() for e in errors2)


def test_invalid_policy_controls_and_pairing_fails(tmp_path: Path) -> None:
    manifest = _build_valid_manifest(tmp_path)
    manifest["tiers"]["L4"]["inference"]["policy_controls"]["force_one_move_win"] = False  # type: ignore[index]
    manifest["table_pairing_rules"]["human_peasant_teammate_tier"]["L0"] = "L99"  # type: ignore[index]
    errors = validate_manifest_dict(manifest, base_dir = tmp_path, check_files = False, check_sha256 = False)
    assert any("force_one_move_win" in e for e in errors)
    assert any("L99" in e for e in errors)
