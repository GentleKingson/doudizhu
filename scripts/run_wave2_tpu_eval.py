#!/usr/bin/env python3
"""Unified TPU v5e-1 calibration runner for Wave 2 (Tasks 5, 6, 7).

Supports two subcommands:
  - ``screen-l0`` : Screen L0 candidate checkpoints against BASE_26411 & RandomLegal.
  - ``calibrate-existing`` : Run full 4096g/2048g pure-policy, persona, and asymmetric-pairing
    calibrations for L1-L4 using existing release weights + P0/P2 controls.
  - ``calibrate-l0`` : Run full 4096g/2048g calibration for the locked novice.pt (L0 vs BASE,
    L0 vs Random, L1 vs L0, and L0 asymmetric pairing).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from marvel.device import import_tpu_if_available

import_tpu_if_available()

from marvel.eval.arena import (
    MarvelCheckpointPolicy,
    UniformLegalPolicy,
    evaluate_asymmetric_table,
    evaluate_head_to_head,
)
from marvel.policy_controls import PolicyControlConfig


SEED_MAIN = 20269999


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(data, indent = 2) + "\n", encoding = "utf-8")
    print(f"[Saved] {path}", flush = True)


def _mk_policy(
    name: str,
    ckpt: Path,
    device: str,
    controls: PolicyControlConfig | None,
    use_compile: bool = False,
) -> MarvelCheckpointPolicy:
    return MarvelCheckpointPolicy(
        name = name,
        checkpoint = ckpt,
        device = device,
        action_temp = 0.0,
        amp_dtype = "none",
        use_compile = use_compile,
        tpu_matmul_precision = "high",
        policy_controls = controls,
    )


def _run_h2h(
    *,
    tag: str,
    left: Any,
    right: Any,
    num_deals: int,
    batch_size: int,
    seed: int,
    out_path: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = evaluate_head_to_head(
        left_policy = left,
        right_policy = right,
        num_deals = num_deals,
        batch_size = batch_size,
        seed = seed,
    )
    dt = time.perf_counter() - t0
    d = res.to_dict()
    tel = res.telemetry or {}
    print(
        f"[{tag}] {2 * num_deals}g in {dt:.1f}s ({res.games_per_sec:.1f} g/s) | "
        f"WP={res.role_avg_win_rate.mean:.4f}±{res.role_avg_win_rate.ci95:.4f} "
        f"ADP={res.role_avg_avg_gain.mean:+.4f}±{res.role_avg_avg_gain.ci95:.4f} | "
        f"LL={res.as_landlord_win_rate.mean:.4f} PE={res.as_peasants_win_rate.mean:.4f} | "
        f"OMW={tel.get('left_one_move_win_rate', 1.0):.4f} "
        f"({tel.get('left_omw_nontrivial_hits', 0)}/{tel.get('left_omw_nontrivial_opps', 0)}) | "
        f"Bomb={tel.get('bomb_game_rate', 0.0):.4f}",
        flush = True,
    )
    _save_json(out_path, d)
    return d


def cmd_screen_l0(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("high")
    ckpt_dir = Path(args.l0_ckpt_dir)
    base_ckpt = Path(args.base_ckpt)
    out_dir = Path(args.out_dir)
    ckpts = sorted(
        ckpt_dir.glob("ckpt_*.pt"),
        key = lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else 999999,
    )
    if not ckpts:
        raise SystemExit(f"No ckpt_*.pt found in {ckpt_dir}")

    ctrl = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "bounded_regret",
        min_prob_ratio = float(args.min_prob_ratio),
        top_k = int(args.top_k),
        action_temp = 1.0,
        persona = "balanced",
    )
    summary: list[dict[str, Any]] = []
    for ckpt in ckpts:
        pol = _mk_policy(ckpt.stem, ckpt, args.device, ctrl, use_compile = args.use_compile)
        base_pol = _mk_policy("BASE_26411", base_ckpt, args.device, None, use_compile = args.use_compile)
        r_base = _run_h2h(
            tag = f"screen_{ckpt.stem}_vs_base",
            left = pol,
            right = base_pol,
            num_deals = int(args.deals_base),
            batch_size = int(args.batch_size),
            seed = SEED_MAIN,
            out_path = out_dir / f"screen_{ckpt.stem}_vs_base.json",
        )
        r_rand = _run_h2h(
            tag = f"screen_{ckpt.stem}_vs_rand",
            left = _mk_policy(ckpt.stem, ckpt, args.device, ctrl, use_compile = args.use_compile),
            right = UniformLegalPolicy("RandomLegal"),
            num_deals = int(args.deals_rand),
            batch_size = int(args.batch_size),
            seed = SEED_MAIN,
            out_path = out_dir / f"screen_{ckpt.stem}_vs_rand.json",
        )
        wp_b = r_base["role_avg_win_rate"]["mean"]
        wp_r = r_rand["role_avg_win_rate"]["mean"]
        omw_b = r_base["telemetry"]["left_one_move_win_rate"]
        in_band = 0.15 <= wp_b <= 0.20 and wp_r >= 0.90 and omw_b >= 0.999
        summary.append({
            "ckpt": str(ckpt),
            "name": ckpt.stem,
            "wp_vs_base": wp_b,
            "wp_vs_base_ci95": r_base["role_avg_win_rate"]["ci95"],
            "adp_vs_base": r_base["role_avg_avg_gain"]["mean"],
            "wp_vs_random": wp_r,
            "omw_vs_base": omw_b,
            "in_target_band": in_band,
        })
    _save_json(out_dir / "l0_screening_summary.json", {"candidates": summary})
    print("\n=== L0 SCREENING TABLE ===", flush = True)
    for row in summary:
        mark = " <-- TARGET" if row["in_target_band"] else ""
        print(
            f"  {row['name']:10s} | vs BASE={row['wp_vs_base']*100:5.2f}%±{row['wp_vs_base_ci95']*100:.2f}% "
            f"| vs Rand={row['wp_vs_random']*100:5.2f}% | OMW={row['omw_vs_base']*100:6.2f}%{mark}",
            flush = True,
        )


def cmd_calibrate_existing(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("high")
    shared = Path(args.shared_dir)
    out_dir = Path(args.out_dir)
    base_ckpt = shared / "ckpt_26411.pt"
    l1_ckpt = shared / "beginner.pt"
    l2_ckpt = shared / "casual.pt"
    l3_ckpt = shared / "intermediate.pt"
    l4_ckpt = shared / "policy.pt"

    ctrl_sample = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "bounded_regret",
        min_prob_ratio = float(args.min_prob_ratio),
        top_k = int(args.top_k),
        action_temp = 1.0,
        persona = "balanced",
    )
    ctrl_greedy = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "greedy",
        persona = "balanced",
    )

    deals_4096 = int(args.deals_main)
    deals_2048 = int(args.deals_cross)
    bsz = int(args.batch_size)
    uc = bool(args.use_compile)

    # 1. L1 (bounded_regret) vs BASE + vs Random
    _run_h2h(
        tag = "L1_sampled_vs_BASE",
        left = _mk_policy("L1_sampled", l1_ckpt, args.device, ctrl_sample, use_compile = uc),
        right = _mk_policy("BASE_26411", base_ckpt, args.device, None, use_compile = uc),
        num_deals = deals_4096,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l1_sampled_vs_base_4096g.json",
    )
    _run_h2h(
        tag = "L1_sampled_vs_Random",
        left = _mk_policy("L1_sampled", l1_ckpt, args.device, ctrl_sample, use_compile = uc),
        right = UniformLegalPolicy("RandomLegal"),
        num_deals = deals_2048,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l1_sampled_vs_random_2048g.json",
    )

    # 2. L2 (bounded_regret) vs BASE + L2 vs L1 + L3 vs L2
    _run_h2h(
        tag = "L2_sampled_vs_BASE",
        left = _mk_policy("L2_sampled", l2_ckpt, args.device, ctrl_sample, use_compile = uc),
        right = _mk_policy("BASE_26411", base_ckpt, args.device, None, use_compile = uc),
        num_deals = deals_4096,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l2_sampled_vs_base_4096g.json",
    )
    _run_h2h(
        tag = "L2_vs_L1_sampled",
        left = _mk_policy("L2_sampled", l2_ckpt, args.device, ctrl_sample, use_compile = uc),
        right = _mk_policy("L1_sampled", l1_ckpt, args.device, ctrl_sample, use_compile = uc),
        num_deals = deals_2048,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l2_vs_l1_2048g.json",
    )
    _run_h2h(
        tag = "L3_vs_L2_sampled",
        left = _mk_policy("L3_guarded", l3_ckpt, args.device, ctrl_greedy, use_compile = uc),
        right = _mk_policy("L2_sampled", l2_ckpt, args.device, ctrl_sample, use_compile = uc),
        num_deals = deals_2048,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l3_vs_l2_2048g.json",
    )

    # 3. L3 & L4 (greedy + 1-ply OMW guard) vs BASE + L4 vs L3
    _run_h2h(
        tag = "L3_guarded_vs_BASE",
        left = _mk_policy("L3_guarded", l3_ckpt, args.device, ctrl_greedy, use_compile = uc),
        right = _mk_policy("BASE_26411", base_ckpt, args.device, None, use_compile = uc),
        num_deals = deals_4096,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l3_guarded_vs_base_4096g.json",
    )
    _run_h2h(
        tag = "L4_guarded_vs_BASE",
        left = _mk_policy("L4_guarded", l4_ckpt, args.device, ctrl_greedy, use_compile = uc),
        right = _mk_policy("BASE_26411", base_ckpt, args.device, None, use_compile = uc),
        num_deals = deals_4096,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l4_guarded_vs_base_4096g.json",
    )
    _run_h2h(
        tag = "L4_guarded_vs_L3",
        left = _mk_policy("L4_guarded", l4_ckpt, args.device, ctrl_greedy, use_compile = uc),
        right = _mk_policy("L3_guarded", l3_ckpt, args.device, ctrl_greedy, use_compile = uc),
        num_deals = deals_2048,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l4_vs_l3_2048g.json",
    )

    # 4. P2 Persona benchmarks on L2 & L4 (aggressive vs conservative vs balanced)
    for tier_name, ckpt_p, base_ctrl in [("L2", l2_ckpt, ctrl_sample), ("L4", l4_ckpt, ctrl_greedy)]:
        for persona in ("aggressive", "conservative"):
            p_cfg = PolicyControlConfig(
                force_one_move_win = True,
                sampling_mode = base_ctrl.sampling_mode,
                min_prob_ratio = base_ctrl.min_prob_ratio,
                top_k = base_ctrl.top_k,
                action_temp = base_ctrl.action_temp,
                persona = persona,
            )
            _run_h2h(
                tag = f"{tier_name}_persona_{persona}_vs_BASE",
                left = _mk_policy(f"{tier_name}_{persona}", ckpt_p, args.device, p_cfg, use_compile = uc),
                right = _mk_policy("BASE_26411", base_ckpt, args.device, None, use_compile = uc),
                num_deals = deals_2048,
                batch_size = bsz,
                seed = SEED_MAIN,
                out_path = out_dir / f"persona_{tier_name.lower()}_{persona}_vs_base_2048g.json",
            )

    # 5. P2 Anti-bad-teammate asymmetric table verification (L1 & L2)
    asym_pairs = [
        ("asym_L1_vs_L1_L1", l1_ckpt, ctrl_sample, l1_ckpt, ctrl_sample, l1_ckpt, ctrl_sample),
        ("asym_L1_vs_L1_L2", l1_ckpt, ctrl_sample, l1_ckpt, ctrl_sample, l2_ckpt, ctrl_sample),
        ("asym_L2_vs_L2_L2", l2_ckpt, ctrl_sample, l2_ckpt, ctrl_sample, l2_ckpt, ctrl_sample),
        ("asym_L2_vs_L2_L3", l2_ckpt, ctrl_sample, l2_ckpt, ctrl_sample, l3_ckpt, ctrl_greedy),
    ]
    for tag, c_ll, cfg_ll, c_p1, cfg_p1, c_p2, cfg_p2 in asym_pairs:
        res = evaluate_asymmetric_table(
            landlord_policy = _mk_policy(f"{tag}_ll", c_ll, args.device, cfg_ll, use_compile = uc),
            peasant1_policy = _mk_policy(f"{tag}_p1", c_p1, args.device, cfg_p1, use_compile = uc),
            peasant2_policy = _mk_policy(f"{tag}_p2", c_p2, args.device, cfg_p2, use_compile = uc),
            num_deals = deals_2048,
            batch_size = bsz,
            seed = SEED_MAIN,
        )
        print(
            f"[{tag}] {deals_2048} deals | Peasant WP={res['peasants_win_rate']['mean']:.4f}±"
            f"{res['peasants_win_rate']['ci95']:.4f} | ADP={res['peasants_avg_gain']['mean']:+.4f} | "
            f"OMW={res['table_one_move_win_rate']:.4f}",
            flush = True,
        )
        _save_json(out_dir / f"{tag}_{deals_2048}d.json", res)


def cmd_calibrate_l0(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("high")
    shared = Path(args.shared_dir)
    out_dir = Path(args.out_dir)
    l0_ckpt = Path(args.l0_ckpt)
    base_ckpt = shared / "ckpt_26411.pt"
    l1_ckpt = shared / "beginner.pt"

    ctrl_sample = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "bounded_regret",
        min_prob_ratio = float(args.min_prob_ratio),
        top_k = int(args.top_k),
        action_temp = 1.0,
        persona = "balanced",
    )
    ctrl_greedy = PolicyControlConfig(
        force_one_move_win = True,
        sampling_mode = "greedy",
        persona = "balanced",
    )

    deals_4096 = int(args.deals_main)
    deals_2048 = int(args.deals_cross)
    bsz = int(args.batch_size)
    uc = bool(args.use_compile)

    _run_h2h(
        tag = "L0_sampled_vs_BASE",
        left = _mk_policy("L0_sampled", l0_ckpt, args.device, ctrl_sample, use_compile = uc),
        right = _mk_policy("BASE_26411", base_ckpt, args.device, None, use_compile = uc),
        num_deals = deals_4096,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l0_sampled_vs_base_4096g.json",
    )
    _run_h2h(
        tag = "L0_greedy_vs_BASE",
        left = _mk_policy("L0_greedy", l0_ckpt, args.device, ctrl_greedy, use_compile = uc),
        right = _mk_policy("BASE_26411", base_ckpt, args.device, None, use_compile = uc),
        num_deals = deals_2048,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l0_greedy_vs_base_2048g.json",
    )
    _run_h2h(
        tag = "L0_sampled_vs_Random",
        left = _mk_policy("L0_sampled", l0_ckpt, args.device, ctrl_sample, use_compile = uc),
        right = UniformLegalPolicy("RandomLegal"),
        num_deals = deals_2048,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l0_sampled_vs_random_2048g.json",
    )
    _run_h2h(
        tag = "L1_vs_L0_sampled",
        left = _mk_policy("L1_sampled", l1_ckpt, args.device, ctrl_sample, use_compile = uc),
        right = _mk_policy("L0_sampled", l0_ckpt, args.device, ctrl_sample, use_compile = uc),
        num_deals = deals_2048,
        batch_size = bsz,
        seed = SEED_MAIN,
        out_path = out_dir / "l1_vs_l0_2048g.json",
    )
    for tag, c_p2 in [("asym_L0_vs_L0_L0", l0_ckpt), ("asym_L0_vs_L0_L1", l1_ckpt)]:
        res = evaluate_asymmetric_table(
            landlord_policy = _mk_policy(f"{tag}_ll", l0_ckpt, args.device, ctrl_sample, use_compile = uc),
            peasant1_policy = _mk_policy(f"{tag}_p1", l0_ckpt, args.device, ctrl_sample, use_compile = uc),
            peasant2_policy = _mk_policy(f"{tag}_p2", c_p2, args.device, ctrl_sample, use_compile = uc),
            num_deals = deals_2048,
            batch_size = bsz,
            seed = SEED_MAIN,
        )
        print(
            f"[{tag}] {deals_2048} deals | Peasant WP={res['peasants_win_rate']['mean']:.4f}±"
            f"{res['peasants_win_rate']['ci95']:.4f} | ADP={res['peasants_avg_gain']['mean']:+.4f} | "
            f"OMW={res['table_one_move_win_rate']:.4f}",
            flush = True,
        )
        _save_json(out_dir / f"{tag}_{deals_2048}d.json", res)


def main() -> None:
    parser = argparse.ArgumentParser(description = "Wave 2 TPU v5e-1 calibration runner.")
    sub = parser.add_subparsers(dest = "cmd", required = True)

    p1 = sub.add_parser("screen-l0")
    p1.add_argument("--l0-ckpt-dir", required = True)
    p1.add_argument("--base-ckpt", required = True)
    p1.add_argument("--out-dir", required = True)
    p1.add_argument("--device", default = "tpu")
    p1.add_argument("--deals-base", type = int, default = 256)
    p1.add_argument("--deals-rand", type = int, default = 128)
    p1.add_argument("--batch-size", type = int, default = 256)
    p1.add_argument("--min-prob-ratio", type = float, default = 0.75)
    p1.add_argument("--top-k", type = int, default = 3)
    p1.add_argument("--use-compile", action = "store_true", default = False)

    p2 = sub.add_parser("calibrate-existing")
    p2.add_argument("--shared-dir", required = True)
    p2.add_argument("--out-dir", required = True)
    p2.add_argument("--device", default = "tpu")
    p2.add_argument("--deals-main", type = int, default = 2048)
    p2.add_argument("--deals-cross", type = int, default = 1024)
    p2.add_argument("--batch-size", type = int, default = 256)
    p2.add_argument("--min-prob-ratio", type = float, default = 0.75)
    p2.add_argument("--top-k", type = int, default = 3)
    p2.add_argument("--use-compile", action = "store_true", default = False)

    p3 = sub.add_parser("calibrate-l0")
    p3.add_argument("--l0-ckpt", required = True)
    p3.add_argument("--shared-dir", required = True)
    p3.add_argument("--out-dir", required = True)
    p3.add_argument("--device", default = "tpu")
    p3.add_argument("--deals-main", type = int, default = 2048)
    p3.add_argument("--deals-cross", type = int, default = 1024)
    p3.add_argument("--batch-size", type = int, default = 256)
    p3.add_argument("--min-prob-ratio", type = float, default = 0.75)
    p3.add_argument("--top-k", type = int, default = 3)
    p3.add_argument("--use-compile", action = "store_true", default = False)

    args = parser.parse_args()
    if args.cmd == "screen-l0":
        cmd_screen_l0(args)
    elif args.cmd == "calibrate-existing":
        cmd_calibrate_existing(args)
    elif args.cmd == "calibrate-l0":
        cmd_calibrate_l0(args)


if __name__ == "__main__":
    main()
