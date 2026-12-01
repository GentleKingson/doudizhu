#!/usr/bin/env python3
"""Run the full Phase 5 duplicate-deal playing-strength evaluation suite on TPU (and CPU parity check)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

from marvel.device import import_tpu_if_available, resolve_device
from marvel.eval.arena import (
    GreedyNonPassHeuristicPolicy,
    MarvelCheckpointPolicy,
    UniformLegalPolicy,
    evaluate_head_to_head,
    format_head_to_head,
)


def main() -> None:
    import_tpu_if_available()
    parser = argparse.ArgumentParser(description = "Run comprehensive Phase 5 DouDiZhu strength evaluation suite.")
    parser.add_argument("--main-dir", type = Path, required = True, help = "Main VRPO experiment directory (with checkpoints/).")
    parser.add_argument("--fp32-ckpt", type = Path, required = True, help = "FP32 parity checkpoint path.")
    parser.add_argument("--bf16-ckpt", type = Path, required = True, help = "BF16 parity checkpoint path.")
    parser.add_argument("--output-dir", type = Path, required = True, help = "Directory to write JSON evaluation reports.")
    parser.add_argument("--num-deals", type = int, default = 512, help = "Paired duplicate deals per matchup (2x games).")
    parser.add_argument("--batch-size", type = int, default = 256, help = "Parallel evaluation envs.")
    parser.add_argument("--seed", type = int, default = 2026)
    parser.add_argument("--device", type = str, default = "tpu")
    parser.add_argument("--amp-dtype", type = str, default = "none", help = "Eval precision (default exact fp32).")
    parser.add_argument("--cpu-parity-deals", type = int, default = 16, help = "Paired deals for TPU-vs-CPU greedy parity.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents = True, exist_ok = True)
    dev = resolve_device(args.device, allow_fallback = True)
    ckpt_dir = args.main_dir / "checkpoints"
    ckpts = {
        "main_iter50": ckpt_dir / "ckpt_50.pt",
        "main_iter100": ckpt_dir / "ckpt_100.pt",
        "main_iter150": ckpt_dir / "ckpt_150.pt",
        "main_iter200": ckpt_dir / "ckpt_200.pt",
        "fp32_iter25": args.fp32_ckpt,
        "bf16_iter25": args.bf16_ckpt,
    }
    for name, path in ckpts.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint '{name}': {path}")

    print(f"[EvalSuite] Loading checkpoints onto {dev} (amp={args.amp_dtype}, deals={args.num_deals}, batch={args.batch_size})...")
    policies: dict[str, Any] = {
        "random": UniformLegalPolicy("uniform_random"),
        "heuristic": GreedyNonPassHeuristicPolicy("heuristic_nonpass"),
    }
    for name, path in ckpts.items():
        policies[name] = MarvelCheckpointPolicy(
            name = name,
            checkpoint = path,
            device = dev,
            action_temp = 0.0,
            amp_dtype = args.amp_dtype,
            use_compile = True,
        )

    matchups: list[tuple[str, str, str]] = [
        ("main_iter200_vs_random", "main_iter200", "random"),
        ("main_iter200_vs_heuristic", "main_iter200", "heuristic"),
        ("main_iter50_vs_random", "main_iter50", "random"),
        ("main_iter100_vs_random", "main_iter100", "random"),
        ("main_iter200_vs_main_iter50", "main_iter200", "main_iter50"),
        ("main_iter200_vs_main_iter100", "main_iter200", "main_iter100"),
        ("bf16_iter25_vs_fp32_iter25", "bf16_iter25", "fp32_iter25"),
        ("fp32_iter25_vs_random", "fp32_iter25", "random"),
        ("bf16_iter25_vs_random", "bf16_iter25", "random"),
    ]

    summary: dict[str, Any] = {
        "device": str(dev),
        "amp_dtype": args.amp_dtype,
        "num_deals": int(args.num_deals),
        "batch_size": int(args.batch_size),
        "seed": int(args.seed),
        "matchups": {},
    }

    t_suite = time.perf_counter()
    for tag, left_key, right_key in matchups:
        print(f"\n=== Matchup: {tag} ({args.num_deals} paired deals = {2 * args.num_deals} games) ===", flush = True)
        res = evaluate_head_to_head(
            left_policy = policies[left_key],
            right_policy = policies[right_key],
            game_name = "doudizhu",
            num_deals = args.num_deals,
            batch_size = args.batch_size,
            seed = args.seed,
        )
        print(format_head_to_head(res), flush = True)
        rec = res.to_dict()
        summary["matchups"][tag] = rec
        (args.output_dir / f"{tag}.json").write_text(json.dumps(rec, indent = 2) + "\n", encoding = "utf-8")

    # Cross-device deterministic greedy parity: TPU checkpoint loaded strictly on CPU vs TPU!
    if args.cpu_parity_deals > 0:
        print(f"\n=== Cross-Device Portability Parity: TPU vs CPU ({args.cpu_parity_deals} paired deals) ===", flush = True)
        tpu_parity_policy = MarvelCheckpointPolicy(
            name = "main_iter200_tpu_fp32",
            checkpoint = ckpts["main_iter200"],
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = False,
        )
        cpu_policy = MarvelCheckpointPolicy(
            name = "main_iter200_cpu_fp32",
            checkpoint = ckpts["main_iter200"],
            device = "cpu",
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = False,
        )
        tpu_parity_res = evaluate_head_to_head(
            left_policy = tpu_parity_policy,
            right_policy = GreedyNonPassHeuristicPolicy("heuristic_nonpass"),
            game_name = "doudizhu",
            num_deals = args.cpu_parity_deals,
            batch_size = args.cpu_parity_deals,
            seed = args.seed + 7,
        )
        cpu_parity_res = evaluate_head_to_head(
            left_policy = cpu_policy,
            right_policy = GreedyNonPassHeuristicPolicy("heuristic_nonpass"),
            game_name = "doudizhu",
            num_deals = args.cpu_parity_deals,
            batch_size = args.cpu_parity_deals,
            seed = args.seed + 7,
        )
        wr_diff = abs(tpu_parity_res.role_avg_win_rate.mean - cpu_parity_res.role_avg_win_rate.mean)
        gain_diff = abs(tpu_parity_res.role_avg_avg_gain.mean - cpu_parity_res.role_avg_avg_gain.mean)
        parity_rec = {
            "num_deals": int(args.cpu_parity_deals),
            "seed": int(args.seed + 7),
            "tpu": tpu_parity_res.to_dict(),
            "cpu": cpu_parity_res.to_dict(),
            "role_avg_win_rate_abs_diff": float(wr_diff),
            "role_avg_gain_abs_diff": float(gain_diff),
        }
        print(
            f"[CrossDeviceParity] TPU WR={tpu_parity_res.role_avg_win_rate.mean:.4f} Gain={tpu_parity_res.role_avg_avg_gain.mean:+.4f} | "
            f"CPU WR={cpu_parity_res.role_avg_win_rate.mean:.4f} Gain={cpu_parity_res.role_avg_avg_gain.mean:+.4f} | "
            f"WR_diff={wr_diff:.6f} Gain_diff={gain_diff:.6f}",
            flush = True,
        )
        summary["cross_device_parity"] = parity_rec
        (args.output_dir / "cross_device_tpu_vs_cpu_parity.json").write_text(
            json.dumps(parity_rec, indent = 2) + "\n", encoding = "utf-8"
        )

    summary["total_elapsed_sec"] = float(time.perf_counter() - t_suite)
    out_summary = args.output_dir / "eval_suite_summary.json"
    out_summary.write_text(json.dumps(summary, indent = 2) + "\n", encoding = "utf-8")
    print(f"\n[EvalSuite] Completed all matchups in {summary['total_elapsed_sec']:.1f}s -> {out_summary}")


if __name__ == "__main__":
    main()
