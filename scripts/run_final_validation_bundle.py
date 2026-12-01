#!/usr/bin/env python3
"""Final validation bundle run on live Colab TPU:
1. Original CPU baseline vs migrated TPU matched-seed/matched-budget convergence & head-to-head strength
   (512 paired duplicate deals = 1,024 games/matchup, fixed seed=2026)
2. Automated batch-size & parallelism autotuner (`scripts/tpu_autotune.py`)
3. Full ecosystem E2E verification: Yomi `BeliefTrainer` + Kagami `DoudizhuInferenceEngine` using TPU ckpt_200.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch

from marvel.config import TrainConfig
from marvel.device import import_tpu_if_available, resolve_device
from marvel.eval.arena import (
    GreedyNonPassHeuristicPolicy,
    MarvelCheckpointPolicy,
    UniformLegalPolicy,
    evaluate_head_to_head,
    format_head_to_head,
)
from marvel.training.vrpo import VRPOTrainer


def _load_metrics_csv(path: Path) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    with path.open(encoding = "utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                out.setdefault(int(row["step"]), {})[row["key"]] = float(row["value"])
            except ValueError:
                pass
    return out


def main() -> None:
    import_tpu_if_available()
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-orig-ckpt", type = Path, required = True)
    parser.add_argument("--cpu-orig-metrics", type = Path, required = True)
    parser.add_argument("--tpu-main-ckpt", type = Path, required = True)
    parser.add_argument("--output-dir", type = Path, required = True)
    parser.add_argument("--num-deals", type = int, default = 512)
    parser.add_argument("--batch-size", type = int, default = 256)
    parser.add_argument("--seed", type = int, default = 2026)
    args = parser.parse_args()

    args.output_dir.mkdir(parents = True, exist_ok = True)
    dev = resolve_device("tpu", allow_fallback = True)
    report: dict[str, Any] = {"device": str(dev)}

    # ------------------------------------------------------------------
    # Part 1: Matched-budget TPU run vs original untouched CPU baseline
    # ------------------------------------------------------------------
    print("\n=== [Part 1A] Matched-Config TPU VRPO (seed=0, C=64, R=32, MB=2, 3 iters) vs Original CPU Baseline ===", flush = True)
    matched_dir = args.output_dir / "tpu_matched_cpu_baseline"
    os.environ["WANDB_DISABLED"] = "true"
    cfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu",
        device = str(dev),
        use_compile = True,
        amp_dtype = "bf16",
        tpu_matmul_precision = "medium",
        action_encoder_mode = "vocab",
        compile_train_step = True,
        seed = 0,
        total_iterations = 3,
        checkpoint_interval = 3,
        param_stats_interval = 3,
        rollout_batch_size = 32,
        collect_batch_size = 64,
        mini_batches = 2,
        replay_buffer_scale = 4,
        logging_dir = str(matched_dir),
    )
    cfg.optimizer.muon_cast_dtype = "bf16"
    cfg.vrpo.replay_buffer_device = "cpu"
    cfg.vrpo.replay_buffer_compact = True
    t0 = time.perf_counter()
    VRPOTrainer(cfg).run()
    matched_sec = time.perf_counter() - t0
    tpu_matched_ckpt = matched_dir / "checkpoints" / "ckpt_3.pt"
    assert tpu_matched_ckpt.is_file(), f"Missing {tpu_matched_ckpt}"

    cpu_m = _load_metrics_csv(args.cpu_orig_metrics)
    tpu_m = _load_metrics_csv(matched_dir / "metrics.csv")
    compare_keys = [
        "agent/pg_loss",
        "agent/kl_unif",
        "agent/kl_ref",
        "critic/qv_lbd_loss",
        "critic/qv_td1_loss",
        "statistics/game_steps_mean",
    ]
    curve_diff: dict[str, Any] = {}
    for step in (1, 2, 3):
        curve_diff[str(step)] = {
            k: {
                "cpu_orig": cpu_m.get(step, {}).get(k),
                "tpu_matched": tpu_m.get(step, {}).get(k),
            }
            for k in compare_keys
        }
    print(f"[Part 1A] Matched 3-iter TPU run finished in {matched_sec:.2f}s (vs 197.58s CPU baseline).", flush = True)
    for step in (1, 2, 3):
        print(f"  Step {step}:", {k: (round(v['cpu_orig'], 5) if v['cpu_orig'] is not None else None, round(v['tpu_matched'], 5) if v['tpu_matched'] is not None else None) for k, v in curve_diff[str(step)].items()}, flush = True)

    print(f"\n=== [Part 1B] Head-to-Head Playing Strength: Original CPU Model vs TPU Models ({args.num_deals} paired deals = {2 * args.num_deals} games) ===", flush = True)
    p_cpu_orig = MarvelCheckpointPolicy(name = "cpu_orig_iter3", checkpoint = args.cpu_orig_ckpt, device = dev, action_temp = 0.0, amp_dtype = "none", use_compile = True)
    p_tpu_matched = MarvelCheckpointPolicy(name = "tpu_matched_iter3", checkpoint = tpu_matched_ckpt, device = dev, action_temp = 0.0, amp_dtype = "none", use_compile = True)
    p_tpu_main200 = MarvelCheckpointPolicy(name = "tpu_main_iter200", checkpoint = args.tpu_main_ckpt, device = dev, action_temp = 0.0, amp_dtype = "none", use_compile = True)
    p_rand = UniformLegalPolicy("uniform_random")
    p_heur = GreedyNonPassHeuristicPolicy("heuristic_nonpass")

    h2h_specs = [
        ("cpu_orig_iter3_vs_random", p_cpu_orig, p_rand),
        ("cpu_orig_iter3_vs_heuristic", p_cpu_orig, p_heur),
        ("tpu_matched_iter3_vs_cpu_orig_iter3", p_tpu_matched, p_cpu_orig),
        ("tpu_main_iter200_vs_cpu_orig_iter3", p_tpu_main200, p_cpu_orig),
    ]
    h2h_results: dict[str, Any] = {}
    for tag, left, right in h2h_specs:
        res = evaluate_head_to_head(
            left_policy = left,
            right_policy = right,
            game_name = "doudizhu",
            num_deals = args.num_deals,
            batch_size = args.batch_size,
            seed = args.seed,
        )
        print(format_head_to_head(res), flush = True)
        h2h_results[tag] = res.to_dict()
        (args.output_dir / f"{tag}.json").write_text(json.dumps(res.to_dict(), indent = 2) + "\n", encoding = "utf-8")

    report["cpu_vs_tpu_comparison"] = {
        "matched_3iter_tpu_sec": matched_sec,
        "cpu_orig_3iter_sec": 197.57767,
        "convergence_curve": curve_diff,
        "matchups": h2h_results,
    }

    # ------------------------------------------------------------------
    # Part 2: Yomi BeliefTrainer + Kagami Search E2E with TPU ckpt_200.pt
    # ------------------------------------------------------------------
    print("\n=== [Part 2] Yomi BeliefTrainer (TPU) + Kagami Search E2E Verification ===", flush = True)
    yomi_dir = args.output_dir / "yomi_tpu_verify"
    yomi_cmd = [
        sys.executable, "-m", "yomi.train",
        "--game-name", "doudizhu",
        "--device", str(dev),
        "--policy-checkpoint-path", str(args.tpu_main_ckpt),
        "--logging-dir", str(yomi_dir),
        "--run-name", "yomi_tpu_verify",
        "--total-iterations", "2",
        "--checkpoint-interval", "2",
        "--validation-interval", "2",
        "--param-stats-interval", "2",
        "--rollout-batch-size", "16",
        "--collect-interval", "4",
        "--collect-warmup-steps", "4",
        "--no-use-compile",
        "--amp-dtype", "bf16",
    ]
    env = os.environ.copy()
    env["WANDB_DISABLED"] = "true"
    t_yomi = time.perf_counter()
    # Note: run in current process? No, subprocess would contend on /dev/vfio/0! Run BeliefTrainer directly in-process!
    from yomi.config import TrainConfig as YomiTrainConfig
    from yomi.training.trainer import BeliefTrainer

    yomi_cfg = YomiTrainConfig(
        game_name = "doudizhu",
        device = str(dev),
        policy_checkpoint_path = str(args.tpu_main_ckpt),
        logging_dir = str(yomi_dir),
        run_name = "yomi_tpu_verify",
        total_iterations = 2,
        checkpoint_interval = 2,
        validation_interval = 2,
        param_stats_interval = 2,
        rollout_batch_size = 16,
        collect_interval = 4,
        collect_warmup_steps = 4,
        use_compile = False,
        amp_dtype = "bf16",
    )
    BeliefTrainer(yomi_cfg).run()
    yomi_sec = time.perf_counter() - t_yomi
    yomi_ckpt = yomi_dir / "checkpoints" / "ckpt_2.pt"
    yomi_metrics = _load_metrics_csv(yomi_dir / "metrics.csv")
    yomi_nonfinite = [
        (s, k, v) for s, row in yomi_metrics.items() for k, v in row.items() if not math.isfinite(v)
    ]
    assert yomi_ckpt.is_file(), f"Missing Yomi checkpoint: {yomi_ckpt}"
    assert len(yomi_nonfinite) == 0, f"Yomi non-finite metrics: {yomi_nonfinite}"
    print(f"[Part 2A] Yomi BeliefTrainer 2 iters on {dev} OK in {yomi_sec:.2f}s (ckpt={yomi_ckpt.stat().st_size} B, 0 NaN/Inf).", flush = True)

    # Verify Kagami direct, update-equiv, and local-subgame inference using TPU ckpt_200 + Yomi belief ckpt!
    from evaluations.core.socket_worker import PolicyWorkerRequest
    from evaluations.doudizhu.agents.marvel import _policy_factory

    # Valid full-DouDiZhu Landlord opening infoset (17 private + 3 public bottom cards = 20 cards)
    test_infoset = "L+3345566778899TJQK|L+345"
    kagami_results: dict[str, Any] = {}
    for mode, routine, extra in [
        ("direct", "local-subgame", {}),
        ("search", "update-equiv", {"belief_checkpoint": str(yomi_ckpt), "search_budget": 4}),
        ("search", "local-subgame", {"belief_checkpoint": str(yomi_ckpt), "search_budget": 4, "search_floor": 2}),
    ]:
        tag = mode if mode == "direct" else f"search_{routine}"
        policy_fn = _policy_factory(
            checkpoint = str(args.tpu_main_ckpt),
            mode = mode,
            device = str(dev),
            routine = routine,
            **extra,
        )
        t_k = time.perf_counter()
        chosen_actions = policy_fn([PolicyWorkerRequest(request_id = "0", infoset_str = test_infoset)])
        assert len(chosen_actions) == 1 and bool(chosen_actions[0]), f"Empty action from Kagami {tag}"
        kagami_results[tag] = {
            "chosen_action": chosen_actions[0],
            "elapsed_sec": time.perf_counter() - t_k,
        }
        print(f"[Part 2B] Kagami {tag} on {dev}: {kagami_results[tag]}", flush = True)

    report["ecosystem_e2e"] = {
        "yomi_tpu_2iter_sec": yomi_sec,
        "yomi_ckpt_size_bytes": yomi_ckpt.stat().st_size,
        "yomi_nonfinite_count": len(yomi_nonfinite),
        "yomi_step2_metrics": {k: v for k, v in yomi_metrics.get(2, {}).items() if not k.startswith("model_stats/")},
        "kagami_device": str(dev),
        "kagami_modes": kagami_results,
    }

    out_path = args.output_dir / "final_validation_bundle.json"
    out_path.write_text(json.dumps(report, indent = 2) + "\n", encoding = "utf-8")
    print(f"\n[ValidationBundle] Saved report to {out_path}", flush = True)


if __name__ == "__main__":
    main()
