#!/usr/bin/env python3
"""Round-robin paired duplicate-deal evaluator & Bradley-Terry Elo fitter for DouDiZhu tiers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from marvel.device import import_tpu_if_available, is_tpu_device, resolve_device
from marvel.eval.arena import MarvelCheckpointPolicy, evaluate_head_to_head
from marvel.policy_controls import PolicyControlConfig


def fit_bradley_terry_elo(names: list[str], wins_matrix: np.ndarray, *, anchor_name: str | None = None, anchor_elo: float = 1500.0) -> dict[str, float]:
    """Fit Bradley-Terry Elo ratings from an N x N matrix of expected wins (wins_matrix[i, j] = games won by i vs j)."""
    n = len(names)
    ratings = np.zeros(n, dtype = np.float64)
    totals = wins_matrix + wins_matrix.T
    for _ in range(500):
        old = ratings.copy()
        for i in range(n):
            w_i = float(wins_matrix[i].sum())
            denom = 0.0
            for j in range(n):
                if i == j or totals[i, j] <= 0.0:
                    continue
                denom += totals[i, j] / (math.exp(ratings[i]) + math.exp(ratings[j]))
            if denom > 0.0 and w_i > 0.0:
                ratings[i] = math.log(w_i / denom)
        ratings -= ratings.mean()
        if float(np.max(np.abs(ratings - old))) < 1e-8:
            break
    elos = ratings * (400.0 / math.log(10.0))
    if anchor_name and anchor_name in names:
        shift = anchor_elo - elos[names.index(anchor_name)]
    else:
        shift = anchor_elo - float(elos.mean())
    return {name: round(float(elos[i] + shift), 1) for i, name in enumerate(names)}


def main() -> None:
    parser = argparse.ArgumentParser(description = "Paired round-robin Elo evaluation for DouDiZhu checkpoints.")
    parser.add_argument("--spec", action = "append", required = True, help = "name=ckpt_path[|controls_json]")
    parser.add_argument("--anchor-name", type = str, default = "BASE_26411")
    parser.add_argument("--num-deals", type = int, default = 512)
    parser.add_argument("--batch-size", type = int, default = 256)
    parser.add_argument("--seed", type = int, default = 20269999)
    parser.add_argument("--device", type = str, default = "auto")
    parser.add_argument("--output-json", type = Path, required = True)
    args = parser.parse_args()

    if str(args.device).lower().startswith("tpu"):
        import_tpu_if_available()
    dev = resolve_device(args.device)
    if is_tpu_device(dev):
        torch.set_float32_matmul_precision("high")

    entries: list[tuple[str, str, PolicyControlConfig | None]] = []
    for raw in args.spec:
        name, rest = raw.split("=", 1)
        if "|" in rest:
            ckpt_p, ctrl_json = rest.split("|", 1)
            ctrl = PolicyControlConfig.from_dict(json.loads(ctrl_json))
        else:
            ckpt_p, ctrl = rest, PolicyControlConfig(force_one_move_win = True, sampling_mode = "greedy")
        entries.append((name.strip(), ckpt_p.strip(), ctrl))

    policies = [
        MarvelCheckpointPolicy(
            name = name,
            checkpoint = ckpt_p,
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = is_tpu_device(dev),
            tpu_matmul_precision = "high",
            policy_controls = ctrl,
        )
        for name, ckpt_p, ctrl in entries
    ]

    n = len(policies)
    names = [p.name for p in policies]
    wins_mat = np.zeros((n, n), dtype = np.float64)
    pair_results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for i in range(n):
            for j in range(i + 1, n):
                res = evaluate_head_to_head(
                    left_policy = policies[i],
                    right_policy = policies[j],
                    game_name = "doudizhu",
                    num_deals = int(args.num_deals),
                    batch_size = int(args.batch_size),
                    seed = int(args.seed),
                )
                g = float(2 * args.num_deals)
                wp = float(res.role_avg_win_rate.mean)
                wins_mat[i, j] = wp * g
                wins_mat[j, i] = (1.0 - wp) * g
                rec = {
                    "left": names[i],
                    "right": names[j],
                    "wp": round(wp, 5),
                    "wp_ci95": round(float(res.role_avg_win_rate.ci95), 5),
                    "adp": round(float(res.role_avg_avg_gain.mean), 5),
                    "adp_ci95": round(float(res.role_avg_avg_gain.ci95), 5),
                    "ll_wp": round(float(res.as_landlord_win_rate.mean), 5),
                    "pe_wp": round(float(res.as_peasants_win_rate.mean), 5),
                }
                pair_results.append(rec)
                print(
                    f"[RR] {names[i]} vs {names[j]}: WP={wp*100:.2f}%±{res.role_avg_win_rate.ci95*100:.2f}% "
                    f"ADP={res.role_avg_avg_gain.mean:+.4f}",
                    flush = True,
                )
    finally:
        for p in policies:
            p.close()

    elos = fit_bradley_terry_elo(names, wins_mat, anchor_name = args.anchor_name)
    out = {
        "seed": int(args.seed),
        "num_deals": int(args.num_deals),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "elo": elos,
        "matchups": pair_results,
    }
    args.output_json.parent.mkdir(parents = True, exist_ok = True)
    args.output_json.write_text(json.dumps(out, indent = 2) + "\n", encoding = "utf-8")
    print("[RR ELO]", json.dumps(elos), flush = True)


if __name__ == "__main__":
    main()
