#!/usr/bin/env python3
"""Evaluate ROLE_COMBO (Landlord=EXP009_SEG1_SWA3, Peasants=EXP009_SEG2_SWA3) on paired duplicate deals.

Runs inside a single standalone Python process on TPU v5e-1 (or CPU/CUDA) with strict FP32
`tpu_matmul_precision="high"` locked inside `try/finally` to prevent precision pollution.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import torch

import nanopokerlib as npl
from marvel.device import import_tpu_if_available, is_tpu_device, resolve_device
from marvel.eval.arena import (
    HeadToHeadResult,
    MarvelCheckpointPolicy,
    _play_role_pass,
    _summarize,
    format_head_to_head,
)


def evaluate_role_combo_vs_opponent(
    *,
    landlord_policy: MarvelCheckpointPolicy,
    peasants_policy: MarvelCheckpointPolicy,
    opponent_policy: MarvelCheckpointPolicy,
    combo_name: str,
    game_name: str = "doudizhu",
    num_deals: int = 5120,
    batch_size: int = 256,
    seed: int = 20269999,
) -> HeadToHeadResult:
    """Paired duplicate-deal match: ROLE_COMBO (LL=landlord_policy, PE=peasants_policy) vs opponent."""
    game = getattr(npl, game_name)
    t0 = time.perf_counter()

    # Pass A: ROLE_COMBO plays Landlord (using landlord_policy), Opponent plays Peasants
    ll_wins_a, ll_scores_a, *_ = _play_role_pass(
        game = game,
        landlord_policy = landlord_policy,
        peasants_policy = opponent_policy,
        num_deals = num_deals,
        batch_size = batch_size,
        seed = seed,
    )

    # Pass B: Opponent plays Landlord, ROLE_COMBO plays Peasants (using peasants_policy)
    ll_wins_b, ll_scores_b, *_ = _play_role_pass(
        game = game,
        landlord_policy = opponent_policy,
        peasants_policy = peasants_policy,
        num_deals = num_deals,
        batch_size = batch_size,
        seed = seed,
    )
    elapsed = time.perf_counter() - t0

    as_ll_win = ll_wins_a
    as_ll_gain = ll_scores_a
    as_ps_win = 1.0 - ll_wins_b
    as_ps_gain = -ll_scores_b
    role_avg_win = 0.5 * (as_ll_win + as_ps_win)
    role_avg_gain = 0.5 * (as_ll_gain + as_ps_gain)

    return HeadToHeadResult(
        left_name = combo_name,
        right_name = opponent_policy.name,
        num_deals = int(num_deals),
        seed = int(seed),
        elapsed_sec = float(elapsed),
        games_per_sec = float((2 * num_deals) / max(elapsed, 1e-6)),
        as_landlord_win_rate = _summarize(as_ll_win),
        as_landlord_avg_gain = _summarize(as_ll_gain),
        as_peasants_win_rate = _summarize(as_ps_win),
        as_peasants_avg_gain = _summarize(as_ps_gain),
        role_avg_win_rate = _summarize(role_avg_win),
        role_avg_avg_gain = _summarize(role_avg_gain),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description = "Paired duplicate-deal ROLE_COMBO reference eval.")
    parser.add_argument("--landlord-checkpoint", type = Path, required = True)
    parser.add_argument("--peasants-checkpoint", type = Path, required = True)
    parser.add_argument("--base-checkpoint", type = Path, required = True)
    parser.add_argument("--device", type = str, default = "tpu")
    parser.add_argument("--num-deals", type = int, default = 5120)
    parser.add_argument("--batch-size", type = int, default = 256)
    parser.add_argument("--seed", type = int, default = 20269999)
    parser.add_argument("--output-json", type = Path, required = True)
    args = parser.parse_args()

    if str(args.device).lower() != "cpu":
        import_tpu_if_available()
    dev = resolve_device(args.device, allow_fallback = False)

    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        use_compile = is_tpu_device(dev)
        ll_pol = MarvelCheckpointPolicy(
            name = "EXP009_SEG1_SWA3",
            checkpoint = args.landlord_checkpoint,
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = use_compile,
            tpu_matmul_precision = "high",
        )
        pe_pol = MarvelCheckpointPolicy(
            name = "EXP009_SEG2_SWA3",
            checkpoint = args.peasants_checkpoint,
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = use_compile,
            tpu_matmul_precision = "high",
        )
        base_pol = MarvelCheckpointPolicy(
            name = "BASE_26411",
            checkpoint = args.base_checkpoint,
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = use_compile,
            tpu_matmul_precision = "high",
        )

        # Match 1: ROLE_COMBO vs BASE_26411
        res_vs_base = evaluate_role_combo_vs_opponent(
            landlord_policy = ll_pol,
            peasants_policy = pe_pol,
            opponent_policy = base_pol,
            combo_name = "ROLE_COMBO(LL=SEG1_SWA3,PE=SEG2_SWA3)",
            num_deals = args.num_deals,
            batch_size = args.batch_size,
            seed = args.seed,
        )
        assert torch.get_float32_matmul_precision() == "high", (
            f"Matmul precision drifted to {torch.get_float32_matmul_precision()}"
        )
        print(format_head_to_head(res_vs_base), flush = True)

        # Match 2: ROLE_COMBO vs EXP009_SEG2_SWA3
        res_vs_seg2 = evaluate_role_combo_vs_opponent(
            landlord_policy = ll_pol,
            peasants_policy = pe_pol,
            opponent_policy = pe_pol,
            combo_name = "ROLE_COMBO(LL=SEG1_SWA3,PE=SEG2_SWA3)",
            num_deals = args.num_deals,
            batch_size = args.batch_size,
            seed = args.seed,
        )
        assert torch.get_float32_matmul_precision() == "high", (
            f"Matmul precision drifted to {torch.get_float32_matmul_precision()}"
        )
        print(format_head_to_head(res_vs_seg2), flush = True)

        payload: dict[str, Any] = {
            "meta": {
                "combo_name": "ROLE_COMBO(LL=EXP009_SEG1_SWA3,PE=EXP009_SEG2_SWA3)",
                "landlord_checkpoint": str(args.landlord_checkpoint),
                "peasants_checkpoint": str(args.peasants_checkpoint),
                "base_checkpoint": str(args.base_checkpoint),
                "seed": int(args.seed),
                "num_deals": int(args.num_deals),
                "num_games": int(2 * args.num_deals),
                "batch_size": int(args.batch_size),
                "amp_dtype": "none",
                "tpu_matmul_precision": torch.get_float32_matmul_precision(),
                "action_temp": 0.0,
                "device": str(dev),
            },
            "vs_base_26411": asdict(res_vs_base),
            "vs_exp009_seg2_swa3": asdict(res_vs_seg2),
        }
        args.output_json.parent.mkdir(parents = True, exist_ok = True)
        args.output_json.write_text(json.dumps(payload, indent = 2) + "\n", encoding = "utf-8")
        print(f"[ROLE_COMBO] Saved result JSON to {args.output_json}", flush = True)
    finally:
        torch.set_float32_matmul_precision(prev_prec)


if __name__ == "__main__":
    main()
