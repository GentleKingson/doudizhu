#!/usr/bin/env python3
"""Resumable Stage 3 Level 1 fast-screen matrix runner on 4xRTX 4090 + 56 cores.

Runs strict paired duplicate-deal evaluations (seed=20261201, 512 deals = 1,024 games,
FP32 `high` greedy, opponent = pure EXP009_SEG2_SWA3) across:
  - Route 3 (endgame-exact): baseline + 6 targeted ablations
  - Route 2 (critic-lookahead): baseline + 4 targeted ablations
  - Route 1 (rollout-crn): 2 lightweight controls (full rollout vs H=4 Critic leaf)
  - Hybrid: auto-selects best Level 1 midgame + best Level 1 endgame (plus optional 2nd combo).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eval_kagami_vs_marvel import evaluate_kagami_vs_marvel, format_result


def _r3_specs() -> list[tuple[str, dict[str, Any]]]:
    base = dict(
        routine = "endgame-exact",
        win_reward_weight = 0.5,
        endgame_cards_thresh = 20,
        endgame_min_player_cards = 0,
        endgame_budget = 32,
        endgame_aggregation = "kl_anchored",
        endgame_beta = 2.0,
        endgame_max_nodes = 150000,
        endgame_trigger_top1_thresh = 1.0,
        search_budget = 32,
        search_beta = 2.0,
    )
    return [
        ("L1_R3_base", dict(base)),
        ("L1_R3_t18", dict(base, endgame_cards_thresh = 18)),
        ("L1_R3_t24", dict(base, endgame_cards_thresh = 24)),
        ("L1_R3_minp6", dict(base, endgame_cards_thresh = 20, endgame_min_player_cards = 6)),
        ("L1_R3_expected", dict(base, endgame_aggregation = "expected")),
        ("L1_R3_b64_beta4", dict(base, endgame_budget = 64, search_budget = 64, endgame_beta = 4.0, search_beta = 4.0)),
        ("L1_R3_b16_beta1_top095", dict(base, endgame_budget = 16, search_budget = 16, endgame_beta = 1.0, search_beta = 1.0, endgame_trigger_top1_thresh = 0.95)),
        ("L1_R3_minp6_beta4_b64", dict(base, endgame_cards_thresh = 20, endgame_min_player_cards = 6, endgame_budget = 64, search_budget = 64, endgame_beta = 4.0, search_beta = 4.0)),
        ("L1_R3_minp6_expected", dict(base, endgame_cards_thresh = 20, endgame_min_player_cards = 6, endgame_aggregation = "expected", endgame_budget = 32, search_budget = 32)),
    ]


def _r2_specs() -> list[tuple[str, dict[str, Any]]]:
    base = dict(
        routine = "critic-lookahead",
        win_reward_weight = 0.5,
        lookahead_depth = 1,
        search_budget = 16,
        search_beta = 1.0,
        max_actions = 6,
        top_p = 0.98,
        trigger_top1_thresh = 0.90,
        search_temp = 0.0,
    )
    return [
        ("L1_R2_base", dict(base)),
        ("L1_R2_beta05_t085", dict(base, search_beta = 0.5, trigger_top1_thresh = 0.85)),
        ("L1_R2_beta20_b32", dict(base, search_budget = 32, search_beta = 2.0, trigger_top1_thresh = 0.90)),
        ("L1_R2_t092_beta10", dict(base, trigger_top1_thresh = 0.92)),
        ("L1_R2_d2_t085", dict(base, lookahead_depth = 2, trigger_top1_thresh = 0.85)),
    ]


def _r1_specs() -> list[tuple[str, dict[str, Any]]]:
    base = dict(
        routine = "rollout-crn",
        win_reward_weight = 0.5,
        search_budget = 16,
        max_actions = 4,
        top_p = 0.98,
        search_beta = 1.0,
        search_temp = 0.0,
        trigger_top1_thresh = 0.88,
        rollout_horizon = None,
    )
    return [
        ("L1_R1_full", dict(base, rollout_horizon = None)),
        ("L1_R1_h4", dict(base, rollout_horizon = 4)),
    ]


def _score_summary(d: dict[str, Any]) -> float:
    """Composite rank score balancing Role-Avg WP gain and ADP gain."""
    wp = float(d["role_avg_win_rate"]["mean"])
    adp = float(d["role_avg_avg_gain"]["mean"])
    return (wp - 0.50) * 100.0 + adp * 10.0


def _short_row(run_id: str, d: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "routine": d["routine"],
        "num_deals": d["num_deals"],
        "elapsed_sec": round(float(d["elapsed_sec"]), 2),
        "role_wp": round(float(d["role_avg_win_rate"]["mean"]) * 100.0, 2),
        "role_wp_ci95": round(float(d["role_avg_win_rate"]["ci95"]) * 100.0, 2),
        "role_adp": round(float(d["role_avg_avg_gain"]["mean"]), 4),
        "role_adp_ci95": round(float(d["role_avg_avg_gain"]["ci95"]), 4),
        "ll_wp": round(float(d["as_landlord_win_rate"]["mean"]) * 100.0, 2),
        "ll_adp": round(float(d["as_landlord_avg_gain"]["mean"]), 4),
        "pe_wp": round(float(d["as_peasants_win_rate"]["mean"]) * 100.0, 2),
        "pe_adp": round(float(d["as_peasants_avg_gain"]["mean"]), 4),
        "bomb_rate": round(float(d["bomb_game_rate"]) * 100.0, 2),
        "mean_bombs": round(float(d["mean_bombs_per_game"]), 3),
        "calls": int(d["search_calls"]),
        "mid_calls": int(d["midgame_search_calls"]),
        "eg_calls": int(d["endgame_search_calls"]),
        "eg_solve_pct": round(float(d["endgame_exact_solve_rate"]) * 100.0, 2),
        "eg_fallback_pct": round(float(d["endgame_fallback_rate"]) * 100.0, 2),
        "mean_ms": round(float(d["mean_search_ms"]), 2),
        "p95_ms": round(float(d["p95_search_ms"]), 2),
        "avg_ms_move": round(float(d["avg_ms_per_move"]), 2),
        "composite_score": round(_score_summary(d), 4),
    }


def _run_or_load(
    *,
    run_id: str,
    spec: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    out_path = out_dir / f"{run_id}.json"
    if out_path.exists() and not args.overwrite:
        data = json.loads(out_path.read_text(encoding = "utf-8"))
        if int(data.get("num_deals", 0)) == int(args.num_deals):
            row = _short_row(run_id, data)
            print(
                f"[CACHED] {run_id:24s} | WP={row['role_wp']:.2f}%±{row['role_wp_ci95']:.2f}% "
                f"ADP={row['role_adp']:+.4f}±{row['role_adp_ci95']:.4f} | "
                f"LL={row['ll_wp']:.2f}%({row['ll_adp']:+.3f}) PE={row['pe_wp']:.2f}%({row['pe_adp']:+.3f}) | "
                f"bombs={row['bomb_rate']:.1f}% eg_solve={row['eg_solve_pct']:.1f}% ({row['elapsed_sec']:.1f}s)",
                flush = True,
            )
            return data

    routine = spec["routine"]
    nw = int(args.num_workers_r3 if routine == "endgame-exact" else args.num_workers_mid)
    bsz = int(args.batch_size_r3 if routine == "endgame-exact" else args.batch_size_mid)
    eg_threads = int(args.endgame_threads_r3 if routine == "endgame-exact" else args.endgame_threads_mid)

    print(f"\n>>> Starting {run_id} (nw={nw}, bsz={bsz}, eg_t={eg_threads}, deals={args.num_deals}) ...", flush = True)
    t0 = time.perf_counter()
    res = evaluate_kagami_vs_marvel(
        policy_checkpoint = args.policy_checkpoint,
        belief_checkpoint = args.belief_checkpoint,
        devices = args.devices,
        num_workers = nw,
        num_deals = int(args.num_deals),
        batch_size = bsz,
        seed = int(args.seed),
        endgame_threads = eg_threads,
        yomi_batch_max_particles = int(args.yomi_batch_max_particles),
        measure_single_latency = 16,
        **spec,
    )
    data = res.to_dict()
    out_path.write_text(json.dumps(data, indent = 2) + "\n", encoding = "utf-8")
    print(format_result(res), flush = True)
    row = _short_row(run_id, data)
    print(
        f"[DONE]   {run_id:24s} | WP={row['role_wp']:.2f}%±{row['role_wp_ci95']:.2f}% "
        f"ADP={row['role_adp']:+.4f}±{row['role_adp_ci95']:.4f} | wall={time.perf_counter() - t0:.1f}s",
        flush = True,
    )
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description = "Run Stage 3 Level 1 fast-screen matrix on 4x4090.")
    parser.add_argument("--policy-checkpoint", type = Path, required = True)
    parser.add_argument("--belief-checkpoint", type = Path, required = True)
    parser.add_argument("--devices", type = str, default = "cuda:0,cuda:1,cuda:2,cuda:3")
    parser.add_argument("--num-deals", type = int, default = 512)
    parser.add_argument("--seed", type = int, default = 20261201)
    parser.add_argument("--num-workers-r3", type = int, default = 8)
    parser.add_argument("--batch-size-r3", type = int, default = 64)
    parser.add_argument("--endgame-threads-r3", type = int, default = 7)
    parser.add_argument("--num-workers-mid", type = int, default = 8)
    parser.add_argument("--batch-size-mid", type = int, default = 32)
    parser.add_argument("--endgame-threads-mid", type = int, default = 7)
    parser.add_argument("--yomi-batch-max-particles", type = int, default = 2048)
    parser.add_argument("--group", type = str, default = "all", choices = ["all", "r3", "r2", "r1", "hybrid"])
    parser.add_argument("--only", type = str, default = "")
    parser.add_argument("--overwrite", action = "store_true", default = False)
    parser.add_argument("--output-dir", type = Path, required = True)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents = True, exist_ok = True)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    all_results: dict[str, dict[str, Any]] = {}
    spec_map: dict[str, dict[str, Any]] = {}

    groups_to_run: list[tuple[str, list[tuple[str, dict[str, Any]]]]] = []
    if args.group in {"all", "r3"}:
        groups_to_run.append(("r3", _r3_specs()))
    if args.group in {"all", "r2"}:
        groups_to_run.append(("r2", _r2_specs()))
    if args.group in {"all", "r1"}:
        groups_to_run.append(("r1", _r1_specs()))

    for _gname, specs in groups_to_run:
        for run_id, spec in specs:
            spec_map[run_id] = spec
            if only_set and run_id not in only_set:
                p = out_dir / f"{run_id}.json"
                if p.exists():
                    all_results[run_id] = json.loads(p.read_text(encoding = "utf-8"))
                continue
            all_results[run_id] = _run_or_load(run_id = run_id, spec = spec, args = args, out_dir = out_dir)

    if args.group in {"all", "hybrid"}:
        # Load any existing R3/R2/R1 JSONs from disk so hybrid can select the best even when invoked with --group hybrid
        for run_id, spec in _r3_specs() + _r2_specs() + _r1_specs():
            spec_map.setdefault(run_id, spec)
            p = out_dir / f"{run_id}.json"
            if run_id not in all_results and p.exists():
                all_results[run_id] = json.loads(p.read_text(encoding = "utf-8"))

        r3_ids = [rid for rid, _ in _r3_specs() if rid in all_results]
        r2_ids = [rid for rid, _ in _r2_specs() if rid in all_results]
        r1_ids = [rid for rid, _ in _r1_specs() if rid in all_results]

        best_r3_id = max(r3_ids, key = lambda rid: _score_summary(all_results[rid])) if r3_ids else "L1_R3_base"
        best_r3_spec = spec_map[best_r3_id]
        best_r2_id = max(r2_ids, key = lambda rid: _score_summary(all_results[rid])) if r2_ids else "L1_R2_base"
        best_r2_spec = spec_map[best_r2_id]

        hyb_specs: list[tuple[str, dict[str, Any]]] = [
            (
                f"L1_HYB_r2_{best_r2_id}_r3_{best_r3_id}",
                dict(
                    routine = "hybrid",
                    hybrid_midgame_routine = "critic-lookahead",
                    win_reward_weight = 0.5,
                    lookahead_depth = best_r2_spec["lookahead_depth"],
                    search_budget = best_r2_spec["search_budget"],
                    search_beta = best_r2_spec["search_beta"],
                    max_actions = best_r2_spec["max_actions"],
                    top_p = best_r2_spec["top_p"],
                    trigger_top1_thresh = best_r2_spec["trigger_top1_thresh"],
                    search_temp = 0.0,
                    endgame_cards_thresh = best_r3_spec["endgame_cards_thresh"],
                    endgame_min_player_cards = best_r3_spec["endgame_min_player_cards"],
                    endgame_budget = best_r3_spec["endgame_budget"],
                    endgame_aggregation = best_r3_spec["endgame_aggregation"],
                    endgame_beta = best_r3_spec["endgame_beta"],
                    endgame_max_nodes = best_r3_spec["endgame_max_nodes"],
                    endgame_trigger_top1_thresh = best_r3_spec["endgame_trigger_top1_thresh"],
                ),
            )
        ]
        # Also test fastest strong D=1 midgame + best R3 endgame if best R2 was D=2
        if best_r2_spec.get("lookahead_depth", 1) == 2 and "L1_R2_t092_beta10" in spec_map:
            d1_spec = spec_map["L1_R2_t092_beta10"]
            hyb_specs.append((
                f"L1_HYB_r2_L1_R2_t092_beta10_r3_{best_r3_id}",
                dict(
                    routine = "hybrid",
                    hybrid_midgame_routine = "critic-lookahead",
                    win_reward_weight = 0.5,
                    lookahead_depth = d1_spec["lookahead_depth"],
                    search_budget = d1_spec["search_budget"],
                    search_beta = d1_spec["search_beta"],
                    max_actions = d1_spec["max_actions"],
                    top_p = d1_spec["top_p"],
                    trigger_top1_thresh = d1_spec["trigger_top1_thresh"],
                    search_temp = 0.0,
                    endgame_cards_thresh = best_r3_spec["endgame_cards_thresh"],
                    endgame_min_player_cards = best_r3_spec["endgame_min_player_cards"],
                    endgame_budget = best_r3_spec["endgame_budget"],
                    endgame_aggregation = best_r3_spec["endgame_aggregation"],
                    endgame_beta = best_r3_spec["endgame_beta"],
                    endgame_max_nodes = best_r3_spec["endgame_max_nodes"],
                    endgame_trigger_top1_thresh = best_r3_spec["endgame_trigger_top1_thresh"],
                ),
            ))
        # If best R1 outperformed best R2, also test R1+R3 hybrid!
        if r1_ids:
            best_r1_id = max(r1_ids, key = lambda rid: _score_summary(all_results[rid]))
            if not r2_ids or _score_summary(all_results[best_r1_id]) > _score_summary(all_results[best_r2_id]):
                best_r1_spec = spec_map[best_r1_id]
                hyb_specs.append((
                    f"L1_HYB_r1_{best_r1_id}_r3_{best_r3_id}",
                    dict(
                        routine = "hybrid",
                        hybrid_midgame_routine = "rollout-crn",
                        win_reward_weight = 0.5,
                        search_budget = best_r1_spec["search_budget"],
                        search_beta = best_r1_spec["search_beta"],
                        max_actions = best_r1_spec["max_actions"],
                        top_p = best_r1_spec["top_p"],
                        trigger_top1_thresh = best_r1_spec["trigger_top1_thresh"],
                        rollout_horizon = best_r1_spec["rollout_horizon"],
                        search_temp = 0.0,
                        endgame_cards_thresh = best_r3_spec["endgame_cards_thresh"],
                        endgame_min_player_cards = best_r3_spec["endgame_min_player_cards"],
                        endgame_budget = best_r3_spec["endgame_budget"],
                        endgame_aggregation = best_r3_spec["endgame_aggregation"],
                        endgame_beta = best_r3_spec["endgame_beta"],
                        endgame_max_nodes = best_r3_spec["endgame_max_nodes"],
                        endgame_trigger_top1_thresh = best_r3_spec["endgame_trigger_top1_thresh"],
                    ),
                ))

        for run_id, spec in hyb_specs:
            if only_set and run_id not in only_set:
                continue
            all_results[run_id] = _run_or_load(run_id = run_id, spec = spec, args = args, out_dir = out_dir)

    summary_rows = [_short_row(rid, d) for rid, d in all_results.items()]
    summary_rows.sort(key = lambda r: -r["composite_score"])
    summary_path = out_dir / "level1_summary.json"
    summary_path.write_text(json.dumps({"rows": summary_rows}, indent = 2) + "\n", encoding = "utf-8")

    print("\n================ LEVEL 1 SUMMARY (sorted by composite WP+ADP) ================", flush = True)
    for row in summary_rows:
        print(
            f"  {row['run_id']:36s} | WP={row['role_wp']:5.2f}%±{row['role_wp_ci95']:.2f}% | "
            f"ADP={row['role_adp']:+.4f}±{row['role_adp_ci95']:.4f} | "
            f"LL={row['ll_wp']:5.2f}%({row['ll_adp']:+.3f}) PE={row['pe_wp']:5.2f}%({row['pe_adp']:+.3f}) | "
            f"Bombs={row['bomb_rate']:4.1f}% | calls={row['calls']:5d} ({row['elapsed_sec']:5.1f}s)",
            flush = True,
        )


if __name__ == "__main__":
    main()
