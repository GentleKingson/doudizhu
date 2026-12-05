#!/usr/bin/env python3
"""Stage 3 Level 2 high-confidence independent confirmation runner (seed=20269999, 2560 deals = 5120 games).

For each selected Top-K candidate config, runs strict paired duplicate-deal evaluations
in FP32 `high` greedy mode against BOTH benchmarks:
  - Benchmark A (Pure Search Gain): Search(EXP009_SEG2_SWA3) vs EXP009_SEG2_SWA3 (+ 30 divergences)
  - Benchmark B (Cross-Gen Anchor): Search(EXP009_SEG2_SWA3) vs BASE_26411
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


def _run_one(
    *,
    tag: str,
    policy_checkpoint: Path,
    opponent_checkpoint: Path,
    belief_checkpoint: Path,
    devices: str,
    seed: int,
    num_deals: int,
    spec: dict[str, Any],
    dump_divergences: int,
    measure_single_latency: int,
    out_path: Path,
    overwrite: bool,
) -> dict[str, Any]:
    if out_path.exists() and not overwrite:
        data = json.loads(out_path.read_text(encoding = "utf-8"))
        if int(data.get("num_deals", 0)) == int(num_deals):
            print(f"[CACHED] {tag} ({out_path.name})", flush = True)
            return data

    nw = int(spec.get("num_workers", 8))
    bsz = int(spec.get("batch_size", 64))
    eg_t = int(spec.get("endgame_threads", 7))
    yomi_max = int(spec.get("yomi_batch_max_particles", 2048))
    eval_kwargs = {
        k: v
        for k, v in spec.items()
        if k not in {"id", "num_deals", "num_workers", "batch_size", "endgame_threads", "yomi_batch_max_particles"}
    }

    print(
        f"\n>>> [Level 2] Starting {tag} (deals={num_deals} -> {2*num_deals} games, seed={seed}, "
        f"nw={nw}, bsz={bsz}, eg_t={eg_t}) ...",
        flush = True,
    )
    t0 = time.perf_counter()
    res = evaluate_kagami_vs_marvel(
        policy_checkpoint = policy_checkpoint,
        opponent_checkpoint = opponent_checkpoint,
        belief_checkpoint = belief_checkpoint,
        devices = devices,
        num_workers = nw,
        num_deals = num_deals,
        batch_size = bsz,
        seed = seed,
        endgame_threads = eg_t,
        yomi_batch_max_particles = yomi_max,
        dump_divergences = dump_divergences,
        measure_single_latency = measure_single_latency,
        **eval_kwargs,
    )
    data = res.to_dict()
    out_path.parent.mkdir(parents = True, exist_ok = True)
    out_path.write_text(json.dumps(data, indent = 2) + "\n", encoding = "utf-8")
    print(format_result(res), flush = True)
    print(f"[DONE] {tag} wall={time.perf_counter() - t0:.1f}s -> {out_path}", flush = True)
    return data


def _summarize_divergences(divs: list[dict[str, Any]]) -> dict[str, Any]:
    if not divs:
        return {"count": 0}
    by_role: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    bomb_added = 0
    bomb_avoided = 0
    pass_to_play = 0
    play_to_pass = 0
    rem_cards: list[int] = []
    for d in divs:
        r = str(d.get("role", "?"))
        k = str(d.get("search_kind", "?"))
        by_role[r] = by_role.get(r, 0) + 1
        by_kind[k] = by_kind.get(k, 0) + 1
        rem_cards.append(int(d.get("tot_rem_cards", 0)))
        ba = str(d.get("base_action", "")).upper()
        sa = str(d.get("search_action", "")).upper()
        is_b_base = ba in {"BR", "RB"} or (len(ba) == 4 and len(set(ba)) == 1)
        is_b_search = sa in {"BR", "RB"} or (len(sa) == 4 and len(set(sa)) == 1)
        if is_b_search and not is_b_base:
            bomb_added += 1
        elif is_b_base and not is_b_search:
            bomb_avoided += 1
        if ba == "PASS" and sa != "PASS":
            pass_to_play += 1
        elif ba != "PASS" and sa == "PASS":
            play_to_pass += 1
    return {
        "count": len(divs),
        "by_role": by_role,
        "by_kind": by_kind,
        "bomb_added": bomb_added,
        "bomb_avoided": bomb_avoided,
        "pass_to_play": pass_to_play,
        "play_to_pass": play_to_pass,
        "mean_tot_rem_cards": round(sum(rem_cards) / len(rem_cards), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description = "Run Stage 3 Level 2 dual-benchmark confirmation.")
    parser.add_argument("--policy-checkpoint", type = Path, required = True)
    parser.add_argument("--base-checkpoint", type = Path, required = True)
    parser.add_argument("--belief-checkpoint", type = Path, required = True)
    parser.add_argument("--configs-json", type = Path, required = True)
    parser.add_argument("--devices", type = str, default = "cuda:0,cuda:1,cuda:2,cuda:3")
    parser.add_argument("--seed", type = int, default = 20269999)
    parser.add_argument("--default-num-deals", type = int, default = 2560)
    parser.add_argument("--dump-divergences", type = int, default = 30)
    parser.add_argument("--measure-single-latency", type = int, default = 32)
    parser.add_argument("--overwrite", action = "store_true", default = False)
    parser.add_argument("--output-dir", type = Path, required = True)
    args = parser.parse_args()

    specs = json.loads(args.configs_json.read_text(encoding = "utf-8"))
    summary: list[dict[str, Any]] = []
    for spec in specs:
        cid = str(spec["id"])
        n_deals = int(spec.get("num_deals", args.default_num_deals))

        # Benchmark A: Pure search gain vs EXP009_SEG2_SWA3
        res_a = _run_one(
            tag = f"{cid} vs EXP009_SEG2_SWA3",
            policy_checkpoint = args.policy_checkpoint,
            opponent_checkpoint = args.policy_checkpoint,
            belief_checkpoint = args.belief_checkpoint,
            devices = args.devices,
            seed = args.seed,
            num_deals = n_deals,
            spec = spec,
            dump_divergences = args.dump_divergences,
            measure_single_latency = args.measure_single_latency,
            out_path = args.output_dir / f"L2_{cid}_vs_exp009.json",
            overwrite = args.overwrite,
        )
        # Benchmark B: Cross-gen anchor vs BASE_26411
        res_b = _run_one(
            tag = f"{cid} vs BASE_26411",
            policy_checkpoint = args.policy_checkpoint,
            opponent_checkpoint = args.base_checkpoint,
            belief_checkpoint = args.belief_checkpoint,
            devices = args.devices,
            seed = args.seed,
            num_deals = n_deals,
            spec = spec,
            dump_divergences = 0,
            measure_single_latency = 0,
            out_path = args.output_dir / f"L2_{cid}_vs_base26411.json",
            overwrite = args.overwrite,
        )
        summary.append({
            "id": cid,
            "num_deals": n_deals,
            "total_games": 2 * n_deals,
            "vs_exp009": {
                "role_wp": res_a["role_avg_win_rate"],
                "role_adp": res_a["role_avg_avg_gain"],
                "ll_wp": res_a["as_landlord_win_rate"],
                "ll_adp": res_a["as_landlord_avg_gain"],
                "pe_wp": res_a["as_peasants_win_rate"],
                "pe_adp": res_a["as_peasants_avg_gain"],
                "bomb_game_rate": res_a["bomb_game_rate"],
                "mean_bombs_per_game": res_a["mean_bombs_per_game"],
                "eg_solve_rate": res_a["endgame_exact_solve_rate"],
                "eg_fallback_rate": res_a["endgame_fallback_rate"],
                "search_calls": res_a["search_calls"],
                "elapsed_sec": res_a["elapsed_sec"],
                "divergence_summary": _summarize_divergences(res_a.get("divergences", [])),
            },
            "vs_base26411": {
                "role_wp": res_b["role_avg_win_rate"],
                "role_adp": res_b["role_avg_avg_gain"],
                "ll_wp": res_b["as_landlord_win_rate"],
                "ll_adp": res_b["as_landlord_avg_gain"],
                "pe_wp": res_b["as_peasants_win_rate"],
                "pe_adp": res_b["as_peasants_avg_gain"],
                "bomb_game_rate": res_b["bomb_game_rate"],
                "mean_bombs_per_game": res_b["mean_bombs_per_game"],
                "eg_solve_rate": res_b["endgame_exact_solve_rate"],
                "eg_fallback_rate": res_b["endgame_fallback_rate"],
                "search_calls": res_b["search_calls"],
                "elapsed_sec": res_b["elapsed_sec"],
            },
        })

    sum_path = args.output_dir / "level2_summary.json"
    sum_path.write_text(json.dumps({"results": summary}, indent = 2) + "\n", encoding = "utf-8")
    print(f"\nSaved Level 2 summary to {sum_path}", flush = True)


if __name__ == "__main__":
    main()
