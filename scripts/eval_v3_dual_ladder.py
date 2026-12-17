#!/usr/bin/env python3
"""V3 Dual Ladder Evaluator: Paired Round-Robin Bradley-Terry Elo + Fixed Human-Proxy Straight-Line Test.

Supports both single-weight tiers (`name=ckpt.pt[|ctrl_json]`) and dual-role tiers
(`name=ll_ckpt.pt+pe_ckpt.pt[|ctrl_json]`), plus optional RandomLegal floor check.
"""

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

import nanopokerlib as npl
from marvel.device import import_tpu_if_available, is_tpu_device, resolve_device
from marvel.eval.arena import (
    MarvelCheckpointPolicy,
    UniformLegalPolicy,
    _play_role_pass,
    _summarize,
    HeadToHeadResult,
)
from marvel.policy_controls import PolicyControlConfig
from scripts.eval_7tier_roundrobin import fit_bradley_terry_elo


class _TierEntry:
    def __init__(
        self,
        name: str,
        ll_policy: Any,
        pe_policy: Any,
    ) -> None:
        self.name = name
        self.ll_policy = ll_policy
        self.pe_policy = pe_policy

    def close(self) -> None:
        if hasattr(self.ll_policy, "close"):
            self.ll_policy.close()
        if self.pe_policy is not self.ll_policy and hasattr(self.pe_policy, "close"):
            self.pe_policy.close()


def _eval_pair(
    left: _TierEntry,
    right: _TierEntry,
    *,
    game: Any,
    num_deals: int,
    batch_size: int,
    seed: int,
) -> HeadToHeadResult:
    t0 = time.perf_counter()
    ll_w_a, ll_s_a, *_ = _play_role_pass(
        game = game,
        landlord_policy = left.ll_policy,
        peasants_policy = right.pe_policy,
        num_deals = num_deals,
        batch_size = batch_size,
        seed = seed,
    )
    ll_w_b, ll_s_b, *_ = _play_role_pass(
        game = game,
        landlord_policy = right.ll_policy,
        peasants_policy = left.pe_policy,
        num_deals = num_deals,
        batch_size = batch_size,
        seed = seed,
    )
    elapsed = time.perf_counter() - t0
    as_ll_w = ll_w_a
    as_ll_s = ll_s_a
    as_pe_w = 1.0 - ll_w_b
    as_pe_s = -ll_s_b
    role_w = 0.5 * (as_ll_w + as_pe_w)
    role_s = 0.5 * (as_ll_s + as_pe_s)
    return HeadToHeadResult(
        left_name = left.name,
        right_name = right.name,
        num_deals = int(num_deals),
        seed = int(seed),
        elapsed_sec = float(elapsed),
        games_per_sec = float((2 * num_deals) / max(elapsed, 1e-6)),
        as_landlord_win_rate = _summarize(as_ll_w),
        as_landlord_avg_gain = _summarize(as_ll_s),
        as_peasants_win_rate = _summarize(as_pe_w),
        as_peasants_avg_gain = _summarize(as_pe_s),
        role_avg_win_rate = _summarize(role_w),
        role_avg_avg_gain = _summarize(role_s),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description = "V3 Dual-Verification Ladder Evaluator (RR Elo + Human-Proxy Curve).")
    parser.add_argument(
        "--spec",
        action = "append",
        required = True,
        help = "name=ckpt.pt[|ctrl_json] OR name=ll_ckpt.pt+pe_ckpt.pt[|ctrl_json]",
    )
    parser.add_argument("--anchor-name", type = str, default = "BASE_26411")
    parser.add_argument("--anchor-elo", type = float, default = 1500.0)
    parser.add_argument("--human-proxy-name", type = str, default = "L3")
    parser.add_argument("--eval-random-names", type = str, default = "L0,L1")
    parser.add_argument("--num-deals", type = int, default = 512)
    parser.add_argument("--batch-size", type = int, default = 256)
    parser.add_argument("--seed", type = int, default = 20269999)
    parser.add_argument("--device", type = str, default = "auto")
    parser.add_argument("--output-json", type = Path, required = True)
    args = parser.parse_args()

    if str(args.device).lower().startswith("tpu"):
        import_tpu_if_available()
    dev = resolve_device(args.device)
    use_compile = is_tpu_device(dev)
    prev_prec = torch.get_float32_matmul_precision()
    if is_tpu_device(dev):
        torch.set_float32_matmul_precision("high")

    game = npl.doudizhu
    entries: list[_TierEntry] = []
    try:
        for raw in args.spec:
            name, rest = raw.split("=", 1)
            name = name.strip()
            if "|" in rest:
                ckpt_part, ctrl_json = rest.split("|", 1)
                ctrl = PolicyControlConfig.from_dict(json.loads(ctrl_json))
            else:
                ckpt_part = rest
                ctrl = PolicyControlConfig(force_one_move_win = True, sampling_mode = "greedy")
            if "+" in ckpt_part:
                ll_p, pe_p = [x.strip() for x in ckpt_part.split("+", 1)]
                ll_pol = MarvelCheckpointPolicy(
                    name = f"{name}_LL",
                    checkpoint = ll_p,
                    device = dev,
                    action_temp = 0.0,
                    amp_dtype = "none",
                    use_compile = use_compile,
                    tpu_matmul_precision = "high",
                    policy_controls = ctrl,
                )
                pe_pol = MarvelCheckpointPolicy(
                    name = f"{name}_PE",
                    checkpoint = pe_p,
                    device = dev,
                    action_temp = 0.0,
                    amp_dtype = "none",
                    use_compile = use_compile,
                    tpu_matmul_precision = "high",
                    policy_controls = ctrl,
                )
                entries.append(_TierEntry(name, ll_pol, pe_pol))
            else:
                pol = MarvelCheckpointPolicy(
                    name = name,
                    checkpoint = ckpt_part.strip(),
                    device = dev,
                    action_temp = 0.0,
                    amp_dtype = "none",
                    use_compile = use_compile,
                    tpu_matmul_precision = "high",
                    policy_controls = ctrl,
                )
                entries.append(_TierEntry(name, pol, pol))

        n = len(entries)
        names = [e.name for e in entries]
        wins_mat = np.zeros((n, n), dtype = np.float64)
        pair_results: list[dict[str, Any]] = []
        pair_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        t0 = time.perf_counter()

        for i in range(n):
            for j in range(i + 1, n):
                res = _eval_pair(
                    entries[i],
                    entries[j],
                    game = game,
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
                pair_lookup[(names[i], names[j])] = rec
                pair_lookup[(names[j], names[i])] = {
                    "left": names[j],
                    "right": names[i],
                    "wp": round(1.0 - wp, 5),
                    "wp_ci95": rec["wp_ci95"],
                    "adp": round(-rec["adp"], 5),
                    "adp_ci95": rec["adp_ci95"],
                    "ll_wp": round(1.0 - rec["pe_wp"], 5),
                    "pe_wp": round(1.0 - rec["ll_wp"], 5),
                }
                print(
                    f"[RR] {names[i]} vs {names[j]}: WP={wp*100:.2f}%±{rec['wp_ci95']*100:.2f}% "
                    f"(LL={rec['ll_wp']*100:.1f}%, PE={rec['pe_wp']*100:.1f}%) ADP={rec['adp']:+.4f}",
                    flush = True,
                )

        # Optional RandomLegal sanity floor for L0/L1
        random_results: dict[str, Any] = {}
        rand_names = [x.strip() for x in str(args.eval_random_names).split(",") if x.strip()]
        if rand_names:
            rand_pol = UniformLegalPolicy(name = "RandomLegal")
            rand_entry = _TierEntry("RandomLegal", rand_pol, rand_pol)
            for e in entries:
                if e.name in rand_names:
                    res_r = _eval_pair(
                        e,
                        rand_entry,
                        game = game,
                        num_deals = min(512, int(args.num_deals)),
                        batch_size = int(args.batch_size),
                        seed = int(args.seed) + 777,
                    )
                    random_results[e.name] = {
                        "wp": round(float(res_r.role_avg_win_rate.mean), 5),
                        "ll_wp": round(float(res_r.as_landlord_win_rate.mean), 5),
                        "pe_wp": round(float(res_r.as_peasants_win_rate.mean), 5),
                        "adp": round(float(res_r.role_avg_avg_gain.mean), 5),
                    }
                    print(
                        f"[RandFloor] {e.name} vs RandomLegal: WP={random_results[e.name]['wp']*100:.2f}% "
                        f"(LL={random_results[e.name]['ll_wp']*100:.1f}%, PE={random_results[e.name]['pe_wp']*100:.1f}%)",
                        flush = True,
                    )

        elos = fit_bradley_terry_elo(
            names,
            wins_mat,
            anchor_name = args.anchor_name,
            anchor_elo = float(args.anchor_elo),
        )

        # Fixed Human-Proxy Straight-Line Curve (perspective: Human = human_proxy_name vs each AI tier)
        human_curve: list[dict[str, Any]] = []
        hp = str(args.human_proxy_name)
        if hp in names:
            for nm in names:
                if nm == hp:
                    human_curve.append({
                        "ai_tier": nm,
                        "elo": elos[nm],
                        "human_role_avg_wp": 0.5,
                        "human_as_ll_wp": None,
                        "human_as_pe_wp": None,
                    })
                elif (hp, nm) in pair_lookup:
                    r = pair_lookup[(hp, nm)]
                    human_curve.append({
                        "ai_tier": nm,
                        "elo": elos[nm],
                        "human_role_avg_wp": r["wp"],
                        "human_as_ll_wp": r["ll_wp"],
                        "human_as_pe_wp": r["pe_wp"],
                        "ai_role_avg_wp_vs_human": round(1.0 - r["wp"], 5),
                    })

        out = {
            "seed": int(args.seed),
            "num_deals": int(args.num_deals),
            "anchor_name": args.anchor_name,
            "anchor_elo": float(args.anchor_elo),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "elo": elos,
            "human_proxy_name": hp,
            "human_proxy_curve": human_curve,
            "random_floor": random_results,
            "matchups": pair_results,
        }
        args.output_json.parent.mkdir(parents = True, exist_ok = True)
        args.output_json.write_text(json.dumps(out, indent = 2) + "\n", encoding = "utf-8")
        print("[V3 RR ELO]", json.dumps(elos), flush = True)
        print("[V3 HUMAN PROXY CURVE]", json.dumps(human_curve), flush = True)
    finally:
        for e in entries:
            e.close()
        if is_tpu_device(dev):
            torch.set_float32_matmul_precision(prev_prec)


if __name__ == "__main__":
    main()
