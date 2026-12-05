#!/usr/bin/env python3
"""Stage 2 benchmark suite for 4xRTX 4090 + 56-core search acceleration & throughput calibration.

Produces a complete structured JSON report containing:
  1. Worker / GPU / Thread / Batch scaling sweep for Route 3 (endgame-exact) & Route 2 (critic-lookahead),
     plus multi-GPU determinism verification.
  2. Precision Pareto on search evaluation subgraph (Yomi + Critic):
       - FP32(highest, IEEE FP32) vs FP32(high, CUDA TF32) vs TF32(medium) vs BF16
       - End-to-end throughput multiplier (calls/s, games/s) on 64 paired deals
       - Fixed-infoset Top-1 action agreement and Q-value MAE / MaxAE against FP32(high) & FP32(highest).
  3. Offline High-Entropy Search Teacher Generation Throughput Calibration:
       - High-entropy critical step filter: legal_actions >= 3 AND top1_prob < 0.90
       - Measures 4x4090 + 56-core decisions/sec & games/sec across Route 3, Route 2, and Hybrid
       - Projects exact wall-clock hours for 300,000 and 1,000,000 high-entropy teacher samples.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import nanopokerlib as npl
from eval_kagami_vs_marvel import SingleProcessKagamiSearcher, evaluate_kagami_vs_marvel
from kagami.search.utility import count_remaining_cards_from_history_or_infoset
from marvel.env_batch import EnvStepBatch
from marvel.eval.arena import MarvelCheckpointPolicy


class _CpuCfg:
    device = torch.device("cpu")


def _collect_fixed_infosets(
    *,
    policy_checkpoint: Path,
    device_str: str,
    seed: int,
    n_midgame: int = 128,
    n_endgame: int = 128,
) -> tuple[list[str], list[str]]:
    """Collect real high-entropy midgame and endgame infosets from EXP009_SEG2_SWA3 self-play."""
    game = npl.doudizhu
    dev = torch.device(device_str)
    torch.set_float32_matmul_precision("high")
    pol = MarvelCheckpointPolicy(
        name = "collector",
        checkpoint = policy_checkpoint,
        device = dev,
        action_temp = 0.0,
        amp_dtype = "none",
        use_compile = False,
        tpu_matmul_precision = "high",
    )
    B = 64
    pol.prepare(batch_size = B, game = game)
    envs = game.EnvBatch(B)
    sb = envs.reset(int(seed))
    parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
    h_strs = envs.advance_history_strs([""] * B)
    rng = np.random.default_rng(int(seed) + 12345)

    mid_infs: list[str] = []
    eg_infs: list[str] = []
    seen: set[str] = set()
    steps = 0
    try:
        while (len(mid_infs) < n_midgame or len(eg_infs) < n_endgame) and steps < 2500:
            steps += 1
            pids = parsed["player_ids"].numpy()
            weights = parsed["avail_weights"].numpy()
            toks = parsed["avail_tokens"].numpy()
            is_com = np.asarray(sb.available_actions.is_commit, dtype = bool)
            ch = pol.act_step(parsed_step = parsed, rng = rng)
            t1_probs = pol.last_top1_probs if pol.last_top1_probs is not None else np.zeros(B)
            for i in range(B):
                if pids[i] < 0:
                    ch[i] = 0

            cand = [
                i for i in range(B)
                if int(pids[i]) >= 0
                and h_strs[i]
                and int(np.flatnonzero(weights[i] > 0).size) >= 3
                and float(t1_probs[i]) < 0.90
                and bool(is_com[i, ch[i]])
            ]
            if cand:
                infs = [str(x) for x in game.infoset_str_from_history_strs([h_strs[i] for i in cand])]
                for pos, env_i in enumerate(cand):
                    inf_s = infs[pos]
                    if inf_s in seen:
                        continue
                    rem_l, rem_p1, rem_p2 = count_remaining_cards_from_history_or_infoset(inf_s)
                    tot_rem = rem_l + rem_p1 + rem_p2
                    is_eg = tot_rem <= 20
                    if is_eg and len(eg_infs) >= n_endgame:
                        continue
                    if (not is_eg) and len(mid_infs) >= n_midgame:
                        continue
                    try:
                        game.parse_infoset_str(inf_s, "")
                        seen.add(inf_s)
                        if is_eg:
                            eg_infs.append(inf_s)
                        else:
                            mid_infs.append(inf_s)
                    except Exception:
                        pass

            sb = envs.step(game.actions_from_np(toks[np.arange(B), ch]))
            parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
            nh = envs.advance_history_strs(h_strs)
            term = np.asarray(sb.is_terminal, dtype = bool)
            for i in range(B):
                if term[i]:
                    nh[i] = ""
            h_strs = nh
            if bool(term.any()):
                pol.reset_envs(term)
    finally:
        pol.close()
    return mid_infs, eg_infs


def _eval_precision_on_fixed_infosets(
    *,
    policy_checkpoint: Path,
    belief_checkpoint: Path,
    device_str: str,
    mid_infs: list[str],
    eg_infs: list[str],
    matmul_precision: str,
    amp_dtype: str | None,
    batch_chunk: int = 32,
) -> dict[str, Any]:
    """Run deterministic search evaluation on fixed midgame (Route 2) & endgame (Route 3) infosets under a precision mode."""
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(matmul_precision)
    dev = torch.device(device_str)
    torch.cuda.set_device(dev)
    game = npl.doudizhu
    try:
        # 1. Midgame Route 2 (critic-lookahead D=1, B=16)
        la_searcher = SingleProcessKagamiSearcher(
            game = game,
            policy_checkpoint = policy_checkpoint,
            belief_checkpoint = belief_checkpoint,
            device = dev,
            routine = "critic-lookahead",
            search_budget = 16,
            search_beta = 1.0,
            belief_temp = 0.0,  # Greedy belief for clean numerical comparison on identical particles!
            max_actions = 6,
            top_p = 0.98,
            lookahead_depth = 1,
            win_reward_weight = 0.5,
            yomi_batch_max_particles = 1024,
            search_amp_dtype = amp_dtype,
            seed = 20261201,
        )
        # Warmup
        _ = la_searcher.choose_actions_batch(
            infoset_strs = mid_infs[:8],
            pending_actions = [""] * 8,
            search_kinds = ["midgame"] * 8,
        )
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        la_out: list[tuple[str, dict[str, float]]] = []
        for s0 in range(0, len(mid_infs), batch_chunk):
            sub = mid_infs[s0 : s0 + batch_chunk]
            infos = la_searcher.choose_actions_batch(
                infoset_strs = sub,
                pending_actions = [""] * len(sub),
                search_kinds = ["midgame"] * len(sub),
            )
            for info in infos:
                la_out.append((info.action_str, info.action_values))
        torch.cuda.synchronize(dev)
        la_dt = time.perf_counter() - t0

        # 2. Endgame Route 3 (endgame-exact B=32, belief_temp=1.0 stochastic check + belief_temp=0.0 parity)
        eg_searcher = SingleProcessKagamiSearcher(
            game = game,
            policy_checkpoint = policy_checkpoint,
            belief_checkpoint = belief_checkpoint,
            device = dev,
            routine = "endgame-exact",
            search_budget = 32,
            endgame_budget = 32,
            endgame_beta = 2.0,
            endgame_cards_thresh = 20,
            endgame_aggregation = "kl_anchored",
            endgame_max_nodes = 150000,
            endgame_threads = 14,
            belief_temp = 0.0,
            win_reward_weight = 0.5,
            yomi_batch_max_particles = 2048,
            search_amp_dtype = amp_dtype,
            seed = 20261201,
        )
        _ = eg_searcher.choose_actions_batch(
            infoset_strs = eg_infs[:8],
            pending_actions = [""] * 8,
            search_kinds = ["endgame"] * 8,
        )
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        eg_out: list[tuple[str, dict[str, float]]] = []
        for s0 in range(0, len(eg_infs), batch_chunk):
            sub = eg_infs[s0 : s0 + batch_chunk]
            infos = eg_searcher.choose_actions_batch(
                infoset_strs = sub,
                pending_actions = [""] * len(sub),
                search_kinds = ["endgame"] * len(sub),
            )
            for info in infos:
                eg_out.append((info.action_str, info.action_values))
        torch.cuda.synchronize(dev)
        eg_dt = time.perf_counter() - t0

        return {
            "midgame_elapsed_sec": la_dt,
            "midgame_decisions_per_sec": len(mid_infs) / max(la_dt, 1e-9),
            "midgame_out": la_out,
            "endgame_elapsed_sec": eg_dt,
            "endgame_decisions_per_sec": len(eg_infs) / max(eg_dt, 1e-9),
            "endgame_out": eg_out,
        }
    finally:
        import gc
        gc.collect()
        torch.set_float32_matmul_precision(prev_prec)
        torch.cuda.empty_cache()


def _compare_outputs(ref: list[tuple[str, dict[str, float]]], cand: list[tuple[str, dict[str, float]]]) -> dict[str, float]:
    agree = 0
    q_diffs: list[float] = []
    for (a_r, q_r), (a_c, q_c) in zip(ref, cand):
        if a_r == a_c:
            agree += 1
        for k, vr in q_r.items():
            if k in q_c:
                q_diffs.append(abs(float(vr) - float(q_c[k])))
    return {
        "top1_agreement": float(agree) / max(len(ref), 1),
        "q_mae": float(np.mean(q_diffs)) if q_diffs else 0.0,
        "q_max_ae": float(np.max(q_diffs)) if q_diffs else 0.0,
        "q_p95_ae": float(np.percentile(q_diffs, 95)) if q_diffs else 0.0,
        "num_compared_q": len(q_diffs),
    }


def _teacher_worker(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Offline high-entropy search teacher generation worker (legal >= 3 AND top1_prob < 0.90)."""
    threads = max(1, int(kwargs["worker_threads"]))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(kwargs["matmul_precision"])
    dev = torch.device(kwargs["device"])
    torch.cuda.set_device(dev)
    game = npl.doudizhu
    try:
        pol = MarvelCheckpointPolicy(
            name = "teacher_base",
            checkpoint = kwargs["policy_checkpoint"],
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = False,
            tpu_matmul_precision = "high",
        )
        searcher = SingleProcessKagamiSearcher(
            game = game,
            policy_checkpoint = kwargs["policy_checkpoint"],
            belief_checkpoint = kwargs["belief_checkpoint"],
            device = dev,
            routine = kwargs["routine"],
            search_budget = kwargs["search_budget"],
            search_beta = kwargs["search_beta"],
            belief_temp = 1.0,
            search_temp = 0.0,
            action_temp = 0.0,
            seed = kwargs["seed"],
            win_reward_weight = 0.5,
            max_actions = kwargs["max_actions"],
            top_p = 0.98,
            lookahead_depth = kwargs["lookahead_depth"],
            endgame_cards_thresh = kwargs["endgame_cards_thresh"],
            endgame_aggregation = "kl_anchored",
            endgame_max_nodes = 150000,
            endgame_threads = kwargs["endgame_threads"],
            endgame_budget = kwargs["endgame_budget"],
            endgame_beta = 2.0,
            hybrid_midgame_routine = "critic-lookahead",
            yomi_batch_max_particles = kwargs["yomi_batch_max_particles"],
            search_amp_dtype = kwargs["search_amp_dtype"],
        )

        num_games = int(kwargs["num_games"])
        eff_batch = min(int(kwargs["batch_size"]), num_games)
        pol.prepare(batch_size = eff_batch, game = game)
        envs = game.EnvBatch(eff_batch)
        rng = np.random.default_rng(int(kwargs["seed"]) + 777)

        total_moves = 0
        high_ent_decisions = 0
        mid_decisions = 0
        eg_decisions = 0
        games_done = 0
        chunk_idx = 0

        try:
            while games_done < num_games:
                chunk_count = min(eff_batch, num_games - games_done)
                chunk_seed = int(kwargs["seed"]) + chunk_idx * 100003
                chunk_idx += 1
                sb = envs.reset(chunk_seed)
                parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
                history_strs = envs.advance_history_strs([""] * eff_batch)
                pending_actions = [""] * eff_batch
                pol.reset_envs(np.ones(eff_batch, dtype = bool))
                completed = np.zeros(eff_batch, dtype = bool)
                if chunk_count < eff_batch:
                    completed[chunk_count:] = True

                while not bool(completed.all()):
                    pids = parsed["player_ids"].numpy()
                    weights = parsed["avail_weights"].numpy()
                    toks = parsed["avail_tokens"].numpy()
                    is_com = np.asarray(sb.available_actions.is_commit, dtype = bool)

                    chosen = pol.act_step(parsed_step = parsed, rng = rng)
                    t1_probs = pol.last_top1_probs if pol.last_top1_probs is not None else np.zeros(eff_batch)

                    need_idx: list[int] = []
                    need_kind: list[str] = []
                    for i in range(chunk_count):
                        if completed[i] or int(pids[i]) < 0:
                            continue
                        total_moves += 1
                        legal = np.flatnonzero(weights[i] > 0)
                        if legal.size < 3 or float(t1_probs[i]) >= 0.90:
                            continue
                        rem_l, rem_p1, rem_p2 = count_remaining_cards_from_history_or_infoset(history_strs[i])
                        in_eg = (rem_l + rem_p1 + rem_p2) <= int(kwargs["endgame_cards_thresh"])
                        routine = kwargs["routine"]
                        if routine == "endgame-exact":
                            if not in_eg:
                                continue
                            need_idx.append(i)
                            need_kind.append("endgame")
                        elif routine == "critic-lookahead":
                            need_idx.append(i)
                            need_kind.append("midgame")
                        else:  # hybrid
                            need_idx.append(i)
                            need_kind.append("endgame" if in_eg else "midgame")

                    if need_idx:
                        infs = [str(x) for x in game.infoset_str_from_history_strs([history_strs[i] for i in need_idx])]
                        pends = [pending_actions[i] for i in need_idx]
                        out_infos = searcher.choose_actions_batch(
                            infoset_strs = infs,
                            pending_actions = pends,
                            search_kinds = need_kind,
                        )
                        high_ent_decisions += len(out_infos)
                        for info in out_infos:
                            if info.search_kind == "endgame":
                                eg_decisions += 1
                            else:
                                mid_decisions += 1

                    for i in range(eff_batch):
                        if int(pids[i]) < 0:
                            chosen[i] = 0

                    nc_idx = [
                        i for i in range(chunk_count)
                        if not completed[i] and int(pids[i]) >= 0 and not bool(is_com[i, chosen[i]])
                    ]
                    for i in range(chunk_count):
                        if completed[i] or int(pids[i]) < 0 or bool(is_com[i, chosen[i]]):
                            pending_actions[i] = ""
                    if nc_idx:
                        nc_infs = list(game.infoset_str_from_history_strs([history_strs[i] for i in nc_idx]))
                        for pos, env_i in enumerate(nc_idx):
                            legal = np.flatnonzero(weights[env_i] > 0)
                            dec = game.parse_infoset_str(str(nc_infs[pos]), pending_actions[env_i])
                            a_strs = [str(s).strip() for s in dec.last_available_action_strs]
                            w_i = np.asarray(dec.last_available_actions.weights, dtype = np.float64)
                            valid_a = [a_strs[int(k)] for k in np.flatnonzero(w_i > 0.0)]
                            slot_pos = int(np.nonzero(legal == chosen[env_i])[0][0])
                            pending_actions[env_i] = valid_a[slot_pos]

                    sb = envs.step(game.actions_from_np(toks[np.arange(eff_batch), chosen]))
                    parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
                    nh = envs.advance_history_strs(history_strs)
                    term = np.asarray(sb.is_terminal, dtype = bool)
                    for i in range(eff_batch):
                        if term[i]:
                            if i < chunk_count and not completed[i]:
                                completed[i] = True
                            nh[i] = ""
                            pending_actions[i] = ""
                    history_strs = nh
                    if bool(term.any()):
                        pol.reset_envs(term)
                games_done += chunk_count
        finally:
            pol.close()

        return {
            "games": games_done,
            "total_moves": total_moves,
            "high_ent_decisions": high_ent_decisions,
            "mid_decisions": mid_decisions,
            "eg_decisions": eg_decisions,
        }
    finally:
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision(prev_prec)


def _run_teacher_calibration(
    *,
    policy_checkpoint: Path,
    belief_checkpoint: Path,
    devices: list[str],
    num_workers: int,
    routine: str,
    num_games: int,
    batch_size: int,
    endgame_threads: int,
    search_budget: int = 16,
    endgame_budget: int = 32,
    yomi_batch_max_particles: int = 2048,
    matmul_precision: str = "high",
    search_amp_dtype: str | None = None,
) -> dict[str, Any]:
    total_cpus = os.cpu_count() or 56
    w_threads = max(1, min(4, total_cpus // num_workers))
    base_g = num_games // num_workers
    rem = num_games % num_workers
    args_list = []
    for w_idx in range(num_workers):
        args_list.append({
            "policy_checkpoint": str(policy_checkpoint),
            "belief_checkpoint": str(belief_checkpoint),
            "device": devices[w_idx % len(devices)],
            "routine": routine,
            "num_games": base_g + (1 if w_idx < rem else 0),
            "batch_size": batch_size,
            "search_budget": search_budget,
            "search_beta": 1.0,
            "max_actions": 6,
            "lookahead_depth": 1,
            "endgame_cards_thresh": 20,
            "endgame_threads": endgame_threads,
            "endgame_budget": endgame_budget,
            "yomi_batch_max_particles": yomi_batch_max_particles,
            "worker_threads": w_threads,
            "matmul_precision": matmul_precision,
            "search_amp_dtype": search_amp_dtype,
            "seed": 20265555 + w_idx * 10000019,
        })
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers = num_workers, mp_context = mp.get_context("spawn")) as pool:
        parts = list(pool.map(_teacher_worker, args_list))
    elapsed = max(time.perf_counter() - t0, 1e-9)

    tot_games = sum(p["games"] for p in parts)
    tot_moves = sum(p["total_moves"] for p in parts)
    tot_dec = sum(p["high_ent_decisions"] for p in parts)
    mid_dec = sum(p["mid_decisions"] for p in parts)
    eg_dec = sum(p["eg_decisions"] for p in parts)
    dec_per_sec = tot_dec / elapsed
    games_per_sec = tot_games / elapsed
    hrs_300k = (300_000.0 / dec_per_sec / 3600.0) if dec_per_sec > 0 else float("inf")
    hrs_1m = (1_000_000.0 / dec_per_sec / 3600.0) if dec_per_sec > 0 else float("inf")

    return {
        "routine": routine,
        "matmul_precision": matmul_precision,
        "search_amp_dtype": search_amp_dtype or "none",
        "num_workers": num_workers,
        "devices": devices,
        "batch_size": batch_size,
        "endgame_threads_per_worker": endgame_threads,
        "total_games": tot_games,
        "total_decision_moves": tot_moves,
        "high_entropy_decisions": tot_dec,
        "midgame_decisions": mid_dec,
        "endgame_decisions": eg_dec,
        "high_entropy_trigger_rate": tot_dec / max(tot_moves, 1),
        "high_entropy_decisions_per_game": tot_dec / max(tot_games, 1),
        "elapsed_sec": round(elapsed, 3),
        "games_per_sec": round(games_per_sec, 3),
        "decisions_per_sec": round(dec_per_sec, 3),
        "est_hours_300k_samples": round(hrs_300k, 3),
        "est_hours_1m_samples": round(hrs_1m, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description = "4x4090 Stage 2 throughput & precision Pareto benchmark.")
    parser.add_argument("--policy-checkpoint", type = Path, required = True)
    parser.add_argument("--belief-checkpoint", type = Path, required = True)
    parser.add_argument("--devices", type = str, default = "cuda:0,cuda:1,cuda:2,cuda:3")
    parser.add_argument("--output-json", type = Path, required = True)
    args = parser.parse_args()

    dev_list = [d.strip() for d in args.devices.split(",") if d.strip()]
    report: dict[str, Any] = {
        "hardware": {
            "gpu_count": torch.cuda.device_count(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cpu_count": os.cpu_count(),
            "devices": dev_list,
        },
        "scaling_sweep": [],
        "determinism_check": {},
        "precision_pareto": {},
        "offline_teacher_calibration": [],
    }

    # 1. Scaling sweep on 4x4090 + 56 cores (Route 3 endgame-exact & Route 2 critic-lookahead)
    print("=== [1/3] 4x4090 + 56-Core Scaling & Thread-Budget Sweep ===", flush = True)
    sweep_configs = [
        # Route 3: 1-GPU baseline vs 4w(1/GPU) vs 8w(2/GPU)
        ("r3_1gpu_1w_14t_b64", "endgame-exact", ["cuda:0"], 1, 64, 14, 1024, 64),
        ("r3_4gpu_4w_14t_b64", "endgame-exact", dev_list, 4, 64, 14, 2048, 256),
        ("r3_4gpu_8w_7t_b64", "endgame-exact", dev_list, 8, 64, 7, 2048, 256),
        ("r3_4gpu_8w_7t_b128", "endgame-exact", dev_list, 8, 128, 7, 4096, 256),
        # Route 2: 1-GPU baseline vs 4w vs 8w
        ("r2_1gpu_1w_b32", "critic-lookahead", ["cuda:0"], 1, 32, 4, 1024, 32),
        ("r2_4gpu_4w_b64", "critic-lookahead", dev_list, 4, 64, 4, 2048, 128),
        ("r2_4gpu_8w_b64", "critic-lookahead", dev_list, 8, 64, 4, 2048, 128),
    ]
    for label, routine, devs, nw, bsz, eg_t, yomi_max, n_deals in sweep_configs:
        res = evaluate_kagami_vs_marvel(
            policy_checkpoint = args.policy_checkpoint,
            belief_checkpoint = args.belief_checkpoint,
            devices = devs,
            num_workers = nw,
            routine = routine,
            num_deals = n_deals,
            batch_size = bsz,
            seed = 20261201,
            search_budget = 16,
            endgame_budget = 32,
            endgame_beta = 2.0,
            endgame_cards_thresh = 20,
            endgame_threads = eg_t,
            trigger_top1_thresh = 0.90 if routine == "critic-lookahead" else 1.0,
            yomi_batch_max_particles = yomi_max,
        )
        games_per_s = (2.0 * n_deals) / max(res.elapsed_sec, 1e-9)
        calls_per_s = res.search_calls / max(res.elapsed_sec, 1e-9)
        entry = {
            "label": label,
            "routine": routine,
            "num_gpus": len(devs),
            "num_workers": nw,
            "batch_size": bsz,
            "endgame_threads_per_worker": eg_t,
            "yomi_batch_max_particles": yomi_max,
            "num_deals": n_deals,
            "total_games": 2 * n_deals,
            "elapsed_sec": round(res.elapsed_sec, 3),
            "games_per_sec": round(games_per_s, 3),
            "calls_per_sec": round(calls_per_s, 3),
            "search_calls": res.search_calls,
            "mean_search_ms": round(res.mean_search_ms, 2),
            "eg_solve_rate": round(res.endgame_exact_solve_rate, 4),
            "role_avg_wp": round(res.role_avg_win_rate.mean, 4),
            "role_avg_adp": round(res.role_avg_avg_gain.mean, 4),
        }
        report["scaling_sweep"].append(entry)
        print(
            f"  [{label}] {2*n_deals}g in {res.elapsed_sec:.2f}s -> {games_per_s:.2f} games/s, "
            f"{calls_per_s:.1f} calls/s (calls={res.search_calls}, eg_solve={res.endgame_exact_solve_rate*100:.1f}%)",
            flush = True,
        )

    # Multi-GPU determinism verification (exact repeatability across two 4-GPU runs)
    print("=== [1b] Multi-GPU Determinism Check (4x4090, 64 deals) ===", flush = True)
    det_a = evaluate_kagami_vs_marvel(
        policy_checkpoint = args.policy_checkpoint,
        belief_checkpoint = args.belief_checkpoint,
        devices = dev_list,
        num_workers = 4,
        routine = "endgame-exact",
        num_deals = 64,
        batch_size = 32,
        seed = 20267777,
        endgame_budget = 32,
        endgame_beta = 2.0,
        endgame_cards_thresh = 20,
        endgame_threads = 14,
        yomi_batch_max_particles = 2048,
    )
    det_b = evaluate_kagami_vs_marvel(
        policy_checkpoint = args.policy_checkpoint,
        belief_checkpoint = args.belief_checkpoint,
        devices = dev_list,
        num_workers = 4,
        routine = "endgame-exact",
        num_deals = 64,
        batch_size = 32,
        seed = 20267777,
        endgame_budget = 32,
        endgame_beta = 2.0,
        endgame_cards_thresh = 20,
        endgame_threads = 14,
        yomi_batch_max_particles = 2048,
    )
    det_ok = (
        det_a.role_avg_win_rate.mean == det_b.role_avg_win_rate.mean
        and det_a.role_avg_avg_gain.mean == det_b.role_avg_avg_gain.mean
        and det_a.search_calls == det_b.search_calls
        and det_a.endgame_exact_solve_rate == det_b.endgame_exact_solve_rate
        and det_a.bomb_game_rate == det_b.bomb_game_rate
    )
    report["determinism_check"] = {
        "exact_match": det_ok,
        "run_a_wp": det_a.role_avg_win_rate.mean,
        "run_b_wp": det_b.role_avg_win_rate.mean,
        "run_a_adp": det_a.role_avg_avg_gain.mean,
        "run_b_adp": det_b.role_avg_avg_gain.mean,
        "calls_a": det_a.search_calls,
        "calls_b": det_b.search_calls,
    }
    print(f"  Determinism exact_match={det_ok} (WP={det_a.role_avg_win_rate.mean:.4f}, calls={det_a.search_calls})", flush = True)
    assert det_ok, f"Multi-GPU determinism failed! {report['determinism_check']}"

    # 2. Precision Pareto (FP32 highest vs FP32 high vs TF32 medium vs BF16)
    print("=== [2/3] Precision Pareto (FP32 highest vs FP32 high vs TF32 medium vs BF16) ===", flush = True)
    # Run e2e 4x4090 Route 2 precision comparison BEFORE initializing any parent CUDA context!
    e2e_prec: dict[str, Any] = {}
    for pname, amp in [("fp32_high", None), ("bf16", "bf16")]:
        res_p = evaluate_kagami_vs_marvel(
            policy_checkpoint = args.policy_checkpoint,
            belief_checkpoint = args.belief_checkpoint,
            devices = dev_list,
            num_workers = 8,
            routine = "critic-lookahead",
            num_deals = 64,
            batch_size = 32,
            seed = 20261201,
            search_budget = 16,
            trigger_top1_thresh = 0.90,
            yomi_batch_max_particles = 2048,
            search_amp_dtype = amp,
        )
        e2e_prec[pname] = {
            "num_deals": 64,
            "elapsed_sec": round(res_p.elapsed_sec, 3),
            "games_per_sec": round(128.0 / max(res_p.elapsed_sec, 1e-9), 3),
            "calls_per_sec": round(res_p.search_calls / max(res_p.elapsed_sec, 1e-9), 3),
            "role_avg_wp": round(res_p.role_avg_win_rate.mean, 4),
            "role_avg_adp": round(res_p.role_avg_avg_gain.mean, 4),
        }
        print(
            f"  [E2E 4x4090 Route 2 {pname}] 128g in {res_p.elapsed_sec:.2f}s -> "
            f"{e2e_prec[pname]['games_per_sec']:.2f} games/s, {e2e_prec[pname]['calls_per_sec']:.1f} calls/s",
            flush = True,
        )

    # 3. Offline High-Entropy Teacher Generation Calibration (also multi-GPU, run before parent CUDA init!)
    print("=== [3/3] Offline High-Entropy Search Teacher Generation Calibration (4x4090 + 56c) ===", flush = True)
    cal_specs = [
        ("endgame-exact", 512, 64, 8, 7, "high", None),
        ("critic-lookahead", 256, 64, 8, 7, "high", None),
        ("critic-lookahead", 256, 64, 8, 7, "high", "bf16"),
        ("hybrid", 256, 64, 8, 7, "high", None),
        ("hybrid", 256, 64, 8, 7, "high", "bf16"),
    ]
    for routine, n_games, bsz, nw, eg_t, mprec, amp in cal_specs:
        cal = _run_teacher_calibration(
            policy_checkpoint = args.policy_checkpoint,
            belief_checkpoint = args.belief_checkpoint,
            devices = dev_list,
            num_workers = nw,
            routine = routine,
            num_games = n_games,
            batch_size = bsz,
            endgame_threads = eg_t,
            search_budget = 16,
            endgame_budget = 32,
            yomi_batch_max_particles = 2048,
            matmul_precision = mprec,
            search_amp_dtype = amp,
        )
        report["offline_teacher_calibration"].append(cal)
        print(
            f"  [Teacher {routine} {mprec}/{amp or 'fp32'}] {cal['total_games']}g, {cal['high_entropy_decisions']} dec "
            f"in {cal['elapsed_sec']:.1f}s -> {cal['decisions_per_sec']:.1f} dec/s, {cal['games_per_sec']:.2f} g/s | "
            f"300k={cal['est_hours_300k_samples']:.2f}h, 1M={cal['est_hours_1m_samples']:.2f}h",
            flush = True,
        )

    # Fixed-infoset precision Pareto on single GPU cuda:0 (runs last so parent GPU 0 context never crowds multi-GPU pools)
    print("=== [2b] Fixed-Infoset Precision Parity (FP32 highest vs high vs TF32 medium vs BF16) ===", flush = True)
    mid_infs, eg_infs = _collect_fixed_infosets(
        policy_checkpoint = args.policy_checkpoint,
        device_str = "cuda:0",
        seed = 20263333,
        n_midgame = 128,
        n_endgame = 128,
    )
    print(f"  Collected {len(mid_infs)} midgame + {len(eg_infs)} endgame high-entropy infosets.", flush = True)
    prec_modes = [
        ("fp32_highest", "highest", None),
        ("fp32_high", "high", None),
        ("tf32_medium", "medium", None),
        ("bf16", "high", "bf16"),
    ]
    raw_prec_out: dict[str, dict[str, Any]] = {}
    for pname, mprec, amp in prec_modes:
        raw_prec_out[pname] = _eval_precision_on_fixed_infosets(
            policy_checkpoint = args.policy_checkpoint,
            belief_checkpoint = args.belief_checkpoint,
            device_str = "cuda:0",
            mid_infs = mid_infs,
            eg_infs = eg_infs,
            matmul_precision = mprec,
            amp_dtype = amp,
        )

    ref_high_mid = raw_prec_out["fp32_high"]["midgame_out"]
    ref_high_eg = raw_prec_out["fp32_high"]["endgame_out"]
    ref_ieee_mid = raw_prec_out["fp32_highest"]["midgame_out"]
    ref_ieee_eg = raw_prec_out["fp32_highest"]["endgame_out"]
    base_mid_dps = raw_prec_out["fp32_high"]["midgame_decisions_per_sec"]
    base_eg_dps = raw_prec_out["fp32_high"]["endgame_decisions_per_sec"]

    prec_summary: dict[str, Any] = {}
    for pname, mprec, amp in prec_modes:
        r = raw_prec_out[pname]
        entry = {
            "matmul_precision": mprec,
            "amp_dtype": amp or "none",
            "midgame_decisions_per_sec": round(r["midgame_decisions_per_sec"], 2),
            "midgame_speedup_vs_fp32_high": round(r["midgame_decisions_per_sec"] / max(base_mid_dps, 1e-9), 3),
            "midgame_vs_fp32_high": _compare_outputs(ref_high_mid, r["midgame_out"]),
            "midgame_vs_fp32_highest": _compare_outputs(ref_ieee_mid, r["midgame_out"]),
            "endgame_decisions_per_sec": round(r["endgame_decisions_per_sec"], 2),
            "endgame_speedup_vs_fp32_high": round(r["endgame_decisions_per_sec"] / max(base_eg_dps, 1e-9), 3),
            "endgame_vs_fp32_high": _compare_outputs(ref_high_eg, r["endgame_out"]),
            "endgame_vs_fp32_highest": _compare_outputs(ref_ieee_eg, r["endgame_out"]),
        }
        prec_summary[pname] = entry
        print(
            f"  [{pname}] Mid: {entry['midgame_decisions_per_sec']:.1f} dec/s ({entry['midgame_speedup_vs_fp32_high']:.2f}x), "
            f"top1_vs_high={entry['midgame_vs_fp32_high']['top1_agreement']*100:.2f}%, "
            f"Q_MAE={entry['midgame_vs_fp32_high']['q_mae']:.5f}, Q_MaxAE={entry['midgame_vs_fp32_high']['q_max_ae']:.5f} | "
            f"EG: {entry['endgame_decisions_per_sec']:.1f} dec/s ({entry['endgame_speedup_vs_fp32_high']:.2f}x), "
            f"top1_vs_high={entry['endgame_vs_fp32_high']['top1_agreement']*100:.2f}%",
            flush = True,
        )

    report["precision_pareto"] = {
        "fixed_infoset_eval": prec_summary,
        "e2e_4x4090_route2_64deals": e2e_prec,
    }

    args.output_json.parent.mkdir(parents = True, exist_ok = True)
    args.output_json.write_text(json.dumps(report, indent = 2) + "\n", encoding = "utf-8")
    print(f"Saved throughput benchmark report to {args.output_json}", flush = True)


if __name__ == "__main__":
    main()
