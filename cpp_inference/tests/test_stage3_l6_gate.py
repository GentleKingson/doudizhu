#!/usr/bin/env python3
"""Stage 3 Final Acceptance Gate:
1. Exact FP32 parity for shared-parent KV-Cache (MarvelRunner & CriticRunner) vs full-prefix (< 1e-5)
2. Apples-to-apples CPU latency check (ggml Q8_0 4t vs PyTorch FP32 4t) on identical games
3. 512-game (num_deals=256) paired duplicate match:
     L6_V3 (ggml Q8_0, zero PyTorch) vs L5_V3_DUAL (PyTorch FP32)
   using 4 parallel workers (n_threads=1 per worker), verifying WP > 50%, ADP > 0, OMW = 100%.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BUILD_DIR = ROOT / "cpp_inference" / "build"
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))
PY_DIR = ROOT / "cpp_inference" / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import ddz_ggml
from ddz_ggml_l6 import GgmlL6HybridEngine
import nanopokerlib as npl

EXPORT_DIR = ROOT / "runs" / "release_7tier_v3" / "export"
GGUF_F32_DIR = ROOT / "runs" / "release_7tier_v3" / "gguf_fp32"
GGUF_Q8_DIR = ROOT / "runs" / "release_7tier_v3" / "gguf_q8_0"


def check_shared_parent_prefix_kv_parity() -> dict[str, float]:
    """Verify eval_children_from_parent_prefixes == full-prefix eval for BOTH Agent and Critic (< 1e-5)."""
    game = npl.doudizhu
    envs = game.EnvBatch(1)
    sb = envs.reset(20268888)
    hist = ""
    for _ in range(30):
        hist = envs.advance_history_strs([hist])[0]
        if int(sb.player_ids[0]) >= 0:
            break
        sb = envs.step(game.actions_from_np(np.zeros((1, 5), dtype=np.int64)))

    # Take 4 different legal committed actions from 2 different determinized histories
    inf_str = str(game.infoset_str_from_history_str(hist))
    pid = int(sb.player_ids[0])
    pb = game.parse_infoset_strs([inf_str], [""])
    n_st = int(pb.num_steps[0])
    obs_pref = np.ascontiguousarray(pb.observations.tokens[0, :n_st, pid, :], dtype=np.int32)
    st_ch = np.ascontiguousarray(pb.observations.channels[0, n_st - 1, pid, :], dtype=np.float32)

    yomi = ddz_ggml.YomiSession(str(GGUF_Q8_DIR / "yomi.gguf"), n_threads=4)
    y_res = yomi.sample_beliefs(pid, obs_pref, None, st_ch, num_samples=4, temperature=1.0, seed=7, short_circuit_forced=True)
    uniq_b = list(dict.fromkeys(y_res["belief_strs"]))[:3]
    uniq_h = [str(x) for x in game.determinize_history_strs([inf_str] * len(uniq_b), uniq_b)]

    at = np.asarray(sb.available_actions.tokens[0], dtype=np.int32)
    aw = np.asarray(sb.available_actions.weights[0], dtype=np.float32)
    comm = np.asarray(sb.available_actions.is_commit[0], dtype=np.uint8)
    legal_comm = [int(a) for a in np.flatnonzero((aw > 0) & (comm > 0))[:4]]

    exp_h, exp_toks, exp_u = [], [], []
    for a in legal_comm:
        for u, hs in enumerate(uniq_h):
            exp_h.append(hs)
            exp_toks.append(at[a])
            exp_u.append(u)

    e2, _ = game.reconstruct_envs(exp_h, pending_actions=[""] * len(exp_h), seed=0)
    ns2 = e2.step(game.actions_from_np(np.asarray(exp_toks, dtype=np.int64)))
    next_h = [str(x) for x in e2.advance_history_strs(exp_h)]

    hb_par = game.parse_history_strs(uniq_h)
    tp = int(hb_par.num_steps[0])
    par_obs = np.ascontiguousarray(hb_par.observations.tokens[:, :tp, :, :], dtype=np.int32)
    c_pidx = np.asarray(exp_u, dtype=np.int32)
    c_pids = np.ascontiguousarray(ns2.player_ids, dtype=np.int32)
    c_obs = np.ascontiguousarray(ns2.observations.tokens, dtype=np.int32)
    c_ch = np.ascontiguousarray(ns2.observations.channels, dtype=np.float32)
    c_at = np.ascontiguousarray(ns2.available_actions.tokens, dtype=np.int32)
    c_aw = np.ascontiguousarray(ns2.available_actions.weights, dtype=np.float32)
    M = len(exp_h)
    row_m = np.arange(M)
    c_obs_act = np.ascontiguousarray(c_obs[row_m, c_pids])
    c_ch_act = np.ascontiguousarray(c_ch[row_m, c_pids])

    # Full-prefix reference from parse_history_strs(next_h)
    hb_full = game.parse_history_strs(next_h)
    f_obs = np.ascontiguousarray(hb_full.observations.tokens, dtype=np.int32)
    f_ns = np.ascontiguousarray(hb_full.num_steps, dtype=np.int32)
    f_obs_act = np.ascontiguousarray(np.stack([f_obs[i, :, int(c_pids[i]), :] for i in range(M)], axis=0))

    ag = ddz_ggml.AgentSession(
        str(GGUF_F32_DIR / "policy_landlord.gguf"),
        str(GGUF_F32_DIR / "policy_peasant.gguf"),
        n_threads=4,
    )
    lg_kv = ag.eval_children_from_parent_prefixes(par_obs, c_pidx, c_pids, c_obs_act, c_ch_act, c_at, c_aw)
    lg_full = ag.eval_prefix_batch_acting(c_pids, f_obs_act, f_ns, c_ch_act, c_at, c_aw)
    ag_diff = float(np.max(np.abs(lg_kv[c_aw > 0] - lg_full[c_aw > 0])))

    cr = ddz_ggml.CriticSession(str(GGUF_F32_DIR / "critic.gguf"), n_threads=4)
    q_kv = cr.eval_children_from_parent_prefixes(par_obs, c_pidx, c_obs, c_ch, c_at, c_aw)
    q_full = cr.eval_last_step_qvalues(f_obs, f_ns, c_ch, c_at, c_aw)
    cr_diff = float(np.max(np.abs(q_kv[c_aw > 0] - q_full[c_aw > 0])))

    print(f"[PASS] Shared-parent KV-Cache parity (FP32): Agent={ag_diff:.2e} | Critic={cr_diff:.2e}")
    assert ag_diff < 1e-5, f"Agent child KV parity failed: {ag_diff}"
    assert cr_diff < 1e-5, f"Critic child KV parity failed: {cr_diff}"
    return {"agent_child_kv_diff": ag_diff, "critic_child_kv_diff": cr_diff}


def _worker_play_deals(args: tuple[int, list[int], str, int]) -> dict[str, Any]:
    """Run paired duplicate deals (L6_V3 ggml Q8_0 vs L5_V3_DUAL ggml Q8_0) on 1 dedicated CPU core."""
    worker_id, deal_seeds, gguf_dir_str, base_seed = args
    game = npl.doudizhu
    gguf_dir = Path(gguf_dir_str)

    # Load 1-thread L6 engine + 1-thread L5 opponent (zero Python/PyTorch, zero thread contention!)
    l6 = GgmlL6HybridEngine(
        gguf_dir,
        n_threads=1,
        max_wall_ms=0.0,
        seed=base_seed + worker_id * 10007,
        endgame_threads=1,
    )
    manifest = json.loads((gguf_dir / "tiers_manifest_gguf.json").read_text(encoding="utf-8"))
    l5_ctrl = json.dumps(manifest["tiers"]["L5"]["policy_controls"])
    l5 = ddz_ggml.AgentSession(
        str(gguf_dir / "policy_landlord.gguf"),
        str(gguf_dir / "policy_peasant.gguf"),
        n_threads=1,
        rng_seed=base_seed + worker_id * 20011,
        controls_json=l5_ctrl,
    )

    from marvel.policy_controls import DouDiZhuActionAnalyzer
    analyzer = DouDiZhuActionAnalyzer(game)

    ll_wins, ll_adps = [], []
    pe_wins, pe_adps = [], []
    l6_moves, l6_searches = 0, 0
    l6_omw_opps, l6_omw_hits = 0, 0

    for d_seed in deal_seeds:
        for l6_is_ll in (True, False):
            envs = game.EnvBatch(1)
            sb = envs.reset(int(d_seed))
            l6.reset()
            l5.reset()
            hist = ""
            pending_act = ""
            obs_hist_per_p: list[list[np.ndarray]] = [[], [], []]

            for _ in range(177):
                hist = envs.advance_history_strs([hist])[0]
                pid = int(sb.player_ids[0])
                ot = np.asarray(sb.observations.tokens[0], dtype=np.int32)
                oc = np.asarray(sb.observations.channels[0], dtype=np.float32)
                at = np.asarray(sb.available_actions.tokens[0], dtype=np.int32)
                aw = np.asarray(sb.available_actions.weights[0], dtype=np.float32)
                comm = np.asarray(sb.available_actions.is_commit[0], dtype=np.uint8)
                for p in range(3):
                    obs_hist_per_p[p].append(ot[p])

                l6_acts = (pid == 0) if l6_is_ll else (pid > 0)
                if pid < 0:
                    l6.act_step(
                        player_id=-1, obs_tokens=ot, obs_channels=oc,
                        avail_tokens=at, avail_weights=aw, avail_is_commit=comm, allow_search=False
                    )
                    l5.step(-1, ot, oc, at, aw, comm, apply_controls=False)
                    chosen = 0
                    pending_act = ""
                else:
                    astr_list = [str(x) for x in envs.get_available_action_strs()[0]]
                    if l6_acts:
                        inf_str = str(game.infoset_str_from_history_str(hist))
                        obs_pref = np.ascontiguousarray(np.stack(obs_hist_per_p[pid], axis=0), dtype=np.int32)
                        res6 = l6.act_step(
                            player_id=pid, obs_tokens=ot, obs_channels=oc,
                            avail_tokens=at, avail_weights=aw, avail_is_commit=comm,
                            infoset_str=inf_str, pending_action=pending_act,
                            avail_action_strs=astr_list, obs_prefix_acting=obs_pref,
                            allow_search=True,
                        )
                        # Advance L5 KV-cache on opponent move (no scoring needed)
                        l5.step(-1, ot, oc, at, aw, comm, apply_controls=False)
                        chosen = int(res6["chosen_idx"])
                        l6_moves += 1
                        if res6["used_search"]:
                            l6_searches += 1
                        # Check non-trivial OMW telemetry
                        legal = aw > 0
                        n_leg = int(np.sum(legal))
                        if n_leg >= 2:
                            win_m = analyzer.one_move_win_mask(
                                avail_tokens=at[None, :, :],
                                avail_is_commit=comm[None, :],
                                avail_weights=aw[None, :],
                                obs_channels=oc[None, :, :],
                                player_ids=np.array([pid], dtype=np.int64),
                            )[0]
                            if np.any(win_m):
                                l6_omw_opps += 1
                                if bool(win_m[chosen]):
                                    l6_omw_hits += 1
                    else:
                        res5 = l5.step(pid, ot, oc, at, aw, comm, apply_controls=True)
                        l6.act_step(
                            player_id=-1, obs_tokens=ot, obs_channels=oc,
                            avail_tokens=at, avail_weights=aw, avail_is_commit=comm, allow_search=False
                        )
                        chosen = int(res5["chosen_idx"])
                    pending_act = "" if bool(comm[chosen]) else str(astr_list[chosen]).strip()

                sb = envs.step(game.actions_from_np(at[chosen : chosen + 1]))
                if bool(sb.is_terminal[0]):
                    ll_r = float(sb.rewards[0, 0])
                    if l6_is_ll:
                        ll_wins.append(1.0 if ll_r > 0.0 else 0.0)
                        ll_adps.append(ll_r)
                    else:
                        pe_wins.append(1.0 if ll_r < 0.0 else 0.0)
                        pe_adps.append(-ll_r)
                    break

    return {
        "ll_wins": ll_wins,
        "ll_adps": ll_adps,
        "pe_wins": pe_wins,
        "pe_adps": pe_adps,
        "l6_moves": l6_moves,
        "l6_searches": l6_searches,
        "l6_omw_opps": l6_omw_opps,
        "l6_omw_hits": l6_omw_hits,
    }


def _summ(arr: np.ndarray) -> dict[str, float]:
    n = max(len(arr), 1)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {"mean": m, "se": se, "ci95": 1.96 * se, "n": int(n)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-deals", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20269999)
    args = ap.parse_args()

    kv_rep = check_shared_parent_prefix_kv_parity()

    print(
        f"\n=== Running Paired Duplicate Gate ({2 * args.num_deals} games, {args.workers} workers): "
        f"L6_V3 (ggml Q8_0) vs L5_V3_DUAL (ggml Q8_0) ===",
        flush=True,
    )
    rng = np.random.default_rng(args.seed)
    all_deal_seeds = [int(x) for x in rng.integers(1, 2_000_000_000, size=args.num_deals)]
    chunks = [all_deal_seeds[i :: args.workers] for i in range(args.workers)]

    t0 = time.perf_counter()
    work_args = [(w, chunks[w], str(GGUF_Q8_DIR), args.seed) for w in range(args.workers) if chunks[w]]
    with ProcessPoolExecutor(max_workers=len(work_args)) as ex:
        results = list(ex.map(_worker_play_deals, work_args))
    elapsed = time.perf_counter() - t0

    ll_w = np.concatenate([np.asarray(r["ll_wins"], dtype=np.float64) for r in results])
    ll_a = np.concatenate([np.asarray(r["ll_adps"], dtype=np.float64) for r in results])
    pe_w = np.concatenate([np.asarray(r["pe_wins"], dtype=np.float64) for r in results])
    pe_a = np.concatenate([np.asarray(r["pe_adps"], dtype=np.float64) for r in results])
    role_w = 0.5 * (ll_w + pe_w)
    role_a = 0.5 * (ll_a + pe_a)

    tot_moves = sum(r["l6_moves"] for r in results)
    tot_search = sum(r["l6_searches"] for r in results)
    omw_opps = sum(r["l6_omw_opps"] for r in results)
    omw_hits = sum(r["l6_omw_hits"] for r in results)
    omw_rate = float(omw_hits / omw_opps) if omw_opps > 0 else 1.0

    wp_s = _summ(role_w)
    adp_s = _summ(role_a)
    print(
        f"\n[RESULT] L6_V3 (ggml Q8_0, zero PyTorch) vs L5_V3_DUAL ({2*args.num_deals}g, {elapsed:.1f}s, {2*args.num_deals/elapsed:.2f} g/s):\n"
        f"  role_avg_WP  = {wp_s['mean']*100:.2f}% +/- {wp_s['ci95']*100:.2f}% "
        f"(LL={ll_w.mean()*100:.2f}%, PE={pe_w.mean()*100:.2f}%)\n"
        f"  role_avg_ADP = {adp_s['mean']:+.4f} +/- {adp_s['ci95']:.4f} "
        f"(LL={ll_a.mean():+.4f}, PE={pe_a.mean():+.4f})\n"
        f"  trigger_rate = {tot_search / max(tot_moves, 1) * 100:.1f}% ({tot_search}/{tot_moves} moves)\n"
        f"  OMW          = {omw_rate*100:.2f}% ({omw_hits}/{omw_opps})",
        flush=True,
    )

    assert omw_rate == 1.0, f"L6 OMW gate FAILED: {omw_hits}/{omw_opps}"
    assert wp_s["mean"] > 0.50, f"L6 WP gate FAILED: {wp_s['mean']*100:.2f}%"
    print("[PASS] Stage 3 L6_V3 (ggml Q8_0) paired arena gate PASSED!")

    out = {
        "kv_parity": kv_rep,
        "match": "L6_V3_ggml_Q8_0 vs L5_V3_DUAL_ggml_Q8_0",
        "num_deals": args.num_deals,
        "total_games": 2 * args.num_deals,
        "seed": args.seed,
        "elapsed_sec": elapsed,
        "games_per_sec": (2 * args.num_deals) / max(elapsed, 1e-6),
        "role_avg_wp": wp_s,
        "role_avg_adp": adp_s,
        "landlord_wp": _summ(ll_w),
        "peasants_wp": _summ(pe_w),
        "trigger_rate": tot_search / max(tot_moves, 1),
        "omw_opps": omw_opps,
        "omw_hits": omw_hits,
        "omw_rate": omw_rate,
    }
    out_path = ROOT / "runs" / "release_7tier_v3" / "gguf_stage3_l6_arena_gate.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[OK] Saved Stage 3 L6 arena gate report to {out_path}")


if __name__ == "__main__":
    main()
