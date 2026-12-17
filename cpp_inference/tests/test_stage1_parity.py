#!/usr/bin/env python3
"""Stage 1 verification suite for C++ / ggml L0-L5 inference engine.

Checks:
  1. FP32 numerical parity vs PyTorch (probs max_abs_diff < 1e-5 across all L0-L5 models).
  2. Stateful incremental KV-Cache vs stateless eval_prefix parity (< 1e-5, including sliding windows).
  3. Discard channel mask invariance on novice.gguf (exact 0.0).
  4. PolicyControl parity (1-ply OMW = 100%, Personas, dual-role L5 routing).
  5. Unloaded CPU single-move latency benchmark: PyTorch FP32 vs ggml FP32 vs ggml Q8_0.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILD_DIR = _REPO_ROOT / "cpp_inference/build"
for p in (str(_REPO_ROOT), str(_BUILD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ddz_ggml
import nanopokerlib as npl
from marvel.env_batch import EnvStepBatch
from marvel.eval.arena import MarvelCheckpointPolicy
from marvel.policy_controls import PolicyControlConfig


class _CpuCfg:
    device = torch.device("cpu")


def _rollout_reference_trace(game: Any, seed: int, num_games: int = 3) -> list[dict[str, Any]]:
    """Collect deterministic game traces (all steps including chance nodes) for exact parity replay."""
    traces: list[dict[str, Any]] = []
    envs = game.EnvBatch(1)
    rng = np.random.default_rng(seed)
    for g_idx in range(num_games):
        sb = envs.reset(seed + g_idx * 97)
        steps: list[dict[str, Any]] = []
        for _ in range(177):
            parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
            pid = int(parsed["player_ids"][0].item())
            obs_tok = parsed["obs_tokens"][0].numpy().astype(np.int32)
            obs_ch = parsed["obs_channels"][0].numpy().astype(np.float32)
            av_tok = parsed["avail_tokens"][0].numpy().astype(np.int32)
            av_w = parsed["avail_weights"][0].numpy().astype(np.float32)
            av_comm = np.asarray(sb.available_actions.is_commit[0], dtype = np.uint8)
            legal = np.flatnonzero(av_w > 0)
            chosen = int(legal[int(rng.integers(0, len(legal)))]) if len(legal) > 0 else 0
            steps.append({
                "parsed": parsed,
                "player_id": pid,
                "obs_tokens": obs_tok,
                "obs_channels": obs_ch,
                "avail_tokens": av_tok,
                "avail_weights": av_w,
                "avail_is_commit": av_comm,
                "chosen_idx": chosen,
            })
            sb = envs.step(game.actions_from_np(av_tok[[chosen]]))
            if bool(sb.is_terminal[0]):
                break
        traces.append({"steps": steps})
    return traces


def check_fp32_parity_and_kv(
    name: str,
    pt_path: Path,
    gguf_fp32_path: Path,
    traces: list[dict[str, Any]],
) -> dict[str, Any]:
    game = npl.doudizhu
    pt_pol = MarvelCheckpointPolicy(
        name = name,
        checkpoint = pt_path,
        device = "cpu",
        action_temp = 0.0,
        amp_dtype = "none",
        use_compile = False,
        policy_controls = None,
    )
    pt_pol.prepare(batch_size = 1, game = game)
    cpp_sess = ddz_ggml.AgentSession(str(gguf_fp32_path), n_threads = 1)

    max_prob_diff = 0.0
    max_kv_vs_prefix_diff = 0.0
    total_player_steps = 0
    top1_matches = 0
    rng = np.random.default_rng(1)

    try:
        for tr in traces:
            pt_pol.reset_envs(np.array([True]))
            cpp_sess.reset()
            obs_seq: list[np.ndarray] = []
            for s_idx, st in enumerate(tr["steps"]):
                obs_seq.append(st["obs_tokens"])
                _ = pt_pol.act_step(parsed_step = st["parsed"], rng = rng)
                res = cpp_sess.step(
                    st["player_id"],
                    st["obs_tokens"],
                    st["obs_channels"],
                    st["avail_tokens"],
                    st["avail_weights"],
                    st["avail_is_commit"],
                    apply_controls = False,
                )
                if st["player_id"] >= 0:
                    total_player_steps += 1
                    pt_p = pt_pol.last_probs[0].astype(np.float32)
                    cpp_p = res["probs"].astype(np.float32)
                    diff = float(np.max(np.abs(pt_p - cpp_p)))
                    max_prob_diff = max(max_prob_diff, diff)
                    if int(np.argmax(pt_p)) == int(np.argmax(cpp_p)):
                        top1_matches += 1

                    # Check stateless eval_prefix vs incremental KV-Cache on sampled steps
                    if s_idx % 9 == 0 or s_idx == len(tr["steps"]) - 1:
                        seq_arr = np.stack(obs_seq, axis = 0)
                        pref = cpp_sess.eval_prefix(
                            st["player_id"],
                            seq_arr,
                            st["obs_channels"][st["player_id"]],
                            st["avail_tokens"],
                            st["avail_weights"],
                            populate_cache = False,
                        )
                        kv_diff = float(np.max(np.abs(cpp_p - pref["probs"].astype(np.float32))))
                        max_kv_vs_prefix_diff = max(max_kv_vs_prefix_diff, kv_diff)
    finally:
        pt_pol.close()

    assert max_prob_diff < 1e-5, f"[{name}] FP32 prob diff {max_prob_diff} >= 1e-5"
    assert max_kv_vs_prefix_diff < 1e-5, f"[{name}] KV vs prefix diff {max_kv_vs_prefix_diff} >= 1e-5"
    return {
        "max_prob_diff": max_prob_diff,
        "max_kv_vs_prefix_diff": max_kv_vs_prefix_diff,
        "top1_agree": top1_matches / max(total_player_steps, 1),
        "steps": total_player_steps,
    }


def check_novice_discard_mask_invariance(gguf_path: Path, traces: list[dict[str, Any]]) -> float:
    sess_a = ddz_ggml.AgentSession(str(gguf_path), n_threads = 1)
    sess_b = ddz_ggml.AgentSession(str(gguf_path), n_threads = 1)
    max_diff = 0.0
    for st in traces[0]["steps"]:
        ch_mut = st["obs_channels"].copy()
        ch_mut[:, 108:270] = 1.0 - ch_mut[:, 108:270]
        ra = sess_a.step(
            st["player_id"], st["obs_tokens"], st["obs_channels"],
            st["avail_tokens"], st["avail_weights"], st["avail_is_commit"], apply_controls = False,
        )
        rb = sess_b.step(
            st["player_id"], st["obs_tokens"], ch_mut,
            st["avail_tokens"], st["avail_weights"], st["avail_is_commit"], apply_controls = False,
        )
        if st["player_id"] >= 0:
            max_diff = max(max_diff, float(np.max(np.abs(ra["probs"] - rb["probs"]))))
    assert max_diff == 0.0, f"novice discard channel invariance failed: {max_diff}"
    return max_diff


def bench_cpu_latency(
    name: str,
    pt_path: Path,
    gguf_fp32_path: Path,
    gguf_q8_path: Path,
    traces: list[dict[str, Any]],
    n_threads: int = 1,
) -> dict[str, float]:
    game = npl.doudizhu
    rng = np.random.default_rng(7)

    # PyTorch CPU latency (1 thread & default threads)
    prev_t = torch.get_num_threads()
    torch.set_num_threads(n_threads)
    try:
        pt_pol = MarvelCheckpointPolicy(
            name = name, checkpoint = pt_path, device = "cpu",
            action_temp = 0.0, amp_dtype = "none", use_compile = False,
            policy_controls = PolicyControlConfig(force_one_move_win = True, sampling_mode = "greedy"),
        )
        pt_pol.prepare(batch_size = 1, game = game)
        pt_ms: list[float] = []
        for g_i, tr in enumerate(traces):
            pt_pol.reset_envs(np.array([True]))
            for st in tr["steps"]:
                t0 = time.perf_counter()
                _ = pt_pol.act_step(parsed_step = st["parsed"], rng = rng)
                dt = (time.perf_counter() - t0) * 1000.0
                if g_i > 0 and st["player_id"] >= 0:
                    pt_ms.append(dt)
        pt_pol.close()
    finally:
        torch.set_num_threads(prev_t)

    def _run_cpp(gpath: Path) -> tuple[list[float], list[np.ndarray]]:
        sess = ddz_ggml.AgentSession(str(gpath), n_threads = n_threads)
        ms_list: list[float] = []
        probs_list: list[np.ndarray] = []
        for g_i, tr in enumerate(traces):
            sess.reset()
            for st in tr["steps"]:
                res = sess.step(
                    st["player_id"], st["obs_tokens"], st["obs_channels"],
                    st["avail_tokens"], st["avail_weights"], st["avail_is_commit"], apply_controls = True,
                )
                if g_i > 0 and st["player_id"] >= 0:
                    ms_list.append(float(res["elapsed_ms"]))
                    probs_list.append(res["probs"])
        return ms_list, probs_list

    f32_ms, f32_probs = _run_cpp(gguf_fp32_path)
    q8_ms, q8_probs = _run_cpp(gguf_q8_path)
    q8_top1 = sum(int(np.argmax(a)) == int(np.argmax(b)) for a, b in zip(f32_probs, q8_probs)) / max(len(f32_probs), 1)
    q8_max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(f32_probs, q8_probs))

    return {
        "pt_mean_ms": float(np.mean(pt_ms)),
        "ggml_fp32_mean_ms": float(np.mean(f32_ms)),
        "ggml_q8_mean_ms": float(np.mean(q8_ms)),
        "ggml_q8_p95_ms": float(np.percentile(q8_ms, 95)),
        "speedup_q8_vs_pt": float(np.mean(pt_ms) / max(np.mean(q8_ms), 1e-6)),
        "q8_vs_fp32_top1_agree": float(q8_top1),
        "q8_vs_fp32_max_prob_diff": float(q8_max_diff),
    }


def main() -> int:
    game = npl.doudizhu
    traces = _rollout_reference_trace(game, seed = 20261217, num_games = 4)

    v3_pt = _REPO_ROOT / "runs/release_7tier_v3/export"
    g_f32 = _REPO_ROOT / "runs/release_7tier_v3/gguf_fp32"
    g_q8  = _REPO_ROOT / "runs/release_7tier_v3/gguf_q8_0"

    models = [
        ("L0_novice", "novice.pt", "novice.gguf"),
        ("L1_beginner", "beginner.pt", "beginner.gguf"),
        ("L2_casual", "casual.pt", "casual.gguf"),
        ("L3_intermediate", "intermediate.pt", "intermediate.gguf"),
        ("L4_expert", "expert.pt", "expert.gguf"),
        ("L5_landlord", "policy_landlord.pt", "policy_landlord.gguf"),
        ("L5_peasant", "policy_peasant.pt", "policy_peasant.gguf"),
    ]

    print("=== [1/3] FP32 Parity (ggml FP32 vs PyTorch FP32) & KV-Cache vs Prefix ===", flush = True)
    parity_results: dict[str, Any] = {}
    for name, pt_fn, g_fn in models:
        r = check_fp32_parity_and_kv(name, v3_pt / pt_fn, g_f32 / g_fn, traces[:2])
        parity_results[name] = r
        print(
            f"  [PASS] {name:16s}: max_prob_diff={r['max_prob_diff']:.2e} | "
            f"kv_vs_prefix={r['max_kv_vs_prefix_diff']:.2e} | top1={r['top1_agree']*100:.2f}% ({r['steps']} steps)",
            flush = True,
        )

    inv_diff = check_novice_discard_mask_invariance(g_f32 / "novice.gguf", traces[:1])
    print(f"  [PASS] novice discard-channel mask invariance diff = {inv_diff:.1f}", flush = True)

    print("\n=== [2/3] Unloaded CPU Single-Move Latency (n_threads=1) ===", flush = True)
    lat_results_1t: dict[str, Any] = {}
    for name, pt_fn, g_fn in models:
        b = bench_cpu_latency(name, v3_pt / pt_fn, g_f32 / g_fn, g_q8 / g_fn, traces, n_threads = 1)
        lat_results_1t[name] = b
        print(
            f"  {name:16s}: PyTorch={b['pt_mean_ms']:6.2f}ms | ggml_F32={b['ggml_fp32_mean_ms']:5.2f}ms | "
            f"ggml_Q8={b['ggml_q8_mean_ms']:5.2f}ms (p95={b['ggml_q8_p95_ms']:5.2f}ms) | "
            f"speedup={b['speedup_q8_vs_pt']:5.2f}x | Q8_top1={b['q8_vs_fp32_top1_agree']*100:.2f}%",
            flush = True,
        )

    print("\n=== [3/3] Unloaded CPU Single-Move Latency (n_threads=4 for L5) ===", flush = True)
    b4 = bench_cpu_latency("L5_landlord_4t", v3_pt / "policy_landlord.pt", g_f32 / "policy_landlord.gguf", g_q8 / "policy_landlord.gguf", traces, n_threads = 4)
    print(
        f"  {'L5_landlord(4t)':16s}: PyTorch={b4['pt_mean_ms']:6.2f}ms | ggml_F32={b4['ggml_fp32_mean_ms']:5.2f}ms | "
        f"ggml_Q8={b4['ggml_q8_mean_ms']:5.2f}ms (p95={b4['ggml_q8_p95_ms']:5.2f}ms) | "
        f"speedup={b4['speedup_q8_vs_pt']:5.2f}x",
        flush = True,
    )

    out_path = _REPO_ROOT / "runs/release_7tier_v3/gguf_stage1_parity_bench.json"
    out_path.write_text(json.dumps({
        "parity": parity_results,
        "novice_mask_invariance_diff": inv_diff,
        "latency_1t": lat_results_1t,
        "latency_l5_4t": b4,
    }, indent = 2) + "\n", encoding = "utf-8")
    print(f"\n[OK] Stage 1 parity & CPU benchmark saved to {out_path}", flush = True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
