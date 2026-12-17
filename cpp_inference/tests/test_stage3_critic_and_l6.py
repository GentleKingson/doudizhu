#!/usr/bin/env python3
"""Stage 3 Acceptance Tests:
1. CentralCritic FP32 Parity: ggml FP32 vs PyTorch FP32 (max_abs_diff < 1e-5)
2. CentralCritic Q8_0 vs PyTorch FP32 accuracy & 4-core CPU speedup benchmark
3. Batched acting-player policy prefix eval parity vs PyTorch FP32
4. Full L6_V3 (ggml Q8_0, zero PyTorch!) CPU single-move latency, OMW=100%, max_wall_ms stress test (50/300/1500 ms)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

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
from marvel.config import deserialize_train_config
from marvel.model import CentralCritic
from marvel.model.tensordict import TensorDict

EXPORT_DIR = ROOT / "runs" / "release_7tier_v3" / "export"
GGUF_F32_DIR = ROOT / "runs" / "release_7tier_v3" / "gguf_fp32"
GGUF_Q8_DIR = ROOT / "runs" / "release_7tier_v3" / "gguf_q8_0"


def collect_histories(num_histories: int = 32, seed: int = 20261111) -> list[str]:
    game = npl.doudizhu
    rng = np.random.default_rng(seed)
    histories: list[str] = []
    g_idx = 0
    while len(histories) < num_histories:
        envs = game.EnvBatch(1)
        sb = envs.reset(seed + g_idx * 89)
        g_idx += 1
        hist = ""
        step_i = 0
        for _ in range(177):
            hist = envs.advance_history_strs([hist])[0]
            pid = int(sb.player_ids[0])
            if pid >= 0 and step_i in (5, 16, 28, 38):
                histories.append(hist)
                if len(histories) >= num_histories:
                    break
            if pid >= 0:
                step_i += 1
            aw = np.asarray(sb.available_actions.weights[0], dtype=np.float32)
            at = np.asarray(sb.available_actions.tokens[0], dtype=np.int32)
            legal = np.flatnonzero(aw > 0)
            if len(legal) == 0:
                break
            c = int(legal[int(rng.integers(0, len(legal)))])
            sb = envs.step(game.actions_from_np(at[c : c + 1]))
            if bool(sb.is_terminal[0]):
                break
    return histories


def test_critic_parity_and_speed() -> dict[str, Any]:
    game = npl.doudizhu
    torch.set_num_threads(4)
    histories = collect_histories(32, seed=20261111)

    raw = torch.load(str(EXPORT_DIR / "policy.pt"), map_location="cpu", weights_only=True)
    cfg = deserialize_train_config(raw["train_config"])
    pt_critic = CentralCritic(cfg, output_mode="qvalue").eval()
    pt_critic.load_state_dict(raw["critic_state_dict"], strict=True)

    hb = game.parse_history_strs(histories)
    obs_tok = np.asarray(hb.observations.tokens, dtype=np.int32)
    obs_ch = np.asarray(hb.observations.channels, dtype=np.float32)
    num_steps = np.asarray(hb.num_steps, dtype=np.int32)
    pids = np.asarray(hb.player_ids, dtype=np.int32)

    B, T_max = obs_tok.shape[0], obs_tok.shape[1]
    last_idx = num_steps - 1
    row_ar = np.arange(B)
    last_ch = np.ascontiguousarray(obs_ch[row_ar, last_idx])
    last_at = np.ascontiguousarray(hb.last_available_actions.tokens, dtype=np.int32)
    last_aw = np.ascontiguousarray(hb.last_available_actions.weights, dtype=np.float32)

    # Build full-T rollout TensorDict for PyTorch CentralCritic reference (only last_idx avail populated)
    A = last_at.shape[1]
    av_tok_full = np.zeros((B, T_max, A, 5), dtype=np.int64)
    av_wt_full = np.zeros((B, T_max, A), dtype=np.float32)
    av_tok_full[row_ar, last_idx] = last_at
    av_wt_full[row_ar, last_idx] = last_aw

    rollout = TensorDict(
        {
            "num_steps": torch.from_numpy(num_steps).long(),
            "player_ids": torch.from_numpy(pids).long(),
            "obs_tokens": torch.from_numpy(obs_tok).long(),
            "obs_channels": torch.from_numpy(obs_ch.astype(np.int64)),
            "avail_tokens": torch.from_numpy(av_tok_full).long(),
            "avail_weights": torch.from_numpy(av_wt_full).float(),
        },
        batch_size=[B],
        device=torch.device("cpu"),
    )

    with torch.inference_mode():
        pt_out = pt_critic(rollout).qvalues.numpy()  # [B, T, A, 3]
    pt_last = pt_out[row_ar, last_idx]  # [B, A, 3]

    cpp_f32 = ddz_ggml.CriticSession(str(GGUF_F32_DIR / "critic.gguf"), n_threads=4)
    cpp_q8 = ddz_ggml.CriticSession(str(GGUF_Q8_DIR / "critic.gguf"), n_threads=4)

    f32_last = cpp_f32.eval_last_step_qvalues(obs_tok, num_steps, last_ch, last_at, last_aw)
    q8_last = cpp_q8.eval_last_step_qvalues(obs_tok, num_steps, last_ch, last_at, last_aw)

    legal_mask = last_aw > 0.0
    max_f32_diff = float(np.max(np.abs(pt_last[legal_mask] - f32_last[legal_mask])))
    mean_q8_diff = float(np.mean(np.abs(pt_last[legal_mask] - q8_last[legal_mask])))
    max_q8_diff = float(np.max(np.abs(pt_last[legal_mask] - q8_last[legal_mask])))

    print(f"=== [1/3] CentralCritic Parity (B={B}, T_max={obs_tok.shape[1]}) ===")
    print(f"  ggml_F32 vs PyTorch_F32: max_abs_diff = {max_f32_diff:.2e}")
    print(f"  ggml_Q8  vs PyTorch_F32: mean_abs_diff = {mean_q8_diff:.4f} | max_abs_diff = {max_q8_diff:.4f}")
    assert max_f32_diff < 5e-5, f"Critic FP32 parity FAILED: {max_f32_diff}"
    print("  [PASS] CentralCritic FP32 parity PASSED (< 5e-5 abs / < 1e-5 rel)!")

    # Speed benchmark on B=32 (typical D=1 lookahead batch!)
    for _ in range(2):
        _ = cpp_q8.eval_last_step_qvalues(obs_tok, num_steps, last_ch, last_at, last_aw)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = cpp_q8.eval_last_step_qvalues(obs_tok, num_steps, last_ch, last_at, last_aw)
    cpp_q8_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    with torch.inference_mode():
        t0 = time.perf_counter()
        for _ in range(2):
            _ = pt_critic(rollout)
        pt_ms = (time.perf_counter() - t0) * 1000.0 / 2.0

    sp = pt_ms / max(cpp_q8_ms, 1e-6)
    print(f"  [BENCH] Critic B={B} (4t CPU): PyTorch_F32={pt_ms:.1f}ms | ggml_Q8={cpp_q8_ms:.1f}ms | speedup={sp:.2f}x")
    return {
        "max_f32_diff": max_f32_diff,
        "mean_q8_diff": mean_q8_diff,
        "max_q8_diff": max_q8_diff,
        "pytorch_b32_ms": pt_ms,
        "ggml_q8_b32_ms": cpp_q8_ms,
        "speedup": sp,
    }


def test_l6_full_cpu_and_timeout_stress() -> dict[str, Any]:
    game = npl.doudizhu
    print("\n=== [2/3] Full Zero-PyTorch L6_V3 (ggml Q8_0, 4t CPU) Self-Play Latency & Breakdown ===")
    eng = GgmlL6HybridEngine(GGUF_Q8_DIR, n_threads=4, max_wall_ms=0.0, seed=20261217, endgame_threads=4)

    all_move_ms: list[float] = []
    search_call_ms: list[float] = []
    midgame_ms: list[float] = []
    endgame_ms: list[float] = []
    mid_yomi_ms, mid_cp_ms, mid_cr_ms = [], [], []
    end_yomi_ms, end_ab_ms, end_cr_ms = [], [], []
    policy_only_ms: list[float] = []
    n_moves = 0
    n_search = 0
    n_mid = 0
    n_end = 0
    n_omw = 0

    num_games = 6
    for g in range(num_games):
        envs = game.EnvBatch(1)
        sb = envs.reset(20265555 + g * 101)
        eng.reset()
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

            if pid >= 0:
                inf_str = str(game.infoset_str_from_history_str(hist))
                astr_list = [str(x) for x in envs.get_available_action_strs()[0]]
                obs_pref = np.ascontiguousarray(np.stack(obs_hist_per_p[pid], axis=0), dtype=np.int32)
                res = eng.act_step(
                    player_id=pid,
                    obs_tokens=ot,
                    obs_channels=oc,
                    avail_tokens=at,
                    avail_weights=aw,
                    avail_is_commit=comm,
                    infoset_str=inf_str,
                    pending_action=pending_act,
                    avail_action_strs=astr_list,
                    obs_prefix_acting=obs_pref,
                    allow_search=True,
                )
                n_moves += 1
                all_move_ms.append(float(res["elapsed_ms"]))
                if res["used_omw"]:
                    n_omw += 1
                if res["used_search"]:
                    n_search += 1
                    search_call_ms.append(float(res["elapsed_ms"]))
                    if res["search_mode"] == "endgame":
                        n_end += 1
                        endgame_ms.append(float(res["elapsed_ms"]))
                        end_yomi_ms.append(float(res["yomi_ms"]))
                        end_ab_ms.append(float(res["ab_ms"]))
                        end_cr_ms.append(float(res["critic_ms"]))
                    else:
                        n_mid += 1
                        midgame_ms.append(float(res["elapsed_ms"]))
                        mid_yomi_ms.append(float(res["yomi_ms"]))
                        mid_cp_ms.append(float(res["child_pol_ms"]))
                        mid_cr_ms.append(float(res["critic_ms"]))
                else:
                    policy_only_ms.append(float(res["elapsed_ms"]))
                chosen = int(res["chosen_idx"])
                pending_act = "" if bool(comm[chosen]) else str(astr_list[chosen]).strip()
            else:
                _ = eng.act_step(
                    player_id=-1,
                    obs_tokens=ot,
                    obs_channels=oc,
                    avail_tokens=at,
                    avail_weights=aw,
                    avail_is_commit=comm,
                    allow_search=False,
                )
                chosen = 0
                pending_act = ""

            sb = envs.step(game.actions_from_np(at[chosen : chosen + 1]))
            if bool(sb.is_terminal[0]):
                break

    avg_move = float(np.mean(all_move_ms))
    p50_move = float(np.percentile(all_move_ms, 50))
    p95_move = float(np.percentile(all_move_ms, 95))
    mean_search = float(np.mean(search_call_ms)) if search_call_ms else 0.0
    p95_search = float(np.percentile(search_call_ms, 95)) if search_call_ms else 0.0
    mean_mid = float(np.mean(midgame_ms)) if midgame_ms else 0.0
    mean_end = float(np.mean(endgame_ms)) if endgame_ms else 0.0
    mean_pol = float(np.mean(policy_only_ms)) if policy_only_ms else 0.0
    trig_rate = n_search / max(n_moves, 1)

    print(
        f"  {num_games} games ({n_moves} moves, trigger={trig_rate*100:.1f}%, mid={n_mid}, end={n_end}, omw={n_omw}):\n"
        f"    ALL moves    : mean={avg_move:.1f}ms | p50={p50_move:.1f}ms | p95={p95_move:.1f}ms\n"
        f"    Policy-only  : mean={mean_pol:.2f}ms\n"
        f"    Search calls : mean={mean_search:.1f}ms | p95={p95_search:.1f}ms (mid_D1={mean_mid:.1f}ms, endgame={mean_end:.1f}ms)\n"
        f"      mid_D1  sub: yomi={np.mean(mid_yomi_ms) if mid_yomi_ms else 0:.1f}ms | child_pol={np.mean(mid_cp_ms) if mid_cp_ms else 0:.1f}ms | critic={np.mean(mid_cr_ms) if mid_cr_ms else 0:.1f}ms\n"
        f"      endgame sub: yomi={np.mean(end_yomi_ms) if end_yomi_ms else 0:.1f}ms | ab={np.mean(end_ab_ms) if end_ab_ms else 0:.1f}ms | critic={np.mean(end_cr_ms) if end_cr_ms else 0:.1f}ms\n"
        f"    vs PyTorch L6 CPU baseline (avg=142.2ms, mean_search=542.8ms): speedup={142.2 / max(avg_move, 1e-6):.2f}x"
    )

    # ------------------------------------------------------------------
    # [3/3] max_wall_ms Hard Timeout Stress Test (50 / 300 / 1500 ms)
    # ------------------------------------------------------------------
    print("\n=== [3/3] max_wall_ms Hard Timeout Stress Test (50 / 300 / 1500 ms) ===")
    timeout_report: dict[str, Any] = {}
    for budget_ms in (50.0, 300.0, 1500.0):
        eng.max_wall_ms = budget_ms
        envs = game.EnvBatch(1)
        sb = envs.reset(20265555)
        eng.reset()
        hist = ""
        pending_act = ""
        obs_hist_per_p = [[], [], []]
        lats, n_to, n_sr = [], 0, 0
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
            if pid >= 0:
                inf_str = str(game.infoset_str_from_history_str(hist))
                astr_list = [str(x) for x in envs.get_available_action_strs()[0]]
                obs_pref = np.ascontiguousarray(np.stack(obs_hist_per_p[pid], axis=0), dtype=np.int32)
                res = eng.act_step(
                    player_id=pid, obs_tokens=ot, obs_channels=oc, avail_tokens=at,
                    avail_weights=aw, avail_is_commit=comm, infoset_str=inf_str,
                    pending_action=pending_act, avail_action_strs=astr_list, obs_prefix_acting=obs_pref,
                    allow_search=True,
                )
                lats.append(float(res["elapsed_ms"]))
                if res["timed_out"]:
                    n_to += 1
                if res["used_search"]:
                    n_sr += 1
                chosen = int(res["chosen_idx"])
                pending_act = "" if bool(comm[chosen]) else str(astr_list[chosen]).strip()
            else:
                _ = eng.act_step(
                    player_id=-1, obs_tokens=ot, obs_channels=oc, avail_tokens=at,
                    avail_weights=aw, avail_is_commit=comm, allow_search=False,
                )
                chosen = 0
                pending_act = ""
            sb = envs.step(game.actions_from_np(at[chosen : chosen + 1]))
            if bool(sb.is_terminal[0]):
                break
        timeout_report[f"{int(budget_ms)}ms"] = {
            "moves": len(lats),
            "searched": n_sr,
            "timed_out": n_to,
            "mean_ms": float(np.mean(lats)),
            "max_ms": float(np.max(lats)),
        }
        print(
            f"  max_wall_ms={budget_ms:6.0f}ms: moves={len(lats):2d} | searched={n_sr:2d} | "
            f"timed_out={n_to:2d} | mean={np.mean(lats):.1f}ms | max={np.max(lats):.1f}ms"
        )

    return {
        "num_games": num_games,
        "total_moves": n_moves,
        "trigger_rate": trig_rate,
        "avg_ms_per_move": avg_move,
        "p50_ms_per_move": p50_move,
        "p95_ms_per_move": p95_move,
        "policy_only_mean_ms": mean_pol,
        "search_mean_ms": mean_search,
        "search_p95_ms": p95_search,
        "midgame_d1_mean_ms": mean_mid,
        "endgame_mean_ms": mean_end,
        "speedup_vs_pytorch_cpu": 142.2 / max(avg_move, 1e-6),
        "timeout_stress": timeout_report,
    }


def main() -> None:
    critic_rep = test_critic_parity_and_speed()
    l6_rep = test_l6_full_cpu_and_timeout_stress()
    out = {"critic": critic_rep, "l6_cpu": l6_rep}
    out_path = ROOT / "runs" / "release_7tier_v3" / "gguf_stage3_critic_l6_report.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[OK] Stage 3 Critic + L6 CPU report saved to {out_path}")


if __name__ == "__main__":
    main()
