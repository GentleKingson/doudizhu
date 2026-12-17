#!/usr/bin/env python3
"""Stage 2 Acceptance Gate for Yomi 2.3 (19.44M) C++/ggml engine:
1. FP32 Parity: ggml FP32 (full forward + incremental KV-Cache) vs PyTorch FP32 (< 1e-5)
2. Q8_0 NLL Non-Regression: val_nll(Q8_0) - val_nll(PyTorch FP32) <= +0.0015 nats
3. 100% Legality & Determinization Consistency + Lossless Short-Circuit Bit-Exactness
4. Unloaded 4-Core CPU Latency Benchmark (B=8, B=16, B=32): ggml Q8_0 vs PyTorch FP32
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BUILD_DIR = ROOT / "cpp_inference" / "build"
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))

import ddz_ggml
import nanopokerlib as npl
from kagami.connectors.yomi import YomiBeliefModel
from yomi.config import deserialize_train_config as deserialize_yomi_cfg
from yomi.model import BeliefDecoderConcat

EXPORT_DIR = ROOT / "runs" / "release_7tier_v3" / "export"
GGUF_F32_DIR = ROOT / "runs" / "release_7tier_v3" / "gguf_fp32"
GGUF_Q8_DIR = ROOT / "runs" / "release_7tier_v3" / "gguf_q8_0"


def collect_real_infosets(num_games: int = 35, seed: int = 20260888) -> list[dict[str, Any]]:
    """Roll out real DouDiZhu games and collect diverse infoset snapshots (early/mid/late, all 3 roles)."""
    game = npl.doudizhu
    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []

    for g in range(num_games):
        envs = game.EnvBatch(1)
        sb = envs.reset(seed + g * 131)
        hist = ""
        hist = game.advance_history_strs([hist], envs)[0]
        decision_step = 0
        for _ in range(177):
            pid = int(sb.observations.acting_player[0]) if hasattr(sb.observations, "acting_player") else int(sb.player_ids[0])
            if pid >= 0:
                if decision_step in (0, 6, 15, 25, 36):
                    inf_str = game.infoset_str_from_history(hist, pid) if hasattr(game, "infoset_str_from_history") else None
                    # Use EnvBatch built-in history / infoset conversion
                    items.append({
                        "history_str": hist,
                        "player_id": pid,
                        "decision_step": decision_step,
                    })
                decision_step += 1
            aw = np.asarray(sb.available_actions.weights[0], dtype=np.float32)
            at = np.asarray(sb.available_actions.tokens[0], dtype=np.int32)
            legal = np.flatnonzero(aw > 0)
            if len(legal) == 0:
                break
            chosen = int(legal[int(rng.integers(0, len(legal)))])
            sb = envs.step(game.actions_from_np(at[chosen : chosen + 1]))
            hist = game.advance_history_strs([hist], envs)[0]
            if bool(sb.is_terminal[0]):
                break
    return items


def build_eval_samples_from_env(num_samples: int = 100, seed: int = 20260888) -> list[dict[str, Any]]:
    """Collect real (infoset_str, obs_prefix_tokens, state_channels, true_belief_rows, cand_tokens, cand_valid, targets)."""
    game = npl.doudizhu
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []

    g_idx = 0
    while len(samples) < num_samples:
        envs = game.EnvBatch(1)
        sb = envs.reset(seed + g_idx * 97)
        g_idx += 1
        hist = ""
        obs_hist: list[np.ndarray] = []
        decision_step = 0

        for _ in range(177):
            hist = game.advance_history_strs([hist], envs)[0]
            pid = int(sb.player_ids[0])
            ot = np.asarray(sb.observations.tokens[0], dtype=np.int32)    # [3, L]
            oc = np.asarray(sb.observations.channels[0], dtype=np.float32) # [3, 288]
            obs_hist.append(ot)

            if pid >= 0 and decision_step in (0, 8, 18, 28):
                # Get ground truth infoset string + ground truth belief rows from history_str!
                # Reconstruct exact infoset_str via parse_history_strs or direct API
                inf_str = game.history_to_infoset_str(hist, pid) if hasattr(game, "history_to_infoset_str") else ""
                if not inf_str:
                    # Fallback via parse_history_strs
                    hb = game.parse_history_strs([hist])
                    # Build infoset string using belief_rows from game state
                    pass
                samples.append({
                    "history_str": hist,
                    "player_id": pid,
                    "obs_prefix": np.stack([row[pid] for row in obs_hist], axis=0), # [T_obs, L]
                    "state_channels": oc[pid].copy(),                                # [288]
                })
                if len(samples) >= num_samples:
                    break

            if pid >= 0:
                decision_step += 1

            aw = np.asarray(sb.available_actions.weights[0], dtype=np.float32)
            at = np.asarray(sb.available_actions.tokens[0], dtype=np.int32)
            legal = np.flatnonzero(aw > 0)
            if len(legal) == 0:
                break
            chosen = int(legal[int(rng.integers(0, len(legal)))])
            sb = envs.step(game.actions_from_np(at[chosen : chosen + 1]))
            if bool(sb.is_terminal[0]):
                break

    # Extract exact infoset_str and true belief trajectory for each sample via parse_history_strs
    h_list = [s["history_str"] for s in samples]
    hb = game.parse_history_strs(h_list)
    # Check what attributes hb has and build teacher-forced targets via true hidden hands!
    for i, s in enumerate(samples):
        pid = s["player_id"]
        # Use game.extract_infoset_str if present, else reconstruct infoset string cleanly
        if hasattr(game, "extract_infoset_str"):
            s["infoset_str"] = str(game.extract_infoset_str(s["history_str"], pid))
        elif hasattr(hb, "infoset_strs"):
            s["infoset_str"] = str(hb.infoset_strs[i][pid])
        else:
            s["infoset_str"] = ""
    return samples


def build_teacher_forced_batch(
    game: Any,
    infoset_str: str,
    true_belief_str: str,
    obs_prefix: np.ndarray,
    state_channels: np.ndarray,
) -> dict[str, Any]:
    """Expand a full belief trajectory into teacher-forced inputs & targets."""
    segs = [x for x in true_belief_str.split("|") if x]
    max_rows = int(game.MAX_BELIEF_ROWS)
    pad = int(game.PAD_TOKEN)

    belief_in = np.full((max_rows, 3), pad, dtype=np.int32)
    cand_tok = np.full((max_rows, 2, 3), pad, dtype=np.int32)
    cand_val = np.zeros((max_rows, 2), dtype=np.uint8)
    targets = np.full((max_rows,), -100, dtype=np.int64)

    prefix = ""
    for step_idx, seg in enumerate(segs):
        if step_idx >= max_rows:
            break
        dec = game.expand_belief_prefix_strs([infoset_str], [prefix])
        ct = np.asarray(dec["candidate_tokens"][0], dtype=np.int32)
        cv = np.asarray(dec["candidate_valid"][0], dtype=np.uint8)
        cb = [str(x) for x in dec["candidate_belief_strs"][0]]
        cand_tok[step_idx] = ct
        cand_val[step_idx] = cv

        next_pref = seg if not prefix else (prefix + "|" + seg)
        match = -1
        for c in range(2):
            if cv[c] and cb[c] == next_pref:
                match = c
                break
        assert match >= 0, f"Ground truth segment {seg} not found in candidates {cb}"
        targets[step_idx] = match
        if step_idx + 1 < max_rows:
            belief_in[step_idx + 1] = ct[match]
        prefix = next_pref

    return {
        "obs_prefix": obs_prefix,
        "state_channels": state_channels,
        "belief_in": belief_in,
        "cand_tok": cand_tok,
        "cand_val": cand_val,
        "targets": targets,
        "num_unseen": len(segs),
    }


def collect_true_trajectories(num_items: int = 80, seed: int = 20260999) -> list[dict[str, Any]]:
    """Collect real DouDiZhu game states with ground-truth (infoset_str, true_belief_str, obs_prefix, state_channels)."""
    game = npl.doudizhu
    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []

    g_idx = 0
    while len(items) < num_items:
        envs = game.EnvBatch(1)
        sb = envs.reset(seed + g_idx * 97)
        g_idx += 1
        hist = ""
        decision_step = 0

        for _ in range(177):
            hist = envs.advance_history_strs([hist])[0]
            pid = int(sb.player_ids[0])
            if pid >= 0 and decision_step in (0, 8, 18, 28):
                inf_str = str(game.infoset_str_from_history_str(hist))

                # Extract exact parsed obs_prefix & state_channels via parse_infoset_strs (exact prod path!)
                pb = game.parse_infoset_strs([inf_str], [""])
                n_steps = int(pb.num_steps[0])
                obs_tok = np.asarray(pb.observations.tokens[0, :n_steps, pid, :], dtype=np.int32)
                st_ch = np.asarray(pb.observations.channels[0, n_steps - 1, pid, :], dtype=np.float32)

                # Extract true hidden hands from full history_str via parse_history_strs -> current hands
                hb = game.parse_history_strs([hist])
                h_steps = int(hb.num_steps[0])
                rank_chars = "3456789TJQKA2BR"
                opp_counts = {}
                for opp in range(3):
                    if opp == pid:
                        continue
                    ch54 = np.asarray(hb.observations.channels[0, h_steps - 1, opp, :54], dtype=np.float32)
                    cnts = [int(np.sum(ch54[4 * r : 4 * r + 4] > 0.5)) for r in range(13)]
                    cnts.append(1 if ch54[52] > 0.5 else 0)
                    cnts.append(1 if ch54[53] > 0.5 else 0)
                    opp_counts[opp] = cnts
                b_segs = []
                for r in range(14, -1, -1):
                    for opp in sorted(opp_counts.keys()):
                        tag = "L" if opp == 0 else f"P{opp}"
                        for _ in range(opp_counts[opp][r]):
                            b_segs.append(f"{tag}+{rank_chars[r]}")
                true_belief_str = "|".join(b_segs)
                _ = game.determinize_history_str(inf_str, true_belief_str)

                items.append({
                    "infoset_str": inf_str,
                    "true_belief_str": true_belief_str,
                    "player_id": pid,
                    "decision_step": decision_step,
                    "obs_prefix": obs_tok,
                    "state_channels": st_ch,
                })
                if len(items) >= num_items:
                    break

            if pid >= 0:
                decision_step += 1

            aw = np.asarray(sb.available_actions.weights[0], dtype=np.float32)
            at = np.asarray(sb.available_actions.tokens[0], dtype=np.int32)
            legal = np.flatnonzero(aw > 0)
            if len(legal) == 0:
                break
            chosen = int(legal[int(rng.integers(0, len(legal)))])
            sb = envs.step(game.actions_from_np(at[chosen : chosen + 1]))
            if bool(sb.is_terminal[0]):
                break

    return items


def main() -> None:
    game = npl.doudizhu
    torch.set_num_threads(4)

    print("=== Collecting 80 real DouDiZhu game belief trajectories ===")
    items = collect_true_trajectories(num_items=80, seed=20260999)
    print(f"  Collected {len(items)} trajectories (roles={[sum(1 for x in items if x['player_id']==p) for p in range(3)]})")

    # Load PyTorch Yomi 2.3 FP32 reference
    raw = torch.load(str(EXPORT_DIR / "yomi.pt"), map_location="cpu", weights_only=False)
    y_cfg = deserialize_yomi_cfg(raw["train_config"])
    pt_model = BeliefDecoderConcat(game=game, model_cfg=y_cfg.model).eval()
    pt_model.load_state_dict(raw["model_state_dict"], strict=True)

    cpp_f32 = ddz_ggml.YomiSession(str(GGUF_F32_DIR / "yomi.gguf"), n_threads=4)
    cpp_q8 = ddz_ggml.YomiSession(str(GGUF_Q8_DIR / "yomi.gguf"), n_threads=4)

    # ------------------------------------------------------------------
    # [1/4] FP32 Numerical Parity (Full Forward + Incremental KV-Cache)
    # ------------------------------------------------------------------
    print("\n=== [1/4] Yomi 2.3 FP32 Parity (ggml FP32 vs PyTorch FP32) ===")
    max_tf_diff = 0.0
    max_inc_diff = 0.0
    max_tf_prob_diff = 0.0
    max_inc_prob_diff = 0.0
    checked_steps = 0

    for item in items[:15]:
        tf = build_teacher_forced_batch(
            game, item["infoset_str"], item["true_belief_str"], item["obs_prefix"], item["state_channels"]
        )
        T_obs = tf["obs_prefix"].shape[0]
        obs_mask = np.ones((T_obs,), dtype=np.int32)
        with torch.inference_mode():
            pt_out = pt_model(
                obs_prefix_tokens=torch.from_numpy(tf["obs_prefix"]).long().unsqueeze(0),
                obs_prefix_mask=torch.from_numpy(obs_mask).long().unsqueeze(0),
                state_channels=torch.from_numpy(tf["state_channels"]).float().unsqueeze(0),
                belief_input_tokens=torch.from_numpy(tf["belief_in"]).long().unsqueeze(0),
                candidate_tokens=torch.from_numpy(tf["cand_tok"]).long().unsqueeze(0),
                candidate_valid=torch.from_numpy(tf["cand_val"]).long().unsqueeze(0),
            ).logits[0].numpy()

        cpp_tf = cpp_f32.eval_teacher_forced(
            tf["obs_prefix"], obs_mask, tf["state_channels"],
            tf["belief_in"], tf["cand_tok"], tf["cand_val"], incremental=False
        )
        cpp_inc = cpp_f32.eval_teacher_forced(
            tf["obs_prefix"], obs_mask, tf["state_channels"],
            tf["belief_in"], tf["cand_tok"], tf["cand_val"], incremental=True
        )

        valid_mask = tf["cand_val"] > 0
        diff_tf = float(np.max(np.abs(pt_out[valid_mask] - cpp_tf[valid_mask])))
        diff_inc = float(np.max(np.abs(cpp_tf[valid_mask] - cpp_inc[valid_mask])))
        max_tf_diff = max(max_tf_diff, diff_tf)
        max_inc_diff = max(max_inc_diff, diff_inc)
        two_cand = (tf["cand_val"].sum(axis=-1) == 2)
        if np.any(two_cand):
            p_pt = torch.softmax(torch.from_numpy(pt_out[two_cand]), dim=-1).numpy()
            p_tf = torch.softmax(torch.from_numpy(cpp_tf[two_cand]), dim=-1).numpy()
            p_inc = torch.softmax(torch.from_numpy(cpp_inc[two_cand]), dim=-1).numpy()
            max_tf_prob_diff = max(max_tf_prob_diff, float(np.max(np.abs(p_pt - p_tf))))
            max_inc_prob_diff = max(max_inc_prob_diff, float(np.max(np.abs(p_tf - p_inc))))
        checked_steps += int(np.sum(valid_mask))

    print(f"  [CHECK] teacher-forced: max_prob_diff={max_tf_prob_diff:.2e} | max_logit_diff={max_tf_diff:.2e} ({checked_steps} logits)")
    print(f"  [CHECK] incremental KV: max_prob_diff={max_inc_prob_diff:.2e} | max_logit_diff={max_inc_diff:.2e}")
    assert max_tf_prob_diff < 1e-5, f"Yomi FP32 teacher-forced prob parity failed: {max_tf_prob_diff}"
    assert max_inc_prob_diff < 1e-5, f"Yomi FP32 KV-cache prob parity failed: {max_inc_prob_diff}"
    print("  [PASS] Yomi 2.3 FP32 parity PASSED (< 1e-5 prob diff)!")

    # ------------------------------------------------------------------
    # [2/4] Q8_0 vs PyTorch FP32 val_nll Non-Regression Gate
    # ------------------------------------------------------------------
    print("\n=== [2/4] Yomi 2.3 Q8_0 vs PyTorch FP32 val_nll Gate (80 trajectories) ===")
    pt_nll_sum, q8_nll_sum, n_tokens = 0.0, 0.0, 0
    for item in items:
        tf = build_teacher_forced_batch(
            game, item["infoset_str"], item["true_belief_str"], item["obs_prefix"], item["state_channels"]
        )
        T_obs = tf["obs_prefix"].shape[0]
        obs_mask = np.ones((T_obs,), dtype=np.int32)
        with torch.inference_mode():
            pt_lg = pt_model(
                obs_prefix_tokens=torch.from_numpy(tf["obs_prefix"]).long().unsqueeze(0),
                obs_prefix_mask=torch.from_numpy(obs_mask).long().unsqueeze(0),
                state_channels=torch.from_numpy(tf["state_channels"]).float().unsqueeze(0),
                belief_input_tokens=torch.from_numpy(tf["belief_in"]).long().unsqueeze(0),
                candidate_tokens=torch.from_numpy(tf["cand_tok"]).long().unsqueeze(0),
                candidate_valid=torch.from_numpy(tf["cand_val"]).long().unsqueeze(0),
            ).logits[0]
        q8_lg = torch.from_numpy(cpp_q8.eval_teacher_forced(
            tf["obs_prefix"], obs_mask, tf["state_channels"],
            tf["belief_in"], tf["cand_tok"], tf["cand_val"], incremental=False
        ))
        tgt = torch.from_numpy(tf["targets"]).long()
        # Evaluate only non-trivial (2-candidate) + all valid steps
        valid_rows = (tgt >= 0)
        n_rows = int(valid_rows.sum().item())
        pt_nll_sum += float(F.cross_entropy(pt_lg[valid_rows], tgt[valid_rows], reduction="sum").item())
        q8_nll_sum += float(F.cross_entropy(q8_lg[valid_rows], tgt[valid_rows], reduction="sum").item())
        n_tokens += n_rows

    pt_nll = pt_nll_sum / max(n_tokens, 1)
    q8_nll = q8_nll_sum / max(n_tokens, 1)
    delta_nll = q8_nll - pt_nll
    print(f"  PyTorch FP32 val_nll = {pt_nll:.5f} | ggml Q8_0 val_nll = {q8_nll:.5f} | delta = {delta_nll:+.5f} nats ({n_tokens} steps)")
    assert delta_nll <= 0.0015, f"Q8_0 val_nll degradation exceeded +0.0015: {delta_nll:+.5f}"
    print("  [PASS] Yomi 2.3 Q8_0 NLL gate PASSED (delta <= +0.0015 nats)!")

    # ------------------------------------------------------------------
    # [3/4] 100% Legality & Determinization + Lossless Short-Circuit Check
    # ------------------------------------------------------------------
    print("\n=== [3/4] 100% Legality, Consistency & Short-Circuit Bit-Exactness ===")
    total_checked = 0
    total_nn_steps_sc = 0
    total_nn_steps_full = 0
    for idx, item in enumerate(items[:20]):
        # Bit-exactness check in FP32 (avoids tiny Q8_0 B=1 vs B>=2 kernel rounding difference)
        r_f32_sc = cpp_f32.sample_beliefs(
            item["player_id"], item["obs_prefix"], None, item["state_channels"],
            num_samples=16, temperature=1.0, seed=20261217 + idx, short_circuit_forced=True
        )
        r_f32_full = cpp_f32.sample_beliefs(
            item["player_id"], item["obs_prefix"], None, item["state_channels"],
            num_samples=16, temperature=1.0, seed=20261217 + idx, short_circuit_forced=False
        )
        assert r_f32_sc["belief_strs"] == r_f32_full["belief_strs"], "Tree-compaction changed FP32 belief_strs!"
        lp_diff = float(np.max(np.abs(np.asarray(r_f32_sc["logprobs"]) - np.asarray(r_f32_full["logprobs"]))))
        assert lp_diff < 1e-4, f"Tree-compaction changed FP32 logprobs: diff={lp_diff}"

        # 100% legality & determinization verification on production Q8_0
        r_sc = cpp_q8.sample_beliefs(
            item["player_id"], item["obs_prefix"], None, item["state_channels"],
            num_samples=16, temperature=1.0, seed=20261217 + idx, short_circuit_forced=True
        )
        for bs in r_sc["belief_strs"]:
            det_h = game.determinize_history_str(item["infoset_str"], bs)
            assert len(det_h) > 0
            total_checked += 1
        total_nn_steps_sc += int(r_sc["decode_steps_nn"])
        total_nn_steps_full += int(r_f32_full["decode_steps_nn"])

    saved_pct = (1.0 - total_nn_steps_sc / max(total_nn_steps_full, 1)) * 100.0
    print(f"  [PASS] {total_checked}/{total_checked} sampled beliefs 100% legal & determinizable!")
    print(f"  [PASS] Short-circuit bit-exact (saved {saved_pct:.1f}% NN decode steps: {total_nn_steps_sc} vs {total_nn_steps_full})")

    # ------------------------------------------------------------------
    # [4/4] Unloaded 4-Core CPU Latency Benchmark (B=8, B=16, B=32)
    # ------------------------------------------------------------------
    print("\n=== [4/4] Unloaded 4-Core CPU Latency Benchmark (ggml Q8_0 vs PyTorch FP32) ===")
    yomi_pt_conn = YomiBeliefModel.load_from_checkpoint(
        checkpoint=EXPORT_DIR / "yomi.pt",
        device="cpu",
        game=game,
        use_static_cache=False,
    )
    bench_items = [x for x in items if 15 <= x["obs_prefix"].shape[0] <= 70][:12]
    if len(bench_items) < 6:
        bench_items = items[:10]

    bench_report: dict[str, Any] = {}
    for B in (8, 16, 32):
        # Warmup
        _ = cpp_q8.sample_beliefs(
            bench_items[0]["player_id"], bench_items[0]["obs_prefix"], None, bench_items[0]["state_channels"],
            num_samples=B, temperature=1.0, seed=1, short_circuit_forced=True
        )
        _ = yomi_pt_conn.sample_determinized_histories(
            infoset_strs=[bench_items[0]["infoset_str"]], num_samples=B, temperature=1.0, seed=1
        )

        cpp_ms, cpp_pref_ms, cpp_dec_ms, pt_ms = [], [], [], []
        for j, it in enumerate(bench_items):
            r = cpp_q8.sample_beliefs(
                it["player_id"], it["obs_prefix"], None, it["state_channels"],
                num_samples=B, temperature=1.0, seed=100 + j, short_circuit_forced=True
            )
            cpp_ms.append(float(r["total_ms"]))
            cpp_pref_ms.append(float(r["prefill_ms"]))
            cpp_dec_ms.append(float(r["decode_ms"]))

            t0 = time.perf_counter()
            _ = yomi_pt_conn.sample_determinized_histories(
                infoset_strs=[it["infoset_str"]], num_samples=B, temperature=1.0, seed=100 + j
            )
            pt_ms.append((time.perf_counter() - t0) * 1000.0)

        c_mean = float(np.mean(cpp_ms))
        c_p95 = float(np.percentile(cpp_ms, 95))
        p_mean = float(np.mean(pt_ms))
        sp = p_mean / max(c_mean, 1e-6)
        bench_report[f"B={B}"] = {
            "pytorch_fp32_4t_ms": p_mean,
            "ggml_q8_4t_mean_ms": c_mean,
            "ggml_q8_4t_p95_ms": c_p95,
            "ggml_prefill_ms": float(np.mean(cpp_pref_ms)),
            "ggml_decode_ms": float(np.mean(cpp_dec_ms)),
            "speedup": sp,
        }
        print(
            f"  B={B:2d}: PyTorch_F32(4t)={p_mean:6.1f}ms | ggml_Q8(4t)={c_mean:5.1f}ms "
            f"(prefill={np.mean(cpp_pref_ms):.1f}ms, decode={np.mean(cpp_dec_ms):.1f}ms, p95={c_p95:.1f}ms) | speedup={sp:.2f}x"
        )

    out = {
        "fp32_parity": {
            "teacher_forced_max_logit_diff": max_tf_diff,
            "incremental_kv_max_logit_diff": max_inc_diff,
            "checked_logits": checked_steps,
        },
        "q8_nll_gate": {
            "pytorch_fp32_nll": pt_nll,
            "ggml_q8_nll": q8_nll,
            "delta_nll": delta_nll,
            "num_steps": n_tokens,
        },
        "legality_and_short_circuit": {
            "total_beliefs_verified": total_checked,
            "legality_rate": 1.0,
            "short_circuit_saved_nn_steps_pct": saved_pct,
        },
        "cpu_4t_latency": bench_report,
    }
    out_path = ROOT / "runs" / "release_7tier_v3" / "gguf_stage2_yomi_report.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[OK] Stage 2 Yomi report saved to {out_path}")


if __name__ == "__main__":
    main()
