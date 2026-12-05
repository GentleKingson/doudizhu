#!/usr/bin/env python3
"""Automated batch-size, rollout concurrency, and host-CPU parallelism autotuner for TorchTPU VRPO.

Runs each candidate configuration in an isolated subprocess (so TPU HBM OOMs never corrupt
the parent process or leak `/dev/vfio/0`), verifies finite training losses, ranks feasible
configurations by end-to-end throughput (`games/s` and effective sample throughput), and
emits a recommended JSON training preset.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any


@dataclass(frozen = True)
class AutotuneCandidate:
    name: str
    collect_batch_size: int
    rollout_batch_size: int
    mini_batches: int
    omp_threads: int
    rollout_streams: int = 2
    grad_accum_steps: int = 1
    policy_epochs: int = 2
    aux_phase_epochs: int = 2
    amp_dtype: str = "bf16"
    muon_cast_dtype: str = "bf16"
    matmul_precision: str = "medium"


def default_candidates(
    *,
    target_effective_batch: int | None = None,
    host_cpus: int | None = None,
    model_preset: str = "base",
) -> list[AutotuneCandidate]:
    """Build hardware-appropriate candidate grid preserving valid minibatch divisibility."""
    cpus = int(host_cpus or os.cpu_count() or 8)
    t_mid = max(1, cpus // 2)

    if model_preset in ("mxu-med", "mxu-large"):
        return [
            AutotuneCandidate("MED_C1024_R1024_MB4_GA8_u32", 1024, 1024, 4, t_mid, rollout_streams = 2, grad_accum_steps = 8),
            AutotuneCandidate("MED_C1024_R1024_MB4_GA4_u64", 1024, 1024, 4, t_mid, rollout_streams = 2, grad_accum_steps = 4),
            AutotuneCandidate("MED_C1024_R512_MB4_GA8_u32", 1024, 512, 4, t_mid, rollout_streams = 2, grad_accum_steps = 8),
            AutotuneCandidate("MED_C1024_R512_MB4_GA16_u16", 1024, 512, 4, t_mid, rollout_streams = 2, grad_accum_steps = 16),
            AutotuneCandidate("MED_C2048_R1024_MB4_GA16_u32", 2048, 1024, 4, t_mid, rollout_streams = 2, grad_accum_steps = 16),
        ]

    if target_effective_batch is not None:
        eb = int(target_effective_batch)
        grid: list[AutotuneCandidate] = []
        for r in (512, 1024):
            if r > eb or eb % r != 0:
                continue
            for mb, ga in ((4, 2), (8, 1), (16, 1)):
                if eb % (mb * ga) != 0 or (eb // (mb * ga)) < 64:
                    continue
                grid.append(
                    AutotuneCandidate(
                        name = f"C{eb}_R{r}_MB{mb}_GA{ga}_S2_OMP{t_mid}",
                        collect_batch_size = eb,
                        rollout_batch_size = r,
                        mini_batches = mb,
                        omp_threads = t_mid,
                        rollout_streams = 2,
                        grad_accum_steps = ga,
                    )
                )
        if grid:
            return grid

    return [
        AutotuneCandidate("C512_R512_MB4_S2_OMP12", 512, 512, 4, t_mid, rollout_streams = 2),
        AutotuneCandidate("C512_R1024_MB4_S2_OMP12", 512, 1024, 4, t_mid, rollout_streams = 2),
        AutotuneCandidate("C1024_R1024_MB8_S2_OMP12", 1024, 1024, 8, t_mid, rollout_streams = 2),
        AutotuneCandidate("C1024_R1024_MB16_S2_OMP12", 1024, 1024, 16, t_mid, rollout_streams = 2),
        AutotuneCandidate("C2048_R1024_MB16_S2_OMP12", 2048, 1024, 16, t_mid, rollout_streams = 2),
        AutotuneCandidate("C2048_R2048_MB16_S2_OMP12", 2048, 2048, 16, t_mid, rollout_streams = 2),
        AutotuneCandidate("C2048_R2048_MB4_GA4_S2_OMP12", 2048, 2048, 4, t_mid, rollout_streams = 2, grad_accum_steps = 4),
    ]


def evaluate_candidate(
    cand: AutotuneCandidate,
    *,
    device: str,
    game_name: str,
    model_preset: str,
    warmup_iters: int,
    measure_iters: int,
    timeout_sec: int,
    cache_root: str | None,
) -> dict[str, Any]:
    """Run one candidate inside a clean subprocess and return structured benchmark metrics."""
    profiler_script = Path(__file__).resolve().parent / "tpu_profile_vrpo.py"
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = Path(tmpdir) / f"{cand.name}.json"
        cmd = [
            sys.executable,
            str(profiler_script),
            "--device", device,
            "--game-name", game_name,
            "--model-preset", model_preset,
            "--collect-batch-size", str(cand.collect_batch_size),
            "--rollout-batch-size", str(cand.rollout_batch_size),
            "--mini-batches", str(cand.mini_batches),
            "--grad-accum-steps", str(cand.grad_accum_steps),
            "--rollout-streams", str(cand.rollout_streams),
            "--policy-epochs", str(cand.policy_epochs),
            "--aux-phase-epochs", str(cand.aux_phase_epochs),
            "--amp-dtype", cand.amp_dtype,
            "--muon-cast-dtype", cand.muon_cast_dtype,
            "--matmul-precision", cand.matmul_precision,
            "--action-encoder-mode", "vocab",
            "--use-compile" if device != "cpu" else "--no-compile",
            "--warmup-iters", str(warmup_iters),
            "--measure-iters", str(measure_iters),
            "--out-json", str(out_json),
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(cand.omp_threads)
        env["WANDB_DISABLED"] = "true"
        if cache_root:
            env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = cache_root

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                capture_output = True,
                text = True,
                timeout = timeout_sec,
                env = env,
                check = False,
            )
            wall_sec = time.perf_counter() - t0
        except subprocess.TimeoutExpired:
            return {
                "candidate": asdict(cand),
                "status": "timeout",
                "wall_sec": float(timeout_sec),
                "games_per_sec": 0.0,
                "error": f"Exceeded timeout_sec={timeout_sec}",
            }

        if proc.returncode != 0 or not out_json.exists():
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-600:]
            status = "oom" if ("resource exhausted" in err_tail.lower() or "out of memory" in err_tail.lower() or "prepare compiled mode" in err_tail.lower()) else "failed"
            return {
                "candidate": asdict(cand),
                "status": status,
                "returncode": int(proc.returncode),
                "wall_sec": float(wall_sec),
                "games_per_sec": 0.0,
                "error": err_tail,
            }

        payload = json.loads(out_json.read_text(encoding = "utf-8"))
        steady = payload["steady_avg"]
        iters = payload["iterations"]
        finite = all(
            (abs(float(r.get("pg_loss", 0.0))) < 1e6 and abs(float(r.get("qv_lbd_loss", 0.0))) < 1e6)
            for r in iters
        )
        games_per_sec = float(steady["games_per_sec"]) if finite else 0.0
        # Effective training samples updated per second = collect_batch * (policy_epochs + aux_epochs) / iter_sec
        eff_sample_rate = float(
            cand.collect_batch_size * (cand.policy_epochs + cand.aux_phase_epochs) / max(float(steady["iter_total"]), 1e-9)
        ) if finite else 0.0
        return {
            "candidate": asdict(cand),
            "status": "ok" if finite else "nonfinite",
            "wall_sec": float(wall_sec),
            "steady_avg": steady,
            "games_per_sec": games_per_sec,
            "effective_traj_updates_per_sec": eff_sample_rate,
            "minibatch_size": cand.collect_batch_size // cand.mini_batches,
        }


def run_autotune(
    *,
    device: str,
    game_name: str,
    model_preset: str,
    candidates: list[AutotuneCandidate],
    warmup_iters: int,
    measure_iters: int,
    timeout_sec: int,
    cache_root: str | None,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates, start = 1):
        print(
            f"[Autotune {idx}/{len(candidates)}] {cand.name}: "
            f"C={cand.collect_batch_size} R={cand.rollout_batch_size} MB={cand.mini_batches} "
            f"GA={cand.grad_accum_steps} OMP={cand.omp_threads}...",
            flush = True,
        )
        rec = evaluate_candidate(
            cand,
            device = device,
            game_name = game_name,
            model_preset = model_preset,
            warmup_iters = warmup_iters,
            measure_iters = measure_iters,
            timeout_sec = timeout_sec,
            cache_root = cache_root,
        )
        results.append(rec)
        if rec["status"] == "ok":
            sa = rec["steady_avg"]
            print(
                f"  -> OK: {rec['games_per_sec']:.1f} games/s ({sa['iter_total']:.3f}s/iter; "
                f"collect={sa['collect_total']:.3f}s pol={sa['policy_update']:.3f}s crit={sa['critic_update']:.3f}s; "
                f"eff_updates={rec['effective_traj_updates_per_sec']:.1f}/s)",
                flush = True,
            )
        else:
            print(f"  -> {rec['status'].upper()}: {str(rec.get('error', ''))[:160]}", flush = True)

    feasible = [r for r in results if r["status"] == "ok"]
    feasible.sort(key = lambda r: r["games_per_sec"], reverse = True)
    best = feasible[0] if feasible else None
    recommended_train_args: list[str] = []
    if best is not None:
        c = best["candidate"]
        recommended_train_args = [
            "--algo-name", "vrpo",
            "--game-name", game_name,
            "--device", device,
            "--amp-dtype", str(c["amp_dtype"]),
            "--tpu-matmul-precision", str(c["matmul_precision"]),
            "--optimizer.muon-cast-dtype", str(c["muon_cast_dtype"]),
            "--action-encoder-mode", "vocab",
            "--use-compile" if device != "cpu" else "--no-use-compile",
            "--compile-train-step",
            "--rollout-batch-size", str(c["rollout_batch_size"]),
            "--collect-batch-size", str(c["collect_batch_size"]),
            "--mini-batches", str(c["mini_batches"]),
            "--grad-accum-steps", str(c["grad_accum_steps"]),
            "--tpu-rollout-streams", str(c["rollout_streams"]),
            "--ppo.agent-epoch", str(c["policy_epochs"]),
            "--vrpo.aux-epoch", str(c["aux_phase_epochs"]),
            "--vrpo.replay-buffer-device", "cpu",
            "--vrpo.replay-buffer-compact",
        ]
    return {
        "device": device,
        "game_name": game_name,
        "host_cpus": os.cpu_count(),
        "num_tested": len(results),
        "num_feasible": len(feasible),
        "best": best,
        "recommended_train_args": recommended_train_args,
        "ranking": [
            {
                "rank": i + 1,
                "name": r["candidate"]["name"],
                "games_per_sec": r["games_per_sec"],
                "iter_sec": r["steady_avg"]["iter_total"],
                "effective_traj_updates_per_sec": r["effective_traj_updates_per_sec"],
                "collect_batch_size": r["candidate"]["collect_batch_size"],
                "rollout_batch_size": r["candidate"]["rollout_batch_size"],
                "mini_batches": r["candidate"]["mini_batches"],
                "omp_threads": r["candidate"]["omp_threads"],
            }
            for i, r in enumerate(feasible)
        ],
        "all_results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description = "Automated TPU/CPU VRPO batch-size & parallelism autotuner.")
    parser.add_argument("--device", default = "tpu")
    parser.add_argument("--game-name", default = "doudizhu")
    parser.add_argument("--model-preset", default = "base", choices = ["base", "mxu-med", "mxu-large"])
    parser.add_argument("--target-effective-batch", type = int, default = None)
    parser.add_argument("--warmup-iters", type = int, default = 1)
    parser.add_argument("--measure-iters", type = int, default = 2)
    parser.add_argument("--timeout-sec", type = int, default = 240)
    parser.add_argument("--cache-root", type = str, default = "/content/tpu_compile_cache")
    parser.add_argument("--out-json", type = Path, required = True)
    args = parser.parse_args()

    candidates = default_candidates(
        target_effective_batch = args.target_effective_batch,
        model_preset = args.model_preset,
    )
    report = run_autotune(
        device = args.device,
        game_name = args.game_name,
        model_preset = args.model_preset,
        candidates = candidates,
        warmup_iters = args.warmup_iters,
        measure_iters = args.measure_iters,
        timeout_sec = args.timeout_sec,
        cache_root = args.cache_root if args.device == "tpu" else None,
    )
    args.out_json.parent.mkdir(parents = True, exist_ok = True)
    args.out_json.write_text(json.dumps(report, indent = 2) + "\n", encoding = "utf-8")
    print(f"\n[Autotune] Saved report to {args.out_json}")
    if report["best"] is not None:
        b = report["best"]
        print(f"[Autotune] Winner: {b['candidate']['name']} -> {b['games_per_sec']:.1f} games/s ({b['steady_avg']['iter_total']:.3f}s/iter)")


if __name__ == "__main__":
    main()
