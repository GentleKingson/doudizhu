#!/usr/bin/env python3
"""Remote standalone-subprocess runner for EXP011 Kagami search evaluations on Colab TPU v5e-1.

Executes ``scripts/eval_kagami_vs_marvel.py`` in an independent remote ``python3`` process on
session ``doudizhu-v5e1-search-exp011`` (guaranteeing clean ``libtpu.so`` release on exit),
reuses ``/content/tpu_compile_cache``, enforces a hard per-job timeout, and downloads the
resulting JSON to local staging.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shlex
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.tpu_orchestrator import REMOTE_REPO_DIR, remote_bash


DEFAULT_SESSION = "doudizhu-v5e1-search-exp011"
DEFAULT_REMOTE_EXP009 = "/content/doudizhu_runs/shared_ckpts/exp009_seg2_swa3.pt"
DEFAULT_REMOTE_BASE = "/content/doudizhu_runs/shared_ckpts/base_26411.pt"
DEFAULT_REMOTE_OUT_DIR = "/content/doudizhu_runs/search_v5e1_exp011_from_exp009_seg2/evals"


def run_remote_eval(
    *,
    session: str,
    tag: str,
    eval_args: list[str],
    local_output_json: Path,
    timeout_sec: int = 1800,
    remote_out_dir: str = DEFAULT_REMOTE_OUT_DIR,
) -> dict[str, Any]:
    remote_json = f"{remote_out_dir}/{tag}.json"
    remote_log = f"{remote_out_dir}/{tag}.log"
    args_str = " ".join(shlex.quote(a) for a in eval_args)

    # Launch standalone python3 subprocess on remote VM and poll until exit or timeout
    launch_cmd = f"""
    set -euo pipefail
    mkdir -p {shlex.quote(remote_out_dir)} /content/tpu_compile_cache
    cd {shlex.quote(REMOTE_REPO_DIR)}
    rm -f {shlex.quote(remote_json)} {shlex.quote(remote_log)} {shlex.quote(remote_out_dir)}/{shlex.quote(tag)}.rc
    nohup bash -c '
        export WANDB_DISABLED=true
        export PYTHONUNBUFFERED=1
        export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-16}}"
        export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
        PYTHONPATH={shlex.quote(REMOTE_REPO_DIR)} python3 -u {shlex.quote(REMOTE_REPO_DIR)}/scripts/eval_kagami_vs_marvel.py {args_str} --output-json {shlex.quote(remote_json)}
        rc=$?
        echo "$rc" > {shlex.quote(remote_out_dir)}/{shlex.quote(tag)}.rc
        exit $rc
    ' > {shlex.quote(remote_log)} 2>&1 < /dev/null &
    echo "EVAL_PID:$!"
    """
    proc = remote_bash(session, launch_cmd, timeout = 120)
    pid: int | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("EVAL_PID:"):
            pid = int(line.split(":", 1)[1].strip())
    if pid is None:
        raise RuntimeError(f"Failed to launch remote eval '{tag}':\n{proc.stdout}\n{proc.stderr}")
    print(f"[RemoteEval] Started '{tag}' (pid={pid}, timeout={timeout_sec}s)", flush = True)

    t0 = time.monotonic()
    last_log_lines = 0
    while True:
        elapsed = time.monotonic() - t0
        status = remote_bash(
            session,
            f"""
            if kill -0 {pid} 2>/dev/null; then
                echo "ALIVE=1"
            else
                echo "ALIVE=0"
            fi
            if [ -f {shlex.quote(remote_out_dir)}/{shlex.quote(tag)}.rc ]; then
                echo "RC=$(cat {shlex.quote(remote_out_dir)}/{shlex.quote(tag)}.rc)"
            fi
            wc -l < {shlex.quote(remote_log)} 2>/dev/null || echo 0
            tail -n 15 {shlex.quote(remote_log)} 2>/dev/null || true
            """,
            timeout = 90,
            check = False,
        )
        lines = status.stdout.splitlines()
        alive = any(l.strip() == "ALIVE=1" for l in lines)
        rc_val: int | None = None
        for l in lines:
            if l.startswith("RC="):
                try:
                    rc_val = int(l.split("=", 1)[1].strip())
                except ValueError:
                    pass

        if not alive:
            if rc_val is None:
                # One short grace read in case rc file flushed right after exit
                rc_probe = remote_bash(
                    session,
                    f"cat {shlex.quote(remote_out_dir)}/{shlex.quote(tag)}.rc 2>/dev/null || echo -1",
                    timeout = 30,
                    check = False,
                )
                try:
                    rc_val = int(rc_probe.stdout.strip().splitlines()[-1])
                except Exception:
                    rc_val = -1
            full_log = remote_bash(session, f"cat {shlex.quote(remote_log)} 2>/dev/null || true", timeout = 60, check = False)
            print(f"[RemoteEval] '{tag}' exited rc={rc_val} in {elapsed:.1f}s\n{full_log.stdout}", flush = True)
            if rc_val != 0:
                raise RuntimeError(f"Remote eval '{tag}' failed with rc={rc_val}.")
            break

        if elapsed > float(timeout_sec):
            remote_bash(
                session,
                f"pkill -TERM -P {pid} 2>/dev/null || true; kill -TERM {pid} 2>/dev/null || true; "
                f"sleep 2; pkill -KILL -P {pid} 2>/dev/null || true; kill -KILL {pid} 2>/dev/null || true",
                check = False,
                timeout = 30,
            )
            full_log = remote_bash(session, f"tail -n 40 {shlex.quote(remote_log)} 2>/dev/null || true", timeout = 60, check = False)
            raise TimeoutError(f"Remote eval '{tag}' timed out after {timeout_sec}s:\n{full_log.stdout}")

        if int(elapsed) // 30 != last_log_lines:
            last_log_lines = int(elapsed) // 30
            prog_lines = [l for l in lines if "[EvalPass]" in l or "[Kagami" in l]
            tail_hint = f" | {prog_lines[-1]}" if prog_lines else ""
            print(f"[RemoteEval] '{tag}' running ({elapsed:.0f}s / {timeout_sec}s){tail_hint}", flush = True)
        time.sleep(10)

    # Download JSON via base64 (exact, lossless)
    dl = remote_bash(
        session,
        f"base64 -w 0 {shlex.quote(remote_json)}",
        timeout = 120,
    )
    raw_bytes = base64.b64decode(dl.stdout.strip())
    data = json.loads(raw_bytes.decode("utf-8"))
    if data.get("matmul_precision") != "high":
        raise RuntimeError(f"Precision audit failed for '{tag}': matmul_precision={data.get('matmul_precision')!r}")

    local_output_json.parent.mkdir(parents = True, exist_ok = True)
    local_output_json.write_bytes(raw_bytes)
    print(f"[RemoteEval] Saved {local_output_json} ({len(raw_bytes):,} B)", flush = True)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description = "Run a standalone EXP011 Kagami eval on Colab TPU v5e-1.")
    parser.add_argument("-s", "--session", type = str, default = DEFAULT_SESSION)
    parser.add_argument("--tag", type = str, required = True)
    parser.add_argument("--output-json", type = Path, required = True)
    parser.add_argument("--timeout-sec", type = int, default = 1800)
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    run_remote_eval(
        session = args.session,
        tag = args.tag,
        eval_args = extra,
        local_output_json = args.output_json,
        timeout_sec = args.timeout_sec,
    )


if __name__ == "__main__":
    main()
