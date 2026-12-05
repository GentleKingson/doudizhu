#!/usr/bin/env python3
"""Automated Colab TPU v6e-1 provisioning, code sync, training, Drive persistence, and recovery.

Hot path runs on Colab VM local storage (`/content/doudizhu_runs/<exp_id>`).
Checkpoints, configs, metrics, logs, and evals are periodically pulled and uploaded
to Google Drive's versioned `doudizhu/<exp_id>/` folder via the Antigravity `gdrive` CLI
with cryptographic size + MD5/SHA-256 verification.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile
import time
from typing import Any

from marvel.runtime.checkpoints import CheckpointManager, CheckpointStore
from marvel.runtime.monitor import (
    DEFAULT_MONITOR_DIR,
    build_monitor_site,
    update_experiment_snapshot,
)
from marvel.runtime.persistence import (
    DriveExperimentLayout,
    GDriveExperimentStore,
    compute_file_hashes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_BIN = os.environ.get("COLAB_BIN", str(Path.home() / ".local" / "bin" / "colab"))
REMOTE_REPO_DIR = "/content/doudizhu"
REMOTE_RUNS_ROOT = "/content/doudizhu_runs"


def _colab_env(request_timeout: int = 300, retries: int = 4, backoff: int = 15) -> dict[str, str]:
    env = os.environ.copy()
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(request_timeout)
    env["COLAB_CLI_ASSIGN_RETRIES"] = str(retries)
    env["COLAB_CLI_RETRY_BACKOFF"] = str(backoff)
    return env


def run_colab(
    args: list[str],
    *,
    check: bool = True,
    capture: bool = True,
    timeout: int | None = None,
    request_timeout: int = 300,
    retries: int = 4,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [COLAB_BIN, *args]
    return subprocess.run(
        cmd,
        input = stdin_text,
        capture_output = capture,
        text = True,
        check = check,
        timeout = timeout,
        env = _colab_env(request_timeout = request_timeout, retries = retries),
    )


def session_is_alive(session: str) -> bool:
    proc = run_colab(["status", "-s", session], check = False, retries = 0, request_timeout = 30)
    if proc.returncode != 0:
        return False
    out = (proc.stdout + proc.stderr).upper()
    return "IDLE" in out or "BUSY" in out


def ensure_tpu_session(
    session: str,
    *,
    tpu_type: str = "v5e1",
    max_outer_attempts: int = 6,
    outer_sleep_sec: int = 30,
) -> str:
    """Ensure Colab TPU session *session* is provisioned and alive, retrying transient 502/503s."""
    if session_is_alive(session):
        print(f"[Colab] Reusing active TPU session '{session}'.")
        return session

    last_err = ""
    for attempt in range(1, max_outer_attempts + 1):
        print(f"[Colab] Provisioning TPU {tpu_type} session '{session}' (attempt {attempt}/{max_outer_attempts})...")
        proc = run_colab(
            ["new", "-s", session, "--tpu", tpu_type],
            check = False,
            request_timeout = 300,
            retries = 3,
        )
        if proc.returncode == 0 and session_is_alive(session):
            st = run_colab(["status", "-s", session], check = False)
            print(st.stdout.strip())
            return session
        last_err = (proc.stdout + "\n" + proc.stderr).strip()
        print(f"[Colab] Provision attempt {attempt} failed: {last_err[-400:]}")
        if attempt < max_outer_attempts:
            time.sleep(outer_sleep_sec)
    raise RuntimeError(f"Failed to provision Colab TPU {tpu_type} session '{session}': {last_err[-800:]}")


def remote_exec_py(session: str, code: str, *, check: bool = True, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    last_timeout: subprocess.TimeoutExpired | None = None
    proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(3):
        try:
            proc = run_colab(
                ["exec", "-s", session, "--timeout", str(max(60, timeout))],
                stdin_text = code,
                check = False,
                timeout = timeout + 30,
            )
            last_timeout = None
            break
        except subprocess.TimeoutExpired as exc:
            last_timeout = exc
            if attempt < 2:
                print(f"[Colab] Transient exec timeout on '{session}' (attempt {attempt + 1}/3); retrying...", flush = True)
                time.sleep(5)
    if last_timeout is not None or proc is None:
        assert last_timeout is not None
        raise last_timeout
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Remote python exec failed on '{session}' (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def find_running_train_pid(session: str, remote_run_dir: str) -> int | None:
    """Return the PID of an already-running training process for *remote_run_dir*, if any."""
    try:
        proc = remote_exec_py(
            session,
            f"""
import subprocess
from pathlib import Path
run_dir = {remote_run_dir!r}
ec = Path(run_dir) / "exit_code.txt"
if ec.exists():
    print("EXISTING_PID:NONE")
else:
    out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=False).stdout
    found = None
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_s, cmd = parts
        if f"--logging-dir {{run_dir}}" in cmd and "python" in cmd and "bash -c" not in cmd:
            found = int(pid_s)
            break
    print(f"EXISTING_PID:{{found if found is not None else 'NONE'}}")
""",
            check = False,
            timeout = 60,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("EXISTING_PID:"):
            raw = line.split(":", 1)[1].strip()
            if raw.isdigit():
                return int(raw)
    return None


def remote_bash(session: str, script: str, *, check: bool = True, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    py_wrapper = (
        "import subprocess, sys\n"
        f"_script = {script!r}\n"
        "_p = subprocess.Popen(['bash', '-euo', 'pipefail', '-c', _script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "assert _p.stdout is not None\n"
        "for _line in _p.stdout:\n"
        "    sys.stdout.write(_line)\n"
        "    sys.stdout.flush()\n"
        "_rc = _p.wait()\n"
        "if _rc != 0:\n"
        "    sys.exit(_rc)\n"
    )
    return remote_exec_py(session, py_wrapper, check = check, timeout = timeout)


def pack_repo_tarball(out_path: Path) -> Path:
    """Bundle clean project sources into a compact tarball (excluding .git, .venv, build, runs)."""
    exclude_top = {
        ".git",
        ".venv",
        ".cache",
        "build",
        "dist",
        "runs",
        "logs",
        "wandb",
        "external",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
    exclude_exts = {".so", ".o", ".a", ".pyc", ".pyo", ".pt", ".pth", ".pkl"}

    with tarfile.open(out_path, "w:gz") as tar:
        for root, dirs, files in os.walk(REPO_ROOT):
            rel_root = Path(root).relative_to(REPO_ROOT)
            if rel_root == Path("."):
                dirs[:] = [d for d in dirs if d not in exclude_top and not d.endswith(".egg-info")]
            else:
                dirs[:] = [d for d in dirs if d != "__pycache__" and not d.endswith(".egg-info")]
            for fname in files:
                fpath = Path(root) / fname
                if fpath.suffix in exclude_exts:
                    continue
                arcname = str(fpath.relative_to(REPO_ROOT))
                tar.add(fpath, arcname = arcname)
    return out_path


def sync_code_to_colab(session: str) -> None:
    """Upload and extract repository sources to /content/doudizhu on the Colab VM."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / "doudizhu_src.tar.gz"
        pack_repo_tarball(tar_path)
        size_kb = tar_path.stat().st_size / 1024.0
        print(f"[Sync] Uploading repository archive ({size_kb:.1f} KB) to '{session}'...")
        run_colab(["upload", "-s", session, str(tar_path), "/content/doudizhu_src.tar.gz"], check = True)
    remote_bash(
        session,
        f"""
        mkdir -p {REMOTE_REPO_DIR}
        tar -xzf /content/doudizhu_src.tar.gz -C {REMOTE_REPO_DIR}
        rm -f /content/doudizhu_src.tar.gz
        ls -la {REMOTE_REPO_DIR}
        """,
    )


def setup_remote_tpu_env(session: str, *, force: bool = False) -> None:
    """Install native TorchTPU (`torch_tpu`), deps, and build `nanopokerlib` on the Colab TPU VM."""
    if not force:
        probe = remote_bash(
            session,
            f"""
            cd {REMOTE_REPO_DIR} && python3 - <<'PY'
import torch, torch_tpu, nanopokerlib, marvel, tyro, tqdm
from marvel.device import is_tpu_available, tpu_device_count
assert is_tpu_available(), "TPU unavailable"
assert hasattr(nanopokerlib.doudizhu.EnvBatch, "step_packed"), "nanopokerlib needs rebuild for step_packed"
assert hasattr(nanopokerlib.doudizhu, "parse_history_strs"), "nanopokerlib needs rebuild for parse_history_strs"
assert hasattr(nanopokerlib.doudizhu, "solve_endgame_histories"), "nanopokerlib needs rebuild for solve_endgame_histories"
# Verify canonical trio+kicker determinize_history_str fix is compiled into nanopokerlib
_g = nanopokerlib.doudizhu_tiny
_b = "|".join([f"P1+{{c}}" for c in "QQQAR"] + [f"P2+{{c}}" for c in "QKA2B"])
_h = _g.determinize_history_str("L+KAA22|L+KK2|L-222K", _b)
assert "L-222K" in _h and "L-K222" not in _h, f"nanopokerlib needs rebuild for canonical determinize_history_str fix: {{_h!r}}"
print(f"ENV_READY torch={{torch.__version__}} torch_tpu={{getattr(torch_tpu, '__version__', 'installed')}} count={{tpu_device_count()}}")
PY
            """,
            check = False,
            timeout = 120,
        )
        if probe.returncode == 0 and "ENV_READY" in probe.stdout:
            for line in probe.stdout.splitlines():
                if "ENV_READY" in line:
                    print(f"[Setup] {line} (skipping reinstall)")
            return

    print(f"[Setup] Configuring TorchTPU environment and building nanopokerlib on '{session}'...")
    proc = remote_bash(
        session,
        f"""
        set -euo pipefail
        echo "=== Host Info ==="
        uname -a
        nproc
        free -h
        df -h /content
        python3 --version
        which uv || pip install -q uv
        python3 - <<'PY'
import importlib.util
for mod in ("torch", "torch_tpu", "torch_xla"):
    print(f"preinstalled {{mod}}:", importlib.util.find_spec(mod) is not None)
PY
        if ! python3 -c "import torch_tpu" 2>/dev/null; then
            echo "[Setup] Installing torch_tpu..."
            uv pip install --system torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
        fi
        uv pip install --system --upgrade pip setuptools wheel cmake ninja pybind11 pytest tyro tqdm numpy
        cd {REMOTE_REPO_DIR}
        uv pip install --system --no-deps -e .
        python3 -m pip install --no-build-isolation -e nanopokerlib
        python3 - <<'PY'
import torch
import torch_tpu
import nanopokerlib as npl
from marvel.device import is_tpu_available, tpu_device_count, resolve_device
print("torch:", torch.__version__)
print("torch_tpu:", getattr(torch_tpu, "__version__", "installed"))
print("is_tpu_available:", is_tpu_available(), "count:", tpu_device_count())
dev = resolve_device("tpu")
x = torch.randn((4, 4), device=dev)
y = (x @ x.T).cpu()
print("TPU smoke matmul OK:", y.shape, float(y.sum().item()))
print("nanopokerlib.doudizhu:", npl.doudizhu.GAME_IDENTIFIER, "T=", npl.doudizhu.MAX_GAME_HORIZON)
PY
        """,
        timeout = 1800,
    )
    print(proc.stdout)


CHUNK_BYTES = 12 * 1024 * 1024  # 12 MiB chunks avoid Jupyter /api/contents 500 limits on large checkpoints.


def colab_upload_file(session: str, local_path: Path, remote_path: str) -> None:
    """Upload *local_path* to *remote_path*, chunking transparently for files > 12 MiB."""
    src = Path(local_path).resolve()
    size = src.stat().st_size
    if size <= CHUNK_BYTES:
        run_colab(["upload", "-s", session, str(src), remote_path], check = True)
        return
    remote_dir = str(Path(remote_path).parent)
    part_dir = f"/tmp/colab_up_{int(time.time() * 1000)}_{os.getpid()}"
    remote_bash(session, f"mkdir -p {shlex.quote(remote_dir)} {shlex.quote(part_dir)}", timeout = 90)
    part_names: list[str] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        with src.open("rb") as f:
            idx = 0
            while True:
                chunk = f.read(CHUNK_BYTES)
                if not chunk:
                    break
                pname = f"part_{idx:04d}.bin"
                pfile = Path(tmpdir) / pname
                pfile.write_bytes(chunk)
                run_colab(["upload", "-s", session, str(pfile), f"{part_dir}/{pname}"], check = True, timeout = 180)
                part_names.append(pname)
                idx += 1
    reassemble_code = f"""
from pathlib import Path
pdir = Path({part_dir!r})
dst = Path({remote_path!r})
if not dst.exists() or dst.stat().st_size != {size}:
    tmp = dst.with_suffix(dst.suffix + ".reassemble")
    with tmp.open("wb") as out:
        for name in {part_names!r}:
            out.write((pdir / name).read_bytes())
    tmp.replace(dst)
for name in {part_names!r}:
    (pdir / name).unlink(missing_ok=True)
if pdir.exists():
    try:
        pdir.rmdir()
    except OSError:
        pass
print("REASSEMBLED_OK:" + str(dst.stat().st_size))
"""
    for attempt in range(3):
        try:
            remote_exec_py(session, reassemble_code, timeout = 90)
            return
        except (subprocess.TimeoutExpired, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(3)


def colab_download_file(session: str, remote_path: str, local_path: Path) -> None:
    """Download *remote_path* to *local_path*, chunking transparently for files > 12 MiB."""
    dst = Path(local_path).resolve()
    dst.parent.mkdir(parents = True, exist_ok = True)
    probe = remote_exec_py(
        session,
        f"""
import os
p = {remote_path!r}
print("REMOTE_SIZE:" + str(os.path.getsize(p)))
""",
        timeout = 90,
    )
    rsize = 0
    for line in probe.stdout.splitlines():
        if line.startswith("REMOTE_SIZE:"):
            rsize = int(line.split(":", 1)[1].strip())
    if rsize <= CHUNK_BYTES:
        run_colab(["download", "-s", session, remote_path, str(dst)], check = True, timeout = 180)
        return
    part_dir = f"/tmp/colab_dl_{int(time.time() * 1000)}_{os.getpid()}"
    split_proc = remote_exec_py(
        session,
        f"""
import json
from pathlib import Path
src = Path({remote_path!r})
pdir = Path({part_dir!r})
pdir.mkdir(parents=True, exist_ok=True)
names = []
with src.open("rb") as f:
    idx = 0
    while True:
        chunk = f.read({CHUNK_BYTES})
        if not chunk:
            break
        name = f"part_{{idx:04d}}.bin"
        (pdir / name).write_bytes(chunk)
        names.append(name)
        idx += 1
print("PART_NAMES:" + json.dumps(names))
""",
        timeout = 90,
    )
    part_names: list[str] = []
    for line in split_proc.stdout.splitlines():
        if line.startswith("PART_NAMES:"):
            part_names = json.loads(line[len("PART_NAMES:") :])
    tmp_dst = dst.with_suffix(dst.suffix + ".dl")
    try:
        with tempfile.TemporaryDirectory() as tmpdir, tmp_dst.open("wb") as out:
            for name in part_names:
                pfile = Path(tmpdir) / name
                run_colab(["download", "-s", session, f"{part_dir}/{name}", str(pfile)], check = True, timeout = 180)
                out.write(pfile.read_bytes())
        tmp_dst.replace(dst)
    finally:
        try:
            remote_bash(session, f"rm -rf {shlex.quote(part_dir)}", check = False, timeout = 60)
        except subprocess.TimeoutExpired:
            pass


def _parse_flag_float(args: list[str], flag: str) -> float | None:
    """Return the last float value passed for ``--flag <val>`` or ``--flag=<val>``."""
    val: float | None = None
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == flag and i + 1 < len(args):
            val = float(args[i + 1])
            i += 2
            continue
        if tok.startswith(f"{flag}="):
            val = float(tok.split("=", 1)[1])
        i += 1
    return val


def _parse_flag_int(args: list[str], flag: str) -> int | None:
    raw = _parse_flag_float(args, flag)
    return int(raw) if raw is not None else None


def _strip_cli_flags(
    args: list[str],
    flags: set[str],
    *,
    multi_value_flags: set[str] | None = None,
) -> list[str]:
    """Remove all occurrences of ``--flag <val>`` and ``--flag=<val>`` from *args*.

    For flags listed in *multi_value_flags*, removes all subsequent non-flag values
    until the next ``--`` flag token.
    """
    multi = multi_value_flags or set()
    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in flags:
            i += 1
            if tok in multi:
                while i < len(args) and not args[i].startswith("--"):
                    i += 1
            elif i < len(args):
                i += 1
            continue
        if any(tok.startswith(f"{f}=") for f in flags):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def parse_opponent_checkpoint_specs(raw: str | None) -> list[str]:
    """Parse a single or comma-separated `--opponent-checkpoint` spec into ordered anchor specs."""
    if not raw:
        return []
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def stage_opponent_checkpoints(
    *,
    session: str,
    opponent_checkpoint: str | None,
    remote_run_dir: str,
    local_stage_dir: Path,
    drive_store: GDriveExperimentStore,
) -> list[str]:
    """Upload and SHA-256 verify one or more comma-separated opponent anchor checkpoints."""
    specs = parse_opponent_checkpoint_specs(opponent_checkpoint)
    remote_paths: list[str] = []
    for idx, spec in enumerate(specs):
        remote_path = f"{remote_run_dir}/inputs/opponent_anchor_{idx}.pt"
        uploaded = _ensure_remote_input_file(
            session = session,
            local_or_gdrive = spec,
            remote_path = remote_path,
            local_stage_dir = local_stage_dir,
            drive_store = drive_store,
        )
        remote_paths.append(uploaded)
    return remote_paths


def resolve_effective_budget_and_retention(
    train_args: list[str],
    *,
    max_train_hours: float = 0.0,
    max_train_minutes: float = 0.0,
    max_checkpoints_to_keep: int = 0,
    drive_max_checkpoints: int = -1,
) -> tuple[float, int, int, list[str]]:
    """Resolve unified time budget (seconds) and local/Drive checkpoint retention from CLI + train_args.

    Returns ``(total_budget_sec, local_keep, drive_keep, cleaned_train_args)``.
    """
    if float(max_train_hours) < 0.0 or float(max_train_minutes) < 0.0:
        raise ValueError("max_train_hours and max_train_minutes must be non-negative.")
    if int(max_checkpoints_to_keep) < 0:
        raise ValueError("max_checkpoints_to_keep must be non-negative.")

    arg_hours = _parse_flag_float(train_args, "--max-train-hours")
    arg_minutes = _parse_flag_float(train_args, "--max-train-minutes")
    arg_keep = _parse_flag_int(train_args, "--max-checkpoints-to-keep")

    eff_hours = float(max_train_hours) if float(max_train_hours) > 0.0 else float(arg_hours or 0.0)
    eff_minutes = float(max_train_minutes) if float(max_train_minutes) > 0.0 else float(arg_minutes or 0.0)
    if eff_hours < 0.0 or eff_minutes < 0.0:
        raise ValueError("Resolved time budget must be non-negative.")
    total_budget_sec = eff_hours * 3600.0 + eff_minutes * 60.0

    local_keep = int(max_checkpoints_to_keep) if int(max_checkpoints_to_keep) > 0 else int(arg_keep or 0)
    if local_keep < 0:
        raise ValueError("Resolved max_checkpoints_to_keep must be non-negative.")
    drive_keep = local_keep if int(drive_max_checkpoints) < 0 else int(drive_max_checkpoints)

    cleaned = _strip_cli_flags(
        train_args,
        {"--max-train-hours", "--max-train-minutes", "--max-checkpoints-to-keep"},
    )
    if local_keep > 0:
        cleaned = cleaned + ["--max-checkpoints-to-keep", str(local_keep)]
    return total_budget_sec, local_keep, drive_keep, cleaned


def pull_and_sync_experiment_to_drive(
    *,
    session: str,
    remote_run_dir: str,
    local_stage_dir: Path,
    drive_store: GDriveExperimentStore,
    layout: DriveExperimentLayout,
    manifest: dict[str, Any],
    local_max_checkpoints: int = 0,
    drive_max_checkpoints: int = 0,
) -> dict[str, Any]:
    """Pull new checkpoints/logs/configs from Colab hot path, upload verified copies, and apply retention."""
    local_stage_dir.mkdir(parents = True, exist_ok = True)
    (local_stage_dir / "checkpoints").mkdir(exist_ok = True)
    (local_stage_dir / "logs").mkdir(exist_ok = True)
    (local_stage_dir / "evals").mkdir(exist_ok = True)

    # Discover remote files
    probe = remote_exec_py(
        session,
        f"""
import json, os
from pathlib import Path
root = Path({remote_run_dir!r})
res = {{"checkpoints": [], "logs": [], "evals": [], "root": []}}
if root.exists():
    for sub in ("checkpoints", "logs", "evals"):
        d = root / sub
        if d.exists():
            res[sub] = sorted(p.name for p in d.iterdir() if p.is_file() and not p.name.endswith(".tmp"))
    res["root"] = sorted(p.name for p in root.iterdir() if p.is_file() and not p.name.endswith(".tmp"))
print("MANIFEST_PROBE:" + json.dumps(res))
""",
        timeout = 120,
    )
    remote_files: dict[str, list[str]] = {"checkpoints": [], "logs": [], "evals": [], "root": []}
    for line in probe.stdout.splitlines():
        if line.startswith("MANIFEST_PROBE:"):
            remote_files = json.loads(line[len("MANIFEST_PROBE:") :])
            break

    uploaded_ckpts: dict[str, Any] = manifest.setdefault("checkpoints", {})
    pruned_ckpts: dict[str, Any] = manifest.setdefault("pruned_checkpoints", {})
    uploaded_logs: dict[str, Any] = manifest.setdefault("logs", {})
    uploaded_evals: dict[str, Any] = manifest.setdefault("evals", {})
    changed = False

    def _upload_if_changed(local_dst: Path, prev_rec: dict[str, Any] | None, *, parent_id: str) -> tuple[dict[str, Any], bool]:
        cur_hash = compute_file_hashes(local_dst)["sha256"]
        if prev_rec is not None and prev_rec.get("sha256") == cur_hash:
            return prev_rec, False
        rec = drive_store.upload_file_verified(
            local_dst,
            parent_id = parent_id,
            allow_update_existing = True,
        )
        return rec, True

    # 1. Immutable checkpoints (*.pt) — sort by iteration ascending; if Drive retention is active,
    # skip older checkpoints that would immediately be pruned anyway.
    pending_pt: list[tuple[int, str]] = []
    other_ckpt_files: list[str] = []
    for fname in remote_files["checkpoints"]:
        if fname.endswith(".pt"):
            if fname in uploaded_ckpts or fname in pruned_ckpts:
                continue
            step = CheckpointStore._parse_checkpoint_iteration_from_name(fname)
            pending_pt.append((step if step is not None else -1, fname))
        else:
            other_ckpt_files.append(fname)

    pending_pt.sort(key = lambda item: item[0])
    if int(drive_max_checkpoints) > 0 and len(pending_pt) > int(drive_max_checkpoints):
        skipped = pending_pt[: -int(drive_max_checkpoints)]
        for _, skipped_name in skipped:
            pruned_ckpts[skipped_name] = {"name": skipped_name, "action": "skipped_by_retention"}
            changed = True
        pending_pt = pending_pt[-int(drive_max_checkpoints) :]

    for idx, (_, fname) in enumerate(pending_pt):
        local_dst = local_stage_dir / "checkpoints" / fname
        try:
            colab_download_file(session, f"{remote_run_dir}/checkpoints/{fname}", local_dst)
        except (RuntimeError, FileNotFoundError) as exc:
            # If a newer checkpoint already exists, this older file may have been pruned on VM concurrently.
            if idx + 1 < len(pending_pt):
                print(f"[Drive] Skipping vanished older checkpoint {fname} during sync ({exc}).")
                pruned_ckpts[fname] = {"name": fname, "action": "vanished_on_remote_pruned"}
                changed = True
                continue
            raise
        rec = drive_store.upload_file_verified(
            local_dst,
            parent_id = layout.checkpoints_folder_id,
            allow_update_existing = False,
        )
        uploaded_ckpts[fname] = rec
        changed = True
        print(f"[Drive] Verified checkpoint upload: {fname} (id={rec['file_id']}, sha256={rec['sha256'][:12]}...)")

    for fname in other_ckpt_files:
        if fname == "latest_checkpoint.json":
            local_dst = local_stage_dir / "checkpoints" / fname
            colab_download_file(session, f"{remote_run_dir}/checkpoints/{fname}", local_dst)
            key = f"checkpoints/{fname}"
            rec, did_up = _upload_if_changed(local_dst, uploaded_logs.get(key), parent_id = layout.checkpoints_folder_id)
            uploaded_logs[key] = rec
            changed = changed or did_up

    # Enforce retention on local staging directory and Google Drive folder
    if int(local_max_checkpoints) > 0:
        local_pruned = CheckpointManager.prune_old_checkpoints(
            local_stage_dir / "checkpoints",
            max_to_keep = int(local_max_checkpoints),
        )
        if local_pruned:
            print(f"[Stage] Pruned {len(local_pruned)} old staged checkpoint(s): {', '.join(p.name for p in local_pruned)}")

    if int(drive_max_checkpoints) > 0:
        drive_pruned = drive_store.prune_experiment_checkpoints(
            manifest,
            max_to_keep = int(drive_max_checkpoints),
            checkpoints_folder_id = layout.checkpoints_folder_id,
        )
        if drive_pruned:
            changed = True
            print(
                f"[Drive] Pruned {len(drive_pruned)} old Drive checkpoint(s) "
                f"(keep={drive_max_checkpoints}): {', '.join(drive_pruned)}"
            )

    # 2. Root logs/configs (metrics.csv, config.json, train.log, etc.)
    for fname in remote_files["root"]:
        if fname == "exit_code.txt":
            continue
        local_dst = local_stage_dir / "logs" / fname
        colab_download_file(session, f"{remote_run_dir}/{fname}", local_dst)
        rec, did_up = _upload_if_changed(local_dst, uploaded_logs.get(fname), parent_id = layout.logs_folder_id)
        uploaded_logs[fname] = rec
        changed = changed or did_up

    # 3. Eval results
    for fname in remote_files["evals"]:
        local_dst = local_stage_dir / "evals" / fname
        colab_download_file(session, f"{remote_run_dir}/evals/{fname}", local_dst)
        rec, did_up = _upload_if_changed(local_dst, uploaded_evals.get(fname), parent_id = layout.evals_folder_id)
        uploaded_evals[fname] = rec
        changed = changed or did_up

    if changed or not manifest.get("experiment_folder_id"):
        manifest["experiment_id"] = layout.experiment_id
        manifest["experiment_folder_id"] = layout.experiment_folder_id
        manifest["checkpoints_folder_id"] = layout.checkpoints_folder_id
        manifest["updated_at_unix"] = time.time()
        manifest_path = local_stage_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent = 2) + "\n", encoding = "utf-8")
        drive_store.upload_file_verified(
            manifest_path,
            parent_id = layout.experiment_folder_id,
            allow_update_existing = True,
        )
    return manifest


def load_drive_manifest(
    *,
    local_stage_dir: Path,
    drive_store: GDriveExperimentStore,
    layout: DriveExperimentLayout,
) -> dict[str, Any]:
    """Load existing ``manifest.json`` from Google Drive if present."""
    manifest_item = next(
        (i for i in drive_store.list_folder(layout.experiment_folder_id) if i.get("name") == "manifest.json"),
        None,
    )
    if manifest_item is None:
        return {}
    local_manifest = local_stage_dir / "manifest_restored.json"
    drive_store.download_file_verified(str(manifest_item["id"]), out_path = local_manifest)
    return json.loads(local_manifest.read_text(encoding = "utf-8"))


def restore_latest_checkpoint_from_drive(
    *,
    session: str,
    remote_run_dir: str,
    local_stage_dir: Path,
    drive_store: GDriveExperimentStore,
    layout: DriveExperimentLayout,
) -> tuple[str, int] | None:
    """Download the latest verified checkpoint from Drive and push it to the remote VM hot path."""
    manifest_item = next(
        (i for i in drive_store.list_folder(layout.experiment_folder_id) if i.get("name") == "manifest.json"),
        None,
    )
    if manifest_item is None:
        return None

    local_manifest = local_stage_dir / "manifest_restored.json"
    drive_store.download_file_verified(str(manifest_item["id"]), out_path = local_manifest)
    manifest = json.loads(local_manifest.read_text(encoding = "utf-8"))
    ckpts: dict[str, dict[str, Any]] = manifest.get("checkpoints", {})
    if not ckpts:
        return None

    best_name = None
    best_iter = -1
    for name in ckpts:
        if name.startswith("ckpt_") and name.endswith(".pt"):
            try:
                it = int(name[len("ckpt_") : -len(".pt")])
            except ValueError:
                continue
            if it > best_iter:
                best_iter = it
                best_name = name
    if best_name is None:
        return None

    meta = ckpts[best_name]
    local_ckpt = local_stage_dir / "restored" / best_name
    dl = drive_store.download_file_verified(
        str(meta["file_id"]),
        out_path = local_ckpt,
        expected_sha256 = meta.get("sha256"),
        expected_size = meta.get("size_bytes"),
    )
    print(
        f"[Recovery] Downloaded & SHA-256 verified {best_name} from Drive "
        f"(sha256={dl['sha256'][:12]}..., size={dl['size_bytes']} B)."
    )

    remote_ckpt_dir = f"{remote_run_dir}/checkpoints"
    remote_ckpt_path = f"{remote_ckpt_dir}/{best_name}"
    remote_bash(session, f"mkdir -p {shlex.quote(remote_ckpt_dir)}")
    colab_upload_file(session, local_ckpt, remote_ckpt_path)

    # Verify remote hash matches Drive hash!
    check_proc = remote_exec_py(
        session,
        f"""
import hashlib
h = hashlib.sha256()
with open({remote_ckpt_path!r}, 'rb') as f:
    for chunk in iter(lambda: f.read(4*1024*1024), b''):
        h.update(chunk)
print("REMOTE_SHA256:" + h.hexdigest())
""",
    )
    remote_sha = ""
    for line in check_proc.stdout.splitlines():
        if line.startswith("REMOTE_SHA256:"):
            remote_sha = line[len("REMOTE_SHA256:") :].strip()
    if remote_sha.lower() != dl["sha256"].lower():
        raise RuntimeError(
            f"Remote upload SHA-256 mismatch for {best_name}: expected {dl['sha256']} got {remote_sha}"
        )
    print(f"[Recovery] Uploaded & verified {remote_ckpt_path} on session '{session}'.")

    # Also restore metrics.csv from Drive so cross-session metric history remains continuous.
    metrics_meta = manifest.get("logs", {}).get("metrics.csv")
    if isinstance(metrics_meta, dict) and metrics_meta.get("file_id"):
        try:
            local_metrics = local_stage_dir / "restored" / "metrics.csv"
            drive_store.download_file_verified(
                str(metrics_meta["file_id"]),
                out_path = local_metrics,
                expected_sha256 = metrics_meta.get("sha256"),
                expected_size = metrics_meta.get("size_bytes"),
            )
            colab_upload_file(session, local_metrics, f"{remote_run_dir}/metrics.csv")
            print(f"[Recovery] Restored continuous metrics.csv ({local_metrics.stat().st_size} B) on '{session}'.")
        except Exception as exc:
            print(f"[Recovery] Warning: could not restore metrics.csv ({exc}); continuing with checkpoint only.")

    return remote_ckpt_path, best_iter


_TQDM_STEP_SEC_RE = re.compile(r",\s*([0-9]+(?:\.[0-9]+)?)\s*s/(?:step|it)\]")


def apply_incremental_metrics_chunk(local_csv: Path, *, chunk: bytes, reset: bool) -> int:
    """Apply an incremental remote ``metrics.csv`` byte chunk onto *local_csv* cleanly."""
    local_csv.parent.mkdir(parents = True, exist_ok = True)
    if reset:
        local_csv.write_bytes(chunk)
    elif chunk:
        mode = "ab" if local_csv.exists() else "wb"
        with local_csv.open(mode) as fh:
            fh.write(chunk)
    return local_csv.stat().st_size if local_csv.exists() else 0


def _extract_iter_sec_from_tail(log_lines: list[str]) -> float | None:
    vals: list[float] = []
    for line in log_lines:
        for match in _TQDM_STEP_SEC_RE.findall(line):
            try:
                vals.append(float(match))
            except ValueError:
                continue
    if not vals:
        return None
    steady = vals[1:] if len(vals) > 2 else vals
    steady.sort()
    return steady[len(steady) // 2]


def _seed_init_checkpoint_into_drive(
    *,
    init_checkpoint: str,
    local_stage_dir: Path,
    drive_store: GDriveExperimentStore,
    layout: DriveExperimentLayout,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Seed an initial local `.pt` (or `gdrive:<file_id>`) checkpoint into an empty experiment manifest."""
    if manifest.get("checkpoints"):
        print(
            f"[InitCkpt] Experiment '{layout.experiment_id}' already has "
            f"{len(manifest['checkpoints'])} checkpoint(s); skipping --init-checkpoint seed."
        )
        return manifest

    seed_dir = local_stage_dir / "init_seed"
    seed_dir.mkdir(parents = True, exist_ok = True)
    spec = str(init_checkpoint).strip()
    if spec.startswith("gdrive:"):
        rest = spec[len("gdrive:") :]
        if ":" in rest:
            file_id, explicit_name = rest.split(":", 1)
        else:
            file_id, explicit_name = rest, ""
        info = drive_store.info(file_id.strip())
        fname = explicit_name.strip() or str(info.get("name") or "ckpt_1.pt")
        local_src = seed_dir / fname
        drive_store.download_file_verified(file_id.strip(), out_path = local_src)
    else:
        local_src = Path(spec).expanduser().resolve()
        if not local_src.is_file():
            raise FileNotFoundError(f"--init-checkpoint file not found: {local_src}")
        fname = local_src.name

    step = CheckpointStore._parse_checkpoint_iteration_from_name(fname)
    if step is None:
        import torch
        meta_ckpt = torch.load(str(local_src), map_location = torch.device("cpu"))
        inferred_iter = int(meta_ckpt.get("iteration", 0) or 0) if isinstance(meta_ckpt, dict) else 0
        if inferred_iter <= 0:
            raise ValueError(
                f"--init-checkpoint '{fname}' must follow 'ckpt_<N>.pt' or contain positive 'iteration' metadata."
            )
        fname = f"ckpt_{inferred_iter}.pt"

    staged_src = seed_dir / fname
    if staged_src.resolve() != local_src.resolve():
        import shutil
        shutil.copy2(local_src, staged_src)

    rec = drive_store.upload_file_verified(
        staged_src,
        parent_id = layout.checkpoints_folder_id,
        allow_update_existing = False,
    )
    manifest.setdefault("checkpoints", {})[fname] = rec
    manifest["experiment_id"] = layout.experiment_id
    manifest["experiment_folder_id"] = layout.experiment_folder_id
    manifest["checkpoints_folder_id"] = layout.checkpoints_folder_id
    manifest["seeded_from"] = spec
    manifest["updated_at_unix"] = time.time()
    manifest_path = local_stage_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent = 2) + "\n", encoding = "utf-8")
    drive_store.upload_file_verified(
        manifest_path,
        parent_id = layout.experiment_folder_id,
        allow_update_existing = True,
    )
    print(
        f"[InitCkpt] Seeded '{fname}' into Drive experiment '{layout.experiment_id}' "
        f"(id={rec['file_id']}, sha256={rec['sha256'][:12]}...)."
    )
    return manifest


def _ensure_remote_input_file(
    *,
    session: str,
    local_or_gdrive: str,
    remote_path: str,
    local_stage_dir: Path,
    drive_store: GDriveExperimentStore,
) -> str:
    """Ensure an auxiliary read-only input file (e.g. policy/teacher ckpt) is present & verified on the Colab VM."""
    spec = str(local_or_gdrive).strip()
    cache_dir = local_stage_dir / "inputs"
    cache_dir.mkdir(parents = True, exist_ok = True)
    if spec.startswith("gdrive:"):
        file_id = spec[len("gdrive:") :].split(":", 1)[0].strip()
        local_file = cache_dir / Path(remote_path).name
        if not local_file.is_file():
            drive_store.download_file_verified(file_id, out_path = local_file)
    else:
        local_file = Path(spec).expanduser().resolve()
        if not local_file.is_file():
            raise FileNotFoundError(f"Input file not found: {local_file}")

    expected_sha = compute_file_hashes(local_file)["sha256"]
    probe = remote_exec_py(
        session,
        f"""
import hashlib
from pathlib import Path
p = Path({remote_path!r})
if p.is_file():
    h = hashlib.sha256()
    with p.open('rb') as fh:
        for chunk in iter(lambda: fh.read(4*1024*1024), b''):
            h.update(chunk)
    print("REMOTE_SHA256:" + h.hexdigest())
else:
    print("REMOTE_SHA256:MISSING")
""",
        timeout = 120,
    )
    remote_sha = ""
    for line in probe.stdout.splitlines():
        if line.startswith("REMOTE_SHA256:"):
            remote_sha = line.split(":", 1)[1].strip()
    if remote_sha.lower() == expected_sha.lower():
        print(f"[Input] Verified existing remote file {remote_path} (sha256={expected_sha[:12]}...).")
        return remote_path

    remote_bash(session, f"mkdir -p {shlex.quote(str(Path(remote_path).parent))}")
    colab_upload_file(session, local_file, remote_path)
    verify = remote_exec_py(
        session,
        f"""
import hashlib
h = hashlib.sha256()
with open({remote_path!r}, 'rb') as fh:
    for chunk in iter(lambda: fh.read(4*1024*1024), b''):
        h.update(chunk)
print("REMOTE_SHA256:" + h.hexdigest())
""",
        timeout = 120,
    )
    got_sha = ""
    for line in verify.stdout.splitlines():
        if line.startswith("REMOTE_SHA256:"):
            got_sha = line.split(":", 1)[1].strip()
    if got_sha.lower() != expected_sha.lower():
        raise RuntimeError(
            f"Remote upload SHA-256 mismatch for {remote_path}: expected {expected_sha}, got {got_sha}."
        )
    print(f"[Input] Uploaded & verified {remote_path} (sha256={expected_sha[:12]}...).")
    return remote_path


def run_resilient_training(
    *,
    session: str,
    tpu_type: str,
    experiment_id: str | None,
    label: str,
    train_args: list[str],
    train_module: str = "marvel.train",
    init_checkpoint: str | None = None,
    policy_checkpoint: str | None = None,
    teacher_checkpoint: str | None = None,
    opponent_checkpoint: str | None = None,
    sync_interval_sec: int = 120,
    max_rebuilds: int = 3,
    stop_when_done: bool = False,
    root_folder_id: str | None = None,
    force_setup: bool = False,
    max_train_hours: float = 0.0,
    max_train_minutes: float = 0.0,
    max_checkpoints_to_keep: int = 0,
    drive_max_checkpoints: int = -1,
    monitor_dir: Path | str | None = DEFAULT_MONITOR_DIR,
) -> dict[str, Any]:
    """Run training on Colab TPU with periodic Drive sync, time-budget control, retention, live monitor snapshots, and rebuild recovery."""
    total_budget_sec, local_keep, drive_keep, base_train_args = resolve_effective_budget_and_retention(
        train_args,
        max_train_hours = max_train_hours,
        max_train_minutes = max_train_minutes,
        max_checkpoints_to_keep = max_checkpoints_to_keep,
        drive_max_checkpoints = drive_max_checkpoints,
    )
    overall_deadline = (time.monotonic() + total_budget_sec) if total_budget_sec > 0.0 else None
    overall_started_unix = time.time()
    monitor_path: Path | None = Path(monitor_dir) if (monitor_dir is not None and str(monitor_dir).strip()) else None
    if total_budget_sec > 0.0:
        print(f"[Budget] Total wall-clock training budget: {total_budget_sec / 60.0:.2f} min ({total_budget_sec / 3600.0:.2f} h)")
    if local_keep > 0 or drive_keep > 0:
        print(f"[Retention] Checkpoint retention: local/VM keep={local_keep or 'all'}, Drive keep={drive_keep or 'all'}")
    if monitor_path is not None:
        try:
            build_monitor_site(runs_dir = REPO_ROOT / "runs" / "drive_stage", output_dir = monitor_path)
            print(f"[Monitor] Live static dashboard snapshots enabled -> {monitor_path}")
        except Exception as exc:
            print(f"[Monitor] Warning: initial site build failed ({exc}); continuing training.")

    drive_store = GDriveExperimentStore(root_folder_name = "doudizhu", root_folder_id = root_folder_id)
    if experiment_id:
        try:
            layout = drive_store.open_experiment(experiment_id)
            print(f"[Drive] Attached to existing experiment '{layout.experiment_id}' (id={layout.experiment_folder_id}).")
        except FileNotFoundError:
            layout = drive_store.create_experiment(experiment_id = experiment_id)
            print(f"[Drive] Created experiment '{layout.experiment_id}' (id={layout.experiment_folder_id}).")
    else:
        layout = drive_store.create_experiment(prefix = f"tpu_{tpu_type}_exp", label = label)
        print(f"[Drive] Created new versioned experiment '{layout.experiment_id}' (id={layout.experiment_folder_id}).")

    remote_run_dir = f"{REMOTE_RUNS_ROOT}/{layout.experiment_id}"
    local_stage_dir = REPO_ROOT / "runs" / "drive_stage" / layout.experiment_id
    local_stage_dir.mkdir(parents = True, exist_ok = True)
    manifest: dict[str, Any] = load_drive_manifest(
        local_stage_dir = local_stage_dir,
        drive_store = drive_store,
        layout = layout,
    )
    if manifest:
        print(
            f"[Drive] Loaded existing manifest with {len(manifest.get('checkpoints', {}))} checkpoint(s) "
            f"for '{layout.experiment_id}'."
        )
    if init_checkpoint:
        manifest = _seed_init_checkpoint_into_drive(
            init_checkpoint = init_checkpoint,
            local_stage_dir = local_stage_dir,
            drive_store = drive_store,
            layout = layout,
            manifest = manifest,
        )

    def _publish_monitor(status: str, *, rebuild_index: int = 0, iter_sec: float | None = None) -> None:
        if monitor_path is None:
            return
        try:
            rem = max(0.0, overall_deadline - time.monotonic()) if overall_deadline is not None else None
            update_experiment_snapshot(
                exp_dir = local_stage_dir,
                output_dir = monitor_path,
                live_state = {
                    "status": status,
                    "session": session,
                    "tpu_type": tpu_type,
                    "rebuild_index": rebuild_index,
                    "max_train_seconds": total_budget_sec,
                    "remaining_budget_sec": rem,
                    "local_max_checkpoints": local_keep,
                    "drive_max_checkpoints": drive_keep,
                    "iter_sec": iter_sec,
                    "started_at_unix": overall_started_unix,
                    "heartbeat_at_unix": time.time(),
                },
            )
        except Exception as exc:
            print(f"[Monitor] Warning: failed to refresh snapshot ({exc}).")

    for rebuild_idx in range(max_rebuilds + 1):
        if overall_deadline is not None:
            remaining_sec = overall_deadline - time.monotonic()
            if remaining_sec <= 5.0:
                print(
                    f"[Budget] Overall training time budget exhausted before rebuild {rebuild_idx}; "
                    f"finishing '{layout.experiment_id}' cleanly."
                )
                _publish_monitor("COMPLETED", rebuild_index = rebuild_idx)
                if stop_when_done:
                    run_colab(["stop", "-s", session], check = False)
                return manifest
        if rebuild_idx > 0:
            _publish_monitor("REBUILDING", rebuild_index = rebuild_idx)

        ensure_tpu_session(session, tpu_type = tpu_type)
        existing_pid = find_running_train_pid(session, remote_run_dir)
        if existing_pid is not None:
            pid = existing_pid
            print(f"[Train] Re-attaching to already-running remote PID={pid} on '{session}' -> {remote_run_dir}/train.log")
        else:
            sync_code_to_colab(session)
            setup_remote_tpu_env(session, force = force_setup)

            restored = restore_latest_checkpoint_from_drive(
                session = session,
                remote_run_dir = remote_run_dir,
                local_stage_dir = local_stage_dir,
                drive_store = drive_store,
                layout = layout,
            )
            effective_args = list(base_train_args)
            if policy_checkpoint:
                remote_pol = _ensure_remote_input_file(
                    session = session,
                    local_or_gdrive = policy_checkpoint,
                    remote_path = f"{remote_run_dir}/inputs/policy_checkpoint.pt",
                    local_stage_dir = local_stage_dir,
                    drive_store = drive_store,
                )
                effective_args = _strip_cli_flags(effective_args, {"--policy-checkpoint-path"}) + [
                    "--policy-checkpoint-path",
                    remote_pol,
                ]
            if teacher_checkpoint:
                remote_teacher = _ensure_remote_input_file(
                    session = session,
                    local_or_gdrive = teacher_checkpoint,
                    remote_path = f"{remote_run_dir}/inputs/teacher_checkpoint.pt",
                    local_stage_dir = local_stage_dir,
                    drive_store = drive_store,
                )
                effective_args = _strip_cli_flags(effective_args, {"--teacher-checkpoint"}) + [
                    "--teacher-checkpoint",
                    remote_teacher,
                ]
            if opponent_checkpoint:
                remote_opps = stage_opponent_checkpoints(
                    session = session,
                    opponent_checkpoint = opponent_checkpoint,
                    remote_run_dir = remote_run_dir,
                    local_stage_dir = local_stage_dir,
                    drive_store = drive_store,
                )
                if remote_opps:
                    effective_args = _strip_cli_flags(
                        effective_args,
                        {"--opponent-pool-checkpoints"},
                        multi_value_flags = {"--opponent-pool-checkpoints"},
                    ) + ["--opponent-pool-checkpoints", *remote_opps]
            if overall_deadline is not None:
                remaining_sec = max(1.0, overall_deadline - time.monotonic())
                effective_args = effective_args + [
                    "--max-train-hours", "0",
                    "--max-train-minutes", f"{remaining_sec / 60.0:.4f}",
                ]
            if restored is not None:
                remote_ckpt_path, restored_iter = restored
                print(f"[Train] Resuming '{layout.experiment_id}' from Drive checkpoint iter={restored_iter}")
                cleaned_args = _strip_cli_flags(effective_args, {"--resume-from"})
                effective_args = cleaned_args + ["--resume-from", remote_ckpt_path]

            args_str = " ".join(shlex.quote(a) for a in effective_args)
            # Save exact command/config metadata locally and on remote VM
            launch_meta = {
                "experiment_id": layout.experiment_id,
                "session": session,
                "tpu_type": tpu_type,
                "train_module": train_module,
                "rebuild_index": rebuild_idx,
                "train_args": effective_args,
                "max_train_seconds": total_budget_sec,
                "local_max_checkpoints": local_keep,
                "drive_max_checkpoints": drive_keep,
                "started_at_unix": time.time(),
            }
            (local_stage_dir / "launch_config.json").write_text(json.dumps(launch_meta, indent = 2) + "\n")
            drive_store.upload_file_verified(
                local_stage_dir / "launch_config.json",
                parent_id = layout.logs_folder_id,
                allow_update_existing = True,
            )

            # Launch remote training as detached process so orchestrator can periodically sync to Drive!
            start_cmd = f"""
            set -euo pipefail
            mkdir -p {shlex.quote(remote_run_dir)} /content/tpu_compile_cache
            cd {REMOTE_REPO_DIR}
            rm -f {shlex.quote(remote_run_dir)}/exit_code.txt
            nohup bash -c '
                export WANDB_DISABLED=true
                export PYTHONUNBUFFERED=1
                export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-12}}"
                export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
                python3 -m {shlex.quote(train_module)} --logging-dir {shlex.quote(remote_run_dir)} --run-name {shlex.quote(layout.experiment_id)} --auto-resume {args_str}
                rc=$?
                echo "$rc" > {shlex.quote(remote_run_dir)}/exit_code.txt
                exit $rc
            ' > {shlex.quote(remote_run_dir)}/train.log 2>&1 < /dev/null &
            echo "TRAIN_PID:$!"
            """
            proc = remote_bash(session, start_cmd)
            pid = -1
            for line in proc.stdout.splitlines():
                if line.startswith("TRAIN_PID:"):
                    pid = int(line.split(":", 1)[1].strip())
            print(f"[Train] Launched remote PID={pid} on '{session}' -> {remote_run_dir}/train.log")

        # Poll remote training health, piggyback incremental metrics.csv for live monitor, and sync to Google Drive
        last_drive_sync = 0.0 if existing_pid is not None else time.time()
        poll_sleep = max(10, min(sync_interval_sec, 30))
        local_metrics_csv = local_stage_dir / "logs" / "metrics.csv"
        remote_metrics_offset = 0
        latest_iter_sec: float | None = None
        consecutive_poll_failures = 0
        _publish_monitor("RUNNING", rebuild_index = rebuild_idx)

        while True:
            time.sleep(poll_sleep)
            if not session_is_alive(session):
                print(f"[Recovery] Session '{session}' disconnected! Triggering rebuild {rebuild_idx + 1}/{max_rebuilds}...")
                _publish_monitor("REBUILDING", rebuild_index = rebuild_idx, iter_sec = latest_iter_sec)
                break

            try:
                status_proc = remote_exec_py(
                    session,
                    f"""
import base64, json, os
from pathlib import Path
ec = Path({remote_run_dir!r}) / "exit_code.txt"
alive = False
try:
    os.kill({pid}, 0)
    alive = True
except OSError:
    alive = False
print(f"ALIVE={{alive}}")
if ec.exists():
    print(f"EXIT_CODE={{ec.read_text().strip()}}")
ckpt_dir = Path({remote_run_dir!r}) / "checkpoints"
ckpts = sorted(p.name for p in ckpt_dir.iterdir() if p.is_file() and p.name.endswith('.pt')) if ckpt_dir.exists() else []
print("REMOTE_CKPTS:" + json.dumps(ckpts))
metrics_p = Path({remote_run_dir!r}) / "metrics.csv"
offset = {remote_metrics_offset}
if metrics_p.exists():
    fsize = metrics_p.stat().st_size
    reset = 0
    if fsize < offset:
        offset = 0
        reset = 1
    elif offset == 0 and fsize > 0:
        reset = 1
    if fsize > offset:
        with metrics_p.open("rb") as fh:
            fh.seek(offset)
            chunk = fh.read(512 * 1024)
        new_offset = offset + len(chunk)
        print(f"METRICS_META:{{json.dumps({{'offset': new_offset, 'reset': reset}})}}")
        print("METRICS_B64:" + base64.b64encode(chunk).decode("ascii"))
log_p = Path({remote_run_dir!r}) / "train.log"
if log_p.exists():
    lines = log_p.read_text(errors='replace').splitlines()[-12:]
    print("--- LOG TAIL ---")
    for l in lines:
        print(l)
""",
                    check = False,
                    timeout = 90,
                )
            except subprocess.TimeoutExpired:
                consecutive_poll_failures += 1
                print(
                    f"[Poll] Remote status check timed out after 90s "
                    f"(attempt {consecutive_poll_failures}/3); retrying...",
                    flush = True,
                )
                if consecutive_poll_failures >= 3:
                    print("[Recovery] 3 consecutive remote status timeouts; rebuilding session...")
                    _publish_monitor("REBUILDING", rebuild_index = rebuild_idx, iter_sec = latest_iter_sec)
                    break
                continue
            if status_proc.returncode != 0:
                consecutive_poll_failures += 1
                print(
                    f"[Poll] Remote status check failed (rc={status_proc.returncode}, "
                    f"attempt {consecutive_poll_failures}/3); retrying...",
                    flush = True,
                )
                if consecutive_poll_failures >= 3:
                    print(f"[Recovery] Remote status check failed 3 times (rc={status_proc.returncode}); rebuilding session...")
                    _publish_monitor("REBUILDING", rebuild_index = rebuild_idx, iter_sec = latest_iter_sec)
                    break
                continue
            consecutive_poll_failures = 0

            out = status_proc.stdout
            exit_code = None
            alive = False
            remote_ckpts: list[str] = []
            metrics_meta: dict[str, Any] | None = None
            metrics_b64: str | None = None
            log_tail_lines: list[str] = []
            in_log_tail = False
            visible_lines: list[str] = []
            for line in out.splitlines():
                if line.startswith("METRICS_B64:"):
                    metrics_b64 = line[len("METRICS_B64:") :].strip()
                    continue
                if line.startswith("METRICS_META:"):
                    metrics_meta = json.loads(line[len("METRICS_META:") :])
                    continue
                visible_lines.append(line)
                if line == "--- LOG TAIL ---":
                    in_log_tail = True
                    continue
                if in_log_tail:
                    log_tail_lines.append(line)
                elif line.startswith("ALIVE="):
                    alive = line.split("=", 1)[1].strip() == "True"
                elif line.startswith("EXIT_CODE="):
                    exit_code = int(line.split("=", 1)[1].strip())
                elif line.startswith("REMOTE_CKPTS:"):
                    remote_ckpts = json.loads(line[len("REMOTE_CKPTS:") :])

            print("\n".join(visible_lines).strip(), flush = True)
            parsed_iter_sec = _extract_iter_sec_from_tail(log_tail_lines)
            if parsed_iter_sec is not None:
                latest_iter_sec = parsed_iter_sec
            if metrics_meta is not None and metrics_b64 is not None:
                chunk = base64.b64decode(metrics_b64)
                apply_incremental_metrics_chunk(
                    local_metrics_csv,
                    chunk = chunk,
                    reset = bool(metrics_meta.get("reset")),
                )
                remote_metrics_offset = int(metrics_meta.get("offset", remote_metrics_offset))

            known_ckpts = set(manifest.get("checkpoints", {}).keys()) | set(manifest.get("pruned_checkpoints", {}).keys())
            has_new_ckpt = any(c not in known_ckpts for c in remote_ckpts)
            due_for_sync = (time.time() - last_drive_sync) >= sync_interval_sec
            if has_new_ckpt or due_for_sync or exit_code is not None or not alive:
                try:
                    manifest = pull_and_sync_experiment_to_drive(
                        session = session,
                        remote_run_dir = remote_run_dir,
                        local_stage_dir = local_stage_dir,
                        drive_store = drive_store,
                        layout = layout,
                        manifest = manifest,
                        local_max_checkpoints = local_keep,
                        drive_max_checkpoints = drive_keep,
                    )
                    if local_metrics_csv.exists():
                        remote_metrics_offset = local_metrics_csv.stat().st_size
                    last_drive_sync = time.time()
                except (subprocess.TimeoutExpired, RuntimeError) as exc:
                    print(f"[Drive] Transient sync error ({exc}); will retry on next poll.", flush = True)
                    if exit_code is not None or not alive:
                        raise

            if exit_code is not None:
                if exit_code == 0:
                    _publish_monitor("COMPLETED", rebuild_index = rebuild_idx, iter_sec = latest_iter_sec)
                    print(f"[Train] Training completed successfully for '{layout.experiment_id}'!")
                    if stop_when_done:
                        run_colab(["stop", "-s", session], check = False)
                    return manifest
                _publish_monitor("FAILED", rebuild_index = rebuild_idx, iter_sec = latest_iter_sec)
                raise RuntimeError(
                    f"Remote training exited with non-zero code {exit_code}. See {remote_run_dir}/train.log"
                )
            if not alive:
                print("[Recovery] Training process vanished without exit_code.txt; attempting recovery...")
                _publish_monitor("REBUILDING", rebuild_index = rebuild_idx, iter_sec = latest_iter_sec)
                break

            _publish_monitor("RUNNING", rebuild_index = rebuild_idx, iter_sec = latest_iter_sec)

    raise RuntimeError(f"Exceeded max_rebuilds={max_rebuilds} without finishing experiment '{layout.experiment_id}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description = "Colab TPU v5e-1/v6e-1 orchestrator & Drive persistence CLI.")
    sub = parser.add_subparsers(dest = "cmd", required = True)

    p_prov = sub.add_parser("provision")
    p_prov.add_argument("-s", "--session", default = "doudizhu-tpu")
    p_prov.add_argument("--tpu", default = "v5e1")

    p_sync = sub.add_parser("sync-setup")
    p_sync.add_argument("-s", "--session", default = "doudizhu-tpu")
    p_sync.add_argument("--force", action = "store_true")

    p_train = sub.add_parser("train")
    p_train.add_argument("-s", "--session", default = "doudizhu-tpu")
    p_train.add_argument("--tpu", default = "v5e1")
    p_train.add_argument("--experiment-id", default = None)
    p_train.add_argument("--label", default = "vrpo")
    p_train.add_argument("--train-module", default = "marvel.train")
    p_train.add_argument("--init-checkpoint", default = None)
    p_train.add_argument("--policy-checkpoint", default = None)
    p_train.add_argument("--teacher-checkpoint", default = None)
    p_train.add_argument("--opponent-checkpoint", default = None)
    p_train.add_argument("--sync-interval-sec", type = int, default = 120)
    p_train.add_argument("--max-rebuilds", type = int, default = 3)
    p_train.add_argument("--stop-when-done", action = "store_true")
    p_train.add_argument("--root-folder-id", default = None)
    p_train.add_argument("--force-setup", action = "store_true")
    p_train.add_argument("--max-train-hours", type = float, default = 0.0)
    p_train.add_argument("--max-train-minutes", type = float, default = 0.0)
    p_train.add_argument("--max-checkpoints-to-keep", type = int, default = 0)
    p_train.add_argument("--drive-max-checkpoints", type = int, default = -1)
    p_train.add_argument(
        "--monitor-dir",
        default = str(DEFAULT_MONITOR_DIR),
        help = "Static web root directory for live Nginx monitor snapshots (pass '' to disable).",
    )
    p_train.add_argument("train_args", nargs = argparse.REMAINDER)

    p_stop = sub.add_parser("stop")
    p_stop.add_argument("-s", "--session", default = "doudizhu-tpu")

    args = parser.parse_args()
    if args.cmd == "provision":
        ensure_tpu_session(args.session, tpu_type = args.tpu)
    elif args.cmd == "sync-setup":
        sync_code_to_colab(args.session)
        setup_remote_tpu_env(args.session, force = args.force)
    elif args.cmd == "train":
        extra = list(args.train_args)
        if extra and extra[0] == "--":
            extra = extra[1:]
        run_resilient_training(
            session = args.session,
            tpu_type = args.tpu,
            experiment_id = args.experiment_id,
            label = args.label,
            train_args = extra,
            train_module = args.train_module,
            init_checkpoint = args.init_checkpoint,
            policy_checkpoint = args.policy_checkpoint,
            teacher_checkpoint = args.teacher_checkpoint,
            opponent_checkpoint = args.opponent_checkpoint,
            sync_interval_sec = args.sync_interval_sec,
            max_rebuilds = args.max_rebuilds,
            stop_when_done = args.stop_when_done,
            root_folder_id = args.root_folder_id,
            force_setup = args.force_setup,
            max_train_hours = args.max_train_hours,
            max_train_minutes = args.max_train_minutes,
            max_checkpoints_to_keep = args.max_checkpoints_to_keep,
            drive_max_checkpoints = args.drive_max_checkpoints,
            monitor_dir = args.monitor_dir,
        )
    elif args.cmd == "stop":
        run_colab(["stop", "-s", args.session], check = False)


if __name__ == "__main__":
    main()
