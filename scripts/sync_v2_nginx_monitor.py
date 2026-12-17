#!/usr/bin/env python3
"""Zero-interference Nginx monitor sync daemon for DouDiZhu V2 Colab TPU training.

Uses Colab Contents API (`colab ls` / `colab download`) to pull `metrics.csv` and
stage logs from `ddz-v2-run` without touching the Jupyter kernel, then atomically
updates `/var/www/doudizhu-monitor` via `marvel.runtime.monitor.update_experiment_snapshot`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from marvel.runtime.monitor import atomic_write_json, ensure_static_frontend, update_experiment_snapshot

COLAB_BIN = str(Path.home() / ".local/bin/colab")
DEFAULT_SESSION = "ddz-v2-run"
DEFAULT_WEB_ROOT = Path("/var/www/doudizhu-monitor")
DEFAULT_V2_ROOT = _REPO_ROOT / "runs" / "release_7tier_v2"
DEFAULT_STAGE_ROOT = DEFAULT_V2_ROOT / "monitor_stage"


STAGE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "exp_id": "v2_stage2c_vrpo_l4_fp32",
        "remote_dir": "/content/stage2c_vrpo",
        "remote_metrics": "/content/stage2c_vrpo/metrics.csv",
        "remote_log": "/content/stage2c.log",
        "remote_done_flag": "/content/stage2c_out/DONE.flag",
        "local_ckpt_dir": _REPO_ROOT / "runs" / "release_7tier_v2" / "stage2c" / "ckpts",
        "train_module": "marvel.train",
        "total_iterations": 2001,
        "collect_batch_size": 2048,
        "amp_dtype": "none",
        "max_train_seconds": 7.5 * 3600.0,
        "train_args": [
            "--algo-name", "vrpo",
            "--device", "tpu",
            "--amp-dtype", "none",
            "--tpu-matmul-precision", "high",
            "--collect-batch-size", "2048",
            "--rollout-batch-size", "512",
            "--total-iterations", "2001",
            "--max-train-hours", "7.5",
        ],
    },
    {
        "exp_id": "v2_stage2d_landlord_fp32",
        "remote_dir": "/content/stage2d_ll",
        "remote_metrics": "/content/stage2d_ll/metrics.csv",
        "remote_log": "/content/stage2d.log",
        "remote_done_flag": "/content/stage2d_out/DONE.flag",
        "local_ckpt_dir": None,
        "train_module": "marvel.train",
        "total_iterations": 751,
        "collect_batch_size": 2048,
        "amp_dtype": "none",
        "max_train_seconds": 2.6 * 3600.0,
        "train_args": [
            "--algo-name", "vrpo",
            "--device", "tpu",
            "--amp-dtype", "none",
            "--tpu-matmul-precision", "high",
            "--trainable-role", "landlord",
            "--collect-batch-size", "2048",
            "--total-iterations", "751",
            "--max-train-hours", "2.6",
        ],
    },
    {
        "exp_id": "v2_stage2d_peasant_fp32",
        "remote_dir": "/content/stage2d_pe",
        "remote_metrics": "/content/stage2d_pe/metrics.csv",
        "remote_log": "/content/stage2d.log",
        "remote_done_flag": "/content/stage2d_out/DONE.flag",
        "local_ckpt_dir": None,
        "train_module": "marvel.train",
        "total_iterations": 751,
        "collect_batch_size": 2048,
        "amp_dtype": "none",
        "max_train_seconds": 2.6 * 3600.0,
        "train_args": [
            "--algo-name", "vrpo",
            "--device", "tpu",
            "--amp-dtype", "none",
            "--tpu-matmul-precision", "high",
            "--trainable-role", "peasant",
            "--collect-batch-size", "2048",
            "--total-iterations", "751",
            "--max-train-hours", "2.6",
        ],
    },
    {
        "exp_id": "yomi_v22_l4v2_refresh",
        "remote_dir": "/content/stage2e_yomi",
        "remote_metrics": "/content/stage2e_yomi/metrics.csv",
        "remote_log": "/content/stage2e.log",
        "remote_done_flag": "/content/stage2e_out/DONE.flag",
        "local_ckpt_dir": None,
        "train_module": "yomi.train",
        "total_iterations": 4001,
        "collect_batch_size": 256,
        "amp_dtype": "bf16",
        "max_train_seconds": 1.2 * 3600.0,
        "train_args": [
            "--device", "tpu",
            "--amp-dtype", "bf16",
            "--rollout-batch-size", "256",
            "--total-iterations", "4001",
            "--max-train-hours", "1.2",
        ],
    },
)


def _colab_ls(session: str, remote_dir: str) -> list[str]:
    try:
        p = subprocess.run(
            [COLAB_BIN, "ls", "-s", session, remote_dir],
            capture_output = True,
            text = True,
            timeout = 30,
        )
    except Exception:
        return []
    if p.returncode != 0:
        return []
    items: list[str] = []
    for ln in p.stdout.splitlines():
        s = ln.strip()
        if not s or s.startswith("[colab]"):
            continue
        items.append(s.rstrip("/"))
    return items


def _colab_download_atomic(session: str, remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents = True, exist_ok = True)
    tmp_path = local_path.with_name(f".{local_path.name}.dl.{os.getpid()}")
    try:
        p = subprocess.run(
            [COLAB_BIN, "download", "-s", session, remote_path, str(tmp_path)],
            capture_output = True,
            text = True,
            timeout = 60,
        )
        if p.returncode != 0 or not tmp_path.is_file():
            tmp_path.unlink(missing_ok = True)
            return False
        os.replace(tmp_path, local_path)
        return True
    except Exception:
        tmp_path.unlink(missing_ok = True)
        return False


def _ensure_launch_config(exp_dir: Path, spec: dict[str, Any], session: str) -> dict[str, Any]:
    cfg_path = exp_dir / "launch_config.json"
    if cfg_path.is_file():
        try:
            return json.loads(cfg_path.read_text(encoding = "utf-8"))
        except Exception:
            pass
    payload = {
        "experiment_id": spec["exp_id"],
        "session": session,
        "tpu_type": "v5e1",
        "train_module": spec["train_module"],
        "rebuild_index": 0,
        "train_args": spec["train_args"],
        "max_train_seconds": float(spec["max_train_seconds"]),
        "local_max_checkpoints": 0,
        "drive_max_checkpoints": 0,
        "started_at_unix": time.time(),
    }
    cfg_path.parent.mkdir(parents = True, exist_ok = True)
    cfg_path.write_text(json.dumps(payload, indent = 2) + "\n", encoding = "utf-8")
    return payload


def _extract_start_time_from_log(log_path: Path) -> float | None:
    if not log_path.is_file():
        return None
    try:
        text = log_path.read_text(encoding = "utf-8", errors = "replace")[:8192]
    except OSError:
        return None
    # Match ISO UTC timestamp like [2026-12-15T14:23:12Z]
    m = re.search(r"\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})Z\]", text)
    if not m:
        return None
    try:
        import calendar
        t = time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")
        return float(calendar.timegm(t))
    except Exception:
        return None


def _sync_local_ckpt_manifest(exp_dir: Path, spec: dict[str, Any], remote_ckpts: list[str]) -> None:
    ckpts: list[str] = []
    local_dir = spec.get("local_ckpt_dir")
    ckpt_link = exp_dir / "checkpoints"
    if isinstance(local_dir, Path) and local_dir.is_dir():
        ckpts.extend(p.name for p in local_dir.glob("ckpt_*.pt"))
        if not ckpt_link.exists() and not ckpt_link.is_symlink():
            try:
                ckpt_link.symlink_to(local_dir.resolve())
            except OSError:
                pass
    for name in remote_ckpts:
        if name.startswith("ckpt_") and name.endswith(".pt"):
            ckpts.append(name)
    unique = sorted(
        set(ckpts),
        key = lambda n: int(m.group(1)) if (m := re.search(r"(\d+)", n)) else -1,
    )
    if not unique:
        return
    latest_name = unique[-1]
    manifest = {
        "updated_at_unix": time.time(),
        "latest_checkpoint": latest_name,
        "checkpoints": {n: {"filename": n} for n in unique},
    }
    (exp_dir / "manifest.json").write_text(json.dumps(manifest, indent = 2) + "\n", encoding = "utf-8")


def _read_json_opt(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding = "utf-8"))
    except Exception:
        return None


def _publish_v2_gates(v2_root: Path, web_root: Path) -> None:
    payload: dict[str, Any] = {"updated_at_unix": time.time()}
    s1 = _read_json_opt(v2_root / "stage1" / "stage1a_rr_elo.json")
    if s1:
        payload["stage1_rr_elo"] = {"elo": s1.get("elo"), "seed": s1.get("seed"), "num_deals": s1.get("num_deals")}
    s2b = _read_json_opt(v2_root / "stage2ab" / "stage2b_gate_results.json")
    if s2b:
        payload["stage2b"] = s2b
    s2c = _read_json_opt(v2_root / "stage2c" / "stage2c_gate_results.json")
    if s2c:
        payload["stage2c"] = s2c
    s2d = _read_json_opt(v2_root / "stage2d" / "stage2d_gate_results.json")
    if s2d:
        payload["stage2d"] = s2d
    s2e = _read_json_opt(v2_root / "stage2e" / "stage2e_summary.json")
    if s2e:
        payload["stage2e"] = s2e
    s3_rr = _read_json_opt(v2_root / "stage3" / "stage3_rr_elo.json")
    if s3_rr:
        payload["stage3_rr_elo"] = {"elo": s3_rr.get("elo"), "seed": s3_rr.get("seed"), "num_deals": s3_rr.get("num_deals")}
    s3_cal = _read_json_opt(v2_root / "stage3" / "stage3_l0_l4_calibration.json")
    s3_l5 = _read_json_opt(v2_root / "stage3" / "stage3_l5_2048g.json")
    s3_l6 = _read_json_opt(v2_root / "stage3" / "stage3_l6_2048g.json")
    if s3_cal or s3_l5 or s3_l6:
        tiers: dict[str, Any] = {}
        if isinstance(s3_cal, dict):
            for tid in ("L0", "L1", "L2", "L3", "L4"):
                if isinstance(s3_cal.get(tid), dict) and isinstance(s3_cal[tid].get("vs_base_4096g"), dict):
                    tiers[tid] = s3_cal[tid]["vs_base_4096g"]
        for tid, raw in (("L5", s3_l5), ("L6", s3_l6)):
            if isinstance(raw, dict) and "role_avg_win_rate" in raw:
                tiers[tid] = {
                    "role_avg_wp": float(raw["role_avg_win_rate"]["mean"]),
                    "role_avg_adp": float(raw["role_avg_avg_gain"]["mean"]),
                    "landlord_wp": float(raw["as_landlord_win_rate"]["mean"]),
                    "peasants_wp": float(raw["as_peasants_win_rate"]["mean"]),
                }
        if tiers:
            payload["stage3_tiers"] = tiers
    atomic_write_json(web_root / "data" / "v2_gates.json", payload)


def sync_once(
    *,
    session: str,
    stage_root: Path,
    web_root: Path,
    prev_steps: dict[str, tuple[int, float]],
) -> int:
    _publish_v2_gates(DEFAULT_V2_ROOT, web_root)
    updated_count = 0
    now = time.time()

    # Check which stage directories exist remotely
    remote_root_entries = set(_colab_ls(session, "/content"))
    if not remote_root_entries:
        print(f"[MonitorSync {time.strftime('%H:%M:%SZ', time.gmtime())}] Session '{session}' unreachable or idle.", flush = True)
        return 0

    for spec in STAGE_SPECS:
        remote_dir_name = Path(spec["remote_dir"]).name
        if remote_dir_name not in remote_root_entries:
            continue
        dir_entries = set(_colab_ls(session, spec["remote_dir"]))
        if "metrics.csv" not in dir_entries:
            continue

        exp_id = str(spec["exp_id"])
        exp_dir = stage_root / exp_id
        logs_dir = exp_dir / "logs"
        logs_dir.mkdir(parents = True, exist_ok = True)

        ok_csv = _colab_download_atomic(session, spec["remote_metrics"], logs_dir / "metrics.csv")
        if not ok_csv:
            continue
        _colab_download_atomic(session, spec["remote_log"], logs_dir / "train.log")

        launch_cfg = _ensure_launch_config(exp_dir, spec, session)
        log_start = _extract_start_time_from_log(logs_dir / "train.log")
        if log_start is not None and abs(float(launch_cfg.get("started_at_unix") or 0.0) - log_start) > 60.0:
            launch_cfg["started_at_unix"] = log_start
            (exp_dir / "launch_config.json").write_text(json.dumps(launch_cfg, indent = 2) + "\n", encoding = "utf-8")

        remote_ckpts = _colab_ls(session, f"{spec['remote_dir']}/checkpoints")
        _sync_local_ckpt_manifest(exp_dir, spec, remote_ckpts)

        done_parent = str(Path(spec["remote_done_flag"]).parent)
        done_name = Path(spec["remote_done_flag"]).name
        done_exists = done_name in set(_colab_ls(session, done_parent))

        # Determine latest step from CSV tail quickly
        cur_step = 0
        try:
            with (logs_dir / "metrics.csv").open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                sz = fh.tell()
                fh.seek(max(0, sz - 32768))
                for ln in fh.read().decode("utf-8", errors = "replace").splitlines():
                    parts = ln.split(",", 2)
                    if parts and parts[0].isdigit():
                        cur_step = max(cur_step, int(parts[0]))
        except OSError:
            pass

        prev_step, prev_change_ts = prev_steps.get(exp_id, (-1, now))
        if cur_step != prev_step:
            prev_steps[exp_id] = (cur_step, now)
            stale_sec = 0.0
        else:
            stale_sec = now - prev_change_ts

        started_at = float(launch_cfg.get("started_at_unix") or now)
        status = "COMPLETED" if (done_exists or (cur_step >= int(spec["total_iterations"]) - 1) or stale_sec > 900.0) else "RUNNING"
        max_sec = float(spec["max_train_seconds"])
        rem_sec = max(0.0, max_sec - max(0.0, now - started_at)) if max_sec > 0.0 else None

        live_state: dict[str, Any] = {
            "status": status,
            "session": session,
            "tpu_type": "v5e1",
            "accelerator": "TPU v5e1",
            "started_at_unix": started_at,
            "heartbeat_at_unix": now,
            "max_train_seconds": max_sec,
            "remaining_budget_sec": rem_sec,
        }

        snap = update_experiment_snapshot(
            exp_dir = exp_dir,
            output_dir = web_root,
            live_state = live_state,
        )
        s = snap["summary"]
        print(
            f"[MonitorSync {time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"{exp_id}: status={s['status']} step={s['current_step']}/{s['total_iterations']} "
            f"gps={s['games_per_sec']} iter_s={s['iter_sec']}",
            flush = True,
        )
        updated_count += 1

    return updated_count


def main() -> None:
    parser = argparse.ArgumentParser(description = "Sync V2 Colab TPU training metrics to Nginx monitor.")
    parser.add_argument("--session", type = str, default = DEFAULT_SESSION)
    parser.add_argument("--stage-root", type = Path, default = DEFAULT_STAGE_ROOT)
    parser.add_argument("--web-root", type = Path, default = DEFAULT_WEB_ROOT)
    parser.add_argument("--interval", type = float, default = 60.0)
    parser.add_argument("--once", action = "store_true", default = False)
    args = parser.parse_args()

    ensure_static_frontend(args.web_root)
    prev_steps: dict[str, tuple[int, float]] = {}

    if args.once:
        sync_once(
            session = args.session,
            stage_root = args.stage_root,
            web_root = args.web_root,
            prev_steps = prev_steps,
        )
        return

    while True:
        try:
            sync_once(
                session = args.session,
                stage_root = args.stage_root,
                web_root = args.web_root,
                prev_steps = prev_steps,
            )
        except Exception as exc:
            print(f"[MonitorSync WARN] {exc}", flush = True)
        time.sleep(max(15.0, float(args.interval)))


if __name__ == "__main__":
    main()
