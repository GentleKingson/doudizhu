"""Static JSON snapshot generator for the zero-backend Nginx training monitor.

Reads training metrics (``metrics.csv``), launch metadata (``launch_config.json``),
Drive sync manifests (``manifest.json``), and optional live orchestrator heartbeat
state, then atomically writes lightweight static JSON files suitable for direct
serving by Nginx with ``Cache-Control: no-cache``.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATIC_DIR = _REPO_ROOT / "web" / "monitor"
DEFAULT_RUNS_DIR = _REPO_ROOT / "runs" / "drive_stage"
DEFAULT_MONITOR_DIR = _REPO_ROOT / "runs" / "monitor_site"

# Core 6 convergence charts displayed in the focused monitoring dashboard.
PRIMARY_METRIC_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "agent/kl_unif",
        "title": "策略分化度 (KL vs Uniform)",
        "unit": "",
        "color": "#38bdf8",
        "desc": "策略相对均匀随机分布的 KL 散度，稳步上升通常表示策略持续成型",
    },
    {
        "key": "agent/kl_ref",
        "title": "单步策略漂移 (KL vs Ref)",
        "unit": "",
        "color": "#818cf8",
        "desc": "单轮策略更新幅度，稳定在低区间说明 PPO 约束生效",
    },
    {
        "key": "agent/clip_frac",
        "title": "PPO 裁剪比例 (Clip Frac)",
        "unit": "",
        "color": "#f59e0b",
        "desc": "策略梯度触发裁剪的比例，长期过高需留意学习率或步长",
    },
    {
        "key": "critic/qv_lbd_loss",
        "title": "Critic TD(λ) 损失",
        "unit": "",
        "color": "#a78bfa",
        "desc": "价值网络 TD(λ) 拟合误差，衡量优势函数估计质量",
    },
    {
        "key": "statistics/game_steps_mean",
        "title": "平均对局步数 (Game Steps)",
        "unit": "steps",
        "color": "#34d399",
        "desc": "单局平均有效出牌步数，牌力提升时通常会明显下降并趋稳",
    },
    {
        "key": "statistics/return0_mean",
        "title": "地主平均收益 (Return0)",
        "unit": "",
        "color": "#fb7185",
        "desc": "地主座位每局平均得分，用于监控地主/农民角色是否失衡",
    },
)

PRIMARY_METRIC_KEYS: tuple[str, ...] = tuple(spec["key"] for spec in PRIMARY_METRIC_SPECS)

# Core 6 convergence charts for Yomi belief-model training runs (`yomi.train`).
YOMI_METRIC_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "belief_val/nll_loss",
        "title": "验证集 NLL 损失 (Val NLL)",
        "unit": "",
        "color": "#38bdf8",
        "desc": "暗牌自回归信念预测验证集 NLL，目标 < 0.28（越低越准）",
    },
    {
        "key": "belief_val/token_acc",
        "title": "验证集 Token 准确率 (Val Acc)",
        "unit": "",
        "color": "#34d399",
        "desc": "暗牌信念验证集 Token 级准确率，目标 > 0.865（越高越好）",
    },
    {
        "key": "belief_train/nll_loss",
        "title": "训练集 NLL 损失 (Train NLL)",
        "unit": "",
        "color": "#818cf8",
        "desc": "在线自博弈采样批次的信念 NLL 损失",
    },
    {
        "key": "belief_train/token_acc",
        "title": "训练集 Token 准确率 (Train Acc)",
        "unit": "",
        "color": "#2dd4bf",
        "desc": "在线自博弈采样批次的信念 Token 准确率",
    },
    {
        "key": "belief_val/rtg_mae",
        "title": "验证集 RTG MAE",
        "unit": "",
        "color": "#f59e0b",
        "desc": "验证集终局回报预测平均绝对误差（辅助头监控）",
    },
    {
        "key": "belief_train/root_count",
        "title": "每步决策根数 (Root Count)",
        "unit": "roots",
        "color": "#fb7185",
        "desc": "每迭代采集用于信念训练的决策节点数（反映微批填充率）",
    },
)

YOMI_METRIC_KEYS: tuple[str, ...] = tuple(spec["key"] for spec in YOMI_METRIC_SPECS)

# Dedicated playing-strength charts (rendered above core loss curves when present).
STRENGTH_METRIC_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "probe/anchor0_wp",
        "title": "vs BASE_26411 贪心胜率",
        "unit": "%",
        "scale": 100.0,
        "ref_line": 50.0,
        "color": "#34d399",
        "desc": "每 250 iter 对固定外部锚点 BASE_26411 的 1,024 局配对贪心胜率（>50% 即领先）",
    },
    {
        "key": "probe/anchor0_adp",
        "title": "vs BASE_26411 平均分差 (ADP)",
        "unit": "",
        "scale": 1.0,
        "ref_line": 0.0,
        "color": "#2dd4bf",
        "desc": "对 BASE_26411 的角色均值每局得分差（>0 为净胜）",
    },
    {
        "key": "probe/anchor1_wp",
        "title": "vs P2B_CHAMP 贪心胜率",
        "unit": "%",
        "scale": 100.0,
        "ref_line": 50.0,
        "color": "#38bdf8",
        "desc": "对上一代单权重冠军 P2B_EI_CHAMP 的 1,024 局配对贪心胜率（>50% 即超越）",
    },
    {
        "key": "probe/anchor1_adp",
        "title": "vs P2B_CHAMP 平均分差 (ADP)",
        "unit": "",
        "scale": 1.0,
        "ref_line": 0.0,
        "color": "#60a5fa",
        "desc": "对上一代冠军 P2B_EI_CHAMP 的角色均值每局得分差（>0 为净胜）",
    },
    {
        "key": "opponent_pool/role_avg_wp",
        "title": "对手池实时角色均胜率",
        "unit": "%",
        "scale": 100.0,
        "ref_line": 50.0,
        "color": "#f59e0b",
        "desc": "训练中 25% 历史对手池采样对局的角色均胜率（高频连续走势）",
    },
    {
        "key": "opponent_pool/anchor_adp",
        "title": "对手池固定锚点实时 ADP",
        "unit": "",
        "scale": 1.0,
        "ref_line": 0.0,
        "color": "#a78bfa",
        "desc": "训练中命中固定锚点对局的实时角色均分差（高频连续走势）",
    },
)

STRENGTH_METRIC_KEYS: tuple[str, ...] = tuple(str(spec["key"]) for spec in STRENGTH_METRIC_SPECS)

_PROBE_HISTORY_KEYS: tuple[str, ...] = (
    "probe/anchor0_wp",
    "probe/anchor0_adp",
    "probe/anchor0_ll_wp",
    "probe/anchor0_pe_wp",
    "probe/anchor1_wp",
    "probe/anchor1_adp",
    "probe/anchor1_ll_wp",
    "probe/anchor1_pe_wp",
)

_AUX_SUMMARY_KEYS: tuple[str, ...] = (
    "statistics/env_steps_total",
    "statistics/game_steps_total",
    "statistics/env_steps_mean",
    "agent/learning_rate",
    "critic/learning_rate",
    "agent/pg_loss",
    "critic/qv_td1_loss",
    "buffer/replay_buffer_size",
    "probe/anchor0_wp",
    "probe/anchor0_adp",
    "probe/anchor0_ll_wp",
    "probe/anchor0_pe_wp",
    "probe/anchor1_wp",
    "probe/anchor1_adp",
    "probe/anchor1_ll_wp",
    "probe/anchor1_pe_wp",
    "opponent_pool/role_avg_wp",
    "opponent_pool/role_avg_adp",
    "opponent_pool/landlord_wp",
    "opponent_pool/peasant_wp",
    "opponent_pool/anchor_wp",
    "opponent_pool/anchor_adp",
)

_YOMI_AUX_SUMMARY_KEYS: tuple[str, ...] = (
    "belief_train/learning_rate",
    "belief_train/loss",
    "belief_val/loss",
    "belief_train/completed_episodes",
    "belief_train/env_steps",
    "belief_train/rtg_mae",
    "belief_val/rtg_loss",
)

_CKPT_NUM_RE = re.compile(r"^ckpt_(\d+)\.pt$")
_TQDM_RATE_RE = re.compile(r",\s*([0-9]+(?:\.[0-9]+)?)\s*(s/(?:step|it)|(?:step|it)/s)\]")


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text so Nginx never reads a partially written file."""
    dst = Path(path)
    dst.parent.mkdir(parents = True, exist_ok = True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding = "utf-8")
    os.replace(tmp, dst)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically serialize *payload* as compact JSON."""
    atomic_write_text(path, json.dumps(payload, ensure_ascii = False, separators = (",", ":")) + "\n")


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy *src* to *dst* via a sibling temporary file."""
    dst = Path(dst)
    dst.parent.mkdir(parents = True, exist_ok = True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _safe_float(raw: Any) -> float | None:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def downsample_series(
    steps: Sequence[int],
    values: Sequence[float],
    *,
    max_points: int = 1500,
    keep_tail: int = 16,
) -> tuple[list[int], list[float]]:
    """Extrema-preserving bucketed downsampling for long 24h-48h runs.

    - Returns exact points untouched when ``len(steps) <= max_points``.
    - Always preserves index ``0`` and the newest ``keep_tail`` points verbatim.
    - For the middle span, emits ``(min, max)`` per bucket in chronological order so
      both sharp loss spikes and overall trends stay visually faithful while capping
      JSON payload size (<150 KB even at 75,000+ iterations).
    """
    n = min(len(steps), len(values))
    if n == 0:
        return [], []
    limit = max(32, int(max_points))
    if n <= limit:
        return [int(steps[i]) for i in range(n)], [float(values[i]) for i in range(n)]

    tail_n = min(max(1, int(keep_tail)), max(1, limit // 4), n - 1)
    head_end = 1
    tail_start = n - tail_n
    mid_len = tail_start - head_end
    budget_mid = max(2, limit - head_end - tail_n)
    num_buckets = max(1, budget_mid // 2)

    out_steps: list[int] = [int(steps[0])]
    out_vals: list[float] = [float(values[0])]

    for b in range(num_buckets):
        lo = head_end + (b * mid_len) // num_buckets
        hi = head_end + ((b + 1) * mid_len) // num_buckets
        if hi <= lo:
            continue
        min_idx = lo
        max_idx = lo
        min_v = float(values[lo])
        max_v = min_v
        for i in range(lo + 1, hi):
            v = float(values[i])
            if v < min_v:
                min_v = v
                min_idx = i
            if v > max_v:
                max_v = v
                max_idx = i
        if min_idx == max_idx:
            out_steps.append(int(steps[min_idx]))
            out_vals.append(min_v)
        elif min_idx < max_idx:
            out_steps.append(int(steps[min_idx]))
            out_vals.append(min_v)
            out_steps.append(int(steps[max_idx]))
            out_vals.append(max_v)
        else:
            out_steps.append(int(steps[max_idx]))
            out_vals.append(max_v)
            out_steps.append(int(steps[min_idx]))
            out_vals.append(min_v)

    for i in range(tail_start, n):
        out_steps.append(int(steps[i]))
        out_vals.append(float(values[i]))
    return out_steps, out_vals


def parse_metrics_csv(
    csv_path: Path,
    *,
    tracked_keys: Sequence[str] = PRIMARY_METRIC_KEYS,
    summary_keys: Sequence[str] = _AUX_SUMMARY_KEYS,
) -> dict[str, Any]:
    """Parse long-format ``step,key,value`` metrics.csv into per-metric series + latest summary."""
    tracked_set = set(tracked_keys)
    all_interest = tracked_set | set(summary_keys)

    series_by_key: dict[str, dict[int, float]] = {k: {} for k in tracked_keys}
    latest_values: dict[str, tuple[int, float]] = {}
    max_step = 0
    nonfinite_count = 0

    if not csv_path.is_file():
        return {
            "series": {k: ([], []) for k in tracked_keys},
            "latest": {},
            "max_step": 0,
            "nonfinite_count": 0,
        }

    with csv_path.open("r", encoding = "utf-8", errors = "replace", newline = "") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_key = row.get("key")
            if not raw_key or raw_key not in all_interest:
                continue
            raw_step = row.get("step")
            if raw_step is None:
                continue
            try:
                step = int(float(raw_step))
            except (TypeError, ValueError):
                continue
            if step <= 0:
                continue
            if step > max_step:
                max_step = step
            val = _safe_float(row.get("value"))
            if val is None:
                nonfinite_count += 1
                continue
            if raw_key in tracked_set:
                series_by_key[raw_key][step] = val
            prev = latest_values.get(raw_key)
            if prev is None or step >= prev[0]:
                latest_values[raw_key] = (step, val)

    ordered_series: dict[str, tuple[list[int], list[float]]] = {}
    for k in tracked_keys:
        kv = series_by_key[k]
        if kv:
            sorted_steps = sorted(kv.keys())
            ordered_series[k] = (sorted_steps, [kv[s] for s in sorted_steps])
        else:
            ordered_series[k] = ([], [])

    return {
        "series": ordered_series,
        "latest": {k: v for k, (_, v) in latest_values.items()},
        "max_step": max_step,
        "nonfinite_count": nonfinite_count,
    }


def _parse_arg_value(args: Sequence[str], flag: str) -> str | None:
    val: str | None = None
    i = 0
    while i < len(args):
        tok = str(args[i])
        if tok == flag and i + 1 < len(args):
            val = str(args[i + 1])
            i += 2
            continue
        if tok.startswith(f"{flag}="):
            val = tok.split("=", 1)[1]
        i += 1
    return val


def _extract_recent_iter_sec_from_log(log_path: Path) -> float | None:
    """Extract median of recent steady-state ``s/step`` values from ``train.log`` tqdm lines."""
    if not log_path.is_file():
        return None
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if size > 65536:
                fh.seek(size - 65536)
            tail_text = fh.read().decode("utf-8", errors = "replace")
    except OSError:
        return None

    matches = _TQDM_RATE_RE.findall(tail_text)
    if not matches:
        return None
    # Skip the very first sample if multiple exist because iter 1 includes cold XLA compilation.
    vals: list[float] = []
    for num_s, unit in matches:
        v = float(num_s)
        if v <= 0.0:
            continue
        vals.append(v if unit.startswith("s/") else (1.0 / v))
    if not vals:
        return None
    steady = vals[1:] if len(vals) > 2 else vals
    recent = steady[-8:]
    recent.sort()
    return recent[len(recent) // 2]


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _latest_checkpoint_info(exp_dir: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    ckpts_map = manifest.get("checkpoints", {}) if isinstance(manifest.get("checkpoints"), Mapping) else {}
    pruned_map = (
        manifest.get("pruned_checkpoints", {}) if isinstance(manifest.get("pruned_checkpoints"), Mapping) else {}
    )
    best_step = 0
    best_name: str | None = None

    for name in ckpts_map.keys():
        m = _CKPT_NUM_RE.match(str(name))
        if m:
            step = int(m.group(1))
            if step > best_step:
                best_step = step
                best_name = str(name)

    local_ckpt_dir = exp_dir / "checkpoints"
    local_count = 0
    if local_ckpt_dir.is_dir():
        for p in local_ckpt_dir.iterdir():
            if not p.is_file():
                continue
            m = _CKPT_NUM_RE.match(p.name)
            if m:
                local_count += 1
                step = int(m.group(1))
                if step > best_step:
                    best_step = step
                    best_name = p.name

    return {
        "latest_name": best_name,
        "latest_step": best_step,
        "drive_synced_count": len(ckpts_map),
        "drive_pruned_count": len(pruned_map),
        "local_count": local_count,
    }


def _shorten_gpu_name(raw_name: str) -> str:
    name = str(raw_name).strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name or "GPU"


def _query_nvidia_gpus() -> list[dict[str, Any]]:
    """Query live NVIDIA GPU telemetry via nvidia-smi (best-effort, fast, read-only)."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output = True,
            text = True,
            timeout = 2.0,
            check = False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        idx_f = _safe_float(parts[0])
        util_f = _safe_float(parts[2])
        mem_used_f = _safe_float(parts[3])
        mem_tot_f = _safe_float(parts[4])
        temp_f = _safe_float(parts[5])
        pwr_f = _safe_float(parts[6])
        pwr_lim_f = _safe_float(parts[7])
        raw_name = parts[1]
        gpus.append({
            "index": int(idx_f) if idx_f is not None else len(gpus),
            "name": raw_name,
            "short_name": _shorten_gpu_name(raw_name),
            "util_pct": round(util_f, 1) if util_f is not None else None,
            "vram_used_mib": round(mem_used_f, 1) if mem_used_f is not None else None,
            "vram_total_mib": round(mem_tot_f, 1) if mem_tot_f is not None else None,
            "temp_c": round(temp_f, 1) if temp_f is not None else None,
            "power_w": round(pwr_f, 1) if pwr_f is not None else None,
            "power_limit_w": round(pwr_lim_f, 1) if pwr_lim_f is not None else None,
        })
    return gpus


def _discover_live_process_for_exp(exp_dir: Path) -> dict[str, Any] | None:
    """Detect a live local training process writing to *exp_dir* via Linux /proc."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    try:
        resolved_target = str(exp_dir.resolve())
    except OSError:
        resolved_target = str(exp_dir)
    raw_target = str(exp_dir)

    launcher_argv: list[str] | None = None
    worker_argv: list[str] | None = None
    worker_pids: list[int] = []
    started_candidates: list[float] = []

    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        cmdline_path = entry / "cmdline"
        try:
            raw = cmdline_path.read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        argv = [tok for tok in raw.decode("utf-8", errors = "replace").split("\x00") if tok]
        if not argv:
            continue
        joined = " ".join(argv)
        if "marvel.train" not in joined and "yomi.train" not in joined:
            continue
        log_dir = _parse_arg_value(argv, "--logging-dir")
        if not log_dir:
            continue
        try:
            log_resolved = str(Path(log_dir).resolve())
        except OSError:
            log_resolved = log_dir
        if log_resolved != resolved_target and log_dir.rstrip("/") != raw_target.rstrip("/"):
            continue
        try:
            started_candidates.append(float(entry.stat().st_ctime))
        except OSError:
            pass
        if any("torchrun" in tok for tok in argv[:3]):
            launcher_argv = argv
        else:
            worker_pids.append(int(entry.name))
            if worker_argv is None:
                worker_argv = argv

    chosen_argv = launcher_argv or worker_argv
    if chosen_argv is None:
        return None

    nproc_raw = _parse_arg_value(chosen_argv, "--nproc_per_node") or _parse_arg_value(chosen_argv, "--nproc-per-node")
    nproc = int(nproc_raw) if (nproc_raw and nproc_raw.isdigit()) else 0
    world_size = max(nproc, len(worker_pids), 1)
    return {
        "argv": chosen_argv,
        "world_size": world_size,
        "started_at_unix": min(started_candidates) if started_candidates else None,
    }


def _format_precision_label(amp_dtype: str, rollout_amp_dtype: str | None = None) -> str:
    norm = str(amp_dtype or "").strip().lower()
    if norm in {"none", "fp32", "float32", ""}:
        base = "FP32"
    elif norm in {"bf16", "bfloat16"}:
        base = "BF16"
    elif norm in {"fp16", "float16"}:
        base = "FP16"
    else:
        base = norm.upper()

    r_norm = str(rollout_amp_dtype or "").strip().lower()
    if r_norm and r_norm not in {"auto", norm}:
        if r_norm in {"bf16", "bfloat16"} and base == "FP32":
            return "FP32 / BF16-Rollout"
        if r_norm in {"fp16", "float16"} and base == "FP32":
            return "FP32 / FP16-Rollout"
    return base


def _find_metrics_csv(exp_dir: Path) -> Path:
    for candidate in (exp_dir / "logs" / "metrics.csv", exp_dir / "metrics.csv"):
        if candidate.is_file():
            return candidate
    return exp_dir / "logs" / "metrics.csv"


def _find_train_log(exp_dir: Path) -> Path:
    for candidate in (exp_dir / "logs" / "train.log", exp_dir / "train.log"):
        if candidate.is_file():
            return candidate
    # Fallback for direct launcher logs placed in runs/ (e.g. runs/p2b_vrpo.log)
    parent = exp_dir.parent
    if parent.is_dir():
        candidates = sorted(parent.glob("*.log"), key = lambda p: p.stat().st_mtime, reverse = True)
        for log_path in candidates[:8]:
            try:
                size = log_path.stat().st_size
                with log_path.open("rb") as fh:
                    if size > 131072:
                        fh.seek(size - 131072)
                    tail = fh.read().decode("utf-8", errors = "replace")
            except OSError:
                continue
            if exp_dir.name in tail and _TQDM_RATE_RE.search(tail):
                return log_path
    return exp_dir / "logs" / "train.log"


def build_experiment_snapshot(
    exp_dir: Path,
    *,
    live_state: Mapping[str, Any] | None = None,
    max_points: int = 1500,
    host_gpus: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a complete self-contained JSON payload for one experiment directory."""
    exp_dir = Path(exp_dir)
    exp_id = exp_dir.name
    launch_cfg = _read_json_if_exists(exp_dir / "launch_config.json")
    manifest = _read_json_if_exists(exp_dir / "manifest.json")
    metrics_csv = _find_metrics_csv(exp_dir)
    train_log = _find_train_log(exp_dir)
    live_proc = _discover_live_process_for_exp(exp_dir) if live_state is None else None

    is_yomi = (
        str(launch_cfg.get("train_module") or "").strip().lower() == "yomi.train"
        or exp_id.lower().startswith("yomi_")
        or (live_proc is not None and "yomi.train" in " ".join(live_proc["argv"]))
    )
    metric_specs = YOMI_METRIC_SPECS if is_yomi else PRIMARY_METRIC_SPECS
    metric_keys = YOMI_METRIC_KEYS if is_yomi else PRIMARY_METRIC_KEYS
    aux_keys = _YOMI_AUX_SUMMARY_KEYS if is_yomi else _AUX_SUMMARY_KEYS
    extra_tracked = () if is_yomi else tuple(dict.fromkeys((*STRENGTH_METRIC_KEYS, *_PROBE_HISTORY_KEYS)))
    all_tracked = tuple(dict.fromkeys((*metric_keys, *extra_tracked)))

    parsed = parse_metrics_csv(metrics_csv, tracked_keys = all_tracked, summary_keys = aux_keys)
    raw_train_args = [str(a) for a in launch_cfg.get("train_args", [])] if isinstance(launch_cfg.get("train_args"), list) else []
    if not raw_train_args and live_proc is not None:
        raw_train_args = list(live_proc["argv"])

    device_arg = str(_parse_arg_value(raw_train_args, "--device") or launch_cfg.get("device") or "").strip().lower()
    has_explicit_tpu = bool(launch_cfg.get("tpu_type")) or bool((live_state or {}).get("tpu_type"))
    exp_lower = exp_id.lower()
    exp_looks_tpu = any(tok in exp_lower for tok in ("tpu", "v5e", "v6e"))
    exp_looks_cuda = any(tok in exp_lower for tok in ("4090", "3090", "5090", "rtx", "cuda", "a100", "h100", "gpu"))

    gpus = list(host_gpus) if host_gpus is not None else _query_nvidia_gpus()
    if device_arg.startswith("cuda") or exp_looks_cuda:
        device_backend = "cuda"
    elif has_explicit_tpu or exp_looks_tpu or "tpu" in device_arg:
        device_backend = "tpu"
    elif gpus:
        device_backend = "cuda"
    else:
        device_backend = "tpu"

    if is_yomi:
        collect_batch_size = int(_parse_arg_value(raw_train_args, "--rollout-batch-size") or 128)
        algo_name = "yomi"
    else:
        parsed_cbs = _parse_arg_value(raw_train_args, "--collect-batch-size")
        if parsed_cbs is not None:
            collect_batch_size = int(parsed_cbs)
        else:
            collect_batch_size = 4096 if (device_backend == "cuda" and "4x" in exp_lower) else 1024
        algo_name = str(_parse_arg_value(raw_train_args, "--algo-name") or "vrpo")
    total_iterations = int(_parse_arg_value(raw_train_args, "--total-iterations") or 0)

    default_amp = "none" if device_backend == "cuda" else "bf16"
    amp_dtype = str(_parse_arg_value(raw_train_args, "--amp-dtype") or default_amp)
    rollout_amp_dtype = _parse_arg_value(raw_train_args, "--rollout-amp-dtype")
    precision_label = _format_precision_label(amp_dtype, rollout_amp_dtype)

    world_size = int(
        launch_cfg.get("world_size")
        or (live_proc["world_size"] if live_proc is not None else 0)
        or (len(gpus) if device_backend == "cuda" and gpus else 1)
    )

    if device_backend == "cuda":
        if gpus:
            short_gpu = str(gpus[0].get("short_name") or _shorten_gpu_name(str(gpus[0].get("name") or "GPU")))
            gpu_cnt = max(world_size, len(gpus)) if live_proc is None else world_size
            accelerator = f"{gpu_cnt}×{short_gpu}" if gpu_cnt > 1 else short_gpu
        else:
            accelerator = f"{world_size}×RTX GPU" if world_size > 1 else "RTX GPU"
        tpu_type = str(launch_cfg.get("accelerator") or accelerator)
    else:
        tpu_type = str(launch_cfg.get("tpu_type") or "v5e1")
        accelerator = f"TPU {tpu_type}"

    host_name = str(launch_cfg.get("host") or (socket.gethostname() if device_backend == "cuda" else ""))
    session_name = str(launch_cfg.get("session") or (host_name if device_backend == "cuda" else ""))
    rebuild_index = int(launch_cfg.get("rebuild_index") or 0)

    max_train_seconds = float(launch_cfg.get("max_train_seconds") or 0.0)
    if max_train_seconds <= 0.0:
        h = _safe_float(_parse_arg_value(raw_train_args, "--max-train-hours")) or 0.0
        m = _safe_float(_parse_arg_value(raw_train_args, "--max-train-minutes")) or 0.0
        max_train_seconds = max(0.0, h * 3600.0 + m * 60.0)

    local_max_ckpts = int(
        launch_cfg.get("local_max_checkpoints")
        or _parse_arg_value(raw_train_args, "--max-checkpoints-to-keep")
        or 0
    )
    drive_max_ckpts = int(launch_cfg.get("drive_max_checkpoints") or local_max_ckpts or 0)

    iter_sec = _extract_recent_iter_sec_from_log(train_log)
    games_per_sec = (float(collect_batch_size) / iter_sec) if (iter_sec and iter_sec > 0.0) else None

    ckpt_info = _latest_checkpoint_info(exp_dir, manifest)

    # Determine status & timestamps
    now_unix = time.time()
    status = "COMPLETED"
    started_at_unix = _safe_float(launch_cfg.get("started_at_unix"))
    updated_at_unix = _safe_float(manifest.get("updated_at_unix"))
    if updated_at_unix is None:
        mtimes = [p.stat().st_mtime for p in (metrics_csv, train_log, exp_dir) if p.exists()]
        updated_at_unix = max(mtimes) if mtimes else now_unix

    remaining_budget_sec: float | None = None
    heartbeat_at_unix: float | None = None

    if live_state:
        status = str(live_state.get("status") or "RUNNING").upper()
        if live_state.get("session"):
            session_name = str(live_state["session"])
        if live_state.get("tpu_type"):
            tpu_type = str(live_state["tpu_type"])
            if device_backend == "tpu":
                accelerator = f"TPU {tpu_type}"
        if live_state.get("accelerator"):
            accelerator = str(live_state["accelerator"])
        if live_state.get("rebuild_index") is not None:
            rebuild_index = int(live_state["rebuild_index"])
        if live_state.get("max_train_seconds") is not None:
            max_train_seconds = float(live_state["max_train_seconds"])
        if live_state.get("remaining_budget_sec") is not None:
            remaining_budget_sec = max(0.0, float(live_state["remaining_budget_sec"]))
        if live_state.get("local_max_checkpoints") is not None:
            local_max_ckpts = int(live_state["local_max_checkpoints"])
        if live_state.get("drive_max_checkpoints") is not None:
            drive_max_ckpts = int(live_state["drive_max_checkpoints"])
        if live_state.get("iter_sec") is not None and float(live_state["iter_sec"]) > 0:
            iter_sec = float(live_state["iter_sec"])
            games_per_sec = float(collect_batch_size) / iter_sec
        if live_state.get("games_per_sec") is not None and float(live_state["games_per_sec"]) > 0:
            games_per_sec = float(live_state["games_per_sec"])
        if live_state.get("heartbeat_at_unix") is not None:
            heartbeat_at_unix = float(live_state["heartbeat_at_unix"])
            updated_at_unix = max(updated_at_unix, heartbeat_at_unix)
        if live_state.get("started_at_unix") is not None:
            started_at_unix = float(live_state["started_at_unix"])
    elif live_proc is not None:
        status = "RUNNING"
        heartbeat_at_unix = now_unix
        if started_at_unix is None and live_proc.get("started_at_unix") is not None:
            started_at_unix = float(live_proc["started_at_unix"])
        if max_train_seconds > 0.0 and started_at_unix is not None:
            remaining_budget_sec = max(0.0, max_train_seconds - max(0.0, now_unix - started_at_unix))

    current_step = int(parsed["max_step"])
    if iter_sec is None and started_at_unix is not None and current_step > 1:
        elapsed_run = max(0.0, updated_at_unix - started_at_unix)
        if elapsed_run > 0.0:
            iter_sec = elapsed_run / float(current_step)
            games_per_sec = float(collect_batch_size) / iter_sec

    total_games = current_step * collect_batch_size
    env_steps_total = int(parsed["latest"].get("statistics/env_steps_total", 0.0))

    gpu_telemetry = [dict(g) for g in gpus] if (device_backend == "cuda" and gpus) else []

    charts: dict[str, dict[str, Any]] = {}
    for spec in metric_specs:
        key = spec["key"]
        raw_steps, raw_vals = parsed["series"][key]
        ds_steps, ds_vals = downsample_series(raw_steps, raw_vals, max_points = max_points)
        charts[key] = {
            "key": key,
            "title": spec["title"],
            "unit": spec["unit"],
            "color": spec["color"],
            "desc": spec["desc"],
            "raw_count": len(raw_steps),
            "steps": ds_steps,
            "values": [round(v, 6) for v in ds_vals],
            "latest": round(raw_vals[-1], 6) if raw_vals else None,
            "min": round(min(raw_vals), 6) if raw_vals else None,
            "max": round(max(raw_vals), 6) if raw_vals else None,
        }

    strength_charts: dict[str, dict[str, Any]] = {}
    strength_metric_order: list[str] = []
    probe_history: list[dict[str, Any]] = []
    if not is_yomi:
        for spec in STRENGTH_METRIC_SPECS:
            key = str(spec["key"])
            raw_steps, raw_vals = parsed["series"].get(key, ([], []))
            if not raw_steps:
                continue
            scale = float(spec.get("scale", 1.0))
            scaled_vals = [v * scale for v in raw_vals]
            ds_steps, ds_vals = downsample_series(raw_steps, scaled_vals, max_points = max_points)
            strength_metric_order.append(key)
            strength_charts[key] = {
                "key": key,
                "title": spec["title"],
                "unit": spec["unit"],
                "color": spec["color"],
                "desc": spec["desc"],
                "ref_line": spec.get("ref_line"),
                "raw_count": len(raw_steps),
                "steps": ds_steps,
                "values": [round(v, 4) for v in ds_vals],
                "latest": round(scaled_vals[-1], 4) if scaled_vals else None,
                "min": round(min(scaled_vals), 4) if scaled_vals else None,
                "max": round(max(scaled_vals), 4) if scaled_vals else None,
            }

        # Build chronological greedy probe history table (including LL / PE breakdown)
        probe_by_step: dict[int, dict[str, Any]] = {}
        for pkey in _PROBE_HISTORY_KEYS:
            short_k = pkey.split("/", 1)[1]
            p_steps, p_vals = parsed["series"].get(pkey, ([], []))
            for st_i, val_i in zip(p_steps, p_vals):
                row = probe_by_step.setdefault(int(st_i), {"step": int(st_i)})
                row[short_k] = round(float(val_i), 5)
        probe_history = [probe_by_step[s] for s in sorted(probe_by_step.keys())]

    summary = {
        "experiment_id": exp_id,
        "status": status,
        "algo_name": algo_name,
        "amp_dtype": amp_dtype,
        "precision_label": precision_label,
        "device_backend": device_backend,
        "accelerator": accelerator,
        "world_size": world_size,
        "host": host_name,
        "tpu_type": tpu_type,
        "session": session_name,
        "rebuild_index": rebuild_index,
        "current_step": current_step,
        "total_iterations": total_iterations,
        "collect_batch_size": collect_batch_size,
        "total_games": total_games,
        "env_steps_total": env_steps_total,
        "iter_sec": round(iter_sec, 4) if iter_sec is not None else None,
        "games_per_sec": round(games_per_sec, 2) if games_per_sec is not None else None,
        "max_train_seconds": round(max_train_seconds, 2),
        "remaining_budget_sec": round(remaining_budget_sec, 2) if remaining_budget_sec is not None else None,
        "started_at_unix": started_at_unix,
        "updated_at_unix": updated_at_unix,
        "heartbeat_at_unix": heartbeat_at_unix,
        "nonfinite_count": int(parsed["nonfinite_count"]),
        "gpu_telemetry": gpu_telemetry,
        "checkpoints": {
            **ckpt_info,
            "local_max_keep": local_max_ckpts,
            "drive_max_keep": drive_max_ckpts,
            "drive_folder_id": manifest.get("experiment_folder_id"),
        },
        "latest_metrics": {k: round(v, 6) for k, v in parsed["latest"].items()},
    }

    return {
        "schema_version": 1,
        "generated_at_unix": now_unix,
        "summary": summary,
        "metric_order": list(metric_keys),
        "charts": charts,
        "strength_metric_order": strength_metric_order,
        "strength_charts": strength_charts,
        "probe_history": probe_history,
    }


def _status_sort_rank(status: str) -> int:
    s = str(status).upper()
    if s == "RUNNING":
        return 0
    if s == "REBUILDING":
        return 1
    return 2


def ensure_static_frontend(output_dir: Path, *, static_dir: Path = DEFAULT_STATIC_DIR) -> None:
    """Copy static frontend assets (``index.html``) into *output_dir* atomically."""
    src_index = Path(static_dir) / "index.html"
    if not src_index.is_file():
        raise FileNotFoundError(f"Monitor frontend template not found: {src_index}")
    atomic_copy_file(src_index, Path(output_dir) / "index.html")


def build_monitor_site(
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    output_dir: Path = DEFAULT_MONITOR_DIR,
    live_states: Mapping[str, Mapping[str, Any]] | None = None,
    static_dir: Path = DEFAULT_STATIC_DIR,
    max_points: int = 1500,
) -> dict[str, Any]:
    """Scan *runs_dir*, write per-experiment JSON + ``index.json`` and copy frontend into *output_dir*."""
    runs_path = Path(runs_dir)
    out_path = Path(output_dir)
    exp_json_dir = out_path / "data" / "experiments"
    exp_json_dir.mkdir(parents = True, exist_ok = True)

    ensure_static_frontend(out_path, static_dir = static_dir)

    live_map = dict(live_states or {})
    host_gpus = _query_nvidia_gpus()
    summaries: list[dict[str, Any]] = []

    if runs_path.is_dir():
        for child in sorted(runs_path.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            has_data = (
                _find_metrics_csv(child).is_file()
                or (child / "manifest.json").is_file()
                or (child / "launch_config.json").is_file()
                or child.name in live_map
            )
            if not has_data:
                continue
            snap = build_experiment_snapshot(
                child,
                live_state = live_map.get(child.name),
                max_points = max_points,
                host_gpus = host_gpus,
            )
            atomic_write_json(exp_json_dir / f"{child.name}.json", snap)
            summaries.append(snap["summary"])

    summaries.sort(
        key = lambda item: (_status_sort_rank(item.get("status", "")), -(item.get("updated_at_unix") or 0.0))
    )
    index_payload = {
        "schema_version": 1,
        "generated_at_unix": time.time(),
        "experiment_count": len(summaries),
        "active_experiment_id": summaries[0]["experiment_id"] if summaries else None,
        "experiments": summaries,
    }
    atomic_write_json(out_path / "data" / "index.json", index_payload)
    return index_payload


def update_experiment_snapshot(
    *,
    exp_dir: Path,
    output_dir: Path = DEFAULT_MONITOR_DIR,
    live_state: Mapping[str, Any] | None = None,
    static_dir: Path = DEFAULT_STATIC_DIR,
    max_points: int = 1500,
) -> dict[str, Any]:
    """Fast incremental update for one active experiment during orchestrator heartbeats.

    Updates ``data/experiments/<exp_id>.json`` and merges its summary into ``data/index.json``
    atomically without rescanning every historical experiment on every 15-30s tick.
    """
    out_path = Path(output_dir)
    exp_json_dir = out_path / "data" / "experiments"
    exp_json_dir.mkdir(parents = True, exist_ok = True)

    if not (out_path / "index.html").is_file():
        ensure_static_frontend(out_path, static_dir = static_dir)

    snap = build_experiment_snapshot(exp_dir, live_state = live_state, max_points = max_points)
    summary = snap["summary"]
    exp_id = summary["experiment_id"]
    atomic_write_json(exp_json_dir / f"{exp_id}.json", snap)

    index_path = out_path / "data" / "index.json"
    existing_index = _read_json_if_exists(index_path)
    existing_exps = existing_index.get("experiments", []) if isinstance(existing_index.get("experiments"), list) else []
    by_id: dict[str, dict[str, Any]] = {
        str(item["experiment_id"]): item
        for item in existing_exps
        if isinstance(item, dict) and item.get("experiment_id")
    }
    by_id[exp_id] = summary
    merged = sorted(
        by_id.values(),
        key = lambda item: (_status_sort_rank(item.get("status", "")), -(item.get("updated_at_unix") or 0.0)),
    )
    index_payload = {
        "schema_version": 1,
        "generated_at_unix": time.time(),
        "experiment_count": len(merged),
        "active_experiment_id": exp_id if summary["status"] in {"RUNNING", "REBUILDING"} else (merged[0]["experiment_id"] if merged else None),
        "experiments": merged,
    }
    atomic_write_json(index_path, index_payload)
    return snap


__all__ = [
    "DEFAULT_MONITOR_DIR",
    "DEFAULT_RUNS_DIR",
    "DEFAULT_STATIC_DIR",
    "PRIMARY_METRIC_KEYS",
    "PRIMARY_METRIC_SPECS",
    "atomic_copy_file",
    "atomic_write_json",
    "atomic_write_text",
    "build_experiment_snapshot",
    "build_monitor_site",
    "downsample_series",
    "ensure_static_frontend",
    "parse_metrics_csv",
    "update_experiment_snapshot",
]
