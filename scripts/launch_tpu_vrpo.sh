#!/usr/bin/env bash
# One-command resilient Colab TPU training launcher with automatic Google Drive persistence,
# wall-clock time-budget control, custom checkpoint retention, and cross-session recovery.
#
# Usage:
#   bash scripts/launch_tpu_vrpo.sh \
#       [--tpu v5e1|v6e1] [--preset high_throughput_preset|upstream_matched_batch_preset|rapid_update_preset|max_throughput_preset] \
#       [--session doudizhu-tpu] [--experiment-id <id>] [--label vrpo] \
#       [--max-train-hours <H>] [--max-train-minutes <M>] \
#       [--max-checkpoints-to-keep <N>] [--drive-max-checkpoints <N>] \
#       [--monitor-dir <dir>] [--sync-interval-sec 180] [--max-rebuilds 3] [--stop-when-done] \
#       [-- <extra marvel.train overrides>]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${HOME}/.local/bin:${PATH}"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

TPU_TYPE="v5e1"
PRESET="high_throughput_preset"
SESSION="doudizhu-tpu"
EXPERIMENT_ID=""
LABEL="vrpo"
SYNC_INTERVAL="180"
MAX_REBUILDS="3"
MAX_TRAIN_HOURS=""
MAX_TRAIN_MINUTES=""
MAX_CKPTS_KEEP=""
DRIVE_MAX_CKPTS=""
MONITOR_DIR=""
INIT_CKPT=""
TRAIN_MODULE=""
STOP_WHEN_DONE="0"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tpu) TPU_TYPE="$2"; shift 2 ;;
        --preset) PRESET="$2"; shift 2 ;;
        --session|-s) SESSION="$2"; shift 2 ;;
        --experiment-id) EXPERIMENT_ID="$2"; shift 2 ;;
        --label) LABEL="$2"; shift 2 ;;
        --init-checkpoint) INIT_CKPT="$2"; shift 2 ;;
        --train-module) TRAIN_MODULE="$2"; shift 2 ;;
        --sync-interval-sec) SYNC_INTERVAL="$2"; shift 2 ;;
        --max-rebuilds) MAX_REBUILDS="$2"; shift 2 ;;
        --max-train-hours) MAX_TRAIN_HOURS="$2"; shift 2 ;;
        --max-train-minutes) MAX_TRAIN_MINUTES="$2"; shift 2 ;;
        --max-checkpoints-to-keep) MAX_CKPTS_KEEP="$2"; shift 2 ;;
        --drive-max-checkpoints) DRIVE_MAX_CKPTS="$2"; shift 2 ;;
        --monitor-dir) MONITOR_DIR="$2"; shift 2 ;;
        --stop-when-done) STOP_WHEN_DONE="1"; shift ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

CONFIG_FILE="${REPO_ROOT}/configs/tpu_${TPU_TYPE}_vrpo.json"
if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "Error: Config preset file not found: ${CONFIG_FILE}" >&2
    exit 1
fi

mapfile -t PRESET_ARGS < <("${PYTHON_BIN}" -c "
import json, sys
cfg = json.load(open(sys.argv[1]))
for a in cfg[sys.argv[2]]['train_args']:
    print(a)
" "${CONFIG_FILE}" "${PRESET}")

# If a wall-clock time budget was requested and the user did not explicitly specify --total-iterations,
# switch total_iterations to 0 (unbounded) so the preset's default iteration cap does not stop early.
HAS_TIME_BUDGET="0"
if [[ -n "${MAX_TRAIN_HOURS}" || -n "${MAX_TRAIN_MINUTES}" ]]; then
    HAS_TIME_BUDGET="1"
fi
HAS_EXPLICIT_TOTAL_ITERS="0"
for arg in "${EXTRA_ARGS[@]}"; do
    if [[ "${arg}" == "--total-iterations" || "${arg}" == --total-iterations=* ]]; then
        HAS_EXPLICIT_TOTAL_ITERS="1"
    fi
    if [[ "${arg}" == "--max-train-hours" || "${arg}" == --max-train-hours=* || "${arg}" == "--max-train-minutes" || "${arg}" == --max-train-minutes=* ]]; then
        HAS_TIME_BUDGET="1"
    fi
done
if [[ "${HAS_TIME_BUDGET}" == "1" && "${HAS_EXPLICIT_TOTAL_ITERS}" == "0" ]]; then
    EXTRA_ARGS=("--total-iterations" "0" "${EXTRA_ARGS[@]}")
fi

ORCH_ARGS=(
    train
    -s "${SESSION}"
    --tpu "${TPU_TYPE}"
    --label "${LABEL}"
    --sync-interval-sec "${SYNC_INTERVAL}"
    --max-rebuilds "${MAX_REBUILDS}"
)
if [[ -n "${EXPERIMENT_ID}" ]]; then
    ORCH_ARGS+=(--experiment-id "${EXPERIMENT_ID}")
fi
if [[ -n "${INIT_CKPT}" ]]; then
    ORCH_ARGS+=(--init-checkpoint "${INIT_CKPT}")
fi
if [[ -n "${TRAIN_MODULE}" ]]; then
    ORCH_ARGS+=(--train-module "${TRAIN_MODULE}")
fi
if [[ -n "${MAX_TRAIN_HOURS}" ]]; then
    ORCH_ARGS+=(--max-train-hours "${MAX_TRAIN_HOURS}")
fi
if [[ -n "${MAX_TRAIN_MINUTES}" ]]; then
    ORCH_ARGS+=(--max-train-minutes "${MAX_TRAIN_MINUTES}")
fi
if [[ -n "${MAX_CKPTS_KEEP}" ]]; then
    ORCH_ARGS+=(--max-checkpoints-to-keep "${MAX_CKPTS_KEEP}")
fi
if [[ -n "${DRIVE_MAX_CKPTS}" ]]; then
    ORCH_ARGS+=(--drive-max-checkpoints "${DRIVE_MAX_CKPTS}")
fi
if [[ -n "${MONITOR_DIR}" ]]; then
    ORCH_ARGS+=(--monitor-dir "${MONITOR_DIR}")
fi
if [[ "${STOP_WHEN_DONE}" == "1" ]]; then
    ORCH_ARGS+=(--stop-when-done)
fi

cd "${REPO_ROOT}"
echo "[Launch] TPU=${TPU_TYPE} preset=${PRESET} session=${SESSION} config=${CONFIG_FILE}"
exec env PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -u scripts/tpu_orchestrator.py \
    "${ORCH_ARGS[@]}" -- "${PRESET_ARGS[@]}" "${EXTRA_ARGS[@]}"
