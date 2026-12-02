#!/usr/bin/env bash
# One-command resilient Colab TPU training launcher with automatic Google Drive persistence & recovery.
#
# Usage:
#   bash scripts/launch_tpu_vrpo.sh [--tpu v5e1|v6e1] [--preset high_throughput_preset|upstream_matched_batch_preset] \
#       [--session doudizhu-tpu] [--experiment-id <id>] [--label vrpo] [--sync-interval-sec 180] [--stop-when-done] \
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
STOP_WHEN_DONE="0"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tpu) TPU_TYPE="$2"; shift 2 ;;
        --preset) PRESET="$2"; shift 2 ;;
        --session|-s) SESSION="$2"; shift 2 ;;
        --experiment-id) EXPERIMENT_ID="$2"; shift 2 ;;
        --label) LABEL="$2"; shift 2 ;;
        --sync-interval-sec) SYNC_INTERVAL="$2"; shift 2 ;;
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

ORCH_ARGS=(
    train
    -s "${SESSION}"
    --tpu "${TPU_TYPE}"
    --label "${LABEL}"
    --sync-interval-sec "${SYNC_INTERVAL}"
)
if [[ -n "${EXPERIMENT_ID}" ]]; then
    ORCH_ARGS+=(--experiment-id "${EXPERIMENT_ID}")
fi
if [[ "${STOP_WHEN_DONE}" == "1" ]]; then
    ORCH_ARGS+=(--stop-when-done)
fi

cd "${REPO_ROOT}"
echo "[Launch] TPU=${TPU_TYPE} preset=${PRESET} session=${SESSION} config=${CONFIG_FILE}"
exec env PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -u scripts/tpu_orchestrator.py \
    "${ORCH_ARGS[@]}" -- "${PRESET_ARGS[@]}" "${EXTRA_ARGS[@]}"
