#!/usr/bin/env bash
set -euo pipefail

# Route B+ online distillation for L0 Novice ("萌新") on Colab TPU v5e-1 (or CUDA).
# Target: 15% - 20% WP vs BASE_26411, > 90% vs RandomLegal, 100% OMW, <= 1.0 MiB lightweight export.
# Saves dense checkpoints (iter 15, 30, 45, 60, 75, 90, 100) so selection can lock the exact 15%-20% band.

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-tpu}"
TEACHER_CKPT="${TEACHER_CKPT:-${REPO_ROOT}/runs/compshare_4x4090_phase2b_ei/final_ckpts/p2b_ei_champ_swa3_soup.pt}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/runs/release_7tier_p0_p2/l0_novice}"
RUN_NAME="${RUN_NAME:-p2b_tier_l0_novice}"
SEED="${SEED:-20261210}"

# Tunable softness knobs (override via env if secondary calibration pass is needed)
TEACHER_TEMP="${TEACHER_TEMP:-2.3}"
Q_GAP_BETA="${Q_GAP_BETA:-0.75}"
ATTN_WINDOW="${ATTN_WINDOW:-4}"
TOTAL_ITERS="${TOTAL_ITERS:-90}"
CKPT_INTERVAL="${CKPT_INTERVAL:-15}"
MAX_TRAIN_MINUTES="${MAX_TRAIN_MINUTES:-12}"

mkdir -p "${OUT_DIR}"
cd "${REPO_ROOT}"

export WANDB_DISABLED=true

DEVICE_ARGS=()
if [[ "${DEVICE}" == "tpu" ]]; then
  DEVICE_ARGS+=(
    --device tpu
    --amp-dtype bf16
    --optimizer.muon-cast-dtype bf16
    --use-compile
    --collect-batch-size 1024
    --rollout-batch-size 512
    --mini-batches 2
    --grad-accum-steps 4
  )
else
  DEVICE_ARGS+=(
    --device "${DEVICE}"
    --amp-dtype bf16
    --optimizer.muon-cast-dtype bf16
    --no-use-compile
    --cuda-dynamic-seq-slice
    --collect-batch-size 2048
    --rollout-batch-size 1024
    --mini-batches 4
    --grad-accum-steps 2
  )
fi

echo "=== [L0 Novice Distill] Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "  DEVICE=${DEVICE} TEACHER=${TEACHER_CKPT} OUT_DIR=${OUT_DIR}"
echo "  TEACHER_TEMP=${TEACHER_TEMP} Q_GAP_BETA=${Q_GAP_BETA} ATTN_WINDOW=${ATTN_WINDOW} TOTAL_ITERS=${TOTAL_ITERS}"

"${PYTHON_BIN}" -m marvel.distill \
  --teacher-checkpoint "${TEACHER_CKPT}" \
  --game-name doudizhu \
  "${DEVICE_ARGS[@]}" \
  --action-encoder-mode vocab \
  --use-sparse-encoding False \
  --distill-epochs 2 \
  --critic-loss-weight 0 \
  --max-checkpoints-to-keep 0 \
  --run-name "${RUN_NAME}" \
  --logging-dir "${OUT_DIR}" \
  --seed "${SEED}" \
  --total-iterations "${TOTAL_ITERS}" \
  --checkpoint-interval "${CKPT_INTERVAL}" \
  --max-train-minutes "${MAX_TRAIN_MINUTES}" \
  --model.architecture v1.3 \
  --model.history-dim 48 \
  --model.feature-dim 64 \
  --model.decoder-layers 2 \
  --model.decoder-heads 4 \
  --model.state-layers 1 \
  --model.action-layers 1 \
  --model.fuse-layers 1 \
  --model.attention-window "${ATTN_WINDOW}" \
  --model.discard-channel-mask-mode all \
  --teacher-temp "${TEACHER_TEMP}" \
  --q-gap-beta "${Q_GAP_BETA}" \
  --high-conf-thresh 0.90 \
  --high-conf-weight 2.5 \
  --low-conf-thresh 0.65 \
  --low-conf-weight 0.20 \
  --endgame-finish-boost 4.0 \
  --correct-teacher-one-move-win \
  --dagger-start-iteration 15 \
  --dagger-every 2 \
  --greedy-rollout-every 4 \
  --distill-lr 1.5e-3 \
  --distill-min-lr 1.5e-4 \
  --agent-merging-beta 0.94 \
  2>&1 | tee "${OUT_DIR}/train_l0_novice.log"

echo "=== [L0 Novice Distill] Done UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
