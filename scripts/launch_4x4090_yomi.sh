#!/usr/bin/env bash
# Production 4xRTX 4090 DDP launcher for Yomi 2.0 BeliefDecoderConcat (Phase 2A optimal profile).
#
# Uses RoPE-preserving CUDA dynamic obs_prefix slicing (`obs_pos_offset`), pinned async H2D,
# `model.no_sync()` micro-batching, fused 1-roundtrip DDP telemetry reduction, and optimal
# 4x4090 POSIX SHM NCCL env.
#
# Presets (via PRESET=...):
#   med_5m_bf16   (default) Active 4.94M BF16 eager: 8,172 roots/s (R=512, mb=1024, 15.3 GiB/GPU).
#   med_5m_fp32   Active 4.94M FP32 high eager: 7,448 roots/s (R=512, mb=512, 11.1 GiB/GPU).
#   large_19m_bf16 Scaled 19.44M (h512/6L/8H/2b + RTG) BF16 eager: 5,525 roots/s (R=512, mb=512, 15.4 GiB/GPU).
#   large_19m_fp32 Scaled 19.44M FP32 high eager: 4,111 roots/s (R=256, mb=256, 10.9 GiB/GPU).
#
# Usage example:
#   PRESET=med_5m_bf16 bash scripts/launch_4x4090_yomi.sh \
#     --policy-checkpoint-path /workspace/doudizhu/shared_ckpts/exp009_seg2_swa3.pt \
#     --resume-from /workspace/doudizhu/shared_ckpts/yomi_exp002_ckpt_15000.pt --no-resume-optimizer \
#     --logging-dir /workspace/doudizhu/runs/yomi_phase2b --max-train-hours 3

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

TORCHRUN_BIN="${TORCHRUN_BIN:-$(command -v torchrun || echo /usr/local/miniconda3/envs/py312/bin/torchrun)}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
PRESET="${PRESET:-med_5m_bf16}"

export NCCL_CUMEM_ENABLE=0
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

COMMON_ARGS=(
  --game-name doudizhu
  --device cuda
  --no-use-compile
  --no-compile-policy
  --cuda-dynamic-seq-slice
  --collect-interval 177
  --ddp-gradient-as-bucket-view
  --no-ddp-broadcast-buffers
)

MED_5M_ARCH=(
  --model.architecture v1.3
  --model.history-dim 256
  --model.decoder-layers 6
  --model.decoder-heads 8
  --model.belief-layers 2
  --model.enable-reward-to-go-head
)

LARGE_19M_ARCH=(
  --model.architecture v1.3
  --model.history-dim 512
  --model.decoder-layers 6
  --model.decoder-heads 8
  --model.belief-layers 2
  --model.enable-reward-to-go-head
)

case "$PRESET" in
  med_5m_bf16)
    PRESET_ARGS=(
      "${MED_5M_ARCH[@]}"
      --amp-dtype bf16
      --optimizer.muon-cast-dtype bf16
      --rollout-batch-size 512
      --cuda-micro-batch-size 1024
    )
    ;;
  med_5m_fp32)
    PRESET_ARGS=(
      "${MED_5M_ARCH[@]}"
      --amp-dtype none
      --optimizer.muon-cast-dtype fp32
      --rollout-batch-size 512
      --cuda-micro-batch-size 512
    )
    ;;
  large_19m_bf16)
    PRESET_ARGS=(
      "${LARGE_19M_ARCH[@]}"
      --amp-dtype bf16
      --optimizer.muon-cast-dtype bf16
      --rollout-batch-size 512
      --cuda-micro-batch-size 512
    )
    ;;
  large_19m_fp32)
    PRESET_ARGS=(
      "${LARGE_19M_ARCH[@]}"
      --amp-dtype none
      --optimizer.muon-cast-dtype fp32
      --rollout-batch-size 256
      --cuda-micro-batch-size 256
    )
    ;;
  *)
    echo "Unknown PRESET='$PRESET'. Supported: med_5m_bf16, med_5m_fp32, large_19m_bf16, large_19m_fp32" >&2
    exit 2
    ;;
esac

echo "[launch_4x4090_yomi] preset=${PRESET} nproc=${NPROC_PER_NODE} omp=${OMP_NUM_THREADS}"
exec "$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" \
  -m yomi.train "${COMMON_ARGS[@]}" "${PRESET_ARGS[@]}" "$@"
