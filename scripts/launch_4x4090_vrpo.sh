#!/usr/bin/env bash
# Production 4xRTX 4090 DDP launcher for MARVEL VRPO (Phase 2A optimal profile).
#
# Built-in 4x4090 container NCCL SHM fix (7.06x faster all_reduce vs socket):
#   NCCL_CUMEM_ENABLE=0 restores POSIX /dev/shm mmap SHM (9.40 GB/s busbw vs 1.33 GB/s).
#   OMP_NUM_THREADS=8 avoids 4-rank libgomp spin-wait thrashing (which drops 502 -> 125 g/s at OMP>=12).
#
# Usage examples:
#   # Active 22.77M Safe FP32 peak throughput (646.9 g/s, C=8192, 15.5 GiB/GPU):
#   PRESET=safe_fp32_c8192 bash scripts/launch_4x4090_vrpo.sh \
#     --resume-from /workspace/doudizhu/shared_ckpts/exp009_seg2_swa3.pt --no-resume-optimizer \
#     --logging-dir /workspace/doudizhu/runs/vrpo_phase2b --max-train-hours 4
#
#   # Active 22.77M Safe FP32 fast-feedback (618.9 g/s, C=4096, 15.2 GiB/GPU):
#   PRESET=safe_fp32_c4096 bash scripts/launch_4x4090_vrpo.sh ...
#
#   # Decoupled BF16 Rollout + FP32 Learner (798.5 g/s, 12.3 GiB/GPU; best with clip_coef >= 0.05):
#   PRESET=decoupled_bf16r bash scripts/launch_4x4090_vrpo.sh ...
#
#   # Full BF16 Eager (818.5 g/s, 10.7 GiB/GPU; avoids Inductor BF16 backward instability):
#   PRESET=bf16_eager bash scripts/launch_4x4090_vrpo.sh ...
#
#   # Scaled 58.04M (384/512/8L/8H/4s/2a/3f) Safe FP32 Compiled (278.0 g/s, 14.8 GiB/GPU):
#   PRESET=scale_58m_fp32 bash scripts/launch_4x4090_vrpo.sh ...

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

TORCHRUN_BIN="${TORCHRUN_BIN:-$(command -v torchrun || echo /usr/local/miniconda3/envs/py312/bin/torchrun)}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
PRESET="${PRESET:-safe_fp32_c8192}"

# Optimal 4x4090 container NCCL SHM + thread-affinity environment (verified in Phase 2A).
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
  --algo-name vrpo
  --game-name doudizhu
  --device cuda
  --action-encoder-mode vocab
  --use-sparse-encoding False
  --rollout-streams 2
  --ppo.agent-epoch 2
  --vrpo.aux-epoch 2
  --vrpo.replay-buffer-device cpu
  --vrpo.replay-buffer-compact
  --ddp-gradient-as-bucket-view
  --no-ddp-broadcast-buffers
  --ddp-bucket-cap-mb 50
)

MED_22M_ARCH=(
  --model.architecture v1.3
  --model.history-dim 256
  --model.feature-dim 384
  --model.decoder-layers 6
  --model.decoder-heads 8
  --model.state-layers 4
  --model.action-layers 2
  --model.fuse-layers 2
)

LARGE_58M_ARCH=(
  --model.architecture v1.3
  --model.history-dim 384
  --model.feature-dim 512
  --model.decoder-layers 8
  --model.decoder-heads 8
  --model.state-layers 4
  --model.action-layers 2
  --model.fuse-layers 3
)

case "$PRESET" in
  safe_fp32_c8192)
    PRESET_ARGS=(
      "${MED_22M_ARCH[@]}"
      --amp-dtype none
      --rollout-amp-dtype none
      --optimizer.muon-cast-dtype fp32
      --use-compile
      --compile-backend inductor
      --compile-train-step
      --tpu-seq-buckets 128
      --collect-batch-size 8192
      --rollout-batch-size 4096
      --mini-batches 4
      --grad-accum-steps 8
    )
    ;;
  safe_fp32_c4096)
    PRESET_ARGS=(
      "${MED_22M_ARCH[@]}"
      --amp-dtype none
      --rollout-amp-dtype none
      --optimizer.muon-cast-dtype fp32
      --use-compile
      --compile-backend inductor
      --compile-train-step
      --tpu-seq-buckets 128
      --collect-batch-size 4096
      --rollout-batch-size 4096
      --mini-batches 4
      --grad-accum-steps 4
    )
    ;;
  decoupled_bf16r)
    PRESET_ARGS=(
      "${MED_22M_ARCH[@]}"
      --amp-dtype none
      --rollout-amp-dtype bf16
      --optimizer.muon-cast-dtype fp32
      --use-compile
      --compile-backend inductor
      --compile-train-step
      --tpu-seq-buckets 128
      --collect-batch-size 8192
      --rollout-batch-size 4096
      --mini-batches 4
      --grad-accum-steps 8
    )
    ;;
  bf16_eager)
    PRESET_ARGS=(
      "${MED_22M_ARCH[@]}"
      --amp-dtype bf16
      --rollout-amp-dtype bf16
      --optimizer.muon-cast-dtype bf16
      --no-use-compile
      --cuda-dynamic-seq-slice
      --collect-batch-size 8192
      --rollout-batch-size 4096
      --mini-batches 4
      --grad-accum-steps 8
    )
    ;;
  scale_58m_fp32)
    PRESET_ARGS=(
      "${LARGE_58M_ARCH[@]}"
      --amp-dtype none
      --rollout-amp-dtype none
      --optimizer.muon-cast-dtype fp32
      --use-compile
      --compile-backend inductor
      --compile-train-step
      --tpu-seq-buckets 128
      --collect-batch-size 4096
      --rollout-batch-size 2048
      --mini-batches 4
      --grad-accum-steps 4
    )
    ;;
  scale_58m_bf16)
    PRESET_ARGS=(
      "${LARGE_58M_ARCH[@]}"
      --amp-dtype bf16
      --rollout-amp-dtype bf16
      --optimizer.muon-cast-dtype bf16
      --no-use-compile
      --cuda-dynamic-seq-slice
      --collect-batch-size 4096
      --rollout-batch-size 2048
      --mini-batches 4
      --grad-accum-steps 4
    )
    ;;
  *)
    echo "Unknown PRESET='$PRESET'. Supported: safe_fp32_c8192, safe_fp32_c4096, decoupled_bf16r, bf16_eager, scale_58m_fp32, scale_58m_bf16" >&2
    exit 2
    ;;
esac

echo "[launch_4x4090_vrpo] preset=${PRESET} nproc=${NPROC_PER_NODE} omp=${OMP_NUM_THREADS}"
exec "$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" \
  -m marvel.train "${COMMON_ARGS[@]}" "${PRESET_ARGS[@]}" "$@"
