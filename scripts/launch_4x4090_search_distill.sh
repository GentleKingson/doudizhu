#!/usr/bin/env bash
# Production 4xRTX 4090 DDP launcher for MARVEL Distillation (Phase 2A optimal profile).
#
# Supports three modes via MODE=...:
#   MODE=offline         4-GPU DDP Offline Search Teacher distillation (scripts/train_search_distill.py)
#                        BF16 eager default: 7,520.5 samples/s (3.6 GiB/GPU, 0.0001 KL diff vs FP32).
#   MODE=export          4-GPU + 64-vCPU HYB_r2_t092_r3_minp6_b64_beta4 search teacher dataset export
#                        (scripts/export_search_teacher_dataset.py, 8 workers x 8 endgame threads).
#   MODE=online_22m      4-GPU DDP Online distillation (22.77M -> 22.77M, 651.7 g/s BF16 eager).
#   MODE=online_58m      4-GPU DDP Online expansion distillation (22.77M -> 58.04M, 501.9 g/s BF16 eager,
#                        8.7 GiB/GPU; or PASS --use-compile --tpu-seq-buckets 128 for 599.2 g/s).
#
# Usage examples:
#   MODE=offline bash scripts/launch_4x4090_search_distill.sh \
#     --dataset-dir /path/to/search_teacher_300k \
#     --init-checkpoint /workspace/doudizhu/shared_ckpts/exp009_seg2_swa3.pt \
#     --out-dir /workspace/doudizhu/runs/search_distill_300k --epochs 6 --save-checkpoint
#
#   MODE=online_58m bash scripts/launch_4x4090_search_distill.sh \
#     --teacher-checkpoint /workspace/doudizhu/shared_ckpts/exp009_seg2_swa3.pt \
#     --logging-dir /workspace/doudizhu/runs/distill_22m_to_58m --max-train-hours 1.5

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || echo /usr/local/miniconda3/envs/py312/bin/python)}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$(command -v torchrun || echo /usr/local/miniconda3/envs/py312/bin/torchrun)}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MODE="${MODE:-offline}"

export NCCL_CUMEM_ENABLE=0
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

case "$MODE" in
  offline)
    echo "[launch_4x4090_search_distill] mode=offline nproc=${NPROC_PER_NODE} omp=${OMP_NUM_THREADS}"
    exec "$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" \
      scripts/train_search_distill.py \
      --batch-size 256 \
      --grad-accum-steps 1 \
      --amp-dtype bf16 \
      --muon-cast-dtype bf16 \
      --endgame-weight 2.0 \
      --bomb-div-weight 3.0 \
      --num-workers 4 \
      "$@"
    ;;
  offline_fp32)
    echo "[launch_4x4090_search_distill] mode=offline_fp32 nproc=${NPROC_PER_NODE} omp=${OMP_NUM_THREADS}"
    exec "$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" \
      scripts/train_search_distill.py \
      --batch-size 256 \
      --grad-accum-steps 1 \
      --amp-dtype none \
      --muon-cast-dtype fp32 \
      --endgame-weight 2.0 \
      --bomb-div-weight 3.0 \
      --num-workers 4 \
      "$@"
    ;;
  export)
    export OMP_NUM_THREADS="${EXPORT_WORKER_THREADS:-4}"
    export MKL_NUM_THREADS="${EXPORT_WORKER_THREADS:-4}"
    export OPENBLAS_NUM_THREADS="${EXPORT_WORKER_THREADS:-4}"
    echo "[launch_4x4090_search_distill] mode=export workers=8 worker_threads=${EXPORT_WORKER_THREADS:-4} endgame_threads=${EXPORT_ENDGAME_THREADS:-8}"
    exec "$PYTHON_BIN" scripts/export_search_teacher_dataset.py \
      --devices cuda:0,cuda:1,cuda:2,cuda:3 \
      --num-workers 8 \
      --worker-threads "${EXPORT_WORKER_THREADS:-4}" \
      --endgame-threads "${EXPORT_ENDGAME_THREADS:-8}" \
      --batch-size 64 \
      --routine hybrid \
      --midgame-top1-thresh 0.92 \
      --endgame-top1-thresh 0.90 \
      --endgame-min-player-cards 6 \
      --endgame-budget 64 \
      --endgame-beta 4.0 \
      "$@"
    ;;
  online_22m)
    echo "[launch_4x4090_search_distill] mode=online_22m nproc=${NPROC_PER_NODE} omp=${OMP_NUM_THREADS}"
    exec "$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" \
      -m marvel.distill \
      --game-name doudizhu \
      --device cuda \
      --model.architecture v1.3 --model.history-dim 256 --model.feature-dim 384 \
      --model.decoder-layers 6 --model.decoder-heads 8 \
      --model.state-layers 4 --model.action-layers 2 --model.fuse-layers 2 \
      --amp-dtype bf16 --optimizer.muon-cast-dtype bf16 \
      --no-use-compile --cuda-dynamic-seq-slice \
      --action-encoder-mode vocab --use-sparse-encoding False \
      --rollout-streams 2 \
      --collect-batch-size 4096 --rollout-batch-size 2048 \
      --mini-batches 4 --grad-accum-steps 2 --distill-epochs 2 \
      "$@"
    ;;
  online_58m)
    echo "[launch_4x4090_search_distill] mode=online_58m nproc=${NPROC_PER_NODE} omp=${OMP_NUM_THREADS}"
    exec "$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" \
      -m marvel.distill \
      --game-name doudizhu \
      --device cuda \
      --model.architecture v1.3 --model.history-dim 384 --model.feature-dim 512 \
      --model.decoder-layers 8 --model.decoder-heads 8 \
      --model.state-layers 4 --model.action-layers 2 --model.fuse-layers 3 \
      --amp-dtype bf16 --optimizer.muon-cast-dtype bf16 \
      --no-use-compile --cuda-dynamic-seq-slice \
      --action-encoder-mode vocab --use-sparse-encoding False \
      --rollout-streams 2 \
      --collect-batch-size 4096 --rollout-batch-size 2048 \
      --mini-batches 4 --grad-accum-steps 4 --distill-epochs 2 \
      "$@"
    ;;
  *)
    echo "Unknown MODE='$MODE'. Supported: offline, offline_fp32, export, online_22m, online_58m" >&2
    exit 2
    ;;
esac
