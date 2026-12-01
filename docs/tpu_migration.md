# Native TorchTPU Migration & Operations Guide (`doudizhu`)

This guide documents how to train, evaluate, persist, and recover DouDiZhu MARVEL (`vrpo` / `ippo`) and Yomi models on **Google Colab TPU (`v6e-1` / `v5e-1`)** using native **TorchTPU (`torch_tpu`)**, while preserving full **CPU** and **CUDA** compatibility and `strict=True` checkpoint portability.

## Architecture Overview

1. **Native TorchTPU Device & Runtime (`marvel/device.py`, `marvel/runtime/compilation.py`, `marvel/runtime/distributed.py`)**:
   - Uses PyTorch PrivateUse1 `tpu` backend (`import torch_tpu`) and `torch.accelerator.*` APIs (`torch_tpu >= 0.2.0`).
   - Auto-selects `torch.compile(backend="tpu", dynamic=False)`, TPU-safe primitive Huber losses (`marvel/training/losses.py`, `yomi/training/loss.py`), and host CPU compact replay buffer (`--vrpo.replay-buffer-device cpu --vrpo.replay-buffer-compact`).
   - Saves device-agnostic CPU-tensor checkpoints with zero schema changes (`strict=True` across TPU, CUDA, x86_64 CPU, and ARM64 CPU).

2. **Key TPU Performance Optimizations (O1–O14)**:
   - **Static-shape Action-Vocab Bilinear Encoder** (`marvel/model/action_vocab.py`): replaces dynamic `.nonzero()` sparse encoding with an exact finite 1,081-tuple DouDiZhu action vocabulary + CPU NumPy `int16` ID lookup (`avail_action_ids`) + `F.embedding`.
   - **TPU-Friendly Attention & KVCache** (`marvel/model/transformer.py`, `marvel/model/cache.py`): VPU multiply-sum `T_q=1` decoding attention (37.7x vs masked SDPA), explicit `T=177` matmul prefill attention (2.65x vs SDPA) with NaN-safe `-1e9` masking + post-softmax zeroing, and independent per-layer 4D `KVCache` tensors enabling XLA buffer donation (13.2x).
   - **Zero-Gather / Compiled Training & Optimizer Step** (`marvel/training/{vrpo,gae,losses}.py`, `marvel/optim/muon.py`): one-hot player selection (414x vs `gather`), vectorized TD(λ) GAE, compiled `MultiOptimizer.step` (`Muon + AdamW(capturable=True)` with 0D TPU tensor LR, 10.7x), and compact `uint8`/`int16` H2D transfers + zero-D2H CPU replay add + early prefetch.
   - **Persistent Tier-3 PJRT Cache**: `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache` achieves `99.6–99.9%` compilation cache hit rates (`0` steady-state recompilations).

## Quick Start: Automated Colab TPU Training with Google Drive Persistence

### Prerequisites
- Local `colab` CLI (`~/.local/bin/colab`) authenticated to Google Colab.
- Antigravity `gdrive` CLI authenticated to Google Drive (stores versioned runs under `doudizhu/<experiment_id>/` without overwriting existing runs).

### One-Command Launch (TPU `v6e-1` or `v5e-1`)

```bash
# Default target: Colab TPU v6e-1 (32 GiB HBM) with high_throughput_preset
bash scripts/launch_tpu_vrpo.sh \
  --tpu v6e1 \
  --preset high_throughput_preset \
  --session doudizhu-tpu \
  --label vrpo_main \
  -- --total-iterations 200 --checkpoint-interval 50 --seed 2026

# Verified Colab TPU v5e-1 (16 GiB HBM) configuration (147.6 games/s steady-state)
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 \
  --preset high_throughput_preset \
  --session doudizhu-v5e1 \
  --label vrpo_main \
  -- --total-iterations 200 --checkpoint-interval 50 --seed 2026
```

Preset definitions live in [configs/tpu_v6e1_vrpo.json](../configs/tpu_v6e1_vrpo.json) and [configs/tpu_v5e1_vrpo.json](../configs/tpu_v5e1_vrpo.json).

### Resume / Cross-Session Disaster Recovery

To resume an existing Google Drive experiment on a brand-new Colab VM (after preemption or manual stop), pass the same `--experiment-id`:

```bash
bash scripts/launch_tpu_vrpo.sh \
  --tpu v6e1 \
  --session doudizhu-tpu-recovered \
  --experiment-id <existing_drive_experiment_id> \
  -- --total-iterations 500
```

`scripts/tpu_orchestrator.py` automatically:
1. Provisions or attaches to the Colab TPU session, syncs repository sources, installs dependencies, and builds `nanopokerlib`.
2. Loads `manifest.json` from Google Drive, downloads the latest `ckpt_*.pt` + `metrics.csv`, verifies SHA-256 checksums locally and remotely, and resumes training with intact model weights, optimizer states, and sampler counters.
3. Periodically pulls new immutable checkpoints, `latest_checkpoint.json`, `metrics.csv`, `train.log`, and `evals/*` from the Colab local hot path (`/content/doudizhu_runs/<exp_id>`) and uploads verified copies to Google Drive.
4. Handles `SIGTERM`/`SIGINT` via `GracefulStopGuard` to flush an emergency checkpoint cleanly before exit.

### Direct Single-VM Execution (Inside Colab TPU Runtime)

```bash
export WANDB_DISABLED=true
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
python3 -m marvel.train \
  --algo-name vrpo --game-name doudizhu --device tpu \
  --amp-dtype bf16 --tpu-matmul-precision medium --optimizer.muon-cast-dtype bf16 \
  --action-encoder-mode vocab --use-compile --compile-train-step \
  --rollout-batch-size 512 --collect-batch-size 512 --mini-batches 4 \
  --replay-buffer-scale 16 --ppo.agent-epoch 2 --vrpo.aux-epoch 2 \
  --vrpo.replay-buffer-device cpu --vrpo.replay-buffer-compact \
  --checkpoint-interval 50 --total-iterations 200 --auto-resume
```

### Paired Duplicate-Deal Playing-Strength Evaluation

```bash
# Single matchup (512 paired deals = 1,024 games, exact FP32 greedy eval)
python3 scripts/eval_doudizhu_strength.py \
  /content/doudizhu_runs/<exp_id>/checkpoints/ckpt_200.pt \
  heuristic \
  --num-deals 512 --batch-size 256 --seed 2026 --device tpu --amp-dtype none \
  --output-json eval_ckpt200_vs_heuristic.json

# Always stop Colab sessions when finished:
colab stop -s doudizhu-tpu
```

## Verification & Profiling Tools

- **Unit & Parity Tests (CPU & TPU)**: `pytest -m "not integration"` (107 passing tests including `marvel/tests/test_torchtpu_migration.py`).
- **TPU Numerical Parity & Graph-Break Audit**: `python3 scripts/tpu_verify_and_profile.py --golden-ref <golden_ref.pt>`.
- **TPU Stage Profiler & Batch Sweep**: `python3 scripts/tpu_profile_vrpo.py --mode sweep`.
