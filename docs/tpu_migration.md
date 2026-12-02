# Native TorchTPU (`v5e-1`) Migration, Optimization & Operations Guide (`doudizhu`)

This guide documents the complete native **TorchTPU (`torch_tpu`)** migration of DouDiZhu MARVEL (`vrpo` / `ippo`), Yomi (`belief`), Kagami search, and paired playing-strength evaluation on **Google Colab TPU `v5e-1`** (1 chip, 197 TFLOPS BF16, 16.91 GiB HBM, 819 GB/s HBM bandwidth, 16 MiB VMEM), while preserving full **CPU** and **CUDA** compatibility and `strict=True` cross-device checkpoint portability.

---

## 1. Architecture & Correctness Guarantees

### Native TorchTPU Backend & Cross-Device Compatibility
- **Device & Runtime (`marvel/device.py`, `marvel/runtime/compilation.py`, `marvel/runtime/distributed.py`)**:
  - Uses PyTorch PrivateUse1 `tpu` backend (`import torch_tpu`) and `torch.accelerator.*` APIs (`torch_tpu >= 0.2.0`).
  - Auto-selects `torch.compile(backend="tpu", dynamic=False)`, `tpu_eager_mode_context("defer_and_fuse")` (entered properly as a context manager in `TrainingWorkflow`, `BeliefTrainer`, and `tpu_profile_vrpo.py`), TPU-native Huber loss (`marvel/training/losses.py`, `yomi/training/loss.py`), and host CPU compact replay buffer (`--vrpo.replay-buffer-device cpu --vrpo.replay-buffer-compact`).
  - Checkpoints are saved as CPU-tensor payloads with unchanged schemas (`strict=True` across TPU, CUDA, x86_64 CPU, and ARM64 CPU).
- **Critical Correctness Bugs Identified & Fixed**:
  1. **BUG-1 (Muon vs AdamW Parameter Routing after `.to("tpu")`)**: Moving models `.to("tpu")` replaces `nn.Parameter` objects on PrivateUse1, which broke parameter-identity `id(p)` exclusion sets and misrouted `logit_head`, `value_head`, `state_mlp.0`, `action_mlp.0` (and Yomi heads) from `AdamW (wd=0)` into `Muon (wd=0.01)`. Fixed via module-level `_no_weight_decay = True` tagging in `marvel/model/trainable.py` and `yomi/model.py`. Verified on live TPU v5e-1: `agent_opt: muon=47, adamw=29`, restoring matched 4-iter `doudizhu_tiny` `agent/kl_ref` vs CPU FP32 from `0.067×` (15× off) to `0.89×` (TPU FP32) and `1.37×` (TPU BF16).
  2. **BUG-2 (Cross-Device Optimizer Resume)**: `normalize_optimizer_for_device()` in `marvel/optim/common.py` (invoked by `CheckpointManager.load_checkpoint`) normalizes `capturable`, 0D tensor vs float `lr`, and CPU `Muon cast_dtype` (`bf16 -> fp32` on CPU to avoid slow ARM/CPU `mkldnn_matmul` bf16 fallbacks), enabling clean TPU ↔ CPU resume (`1.29s` full load + step locally).
  3. **BUG-3 (Zero Recompilation on Schedule Decay)**: `clip_coef` and `reg_coef` in `VRPOTrainer`/`IPPOTrainer` use 0D device tensors updated in place via `.fill_()`, eliminating XLA recompilations when schedules decay after iteration 500.
  4. **BUG-4 (InferenceMode Cache Refresh & Zero-Offset Slicing)**: `refresh_action_vocab_cache()` runs under `torch.inference_mode(False), torch.no_grad()`, and compiled minibatch/microbatch chunks are indexed directly (`storage_offset == 0`) to avoid XLA `RuntimeProgramInputMismatch`.

---

## 2. Deep TPU `v5e-1` Performance Optimizations

Starting from the CPU original baseline (`0.97 games/s`, `197.6s` for 3×64-game iters) and the initial TorchTPU v5e-1 baseline (`147.6 games/s` profiler / `139.1 games/s` sustained real training), three major optimization slices pushed sustained real training throughput to **455.1 games/s** (**3.08×–3.27×** vs initial TPU v5e-1, **3.90×** on upstream-matched `C=2048`, and **469×** vs CPU):

### Slice 3A — Model, Attention, Critic & GAE (`marvel/model/`, `marvel/training/{gae,losses}.py`)
- **Pure-Causal 2D Static Mask Attention (`pure_causal=True`)**: BF16 QK scores + FP32 softmax with static `[T, T]` causal mask (3.89× faster decoder attention on v5e-1).
- **Exact Static `T=128` Sequence Bucketing & Prefix KVCache**: `slice_rollout_to_bucket()` slices trajectories on CPU before H2D to static `T=128` (100% lossless for DouDiZhu where `max_steps <= 124 <= 128`), with static prefix `KVCache.update` (`1 < T <= max_past_len`) and fused `kv_reset_mask` inside `Agent.forward`.
- **8× Bit-Packed Binary Observation Channels**: Binary `obs_channels` (`C=288`) are bit-packed into `uint8[..., 36]` and unpacked on TPU *after* acting-player selection.
- **MXU Action Scoring + Exact FP32 `avail_probs`**: For `T > 1`, `Agent.forward` computes `[B, T, V]` via TPU MXU matmul + `gather(A=35)` (`1.64×` faster fwd+bwd, `8.3×` less activation HBM) and returns exact FP32 `avail_probs` directly.
- **Taken-Only Critic Training Pair**: `CentralCritic.forward(..., avail_probs_for_value=...)` computes gradients only for the taken action embedding `[B, T, D]` while computing `V_pi(s)` detached (`3.20×` faster, `35×` less backward HBM, mathematically identical to full-Q loss; verified `loss_diff = 1.07e-6`, `grad_max_diff = 4.17e-7` on live TPU v5e-1).
- **Vectorized IPPO GAE**: `compute_gae_from_value` eliminates Python step loops for IPPO on TPU.

### Slice 3B — Compiled Fusion & VMEM-Optimal Microbatching (`marvel/training/{workflow,vrpo,ippo}.py`, `marvel/buffer.py`)
- **Fused Compiled Post-Forward & Optimizer**: `_policy_post_fwd`, `_critic_post_fwd`, `_ippo_post_fwd`, and fused `clip_grad_norm_ + optimizer.step()` execute inside `torch.compile(backend="tpu")` with `DEFER_AND_FUSE` eager mode.
- **Zero-Copy Compact TPU Storage & Lazy EMA Sync**: Compact `uint8`/`int16`/bitpacked tensors stay compact through H2D (`restore_long_dtypes` skipped on TPU); EMA sync is skipped when `agent_merging_beta == 0.0`.
- **Gradient Accumulation for VMEM Optimum (`micro_batch=64`)**: Hardware autotuning revealed `micro_batch_size = 64` (`192` player sequences × `T=128`) fits completely within v5e-1's 16 MiB VMEM with zero HBM spill. Using `--grad-accum-steps` (`GA=2/4/8`) lets `C=512`, `C=1024`, and upstream `C=2048` all hit `micro_batch=64` while keeping exact `mini_batches=4` PPO update semantics and avoiding 16 GiB HBM OOM.

### Slice 3C — C++ `step_packed`, 1-Buffer Packed H2D, Ping-Pong Rollout & Yomi (`nanopokerlib/`, `marvel/runtime/sampler.py`, `yomi/training/`)
- **C++ `EnvBatch.step_packed()` + 1-Buffer `tpu_packet`**: OpenMP C++ loop performs stepping by action index, in-L1 channel bit-packing, action-vocab LUT lookup, and packs all step tensors + `kv_reset_mask` into one contiguous 4-byte-aligned `uint8[R, 340]` buffer (`0.673 ms/step` H2D + unpack on live v5e-1).
- **Zero-Copy Ring `commit_buffer` & Ping-Pong Double Buffering (`--tpu-rollout-streams 2`)**: Eliminates 375 MB clone+zero copies and overlaps CPU `step_packed` with TPU decode, reaching **841–897 collect games/s** on v5e-1 (hiding 100% of CPU rollout latency).
- **Yomi Static Bucketing**: `_pad_yomi_batch_for_tpu` pads variable `(B, T_obs)` batches to static power-of-two buckets with compiled `clip_and_step`, achieving **18.3 ms/step** on live TPU v5e-1 with 0 recompilations.

---

## 3. Live Colab TPU `v5e-1` Benchmarks & Autotuning Results

### Automated Batch / Microbatch / Stream / Thread Sweep (`scripts/tpu_autotune.py`, `ep=2+2`)

| Candidate (`OMP_NUM_THREADS=12` unless noted) | `micro_batch` | `iter_s` | `collect_s` | `policy_s` | `critic_s` | Throughput (`games/s`) | Eff. Updates/s | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CPU original baseline (`C=64, MB=4`) | 16 | 65.86 | — | — | — | **0.97** | 3.9 | Local reference |
| Prior TPU v5e-1 baseline (`C=512, MB=4`, `exp004`) | 128 | 3.468 | 2.094 | 0.562 | 0.812 | **147.6** | 590.5 | Pre-v2 baseline (`139.1 g/s` real train) |
| Prior TPU v5e-1 upstream-matched (`C=2048, MB=4`) | 512 | 17.922 | — | — | — | **114.3** | 457.2 | Pre-v2 upstream batch |
| `C1024_R1024_MB32_GA1_S2` | 32 | 2.946 | 1.171 | 0.704 | 1.009 | 347.6 | 1,390.3 | Under-utilizes MXU |
| `C512_R512_MB4_S1` (single stream) | 128 | 1.475 | 0.815 | 0.290 | 0.333 | 347.1 | 1,388.4 | Baseline stream=1 |
| `C512_R512_MB4_S2` (ping-pong streams=2) | 128 | 1.388 | 0.731 | 0.286 | 0.335 | 368.8 | 1,475.2 | Ping-pong hides CPU |
| `C2048_R1024_MB8_S2` | 256 | 5.361 | 2.333 | 1.293 | 1.549 | 382.0 | 1,528.2 | VMEM spill > 16 MiB |
| `C2048_R2048_MB4_S2` (no GA) | 512 | — | — | — | — | **OOM** | — | Exceeds 16.9 GiB HBM |
| `C512_R1024_MB4_GA2_S2` (`rapid_update_preset`) | **64** | 1.264 | 0.637 | 0.256 | 0.336 | **404.9** | 1,619.8 | **441.4 g/s** in real 40-iter train |
| `C2048_R2048_MB16_S2` | 128 | 4.833 | 2.121 | 1.138 | 1.431 | 423.8 | 1,695.0 | Good, slight spill |
| `C1024_R1024_MB4_GA4_S2` (`high_throughput_preset`) | **64** | 2.378 | 1.116 | 0.507 | 0.685 | **430.6** | 1,722.5 | **455.1 g/s** sustained in 300-iter train |
| `C2048_R2048_MB4_GA8_S2` (`upstream_matched_batch_preset`) | **64** | 4.596 | 2.055 | 1.016 | 1.388 | **445.7** | 1,782.6 | **3.90×** vs prior upstream-matched, 0 OOM |
| `C1024_R1024_MB16_GA1_S2` (`max_throughput_preset`) | **64** | 2.281 | 1.062 | 0.512 | 0.638 | **449.0** | 1,796.0 | **3.04×** vs prior TPU, **463×** vs CPU |

Presets are stored in [configs/tpu_v5e1_vrpo.json](../configs/tpu_v5e1_vrpo.json).

---

## 4. Live Training, Parity & Playing-Strength Evaluation (`15,488` Games)

All matchups below use the unified paired duplicate-deal arena (`marvel/eval/arena.py`, fixed `seed=20260401`, `512` paired deals = `1,024` games per matchup, exact FP32 greedy inference `amp_dtype=None`, 95% CI). Full JSON saved in Google Drive (`v5e1_v2_strength_eval.json`, ID `1Z1vk6Ms6rZ1ZSjhWC-9fvmjex84FzMYX`).

### Full-Scale `v2_main` (`tpu_v5e1_exp006_v2_vrpo_main`: 300 iters = 307,200 games, 22.65M env steps in `12m 15s`, `455.1 games/s` steady-state, 99.9% Tier-3 cache hit)

| Matchup | Left Policy (Train Time / Games) | Right Policy (Train Time / Games) | Role-Avg Win Rate (±95% CI) | LL / Peas Win | Role-Avg Gain (±95% CI) | Takeaway |
|---|---|---|---:|---:|---:|---|
| M6 | `v2_main_iter300` (12m 15s / 307.2k) | `uniform_random` | **99.02% ± 0.60%** | 98.4% / 99.6% | **+3.0137 ± 0.1316** | Strong policy quality |
| M7 | `v2_main_iter300` (12m 15s / 307.2k) | `heuristic_nonpass` | **91.70% ± 1.61%** | 90.4% / 93.0% | **+2.5840 ± 0.1541** | Strong vs heuristic |
| M8 | `v2_main_iter300` (**12m 15s** / 307.2k) | `prior_exp004_iter200` (**13m 00s** / 102.4k) | **59.67% ± 2.42%** | 52.5% / 66.8% | **+0.6016 ± 0.1856** | **Equal wall-clock: +9.7% win rate** |
| M5 | `v2_main_iter200` (**8m 28s** / 204.8k) | `prior_exp004_iter200` (**13m 00s** / 102.4k) | **57.42% ± 2.37%** | 51.0% / 63.9% | **+0.4551 ± 0.1657** | **Equal 1,600 PPO updates in 35% less time** |
| M4b | `v2_main_iter150` (**6m 35s** / 153.6k) | `prior_exp004_iter200` (**13m 00s** / 102.4k) | **52.73% ± 2.47%** | 41.4% / 64.1% | **+0.1211 ± 0.2557** | **~2.0× faster time-to-equal-strength** |
| M4 | `v2_main_iter100` (4m 41s / 102.4k) | `prior_exp004_iter200` (13m 00s / 102.4k) | 43.16% ± 2.50% | 35.0% / 51.4% | -0.5586 ± 0.2036 | Half PPO updates (800 vs 1,600) in 2.8× less time |
| M9 | `v2_main_iter300` | `v2_main_iter100` | **66.11% ± 2.31%** | 62.7% / 69.5% | **+1.0352 ± 0.1680** | Strong monotonic progression |
| M2 | `v2_main_iter100` | `uniform_random` | **98.54% ± 0.73%** | 97.9% / 99.2% | **+2.9941 ± 0.1547** | Rapid early strength (4m 41s) |
| M3 | `v2_main_iter100` | `heuristic_nonpass` | **91.21% ± 1.65%** | 89.5% / 93.0% | **+2.5215 ± 0.1643** | Rapid early strength (4m 41s) |

### FP32 vs BF16 Parity (`exp007` vs `exp008`, 40 iters, `C=512`, `seed=42`) & CPU vs TPU Parity
- **Training Curves (Iter 40)**: FP32 (`kl_unif=0.0520, qv_loss=0.2702, mean_len=60.9`, `3m 08s` total / `343.6 g/s`) vs BF16 (`kl_unif=0.0518, qv_loss=0.3265, mean_len=61.0`, `1m 21s` total / `441.4 g/s` — **2.32× faster wall-clock**).
- **Playing Strength vs Reference Opponents**:
  - vs `uniform_random`: FP32 `95.02% ± 1.33%` (`+2.7715`) vs BF16 `92.77% ± 1.55%` (`+2.6113`) (overlapping 95% CIs).
  - vs `heuristic_nonpass`: FP32 `69.82% ± 2.44%` (`+1.2578`) vs BF16 `66.89% ± 2.46%` (`+1.0254`) (overlapping 95% CIs).
- **Exact Numerical Parity (Live TPU v5e-1 FP32 vs CPU FP32)**:
  - `Agent` (compiled MXU + pure_causal + bitpack `T=128` vs CPU dense `T=177`): `fwd_max_diff = 9.54e-7`, `grad_max_diff = 2.29e-5`.
  - `CentralCritic` (compiled taken-only `T=128` vs CPU full-Q `T=177`): `loss_diff = 1.07e-6`, `grad_max_diff = 4.17e-7`.
- **Exact CPU vs TPU Greedy Inference Parity (`M11`, 64 paired deals = 128 games)**:
  - TPU `89.84% (+2.3594)` vs CPU `89.84% (+2.3594)` — **`0.000%` difference** (128/128 bit-exact).

---

## 5. Google Drive Persistence & Verified Cross-Session Recovery

All training runs persist to Google Drive root `doudizhu` (ID `1sb6iLR3s9gDNQ8Su_Wio5VKLMK6-Ut--`) under immutable versioned experiment folders without overwriting any prior files:

| Experiment ID | Drive Folder ID | Description & Verified Artifacts |
|---|---|---|
| `tpu_v5e1_exp005_v2_recovery` | `1z_9HJgoDhIHbd8NA1SzIFu78q5J9V9lB` | Live cross-session VM destruction & rebuild recovery: iters 1–6 on `doudizhu-v5e1` -> VM destroyed -> brand-new VM `doudizhu-v5e1-v2` restored SHA-256-verified `ckpt_6.pt` + `metrics.csv` -> resumed iters 7–12 (`env_steps_total`: `323,072 -> 418,304 -> 642,560`). Verified `ckpt_12.pt` (`1WcxFJL1p3jO-7Z2d3bJjUY5zNuvaCThV`) loads `strict=True` + steps on local CPU in `1.29s`. |
| `tpu_v5e1_exp006_v2_vrpo_main` | `1gMBR_fmj2PBg9dRAZmkCgiT2TqMtg1KH` | Full 300-iter (`307,200` games, `455.1 g/s`) production VRPO run: `ckpt_50..300.pt` (`ckpt_300.pt`: `1RyOrVsX7AJc_sae1U0ISQKrOq5Zx689O`), `metrics.csv` (`1ZNzZGOKsuP1FewZwdxDnK2vMoNTi3Soq`), `train.log`, `tpu_v5e1_vrpo.json` (`11elSuklqNcsHuPWeelwFkrroEP7owgpO`), `evals/v5e1_v2_strength_eval.json` (`1Z1vk6Ms6rZ1ZSjhWC-9fvmjex84FzMYX`). |
| `tpu_v5e1_exp007_v2_fp32_parity` | `10xGUYnCylChyhaRc4oQsGdBTjOqwK_-W` | Matched 40-iter FP32 (`high`) baseline (`ckpt_40.pt`: `1POwFmUrUr_7ayf3I4PSbcNF9euMH7_NK`). |
| `tpu_v5e1_exp008_v2_bf16_parity` | `1vdp-fYoicL6DeKVw7ZwbX0iUWrdRq_l0` | Matched 40-iter BF16 (`medium`) parity run (`ckpt_40.pt`: `1S5HgSiq-yLFPSfCv8g053hfIphlsK3Bf`). |

---

## 6. Quick Start & Reproduction Commands

### Prerequisites
- Local `colab` CLI (`~/.local/bin/colab`) authenticated to Google Colab.
- Antigravity `gdrive` CLI authenticated to Google Drive (`doudizhu` folder).

### One-Command Launch on Colab TPU `v5e-1`
```bash
# Recommended balanced high-throughput preset (C=1024, MB=4, GA=4; 430-455 games/s)
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 \
  --preset high_throughput_preset \
  --session doudizhu-v5e1 \
  --label v2_vrpo_main \
  --stop-when-done \
  -- --total-iterations 300 --checkpoint-interval 50 --seed 42

# Exact upstream batch semantics (C=2048, MB=4, GA=8; 445.7 games/s, 0 OOM on 16 GiB HBM)
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 \
  --preset upstream_matched_batch_preset \
  --session doudizhu-v5e1 \
  --label v2_upstream2048 \
  --stop-when-done \
  -- --total-iterations 300 --checkpoint-interval 50 --seed 42

# Time-budget controlled 23.5h run (fits 1 Colab 24h window) with custom checkpoint retention:
# - Automatically switches to unbounded iterations (--total-iterations 0)
# - Saves every 15 minutes (or 500 iters), syncs to Google Drive every 5 minutes
# - Keeps only the newest 8 checkpoints on Colab VM, local stage, and Google Drive
# - Flushes a final checkpoint when 23.5h elapses, syncs to Drive, and stops the VM
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 \
  --preset high_throughput_preset \
  --session doudizhu-v5e1-24h \
  --label vrpo_24h \
  --max-train-hours 23.5 \
  --max-checkpoints-to-keep 8 \
  --sync-interval-sec 300 \
  --stop-when-done \
  -- --checkpoint-interval 500 --checkpoint-minutes 15

# Multi-session 48h time-budget run (auto-rebuilds across Colab 24h limit with remaining time budget),
# keeping 2 checkpoints on Colab local disk and 10 checkpoints on Google Drive:
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 \
  --preset high_throughput_preset \
  --session doudizhu-v5e1-48h \
  --label vrpo_48h \
  --max-train-hours 48 \
  --max-checkpoints-to-keep 2 \
  --drive-max-checkpoints 10 \
  --max-rebuilds 5 \
  --sync-interval-sec 300 \
  --stop-when-done \
  -- --checkpoint-interval 500 --checkpoint-minutes 20
```

### Cross-Session Disaster Recovery / Resume on a New VM
```bash
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 \
  --preset high_throughput_preset \
  --session doudizhu-v5e1-recovered \
  --experiment-id tpu_v5e1_exp006_v2_vrpo_main \
  --stop-when-done \
  -- --total-iterations 600
```

### Direct Single-VM Execution (Inside Colab TPU `v5e-1` Runtime)
```bash
export WANDB_DISABLED=true
export OMP_NUM_THREADS=12
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/content/tpu_compile_cache
python3 -m marvel.train \
  --algo-name vrpo --game-name doudizhu --device tpu \
  --amp-dtype bf16 --tpu-matmul-precision medium \
  --tpu-eager-mode defer_and_fuse --tpu-rollout-streams 2 \
  --optimizer.muon-cast-dtype bf16 --action-encoder-mode vocab \
  --use-compile --compile-train-step \
  --rollout-batch-size 1024 --collect-batch-size 1024 \
  --mini-batches 4 --grad-accum-steps 4 \
  --replay-buffer-scale 16 --ppo.agent-epoch 2 --vrpo.aux-epoch 2 \
  --vrpo.replay-buffer-device cpu --vrpo.replay-buffer-compact \
  --checkpoint-interval 50 --total-iterations 300 --auto-resume
```

### Local Verification, Profiling & Evaluation
```bash
# Local CPU unit & parity test suite (122 passed, 2 skipped)
.venv/bin/pytest -q -m "not integration"

# Build or refresh static Nginx monitoring snapshots from runs/drive_stage/
PYTHONPATH=. .venv/bin/python scripts/build_monitor_site.py \
  --runs-dir runs/drive_stage \
  --output-dir runs/monitor_site

# Preview Nginx config (port 8080 + Basic Auth) without installing on host
bash deploy/nginx/install_monitor_nginx.sh --dry-run

# Full Nginx deployment on Ubuntu/Debian host (serves /var/www/doudizhu-monitor on 0.0.0.0:8080 with Basic Auth)
# Pass --monitor-dir /var/www/doudizhu-monitor to launch_tpu_vrpo.sh for 15-30s live updates during training:
bash deploy/nginx/install_monitor_nginx.sh --port 8080 --web-root /var/www/doudizhu-monitor --user monitor

# Paired duplicate-deal playing-strength evaluation (512 deals = 1,024 games, exact FP32)
python3 scripts/eval_doudizhu_strength.py \
  /content/doudizhu_runs/<exp_id>/checkpoints/ckpt_300.pt \
  heuristic \
  --num-deals 512 --batch-size 256 --seed 20260401 --device tpu --amp-dtype none \
  --output-json eval_ckpt300_vs_heuristic.json

# TPU stage profiler & automated hardware sweep
python3 scripts/tpu_profile_vrpo.py --mode single --collect-batch-size 1024 --rollout-batch-size 1024 --mini-batches 4 --grad-accum-steps 4 --tpu-rollout-streams 2
python3 scripts/tpu_autotune.py --output-json /content/v5e1_autotune.json

# Always verify zero lingering Colab sessions when done
colab sessions
```
