# Native TorchTPU (`v5e-1`) Migration & Operations Guide

Native TorchTPU (`torch_tpu`) implementation for DouDiZhu MARVEL (`vrpo` / `ippo`), Yomi (`belief`), Kagami search, and paired evaluation on Google Colab TPU `v5e-1` (1 chip, 197 TFLOPS BF16, 16.91 GiB HBM, 819 GB/s HBM bandwidth, 16 MiB VMEM), keeping CPU/CUDA compatibility and `strict=True` cross-device checkpoint portability.

## 1. Backend & Correctness Fixes

- **Runtime (`marvel/device.py`, `marvel/runtime/compilation.py`, `marvel/runtime/distributed.py`)**:
  - Uses PyTorch PrivateUse1 `tpu` backend (`torch_tpu >= 0.2.0`) and `torch.accelerator.*` APIs.
  - Selects `torch.compile(backend="tpu", dynamic=False)`, `tpu_eager_mode_context("defer_and_fuse")`, TPU-native Huber loss (`marvel/training/losses.py`, `yomi/training/loss.py`), and CPU compact replay buffer (`--vrpo.replay-buffer-device cpu --vrpo.replay-buffer-compact`).
  - Checkpoints are saved as CPU tensors with unchanged schemas (`strict=True` across TPU, CUDA, x86_64, and ARM64).
- **Bugs Fixed During Migration**:
  1. **Muon vs AdamW parameter routing after `.to("tpu")`**: `.to("tpu")` replaces `nn.Parameter` objects on PrivateUse1, breaking `id(p)` exclusion sets and routing `logit_head`, `value_head`, `state_mlp.0`, `action_mlp.0`, and Yomi heads into `Muon (wd=0.01)` instead of `AdamW (wd=0)`. Fixed with module-level `_no_weight_decay = True` flags in `marvel/model/trainable.py` and `yomi/model.py` (`agent_opt: muon=47, adamw=29`; 4-iter `doudizhu_tiny` `agent/kl_ref` vs CPU FP32 moved from `0.067×` to `0.89×` in TPU FP32 and `1.37×` in TPU BF16).
  2. **Cross-device optimizer resume**: `normalize_optimizer_for_device()` in `marvel/optim/common.py` normalizes `capturable`, scalar vs 0D-tensor `lr`, and CPU `Muon cast_dtype` (`bf16 -> fp32` to avoid slow CPU `mkldnn_matmul` bf16 fallbacks).
  3. **Zero recompilation on schedule decay**: `clip_coef` and `reg_coef` in `VRPOTrainer`/`IPPOTrainer` use 0D device tensors updated in place via `.fill_()`.
  4. **InferenceMode cache refresh & zero-offset slicing**: `refresh_action_vocab_cache()` runs under `torch.inference_mode(False), torch.no_grad()`, and compiled minibatch/microbatch chunks are indexed directly (`storage_offset == 0`) to prevent XLA `RuntimeProgramInputMismatch`.

## 2. `v5e-1` Throughput Optimizations

Compared to the local CPU baseline (`0.97 games/s`) and initial TorchTPU `v5e-1` baseline (`147.6 games/s` profiler / `139.1 games/s` real training), three optimization slices brought sustained real BF16 training to **455.1 games/s** (`3.08×–3.27×` vs initial TPU, `3.90×` on `C=2048`, `469×` vs CPU):

- **Model, Attention, Critic & GAE (`marvel/model/`, `marvel/training/{gae,losses}.py`)**:
  - `pure_causal=True` attention with static `[T, T]` causal mask (BF16 QK + FP32 softmax; `3.89×` faster decoder attention).
  - Static `T=128` CPU slicing before H2D (`slice_rollout_to_bucket()`; lossless for DouDiZhu where `max_steps <= 124`), prefix `KVCache.update`, and fused `kv_reset_mask`.
  - 8× bit-packed binary `obs_channels` (`C=288` -> `uint8[..., 36]`), unpacked on TPU after acting-player selection.
  - MXU action scoring (`[B, T, V]` + `gather(A=35)`) for `T > 1`, returning exact FP32 `avail_probs` (`1.64×` faster fwd+bwd, `8.3×` less activation HBM).
  - Taken-only `CentralCritic` training pair (`avail_probs_for_value=...`): gradients flow only through the taken action `[B, T, D]` while `V_pi(s)` is detached (`3.20×` faster, `35×` less backward HBM; live TPU `loss_diff = 1.07e-6`, `grad_max_diff = 4.17e-7`).
  - Vectorized IPPO GAE (`compute_gae_from_value`).
- **Compiled Fusion & VMEM Microbatching (`marvel/training/{workflow,vrpo,ippo}.py`, `marvel/buffer.py`)**:
  - Compiled `_policy_post_fwd`, `_critic_post_fwd`, `_ippo_post_fwd`, and fused `clip_grad_norm_ + optimizer.step()` under `DEFER_AND_FUSE`.
  - Compact `uint8`/`int16`/bitpacked tensors stay compact across H2D; EMA sync skipped when `agent_merging_beta == 0.0`.
  - `micro_batch_size = 64` (`192` player sequences × `T=128`) fits inside `v5e-1` 16 MiB VMEM without HBM spill; `--grad-accum-steps` (`GA=2/4/8`) lets `C=512/1024/2048` hit `micro_batch=64` with unchanged `mini_batches=4` PPO semantics.
- **Rollout & Yomi (`nanopokerlib/`, `marvel/runtime/sampler.py`, `yomi/training/`)**:
  - C++ OpenMP `EnvBatch.step_packed()` packs step tensors, bit-packed channels, vocab LUTs, and `kv_reset_mask` into one 4-byte-aligned `uint8[R, 340]` packet (`0.673 ms/step` H2D + unpack).
  - Ring `commit_buffer` + ping-pong double buffering (`--tpu-rollout-streams 2`) overlaps CPU stepping with TPU decode (`841–897 collect games/s`).
  - Yomi static power-of-two `(B, T_obs)` bucketing (`_pad_yomi_batch_for_tpu`) + compiled `clip_and_step`: `18.3 ms/step` with 0 recompilations.
- **Pure-FP32 Medium-Model (`22.77M`) Preset**: see [configs/tpu_v5e1_vrpo_med_fp32.json](../configs/tpu_v5e1_vrpo_med_fp32.json) for the pure-FP32 `high` precision recipe tuned for `v5e-1`.

## 3. Autotuning Sweep (`scripts/tpu_autotune.py`, `ep=2+2`)

| Candidate (`OMP_NUM_THREADS=12`) | `micro_batch` | `iter_s` | `collect_s` | `policy_s` | `critic_s` | `games/s` | Eff. Updates/s | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CPU baseline (`C=64, MB=4`) | 16 | 65.86 | — | — | — | **0.97** | 3.9 | Local reference |
| Prior TPU baseline (`C=512, MB=4`, `exp004`) | 128 | 3.468 | 2.094 | 0.562 | 0.812 | **147.6** | 590.5 | Pre-v2 (`139.1 g/s` real train) |
| Prior TPU upstream-matched (`C=2048, MB=4`) | 512 | 17.922 | — | — | — | **114.3** | 457.2 | Pre-v2 upstream batch |
| `C1024_R1024_MB32_GA1_S2` | 32 | 2.946 | 1.171 | 0.704 | 1.009 | 347.6 | 1,390.3 | Under-utilizes MXU |
| `C512_R512_MB4_S1` (single stream) | 128 | 1.475 | 0.815 | 0.290 | 0.333 | 347.1 | 1,388.4 | `streams=1` |
| `C512_R512_MB4_S2` (ping-pong) | 128 | 1.388 | 0.731 | 0.286 | 0.335 | 368.8 | 1,475.2 | `streams=2` hides CPU |
| `C2048_R1024_MB8_S2` | 256 | 5.361 | 2.333 | 1.293 | 1.549 | 382.0 | 1,528.2 | VMEM spill > 16 MiB |
| `C2048_R2048_MB4_S2` (no GA) | 512 | — | — | — | — | **OOM** | — | Exceeds 16.9 GiB HBM |
| `C512_R1024_MB4_GA2_S2` (`rapid_update_preset`) | **64** | 1.264 | 0.637 | 0.256 | 0.336 | **404.9** | 1,619.8 | `441.4 g/s` in 40-iter train |
| `C2048_R2048_MB16_S2` | 128 | 4.833 | 2.121 | 1.138 | 1.431 | 423.8 | 1,695.0 | Slight VMEM spill |
| `C1024_R1024_MB4_GA4_S2` (`high_throughput_preset`) | **64** | 2.378 | 1.116 | 0.507 | 0.685 | **430.6** | 1,722.5 | `455.1 g/s` in 300-iter train |
| `C2048_R2048_MB4_GA8_S2` (`upstream_matched_batch_preset`) | **64** | 4.596 | 2.055 | 1.016 | 1.388 | **445.7** | 1,782.6 | `3.90×` vs prior `C=2048`, 0 OOM |
| `C1024_R1024_MB16_GA1_S2` (`max_throughput_preset`) | **64** | 2.281 | 1.062 | 0.512 | 0.638 | **449.0** | 1,796.0 | `3.04×` vs prior TPU, `463×` vs CPU |

Presets are stored in [configs/tpu_v5e1_vrpo.json](../configs/tpu_v5e1_vrpo.json).

## 4. Parity & Playing-Strength Evaluation (`15,488` Games)

Paired duplicate-deal arena (`marvel/eval/arena.py`, `seed=20260401`, 512 paired deals = 1,024 games/matchup, FP32 greedy `amp_dtype=None`, 95% CI). Raw JSON in Drive: `v5e1_v2_strength_eval.json` (`1Z1vk6Ms6rZ1ZSjhWC-9fvmjex84FzMYX`).

### `v2_main` (`tpu_v5e1_exp006_v2_vrpo_main`: 300 iters = 307,200 games, 22.65M steps in `12m 15s`, `455.1 games/s`, 99.9% Tier-3 cache hit)

| Matchup | Left Policy | Right Policy | Role-Avg WP (±95% CI) | LL / PE Win | Role-Avg Gain (±95% CI) |
|---|---|---|---:|---:|---:|
| M6 | `v2_main_iter300` (12m 15s / 307.2k) | `uniform_random` | **99.02% ± 0.60%** | 98.4% / 99.6% | +3.0137 ± 0.1316 |
| M7 | `v2_main_iter300` (12m 15s / 307.2k) | `heuristic_nonpass` | **91.70% ± 1.61%** | 90.4% / 93.0% | +2.5840 ± 0.1541 |
| M8 | `v2_main_iter300` (12m 15s / 307.2k) | `prior_exp004_iter200` (13m 00s / 102.4k) | **59.67% ± 2.42%** | 52.5% / 66.8% | +0.6016 ± 0.1856 |
| M5 | `v2_main_iter200` (8m 28s / 204.8k) | `prior_exp004_iter200` (13m 00s / 102.4k) | **57.42% ± 2.37%** | 51.0% / 63.9% | +0.4551 ± 0.1657 |
| M4b | `v2_main_iter150` (6m 35s / 153.6k) | `prior_exp004_iter200` (13m 00s / 102.4k) | **52.73% ± 2.47%** | 41.4% / 64.1% | +0.1211 ± 0.2557 |
| M4 | `v2_main_iter100` (4m 41s / 102.4k) | `prior_exp004_iter200` (13m 00s / 102.4k) | 43.16% ± 2.50% | 35.0% / 51.4% | -0.5586 ± 0.2036 |
| M9 | `v2_main_iter300` | `v2_main_iter100` | **66.11% ± 2.31%** | 62.7% / 69.5% | +1.0352 ± 0.1680 |
| M2 | `v2_main_iter100` | `uniform_random` | 98.54% ± 0.73% | 97.9% / 99.2% | +2.9941 ± 0.1547 |
| M3 | `v2_main_iter100` | `heuristic_nonpass` | 91.21% ± 1.65% | 89.5% / 93.0% | +2.5215 ± 0.1643 |

### FP32 vs BF16 & CPU vs TPU Parity

- **40-iter `C=512, seed=42` (`exp007` FP32 vs `exp008` BF16)**:
  - Speed: FP32 `3m 08s` (`343.6 g/s`, `kl_unif=0.0520, qv_loss=0.2702`) vs BF16 `1m 21s` (`441.4 g/s`, `kl_unif=0.0518, qv_loss=0.3265`, `2.32×` wall-clock speedup).
  - Strength (overlapping 95% CIs): vs `uniform_random` FP32 `95.02% ± 1.33%` vs BF16 `92.77% ± 1.55%`; vs `heuristic_nonpass` FP32 `69.82% ± 2.44%` vs BF16 `66.89% ± 2.46%`.
- **Live TPU FP32 vs CPU FP32 numerical parity**:
  - `Agent` (MXU + `pure_causal` + bitpack `T=128` vs CPU dense `T=177`): `fwd_max_diff = 9.54e-7`, `grad_max_diff = 2.29e-5`.
  - `CentralCritic` (taken-only `T=128` vs CPU full-Q `T=177`): `loss_diff = 1.07e-6`, `grad_max_diff = 4.17e-7`.
- **CPU vs TPU greedy inference (`M11`, 64 paired deals = 128 games)**: `89.84% (+2.3594)` on both (`0.000%` diff, 128/128 bit-exact).

## 5. Google Drive Persistence & Recovery Artifacts

Drive root `doudizhu` (`1sb6iLR3s9gDNQ8Su_Wio5VKLMK6-Ut--`):

| Experiment ID | Drive Folder ID | Notes & Key Artifacts |
|---|---|---|
| `tpu_v5e1_exp005_v2_recovery` | `1z_9HJgoDhIHbd8NA1SzIFu78q5J9V9lB` | Cross-session VM rebuild test (iters 1–6 -> VM destroyed -> resumed iters 7–12 on new VM; `ckpt_12.pt` `1WcxFJL1p3jO-7Z2d3bJjUY5zNuvaCThV` verified on local CPU in `1.29s`). |
| `tpu_v5e1_exp006_v2_vrpo_main` | `1gMBR_fmj2PBg9dRAZmkCgiT2TqMtg1KH` | 300-iter (`307,200` games, `455.1 g/s`) run: `ckpt_300.pt` (`1RyOrVsX7AJc_sae1U0ISQKrOq5Zx689O`), `metrics.csv` (`1ZNzZGOKsuP1FewZwdxDnK2vMoNTi3Soq`), `v5e1_v2_strength_eval.json` (`1Z1vk6Ms6rZ1ZSjhWC-9fvmjex84FzMYX`). |
| `tpu_v5e1_exp007_v2_fp32_parity` | `10xGUYnCylChyhaRc4oQsGdBTjOqwK_-W` | 40-iter FP32 (`high`) baseline (`ckpt_40.pt`: `1POwFmUrUr_7ayf3I4PSbcNF9euMH7_NK`). |
| `tpu_v5e1_exp008_v2_bf16_parity` | `1vdp-fYoicL6DeKVw7ZwbX0iUWrdRq_l0` | 40-iter BF16 (`medium`) run (`ckpt_40.pt`: `1S5HgSiq-yLFPSfCv8g053hfIphlsK3Bf`). |

## 6. Operations & CLI Recipes

Prerequisites: authenticated local `colab` CLI (`~/.local/bin/colab`) and `gdrive` CLI.

### Launch on Colab TPU `v5e-1`

```bash
# High-throughput preset (C=1024, MB=4, GA=4; 430-455 games/s)
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 --preset high_throughput_preset \
  --session doudizhu-v5e1 --label v2_vrpo_main --stop-when-done \
  -- --total-iterations 300 --checkpoint-interval 50 --seed 42

# Upstream-matched batch (C=2048, MB=4, GA=8; 445.7 games/s, 0 OOM)
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 --preset upstream_matched_batch_preset \
  --session doudizhu-v5e1 --label v2_upstream2048 --stop-when-done \
  -- --total-iterations 300 --checkpoint-interval 50 --seed 42

# Multi-session time-budgeted run (auto-rebuilds across Colab 24h limit)
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 --preset high_throughput_preset \
  --session doudizhu-v5e1-48h --label vrpo_48h \
  --max-train-hours 48 --max-checkpoints-to-keep 2 --drive-max-checkpoints 10 \
  --max-rebuilds 5 --sync-interval-sec 300 --stop-when-done \
  -- --checkpoint-interval 500 --checkpoint-minutes 20
```

### Resume on a New VM

```bash
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 --preset high_throughput_preset \
  --session doudizhu-v5e1-recovered \
  --experiment-id tpu_v5e1_exp006_v2_vrpo_main --stop-when-done \
  -- --total-iterations 600
```

### Direct Single-VM Command (Inside Colab TPU `v5e-1`)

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

### Verification, Profiling & Evaluation

```bash
# Local CPU test suite
.venv/bin/pytest -q -m "not integration"

# Paired duplicate-deal evaluation (512 deals = 1,024 games, FP32)
python3 scripts/eval_doudizhu_strength.py \
  /content/doudizhu_runs/<exp_id>/checkpoints/ckpt_300.pt heuristic \
  --num-deals 512 --batch-size 256 --seed 20260401 --device tpu --amp-dtype none \
  --output-json eval_ckpt300_vs_heuristic.json

# Profiler & hardware sweep
python3 scripts/tpu_profile_vrpo.py --mode single --collect-batch-size 1024 --rollout-batch-size 1024 --mini-batches 4 --grad-accum-steps 4 --tpu-rollout-streams 2
python3 scripts/tpu_autotune.py --output-json /content/v5e1_autotune.json

# Static monitoring snapshot & optional Nginx setup
PYTHONPATH=. .venv/bin/python scripts/build_monitor_site.py --runs-dir runs/drive_stage --output-dir runs/monitor_site
bash deploy/nginx/install_monitor_nginx.sh --dry-run

# Verify no lingering Colab sessions
colab sessions
```
