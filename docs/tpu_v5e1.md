# Colab TPU `v5e-1` 适配、性能调优与后训练记录

本文汇总原生 TorchTPU（`torch_tpu`）在 Google Colab `v5e-1`（单芯片，197 TFLOPS BF16、16.91 GiB HBM、819 GB/s HBM 带宽、16 MiB VMEM、24 vCPUs、47 GiB RAM）上的后端修复、吞吐调优、常用命令及从 `BASE_26411` 到 `EXP009_SEG2_SWA3` 的后训练复盘。Yomi `v5e-1` 专项优化（Y1–Y19）见 [difficulty_tiers.md](difficulty_tiers.md)。

## 1. TorchTPU 后端适配与正确性修复

运行时（`marvel/device.py`、`marvel/runtime/compilation.py`、`marvel/runtime/distributed.py`）基于 PyTorch PrivateUse1 `tpu` 后端（`torch_tpu >= 0.2.0`）和 `torch.accelerator.*` API，使用 `torch.compile(backend="tpu", dynamic=False)`、`tpu_eager_mode_context("defer_and_fuse")`、TPU 原生 Huber Loss 以及 CPU 紧凑 Replay Buffer（`--vrpo.replay-buffer-device cpu --vrpo.replay-buffer-compact`）。保存的权重全部转为 CPU tensor，在 TPU、CUDA、x86_64 与 ARM64 之间 `strict=True` 互通。

迁移阶段修复了四类隐蔽问题：

1. `.to("tpu")` 后 Muon / AdamW 参数分组错乱：PrivateUse1 的 `.to("tpu")` 会替换 `nn.Parameter` 对象，导致基于 `id(p)` 的排除集合失效，`logit_head`、`value_head`、`state_mlp.0`、`action_mlp.0` 与 Yomi 输出头被误送进 `Muon (wd=0.01)` 而非 `AdamW (wd=0)`。在 `marvel/model/trainable.py` 和 `yomi/model.py` 改为模块级 `_no_weight_decay = True` 标记后恢复正确分组（`agent_opt: muon=47, adamw=29`），4 轮 `doudizhu_tiny` 的 `agent/kl_ref` 与 CPU FP32 之比从 `0.067×` 恢复至 `0.89×`（FP32）/ `1.37×`（BF16）。
2. 跨设备恢复优化器状态：`marvel/optim/common.py` 中的 `normalize_optimizer_for_device()` 统一处理 `capturable`、标量与 0D 张量 `lr`，以及回迁 CPU 时的 `Muon cast_dtype`（`bf16 -> fp32`，避开 CPU 上极慢的 `mkldnn_matmul` bf16 回退）。
3. 学习率/正则衰减触发重编译：`VRPOTrainer` 和 `IPPOTrainer` 中的 `clip_coef`、`reg_coef` 改为 0D 设备张量原地 `.fill_()` 更新。
4. `InferenceMode` 缓存刷新与切片偏移：`refresh_action_vocab_cache()` 运行在 `torch.inference_mode(False), torch.no_grad()` 下；所有送入编译图的 minibatch/microbatch 保证 `storage_offset == 0`，避免 XLA `RuntimeProgramInputMismatch`。

## 2. `v5e-1` 吞吐优化与自动调优

相对本地 CPU 基线（`0.97 games/s`）和首版 TorchTPU 基线（`147.6 games/s` 压测 / `139.1 games/s` 实训），以下改动将 7.37M 模型的 BF16 实训吞吐推至 `455.1 games/s`（`C=2048` 提速 `3.90×`，相对 CPU `469×`）：

- 模型与 Critic 计算：`pure_causal=True` 静态 `[T, T]` 因果掩码（BF16 QK + FP32 Softmax，注意力提速 `3.89×`）；H2D 前按 `T=128` 静态截断（斗地主 `max_steps <= 124`，无损）；288 维二值 `obs_channels` 8× bit-pack 为 `uint8[..., 36]` 上芯片后再解包；`T > 1` 走 MXU `[B, T, V]` + `gather(A=35)`（前反向提速 `1.64×`，激活显存降 `8.3×`）；`CentralCritic` 训练改为 taken-only 梯度（`avail_probs_for_value=...`，仅对实际动作回传梯度，`3.20×` 提速、反向显存降 `35×`，TPU 实测 `loss_diff = 1.07e-6`、`grad_max_diff = 4.17e-7`）。
- 融合与 VMEM 微批：融合 `_policy_post_fwd`、`_critic_post_fwd`、`_ippo_post_fwd` 和 `clip_grad_norm_ + optimizer.step()`；在 `v5e-1` 16 MiB VMEM 边界内，`micro_batch_size = 64`（192 条序列 × `T=128`）无 HBM 溢出，配合 `--grad-accum-steps`（`GA=2/4/8`）可在保持 `mini_batches=4` 语义下跑 `C=512/1024/2048`。
- 采样管线：C++ OpenMP `EnvBatch.step_packed()` 将单步输出、bit-pack 通道、词表 LUT 和 `kv_reset_mask` 打包为单个 4 字节对齐 `uint8[R, 340]` 数据包（H2D + 解包 `0.673 ms/step`），配合环形 `commit_buffer` 与双流乒乓（`--tpu-rollout-streams 2`）把采集吞吐拉到 `841–897 games/s`。

`scripts/tpu_autotune.py` 扫描结果（`ep=2+2`, `OMP_NUM_THREADS=12`, 7.37M 模型，配置存档于 [configs/tpu_v5e1_vrpo.json](../configs/tpu_v5e1_vrpo.json)）：

| 候选配置 | `micro_batch` | `iter_s` | `collect_s` | `policy_s` | `critic_s` | `games/s` | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU 基线（`C=64, MB=4`） | 16 | 65.86 | — | — | — | 0.97 | 本地参考 |
| 初版 TPU（`C=512, MB=4`, `exp004`） | 128 | 3.468 | 2.094 | 0.562 | 0.812 | 147.6 | 实训 `139.1 g/s` |
| 初版 TPU（`C=2048, MB=4`） | 512 | 17.922 | — | — | — | 114.3 | 优化前对标批量 |
| `C512_R512_MB4_S1` / `S2` | 128 | 1.475 / 1.388 | 0.815 / 0.731 | 0.290 / 0.286 | 0.333 / 0.335 | 347.1 / 368.8 | `S2` 双流隐藏 CPU 开销 |
| `C2048_R2048_MB4_S2`（无 GA） | 512 | — | — | — | — | OOM | 超 16.9 GiB HBM |
| `C512_R1024_MB4_GA2_S2`（`rapid_update_preset`） | 64 | 1.264 | 0.637 | 0.256 | 0.336 | 404.9 | 40 轮实训 `441.4 g/s` |
| `C1024_R1024_MB4_GA4_S2`（`high_throughput_preset`） | 64 | 2.378 | 1.116 | 0.507 | 0.685 | 430.6 | 300 轮实训 `455.1 g/s` |
| `C2048_R2048_MB4_GA8_S2`（`upstream_matched_batch_preset`） | 64 | 4.596 | 2.055 | 1.016 | 1.388 | 445.7 | 无 OOM，相对初版 `3.90×` |
| `C1024_R1024_MB16_GA1_S2`（`max_throughput_preset`） | 64 | 2.281 | 1.062 | 0.512 | 0.638 | 449.0 | 相对 CPU `463×` |

数值与牌力一致性验证（`seed=20260401`, FP32 贪心）：

- TPU FP32 vs CPU FP32：`Agent` 前向最大误差 `9.54e-7`、梯度 `2.29e-5`；`CentralCritic` `loss_diff = 1.07e-6`、`grad_max_diff = 4.17e-7`；128 局贪心推理 128/128 完全一致（`0.000%` 差异）。
- `v2_main`（300 轮 / 307,200 局，耗时 `12m 15s`，`455.1 g/s`）：对 `uniform_random` `99.02% ± 0.60%`，对 `heuristic_nonpass` `91.70% ± 1.61%`，对旧版 `exp004_iter200`（13m / 102.4k 局）`59.67% ± 2.42%`（`+0.6016`）。
- 40 轮 `C=512` 对比：BF16 耗时 `1m 21s`（`441.4 g/s`）对比 FP32 `3m 08s`（`343.6 g/s`，`2.32×` 提速），对随机与启发式胜率 95% CI 重叠。但在 50% 强策略前沿精调阶段，BF16 会出现轻微漂移，因此后训练精调切回纯 FP32（见第 3 节与 [configs/tpu_v5e1_vrpo_med_fp32.json](../configs/tpu_v5e1_vrpo_med_fp32.json)）。

## 3. 从 `BASE_26411` 到 `EXP009_SEG2_SWA3` 后训练复盘

起点为 CUDA 历史全量快照 `checkpoint_00026411_1793722151355827608.pt.gz`（35.19 GB，26,411 轮 / 3.25B env steps，7.37M 参数）。通过 [extract_light_checkpoint.py](../scripts/extract_light_checkpoint.py) 流式跳过 30.27 GiB Replay Buffer，提取 520 个张量为 `ckpt_26411.pt`（65.33 MiB，0 NaN/Inf，`strict=True`）。

扩容规格选定全轴 128 对齐（匹配 `v5e-1` `128×128` MXU）的 `mxu-med`（`256/384/6L/8H`, `state=4/action=2/fuse=2`：`Agent` 7.40M + `Critic` 15.37M = `22.77M`）。所有未见确认集均使用 `seed=20269999`、FP32 贪心：

| 阶段 / 候选 | 关键配置 | 确认集局数 | vs `BASE_26411` WP / ADP | 地主 / 农民 WP (ADP) | 裁决与原因 |
|---|---|---:|---:|---|---|
| Stage 2A `distill_ema_824` | 联合蒸馏 Actor + Critic（824 步 / 45 min，DAgger） | 5,120 | 49.98% ± 0.59% / +0.0125 | 38.52% (-0.687) / 61.45% (+0.712) | 初始种子 `SEED_W05`（Critic `r=0.949`） |
| Stage 2B `exp002`（BF16） | BF16 VRPO 400 步（55 min） | 5,120 | 49.49% ± 0.73% / -0.0234 | 38.09% / 60.90% | `clip_frac` 偏高（0.18–0.25）引发漂移，改纯 FP32 |
| Stage 2B `exp003`（FP32） | 纯 FP32 VRPO 71 步（40 min） | 5,120 | 49.90% ± 0.62% / +0.0152 | 38.24% / 61.56% | 消除漂移（vs `distill_824` `50.10% / +0.0238`） |
| `exp004` / `exp004b` | `reg=0.055/0.065`（过正则） | 5,120 | 49.75% (-0.0309) / 50.10% (-0.0102) | 地主跌至 37.30% | `BASE_26411` 末期有效正则仅 `0.0138`，4× 过正则软化策略，回滚 |
| `EXP006_SEG1_SWA3` | `reg=0.015, clip=0.010, lr=2.4e-5`, `--no-role-balanced-advantage` | 10,240 | 50.92% ± 0.47% / +0.0357 | 37.81% (-0.725) / 64.02% (+0.796) | 恢复 2:1 优势标度后晋级冠军 |
| `SOUP_B` | `exp006` 三段 `0.34/0.33/0.33` Model Soup | 10,240 | 50.94% ± 0.47% / +0.0658 | 37.83% (-0.693) / 64.04% (+0.825) | 双 CI 下界 > 0，作为下轮起点 |
| `exp007` / `exp007b` | `agent_epoch=3, reg=0.018/0.020, oppT=0.25` | 10,240 | 50.49% (+0.0283) / 50.47% (+0.0219) | 农民跌 -0.66%~-0.78% | `ep=3` 使有效 KL 惩罚翻倍且窄池非传递漂移，止损 |
| `EXP009_SEG1_SWA3` | `SOUP_B` 起训，`ep=2, reg=0.013, lr=2.0e-5, oppT=1.0`, 双锚 + 贪心微探针 | 10,240 | 51.00% ± 0.48% / +0.0615 | 38.28% (-0.663) / 63.71% (+0.786) | vs `EXP006` `50.42% / +0.0566`，晋级 |
| `EXP009_SEG2_SWA3` | `exp009` 续训 `614→1256`（`1190/1200/1256` SWA） | 10,240 | 51.03% ± 0.49% / +0.0607 | 37.99% (-0.700) / 64.06% (+0.821) | vs `SEG1` `50.16%`，vs `SOUP_B` `50.57%`，TPU 段总冠军 |
| `exp010`（`w=0.25`） | 下调胜负权重 `w=0.25, lr=1.5e-5` | 10,240 | 50.82% ± 0.49% / +0.0469 | 38.03% / 63.61% | 炸弹高倍方差放大（`adv_std` 0.71→0.84），微探针告警早停 |

7 段实验总结出的纯 FP32 VRPO 健康监控区间：

- `agent/kl_unif` 保持在 `0.72–0.79`（相对起点下跌超 `-0.05` 说明过正则软化）。
- `clip_frac` 在 `0.05–0.09`、`kl_ref` 在 `2e-5 ~ 5e-5`、每 500 步 `ema_l2` 漂移 `<= 3.5`。
- `qv_lbd` 与 `qv_td1` 同步下降，比值收敛在 `4.0–4.5`。
- 自博弈 `game_steps_mean` 稳在 `32.3–32.7`，`return0_mean` 稳在 `-0.60 ~ -0.65`（拉长且回升至 `-0.48` 对应农民配合退化）。
- 对手池遥测拆分 `anchor_wp` / `rolling_wp`，每 150–200 步跑一次 1,024 局贪心双锚微探针（单锚 6–8s），可及时拦截局部非传递退化。

代码级前置修复同步合入：`losses.py`/`vrpo.py` 改为整批并行方差合并归一化优势（消除 `micro_batch=16` 局部方差）；`opponent_pool.py` 修复 `T<=0` 低温分支精确 one-hot；`scripts/tpu_orchestrator.py` 增加多锚点上传、`find_running_train_pid` 断线重连和 180s 超时重试。

## 4. `EXP009` 底座上的 Yomi 2.0 与 `w=0.5` 搜索消融

在 `EXP009_SEG2_SWA3` 上训练首版 `Yomi 2.0`（4.94M，16,000 步 WSD，2.90h）：留出 FP32 `val_nll = 0.2565`、`token_acc = 87.42%`、KV-Cache 误差 `4.77e-6`、4,096 样本合法/一致率 `100%`、暗牌命中率 `74.03%`（开 `69.13%` / 中 `74.04%` / 残 `78.86%`）。

同批修复了 `reconstruct_envs` 历史重建偏差（C++ `parse_history_str` 接入后偏差 0/8）、C++ `thread_local` 信念校验缓存（`2,030 ms → 10.25 ms`）及 `_ROLLOUT_TPU_B_BUCKETS` 静态封顶（XLA 编译数从 4,732 降至 0–3）。

4,096 局未见确认集（`seed=20269999`，混合配置 `BEST_SEARCH`：中盘 `rollout-crn B=16, K=4, t<0.65, greedy_q` + 残局 `tot<=22, B=16, kl_anchored beta=2.0`）：

| 对战与配置 | Role-Avg WP (±95% CI) | Role-Avg ADP (±95% CI) | 地主 / 农民 WR (ADP) | 均摊耗时（残局解率） |
|---|---:|---:|---|---:|
| `BEST_SEARCH (w=0.5)` vs `EXP009_SEG2_SWA3` | 51.27% ± 0.74% | +0.0703 ± 0.0536 | 37.55% (-0.734) / 64.99% (+0.875) | 44.31 ms（99.1%） |
| `BEST_SEARCH (w=0.5)` vs `BASE_26411` | 51.83% ± 0.81% | +0.1138 ± 0.0673 | 38.33% (-0.661) / 65.33% (+0.889) | 43.70 ms（99.0%） |
| `BEST_SEARCH (w=0.0)` vs `EXP009_SEG2_SWA3` | 50.51% ± 0.71% | +0.0371 ± 0.0506 | 36.77% (-0.770) / 64.26% (+0.844) | 44.56 ms（99.1%） |

`w=0.5` 在同盘 4,096 局上比 `w=0.0` 高出 `+0.76%` WP / `+0.0332` ADP。原因是有限粒子（`B=16`）叠加炸弹 2×–16× 收益重尾时，`w=0.0` 容易被极端炸弹粒子拉偏均值；`w=0.5` 的有界胜负项起方差收缩作用，也与策略训练目标一致。该结果后续驱动了 4×4090 上的 Expert Iteration，见 [cuda_4x4090.md](cuda_4x4090.md)。

## 5. 常用 Colab TPU 命令与 Drive 归档

前置条件：本机已登录 `colab` CLI（`~/.local/bin/colab`）与 `gdrive` CLI。

```bash
# 7.37M 高吞吐 BF16 预设（C=1024, MB=4, GA=4; 430-455 games/s）
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 --preset high_throughput_preset \
  --session doudizhu-v5e1 --label v2_vrpo_main --stop-when-done \
  -- --total-iterations 300 --checkpoint-interval 50 --seed 42

# 跨 24h 重建的多会话续训
bash scripts/launch_tpu_vrpo.sh \
  --tpu v5e1 --preset high_throughput_preset \
  --session doudizhu-v5e1-48h --label vrpo_48h \
  --max-train-hours 48 --max-checkpoints-to-keep 2 --drive-max-checkpoints 10 \
  --max-rebuilds 5 --sync-interval-sec 300 --stop-when-done \
  -- --checkpoint-interval 500 --checkpoint-minutes 20

# 22.77M 纯 FP32 长程后训练（双锚 + 微探针）
.venv/bin/python scripts/tpu_orchestrator.py train \
  -s doudizhu-v5e1-fp32-long --tpu v5e1 \
  --experiment-id vrpo_v5e1_exp009_med256x384_fp32_w05_ep2_reg013 \
  --train-module marvel.train \
  --opponent-checkpoint runs/drive_stage/base_cuda_26411/checkpoints/ckpt_26411.pt \
  --sync-interval-sec 300 --max-train-hours 23.5 --max-rebuilds 5 \
  --max-checkpoints-to-keep 3 --drive-max-checkpoints 10 --stop-when-done \
  -- \
  --algo-name vrpo --game-name doudizhu --device tpu \
  --amp-dtype none --tpu-matmul-precision high --tpu-eager-mode defer_and_fuse \
  --tpu-rollout-streams 2 --optimizer.muon-cast-dtype fp32 \
  --action-encoder-mode vocab --use-compile --compile-train-step \
  --model.architecture v1.3 --model.history-dim 256 --model.feature-dim 384 \
  --model.decoder-layers 6 --model.decoder-heads 8 \
  --model.state-layers 4 --model.action-layers 2 --model.fuse-layers 2 \
  --rollout-batch-size 512 --collect-batch-size 2048 --mini-batches 4 --grad-accum-steps 32 \
  --replay-buffer-scale 32 --ppo.agent-epoch 2 --vrpo.aux-epoch 4 \
  --vrpo.replay-buffer-device cpu --vrpo.replay-buffer-compact \
  --ppo.base-lr 2.0e-5 --vrpo.base-lr 1.5e-4 --ppo.base-clip-coef 0.010 --ppo.base-reg-coef 0.013 \
  --lr-stable-iterations 1500 --reg-stable-iterations 1500 --total-iterations 3000 \
  --doudizhu-win-reward-weight 0.5 --no-role-balanced-advantage --agent-merging-beta 0.995 \
  --opponent-pool-prob 0.25 --opponent-pool-temperature 1.0 \
  --opponent-pool-snapshot-interval 100 --opponent-pool-max-snapshots 8 --opponent-pool-batch-size 128 \
  --checkpoint-interval 100 --checkpoint-minutes 20 --param-stats-interval 50

# 性能分析与会话检查（用完务必确认零活跃会话）
python3 scripts/tpu_profile_vrpo.py --mode single --collect-batch-size 1024 --rollout-batch-size 1024 --mini-batches 4 --grad-accum-steps 4 --tpu-rollout-streams 2
python3 scripts/tpu_autotune.py --output-json /content/v5e1_autotune.json
colab sessions
```

Google Drive 根目录 `doudizhu/`（ID `1sb6iLR3s9gDNQ8Su_Wio5VKLMK6-Ut--`）关键归档：

| 资产 / 实验 | Drive ID | 说明 |
|---|---|---|
| `champion_ledger.json` | `1rsM0-0ox426wlJJjgdS6d1tby5aOsEXs` | 冠军账本 |
| `base_cuda_26411/checkpoints/ckpt_26411.pt` | `15DJOjlA_0g3TOPoo4CKDDbNIJ3v9zO1C` | 65.33 MiB 轻量提取起点 |
| `tpu_v5e1_exp006_v2_vrpo_main` | `1gMBR_fmj2PBg9dRAZmkCgiT2TqMtg1KH` | 7.37M 300 轮实测与 `v5e1_v2_strength_eval.json` |
| `distill_v5e1_exp001_med256x384` | `1CQ6meZLH_Wbh1zqC1Zvd96sg4VIVJAzI` | Stage 2A `SEED_W05`（`1xWYgsMoWBC8Nt2V8z547eGk9TDTGQBiS`） |
| `vrpo_v5e1_exp009` / `EXP009_SEG2_SWA3` | `1d2BCfJSoQQz42WiAVTD2kopHil1dd7ia` / `1hnaW6zlg-b-wW3c-fVkpf5jXshR4Nbo9` | TPU 22.77M 总冠军（SHA-256 `25c475f2593c...`, 116 MiB） |
| `yomi_v5e1_exp002_from_exp009_seg2` / `ckpt_16000.pt` | `11qX5iEvfIOfWMkKmWNJOsFwC4ToOtNpL` / `1CqL8FpcBKCejhI3uoHFxuDwLhMJy3qcN` | Yomi 2.0 4.94M（SHA-256 `4164645ffe60...`） |
| `search_v5e1_exp011_from_exp009_seg2` | `1LbbpBYUr0242AGcPvwzXVOX9-6WlbpEU` | `confirm_unseen_20269999.json`（`1a2SstFLF3pAy6wBRAoZC4b2s4t6649vT`） |
