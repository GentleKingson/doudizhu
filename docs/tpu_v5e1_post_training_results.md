# DouDiZhu TPU `v5e-1` 后训练、Yomi 2.0 与在线搜索实验报告

- **时间跨度**：2026-12-02 至 2026-12-05
- **起点基座**：Google Drive `doudizhu/landlord-mixed075-26411-27411-20261104/checkpoint_00026411_1793722151355827608.pt.gz`（CUDA 35.19 GB 快照，26,411 轮 / `3.25B` env steps）
- **硬件**：Colab TPU `v5e-1`（16.91 GiB HBM / 16 MiB VMEM / 128×128 MXU / 24 vCPUs / 47 GiB RAM）
- **对应设计方案**：[tpu_v5e1_post_training_plan.md](tpu_v5e1_post_training_plan.md)
- **冠军账本**：`champion_ledger.json`（Drive ID `1rsM0-0ox426wlJJjgdS6d1tby5aOsEXs`）

## 1. 阶段总览（Stage 0 – Stage 2B 初探）

| 阶段 | 核心产出（Drive ID） | 实测结果 | 裁决 |
|---|---|---|---|
| **Stage 0**：基座提取与 TPU 续训 | `base_cuda_26411/checkpoints/ckpt_26411.pt`（65.33 MiB，`15DJOjlA_0g3TOPoo4CKDDbNIJ3v9zO1C`）<br>`smoke_v5e1_resume_26411`（`1Z6HfZmc3b7ut3S_fyOWQ2aSZaHBwZBNd`） | 520 张量 CRC32 校验、0 NaN/Inf、`strict=True`；TPU 2-iter 续训冒烟通过（`critic_warmup` 轮 `qv_lbd` `0.299→0.130`，解冻轮 `0.063`，`pg=0.0004`） | PASS |
| **Stage 1**：Yomi 3.49M + Gate 1 | `yomi_v5e1_exp001_from26411`（`1c9Qji4YRAGhSh2VYOQO5WrnxK-5Da8uE`）<br>`ckpt_5499.pt`（`1xxJtmmPtjuh8bwkSeMYss63uxATjK_KJ`）<br>`gate1_verdict.json`（`1yo6PXdrRUBWxAk4VSoSe0iqk5lXlqwqh`） | Yomi 44.4× 提速后训 5,499 步（`1.535M` roots）：`val_token_acc=85.29%`、`val_nll=0.3064`、`rtg_mae=1.218`；KV-Cache 误差 `5.96e-8`。1,536 局实测：`critic-1step` `50.00% ± 0.77%`（ADP `-0.0039`），`local-subgame(B=16,F=8,beta=0.5)` `37.11% ± 3.00%`（ADP `-0.9844`） | Gate 1 NO-GO（先推进 Stage 2） |
| **Stage 2A**：`256/384/6L/8H` 联合蒸馏 | `distill_v5e1_exp001_med256x384`（`1CQ6meZLH_Wbh1zqC1Zvd96sg4VIVJAzI`）<br>`ckpt_824.pt`（`1BE6Hx0ylqs8lIc2IiPFTfv2xeTDUJEPV`）<br>`gate2a_eval_824.json`（`1iVvBFRGLoNBX9QzsMbWvTjhFGlpGeXLR`） | 45 min / 824 步（`843,776` 局，350 步后 DAgger）：`policy_kl=0.0136`，`top1_agree=95.5%`，Critic Pearson `r=0.94904`。开发集 2,048g vs `26411`：`50.39% ± 1.08%` / `+0.0352 ± 0.0741`；确认集 5,120g：**`49.98% ± 0.59%` / `+0.0125 ± 0.0426`** | Gate 2A PASS |
| **Stage 2B 初探**：BF16 vs 纯 FP32 | [tpu_v5e1_vrpo_med.json](../configs/tpu_v5e1_vrpo_med.json)<br>`vrpo_v5e1_exp002`（BF16，`11TJioCZSBpdZRtmdTAwCMsBnLjpyuowt`）<br>`vrpo_v5e1_exp003`（FP32，`14zxgN3yPkaW3uJpMH8wYdIcJOascjddM`，`ckpt_113.pt` `15xr-VLBAlEKuEq0Iiu5IWBzmPwmyD_ne`） | `mxu-med` 调优后 `R=512, u16` 达 `171.9 games/s`（相对 `R=1024, u32` 的 `24.1 games/s` 提升 7.1×）。5,120g 确认集：`exp002`（BF16）漂移至 `49.49% / -0.0234`；纯 FP32 `exp003` 消除漂移（vs `26411` `49.90% / +0.0152`，vs `distill_824` `50.10% / +0.0238`） | 确认纯 FP32 路线，转入长程精调 |

### 关键工程变更

- **流式轻量提取**（[extract_light_checkpoint.py](../scripts/extract_light_checkpoint.py)）：跳过 30.27 GiB CUDA Replay Buffer，流式提取 520 个模型与优化器张量（`35.19 GB → 65.33 MiB`）。
- **VRPO 后训练能力**（[marvel/training/vrpo.py](../marvel/training/vrpo.py)、[losses.py](../marvel/training/losses.py)、[opponent_pool.py](../marvel/runtime/opponent_pool.py)）：实现 `doudizhu_win_reward_weight`、`critic_warmup_iterations`、`role_balanced_advantage`、跨架构 `HistoricalOpponentPool`（20–25% 对抗冻结 `26411` + 滚动 EMA，带精确 Expected-SARSA 与 `trainable_seat_mask`）。
- **Yomi 44.4× 加速与 KV-Cache**（[yomi/runtime/sampler.py](../yomi/runtime/sampler.py)、[yomi/training/step.py](../yomi/training/step.py)、[yomi/model.py](../yomi/model.py)）：Collector 缓冲移回 CPU、向量化监督解析、固定 `(512, 177)` 静态微批（`11.46 s/step → 3.86 step/s`，XLA 缓存命中 `99.9%`）；推理实现前缀 Prefill + `DynamicCache` 增量解码（最大误差 `5.96e-8`）；修复 C++ `determinize_history_str` 中三带一（如 `L-AAAK`）规范化顺序 bug。
- **单进程配对评测与联合蒸馏**（[eval_kagami_vs_marvel.py](../scripts/eval_kagami_vs_marvel.py)、[marvel/distill.py](../marvel/distill.py)）。
- **长程编排稳健性**（[tpu_orchestrator.py](../scripts/tpu_orchestrator.py)、[persistence.py](../marvel/runtime/persistence.py)）：为远端执行加 180s 超时重试、`find_running_train_pid` 断点重连，以及 `gdrive` 瞬态网络错误指数退避重试。

## 2. Gate 1 与 Stage 2A/2B 初期对照数据

### 2.1 Gate 1：Yomi 3.49M + Kagami vs `MARVEL_26411`（`seed=20261201`，各 512 局）

| 配置 | Role-Avg WP (±95% CI) | Role-Avg ADP (±95% CI) | 地主 WP / ADP | 农民 WP / ADP |
|---|---:|---:|---:|---:|
| `critic-1step (B=16, beta=0.5)` | `50.00% ± 0.77%` | `-0.0039 ± 0.0503` | `42.58% / -0.305` | `57.42% / +0.297` |
| `critic-1step (B=16, beta=1.0)` | `50.00% ± 1.21%` | `-0.0156 ± 0.1046` | `42.19% / -0.336` | `57.81% / +0.305` |
| `local-subgame (B=16, F=8, beta=0.5)` | `37.11% ± 3.00%` | `-0.9844 ± 0.2957` | `23.83% / -1.594` | `50.39% / -0.375` |

### 2.2 Stage 2A & 2B 初期确认集（`seed=20269999`，5,120 局，FP32 贪心）

| 参评模型（`mxu-med`） | 对手 | Role-Avg WP (±95% CI) | Role-Avg ADP (±95% CI) | 地主 WP / ADP | 农民 WP / ADP |
|---|---|---:|---:|---:|---:|
| `Stage 2A distill_ema_824` (45 min) | `MARVEL_26411` | `49.98% ± 0.59%` | `+0.0125 ± 0.0426` | `38.52% / -0.687` | `61.45% / +0.712` |
| `Stage 2B exp002 vrpo_ema_400` (55 min BF16) | `MARVEL_26411` | `49.49% ± 0.73%` | `-0.0234 ± 0.0528` | `38.09% / -0.704` | `60.90% / +0.657` |
| `Stage 2B exp002 vrpo_ema_400` (55 min BF16) | `distill_ema_824` | `49.75% ± 0.68%` | `-0.0348 ± 0.0483` | `38.63% / -0.691` | `60.86% / +0.621` |
| **`Stage 2B exp003 fp32_ema_71` (40 min FP32)** | **`MARVEL_26411`** | **`49.90% ± 0.62%`** | **`+0.0152 ± 0.0469`** | `38.24% / -0.696` | **`61.56% / +0.727`** |
| **`Stage 2B exp003 fp32_ema_71` (40 min FP32)** | **`distill_ema_824`** | **`50.10% ± 0.49%`** | **`+0.0238 ± 0.0358`** | `38.16% / -0.706` | **`62.03% / +0.753`** |

> 在 50% 强策略前沿上，BF16（`exp002`）因 `clip_frac` 偏高（`0.18–0.25`）与 `kl_u → 0.72` 导致 `-0.49%` 漂移；切换纯 FP32（`exp003`，`clip_frac=0.06–0.09, kl_u=0.62`）消除漂移。

## 3. 纯 FP32 长程分段进化（`exp004` → `exp006` → `exp007` → `exp009/010`）

所有 Gate 评测均使用固定未见确认集 `seed=20269999`、纯 FP32 贪心推理（`batch_size=256`）。`exp004` 与 `exp006` 为 5,120 局（2,560 组配对），`exp007` 与 `exp009/010` 扩容至 10,240 局（5,120 组配对）。

### 3.1 第一轮：`exp004 / exp004b`（过正则根因定位，5,120 局）

| 段次 | 实验（Drive Folder ID） | 超参（`w / lr / reg / warmup`） | 候选（Drive ID） | vs `BASE_26411` WP / ADP | 地主 / 农民 WR (ADP) | vs `SEED_W05` | 裁决 |
|---|---|---|---|---:|---|---:|---|
| 起点 | `distill_v5e1_exp001` (`1CQ6meZLH_Wbh1zqC1Zvd96sg4VIVJAzI`) | 蒸馏 `w=0.5` | `SEED_W05` (`1xWYgsMoWBC8Nt2V8z547eGk9TDTGQBiS`) | `49.98% ± 0.59%` / `+0.0125 ± 0.0426` | `38.52% (-0.687)` / `61.45% (+0.712)` | — | 初始冠军 |
| Seg 1 | `vrpo_v5e1_exp004` (`1_dMjp2O1ZGowDpATVHmnDRdiLs4yGj1K`) | `0.5 / 4.0e-5 / 0.055 / 15` | `ema_617` (`1e8nGwpO4JVtQeRs3fVgA3Nvpe-TmlrT0`) | `49.75% ± 0.71%` / `-0.0309 ± 0.0545` | `37.89% (-0.735)` / `61.60% (+0.673)` | `50.16% / -0.0148` | 未晋级，回滚 |
| Seg 2 | `vrpo_v5e1_exp004b_rollback` (`17tBgX_Q8g2E1dyCDHFFnFFnaOIyBTS0h`) | `0.5 / 2.4e-5 / 0.065 / 20` | `ema_561` (`13ZWNsNVRuja15VjdqCww7uxZ7s_O8DoL`) | `50.10% ± 0.69%` / `-0.0102 ± 0.0517` | `37.30% (-0.781)` / `62.89% (+0.761)` | `50.31% / +0.0121` | 地主降 `-1.22%` 且 ADP 为负，止损 |

**根因**：`BASE_26411` 第 26,411 轮的真实有效正则仅为 `0.0138`（$0.1 \times (500/26411)^{0.5}$，有效 `clip_coef = 0.0087`）。`exp004/004b` 使用 `reg=0.055/0.065`（基座均衡态的 4.0×–4.7×），导致 `kl_unif` 从 `0.633` 压降至 `0.550`、`game_steps_mean` 从 `32.87` 拉长至 `33.76`，地主控牌锐度受损。

### 3.2 第二轮：`exp006 / exp006b`（正则对齐 `0.015` + `--no-role-balanced-advantage`，5,120 局）

将 `reg` 对齐至 `0.015`、`clip` 收紧至 `0.010`、`lr=2.4e-5`，并关闭 `role_balanced_advantage` 恢复原版 `2:1` 地主/农民优势标度：

| 段次 | 实验（Drive Folder ID） | 关键配方 | 候选（Drive ID） | `kl_unif` 走势 | vs `BASE_26411` WP / ADP | 地主 / 农民 WR (ADP) | vs 当前冠军 | 裁决 |
|---|---|---|---|---|---:|---|---:|---|
| Seg 1 | `vrpo_v5e1_exp006` (`1ENiLRGBZWMuFihZXq4vV6tTo8OX6ogbv`) | `w=0.5 / lr=2.4e-5 / reg=0.015 / clip=0.010` | **`EXP006_SEG1_SWA3`** (`1AYhzEGrIhpr_Q8UDSD9c9BlVzHDUyJP2`) | `0.644 → 0.754` | **`50.45% ± 0.67%` / `+0.0187 ± 0.0486`** | `38.40% (-0.705)` / `62.50% (+0.742)` | vs `SEED_W05`: `50.21% / +0.0113` | **晋级新冠军** |
| Seg 2 | `vrpo_v5e1_exp006` 续训 (`iter 602→1250`) | 同上（保留动量，`warmup=0`） | `ema_1250` (`1h6GHA0M_C_Gk3bPqbBdIORENCOgVBfgi`) | `0.767 → 0.773` | `50.25% ± 0.70%` / `+0.0395 ± 0.0695` | `38.36% (-0.680)` / `62.15% (+0.759)` | vs `EXP006`: `49.92% / +0.0148` | 高 ADP 参考，未替换冠军 |
| Seg 3 | `vrpo_v5e1_exp006b_rollback` (`1JTKkimMjW3PbIeliHGHATYUTmC0tmXta`) | `lr=1.44e-5 / reg=0.022 / clip=0.010` | `ema_600` (`1OI2Vu0z8FA-_UhEOqD37G5HRe-vfNsZE`) | `0.750 → 0.758` | `50.37% ± 0.65%` / `+0.0270 ± 0.0489` | `38.40% (-0.727)` / `62.34% (+0.780)` | vs `EXP006`: `50.02% / +0.0191` | 保留 `EXP006_SEG1_SWA3` |

三段实验均将地主 WR 稳在 `38.36%–38.40%`（相对 `SEED_W05` 仅差 `0.12%`），且全部实现 vs `BASE_26411` 的 WP 与 ADP 双正提升。

### 3.3 第三轮：三强 Model Soup + 整批优势归一化 + `exp007 / exp007b`（10,240 局）

**两项代码修复**（36/36 单测通过）：
1. **整批优势归一化**（`losses.py`、`vrpo.py`）：`VRPOTrainer` 在 `policy_epochs` 前用并行方差合并一次性算出整批 2,048 局的 `(batch_adv_mean, batch_adv_std)`，消除 `micro_batch=16` 的局部归一化方差。
2. **对手池 `T<=0` 精确 one-hot**（`opponent_pool.py`）：修复低温分支返回未锐化概率 `p` 的问题，使 Expected-SARSA 与采样动作一致。

| 候选 / 段次 | 来源 / 配方（Drive ID） | `kl_unif` / `clip_frac` | 10,240g vs `BASE_26411` WP / ADP | 地主 / 农民 WR (ADP) | 10,240g vs `EXP006_SEG1_SWA3` | 裁决 |
|---|---|---|---:|---|---:|---|
| `EXP006_SEG1_SWA3` | 基线冠军 (`1AYhzEGrIhpr_Q8UDSD9c9BlVzHDUyJP2`) | — | `50.92% ± 0.47%` / `+0.0357 ± 0.0378` | `37.81% (-0.725)` / `64.02% (+0.796)` | — | 保留为冠军 |
| `SOUP_A` | `0.50 / 0.30 / 0.20` 融合 (`1cELlYkh0TgYPZWaZXDFnr_qyZfLOsoyf`) | — | `50.91% ± 0.47%` / `+0.0643 ± 0.0438` | `37.87% (-0.689)` / `63.95% (+0.818)` | `49.90% / +0.0211` | H2H < 50%，归档 |
| **`SOUP_B`** | `0.34 / 0.33 / 0.33` 融合 (`1wF1N4JxSr9DDqsO9UXxcY652f5w5iUgd`) | — | **`50.94% ± 0.47%` / `+0.0658 ± 0.0442`** | `37.83% (-0.693)` / `64.04% (+0.825)` | `49.87% / +0.0141` | 双 CI 下界 > 0，作下轮起点 |
| `exp007` | `lr=4.5e-5 / reg=0.018 / ep=3 / oppT=0.25` (`1VnTnSOoS7G4R0JexFcEFv4cn34OucUj8`) | `0.752→0.656` / `0.147` | `50.49% ± 0.51%` / `+0.0283 ± 0.0405` | `37.60% (-0.716)` / `63.38% (+0.773)` | `49.92% / +0.0000` | 农民降 `-0.66%`，回滚 |
| `exp007b` | `lr=2.7e-5 / reg=0.020 / ep=3 / oppT=0.25` (`1QUtflwh-V83RL1OO9bCPiqxT18tnYp1a`) | `0.761→0.685` / `0.108` | `50.47% ± 0.48%` (`SWA3: 50.58%`) / `+0.0219` | `37.66%` / `63.28%` (`SWA3: 37.91%/63.24%`) | `50.14% / +0.0219` | 非传递退化，止损 |

**机理分析**：
1. `agent_epoch` 从 `2 → 3` 使单轮有效均匀 KL 惩罚增至 `exp006` 的 ~2.2×（叠加 `clip_frac` 升高时被裁剪样本策略梯度归零但 KL 正则仍生效，以及整批 `adv_std` 略大 ~10%）。
2. `exp007b` H2H 击败旧冠军（`50.18%`），但对 `BASE_26411` 的农民胜率下降 `-0.78%`，暴露窄对手池下的局部非传递漂移。

**基于 7 段实验总结的五维训练健康指标**：
1. **策略锐度**：`agent/kl_unif` 停泊于 `0.72–0.77`（相对起点 `Δ ∈ [-0.02, +0.05]`），连续下滑超 `-0.05` 即过正则软化。
2. **信赖域步幅**：`clip_frac ∈ [0.05, 0.09]`、`kl_ref ∈ [2e-5, 5e-5]`、每 500 步 `ema_l2` 漂移 `≤ 3.5`。
3. **Critic 跟踪**：`qv_lbd` 与 `qv_td1` 同步下降，`qv_lbd / qv_td1` 收敛至 `4.0–4.5`。
4. **自博弈动力学**：`game_steps_mean` 稳在 `32.3–32.7`、`return0_mean` 稳在 `-0.60 ~ -0.65`（拉长且回缩至 `-0.48` 对应农民配合退化）。
5. **无偏评估**：按固定外部锚点与滚动快照拆分对手池遥测，并在训中每 150–200 步执行 1,024 局贪心 `T=0.0` 双锚微探针（单锚耗时 6–8s）。

### 3.4 第四轮：双锚 + 贪心微探针 + `ep=2, reg=0.013`（`exp009` 连晋两段 & `exp010` Phase B，10,240 局）

落地三项轻量改动（38/38 单测通过）：编排器支持逗号分隔多锚点上传（`BASE_26411,EXP006_SEG1_SWA3`）、对手池遥测拆分 `anchor_wp` / `rolling_wp`、`VRPOTrainer` 内置贪心双锚微探针（`try/finally` 内严格恢复 `tpu_matmul_precision="high"`）。从 `SOUP_B` 启动，将 `agent_epoch` 回调至 `2`、`reg=0.013`（有效正则 `0.026`）、`lr=2.0e-5`、`oppT=1.0`：

| 段次 | 实验（Drive Folder ID） / 配方 | 候选（Drive ID） | 末态五维（`kl_u / clip / qv_lbd / gsteps / ret0`） | 10,240g vs `BASE_26411` WP / ADP | 地主 / 农民 WR (ADP) | 10,240g H2H | 裁决 |
|---|---|---|---|---:|---|---:|---|
| Phase A Seg 1 | `vrpo_v5e1_exp009` (`1d2BCfJSoQQz42WiAVTD2kopHil1dd7ia`)<br>`w=0.5 / ep=2 / reg=0.013 / lr=2.0e-5 / oppT=1.0` | `EXP009_SEG1_SWA3` (`588/600/613`, `14KIs_OALZjLFatqCEP_cCIDeIpfW4y9j`) | `0.772 / 0.068 / 0.068 / 32.49 / -0.630` | `51.00% ± 0.48%` / `+0.0615 ± 0.0395` | `38.28% (-0.663)` / `63.71% (+0.786)` | vs `EXP006`: `50.42% / +0.0566` | **晋级** |
| **Phase A Seg 2** | `vrpo_v5e1_exp009` 续跑 (`iter 614→1256`, `warmup=0`) | **`EXP009_SEG2_SWA3`** (`1190/1200/1256`, **`1hnaW6zlg-b-wW3c-fVkpf5jXshR4Nbo9`**) | `0.792 / 0.066 / 0.062 / 32.59 / -0.624` | **`51.03% ± 0.49%` / `+0.0607 ± 0.0411`**<br>(下界 `50.54%` / `+0.0196`) | **`37.99% (-0.700)` / `64.06% (+0.821)`** | vs `SEG1`: `50.16% / +0.0117`<br>vs `EXP006`: `50.53% / +0.0514`<br>vs `SOUP_B`: `50.57% / +0.0400` | **晋级总冠军**（SHA-256 `25c475f2593c...`, 116 MiB） |
| Phase B (`w=0.25`) | `vrpo_v5e1_exp010` (`1ebokv1OMzwf-4ByQhmYd21f1L5NNiKPC`)<br>`w=0.25 / lr=1.5e-5 / warmup=25` | `BLEND-2-tail` (`1HOvmaNbCRJyFljhGguMNcyLif0lRlpSE`)<br>`ckpt_300` (`1b5uCIBH9Ow9dKyz1gyAmqzolDQckhwUt`) | `0.803 / 0.047 / 0.130 / 32.50 / -0.616` | `50.82% ± 0.49%` / `+0.0469 ± 0.0396` | `38.03% (-0.698)` / `63.61% (+0.791)` | vs `SEG2`: `49.99% / +0.0043` | 微探针告警早停，保留 `EXP009_SEG2_SWA3` |

`w=0.25` 在 `iter=300` 后因炸弹高倍方差放大（`adv_std` 从 `0.71` 升至 `0.84`）引发过锐化（`kl_unif → 0.803`），微探针在第 450/600 步预警早停。

## 4. `EXP009_SEG2_SWA3` 底座上的 Yomi 2.0 与 Kagami 三路线在线搜索（`exp011`）

### 4.1 `ROLE_COMBO` 纯网络分角色参考（10,240 局，`seed=20269999`）

用地主 `EXP009_SEG1_SWA3` + 农民 `EXP009_SEG2_SWA3` 拼装（Drive ID `1GfX4mqotH3KD0yReeDghqZxly6_Rigtj`）：
- vs `BASE_26411`：`51.13% ± 0.49%` WP / `+0.0688 ± 0.0397` ADP（相对单权重仅 `+0.10%` WP / `+0.0080` ADP）。
- vs `EXP009_SEG2_SWA3`：`49.95% ± 0.26%` WP / `+0.0057 ± 0.0210` ADP。纯网络分角色拼装增益有限（`< +0.1%`）。

### 4.2 Yomi 2.0 信念模型（6 项独立 TPU 验收全部通过）

在 `EXP009_SEG2_SWA3 (22.77M)` 分布上训练 `yomi_v5e1_exp002_from_exp009_seg2`（Drive Folder `11qX5iEvfIOfWMkKmWNJOsFwC4ToOtNpL`，`256/6L/8H/belief_layers=2`，`4,935,426` 参数），`bf16 + torch.compile` 经 13,700 步常学习率（`4e-4`）+ 2,300 步 WSD 线性退火（共 2.90h），产出 `ckpt_16000.pt`（Drive ID `1CqL8FpcBKCejhI3uoHFxuDwLhMJy3qcN`，SHA-256 `4164645ffe60...`；审计报告 `1JMH_4gQESdPZDLpm6OhBKwTgtQ1d3eHI`）：

| 指标 | Stage 1 (`yomi_exp001`) | Yomi 2.0 (`yomi_exp002`) | 验收阈值 |
|---|---:|---:|---|
| 步数 / 参数量 | 5,499 / ~1.9M | **16,000 (WSD) / 4.94M** | 0 NaN/Inf（PASS） |
| 验证集 NLL（`4,083` roots, `seed=20268888`） | `0.3064` | **FP32 `0.2565` / BF16 `0.2565`** | `< 0.28`（PASS） |
| 验证集 Token Acc / RTG MAE | `85.29%` / — | **FP32 `87.42%` / BF16 `87.43%`**（Top-1 一致 100%）；RTG MAE `0.981` | `> 86.5%`（PASS） |
| 增量 KV-Cache vs 全序列最大误差（FP32） | — | **`4.77e-6`**（均值 `3.42e-7`；TPU `high` `6.79e-4`） | `< 1e-5`（PASS） |
| 256 Infoset × 16 粒子合法性 / 一致性 | — | **`100.0%` / `100.0%`**（`4,096 / 4,096`） | `100%`（PASS） |
| 暗牌真实手牌命中率（开 / 中 / 残） | — | 总计 **`74.03%`**（`69.13%` / `74.04%` / **`78.86%`**，残局去重比 `36.7%`） | PASS |

### 4.3 三路线搜索引擎与 TPU 编译优化（67/67 单测通过）

1. **修复 Rollout 历史重建偏差**：C++ 实现三方时间线解析 `parse_history_str` / `parse_history_strs` 接入 `kagami/search/`，`reconstruct_envs` 续跑 vs 原生 `EnvBatch` 偏差 `0/8`。
2. **三路线引擎与统一效用函数** `u(r; w) = (1 - w)·r + w·sign(r)·role_scale(2, 1, 1)`：实现 `rollout-crn`（批量 CRN + Top-K 剪枝）、`critic-lookahead`、`endgame-exact`（多线程 C++ 两队零和 Alpha-Beta + 置换表 `solve_endgame_histories`，对暴力 minimax 误差 `0.00`）及中残局组合 `hybrid`。
3. **TPU 采样与静态编译优化**：
   - C++ `thread_local` 校验缓存 `InfosetBeliefCtx`（`2,030ms → 10.25ms`）+ 静态 `KVCache` 与 `(infoset, prefix)` 去重，Yomi 采样提速 56×（批量 `16.4 ms/infoset`）。
   - `_ROLLOUT_TPU_B_BUCKETS` 封顶至 `(64, 128, 256)`，消除动态切片并加 `--no-endgame-critic-fallback` 跳过 15.37M `CentralCritic`，XLA 编译数从 `4,732` 降至 `0–3`（缓存命中 `99.8%–99.9%`），4,096 局评测耗时 `57 min`。

### 4.4 开发集赛马与帕累托表（`seed=20261201`，vs FP32 `EXP009_SEG2_SWA3`，`w=0.5`）

完整汇总：`horserace_dev_20261201.json`（Drive ID `1-WWuGbhzH_gFEFvCzIKiYQ22Ban3Wl5h`）。

- **L1 初筛（512 局）**：`rollout-crn`（`B=16, K=4, t<0.72, greedy-Q`）达 `51.76% ± 1.91%` / `+0.1406 ± 0.1263`；`endgame-exact`（`tot<=24, kl_anchored beta=2.0`）达 `50.59% ± 0.66%` / `+0.0391 ± 0.0417`（`tot<=28` 跌至 `48.44%` 淘汰）；`critic-lookahead` 淘汰（`D=0` `49.80% / +0.0000`，`D=1` 地主跌至 `29.69%` 且 `6,944 ms/call`）。
- **L2 深化（1,024 局，FP32 `high`）**：

| 档位 | 配置（`w=0.5`） | 触发率 (`mid/eg`) | 均摊 `ms/步` | 批量 `ms/次` (`p95`) | 单决策 `p95` (`ms`) | 残局精确率 | Role-Avg WP (±95% CI) | Role-Avg ADP (±95% CI) | 地主 / 农民 WR (ADP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| T0 基线 | `EXP009_SEG2_SWA3` 纯网络 | `0.0%` | `0.00` | — | — | — | `50.00%` | `+0.0000` | `~36.6% / ~63.4%` |
| T1 极速残局 | `eg24, B=16, kl beta=2.0` | `10.7%` (`0/2,019`) | `4.64` | `43.4` (`71.2`) | `1333.5` | `96.5%` | `50.49% ± 0.43%` | `+0.0488 ± 0.0453` | `39.26% (-0.520)` / `61.72% (+0.617)` |
| T2 轻量混合 | 中盘 `B=8, t<0.65` + 残局 `tot<=22, B=8` | `20.5%` (`2,372/1,531`) | `32.48` | `158.2` (`383.1`) | `623.8` | `99.4%` | `51.95% ± 1.37%` | `+0.1504 ± 0.0984` | `40.82% (-0.426)` / `63.09% (+0.727)` |
| **T3 (`BEST_SEARCH`)** | **中盘 `B=16, K=4, t<0.65, gq` + 残局 `tot<=22, B=16, kl2`** | `21.1%` (`2,420/1,595`) | **`46.62`** | `221.2` (`411.2`) | `692.8` | **`99.2%`** | **`52.15% ± 1.52%`** | **`+0.1211 ± 0.1116`** | **`41.80% (-0.363)`** / `62.50% (+0.605)` |
| T4 宽触发混合 | 中盘 `B=16, K=4, t<0.72, gq` + 残局 `tot<=22, B=16, kl2` | `23.9%` (`3,002/1,555`) | `55.18` | `231.2` (`382.7`) | `763.4` | `99.3%` | `51.86% ± 1.63%` | `+0.1367 ± 0.1068` | `40.82% (-0.410)` / `62.89% (+0.684)` |
| *(纯路线 1)* | 纯 `rollout-crn B=16, K=4, t<0.72, gq` | `17.9%` (`3,423/0`) | `58.81` | `328.4` (`409.7`) | `749.6` | — | `51.46% ± 1.61%` | `+0.1094 ± 0.1037` | `40.62% (-0.441)` / `62.30% (+0.660)` |

混合架构在同配置下棋力与延迟均优于纯 Rollout；收紧中盘触发门控至 `top1 < 0.65` 避免了用有限粒子覆盖网络已高确信着法。

### 4.5 独立未见确认集与 `w=0.0` 消融（`seed=20269999`，三组各 4,096 局）

汇总：`confirm_unseen_20269999.json`（Drive ID `1a2SstFLF3pAy6wBRAoZC4b2s4t6649vT`，`search_v5e1_exp011_from_exp009_seg2` 文件夹 `1LbbpBYUr0242AGcPvwzXVOX9-6WlbpEU`）：

| 对战与配置（FP32 `high`） | 局数 | Role-Avg WP (±95% CI) | Role-Avg ADP (±95% CI) | 地主 / 农民 WR (ADP) | 炸弹局率 (均/局) | 均摊 `ms/步` (残局精确率) |
|---|---:|---:|---:|---|---:|---:|
| *参考：纯 `EXP009_SEG2_SWA3` vs `BASE_26411`* | *10,240* | *`51.03% ± 0.49%`* | *`+0.0607 ± 0.0411`* | *`37.99% (-0.700)` / `64.06% (+0.821)`* | — | *`0.00`* |
| **① `BEST_SEARCH (w=0.5)` vs `EXP009_SEG2_SWA3`** | **4,096** | **`51.27% ± 0.74%`**<br>(下界 `50.53%`) | **`+0.0703 ± 0.0536`**<br>(下界 `+0.0167`) | `37.55% (-0.734)` / `64.99% (+0.875)` | `42.4%` (`0.499`) | `44.31` (`99.1%`) |
| **② `BEST_SEARCH (w=0.5)` vs `BASE_26411`** | **4,096** | **`51.83% ± 0.81%`**<br>(下界 `51.02%`) | **`+0.1138 ± 0.0673`**<br>(下界 `+0.0465`) | `38.33% (-0.661)` / `65.33% (+0.889)` | `42.7%` (`0.504`) | `43.70` (`99.0%`) |
| **③ `BEST_SEARCH (w=0.0)` vs `EXP009_SEG2_SWA3`** | **4,096** | `50.51% ± 0.71%`<br>(下界 `49.80%`) | `+0.0371 ± 0.0506`<br>(下界 `-0.0135`) | `36.77% (-0.770)` / `64.26% (+0.844)` | `42.6%` (`0.503`) | `44.56` (`99.1%`) |

**`w=0.5` vs `w=0.0` 消融结论**：同盘 4,096 局上，`w=0.5` 高出 `+0.76%` WP / `+0.0332` ADP（地主、农民两端同向提升）且略降炸弹频率。在有限粒子（`B=16`）叠加炸弹重尾倍乘（`2×–16×`）下，`w=0.0` 易被极端炸弹粒子主导均值；`w=0.5` 的有界胜负项起方差收缩作用，同时与 `EXP009_SEG2_SWA3` 的训练目标一致。

> 基于上述 `BEST_SEARCH` 的显著净增益（`+1.27%` WP / `+0.0703` ADP），Stage 3 离线搜索蒸馏（Expert Iteration）获得放行，后续在 4×RTX 4090 上实施，详见 [compshare_4x4090_phase1_gonogo_report.md](compshare_4x4090_phase1_gonogo_report.md) 与 [compshare_4x4090_phase2b_ei_report.md](compshare_4x4090_phase2b_ei_report.md)。

## 5. 常用复现命令（24h 纯 FP32 长程续跑）

```bash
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
```
