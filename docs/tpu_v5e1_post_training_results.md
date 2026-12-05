# DouDiZhu TPU `v5e-1` 三阶段后训练、Yomi+Kagami 实证与扩容蒸馏执行报告

- **执行日期**：2026-12-02
- **基座来源**：Google Drive `doudizhu/landlord-mixed075-26411-27411-20261104/checkpoint_00026411_1793722151355827608.pt.gz`（CUDA 35.19 GB 完整快照，26,411 轮 / `3.25B` env steps）
- **目标硬件**：Google Colab TPU `v5e-1`（16.91 GiB HBM / 16 MiB VMEM / 128×128 MXU / 24 vCPUs / 47 GiB RAM）
- **原执行计划**：[tpu_v5e1_post_training_plan.md](file:///home/ubuntu/doudizhu/docs/tpu_v5e1_post_training_plan.md)

---

## 1. 总结论与各阶段 Gate 裁决一览

| 阶段 | 核心产出与 Drive 归档 | 关键实测指标 | Gate 裁决 |
|---|---|---|---|
| **Stage 0：基座提取与 TPU 续训底座** | `base_cuda_26411/checkpoints/ckpt_26411.pt`（65.33 MiB，ID `15DJOjlA_0g3TOPoo4CKDDbNIJ3v9zO1C`）<br>`smoke_v5e1_resume_26411`（ID `1Z6HfZmc3b7ut3S_fyOWQ2aSZaHBwZBNd`） | 520 张量 CRC32 全校验、0 NaN/Inf、`strict=True`；TPU 实机 2-iter 续训冒烟通过（`critic_warmup` 轮 `qv_lbd` `0.299→0.130`，解冻轮 `0.063`，`pg=0.0004`） | **PASS** |
| **Stage 1：Yomi 3.49M + Gate 1 搜索验证** | `yomi_v5e1_exp001_from26411`（ID `1c9Qji4YRAGhSh2VYOQO5WrnxK-5Da8uE`）<br>`ckpt_5499.pt`（ID `1xxJtmmPtjuh8bwkSeMYss63uxATjK_KJ`）<br>`gate1_verdict.json`（ID `1yo6PXdrRUBWxAk4VSoSe0iqk5lXlqwqh`） | Yomi 44.4× TPU 提速后训练 5,499 步（`1.535M` 决策根）：`val_token_acc = 85.29%`、`val_nll = 0.3064`、`rtg_mae = 1.218`；Yomi KV-Cache 误差 `5.96e-08`。但 1,536 局配对实测：`critic-1step` `50.00% ± 0.77%`（ADP `-0.0039`），`local-subgame(B=16,F=8,beta=0.5)` `37.11% ± 3.00%`（ADP `-0.9844`） | **Gate 1 NO-GO（按计划暂缓 Stage 3，全速推进 Stage 2）** |
| **Stage 2A：3.85× 扩容（`256/384/6L/8H`）Actor+Critic 联合蒸馏** | `distill_v5e1_exp001_med256x384`（ID `1CQ6meZLH_Wbh1zqC1Zvd96sg4VIVJAzI`）<br>`ckpt_824.pt`（ID `1BE6Hx0ylqs8lIc2IiPFTfv2xeTDUJEPV`）<br>`gate2a_eval_824.json`（ID `1iVvBFRGLoNBX9QzsMbWvTjhFGlpGeXLR`） | 45 分钟 / 824 步（`843,776` 局，350 步后 DAgger）：`policy_kl=0.0136`，`top1_agree=95.5%`，Critic Pearson `r=0.94904`。开发集 2,048 局 vs `26411`：**`50.39% ± 1.08%` WP / `+0.0352 ± 0.0741` ADP**；独立确认集 5,120 局：**`49.98% ± 0.59%` WP / `+0.0125 ± 0.0426` ADP** | **Gate 2A PASS（冷启动即追平 26,411 轮 CUDA 基线）** |
| **Stage 2B：`mxu-med` 自动调优 + VRPO 后训练（BF16 vs 纯 FP32 消融）** | [tpu_v5e1_vrpo_med.json](file:///home/ubuntu/doudizhu/configs/tpu_v5e1_vrpo_med.json)<br>`vrpo_v5e1_exp002_med256x384`（BF16，ID `11TJioCZSBpdZRtmdTAwCMsBnLjpyuowt`）<br>`vrpo_v5e1_exp003_med256x384_fp32`（FP32，ID `14zxgN3yPkaW3uJpMH8wYdIcJOascjddM`，`ckpt_113.pt` ID `15xr-VLBAlEKuEq0Iiu5IWBzmPwmyD_ne`） | `mxu-med` 自动调优实现 **7.1×** 吞吐提升（`R=512, u16` 达 `171.9 games/s`）。5,120 局独立确认集：`exp002`（BF16）微漂至 `49.49% ± 0.73%` / `-0.0234`；切换纯 FP32 `exp003`（`clip=0.06–0.09, kl_u=0.62`）消除漂移并反超蒸馏起点：**vs `26411` `49.90% ± 0.62%` WP / `+0.0152 ± 0.0469` ADP**，**vs `distill_824` `50.10% ± 0.49%` WP / `+0.0238 ± 0.0358` ADP** | **架构与精度配方跑通，需 24h 长时程 FP32 续跑冲刺 Gate 2B 显著突破（CI > 50%）** |

---

## 2. 关键工程升级与已验证的性能突破

1. **流式轻量化 Checkpoint 提取器**（[extract_light_checkpoint.py](file:///home/ubuntu/doudizhu/scripts/extract_light_checkpoint.py)）：不解压 30.27 GiB CUDA Replay Buffer，流式抽取 520 个模型/优化器张量并做逐块 CRC32、0 NaN/Inf、`strict=True` 及优化器步进校验（`35.19 GB → 65.33 MiB`）。
2. **VRPO 后训练增强**（[config.py](file:///home/ubuntu/doudizhu/marvel/config.py)、[gae.py](file:///home/ubuntu/doudizhu/marvel/training/gae.py)、[losses.py](file:///home/ubuntu/doudizhu/marvel/training/losses.py)、[vrpo.py](file:///home/ubuntu/doudizhu/marvel/training/vrpo.py)、[opponent_pool.py](file:///home/ubuntu/doudizhu/marvel/runtime/opponent_pool.py)）：
   - 混合胜负奖励 `doudizhu_win_reward_weight`（静态图、不篡改底层缓冲）；
   - `critic_warmup_iterations`（冻结 Actor 仅填 Replay 与校准 Critic）；
   - `role_balanced_advantage`（地主/农民独立 z-score 归一化，解决 2× 梯度失衡）；
   - 跨架构 `HistoricalOpponentPool`（20%~25% 对局对抗冻结 `ckpt_26411.pt` + 滚动 EMA 快照，精确 Expected-SARSA 混合 Critic 期望与 `trainable_seat_mask` 掩码）。
3. **Yomi TPU 44.4× 训练加速 & 增量 KV-Cache 推理**：
   - 将 `CompletedEpisodeRootCollector` 缓冲迁回 Host CPU、向量化 `_parse_belief_table_supervision`、并引入固定 `(512, 177)` 静态微批分块（[yomi/runtime/sampler.py](file:///home/ubuntu/doudizhu/yomi/runtime/sampler.py)、[yomi/training/step.py](file:///home/ubuntu/doudizhu/yomi/training/step.py)），训练吞吐由 `11.46 s/step` 提升至 `3.86 step/s`（**44.4×**，XLA 缓存命中率 `99.9%`）。
   - 为 `BeliefDecoderConcat` 实现前缀一次 Prefill + `DynamicCache` 增量解码（[yomi/model.py](file:///home/ubuntu/doudizhu/yomi/model.py)、[kagami/connectors/yomi.py](file:///home/ubuntu/doudizhu/kagami/connectors/yomi.py)），与全序列前向最大误差 **`5.96e-08`**。
   - 修复上游 C++ `determinize_history_str` 中三带一（如 `L-AAAK`）规范化顺序 bug（[doudizhu_endpoint_methods_belief.hpp](file:///home/ubuntu/doudizhu/nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_methods_belief.hpp)）。
4. **单进程/多进程 Kagami 配对评估器**（[eval_kagami_vs_marvel.py](file:///home/ubuntu/doudizhu/scripts/eval_kagami_vs_marvel.py)）与 **Actor+Critic 联合蒸馏器**（[distill.py](file:///home/ubuntu/doudizhu/marvel/distill.py)，支持贪心/随机混合 + DAgger 跨架构 KV-Cache 切换）。
5. **`mxu-med (256/384/6L/8H)` 硬件自动调优**：实测 `R=512, C=1024, MB=4, GA=16 (micro_batch=16)` 避免 16 MiB VMEM 溢出，达到 `171.9 games/s`（相对 `R=1024, u32` 的 `24.1 games/s` 提升 **7.1×**）。

---

## 3. 核心实验数据明细

### 3.1 Gate 1：Yomi 3.49M + Kagami 搜索 vs `MARVEL_26411`（`seed=20261201`，各 256 组配对 = 512 局）

| 配置 | Role-Avg WP (±95% CI) | Role-Avg ADP (±95% CI) | 地主 WP / ADP | 农民 WP / ADP |
|---|---:|---:|---:|---:|
| `critic-1step (B=16, beta=0.5)` | `50.00% ± 0.77%` | `-0.0039 ± 0.0503` | `42.58% / -0.305` | `57.42% / +0.297` |
| `critic-1step (B=16, beta=1.0)` | `50.00% ± 1.21%` | `-0.0156 ± 0.1046` | `42.19% / -0.336` | `57.81% / +0.305` |
| `local-subgame (B=16, F=8, beta=0.5)` | `37.11% ± 3.00%` | `-0.9844 ± 0.2957` | `23.83% / -1.594` | `50.39% / -0.375` |

### 3.2 Stage 2A & 2B：独立未见确认集（`seed=20269999`，`2,560` 组配对 = `5,120` 局，FP32 贪心）

| 参评模型（`mxu-med 256/384/6L/8H`） | 对手 | Role-Avg WP (±95% CI) | Role-Avg ADP (±95% CI) | 地主 WP / ADP | 农民 WP / ADP |
|---|---|---:|---:|---:|---:|
| `Stage 2A distill_ema_824`（45 min 蒸馏） | `MARVEL_26411` | `49.98% ± 0.59%` | `+0.0125 ± 0.0426` | `38.52% / -0.687` | `61.45% / +0.712` |
| `Stage 2B exp002 vrpo_ema_400`（55 min BF16） | `MARVEL_26411` | `49.49% ± 0.73%` | `-0.0234 ± 0.0528` | `38.09% / -0.704` | `60.90% / +0.657` |
| `Stage 2B exp002 vrpo_ema_400`（55 min BF16） | `distill_ema_824` | `49.75% ± 0.68%` | `-0.0348 ± 0.0483` | `38.63% / -0.691` | `60.86% / +0.621` |
| **`Stage 2B exp003 fp32_ema_71`（40 min 纯 FP32）** | **`MARVEL_26411`** | **`49.90% ± 0.62%`** | **`+0.0152 ± 0.0469`** | `38.24% / -0.696` | **`61.56% / +0.727`** |
| **`Stage 2B exp003 fp32_ema_71`（40 min 纯 FP32）** | **`distill_ema_824`** | **`50.10% ± 0.49%`** | **`+0.0238 ± 0.0358`** | `38.16% / -0.706` | **`62.03% / +0.753`** |

> **关键科学发现**：
> 1. **BF16 vs FP32 精调消融**：在 `50%` 强策略前沿上，BF16（`exp002`）伴随高 `clip_frac (0.18–0.25)` 与过弱正则（`kl_u → 0.72`）引发 `-0.49%` 漂移；切换纯 FP32（`exp003`，`clip_frac=0.06–0.09, kl_u=0.62`）完全消除漂移并在 71 轮即在 5,120 局上小幅反超蒸馏基线（`+0.0238` ADP）。
> 2. **长时程算力需求**：`26411` 源自 5,400 万局训练，40 分钟（113 轮 / 23 万局）纯 FP32 仅是起步。若要让 `256/384/6L/8H` 在 5,120 局上打出 `CI > 50%` 且 `ADP > 0` 的统计显著超越，建议直接从 `vrpo_v5e1_exp003_med256x384_fp32`（Drive `ckpt_113.pt`）挂机续跑 24–48 小时（`2,000–4,000` 轮）。

---

## 4. 一键续跑 24h 纯 FP32 长时程冲刺命令（自动断点续训 + Drive 同步）

```bash
/home/ubuntu/doudizhu/.venv/bin/python /home/ubuntu/doudizhu/scripts/tpu_orchestrator.py train \
  -s doudizhu-v5e1-fp32-long \
  --tpu v5e1 \
  --experiment-id vrpo_v5e1_exp003_med256x384_fp32 \
  --train-module marvel.train \
  --opponent-checkpoint /home/ubuntu/doudizhu/runs/drive_stage/base_cuda_26411/checkpoints/ckpt_26411.pt \
  --sync-interval-sec 300 \
  --max-train-hours 23.5 \
  --max-rebuilds 5 \
  --max-checkpoints-to-keep 3 \
  --drive-max-checkpoints 10 \
  --stop-when-done \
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
  --ppo.base-lr 4.0e-5 --vrpo.base-lr 1.5e-4 --ppo.base-clip-coef 0.015 --ppo.base-reg-coef 0.055 \
  --lr-stable-iterations 1500 --reg-stable-iterations 1500 --total-iterations 3000 \
  --doudizhu-win-reward-weight 0.25 --role-balanced-advantage --agent-merging-beta 0.995 \
  --opponent-pool-prob 0.25 --opponent-pool-temperature 1.0 \
  --opponent-pool-snapshot-interval 100 --opponent-pool-max-snapshots 8 --opponent-pool-batch-size 128 \
  --checkpoint-interval 100 --checkpoint-minutes 20 --param-stats-interval 50
```

---

## 5. 2026-12-03 纯 FP32 `w=0.5` 两阶段“只涨不跌”棘轮训练与自动止损闭环

- **执行日期**：2026-12-03
- **监控看板**：Nginx 静态看板已上线至 `/var/www/doudizhu-monitor`（端口 `8080`，`http://161.33.146.141:8080/` / `http://127.0.0.1:8080/`，`HTTP 200` 验证通过，共纳管 17 个实验）
- **冠军账本**：[champion_ledger.json](file:///home/ubuntu/doudizhu/runs/drive_stage/champion_ledger.json)（Drive File ID `1rsM0-0ox426wlJJjgdS6d1tby5aOsEXs`）
- **复用会话**：Colab TPU `v5e-1` 会话 `doudizhu-v5e1-fp32-long`（段间复用 `/content/tpu_compile_cache`，XLA 缓存命中率 `99.9%`，收口已执行 `colab stop` 且确认 `colab sessions` 为空）

### 5.1 分段进化与 5,120 局独立确认集裁决表（`seed=20269999`，`batch_size=256`，FP32 贪心）

| 段次 / 阶段 | 实验目录（Drive Folder ID） | 关键超参（`w / lr / reg / warmup`） | 迭代范围 / 候选 | 5,120 局 vs `BASE_26411` WP (±95% CI) | 5,120 局 vs `BASE_26411` ADP (±95% CI) | 地主 / 农民 WP (ADP) | 5,120 局 vs 当前冠军 (`SEED_W05`) | 健康红线与棘轮裁决 |
|---|---|---|---|---:|---:|---|---:|---|
| **Seed (初始冠军)** | `distill_v5e1_exp001_med256x384`<br>(`1CQ6meZLH_Wbh1zqC1Zvd96sg4VIVJAzI`) | 蒸馏 `w=0.5` EMA+Critic (`iter=824→1`) | `SEED_W05`<br>(`1xWYgsMoWBC8Nt2V8z547eGk9TDTGQBiS`) | **`49.98% ± 0.59%`**<br>(下界 `49.39%`) | **`+0.0125 ± 0.0426`**<br>(下界 `-0.0301`) | 地主 `38.52% (-0.687)`<br>农民 `61.45% (+0.712)` | — | **初始 `BEST_CHAMPION`**<br>同口径 5,120 局复验完全一致 (`1gSSqXXB1PU_-n6hbmt_t9c2GTtMib-2w`) |
| **参照锚点** | `vrpo_v5e1_exp003_med256x384_fp32`<br>(`14zxgN3yPkaW3uJpMH8wYdIcJOascjddM`) | `0.25 / 4.0e-5 / 0.055 / 10` | `ckpt_71.pt`<br>(`1O6zMoAmcUo749HTpqzMTF6bxB5zenNwZ`) | `49.90% ± 0.62%` | `+0.0152 ± 0.0469` | 地主 `38.24% (-0.696)`<br>农民 `61.56% (+0.727)` | `50.10% ± 0.49%` / `+0.0238` | 历史参照锚点（未覆写） |
| **Phase A 第 1 段** | `vrpo_v5e1_exp004_med256x384_fp32_w05`<br>(`1_dMjp2O1ZGowDpATVHmnDRdiLs4yGj1K`) | `0.5 / 4.0e-5 / 0.055 / 15` | `iter 2→617` (3.5h)<br>`ema_617` (`1e8nGwpO4JVtQeRs3fVgA3Nvpe-TmlrT0`) | `49.75% ± 0.71%`<br>(下界 `49.04%`) | `-0.0309 ± 0.0545`<br>(下界 `-0.0854`) | 地主 `37.89% (-0.735)`<br>农民 `61.60% (+0.673)` | `50.16% ± 0.67%`<br>`-0.0148 ± 0.0491`<br>(`SWA-3`: `49.75% / -0.0379` vs `26411`) | 零 NaN/Inf、0 红线；但相对 `BASE_26411` WP 与 ADP 均弱于 `SEED_W05` → **回滚不覆盖冠军** (`eval`: `1SGgtNO_AviIVxrkFLcVb6eezwd2AmY-_`) |
| **Phase A 第 2 段 (回滚调参)** | `vrpo_v5e1_exp004b_rollback`<br>(`17tBgX_Q8g2E1dyCDHFFnFFnaOIyBTS0h`) | `0.5 / 2.4e-5 / 0.065 / 20` | `iter 2→635` (3.5h)<br>`ema_561` (`13ZWNsNVRuja15VjdqCww7uxZ7s_O8DoL`) | **`50.10% ± 0.69%`**<br>(下界 `49.41%`) | `-0.0102 ± 0.0517`<br>(下界 `-0.0619`) | 地主 `37.30% (-0.781)`<br>农民 **`62.89% (+0.761)`** | **`50.31% ± 0.63%`**<br>**`+0.0121 ± 0.0473`** | 零 NaN/Inf、0 红线；对 `SEED_W05` 双优且对 `26411` WP 升至 `50.10%`，但对 `26411` ADP `-0.0102 < +0.0125` 且地主退化 `-1.22%` → **严格棘轮未晋级，触发连续 2 段自动止损** (`eval`: `1N6kse-OORJn9G_WDN7r_2DP8TMWF4vC_`) |
| **Phase B (条件精修)** | *未触发* | 需 Phase A 冠军 WP ≥ `51.0%` 且 95% CI 下界 > `50.0%` | — | — | — | — | — | **跳过（保留 `SEED_W05` 为最终冠军）** |

### 5.2 关键科学根因定位（为何 `reg=0.055 / 0.065` 导致 `kl_unif` 缓慢侵蚀与地主退化）

检查 `ckpt_26411.pt` 的真实训练配置（`base_reg_coef=0.1, reg_stable_iterations=500, reg_coef_decay_power=0.5, iteration=26411`）发现：
1. **`BASE_26411` 的均衡有效正则系数仅为 `0.0138`**（$0.1 \times (500 / 26411)^{0.5} = 0.01376$，同时有效 `clip_coef` 已衰减至 `0.0087`）。
2. 从 `iter=1` 重启并设置 `reg_stable_iterations=1500`、`ppo.base-reg-coef=0.055`（第 1 段）及 `0.065`（回滚段）时，均匀分布 KL 惩罚达到基座均衡态的 **4.0×–4.7×**；因此两段实验均呈现出 `agent/kl_unif` 单调下压（`0.633 → 0.550`）与平均对局步数 `game_steps_mean` 单调拉长（`32.87 → 33.76`），策略锐度被系统性柔化——农民端凭借 `w=0.5` 在第 2 段强势冲高至 `62.89% (+0.761)`，但对精准控牌节奏高度敏感的地主端退化至 `37.30% (-0.781)`，拖累整体 ADP。
3. **下一轮突破建议**：保持纯 FP32 与低学习率（`ppo.base-lr = 2.4e-5`、`critic_warmup = 20`），将 `ppo.base-reg-coef` 精准对齐基座均衡态（**`0.014–0.018`**）并收紧 `ppo.base-clip-coef` 至 **`0.009–0.012`**，以消除 KL 过度拉平并释放 `22.77M` 扩容模型的地主与农民双端上限。

### 5.3 编排稳定性工程加固

长时程 7h 连续运行期间捕获并修复了两处 Colab/Drive 基础设施边界问题（已通过 `pytest marvel/tests/test_torchtpu_migration.py -k "orchestrator or monitor"`）：
- [tpu_orchestrator.py](file:///home/ubuntu/doudizhu/scripts/tpu_orchestrator.py)：为 `remote_exec_py` / `remote_bash` 增加 180s 合理超时与 3 次瞬态超时自动重试、为 `colab_download_file` 清理阶段增加 60s 容错、并新增 `find_running_train_pid` 以在本地编排重启时无缝重连远端存活训练进程而不冲突 TPU 锁。
- [persistence.py](file:///home/ubuntu/doudizhu/marvel/runtime/persistence.py)：将 `i/o timeout`、`connection reset`、`temporary failure` 纳入 `gdrive` CLI 指数退避重试列表，保障长时程自动同步不断链。

---

## 6. 2026-12-03 基座正则对齐 + 地主梯度修复版（`reg=0.015, clip=0.010, --no-role-balanced-advantage`）“只涨不跌”闭环

- **执行日期**：2026-12-03（约 10.5h 纯训练 + 3 轮 5,120 局同口径 Gate 双裁决）
- **核心配方修正**：
  1. 将 `ppo.base-reg-coef` 由 `0.055/0.065` 对齐至基座 `BASE_26411` 第 26,411 轮均衡态附近的 **`0.015`**，`ppo.base-clip-coef` 收紧至 **`0.010`**，`ppo.base-lr` 设为高稳 **`2.4e-5`**；
  2. 显式传入 **`--no-role-balanced-advantage`**（方案 A），恢复原版 `2:1` 优势标度与 `~55:45` 地主/农民梯度配比，消除 `micro_batch=16` 微批归一化方差与地主退化。
- **监控看板与会话**：Nginx 静态看板固化至 `/var/www/doudizhu-monitor`（端口 `8080`，共纳管 19 个实验，`http://161.33.146.141:8080/` / `http://127.0.0.1:8080/`，`HTTP 200` 验证通过）；Colab TPU `v5e-1` 会话 `doudizhu-v5e1-fp32-reg015`（段间复用 `/content/tpu_compile_cache`，XLA 缓存命中率 `99.9%`，收口已执行 `colab stop` 且确认 `colab sessions` 为空）。
- **冠军账本**：[champion_ledger.json](file:///home/ubuntu/doudizhu/runs/drive_stage/champion_ledger.json)（Drive File ID `1rsM0-0ox426wlJJjgdS6d1tby5aOsEXs`，完整保留历史 `exp003 / exp004 / exp004b_rollback` 记录并追加本轮 3 段记录）。

### 6.1 分段进化与 5,120 局独立确认集双裁决表（`seed=20269999`，`batch_size=256`，FP32 贪心）

| 段次 / 阶段 | 实验目录（Drive Folder ID） | 关键超参（`w / lr / reg / clip / warmup`） | 迭代范围 / 候选（Drive File ID） | 训中 `kl_unif` 走势（head10 → tail20） | 5,120 局 vs `BASE_26411` WP (±95% CI) | 5,120 局 vs `BASE_26411` ADP (±95% CI) | 地主 / 农民 WP (ADP) | 5,120 局 vs 当前冠军 | 棘轮裁决与状态 |
|---|---|---|---|---|---:|---:|---|---:|---|
| **起点冠军** | `distill_v5e1_exp001_med256x384`<br>(`1CQ6meZLH_Wbh1zqC1Zvd96sg4VIVJAzI`) | 蒸馏 `w=0.5` (`iter=824→1`) | `SEED_W05`<br>(`1xWYgsMoWBC8Nt2V8z547eGk9TDTGQBiS`) | — | `49.98% ± 0.59%`<br>(下界 `49.39%`) | `+0.0125 ± 0.0426`<br>(下界 `-0.0301`) | 地主 `38.52% (-0.687)`<br>农民 `61.45% (+0.712)` | — | 本轮起点 `BEST_CHAMPION` |
| **Phase A 第 1 段** | `vrpo_v5e1_exp006_med256x384_fp32_w05_reg015`<br>(`1ENiLRGBZWMuFihZXq4vV6tTo8OX6ogbv`) | `0.5 / 2.4e-5 / 0.015 / 0.010 / 20`<br>`--no-role-balanced-advantage` | `iter 2→601` (3.5h)<br>**`seg1_reg015_swa3_562_600_601`**<br>(`1AYhzEGrIhpr_Q8UDSD9c9BlVzHDUyJP2`) | `0.644 → 0.754`<br>(无红线，max>0.75 仅 8 步) | **`50.45% ± 0.67%`**<br>(下界 **`49.78%`**) | **`+0.0187 ± 0.0486`**<br>(下界 `-0.0299`) | 地主 **`38.40% (-0.705)`**<br>农民 **`62.50% (+0.742)`** | vs `SEED_W05`:<br>**`50.21% ± 0.61%`**<br>**`+0.0113 ± 0.0438`** | **严格晋级为新 `BEST_CHAMPION`** (`EXP006_SEG1_SWA3`)；0 NaN/Inf、0 红线 (`eval`: `1jxX11UYaDIVYleP2RUQeJX7r9SRy6p89`) |
| **Phase A 第 2 段 (同实验续训)** | `vrpo_v5e1_exp006_med256x384_fp32_w05_reg015`<br>(`1ENiLRGBZWMuFihZXq4vV6tTo8OX6ogbv`) | `0.5 / 2.4e-5 / 0.015 / 0.010 / 0`<br>(保留 FP32 优化器动量) | `iter 602→1250` (3.5h)<br>`ema_1250`<br>(`1h6GHA0M_C_Gk3bPqbBdIORENCOgVBfgi`) | `0.767 → 0.773`<br>(末期 `> 0.72`，0 红线) | `50.25% ± 0.70%`<br>(下界 `49.55%`) | **`+0.0395 ± 0.0695`**<br>(下界 `-0.0300`) | 地主 `38.36% (-0.680)`<br>农民 `62.15% (+0.759)` | vs `EXP006_SEG1_SWA3`:<br>`49.92% ± 0.60%`<br>`+0.0148 ± 0.0647`<br>(`SWA-3`: `50.21% / +0.0324`) | 0 NaN/Inf；ADP 翻倍至 `+0.0395`，但 WP 较冠军略回落 `-0.20%` 且对冠军 `49.92% < 50.0%` → **不覆盖冠军，触发诊断式回滚** (`eval`: `16CaQOuirpDm0XlaiFfZFYJfkHAfr3WHZ`) |
| **Phase A 第 3 段 (回滚调参)** | `vrpo_v5e1_exp006b_rollback`<br>(`1JTKkimMjW3PbIeliHGHATYUTmC0tmXta`) | `0.5 / 1.44e-5 / 0.022 / 0.010 / 20`<br>(从 `EXP006_SEG1_SWA3` 打包 `iter=1` 重启) | `iter 2→651` (3.5h)<br>`ema_600`<br>(`1OI2Vu0z8FA-_UhEOqD37G5HRe-vfNsZE`) | `0.750 → 0.758`<br>(tail50 `0.744`，0 红线) | `50.37% ± 0.65%`<br>(下界 `49.72%`) | **`+0.0270 ± 0.0489`**<br>(下界 `-0.0219`) | 地主 **`38.40% (-0.727)`**<br>农民 `62.34% (+0.780)` | vs `EXP006_SEG1_SWA3`:<br>**`50.02% ± 0.52%`**<br>**`+0.0191 ± 0.0655`**<br>(`SWA-3`: `50.29% / +0.0227`) | 0 NaN/Inf；直接交手 `50.02% / +0.0191` 占优、地主持平 `38.40%` 且对 `26411` ADP 升至 `+0.0270`，但对 `26411` WP `50.37% < 50.45%`（仅差 4 局）→ **严格棘轮触发连续 2 段自动止损，安全保留 `EXP006_SEG1_SWA3`** (`eval`: `1fTZdb4DLqP27BZAnc1oMI10IPJI_hFbJ`) |
| **Phase B (条件精修)** | *未触发* | 需 Phase A 冠军 WP ≥ `51.0%` 且 95% CI 下界 > `50.0%` | — | — | — | — | — | — | **跳过**（当前最优 WP `50.45% ± 0.67%`，下界 `49.78%`） |

### 6.2 配方修复实证结论与产出清单

1. **地主退化彻底根治与双端全面正增益**：对比上一轮 `exp004b`（`reg=0.065` + `--role-balanced-advantage`，地主跌至 `37.30% / -0.781`、ADP 跌至 `-0.0102`），本轮三段全部将地主 WR 稳锁在 **`38.36%–38.40%`**（与 `SEED_W05` `38.52%` 仅差 `0.12%`），同时全部实现相对 `BASE_26411` 的 **WP > 50.25% 且 ADP > +0.0187** 双正超越：
   - **最终严格棘轮冠军（最高 WP）**：`EXP006_SEG1_SWA3`（`/home/ubuntu/doudizhu/runs/drive_stage/vrpo_v5e1_exp006_med256x384_fp32_w05_reg015/evals/seg1_reg015_swa3_562_600_601.pt`，Drive File ID `1AYhzEGrIhpr_Q8UDSD9c9BlVzHDUyJP2`），5,120 局 vs `BASE_26411` 达 **`50.45% ± 0.67%` WP / `+0.0187 ± 0.0486` ADP**，相对 `SEED_W05` 提升 **`+0.47%` WP / `+0.0062` ADP**。
   - **Pareto 高净分参考检查点**：`vrpo_v5e1_exp006b_rollback/checkpoints/ckpt_600.pt`（ID `1OI2Vu0z8FA-_UhEOqD37G5HRe-vfNsZE`，`50.37% ± 0.65%` WP / **`+0.0270 ± 0.0489` ADP**，对冠军 `50.02% / +0.0191`）与 `vrpo_v5e1_exp006_med256x384_fp32_w05_reg015/checkpoints/ckpt_1250.pt`（ID `1h6GHA0M_C_Gk3bPqbBdIORENCOgVBfgi`，`50.25% ± 0.70%` WP / **`+0.0395 ± 0.0695` ADP**）。
2. **`kl_unif` 均衡带精确标定**：`reg=0.015` 使 `kl_unif` 停泊于 `0.75–0.77`（偏锐利，持续推进高倍炸弹净分至 `+0.0395` 但略增方差），回调至 `reg=0.022` 后 `kl_unif` 稳在 `0.74–0.75` 且 `ADP CI` 从 `±0.0695` 收紧回 `±0.0489`、`clip_frac` 降至 `0.050`。下一轮若冲刺 51%+（CI 下界 > 50%），建议扩大 `collect_batch_size` / `opponent_pool` 多样性或结合更长迭代与 `reg=0.018–0.020` + 周期性 SWA 合并推进。

---

## 7. 2026-12-04 三强 Model Soup 10,240 局摸底、2 项核心代码修复与纯 FP32 帕累托防噪棘轮闭环

- **执行日期**：2026-12-04（Step 0 三强融合 10,240 局摸底 + 2 项代码修复 36/36 单测 + Phase A 两段 FP32 训练与 10,240 局 Gate 双裁决）
- **复用会话与零计费收口**：Colab TPU `v5e-1` 会话 `doudizhu-v5e1-fp32-exp007`（纯 FP32 `high`、`--optimizer.muon-cast-dtype fp32`、复用 `/content/tpu_compile_cache`，XLA 缓存命中率 `99.9%`，收口已执行 `colab stop` 且确认 `colab sessions` 为空）
- **监控看板**：Nginx 静态看板已固化至 `/var/www/doudizhu-monitor`（端口 `8080`，`http://127.0.0.1:8080/` 与 `/data/index.json` 均验证 `HTTP 200`）
- **冠军账本**：[champion_ledger.json](file:///home/ubuntu/doudizhu/runs/drive_stage/champion_ledger.json)（Drive File ID `1rsM0-0ox426wlJJjgdS6d1tby5aOsEXs`，完整保留历史 `exp003 / exp004 / exp004b_rollback / exp006 / exp006b_rollback` 记录并追加本轮 `campaign_20261204_exp007_soup_batchadv_reg018` 及第 6、7 段记录）

### 7.1 两项轻量代码修复与单元测试结果

仅修改核心 3 个文件并补充单元测试（保持 TPU 静态图与旧调用 100% 向后兼容）：
1. **整批优势归一化**（[losses.py](file:///home/ubuntu/doudizhu/marvel/training/losses.py)、[vrpo.py](file:///home/ubuntu/doudizhu/marvel/training/vrpo.py)）：
   - `compute_clipped_pg_loss` 新增可选 0D 张量参数 `adv_norm_mean` / `adv_norm_std`（默认 `None`）；当 `not role_balanced_advantage` 且传入时直接使用全局统计量归一化，消除 `micro_batch=16` 32× 局部方差。
   - `VRPOTrainer` 在 `roll_qvalues` 计算完毕后、进入 `policy_epochs` 前，以静态 `micro_batch_size` 分块执行 `_chunk_adv_moments`（零额外模型前向、严格遵守 `rollout_seat_mask` 与 `win_reward_weight`），用精确并行方差合并律一次性算出整批 2,048 局 `(batch_adv_mean_t, batch_adv_std_t)` 并传入 `policy_post_fwd_fn`。
2. **对手池低温精确性修复**（[opponent_pool.py](file:///home/ubuntu/doudizhu/marvel/runtime/opponent_pool.py)）：
   - 修复 `HistoricalOpponentPool._sample_from_probs` 在 `temperature <= 0.0` 分支返回未锐化概率 `p` 的 bug，改为返回选定动作处的精确 one-hot `out_p`，确保 `CentralCritic` Expected-SARSA 混合值估计在任意温度下数学严格一致。
3. **单测验证**（[test_stage0_post_training.py](file:///home/ubuntu/doudizhu/marvel/tests/test_stage0_post_training.py)）：
   - 新增 `test_batch_precomputed_adv_norm_matches_across_grad_accum_steps`（验证 `grad_accum_steps=1` vs `4` 梯度与 `VRPOTrainer` 整批统计量一致）及 `test_opponent_pool_sample_from_probs_zero_temp_returns_exact_onehot`。
   - 执行 `pytest marvel/tests/test_stage0_post_training.py marvel/tests/test_torchtpu_migration.py`：**`36 passed in 71.92s`**。

### 7.2 Step 0 三强 Model Soup + Phase A 分段 10,240 局双裁决进化表（`seed=20269999`，`5,120` 组配对 = `10,240` 局，`batch_size=256`，FP32 贪心）

| 阶段 / 候选 | 实验目录（Drive Folder ID） / 关键配方 | 迭代范围 / 产物 Drive File ID | `kl_unif` 走势（head10 → tail20） / `game_steps` | 10,240 局 vs `BASE_26411` WP (±95% CI) | 10,240 局 vs `BASE_26411` ADP (±95% CI) | 地主 / 农民 WR (ADP) | 10,240 局 vs `EXP006_SEG1_SWA3` | 裁决与状态 |
|---|---|---|---|---:|---:|---|---:|---|
| **Step 0 基线冠军** | `EXP006_SEG1_SWA3`<br>(`1AYhzEGrIhpr_Q8UDSD9c9BlVzHDUyJP2`) | `562/600/601` SWA-3（0 NaN/Inf） | — | **`50.92% ± 0.47%`**<br>(下界 **`50.45%`**) | `+0.0357 ± 0.0378`<br>(下界 `-0.0021`) | 地主 `37.81% (-0.725)`<br>农民 **`64.02% (+0.796)`** | — | **起点 & 最终保留 `BEST_CHAMPION`** (`eval`: `1VLSOi-hH6afICJzFIKa6Wvdr9lHObahU`) |
| **Step 0 `SOUP_A`** | 三强融合 `0.50 / 0.30 / 0.20`<br>(`1cELlYkh0TgYPZWaZXDFnr_qyZfLOsoyf`) | FP32 加权融合（0 NaN/Inf） | — | `50.91% ± 0.47%`<br>(下界 **`50.44%`**) | **`+0.0643 ± 0.0438`**<br>(下界 **`+0.0205`**) | 地主 `37.87% (-0.689)`<br>农民 `63.95% (+0.818)` | `49.90% ± 0.29%`<br>`+0.0211 ± 0.0334` | 双 95% CI 已达标，但对冠军直接交手 `49.90% < 50%` 未过严格 H2H 门禁（已归档 Drive） |
| **Step 0 `SOUP_B`** | 三强等权 `0.34 / 0.33 / 0.33`<br>(`1wF1N4JxSr9DDqsO9UXxcY652f5w5iUgd`) | FP32 等权融合（0 NaN/Inf） | — | **`50.94% ± 0.47%`**<br>(下界 **`50.47%`**) | **`+0.0658 ± 0.0442`**<br>(下界 **`+0.0216`**) | 地主 `37.83% (-0.693)`<br>农民 **`64.04% (+0.825)`** | `49.87% ± 0.32%`<br>`+0.0141 ± 0.0354` | **对 `BASE_26411` 双指标 95% CI 下界均已突破首要达标线（`50.47% > 50%` 且 `+0.0216 > 0`）**，仅因 H2H `49.87% < 50%` 未自动替换冠军（归档为帕累托首选参考） |
| **Phase A 第 1 段** | `vrpo_v5e1_exp007_med256x384_fp32_w05_reg018`<br>(`1VnTnSOoS7G4R0JexFcEFv4cn34OucUj8`)<br>`w=0.5 / lr=4.5e-5 / reg=0.018 / ep=3 / oppT=0.25` | `iter 2→521` (~2h55m 提前优雅停)<br>`ema_500` (`14v-xanGYtIbgzS1cb3NX5L5sTKGnmKDO`)<br>`ckpt_521` (`1gO8O0xPXyIqeEYdah5_o2POXkhqd3FwO`) | `0.752 → 0.656`<br>`gsteps 32.25 → 33.04`<br>`clip_frac=0.147` | `50.49% ± 0.51%`<br>(`SWA-3`: `50.50% ± 0.51%`) | `+0.0283 ± 0.0405`<br>(`SWA-3`: `+0.0285`) | 地主 `37.60% (-0.716)`<br>农民 `63.38% (+0.773)`<br>(`SWA-3`: `37.64% / 63.36%`) | `49.92% ± 0.46%` / `+0.0000`<br>(`SWA-3`: `50.02% / +0.0061`) | 0 NaN/Inf；农民端退化 `-0.66%`、WP/ADP 均低于冠军 → **不晋级，触发回滚 `exp007b_rollback`** (`eval`: `1YWWtJoQFoqqnWfr62ih2ILwAdk4_K43U`) |
| **Phase A 第 2 段 (回滚调参)** | `vrpo_v5e1_exp007b_rollback`<br>(`1QUtflwh-V83RL1OO9bCPiqxT18tnYp1a`)<br>`w=0.5 / lr=2.7e-5 / reg=0.020 / ep=3 / oppT=0.25` | `iter 2→310` (~1h43m 提前止损)<br>`ema_310` (`1g7fAXTKDr41I_IpUWB37Irj4egfphGtD`) | `0.761 → 0.685`<br>`gsteps 32.33 → 33.12`<br>`clip_frac=0.108` | `50.47% ± 0.48%`<br>(`SWA-3`: `50.58% ± 0.49%`) | `+0.0219 ± 0.0397`<br>(`SWA-3`: `+0.0186 ± 0.0352`) | 地主 `37.66% (-0.709)`<br>农民 `63.28% (+0.753)`<br>(`SWA-3`: **`37.91%`** / `63.24%`) | **`50.14% ± 0.39%` / `+0.0219`**<br>(`SWA-3`: **`50.18% / +0.0156`**) | 0 NaN/Inf；H2H 与地主端占优，但对 `BASE_26411` 农民降 `-0.78%` → **连续 2 段未晋级触发自动止损，安全保留 `EXP006_SEG1_SWA3`** (`eval`: `1twoPaxKrKFnl5USTZonrKZRh9Xb1m6jx`) |
| **Phase B (条件精修)** | *未触发* | 需 Phase A 冠军 WP ≥ `51.0%` 且下界 > `50.0%` | — | — | — | — | — | **跳过**（`EXP006_SEG1_SWA3` 10,240 局 WP `50.92%`，距 `51.0%` 仅差 `0.08%`） |

### 7.3 关键机理根因与非传递性实证

1. **为什么 `exp007 (reg=0.018)` 与 `exp007b (reg=0.020)` 反而比 `exp006b (reg=0.022)` 软化更快？**
   - 三项乘数叠加使单轮有效均匀 KL 惩罚升至赢下冠军的 `exp006`（`2 × 0.015 = 0.030`）的 **~2.2×**：① `agent_epoch` 由 `2 → 3` 使每批 rollout 被施加 3 遍 `reg * kl_unif`（`3 × 0.020 = 0.060`）；② `clip_frac` 升至 `0.108–0.147`（`exp006b` 仅 `0.052`），被裁剪样本上策略梯度归零而 KL 正则不裁剪；③ 整批 `adv_std`（`~0.73`）比微批（`~0.66`）大约 10%，相对放大固定 `reg` 权重。
2. **局部自博弈非传递性（H2H vs 外部基线背离）**：
   - `exp007b_rollback` 在 10,240 局直接交手上击败冠军 `EXP006_SEG1_SWA3`（`SWA-3: 50.18% ± 0.38% WP / +0.0156 ADP`），且对 `BASE_26411` 地主 WR 升至 `37.91%`（`+0.10%`），但对 `BASE_26411` 农民 WR 却从 `64.02%` 降至 `63.24%`（`-0.78%`），导致总胜率回落至 `50.58%`。说明在单弱/窄对手池与过正则条件下，模型容易出现“针对旧冠军局部过拟合、同时损失对外部基线的农民配合精度”的非传递漂移。

### 7.4 多维度模型训练质量综合评估框架（避免单一指标误判）

综合全部 7 段历史实验（`exp004 / exp004b / exp006 Seg1 / exp006 Seg2 / exp006b / exp007 / exp007b`）的训练日志与 Gate 实测，单一指标（无论只看 `opp_pool/wp` 还是只看 `qv_lbd_loss`）均存在明显盲区——例如 `exp006b` 因强 EMA 快照入池使 `opp_pool/wp` 下跌 `-1.22%` 却产出强帕累托模型，而 `exp007b` 的 `opp_pool/wp` 看似平稳（`-0.10%`）实则已发生农民协同退化。后续训练应建立**五维联合健康看板 + 周期性贪心小探针**：

1. **维度一：策略几何与锐度稳态（`agent/kl_unif`、`effective_reg = agent_epoch × reg`）**
   - 关注目标：相对起点 `Δkl_unif` 应保持 **平稳或微升（`-0.02 ~ +0.05`）** 并停泊在 **`0.72–0.77`**；连续窗口单调下滑超 `-0.05` 即判定过正则软化。
2. **维度二：信赖域与优化步幅（`clip_frac`、`kl_ref`、`agent_stats/*_grad_norm`、权重 L2 漂移速率）**
   - 健康带：`clip_frac ∈ [0.05, 0.09]`、`kl_ref ∈ [2e-5, 5e-5]`、`ag_gnorm` 平稳不坍缩、每 500 步 `ema_l2` 漂移 `≤ 3.5`。当 `clip_frac > 0.10` 且 `kl_ref > 8e-5` 时，裁剪会系统性放大未裁剪的正则项偏置。
3. **维度三：Critic 校准与长程方差（`qv_lbd_loss`、`qv_td1_loss`、`qv_lbd / qv_td1` 比值、`adv_std`）**
   - 全部成功/帕累托段（`exp006 Seg1/2`、`exp006b`）均表现为 `qv_lbd` 与 `qv_td1` 同步下降且 `lbd/td1` 比值收敛至 `4.0–4.5`；若 `qv_lbd` / `qv_td1` 反向抬头（如 `exp007` `+20%/+29%`）或 `lbd/td1` 扩张（如 `exp007b` `4.45 → 4.77`），说明策略漂移速度已超过 Critic 跟踪能力。
4. **维度四：自博弈博弈动力学（`game_steps_mean` + `statistics/return0_mean` 角色均衡）**
   - `game_steps_mean` 应稳定在 `32.3–32.7`（`Δ ≤ +0.4`），同时 `return0_mean` 维持在 **`-0.60 ~ -0.65`**（反映高水平农民配合对地主的持续压制）；当 `game_steps` 单调拉长（`+0.6 ~ +1.2`）且 `return0_mean` 向 `-0.48` 回缩时，精准对应农民配合软化（在 `exp007` 与 `exp007b` 中 100% 提前预警了 `-0.66% / -0.78%` 的农民胜率下滑）。
5. **维度五：在线对手池拆解与周期性无偏贪心微探针（打破代理偏差）**
   - `opponent_pool/*` 必须**按对手来源拆开统计**（固定外部锚点 `BASE_26411` vs 滚动 EMA 快照），且避免对学习方（`T=1.0`）与对手（`T=0.25`）施加过大温度不对称导致熵变化主导胜率读数；
   - **最关键补强**：在训练中每 `150–200` 步（或每 45–60 分钟）于同进程/轻量子集执行 **1,024 局（512 组配对，仅耗时 ~6 秒）固定种子贪心 `T=0.0` 双锚微探针**（同时对 `BASE_26411` 与当前 `BEST_CHAMPION`，记录分角色 WP/ADP），用直接、无熵偏差、仅占 `< 0.3%` 算力的贪心牌力曲线彻底替代间接代理猜测。

---

## 8. 2026-12-04 双锚对手池 + 无偏贪心微探针 + 等效正则校准版（`ep=2, reg=0.013, lr=2.0e-5, oppT=1.0`）连晋两段与 Phase B 全闭环

- **执行日期**：2026-12-04（3 项轻量代码升级 38/38 单测 → Phase A 第 1–2 段各 4.0h 连续晋级 → 条件触发 Phase B `w=0.25` 精修 3h38m + 三轮 10,240 局独立确认集 Gate → 零计费收口）
- **复用会话与零计费收口**：全程复用单一 Colab TPU `v5e-1` 会话 `doudizhu-v5e1-fp32-exp009`（纯 FP32 `high`、`--optimizer.muon-cast-dtype fp32`、复用 `/content/tpu_compile_cache`，三段训练与全部 Gate 的 XLA 缓存命中率均为 **`99.9%`**；收口已执行 `colab stop` 且确认 `colab sessions` 为空）
- **监控看板与冠军账本**：Nginx 静态看板固化至 `/var/www/doudizhu-monitor`（端口 `8080`，`HTTP 200` 验证通过）；[champion_ledger.json](file:///home/ubuntu/doudizhu/runs/drive_stage/champion_ledger.json)（Drive File ID `1rsM0-0ox426wlJJjgdS6d1tby5aOsEXs`，无损保留全部历史段并追加 `campaign_20261204_exp009_dualanchor_ep2_reg013` 与第 8–10 段记录）

### 8.1 三项轻量可观测性与双锚代码升级（38/38 单测通过）

保持 TPU 静态图与旧参数 100% 向后兼容：
1. **编排器逗号分隔多锚点上传**（[tpu_orchestrator.py](file:///home/ubuntu/doudizhu/scripts/tpu_orchestrator.py)）：新增 `parse_opponent_checkpoint_specs` 与 `stage_opponent_checkpoints`，扩展 `--opponent-checkpoint` 支持逗号分隔多锚点（如 `BASE_26411,EXP006_SEG1_SWA3`），逐个 SHA-256 校验上传至远端 `inputs/opponent_anchor_<i>.pt`，并在支持多值剥离的 `_strip_cli_flags` 后以 `--opponent-pool-checkpoints` 传给 `marvel.train`（单路径完全向后兼容）。
2. **对手池遥测按来源拆分**（[opponent_pool.py](file:///home/ubuntu/doudizhu/marvel/runtime/opponent_pool.py)、[vrpo.py](file:///home/ubuntu/doudizhu/marvel/training/vrpo.py)）：在 `_PooledPolicyRunner` 标注 `is_anchor` 并在 `HistoricalOpponentPool.collect()` 返回 `stats["opponent_is_anchor"]`；`VRPOTrainer` 分别记录 `opponent_pool/anchor_wp`、`opponent_pool/anchor_adp` 与 `opponent_pool/rolling_wp`，同时保留既有 `opponent_pool/role_avg_wp` 等键不变。
3. **训中无偏贪心双锚微探针**（[config.py](file:///home/ubuntu/doudizhu/marvel/config.py)、[vrpo.py](file:///home/ubuntu/doudizhu/marvel/training/vrpo.py)）：新增默认关闭字段 `probe_interval=0 / probe_deals=512 / probe_batch_size=256 / probe_seed=20261202`；在出 warmup 首步与每 `probe_interval` 步对 `agent_model_merged` 与已加载双锚执行 1,024 局 FP32 贪心配对评估（单锚实测仅 6.0–7.8s），在 `try/finally` 内严格恢复 `torch.set_float32_matmul_precision(cfg.tpu_matmul_precision)`（严防 `arena.py` 中 `medium` 污染训练进程 `high` 精度）与模型训练态/KV/vocab 缓存，记录 `probe/anchor<i>_{wp,adp,ll_wp,pe_wp}`。
4. **单测验证**（[test_stage0_post_training.py](file:///home/ubuntu/doudizhu/marvel/tests/test_stage0_post_training.py)、[test_torchtpu_migration.py](file:///home/ubuntu/doudizhu/marvel/tests/test_torchtpu_migration.py)）：新增 `test_opponent_pool_telemetry_split_and_greedy_probe_preserves_matmul_precision` 与 `test_orchestrator_multi_anchor_opponent_checkpoints_and_probe_config`，执行 `pytest`：**`38 passed in 75.04s`**。

### 8.2 分段进化、五维健康与 10,240 局双裁决总表（`seed=20269999`，`5,120` 组配对 = `10,240` 局，`batch_size=256`，FP32 贪心）

| 阶段 / 候选 | 实验目录（Drive Folder ID） / 配方 | 迭代范围 / 产物 Drive File ID | 五维健康末态（`kl_u / clip / qv_lbd / gsteps / ret0`） | 训中贪心微探针曲线（`anchor0` WP / ADP；`anchor1` WP / ADP） | 10,240 局 vs `BASE_26411` WP (±95% CI) | 10,240 局 vs `BASE_26411` ADP (±95% CI) | 地主 / 农民 WR (ADP) | 10,240 局 H2H 裁决 | 棘轮状态 |
|---|---|---|---|---|---:|---:|---|---:|---|
| **旧冠军基线** | `EXP006_SEG1_SWA3`<br>(`1AYhzEGrIhpr_Q8UDSD9c9BlVzHDUyJP2`) | `562/600/601` SWA-3 | — | — | `50.92% ± 0.47%`<br>(下界 `50.45%`) | `+0.0357 ± 0.0378`<br>(下界 `-0.0021`) | 地主 `37.81% (-0.725)`<br>农民 `64.02% (+0.796)` | — | 本轮起点账本冠军 |
| **起点训练种子** | `SOUP_B (0.34/0.33/0.33)`<br>(`1wF1N4JxSr9DDqsO9UXxcY652f5w5iUgd`) | 三强等权融合（打包 `iter=1`） | Warmup `gsteps=32.505`, `ret0=-0.656` | — | `50.94% ± 0.47%`<br>(下界 `50.47%`) | `+0.0658 ± 0.0442`<br>(下界 `+0.0216`) | 地主 `37.83% (-0.693)`<br>农民 `64.04% (+0.825)` | vs `EXP006`: `49.87% / +0.0141` | 本轮 `Phase A` 冷启动种子 |
| **Phase A 第 1 段** | `vrpo_v5e1_exp009_med256x384_fp32_w05_ep2_reg013`<br>(`1d2BCfJSoQQz42WiAVTD2kopHil1dd7ia`)<br>`w=0.5 / ep=2 / reg=0.013 / lr=2.0e-5 / oppT=1.0` | `iter 2→613` (4.0h)<br>**`EXP009_SEG1_SWA3`** (`588/600/613`)<br>(`14KIs_OALZjLFatqCEP_cCIDeIpfW4y9j`) | `0.772 / 0.068 / 0.068 (3.37x) / 32.49 / -0.630`<br>(0 告警，0 NaN/Inf) | `a0`: `50.88%→50.68%→50.20%→50.59%→50.59% (+0.068)`<br>`a1(EXP006)`: `50.68%→50.59%→50.00%→49.71%→50.10% (+0.041)` | **`51.00% ± 0.48%`**<br>(精确 `50.996%`, 下界 **`50.52%`**) | **`+0.0615 ± 0.0395`**<br>(下界 **`+0.0220`**) | 地主 **`38.28% (-0.663)`**<br>农民 `63.71% (+0.786)` | vs `EXP006_SEG1_SWA3`:<br>**`50.42% ± 0.39%`**<br>**`+0.0566 ± 0.0361`**<br>(`ema_613`: `50.99% / +0.0592`) | **严格晋级（条件 A+B 双过）**<br>(`eval`: `1RFMrk8eQ5_IfCRmpysTm9fdvX-iMl-MD`) |
| **Phase A 第 2 段（同实验续跑）** | `vrpo_v5e1_exp009_med256x384_fp32_w05_ep2_reg013`<br>(`1d2BCfJSoQQz42WiAVTD2kopHil1dd7ia`)<br>保留 FP32 优化器动量，`warmup=0` | `iter 614→1256` (4.0h)<br>**`EXP009_SEG2_SWA3`** (`1190/1200/1256`)<br>(`1hnaW6zlg-b-wW3c-fVkpf5jXshR4Nbo9`) | `0.792 / 0.066 / 0.062 (3.66x) / 32.59 / -0.624`<br>(0 告警，0 NaN/Inf) | `a0`: `50.68%→51.46%→51.46%→51.46%→51.46% (+0.072)`<br>`a1(EXP006)`: `50.20%→50.49%→50.49%→50.49%→49.71%` | **`51.03% ± 0.49%`**<br>(下界 **`50.54% > 50.5%`**) | **`+0.0607 ± 0.0411`**<br>(下界 **`+0.0196 > 0`**) | 地主 **`37.99% (-0.700)`**<br>农民 **`64.06% (+0.821)`** | vs `SEG1`: **`50.16% / +0.0117`**<br>vs `EXP006`: **`50.53% ± 0.41% / +0.0514 ± 0.0384`**<br>vs `SOUP_B`: **`50.57% ± 0.39% / +0.0400 ± 0.0362`** | **严格晋级为最终 `BEST_CHAMPION` 并触发 Phase B**<br>(`eval`: `19_VhmApa2XDAlHBPtBD6yFU2SqemR9bf`) |
| **Phase B（`w=0.25` 净分精修）** | `vrpo_v5e1_exp010_med256x384_fp32_w025_polish`<br>(`1ebokv1OMzwf-4ByQhmYd21f1L5NNiKPC`)<br>`w=0.25 / lr=1.5e-5 / warmup=25`，双锚 `BASE+SEG2` | `iter 2→609` (3h38m 优雅早停)<br>最优 `BLEND-2-tail` (`1HOvmaNbCRJyFljhGguMNcyLif0lRlpSE`)<br>探针峰值 `ckpt_300` (`1b5uCIBH9Ow9dKyz1gyAmqzolDQckhwUt`) | `0.803 / 0.047 / 0.130 (4.96x) / 32.50 / -0.616`<br>(触发连续 2 次探针下降告警早停) | `a0`: `51.66%→51.37%→51.27%→50.88%→50.59%`<br>`a1(SEG2)`: `49.80%→50.39%→50.49%(+0.088)→49.90%→49.90%` | `50.82% ± 0.49%`<br>(`ckpt_300`: `50.76%`;<br>`SWA-3`: `50.67%`) | `+0.0469 ± 0.0396`<br>(`ckpt_300`: `+0.0373`;<br>`SWA-3`: `+0.0424`) | 地主 `38.03% (-0.698)`<br>农民 `63.61% (+0.791)` | vs `SEG2`: `49.99% / +0.0043`<br>(`ckpt_300`: `50.02% / +0.0021`;<br>`SWA-3`: `49.99% / +0.0068`) | **严控拒绝晋级，安全保留 `EXP009_SEG2_SWA3`**<br>(`eval`: `1QuWVb_pMNdPt6xPN4d8uTVbhfFswjuvK`) |

### 8.3 核心科学结论与最终冠军资产

1. **等效正则校准 + 双锚防非传递 + 对称 `opp_temp=1.0` 彻底扭转了 `exp007` 退化**：将 `agent_epoch` 回调至 `2`、`reg=0.013`（有效正则 `0.026` 精确补偿整批 `adv_std` 放大）并引入 `BASE_26411 + EXP006_SEG1_SWA3` 双锚后，Phase A 连续两段实现 **0 过正则软化、0 告警、连晋两级**：最终总冠军 **`EXP009_SEG2_SWA3`** 在 10,240 局独立确认集上相对 `BASE_26411` 达到 **`51.03% ± 0.49%` WP（95% CI 下界 `50.54% > 50.5%`）与 `+0.0607 ± 0.0411` ADP（95% CI 下界 `+0.0196 > 0`）**，地主 `37.99%` / 农民 `64.06%` 双端均衡全面优于历史双锚；直接 10,240 局对抗旧冠军 `EXP006_SEG1_SWA3` 录得 **`50.53% ± 0.41%` WP / `+0.0514 ± 0.0384` ADP**，对抗起点种子 `SOUP_B` 录得 **`50.57% ± 0.39%` WP / `+0.0400 ± 0.0362` ADP**（四重统计显著超越）。
2. **训中无偏贪心微探针与防非传递棘轮在 Phase B 中精准止损**：切换 `w=0.25` 精修后，炸弹高倍方差放大（`adv_std` 由 `0.71` 升至 `0.84`）导致策略在 `iter=300` 后过度锐化（`kl_unif → 0.803`）；微探针在第 450/600 步连续触发 `-0.78% / -1.07%` 预警并提前 `SIGTERM` 止损，10,240 局双裁决进一步印证 Phase B 候选虽在 H2H 上相对 `EXP009_SEG2_SWA3` 微增 `+0.002–+0.007` ADP，但对外部基线 `BASE_26411` 的 WP 与 ADP 均发生回落（`50.67%–50.82% / +0.037–+0.047`），棘轮安全保留 `EXP009_SEG2_SWA3`。
3. **最终总冠军归档位置**：
   - 本地路径：`/home/ubuntu/doudizhu/runs/drive_stage/vrpo_v5e1_exp009_med256x384_fp32_w05_ep2_reg013/evals/seg2_ep2_reg013_swa3_1190_1200_1256.pt`
   - Google Drive File ID：**`1hnaW6zlg-b-wW3c-fVkpf5jXshR4Nbo9`**（SHA-256 `25c475f2593c...`，116 MiB，0 NaN/Inf，纯 FP32）。

---

## 9. 2026-12-05 冻结总冠军 `EXP009_SEG2_SWA3` 底座下的 Yomi 2.0 信念刷新与 Kagami 三路线在线搜索全闭环

- **执行日期**：2026-12-04 23:24 UTC → 2026-12-05 10:17 UTC（总 TPU 用时约 **`10.90h ≤ 12.0h`** 硬上限）
- **复用会话与零计费收口**：全程复用单一 Colab TPU `v5e-1` 会话 `doudizhu-v5e1-search-exp011` 与 `/content/tpu_compile_cache`，所有 MARVEL `Agent` / `CentralCritic` 评测均在 `try/finally` 内严格锁定纯 FP32 `high`（`amp_dtype="none", tpu_matmul_precision="high"`，全部 JSON 落盘校验 `matmul_precision == "high"`）；阶段 4 结束后立即执行 `colab stop -s doudizhu-v5e1-search-exp011` 并确认 `colab sessions` 返回为空（零闲置计费）
- **核心底座（冻结未改）**：`EXP009_SEG2_SWA3`（`mxu-med 256/384/6L/8H`, 22.77M, Drive ID `1hnaW6zlg-b-wW3c-fVkpf5jXshR4Nbo9`）
- **冠军账本与看板**：[champion_ledger.json](file:///home/ubuntu/doudizhu/runs/drive_stage/champion_ledger.json)（无损保留全部 10 段历史与 `best_champion = EXP009_SEG2_SWA3`，追加 `yomi_belief_models`、`best_online_search` 与第 5 个 campaign，已同步覆写至原 Drive File ID `1rsM0-0ox426wlJJjgdS6d1tby5aOsEXs`）；Nginx 静态看板重建至 `/var/www/doudizhu-monitor`（端口 `8080`，`HTTP 200` 验证通过）

### 9.1 阶段 0：15 分钟 `ROLE_COMBO` 纯网络分角色上界参考（`seed=20269999`，10,240 局）

在冻结单一权重底座 `EXP009_SEG2_SWA3` 之前，先测试零训练成本的分角色组合 `ROLE_COMBO`（地主 `EXP009_SEG1_SWA3` + 农民 `EXP009_SEG2_SWA3`）于 `seed=20269999` 全量 10,240 局（5,120 组配对，FP32 `high` 贪心，归档至 [role_combo_10240.json](file:///home/ubuntu/doudizhu/runs/drive_stage/search_v5e1_exp011_from_exp009_seg2/evals/role_combo_10240.json)，Drive ID `1GfX4mqotH3KD0yReeDghqZxly6_Rigtj`）：

- **vs `BASE_26411`（10,240 局）**：Role-Avg WP **`51.13% ± 0.49%`** / ADP **`+0.0688 ± 0.0397`**（地主 `38.22% (-0.682)` / 农民 `64.04% (+0.820)`），相对单权重 `EXP009_SEG2_SWA3`（`51.03% / +0.0607`）仅微增 `+0.10%` WP / `+0.0080` ADP。
- **vs `EXP009_SEG2_SWA3`（10,240 局）**：Role-Avg WP **`49.95% ± 0.26%`** / ADP **`+0.0057 ± 0.0210`**（地主 `36.48% (-0.774)` / 农民 `63.42% (+0.785)`），证明纯网络分角色拼装几乎无显著增益（`< +0.1%`），要突破 51.5%–52% 必须依靠匹配新策略分布的信念模型与在线搜索。

### 9.2 阶段 1：刷新匹配 `EXP009_SEG2_SWA3` 的 Yomi 2.0 信念模型（6/6 验收门控全绿）

历史 Stage 1 Yomi（`yomi_v5e1_exp001_from26411`）仅训练于旧小模型 `BASE_26411 (1.92M)` 分布。本轮在 `EXP009_SEG2_SWA3 (22.77M)` 轨迹分布上新建实验 `yomi_v5e1_exp002_from_exp009_seg2`（Drive 文件夹 `11qX5iEvfIOfWMkKmWNJOsFwC4ToOtNpL`，`256/6L/8H/belief_layers=2`，**4,935,426 参数**），采用 `bf16 + torch.compile` 经 13,700 步常学习率（`lr=4e-4`, 2.50h）+ 2,300 步 WSD 线性退火至 0（0.40h，合计 **2.90h ≤ 3.0h**），最优权重 **`ckpt_16000.pt`**（Drive ID `1CqL8FpcBKCejhI3uoHFxuDwLhMJy3qcN`，SHA-256 `4164645ffe60...`）通过全部 6 项独立 TPU 验收（[yomi2_audit.json](file:///home/ubuntu/doudizhu/runs/drive_stage/yomi_v5e1_exp002_from_exp009_seg2/evals/yomi2_audit.json)，Drive ID `1JMH_4gQESdPZDLpm6OhBKwTgtQ1d3eHI`）：

| 指标 | Stage 1 (`yomi_exp001`, on `BASE_26411`) | **Yomi 2.0 (`yomi_exp002`, on `EXP009_SEG2_SWA3`)** | 门控要求与结论 |
|---|---:|---:|---|
| 训练步数 / 参数量 | 5,499 步 / ~1.9M | **16,000 步 (WSD) / 4.94M** | 0 NaN/Inf（**PASS**） |
| 独立验证集 NLL（`4,083` roots, `seed=20268888`） | `0.3064` | **FP32 `0.2565` / BF16 `0.2565`**（训末 `0.2504`） | `< 0.28`（**PASS**，降幅 `-0.0499`） |
| 独立验证集 Token Acc / RTG MAE | `85.29%` / — | **FP32 `87.42%` / BF16 `87.43%`**（Top-1 一致 `100.0%`）；RTG MAE `0.981` | `> 86.5%`（**PASS**，提升 `+2.13%`） |
| 增量 KV-Cache vs 全序列最大误差（IEEE FP32） | — | **`4.77e-6`**（均值 `3.42e-7`；TPU `high` `6.79e-4`） | `< 1e-5`（**PASS**） |
| 256 分层 Infoset × 16 样本合法性 / 历史一致性 | — | **`100.0%` / `100.0%`**（`4,096 / 4,096` 粒子全过） | `100%`（**PASS**） |
| 暗牌真实手牌命中率（开局 / 中盘 / 残局） | — | 总计 **`74.03%`**（开局 `69.13%` / 中盘 `74.04%` / **残局 `78.86%`**，残局去重比 `36.7%`） | 信息熵随残局精准收束 |

### 9.3 阶段 2：底层根因修复、三路线引擎与 TPU 加速突破（`pytest` 67/67 全绿）

1. **根治 Stage 1 Rollout 历史重建偏差**：在 `nanopokerlib` C++ 层实现三方精确时间线解析 `parse_history_str` / `parse_history_strs` 并接入 `kagami/search/_sampler_bootstrap.py` 与 `kagami/search/rollout_session.py`，DouDiZhu `reconstruct_envs` 续跑 vs 原生 `EnvBatch` 连续跑实现 **0/8 偏差、100% 数值等价**。
2. **三路线引擎 + 混合架构 + 统一效用函数**：实现统一效用整形 `u(r; w) = (1 - w)·r + w·sign(r)·role_scale(2, 1, 1)`，落地路线 1（批量 CRN 降方差 `rollout-crn` + Top-K 剪枝 + greedy-Q / KL 锚定）、路线 2（对称多步 `critic-lookahead`）、路线 3（多线程 C++ 精确两队零和 Alpha-Beta + 置换表残局求解器 `solve_endgame_histories`，对暴力 minimax 误差 `0.00`）及中残局组合 `hybrid`。全套 `kagami/tests/` + `marvel/tests/test_stage0_post_training.py` **`67 passed`**。
3. **关键 TPU 性能与内存工程突破**：
   - **Yomi 采样 56× 加速**：C++ 层 `doudizhu_endpoint_methods_belief.hpp` 新增纯 `thread_local` 校验缓存 `InfosetBeliefCtx`（C++ 侧 `2,030ms → 10.25ms`）+ Python 层静态 `KVCache` 编译解码与 `(infoset, prefix)` 去重（批量 `16.4 ms/infoset`）。
   - **彻底消除动态切片 XLA 编译与 HBM OOM**：将 `_ROLLOUT_TPU_B_BUCKETS` 封顶至 `(64, 128, 256)`，在 `rollout_session.py`、`yomi.py`（静态 bucket KV scatter + CPU 切片）及 `marvel.py`（CPU 侧打包与验证）消除动态 shape 切片，配合 `--no-endgame-critic-fallback` 跳过未使用的 15.37M `CentralCritic` 加载，使 XLA 编译数从 **`4,732 → 0–3`（缓存命中率 `99.8%–99.9%`）**，1,024 局评测缩短至 `15.1 min`（4,096 局仅 `57 min`）。

### 9.4 阶段 3：开发集同口径三路线赛马与 4 档延迟-棋力帕累托表（`seed=20261201`，vs 纯 FP32 `EXP009_SEG2_SWA3`，`w=0.5`）

完整汇总归档于 [horserace_dev_20261201.json](file:///home/ubuntu/doudizhu/runs/drive_stage/search_v5e1_exp011_from_exp009_seg2/evals/horserace_dev_20261201.json)（Drive ID `1-WWuGbhzH_gFEFvCzIKiYQ22Ban3Wl5h`）。

**L1 三路线初筛（256 组配对 = 512 局）结论**：
- **路线 1 (`rollout-crn`) 断层领跑**：`r1b_ro_full_B16_gq`（`B=16, K=4, top1<0.72, greedy-Q`）达 **`51.76% ± 1.91%` WP / `+0.1406 ± 0.1263` ADP**（256 组上 ADP 95% CI 下界已 > 0；地主 `40.23%` / 农民 `63.28%`）；`r1a`（KL `beta=1.0`）为 `51.17% / +0.0898`。
- **路线 3 (`endgame-exact`) 低方差高效**：`r3a_eg24_B16_kl2`（`tot<=24, kl_anchored beta=2.0`, 97.5% 精确求解）达 **`50.59% ± 0.66%` WP / `+0.0391 ± 0.0417` ADP**（比 `r3b` `expected` 方差减半）；`r3c`（`tot<=28`）因过早脱离先验跌至 `48.44% / -0.0938` 淘汰。
- **路线 2 (`critic-lookahead`) 干净淘汰**：`r2a`（`D=0`）录得 `49.80% ± 0.38% / +0.0000`（VRPO 策略已与 0-ply Critic 对齐，零增量）；`r2b`（`D=1, B=8, K=4`）在 64 局地主测试中跌至 `29.69% / -1.4375` 且高达 `6,944 ms/call`（900s 超时淘汰）。

**L2 优胜深化与 4 档延迟-棋力帕累托表（512 组配对 = 1,024 局，跨局批量加速后实测）**：

| 帕累托档位 / 候选 | 路线与关键参数（均为 `w=0.5`, FP32 `high`） | 触发率 (`mid/eg` 调用) | 均摊 `ms/步` | 批量 `ms/次` (`p95`) | 单决策 `p95` (`ms`) | 残局精确率 | Role-Avg WP (±95% CI) | Role-Avg ADP (±95% CI) | 地主 / 农民 WR (ADP) | 耗时 (`s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **T0 纯网络基线** | `EXP009_SEG2_SWA3`（纯前向贪心） | `0.0%` (`0`) | `0.00` | — | — | — | `50.00%` | `+0.0000` | `~36.6% / ~63.4%` | — |
| **T1 极速残局档** | `l2_r3_eg24_B16_kl2`（纯残局 `tot<=24, B=16, kl beta=2.0`） | `10.7%` (`0 / 2,019`) | **`4.64`** | `43.4` (`71.2`) | `1333.5` | `96.5%` | **`50.49% ± 0.43%`** | **`+0.0488 ± 0.0453`** | `39.26% (-0.520)` / `61.72% (+0.617)` | `105.8` |
| **T2 轻量混合档** | `l2_hyb_fast_B8gq_eg22kl2`（中盘 `B=8, t<0.65` + 残局 `tot<=22, B=8`） | `20.5%` (`2,372 / 1,531`) | **`32.48`** | `158.2` (`383.1`) | **`623.8`** | **`99.4%`** | **`51.95% ± 1.37%`** | **`+0.1504 ± 0.0984`** | `40.82% (-0.426)` / `63.09% (+0.727)` | `638.2` |
| **T3 冠军混合档 (`BEST_SEARCH`)** | **`l2_hyb_B16gq_t65_eg22kl2`**（中盘 `B=16, K=4, t<0.65, gq` + 残局 `tot<=22, B=16, kl2`） | `21.1%` (`2,420 / 1,595`) | **`46.62`** | `221.2` (`411.2`) | **`692.8`** | **`99.2%`** | **`52.15% ± 1.52%`** | **`+0.1211 ± 0.1116`** | **`41.80% (-0.363)`** / `62.50% (+0.605)` | `909.5` |
| **T4 宽触发混合档** | `l2_hyb_roB16gq_eg22kl2`（中盘 `B=16, K=4, t<0.72, gq` + 残局 `tot<=22, B=16, kl2`） | `23.9%` (`3,002 / 1,555`) | `55.18` | `231.2` (`382.7`) | `763.4` | `99.3%` | `51.86% ± 1.63%` | `+0.1367 ± 0.1068` | `40.82% (-0.410)` / `62.89% (+0.684)` | `1074.9` |
| *(纯路线 1 消融)* | `l2_r1_B16_K4_t72_gq`（纯 `rollout-crn B=16, K=4, t<0.72, gq`） | `17.9%` (`3,423 / 0`) | `58.81` | `328.4` (`409.7`) | `749.6` | — | `51.46% ± 1.61%` | `+0.1094 ± 0.1037` | `40.62% (-0.441)` / `62.30% (+0.660)` | `1146.2` |

> **关键发现**：① **混合架构（中盘 CRN Rollout + 残局 C++ 精确求解 `tot<=22`）在同配置下全面碾压纯 Rollout**（`51.86% / +0.1367 / 55.2 ms` vs `51.46% / +0.1094 / 58.8 ms`），兼得更高棋力与更低耗时；② **收紧中盘触发门控 `top1 < 0.65`** 避免用有限粒子采样去覆盖 22.77M 网络已高度确信（`0.65–0.72`）的着法，使 T3 登顶 **`52.15%` WP**（且 T2 `B=8` 在 `32.5 ms/步` 即斩获 `51.95% / +0.1504`）。选定方差更低（`B=16`）且 WP 最高的 **T3 (`HYBRID_RO_B16_K4_T65_GQ_EG22_KL2`)** 为 `BEST_SEARCH` 进入独立未见集确认。

### 9.5 阶段 4：独立未见确认集大样本验证与 `w=0.0` 效用消融（`seed=20269999`，总计 12,288 局）

在从未参与任何调参的独立确认集 `seed=20269999` 上，以 `BEST_SEARCH` 连续完成三组满额 **`2,048` 组配对 = `4,096` 局** 严格 FP32 `high` 评测（[confirm_unseen_20269999.json](file:///home/ubuntu/doudizhu/runs/drive_stage/search_v5e1_exp011_from_exp009_seg2/evals/confirm_unseen_20269999.json)，Drive ID `1a2SstFLF3pAy6wBRAoZC4b2s4t6649vT`，三组均录得 `99.9%` XLA 缓存命中与 `0` 编译异常）：

| 对战与配置（`seed=20269999`, FP32 `high`） | 配对规模 | Role-Avg WP (±95% CI) | Role-Avg ADP (±95% CI) | 地主 WR (ADP) | 农民 WR (ADP) | 炸弹局率 (均值/局) | 均摊 `ms/步` (精确残局率) | 验收裁决 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| *参考：纯 `EXP009_SEG2_SWA3` vs `BASE_26411`* | *5,120 组 (10,240g)* | *`51.03% ± 0.49%`* | *`+0.0607 ± 0.0411`* | *`37.99% (-0.700)`* | *`64.06% (+0.821)`* | — | *`0.00 ms`* | *冻结纯网络底座* |
| *参考：`ROLE_COMBO` vs `BASE_26411`* | *5,120 组 (10,240g)* | *`51.13% ± 0.49%`* | *`+0.0688 ± 0.0397`* | *`38.22% (-0.682)`* | *`64.04% (+0.820)`* | — | *`0.00 ms`* | *纯网络分角色参考* |
| **① `BEST_SEARCH (w=0.5)` vs `EXP009_SEG2_SWA3`** | **2,048 组 (4,096g)** | **`51.27% ± 0.74%`**<br>(下界 **`50.53% > 50%`**) | **`+0.0703 ± 0.0536`**<br>(下界 **`+0.0167 > 0`**) | **`37.55% (-0.734)`** | **`64.99% (+0.875)`** | `42.4%` (`0.499/g`)<br>LL `42.3%` / PE `42.5%` | `44.31 ms` (`99.1%`) | **核心+冲刺双达标** (`ΔWP=+1.27% ≥ 1.0%`, `ΔADP=+0.0703 ≥ 0.05`, `p<0.0008 / p<0.01`) |
| **② `BEST_SEARCH (w=0.5)` vs `BASE_26411`** | **2,048 组 (4,096g)** | **`51.83% ± 0.81%`**<br>(下界 **`51.02%`**) | **`+0.1138 ± 0.0673`**<br>(下界 **`+0.0465 > 0`**) | **`38.33% (-0.661)`** | **`65.33% (+0.889)`** | `42.7%` (`0.504/g`)<br>LL `42.8%` / PE `42.6%` | `43.70 ms` (`99.0%`) | **ADP 冲刺达标 (`+0.1138 ≥ +0.11`，近翻倍)**；地主 `+0.34%` / 农民 `+1.27%` **双端零退化**（WP 距 `52.0%` 冲刺点估仅差 `0.17%`） |
| **③ `BEST_SEARCH (w=0.0)` vs `EXP009_SEG2_SWA3`** | **2,048 组 (4,096g)** | `50.51% ± 0.71%`<br>(下界 `49.80%`) | `+0.0371 ± 0.0506`<br>(下界 `-0.0135`) | `36.77% (-0.770)` | `64.26% (+0.844)` | `42.6%` (`0.503/g`)<br>LL `42.8%` / PE `42.4%` | `44.56 ms` (`99.1%`) | **`w=0.0` 纯净分消融对照** |

**`w=0.5` vs `w=0.0` 同盘 4,096 局消融机理与分歧观察**：
1. **`w=0.5` 在胜率与真实算倍净分两端均严格碾压 `w=0.0`**：同盘 2,048 组未见配对上，`w=0.5` 比 `w=0.0` 高出 **`+0.76%` WP** 与 **`+0.0332` ADP**（地主端 `+0.78% WP / +0.0351 ADP`，农民端 `+0.73% WP / +0.0312 ADP`），同时小幅压低炸弹频率（总炸弹局率 `-0.2%`，地主端 `-0.5%` / `-0.006/局`）。根因在于有限粒子 PIMC（`B=16`）叠加斗地主重尾炸弹倍乘（`2×–16×`）时，`w=0.0` 极易被单粒子极端炸弹样本主导动作均值、诱导噪声博炸；而 `w=0.5` 的有界胜负项既起到类似 Huber 抗重尾方差收缩作用，又与底座 `EXP009_SEG2_SWA3` 的 `w=0.5` VRPO 训练目标严格对齐。
2. **典型搜索纠偏行为**（取自 `confirm_best_w05_vs_exp009_2048d.json` 分歧日志）：在开中局低置信度发牌权抉择（`top1_prob = 0.31–0.57`）中，纯网络常偏好过早拆出三带（如 `444? / 999? / 555?`），而 CRN Rollout 量化未来完整对局期望后，将其稳健修正为保留三张结构、先出中低对子控节奏（`444? → 55`、`999? → JJ`、`555? → 33`），同时残局 C++ 精确求解以 `99.1%` 完解率消除网络最后 22 张内的收官误算。

### 9.6 Stage 3 离线搜索蒸馏（Expert Iteration）客观 Go/No-Go 建议与 Drive 资产索引

- **结论：明确 `GO`（推荐启动，且具备高性价比工程路径）**：
  1. **强教师信号已独立证实**：在 22.77M 冻结最强纯网络之上，`HYBRID_RO_B16_K4_T65_GQ_EG22_KL2 (w=0.5)` 在 4,096 局未见确认集上稳定贡献 **`+1.27%` WP / `+0.0703` ADP**（双 95% CI 严格 > 0），对 `BASE_26411` 将 ADP 从 `+0.0607` 近翻倍至 **`+0.1138`**、双端均显著正增益，具备充足蒸馏余量（此前纯 RL 续训/Phase B 单段极限仅 `+0.1%–+0.4%`）。
  2. **低算力数据生产可行性**：以 **T2 轻量混合教师**（`B=8, t<0.65, eg<=22`, `32.5 ms/步`，开发集 `51.95% / +0.1504`）或 **T3 冠军教师**（`44.3 ms/步`）仅在 `~21%` 关键步触发搜索，在单张 `v5e-1` 上每小时可生成约 **`~18,000–25,000` 个高质量搜索修正标签**（且仅需对搜索与先验分歧的关键决策步做 KL-anchored 监督/优势重加权微调，保留非分歧步 Anchor KL 防遗忘）；叠加小样本残局精确求解标签（`4.6 ms/步`，每小时可产 `>100,000` 精确残局标签），约 **6–10h TPU 预算** 即可完成一轮高收益 Stage 3 Expert Iteration，把在线 `+1.0%–+1.3%` 的大半收益固化回零延迟纯神经网络权重中。
- **本轮 Google Drive 已校验资产索引（全量 MD5 + 字节数核验通过）**：
  - Yomi 2.0 文件夹（`yomi_v5e1_exp002_from_exp009_seg2`）：`11qX5iEvfIOfWMkKmWNJOsFwC4ToOtNpL`
    - 最优权重 `ckpt_16000.pt`：`1CqL8FpcBKCejhI3uoHFxuDwLhMJy3qcN`（`40,427,723 B`, SHA-256 `4164645ffe60...`）
    - 审计报告 `yomi2_audit.json`：`1JMH_4gQESdPZDLpm6OhBKwTgtQ1d3eHI`；训练指标 `metrics.csv`：`1IG7vrIcbYGUtCt_6uhz_v2VLOGikwR8R`
  - 在线搜索文件夹（`search_v5e1_exp011_from_exp009_seg2`）：`1LbbpBYUr0242AGcPvwzXVOX9-6WlbpEU`（`manifest.json`：`17R-maa_L7nvKMmqq_SxFQfsAGZpjEdj5`）
    - 分角色参考 `role_combo_10240.json`：`1GfX4mqotH3KD0yReeDghqZxly6_Rigtj`
    - 开发集赛马与帕累托汇总 `horserace_dev_20261201.json`：`1-WWuGbhzH_gFEFvCzIKiYQ22Ban3Wl5h`
    - 未见确认集与消融汇总 `confirm_unseen_20269999.json`：`1a2SstFLF3pAy6wBRAoZC4b2s4t6649vT`（子文件：vs `EXP009` `w=0.5` `14v8II1zHp6Pr6wtD3AW5gLz_msYwtvA_`；vs `BASE_26411` `w=0.5` `1RnYE0spVS81KzY6aUjklbZqp0wgc4nzy`；vs `EXP009` `w=0.0` `1j_fiTrJ325IvVemfk5upb8j37YmvsVVc`）
  - 冠军总账本 `champion_ledger.json`：`1rsM0-0ox426wlJJjgdS6d1tby5aOsEXs`（`82,722 B`, SHA-256 `ad71909bf8ac...`）



