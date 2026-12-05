# DouDiZhu TPU `v5e-1` 三阶段后训练、搜索闭环与模型扩容执行计划

> **适用范围**：基于 Google Drive 中已有 CUDA 第 `26,411` 轮强基线权重，在 Google Colab TPU `v5e-1`（单芯片 `197 TFLOPS BF16` / `16.91 GiB HBM` / `16 MiB VMEM` / `128×128 MXU` / `24 vCPUs` / `47 GiB RAM`）上推进 **Yomi + Kagami 搜索验证 → 模型扩容与联合蒸馏冷启动 + VRPO 后训练 → 批量搜索蒸馏闭环（Expert Iteration）**。
>
> **设计原则**：以「阶段门控（Go/No-Go Gate）、可复现配对评测、Drive 不可变持久化、零静默晋级」为核心，先用最低工程成本验证搜索真实增益，再决定是否投入高成本的搜索蒸馏闭环。

---

## 0. 已核实的起点资产与代码现状

### 0.1 起点 Checkpoint 核实结果（Google Drive）

- **Drive 路径**：`doudizhu/landlord-mixed075-26411-27411-20261104`（Folder ID：`12zWVT88kr5gkT7PS2BGnQL6ZSTuk2mc5`）
- **源文件**：`checkpoint_00026411_1793722151355827608.pt.gz`（File ID：`1jOsc7da8Diohpw9Gb4JfByUYC8W7eYTd`）
  - 压缩体积：`1,261,983,323 B`（`1.18 GiB`），SHA-256：`0a3a68e2fd64821c7d947a4a412c50e4b5daad05cc8fe0cf748c20a2a366e51c`
  - 解压体积：`35,188,310,259 B`（`35.19 GB`），格式：`ddz-full-checkpoint-v1`
- **已流式提取并验证的内部结构**：
  - 同源基线 commit：`acdcf199cf422e2b683cb22142b8e7cb33b14460`（与当前仓库初始 commit 一致）
  - 训练进度：`iteration = 26411`，`total_env_steps = 3,252,843,008`，`total_game_steps = 1,860,131,682`
  - 架构：`vrpo` / `doudizhu` / `v1.3`（`history_dim=128, feature_dim=256, decoder_layers=4, decoder_heads=4, state_layers=3, action_layers=2, fuse_layers=2`）
  - **模型 + 优化器（全部位于压缩流最前端，Storage Keys `0..519`，共 `65.19 MiB`）**：
    - `agent_resume_state_dict`：`76/76` keys（`7.31 MiB`，`1.92M` params）— 已实测 `strict=True` 加载通过
    - `agent_state_dict`（EMA `beta=0.999`）：`76/76` keys（`7.31 MiB`）— 已实测 `strict=True` 加载通过
    - `critic_state_dict`：`85/85` keys（`20.82 MiB`，`5.46M` params）— 已实测 `strict=True` 加载通过
    - `agent_optimizer_state_dict`（`8.12 MiB`：`muon=47, adamw=29`）与 `critic_optimizer_state_dict`（`21.63 MiB`：`muon=53, adamw=32`）— 已实测加载与 `optimizer.step()` 通过
    - 全部 520 个 tensor 检查：**`NaN = 0, Inf = 0`**
  - **不可直接搬入 TPU HBM 的大体积字段**：
    - `replay_buffer_state_dict`：`30.27 GiB`（keys `520..530`，`131,072` 条轨迹，未做 channel bit-pack）
    - `sampler_state_dict`：`2.43 GiB`（keys `533..569`，C++ 环境与 KVCache 状态）
    - `rng_state`：CUDA RNG 状态
  - **原训练配方关键差异**：`total_iterations=40000`, `lr_stable_iterations=5000`, `reg_stable_iterations=500`, `agent_lr_decay_power=0.75`, `clip_coef_decay_power=0.5`, `agent_merging_beta=0.999`, `collect_batch_size=2048`, `mini_batches=4`, `ppo.agent_epoch=4`, `vrpo.aux_epoch=4`, `replay_buffer_scale=64`, **`doudizhu_win_reward_weight=0.5`**（同目录 notebook 试验目标为切到 `0.75`）。

### 0.2 经二次代码核对确认的 6 项现有缺口

在正式开跑前，经核对当前仓库源码，确认以下 6 个必须在对应阶段补齐的工程缺口：

| 编号 | 所在模块 | 已核实的实际现状 / 缺口 | 所属阶段 |
|---|---|---|---|
| **G1** | `marvel/model/checkpointable.py` | 无法直接读 `.pt.gz`，且在 TPU 上会把整个 `torch.load` 字典搬入 `16.91 GiB` HBM，直接加载 `35.19 GB` 快照必 OOM。 | Stage 0 |
| **G2** | `scripts/tpu_orchestrator.py` | ① 打包代码排除 `.pt`，无 `--init-checkpoint` 支持；② 启动命令硬编码 `python3 -m marvel.train`，无法直接托管 `yomi.train` 或蒸馏任务。 | Stage 0 / 1 |
| **G3** | `yomi/config.py`, `yomi/training/{trainer,workflow}.py` | ① Yomi 缺少 `max_train_hours` / `checkpoint_minutes` / `max_checkpoints_to_keep` / `auto_resume` / 优雅停机保存；② `load_frozen_policy` 未编译策略且 `Sampler` 默认未走 TPU `vocab` + CPU buffer 路径。 | Stage 1 |
| **G4** | `evaluations/doudizhu/controller.py` vs `marvel/eval/arena.py` | `evaluations.run` 会为每个 Agent 起独立子进程；**单芯片 TPU `v5e-1` 为进程独占锁**，双子进程同时占 TPU 会冲突。必须在单进程内复用同一 TPU 设备评测 `MARVEL` vs `MARVEL+Yomi+Kagami`。 | Stage 1 |
| **G5** | `marvel/config.py`, `marvel/training/{vrpo,losses}.py`, `marvel/optim/common.py` | ① 缺少 `doudizhu_win_reward_weight`（混合胜负奖励）；② 缺少 `critic_warmup_iterations`（切换目标/空 Replay 时的 Critic 预热）；③ `compute_clipped_pg_loss` 全局 z-score 归一化导致地主（±2）与农民（±1）advantage 尺度差 2×；④ `normalize_optimizer_for_device` 在 TPU 恢复 CUDA 优化器时不会按 CLI 覆盖 `muon_cast_dtype`。 | Stage 0 / 2 |
| **G6** | `yomi/model.py`, `kagami/connectors/yomi.py`, `kagami/search/{critic_value_estimator,local_subgame}.py` | ① Yomi 采样每步 37 行无 KV-Cache（`use_cache=False`）、每行回 CPU 拼字符串；② Kagami `local-subgame` 与 `CriticActionValueEstimator` 为单局字符串重建 + 非编译前向，比纯网络慢 3–4 个数量级。 | Stage 3 |

> **Kagami 两条搜索路径核实说明**：
> - `routine=local-subgame`（[local_subgame.py](file:///home/ubuntu/doudizhu/kagami/search/local_subgame.py)）：Yomi 暗牌采样 + **`CentralCritic` Q 值叶节点评估**（`SubgameActionValueEstimator`）+ 策略先验锚定 PCFR 求解。
> - `routine=update-equiv`（[doudizhu/engine.py](file:///home/ubuntu/doudizhu/kagami/games/doudizhu/engine.py#L28-L41)）：旧版 **Rollout 模拟**估计 Q 值（`RolloutActionValueEstimator`，`evaluations/doudizhu/agents/marvel.py` 中不绑定 `CentralCritic`）。
> - `CriticActionValueEstimator`（[critic_value_estimator.py](file:///home/ubuntu/doudizhu/kagami/search/critic_value_estimator.py)）：仓库内已实现 **1-step Yomi + `CentralCritic` 期望 Q 值估计**，最适合在阶段 3 改造成 TPU 大批量搜索蒸馏引擎。

---

## 1. 总体路线图与阶段门控

```mermaid
flowchart TD
    S0["Stage 0: 基座准备<br/>流式提取 65 MiB ckpt_26411.pt<br/>补齐 Orchestrator & VRPO 基础能力"]
    S1["Stage 1: Yomi 信念训练 + Kagami 增益验证<br/>v5e-1 训 Yomi 3.49M<br/>单进程配对评测 MARVEL vs MARVEL+Yomi+Kagami"]
    G1{"Gate 1: 搜索增益门控<br/>WP 显著提升 & ADP 不降?"}
    S2["Stage 2: MXU 对齐扩容 + 联合蒸馏 + VRPO 后训练<br/>256/384/6L (7.40M Agent + 15.37M Critic)<br/>Actor+Critic 联合蒸馏冷启动 → VRPO 精调"]
    G2{"Gate 2: 扩容增益门控<br/>纯网络显著超越 26411 基线?"}
    S3["Stage 3: 批量搜索蒸馏闭环 (Expert Iteration)<br/>Yomi KV-Cache 批量化 + 高熵关键步过滤<br/>批量 Yomi+Critic / local-subgame → KL 锚定蒸馏"]
    S3Skip["保留纯网络扩容主线<br/>深化历史池 / 分角色微调 / 奖励退火"]
    Done["最终确认集评测 (≥2,500 组全新配对牌局)<br/>冻结候选模型 & 归档至 Drive"]

    S0 --> S1 --> G1
    G1 -- "通过 (收益明确)" --> S2
    G1 -- "未通过 (仅做纯网络)" --> S2
    S2 --> G2
    G2 -- "通过 & Gate 1 通过" --> S3 --> Done
    G2 -- "通过 & Gate 1 未通过" --> S3Skip --> Done
```

---

## 2. Stage 0：基座准备与基础设施补齐（前置阶段）

### 2.1 目标
把 Drive 中 `35.19 GB` 的 CUDA 全状态压缩包安全转成 `~65 MiB` 的标准轻量基座，并补齐后续三个阶段共用的调度与训练基础设施。

### 2.2 具体交付物

1. **流式轻量提取工具：`scripts/extract_light_checkpoint.py`**
   - 直接从 `ddz-full-checkpoint-v1` `.pt.gz` 流式读取 `current/data.pkl` 与前 `520` 个 storage（keys `0..519`），**无需解压 35 GB 到磁盘或内存**（峰值内存 < 300 MiB）。
   - 保留标准 MARVEL 键：`agent_resume_state_dict`, `critic_state_dict`, `agent_state_dict`, `agent_optimizer_state_dict`, `critic_optimizer_state_dict`, `iteration`, `total_env_steps`, `total_game_steps`, `train_config`，全部转为便携 CPU tensor 保存为 `ckpt_26411.pt`。
   - 自动校验：`strict=True` 装载 `Agent`/`CentralCritic`、零 `NaN/Inf`、输出 SHA-256，并将干净版本上传至 Drive 不可变基座目录 `doudizhu/base_cuda_26411/`。
2. **Orchestrator 通用化：`scripts/tpu_orchestrator.py` & `scripts/launch_tpu_vrpo.sh`**
   - 新增 `--init-checkpoint <local_path|drive_file_id>`：首次建机时若 Drive 实验目录尚无 manifest，自动校验上传该起始 checkpoint 并写入初始 manifest，保证即使首轮未存盘就断连也能自动恢复。
   - 新增 `--train-module`（默认 `marvel.train`，支持 `yomi.train`、`marvel.distill`），让 Yomi 训练、蒸馏冷启动、VRPO 后训练共用同一套 Colab 建机 / Drive 同步 / 断连重建 / Nginx 监控管线。
3. **VRPO 后训练关键开关：`marvel/config.py`, `marvel/training/{vrpo,losses}.py`, `marvel/optim/common.py`**
   - `--doudizhu-win-reward-weight`（`float`，默认 `0.0`，范围 `[0, 1]`）：在编译后的 `_policy_post_fwd` 与 `_critic_post_fwd` 中对 GAE 输入执行 `(1 - w) * rewards + w * sign(rewards) * (2, 1, 1)`，不改 Replay 原始结算收益。
   - `--critic-warmup-iterations`（`int`，默认 `0`）：恢复后前 $N$ 轮仅收集轨迹、填 Replay 并更新 Critic（冻结 Actor 与 EMA），用于切奖励权重或空 Replay 重启时的 Q 值校准。
   - `--role-balanced-advantage`（`bool`，默认 `False`）：在 `compute_clipped_pg_loss` 中按地主（`player_id == 0`）与农民（`player_id > 0`）分别做 advantage 尺度均衡（或地主 ÷ 2 对齐零和幅值），消除农民梯度权重被压半的问题。
   - `normalize_optimizer_for_device` 支持可选 `override_muon_cast_dtype`，防止恢复 CUDA FP32 优化器时悄悄忽略 TPU 的 `--optimizer.muon-cast-dtype bf16`（同时保留默认不覆盖选项以支持纯 FP32 精调）。

### 2.3 验收标准
- 本地 CPU 单测全绿（`.venv/bin/pytest -q -m "not integration"`），新增对流式提取、混合奖励、Critic warmup、角色均衡 advantage 的回归单测。
- `ckpt_26411.pt` 在本地 CPU 与 Colab `v5e-1` 上完成 `1-iter` 冒烟续训，确认 `strict=True`、loss 有限、0 编译异常。

---

## 3. Stage 1：Yomi 信念模型训练 + Kagami 搜索增益验证

### 3.1 目标
用最小的工程改动，在 `v5e-1` 上基于 `ckpt_26411.pt` 训练出配套的 Yomi 信念模型，并**通过严格的配对牌局实测，量化确认 `Yomi + Kagami` 相对纯 `MARVEL_26411` 的真实 WP / ADP 增益**，为 Stage 3 提供客观立项依据。

### 3.2 代码改动清单（低工程量）
1. **补齐 Yomi 工程运维与 TPU 采样加速**：
   - `yomi/config.py` & `yomi/training/trainer.py`：补齐 `max_train_hours`、`max_train_minutes`、`checkpoint_minutes`、`max_checkpoints_to_keep`、`auto_resume` 与 `GracefulStopGuard` 停机落盘（对齐 MARVEL）。
   - `yomi/training/workflow.py`：在 TPU 上加载冻结策略 `load_frozen_policy` 时启用 `action_encoder_mode="vocab"` 与 `torch.compile(backend="tpu", dynamic=False)`，并在 `SamplerConfig` 中对齐 CPU rollout buffer，避免冻结策略采样拖慢 Yomi 训练。
2. **单进程 TPU 配对评测适配器：`scripts/eval_kagami_vs_marvel.py`（复用 `marvel/eval/arena.py`）**
   - 解决单芯片 TPU 进程独占锁问题（避免 `evaluations.run` 双子进程冲突）。
   - 支持在同一进程内共享单个 TPU 设备完成镜像配对（同一手牌互换地主/农民，固定随机种子），同时输出：
     - Role-Avg / Landlord / Peasant **Win Rate (WP ± 95% CI)**
     - Role-Avg / Landlord / Peasant **Average Score Gain (ADP ± 95% CI)**
     - 平均单步耗时（ms/step）与炸弹局统计。

### 3.3 `v5e-1` 训练与评测配置
- **Yomi 模型规格**：沿用默认 `v1.3`（`history_dim=256, decoder_layers=4, decoder_heads=4, belief_layers=2, enable_reward_to_go_head=True`，`3.49M` 参数，已 100% 128 对齐 MXU）。
- **Yomi 训练参数**：
  - `--policy-checkpoint-path ckpt_26411.pt`（加载其 EMA `agent_state_dict`）
  - `--device tpu --amp-dtype bf16 --use-compile --collect-warmup-steps 0`
  - `--rollout-batch-size 128`（视实测内存可扩至 `256`），`--total-iterations 40000`（配合 `--max-train-hours 8~16`，每 15 分钟存盘并同步 Drive）
  - 重点监控：`belief_val/nll_loss`、`belief_val/token_acc`、`belief_val/rtg_mae`。
- **对照评测矩阵**（开发验证集 `seed=20261201`，先跑 `256` 组配对 = `512` 局快筛，优胜配置再跑 `1,024` 组配对 = `2,048` 局确认；推理主模型统一 FP32 贪心）：
  1. `MARVEL_26411`（direct）vs `MARVEL_26411 + Yomi + Kagami(local-subgame, budget=16, floor=8, beta=0.5/1.0/2.0)`
  2. `MARVEL_26411`（direct）vs `MARVEL_26411 + Yomi + Kagami(local-subgame, budget=64, floor=16)`
  3. `MARVEL_26411`（direct）vs `MARVEL_26411 + Yomi + 1-step Critic Q`（直接调用 `CriticActionValueEstimator` + `PolicyRegularizedNoRegretSolver`，样本数 `K=16/32`，用于提前验证 Stage 3A 批量搜索教师的理论上限）
  4. **诊断项（关键）**：因为 `26411` 的 Critic 是在 `w=0.5` 混合奖励下训出的，需单独观察搜索对 **WP** 与 **ADP** 的分项影响，确认 Critic Q 值是否会诱发过度出炸导致 ADP 下滑。

### 3.4 Gate 1（阶段 1 验收与 Stage 3 门控）
- **阶段 1 完成条件**：Yomi 验证集 `belief_val/nll_loss` 收敛稳定、0 NaN/Inf，并完成上述配对评测报告归档至 Drive。
- **Stage 3 放行门槛（满足其一即立项 Stage 3）**：
  - `local-subgame` 或 `1-step Yomi+Critic` 相对纯 `MARVEL_26411` 达到 **Role-Avg WP ≥ +2.5%（95% CI 下界 > 0）** 且 **Role-Avg ADP ≥ 0（不掉净分）**。
- **未达标回退策略**：暂缓 Stage 3 的搜索蒸馏改造，直接进入 Stage 2 专注纯网络扩容与 VRPO 后训练（若原因是 `w=0.5` Critic 偏差，可在 Stage 2 对齐 `w=0.0` Critic 后再复测）。

---

## 4. Stage 2：MXU 对齐扩容 + Actor/Critic 联合蒸馏冷启动 + VRPO 后训练

### 4.1 扩容架构选型（已按 `v5e-1` 128×128 MXU 核实）

经核对 `v5e-1` 硬件特性（`128×128` MXU 阵列、`16.91 GiB` HBM），**修正原 `192/384` 设想为全 128 倍数对齐的 `256/384`**（避免 `history_dim=192` 在每层 Decoder 矩阵乘上浪费 25% MXU 填充算力）：

| 档位 | `history / feature / dec_L / heads / state_L / act_L / fuse_L` | `Agent` 参数 | `Critic` 参数 | 总参数 | `mixer_dim` | `KV@R1024 (bf16)` | 定位 |
|---|---|---:|---:|---:|---:|---:|---|
| 现役基线 | `128 / 256 / 4 / 4 / 3 / 2 / 2` | 1.92M (7.7 MB) | 5.46M (21.8 MB) | 7.37M | 768 (`6×128`) | 1.04 GiB | Teacher / 对照基线 |
| **首选扩容 (`mxu-med`)** | **`256 / 384 / 6 / 8 / 4 / 2 / 2`** | **7.40M (29.6 MB)** | **15.37M (61.5 MB)** | **22.77M** | **1152 (`9×128`)** | **3.11 GiB** | **Stage 2 主力规格（`3.85×` Agent 容量，全轴 128 对齐）** |
| 上限备选 (`mxu-large`) | `256 / 512 / 6 / 8 / 4 / 3 / 2` | 10.45M (41.8 MB) | 24.61M (98.5 MB) | 35.07M | 1536 (`12×128`) | 3.11 GiB | 若 `mxu-med` 饱和后再考虑 |

> 所有档位保持 `head_dim = 32` 不变；在 `R=512~1024`、`micro_batch=32`（靠 `--grad-accum-steps` 控制）下，激活 + 权重 + 优化器 + KVCache 总 HBM 峰值预计 `8–12 GiB`，安全低于 `16.91 GiB` HBM 上限。

### 4.2 Step 2A：Actor + Critic 联合蒸馏冷启动（`marvel/distill.py`）

- **为什么必须双向同步蒸馏**：如果只蒸馏大 `Agent` 而保留随机初始化的大 `Critic`，切入 VRPO 时随机 Critic 的噪声 Q 值会在前几十轮直接破坏已蒸馏好的策略。
- **Teacher 来源**：默认使用 `ckpt_26411.pt` 的 EMA `Agent` + `CentralCritic`（若阶段 1 或中途已产出更强基线，则替换为最强版本）。
- **采样覆盖（防 Covariate Shift）**：复用现有高速 `Sampler`（`~800+ games/s`），以混合温度采样轨迹（例如 `70%` `action_temp=0.0` + `30%` `action_temp=0.5~1.0`），确保 Student 既学透最优路径，也覆盖偏离最优轨的纠错状态。
- **联合损失函数**：
  $$\mathcal{L}_{\text{distill}} = \underbrace{\mathbb{E}_{s}\big[\mathrm{KL}(\pi_{\text{teacher}}(\cdot\mid s)\,\|\,\pi_{\text{student}}(\cdot\mid s))\big]}_{\text{全合法动作分布蒸馏}} + \lambda_Q \underbrace{\mathbb{E}_{s,a\in\mathcal{A}(s)}\big[\mathrm{Huber}_{\delta=10}(Q_{\text{student}}(s,a) - Q_{\text{teacher}}(s,a))\big]}_{\text{全合法动作 Q 值蒸馏}}$$
  （其中 `CentralCritic` 直接在编译图内输出全部合法动作 Q 值或按 taken + 均匀采样合法动作做无偏估计，与现有 `action_encoder_mode="vocab"` 静态形状完全兼容）。
- **预计耗时与产出**：在 `v5e-1` 上跑 `1.5–3` 小时（约 `300 万–600 万` 局 / `1.8 亿–3.6 亿` 决策步），直接产出标准 MARVEL 格式 `ckpt_distill.pt`（可直接接 `marvel.train --resume-from ... --no-resume-optimizer`）。
- **Gate 2A（冷启动放行标准）**：
  - `1,024` 组配对牌局（`2,048` 局）评测 `Student_distill` vs `Teacher_26411`：**Role-Avg WP ≥ 49.0%** 且 **ΔADP ≥ -0.05**，同时验证集 Critic Q 值相对 Teacher 的 MAE < 0.05。

### 4.3 Step 2B：扩容模型 VRPO 后训练（`v5e-1`）

1. **先做硬件自动调优**：用 `scripts/tpu_autotune.py` 对 `256/384/6L` 扫一遍 `rollout_batch_size ∈ {512, 1024}`、`micro_batch ∈ {16, 32, 64}`、`grad_accum_steps`，确定无 VMEM 溢出且 0 OOM 的最快 preset（保存为 `configs/tpu_v5e1_vrpo_med.json`）。
2. **Replay Buffer 内存预算**：开启 `--vrpo.replay-buffer-device cpu --vrpo.replay-buffer-compact` + bit-packed channels + `vocab` action IDs，即使保留 `--replay-buffer-scale 64`（`C=2048` 共 `131,072` 条轨迹），主机 RAM 仅占 **~7.8 GiB / 47 GiB**，完全无压力。
3. **核心训练升级（分步消融，不堆黑盒）**：
   - **Critic Warmup**：开跑前 `10–20` 轮冻结 Actor，仅填 Replay + 校准 Student Critic；
   - **角色均衡 Advantage**：开启 `--role-balanced-advantage` 解决地主/农民梯度 2× 失衡；
   - **历史对手池（PFSP / Historical Pool）**：新增轻量化对手采样器，rollout 时 `75%` 最新自博弈 + `25%` 冻结对手池（包含原 `26411` 强基线 + 滚动保存的历史强 EMA 快照），抑制自博弈循环与过拟合；
   - **奖励权重与精度策略**：
     - 精度：前期高吞吐爬坡可用 BF16（`--amp-dtype bf16 --tpu-matmul-precision medium`），冲刺精调段切纯 FP32（`--amp-dtype none --tpu-matmul-precision high`）消除量化抖动；
     - 奖励权重：先延续 `w=0.5` 保持 Critic 连续性，并在收敛末段消融是否退火回 `w=0.0`（若目标是最大化真实算倍 ADP）或微调 `w=0.75`（若以联合 WP+ADP 选优）；
     - 迭代权重平均：保持 `--agent-merging-beta 0.995~0.999`，同时评估末段 5–10 个快照的 SWA 平均权重。
   - **可选分角色专项精调**：若发现地主与农民提升不同步，可从同一 `mxu-med` 强快照分叉出独立 `landlord` / `farmers` 权重，固定另一方对手池做 Best-Response 精调。

### 4.4 Gate 2B（阶段 2 晋级标准）
- 开发验证集（`1,024` 组配对）跟踪趋势；晋级前在**独立确认集（≥ `2,500` 组配对 = `5,000` 局，未参与调参）**上评测 `Student_RL` vs `MARVEL_26411`（以及 vs 外部强基线 / `25011` 农民）：
  - **Role-Avg WP 显著提升（95% CI 下界 > 50%）** 且 **Role-Avg ADP 显著为正（95% CI 下界 > 0）**，地主与农民两端均无明显退化。

---

## 5. Stage 3：批量化 Yomi + Kagami 搜索蒸馏闭环（受 Gate 1 门控）

> **前提**：仅在 **Gate 1 确认搜索确实显著强于纯网络** 时启动本阶段。目标是在**不牺牲纯网络极速推理**的前提下，把搜索获得的残局/暗牌博弈优势压缩进 Stage 2 扩容后的 `Agent`。

### 5.1 核心性能改造（把搜索吞吐提升 2 个数量级以上）

针对 0.2 节核实的性能瓶颈（G6），按投入产出比实施三项改造：

1. **Yomi 推理 KV-Cache + 静态批量化（`yomi/model.py`, `kagami/connectors/yomi.py`）**
   - 把 `BeliefDecoderConcat` 内部 `TransformerConfig.use_cache` 开放给推理模式：一次性 prefill `[obs_prefix, state_row]`（仅算 1 次），随后 37 行暗牌自回归解码走 `KVCache` 增量步（单步 `T=1`），消除 `37×` 重复全序列计算；
   - 支持一次批处理 `B=64~256` 个 infoset × `K=16~32` 个暗牌粒子（静默 padding 至 TPU 静态桶 + `torch.compile(backend="tpu", dynamic=False)`），用多核 C++ 批处理替代逐条 Python 字符串循环。
2. **高熵关键步过滤器（削减 ~85% 无效搜索）**
   - 仅对满足以下条件的决策点触发搜索：
     - `num_legal_actions >= 3`
     - 基础策略不确定度高：`top1_prob < 0.90` 或策略熵 $H(\pi_{\text{old}}) > H_{\text{thresh}}$
   - 一局约 60 步中仅聚焦最具胜负杠杆的 **6–10 个关键步**（首出定型、抢牌权、炸弹时机、残局双农配合）。
3. **两档搜索教师生成管线（`scripts/generate_search_targets.py`）**
   - **Tier 3A（主力，全 TPU 批量化）**：批量 Yomi 采样 `K=16~32` 个完整暗牌历史 → 走静态 `T=128` 桶 + `action_encoder_mode="vocab"` 的编译化 `CentralCritic` 一次算出所有合法动作的平均 Q 值 $\bar{Q}(s,a)$ → 构造改进分布：
     $$\pi_{\text{search}}(a\mid s) \propto \pi_{\text{old}}(a\mid s)\exp\!\big(\beta\,\bar{Q}(s,a)\big)$$
   - **Tier 3B（高精度补充，聚焦残局/超高熵步）**：对筛选出的 Top-K 极高分歧局面运行 `local-subgame` PCFR（`budget=16~64`），补充多步反事实博弈信号。

### 5.2 离线/异步蒸馏迭代闭环（Expert Iteration）

每轮闭环（1 个 Generation）：
1. **刷新 Yomi**：用当前最新强 `Agent` 微调 Yomi（通常仅需几千步 warm-start，无需从头重训）。
2. **离线生成搜索数据集**：在 `v5e-1` 上批量生成 `30 万–100 万` 个高熵关键步的 `(state, pi_old, pi_search, q_bar)` 分片文件并归档至 Drive。
3. **KL 锚定蒸馏回 `Agent`**：
   $$\mathcal{L} = \mathrm{KL}\big(\pi_{\text{search}} \,\|\, \pi_{\text{student}}\big) + \alpha\,\mathrm{KL}\big(\pi_{\text{old}} \,\|\, \pi_{\text{student}}\big)$$
   （在非搜索步或全局加小权重 $\alpha$ 锚定 $\pi_{\text{old}}$，防止只在关键步微调导致普通步策略遗忘/漂移）。
4. **短段 VRPO 稳态校准**：接 `50–200` 轮轻量 VRPO 自博弈（先 Critic warmup），让 Actor 与 Critic 在新策略分布下重新对齐并消除蒸馏偏差。
5. **配对评测与晋级**：对比「蒸馏前纯网络」vs「蒸馏后纯网络」（两者推理时均**不开搜索**）。

### 5.3 Gate 3（阶段 3 成功标准）
- 蒸馏后的**纯神经网络**（无搜索推理）在独立确认集（≥ `2,500` 组配对）上，相对 Stage 2 最佳模型取得**统计显著的 WP 与 ADP 提升**，且对历史基线（`26411`、`25011`）无回归。

---

## 6. 运维、持久化与风险管控规范

### 6.1 Google Drive 实验目录规范（不可变版本化）
所有新实验统一落在 Drive `doudizhu/`（ID `1sb6iLR3s9gDNQ8Su_Wio5VKLMK6-Ut--`）下，严禁覆写历史目录：
- `base_cuda_26411/`：Stage 0 提取的 65 MiB 轻量基座 + 校验清单
- `yomi_v5e1_exp001_from26411/`：Stage 1 Yomi 信念模型训练与评测报告
- `distill_v5e1_exp001_med256x384/`：Stage 2A 扩容蒸馏冷启动产物
- `vrpo_v5e1_exp001_med256x384/`：Stage 2B 扩容 VRPO 后训练产物
- `search_iter_v5e1_exp001/`：Stage 3 搜索数据集与迭代蒸馏产物

### 6.2 Colab 24h 窗口与监控配置
- 全部长时训练统一经 `tpu_orchestrator.py` 启动：
  - 单次会话时间预算 `--max-train-hours 23.5`（多段任务可用 `48`+ 配合 `--max-rebuilds 5`）；
  - 定期存盘 `--checkpoint-minutes 15~20`，Drive 同步 `--sync-interval-sec 300`；
  - 磁盘与 Drive 淘汰策略 `--max-checkpoints-to-keep 3 --drive-max-checkpoints 10`；
  - 接入静态 Nginx 看板（`--monitor-dir /var/www/doudizhu-monitor`），实时追踪 `loss`、`kl_unif`、`qv_loss`、吞吐与剩余预算。

### 6.3 关键风险与预案

| 风险 | 触发信号 | 缓解 / 回退预案 |
|---|---|---|
| `w=0.5` Critic 导致搜索时炸弹失控、ADP 下滑 | Gate 1 显示 WP 升但 ADP 明显为负 | 调小 `search_beta`（如 `0.25~0.5`）；或先在 `w=0.0` 下对 `26411` 的 Critic 做短期纯得分校准后再复测搜索。 |
| 扩容模型 `256/384/6L` 在 `v5e-1` 上 VMEM 溢出或 HBM OOM | 编译失败或吞吐低于预期 | `tpu_autotune.py` 自动下调 `micro_batch`（`64 → 32 → 16`）并增大 `grad_accum_steps`，必要时把 `rollout_batch_size` 从 `1024` 降至 `512`（KV 减半至 `1.56 GiB`）。 |
| 蒸馏冷启动覆盖不足，切入 VRPO 后胜率瞬间跳水 | Gate 2A 未达 `49%` 或 VRPO 前 20 轮退化 | 提高采样混合温度比例（覆盖更多非最优分支），增大 Critic 蒸馏步数，并强制开启 `10–20` 轮 Critic warmup。 |
| 剥离 30 GiB 旧 Replay 后前期 Q 值震荡 | 续训前 30 轮 `qv_loss` 尖峰、`clip_frac` 异常 | 开启 Critic warmup（先填满至少 `8–16` 轮新自博弈轨迹再放开 Actor 更新）。 |
| 自博弈循环或只针对单一农民过拟合 | 对历史基线或外部强对手胜率倒退 | 强制在 Stage 2B/3 评测矩阵中固定保留 `26411`、`25011` 与历史强 EMA 作为锚点对手，并保持 25% 历史对手池混训。 |

---

## 7. 推荐立即启动的执行顺序

1. **第一步（Stage 0）**：实现 `scripts/extract_light_checkpoint.py`，提取并上传 `ckpt_26411.pt`（65 MiB）；同步补齐 `tpu_orchestrator.py` 的 `--init-checkpoint` / `--train-module` 与 `vrpo.py` 的 `doudizhu_win_reward_weight`、`critic_warmup_iterations`、`role_balanced_advantage`。
2. **第二步（Stage 1）**：补齐 Yomi 运维开关与单进程 TPU 配对评测脚本 → 在 `v5e-1` 上训出 `yomi_26411` → 执行 **Gate 1 实测**。
3. **第三步（Stage 2）**：实现 `marvel/distill.py` → 蒸馏冷启动 `256/384/6L`（过 **Gate 2A**）→ `tpu_autotune.py` 标定最优微批 → 启动扩容 VRPO 后训练（过 **Gate 2B**）。
4. **第四步（Stage 3，条件触发）**：若 Gate 1 通过，落地 Yomi KV-Cache 批量化与高熵关键步搜索蒸馏闭环。
