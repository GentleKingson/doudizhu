# DouDiZhu TPU `v5e-1` 后训练、搜索验证与扩容设计方案

> **状态说明**：本方案已执行完毕，实测结果见 [tpu_v5e1_post_training_results.md](tpu_v5e1_post_training_results.md)；Stage 3 离线搜索蒸馏（Expert Iteration）后续在 4×RTX 4090 上落地，详见 [compshare_4x4090_phase2b_ei_report.md](compshare_4x4090_phase2b_ei_report.md)。本文档保留作为初始架构与门控设计记录。

## 1. 起点基座与代码缺口

### 1.1 起点 Checkpoint（Google Drive）

- 路径：`doudizhu/landlord-mixed075-26411-27411-20261104`（Folder ID `12zWVT88kr5gkT7PS2BGnQL6ZSTuk2mc5`）
- 文件：`checkpoint_00026411_1793722151355827608.pt.gz`（File ID `1jOsc7da8Diohpw9Gb4JfByUYC8W7eYTd`，压缩 `1.18 GiB`，解压 `35.19 GB`，SHA-256 `0a3a68e2fd64821c7d947a4a412c50e4b5daad05cc8fe0cf748c20a2a366e51c`，格式 `ddz-full-checkpoint-v1`）
- 训练进度：`iteration = 26411`，`total_env_steps = 3,252,843,008`，`total_game_steps = 1,860,131,682`
- 架构：`vrpo` / `doudizhu` / `v1.3`（`h128/f256/4L/4H`, `state=3/action=2/fuse=2`）
- 前端 `65.19 MiB`（Storage Keys `0..519`，共 520 个张量，0 NaN/Inf）：
  - `agent_resume_state_dict` / `agent_state_dict`（EMA `beta=0.999`）：各 `76` keys（`1.92M` params，`7.31 MiB`）
  - `critic_state_dict`：`85` keys（`5.46M` params，`20.82 MiB`）
  - `agent_optimizer_state_dict`（`muon=47, adamw=29`）与 `critic_optimizer_state_dict`（`muon=53, adamw=32`）
- 不可直接加载进 `v5e-1`（16.91 GiB HBM）的字段：`replay_buffer_state_dict`（`30.27 GiB`，131,072 条未 bit-pack 轨迹）、`sampler_state_dict`（`2.43 GiB`）、CUDA `rng_state`。
- 原配方：`total_iterations=40000`, `lr_stable_iterations=5000`, `reg_stable_iterations=500`, `agent_lr_decay_power=0.75`, `clip_coef_decay_power=0.5`, `agent_merging_beta=0.999`, `collect_batch_size=2048`, `mini_batches=4`, `ppo.agent_epoch=4`, `vrpo.aux_epoch=4`, `replay_buffer_scale=64`, `doudizhu_win_reward_weight=0.5`。

### 1.2 执行前确认的 6 项工程缺口

| 编号 | 模块 | 缺口 | 阶段 |
|---|---|---|---|
| **G1** | `marvel/model/checkpointable.py` | 无法流式读 `.pt.gz`，在 TPU 上直接加载 35.19 GB 全量快照会 HBM OOM。 | Stage 0 |
| **G2** | `scripts/tpu_orchestrator.py` | 无 `--init-checkpoint` 支持，且硬编码 `marvel.train`，无法托管 `yomi.train` / `marvel.distill`。 | Stage 0/1 |
| **G3** | `yomi/config.py`, `yomi/training/{trainer,workflow}.py` | 缺少时长控制、定期存盘、断点续训与优雅停机；冻结策略未走 TPU `vocab` + 编译路径。 | Stage 1 |
| **G4** | `evaluations/doudizhu/controller.py` | `evaluations.run` 为每个 Agent 启独立子进程，与单芯片 TPU 进程独占锁冲突，需单进程评测器。 | Stage 1 |
| **G5** | `marvel/config.py`, `marvel/training/{vrpo,losses}.py`, `marvel/optim/common.py` | 缺少 `doudizhu_win_reward_weight`、`critic_warmup_iterations`、`role_balanced_advantage`，以及恢复 CUDA 优化器时的 `muon_cast_dtype` 覆盖选项。 | Stage 0/2 |
| **G6** | `yomi/model.py`, `kagami/connectors/yomi.py`, `kagami/search/` | Yomi 采样无 KV-Cache、逐行回 CPU 拼字符串；Kagami `local-subgame` 单局字符串重建且未编译。 | Stage 3 |

## 2. 总体路线与门控

```mermaid
flowchart TD
    S0["Stage 0: 流式提取 65 MiB ckpt_26411.pt + 补齐 Orchestrator/VRPO"]
    S1["Stage 1: 训练 Yomi 3.49M + 单进程配对验证 Kagami 搜索增益"]
    G1{"Gate 1: WP >= +2.5% 且 ADP >= 0?"}
    S2["Stage 2: 256/384/6L 扩容 + Actor/Critic 联合蒸馏 + VRPO 后训练"]
    G2{"Gate 2: 独立确认集显著超越 26411?"}
    S3["Stage 3: 批量搜索蒸馏闭环 (Expert Iteration)"]
    S3Skip["暂缓搜索蒸馏，专注纯网络后训练"]

    S0 --> S1 --> G1
    G1 -- "通过" --> S2
    G1 -- "未通过" --> S2
    S2 --> G2
    G2 -- "Gate 1 & 2 均通过" --> S3
    G2 -- "Gate 1 未通过" --> S3Skip
```

## 3. 分阶段设计

### Stage 0：基座提取与基础设施
- `scripts/extract_light_checkpoint.py`：流式读取 `ddz-full-checkpoint-v1` 的 `data.pkl` 与 keys `0..519`（峰值内存 < 300 MiB），校验 `strict=True`、CRC32 与 0 NaN/Inf，输出便携 CPU tensor `ckpt_26411.pt` 并上传至 `doudizhu/base_cuda_26411/`。
- `scripts/tpu_orchestrator.py`：新增 `--init-checkpoint` 与 `--train-module`。
- `marvel/training/`：新增 `--doudizhu-win-reward-weight`（`(1 - w) * r + w * sign(r) * (2, 1, 1)`，不改 Replay 原始收益）、`--critic-warmup-iterations`、`--role-balanced-advantage` 以及 `override_muon_cast_dtype`。

### Stage 1：Yomi 信念训练与 Gate 1
- 模型：默认 `v1.3`（`h256/4L/4H/belief_layers=2`，`3.49M`，128 对齐 MXU），在冻结 `ckpt_26411.pt`（EMA）分布上以 `bf16 + torch.compile` 训练。
- 单进程 TPU 配对评测（`scripts/eval_kagami_vs_marvel.py`，`seed=20261201`，FP32 贪心）：测试 `local-subgame` 与 `critic-1step` 相对纯 `MARVEL_26411` 的 WP/ADP 变化。
- Gate 1 放行门槛：Role-Avg WP 相对基线 `≥ +2.5%`（95% CI 下界 > 0）且 Role-Avg ADP `≥ 0`。

### Stage 2：MXU 对齐扩容、联合蒸馏与 VRPO 后训练

`v5e-1` 为 `128×128` MXU，因此选定全轴 128 对齐的 `256/384/6L/8H`（`mxu-med`）替代非对齐的 `192/384`：

| 规格 | `h / f / dec_L / H / s_L / a_L / fuse_L` | `Agent` | `Critic` | 总参数 | `mixer_dim` | `KV@R1024 (bf16)` |
|---|---|---:|---:|---:|---:|---:|
| 基线 (`26411`) | `128 / 256 / 4 / 4 / 3 / 2 / 2` | 1.92M | 5.46M | 7.37M | 768 | 1.04 GiB |
| **主力 (`mxu-med`)** | **`256 / 384 / 6 / 8 / 4 / 2 / 2`** | **7.40M** | **15.37M** | **22.77M** | **1152** | **3.11 GiB** |
| 备选 (`mxu-large`) | `256 / 512 / 6 / 8 / 4 / 3 / 2` | 10.45M | 24.61M | 35.07M | 1536 | 3.11 GiB |

- **Step 2A（`marvel/distill.py`）**：同步蒸馏 Teacher 的 EMA `Agent` 与 `CentralCritic`（防止随机 Critic 破坏已蒸馏策略），使用混合温度轨迹（如 70% `T=0` + 30% `T=0.5~1.0`）或 DAgger 防分布偏移：
  $$\mathcal{L}_{\text{distill}} = \mathbb{E}_{s}\big[\mathrm{KL}(\pi_{\text{teacher}}(\cdot\mid s)\,\|\,\pi_{\text{student}}(\cdot\mid s))\big] + \lambda_Q\,\mathbb{E}_{s,a\in\mathcal{A}(s)}\big[\mathrm{Huber}_{\delta=10}(Q_{\text{student}}(s,a) - Q_{\text{teacher}}(s,a))\big]$$
  Gate 2A：1,024 组配对评测 vs `26411` 达到 Role-Avg WP `≥ 49.0%`、ΔADP `≥ -0.05`、Critic MAE `< 0.05`。
- **Step 2B（VRPO 后训练）**：先用 `scripts/tpu_autotune.py` 标定 `mxu-med` 无 VMEM 溢出微批（`configs/tpu_v5e1_vrpo_med.json`），启用 CPU 紧凑 Replay（`scale=64, C=2048` 约占 7.8 GiB RAM）、Critic warmup、历史对手池（25% 对抗 `26411` + 滚动 EMA）、EMA/SWA 权重平均。
  Gate 2B：独立确认集（`≥ 2,500` 组配对 = `5,000` 局）上 WP 95% CI 下界 `> 50%` 且 ADP 95% CI 下界 `> 0`，地主与农民两端无退化。

### Stage 3：批量搜索蒸馏闭环（Expert Iteration）
- 核心提速：为 `BeliefDecoderConcat` 启用 KV-Cache 增量解码、高熵关键步过滤（`num_legal_actions >= 3` 且 `top1_prob < 0.90`）、批量化搜索教师生成。
- KL 锚定蒸馏：
  $$\mathcal{L} = \mathrm{KL}\big(\pi_{\text{search}} \,\|\, \pi_{\text{student}}\big) + \alpha\,\mathrm{KL}\big(\pi_{\text{old}} \,\|\, \pi_{\text{student}}\big)$$
- 蒸馏后接短段 VRPO 校准 Actor/Critic，验收指标为**无搜索纯网络**在独立确认集上对 Stage 2 冠军的显著提升。

## 4. Drive 目录约定与主要风险

Google Drive 根目录 `doudizhu/`（ID `1sb6iLR3s9gDNQ8Su_Wio5VKLMK6-Ut--`）下按实验建不可变版本目录：`base_cuda_26411/`、`yomi_v5e1_exp001_from26411/`、`distill_v5e1_exp001_med256x384/`、`vrpo_v5e1_exp001_med256x384/`、`search_iter_v5e1_exp001/`。

| 风险 | 信号 | 对策 |
|---|---|---|
| `w=0.5` Critic 诱导过度出炸导致 ADP 下滑 | WP 升但 ADP 为负 | 调小 `search_beta`，或用 `w=0.0` 校准 Critic 后复测 |
| `256/384/6L` 在 `v5e-1` 出现 VMEM 溢出 / HBM OOM | 吞吐异常或 OOM | 下调 `micro_batch`（`64 → 32 → 16`）并增大 `grad_accum_steps`，或降 `R=512` |
| 剥离 30 GiB 旧 Replay 后前期 Q 值震荡 | 前 30 轮 `qv_loss` 尖峰 | 开启 `10–20` 轮 `critic_warmup_iterations` |
| 自博弈循环或单边过拟合 | 对历史锚点胜率倒退 | 固定 `26411` 等外部锚点评测，保持 25% 历史对手池混训 |
