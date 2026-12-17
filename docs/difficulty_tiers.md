# 七档难度体系（V3 发行版与演进归档）

当前线上版本为 V3（`runs/release_7tier_v3/export/`），包含 `L0–L6` 共 7 个难度档位和 `tiers_manifest.json`（Schema v2.0）。`L0–L5` 全部为纯策略零搜索推理，可在 CPU 上单步毫秒级运行；仅最高档 `L6` 启用信念采样与在线混合搜索。C++ / `ggml` 部署与 Q8_0 加速数据见 [cpp_inference/README.md](../cpp_inference/README.md)。

## 1. 当前 V3 七档配置与评测数据

V3 通过同架构线性模式连通（LMC）轨迹权重插值（[calibrate_tier_interpolation.py](../scripts/calibrate_tier_interpolation.py)）和角色不对称采样（`L0–L2` 收紧地主、放松农民），把 V2 中 `L0→L1`（`+99.9 Elo`）的断崖和 `L4/L5/L6`（`+6 / -1 Elo`）的拥挤倒挂拉开为均匀阶梯。

下表汇总 7 路循环赛（21,504 局）叠加 `L6` 确认赛的联合 Bradley-Terry Elo（共 30,208 局，`BASE_26411 = 1500.0`），以及固定人类代理（`L3`）直线测试与本机 4 核 ARM64 CPU PyTorch FP32 延迟：

| 档位 | 权重文件（体积 / 架构） | 记牌遮罩 / 注意力窗口 | 推理控制 | V3 Elo（档间差） | L3 代理胜率（地主 / 农民） | PyTorch 4 核 CPU（均 / P95） | KV-Cache 误差 |
|---|---|---|---|---:|---:|---:|---:|
| L0 萌新 | `novice.pt`（0.44 MiB, `h48/f64/2L/4H`, 0.11M） | `all` / 4 | 不对称采样 + OMW | 1263.0（—） | 71.09%（60.5% / 81.6%） | 4.90 / 5.45 ms | 5.22e-8 |
| L1 入门 | `beginner.pt`（1.01 MiB, `h64/f96/2L/4H`, 0.26M） | `below_2` / 8 | 插值 + 不对称采样 + OMW | 1325.7（+62.7） | 60.25%（48.8% / 71.7%） | 5.42 / 6.26 ms | 3.73e-8 |
| L2 休闲 | `casual.pt`（2.78 MiB, `h96/f160/3L/4H`, 0.72M） | `below_j` / 20 | 插值 + 不对称采样 + OMW | 1366.3（+40.6） | 56.15%（46.1% / 66.2%） | 7.51 / 12.74 ms | 1.79e-7 |
| L3 进阶 | `intermediate.pt`（7.34 MiB, `h128/f256/4L/4H`, 1.92M） | `none` / 32 | 插值 + 贪心 + OMW | 1411.7（+45.4） | 50.00%（基准） | 8.77 / 9.71 ms | 5.96e-8 |
| L4 高手 | `expert.pt`（7.33 MiB, `h128/f256/4L/4H`, 1.92M） | `none` / 全视野 | 全视野贪心 + OMW | 1463.7（+52.0） | 42.77%（31.1% / 54.5%） | 8.48 / 9.46 ms | 1.79e-7 |
| L5 大师 | `policy_{landlord,peasant}.pt`（28.28 MiB ×2, `h256/f384/6L/8H`, 7.40M） | `none` / 全视野 | 双权重贪心 + OMW | 1506.6（+42.9） | 37.01%（24.6% / 49.4%） | 14.74 / 15.35 ms | ≤ 5.09e-10 |
| L6 宗师 | `policy.pt`（含 Critic 86.94 MiB）+ `policy_peasant.pt` + `yomi.pt`（74.18 MiB） | `none` / 全视野 | `HYB_CL_D1_minp6_B32` + OMW | 1514.2（+7.6, `z=+4.33σ`） | 37.70% ± 2.96%（512 局） | 72.4 ms（TPU）/ ~142 ms（4 核 CPU） | 7.15e-6 |

基础底线与离线校验结果：

- 全 7 档一手必赢率（OMW）为 `100.00%`；对合法随机策略（`RandomLegal`）胜率：`L0 = 96.48%`、`L1 = 98.24%`。
- 9 个导出权重均通过 `torch.load(..., weights_only=True)`、0 NaN/Inf、裁剪前向误差 `0.0`、IEEE FP32 KV-Cache 误差 `< 1e-6`。
- [validate_tiers_manifest_v2.py](../scripts/validate_tiers_manifest_v2.py) 校验 V1 / V2 / V3 三套 `tiers_manifest.json` 及其 SHA-256 均为 0 errors。

## 2. `Yomi 2.3 (19.44M)` 与 TPU 训练引擎（Y1–Y19）

旧版 `yomi.train` 在单卡 Colab `TPU v5e-1` 上 `rollout_batch_size=256` 即 OOM，吞吐仅 `227 roots/s`（`< 2%` MFU），无法在单卡上训练 19.44M 信念模型。按 Y1–Y19 逐步定位并修复瓶颈（全部经过 FP32 前向与梯度误差 `< 1e-5` 校验）：

1. Y1–Y8（流式显存、RoPE 分桶与紧凑采集）：[step.py](../yomi/training/step.py)、[sampler.py](../yomi/runtime/sampler.py) 与 [workflow.py](../yomi/training/workflow.py) 改为逐块 H2D、按有效长度分桶 `(32, 48, 72, 177)` 并透传 `obs_pos_offset=177`、设备端标量累加、策略 `vocab` 编码及 `uint8`/`int8`/`int16` 紧凑存储，内存降约 10×，解除 `R=256/512` OOM。
2. Y9–Y13（单图融合与双缓冲预取）：将前向、NLL、RTG Huber 与反向融为 `FusedYomiForwardLoss`（单次 `torch.compile(backend="tpu")`），采用纯长度桶规划、原生 `int32` 索引、延迟指标同步和 CPU→TPU 双缓冲；移除热循环中重复的监督合法性校验后，采样吞吐从 `4,330` 升至 `7,717–8,442 roots/s`。
3. Y14（候选输出 MLP 词表化）：依据 [doudizhu_endpoint_methods_belief.hpp](../nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_methods_belief.hpp)，斗地主合法信念候选三元组只有 `(p∈{2,3,4}, r∈{13..27}, 90)` 共 45 项加 PAD 合计 46 项。[yomi/model.py](../yomi/model.py) 改为 46 行词表投影 + `F.linear` + `gather`，替代 37,888 行逐元素 MLP（缓存标为 `persistent=False`，权重完全兼容）。
4. Y15–Y18b（`bf16 QK^T` 与 `v5e-1` 16 MiB VMEM 边界）：[transformer.py](../marvel/model/transformer.py) 启用 `bf16 QK^T` + `fp32 softmax`。实测在 `v5e-1` 上微批超过 64 会触发 VMEM 溢出（`B=1024 → 10.2%`、`B=512 → 17.4%`、`B=256 → 22.3%`、`B=128 → 25.2%`、`B=64 → 31.1–32.2% MFU`），因此由 `TpuSuperStepPrefetcher` 预切连续微批拼装平衡步。
5. Y19（整局隔离分桶）：流式刷新若在池内全局打乱，同局多个 root 会跨优化步泄漏导致记忆过拟合。`PureBucketBatchPlanner.build_epoch_super_steps` 按 `obs_prefix_mask` 恢复整局边界，把整局装入互不相交的优化步（每步约 4,096 roots / 115 局），步内仍维持 `B=64` 纯长度桶满载，训练与验证 NLL 差收敛至 `< 0.002`。

单卡 `v5e-1` 实测吞吐对比：

| 配置 | 参数量 | 采样吞吐 | 纯训练吞吐 | 端到端吞吐（1 / 2 / 3 ep） | MFU | 相对旧基线 | FP32 RoPE 误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧基线（Stage 2E） | 4.94M | ~250 rps | ~250 rps | 227 rps（`R=256` OOM） | < 2% | 1.0× | — |
| Y18（`B=128, a=16`） | 4.94M | 7,550 rps | 11,024 rps | 4,481 / 6,372 / 7,415 rps | — | 19.7×–32.7× | 5.96e-7 |
| Y18（`B=64, a=32`） | 19.44M | 7,717 rps | 5,491 rps | 3,208 / 4,050 / 4,439 rps | 29.2% | 14.1×–19.6×（等效算力 ~75×） | 5.30e-6 |

`Yomi 2.3`（`h=512, 6L, 8H, 2b + RTG`，19.44M）在 `L4_V2` 分布上经 Y19 整局隔离训练 4,000 步 WSD 退火，取 `ckpt_3750 + ckpt_4000` 均权 Soup，经 [audit_yomi2.py](../scripts/audit_yomi2.py)（`seed=20268888`）6 项审计全部通过：

| 指标 | Yomi 2.2（4.94M） | Yomi 2.3 soup2（19.44M） | 门禁要求 |
|---|---:|---:|---|
| 留出验证 FP32 NLL | 0.23357 | 0.21279（`-0.02078 nats`） | `< 0.220` |
| 留出验证 BF16 NLL | — | 0.21282（与 FP32 差 `3e-5`） | — |
| Token Accuracy | 88.55% | 89.56%（`+1.01%`） | `> 86.5%` |
| RTG MAE | 1.0689 | 1.0058（`-5.9%`） | — |
| IEEE FP32 KV-Cache 最大误差 | 7.63e-6 | 7.15e-6 | `< 1e-5` |
| 合法率 / 信息集一致率 / NaN | 100% / 100% / 0 | 100.0% / 100.0% / 0 | 100% / 0 |
| 暗牌命中率（开 / 中 / 残） | — | 70.2% / 75.9% / 83.9% | — |

## 3. `L6` 混合搜索升级与未见集确认

V3 `L6` 采用 `HYB_CL_D1_minp6_B32`：双权重底座（`DualRoleMarvelModel`）、中局 `D=1` 锐化 Critic-Lookahead（`child_policy_temp=0.4`、`B=16`、`max_actions=6`）以及早残局精确求解（`tot<=24 / min_p<=6`、`B_eg=32`、`beta=4.0`、`kl_anchored`，超节点预算回退 Critic）。C++ 残局求解器（[doudizhu_endpoint_endgame.hpp](../nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_endgame.hpp)）补充了 2-slot Killer Move、置换表最佳着法签名（`TT_SIZE = 2^19`）、零窗 PVS（`PVS_EPS = 1e-6`）与两手必胜压制短路（Dominance Pruning）。

消融中测试过贝叶斯历史似然粒子重加权（`kagami/search/particle_reweight.py`, `tau_like=0.4`），由于与自回归 Yomi 重复计入出牌历史且推理慢 2.61×，未进入正式配置。

未见确认集（`seed=20269999`，4,096 局）及开发集对照（`seed=20267777`，1,024 局）：

| 对阵与样本量 | 角色均值胜率 ± CI95 | z 值 | 角色均值 ADP ± CI95 | 地主 / 农民胜率 | 均步耗时 / 炸弹局率 |
|---|---:|---:|---:|---:|---:|
| Arm B（旧 Yomi 2.2）vs `L5`（1,024g, `20267777`） | 51.46% ± 0.99% | +2.90σ | +0.0898 ± 0.0672 | 33.79% / 69.14% | 71.4 ms / 42.2% |
| `L6_V3`（Yomi 2.3）vs `L5`（1,024g, `20267777`） | 51.66% ± 1.02% | +3.19σ | +0.1445 ± 0.0766 | 34.96% / 68.36% | 86.4 ms / 41.8% |
| Confirm：`L6_V3` vs `L5_V2_DUAL`（4,096g, `20269999`） | 51.10% ± 0.50% | +4.33σ | +0.0762 ± 0.0410 | 37.74% / 64.45% | 72.4 ms / 42.2% |
| Confirm：`L6_V3` vs `BASE_26411`（4,096g, `20269999`） | 52.29% ± 0.78% | +5.79σ | +0.1582 ± 0.0645 | 39.21% / 65.38% | 71.9 ms / 42.3% |

对比同种子下旧 V2 `L6`（对 `BASE_26411` `51.90% / +0.0811 ADP`），V3 `L6` 将 ADP 增益提高到 `+0.1582`，并对 `L5` 保持稳定领先（95% CI 下界 `50.60%`）。

## 4. 版本演进、关键经验与归档索引

难度体系经历四版迭代，各版产物目录只读隔离，可按需回溯：

| 版本 | 日期与算力 | 核心变化 | `BASE_26411` 标定范围（`seed=20269999`） | Google Drive 目录（Folder ID） |
|---|---|---|---|---|
| V0（6 档初版 `L1–L6`） | 2026-12-06, 4×4090 | 路线 B+ 轻量蒸馏 `L1–L3`（记牌遮罩 + 局部滑窗 + 蒸馏期 1-ply 纠偏），复用 `P2B_EI_CHAMP` 与 `Yomi 2.1` | `L1 28.61%` / `L2 36.60%` / `L3 46.24%` / `L4 51.23%` / `L5(T1) 51.42%` / `L6(T3) 51.39%` | `doudizhu/release_p2b_difficulty_tiers/`（`1TWkezVrMiQ0OvFcBbKaqSQKwnnFzVUAE`） |
| V1（P0–P2 7 档 `L0–L6`） | 2026-12-15, TPU `v5e-1` | 新增 `L0 萌新`（`0.44 MiB`）、共享推理控制（1-ply OMW + `bounded_regret` + 3 牌风 + 非对称配桌规则）、`tiers_manifest.json` v2 | `L0 16.94%` / `L1 29.15%` / `L2 36.23%` / `L3 46.26%` / `L4 50.93%` / `L5(T2) 52.05%` / `L6 51.39%` | `doudizhu/release_7tier_p0_p2/`（`1p1HyTKuYm01PbQhENEociqgMHMnIOw5F`） |
| V2（双权重 + PVS） | 2026-12-16, TPU `v5e-1` | C++ PVS 残局、EI v2（75k 样本）+ 纯 FP32 VRPO（~400 万局）+ 地主/农民双权重专精（`L4_V2_DUAL` `51.28% / +0.0824`）、`Yomi 2.2 Soup` | Elo：`1267.6 / 1367.5 / 1419.0 / 1463.6 / 1508.2`（`L4–L6` 拥挤） | `doudizhu/release_7tier_v2/`（`1aAQZ8DE1o44EMBVX1ugo92Q_otT4Mtkd`） |
| V3（当前版，平滑等距 + `Yomi 2.3`） | 2026-12-17, TPU `v5e-1` | Y1–Y19 训练引擎 + `Yomi 2.3 (19.44M)` + `L6` 升级 + LMC 插值重排 + 角色不对称控制；`L0–L5` 全纯 CPU | Elo：`1263.0 / 1325.7 / 1366.3 / 1411.7 / 1463.7 / 1506.6 / 1514.2` | `doudizhu/release_7tier_v3/`（`14L8_brH2z9jYa2gZGhXSkx3PW8KJLPiI`） |

历史版本中沉淀下来的几条工程结论直接沿用至今：

- 教师 OMW 缺陷与推理兜底：V0 蒸馏初版 `L3` 在 4,096 局中一手必赢率一度跌至 `95%`，根因是教师 `P2B_EI_CHAMP` 自身在持火箭剩两张时存在约 6% 的 `PASS` 放水（`92.48%–93.84%`）。除在 `marvel/distill.py` 增加 `--correct-teacher-one-move-win` 外，V1 起在推理层强制开启 `force_one_move_win=True`，使全 7 档 OMW 稳定在 `100.00%`。
- 非对称农民队友配桌（V1 实测，1,024 副牌，`seed=20269999`）：低档玩家执农民时把 AI 队友升一档，农民胜率提升 `+2.44% ~ +8.11%`（`L0` `53.71% → 61.82%`、`L1` `58.01% → 60.45%`、`L2` `59.47% → 66.80%`）。该规则以声明式 `table_pairing_rules` 与 `dda_rules` 写入 `tiers_manifest.json` v2，由游戏大厅侧消费。
- 牌风预设边界（V1 实测）：纯策略 `L2` 的 `conservative / balanced / aggressive` 将炸弹局率区分在 `36.08% / 37.40% / 38.38%`，同时胜率不跌、OMW 维持 `100%`；搜索档通过 `win_reward_weight`（`0.85 / 0.5 / 0.0`）调节风格。
- 双权重收益（V2 实测，10,240 局）：`L4_V2` 单权重为 `51.26% / +0.0756`，地主保留 `L4_V2`（`38.55%`）、农民替换为专精权重 `pe_ckpt_250`（`64.00% / +0.8184`）后，双权重组合 `L4_V2_DUAL` 达 `51.28% / +0.0824`，直接对阵单权重胜率 `50.12% (+0.0225 ADP)`，且 CPU 单步推理延迟不变。

V3 本地导出目录为 `runs/release_7tier_v3/export/`，复现与校验脚本：[build_tiers_manifest_v3_release.py](../scripts/build_tiers_manifest_v3_release.py)、[calibrate_tier_interpolation.py](../scripts/calibrate_tier_interpolation.py)、[eval_v3_dual_ladder.py](../scripts/eval_v3_dual_ladder.py)、[bench_yomi_tpu_v3.py](../scripts/bench_yomi_tpu_v3.py)。
