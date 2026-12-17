# 7 档平滑等距难度体系 V3 与 Yomi TPU 极速引擎报告

本次 V3 升级在单卡 Colab `TPU v5e-1` 与 **零 CPU 架构扩容** 约束下完成两项核心交付：
1. **Yomi TPU `v5e-1` 极速引擎（Y1–Y19）**：零精度损耗将训练吞吐从 `227 roots/s` 推至实测 **`5,491 roots/s`（`19.44M` 实测端到端 `29.2% MFU`，相对 `4.94M` 旧基线等效算力提速 `~71–78×`）**，并以整局隔离分桶（Y19）根治流式同池发牌记忆，练出 6/6 门禁全过的 `L6` 专属 **`Yomi 2.3 (19.44M)`**（FP32 `NLL = 0.21279`）。
2. **全 7 档平滑等距重排（V3）**：彻底消除 V2 中 `L0→L1`（`+99.9`）断崖及 `L4/L5/L6`（`+6 / -1`）顶档拥挤与倒挂；**`L0–L5` 六个档位全部纯 CPU 零搜索毫秒级运行（`4.9–15.4 ms/move`）**，`L6 宗师` 在 4,096 局盲测上以 **`z = +4.33σ`** 显著胜出 `L5`、以 **`z = +5.79σ`** 胜出 `BASE_26411`。

全部新产物独立导出至 `runs/release_7tier_v3/export/` 并同步至 Google Drive 新目录 `doudizhu/release_7tier_v3`（Folder ID: `14L8_brH2z9jYa2gZGhXSkx3PW8KJLPiI`）；历史 V1（`release_7tier_p0_p2`）与 V2（`release_7tier_v2`）本地及云端目录保持只读未改动。

---

## 1. Yomi TPU `v5e-1` 极速引擎（Y1–Y19）与 `Yomi 2.3 (19.44M)`

### 1.1 关键优化项（全量零精度损耗，FP32 数值/梯度误差 `< 1e-5`）

- **Y1–Y8（流式显存 + RoPE 静态分桶 + 紧凑采样）**：[step.py](../yomi/training/step.py)、[sampler.py](../yomi/runtime/sampler.py)、[workflow.py](../yomi/training/workflow.py) 改为逐块 H2D、按 `obs_len` 分桶 `(32, 48, 72, 177)` 并透传 `obs_pos_offset=177`、设备端标量累加、策略 `vocab` 编码与 `uint8`/`int8`/`int16` 紧凑存储（内存降 10×），彻底解除 `R=256/512` OOM。
- **Y9–Y13（单图融合 + 双缓冲预取）**：融合 `FusedYomiForwardLoss`（单次 `torch.compile(backend="tpu")`）、纯长度桶规划、原生 `int32` 索引、延迟指标同步与双缓冲 CPU→TPU 预取；关闭热循环重复监督校验使采样从 `4,330` 提至 `7,717–8,442 roots/s`。
- **Y14（824× 候选输出 MLP 化简）**：结合 [doudizhu_endpoint_methods_belief.hpp](../nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_methods_belief.hpp) 证明斗地主全部合法候选三元组仅为 `(p∈{2,3,4}, r∈{13..27}, 90)` 共 45 个（+PAD=46），在 [model.py](../yomi/model.py) 中用 46 行词表投影 + `F.linear` + `gather` 替代 37,888 行 MLP（`persistent=False` 缓存，100% 权重兼容）。
- **Y15–Y18b（`bf16 QK^T` + `v5e-1` 16 MB VMEM 驻留发现）**：[transformer.py](../marvel/model/transformer.py) 启用 `bf16 QK^T` + `fp32 softmax`；实测定位 `v5e-1` 16 MB VMEM 悬崖（`B=1024 → 10.2% MFU`，`B=512 → 17.4%`，`B=256 → 22.3%`，`B=128 → 25.2%`，**`B=64 → 31.1–32.2% MFU`**），以 `TpuSuperStepPrefetcher` 预切连续基存储微批拼装平衡混合步。
- **Y19（整局隔离分桶，根治同池发牌记忆）**：在 `PureBucketBatchPlanner.build_epoch_super_steps` 中按 `obs_prefix_mask` 精确恢复整局边界，**整局装入互不相交的优化步**（每步 `~4,096` roots ≈ 115 完整对局，跨步 0 局泄漏），步内维持 `B=64` 纯长度桶满载，彻底消除流式全局打乱导致的单池过拟合（实测 `train_nll` 与 `val_nll` 误差 `< 0.002`）。

### 1.2 单卡 `v5e-1` 实测吞吐对比

| 配置 | 参数量 | 采样吞吐 | 纯训练吞吐 | 端到端吞吐（1 / 2 / 3 ep） | 实测 MFU | 相对旧基线提速 | FP32 RoPE 误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧基线（Stage 2E） | 4.94M | ~250 rps | ~250 rps | 227 rps（`R=256` OOM） | < 2% | 1.0× | — |
| Y18 (`B=128, a=16`) | 4.94M | 7,550 rps | **11,024 rps** | **4,481 / 6,372 / 7,415 rps** | — | **19.7×–32.7×** | `5.96e-07` |
| Y18 (`B=64, a=32`) | **19.44M** | 7,717 rps | **5,491 rps** | **3,208 / 4,050 / 4,439 rps** | **29.2%** | **14.1×–19.6×**（算力 ~75×） | `5.30e-06` |

### 1.3 `Yomi 2.3 (19.44M)` 6 项严格审计（`audit_yomi2.py`，`seed=20268888`）

采用 `h=512, 6L, 8H, 2b + RTG` 在 `L4_V2` 分布上经 Y19 整局隔离训练 4,000 步 WSD 退火，2-ckpt Soup（`ckpt_3750 + ckpt_4000`）以 6/6 门禁全过晋升为 `yomi.pt`：

| 指标 | `Yomi 2.2` (4.94M) | **`Yomi 2.3 soup2` (19.44M)** | 变化 / 门禁 |
|---|---:|---:|---|
| 独立验证 FP32 NLL | 0.23357 | **0.21279** | **`-0.02078 nats`**（远优于 `< 0.220`） |
| 独立验证 BF16 NLL | — | **0.21282** | 与 FP32 差 `3e-5` |
| Token Accuracy | 88.55% | **89.56%** | **`+1.01%`**（`> 86.5%` 通过） |
| RTG MAE | 1.0689 | **1.0058** | `-5.9%` |
| IEEE FP32 KV-Cache 最大误差 | — | **`7.15e-06`** | `< 1e-5` 通过 |
| 合法率 / 信息集一致率 / NaN | 100% / 100% / 0 | **100.0% / 100.0% / 0** | 全部通过 |
| 猜牌命中率（开 / 中 / 残） | — | **70.2% / 75.9% / 83.9%** | 符合预期 |

---

## 2. `L6 宗师` 升级与 8,192 局未见确认集结果

1. **引擎与搜索升级**：
   - C++ 残局求解器（[doudizhu_endpoint_endgame.hpp](../nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_endgame.hpp)）新增两手必胜压制短路（Dominance Pruning）与精确 minimax 回归单测。
   - [marvel.py](../kagami/connectors/marvel.py) 新增 `DualRoleMarvelModel`（`L+` / `P1+` / `P2+` 零开销分流至地主/农民双权重）；[yomi.py](../kagami/connectors/yomi.py) 扩展高粒子静态桶至 `512`；[endgame_solver.py](../kagami/search/endgame_solver.py) 与 [symmetric_lookahead.py](../kagami/search/symmetric_lookahead.py) 升级为 `HYB_CL_D1_minp6_B32`（中局 `D=1` 锐化 Critic-Lookahead `child_policy_temp=0.4, B=16, max_actions=6` + 早残局 `tot<=24 / min_p<=6, B_eg=32, β=4.0` + Critic 未完解回退）。
   - 消融验证：贝叶斯历史似然重加权（`tau_like=0.4`）因与自回归 Yomi 重复计历史且慢 `2.61×` 而按数据否决。
2. **消融与 4,096 局未见确认集（`seed=20269999`）**：

| 对阵与样本量 | 角色均值胜率 ± CI95 | 显著性 $z$ | 角色均值 ADP ± CI95 | 地主 / 农民胜率 | 均步耗时 / 炸弹率 |
|---|---:|---:|---:|---:|---:|
| Phase 1.1 Arm B（旧 `Yomi 2.2`）vs `L5` (1,024g, `20267777`) | 51.46% ± 0.99% | +2.90σ | +0.0898 ± 0.0672 | 33.79% / 69.14% | 71.4 ms / 42.2% |
| Phase 1.3a（新 `Yomi 2.3`）vs `L5` (1,024g, `20267777`) | **51.66% ± 1.02%** | **+3.19σ** | **+0.1445 ± 0.0766** | 34.96% / 68.36% | 86.4 ms / 41.8% |
| **Confirm：`L6_V3 vs L5_V2_DUAL`（4,096g, `20269999`）** | **51.10% ± 0.50%** | **+4.33σ** | **+0.0762 ± 0.0410** | 37.74% / 64.45% | 72.4 ms / 42.2% |
| **Confirm：`L6_V3 vs BASE_26411`（4,096g, `20269999`）** | **52.29% ± 0.78%** | **+5.79σ** | **+0.1582 ± 0.0645** | 39.21% / 65.38% | 71.9 ms / 42.3% |

> 旧 V2 `L6_opt` 在同种子 `20269999` 对 `BASE_26411` 为 `51.90% / +0.0811 ADP`；`L6_V3` 不仅将 ADP 增益翻倍至 **`+0.1582`**，且在 4,096 局盲测中直接击败 `L5_V2_DUAL`（95% CI 下界 `50.60% > 50.5%`）。

---

## 3. 全 7 档平滑等距梯队（V2 vs V3）与双验收

通过同架构线性模式连通（LMC）轨迹权重插值（[calibrate_tier_interpolation.py](../scripts/calibrate_tier_interpolation.py)）与角色不对称采样控制（[policy_controls.py](../marvel/policy_controls.py)，`L0–L2` 收紧地主、微松农民），并在 `tiers_manifest.json` 补入农民位人类队友防坑收紧配置，完成 7 路循环赛（21,504 局）+ `L6` 确认赛联合 Bradley-Terry Elo（共 30,208 局，`BASE_26411 = 1500.0`）与 `L3` 固定人类代理直线验收：

| 档位 | 轻量化文件（体积） | 推理形态 | V2 Elo | **V3 联合 Elo（档间差）** | **人类代理 (`L3`) 胜率**（LL / PE） | 本地 4 核 CPU 均耗时 / P95 | KV-Cache 误差 |
|---|---|---|---:|---:|---:|---:|---:|
| **L0 萌新** | `novice.pt` (0.44 MiB) | 纯 CPU（不对称采样） | 1267.6 | **1263.0**（—） | **71.09%**（60.5% / 81.6%） | **4.90 ms** / 5.45 ms | `5.22e-08` |
| **L1 入门** | `beginner.pt` (1.01 MiB) | 纯 CPU（插值+不对称） | 1367.5 (+99.9) | **1325.7**（**+62.7**） | **60.25%**（48.8% / 71.7%） | **5.42 ms** / 6.26 ms | `3.73e-08` |
| **L2 休闲** | `casual.pt` (2.78 MiB) | 纯 CPU（插值+不对称） | 1419.0 (+51.5) | **1366.3**（**+40.6**） | **56.15%**（46.1% / 66.2%） | **7.51 ms** / 12.74 ms | `1.79e-07` |
| **L3 进阶** | `intermediate.pt` (7.34 MiB) | 纯 CPU（插值贪婪） | 1463.6 (+44.6) | **1411.7**（**+45.4**） | **50.00%**（基准代理） | **8.77 ms** / 9.71 ms | `5.96e-08` |
| **L4 高手** | `expert.pt` (7.33 MiB) | 纯 CPU（全视野贪婪） | 1508.2 (+44.6) | **1463.7**（**+52.0**） | **42.77%**（31.1% / 54.5%） | **8.48 ms** / 9.46 ms | `1.79e-07` |
| **L5 大师** | `policy_{landlord,peasant}.pt` (28.28 MiB ×2) | **纯 CPU（双权重贪婪）** | ~1514 (+6) | **1506.6**（**+42.9**） | **37.01%**（24.6% / 49.4%） | **14.74 / 15.35 ms** | `≤5.09e-10` |
| **L6 宗师** | `policy.pt` (含 Critic 86.94 MiB) + `policy_peasant.pt` + `yomi.pt` (74.18 MiB) | GPU/TPU 或单桌 CPU 混合搜索 | ~1513 (-1) | **1514.2**（**+7.6**, `z=+4.33σ`） | **37.70% ± 2.96%**（512g，ADP `-0.805`） | 72.4 ms（TPU）/ ~142 ms（4核CPU） | `7.15e-06` |

- **基础底线**：全 7 档 `OMW = 100%`；对随机策略胜率 `L0 = 96.48%`（≥ 94%）、`L1 = 98.24%`（≥ 97%）。
- **本地终验**：全部 9 个权重严格通过 `weights_only=True` 加载、`0 NaN/Inf`、剪枝误差 `0.0`、IEEE FP32 KV-Cache `< 1e-6`；[validate_tiers_manifest_v2.py](../scripts/validate_tiers_manifest_v2.py) 校验 V1 / V2 / V3 三套清单及 SHA256 全部 **0 errors**。

---

## 4. 产物清单与归档位置

- 本地独立导出目录：`runs/release_7tier_v3/export/`（`novice.pt`, `beginner.pt`, `casual.pt`, `intermediate.pt`, `expert.pt`, `policy.pt`, `policy_landlord.pt`, `policy_peasant.pt`, `yomi.pt`, `tiers_manifest.json`）
- Google Drive 独立目录：`doudizhu/release_7tier_v3`（Folder ID: `14L8_brH2z9jYa2gZGhXSkx3PW8KJLPiI`）
- 复现与校验脚本：[build_tiers_manifest_v3_release.py](../scripts/build_tiers_manifest_v3_release.py)、[calibrate_tier_interpolation.py](../scripts/calibrate_tier_interpolation.py)、[eval_v3_dual_ladder.py](../scripts/eval_v3_dual_ladder.py)、[bench_yomi_tpu_v3.py](../scripts/bench_yomi_tpu_v3.py)
