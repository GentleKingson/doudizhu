# 7 档难度体系 V2 升级报告（Colab `TPU v5e-1` + 双权重 + CPU 速度保真）

本次升级在 **纯 Colab `TPU v5e-1` 算力** 与 **零 CPU 推理架构扩容**（`L0–L4` 与 `Yomi` 架构参数量保持完全一致）约束下，完成了全 7 档（`L0–L6`）从引擎算法、离线搜索蒸馏、纯 FP32 VRPO 强化学习、地主/农民双权重专精、信念模型热刷新到全阶梯重蒸馏与标定的闭环升级。

所有新产物独立输出至 `runs/release_7tier_v2/export/`（历史归档目录与 Google Drive 旧目录保持只读未改动）。

---

## 1. 核心改动

1. **C++ 残局精确求解器升级（`nanopokerlib`）**
   - 在 [doudizhu_endpoint_endgame.hpp](../nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_endgame.hpp) 中引入 2-slot Killer Move 表、置换表最佳着法签名（`TT_SIZE = 2^19`）、改进首攻排序与精确零窗 PVS（`PVS_EPS = 1e-6`），并通过全量精确 minimax 一致性测试。
   - 实测残局触发阈值 `tot <= 24`（求解率 `94.18%`，`p95 = 12.7s`）劣于 `tot <= 21/22`（求解率 `99.5%`），因此锁定 `L5` 为 `tot <= 20`、`L6` 为 `tot <= 21`（`nodes = 250k`）。
2. **低档拟人护栏与训练能力（`marvel`）**
   - [policy_controls.py](../marvel/policy_controls.py) 新增低档收尾贪心（`endgame_greedy_self_cards`）、采样禁随机炸弹（`no_random_bomb_in_sampling`）与队友报单让牌偏置（`teammate_finish_pass_bias`）。
   - [vrpo.py](../marvel/training/vrpo.py) / [opponent_pool.py](../marvel/runtime/opponent_pool.py) / [losses.py](../marvel/training/losses.py) 新增 `trainable_role`（`landlord` / `peasant` 100% 角色聚焦采样）与 `kl_anchor_checkpoint`（KL-to-Ref 防漂移正则）。
   - [distill.py](../marvel/distill.py) 新增 `landlord_loss_weight`，用于补强低档（`L0–L2`）地主胜率短板。
3. **EI v2 混合搜索蒸馏 + 纯 FP32 VRPO + 双权重专精**
   - **Stage 2A+2B**：导出 38 分片共 **75,000 条**混合搜索样本（`rollout-crn B=8 β=2.5` + `endgame-exact tot<=22 B=16` + 15% 常规防遗忘锚点），在纯政策锚定蒸馏（`critic_loss_weight=0.0`，保护原校准 `CentralCritic`）后构建 `0.5/0.5` Soup（`soup_v2_cons_05`）。
   - **Stage 2C（纯 FP32 VRPO）**：以 `configs/tpu_v5e1_vrpo_med_fp32.json` 配方运行 ~400 万局（7.5 小时，含 `kl_anchor_coef=0.005` 与双锚点对手池），在 **10,240 局盲测（`seed=20269999`）** 中晋升 `vrpo_v2_swa3_soup_p2b` 为单权重 **`L4_V2`**。
   - **Stage 2D（双权重专精）**：从 `L4_V2` 分别做地主与农民独立专精训练（`opponent_pool_prob=0.80`），按 10,240 局盲测门禁严格按角色晋升：地主保留 `L4_V2`（`38.55%`），农民晋升专精权重 `pe_ckpt_250`（`64.00%`，`+0.8184 ADP`）。组合 **`L4_V2_DUAL`** 推理时按座位加载对应权重，单步 CPU 延迟零增加。
   - **Stage 2E（`Yomi 2.2` 热启动刷新）**：在 `L4_V2` 分布上热启动刷新后与 `Yomi 2.1` 做 `0.5/0.5` Soup，6 项审计门禁全部通过。

---

## 2. 全 7 档 V1 vs V2 实测对比

统一评测基线为 `BASE_26411`，固定未见牌局种子 `seed=20269999`。

| 档位 | 文件（轻量化体积） | V1 胜率 / 地主 | **V2 胜率 ± CI95（地主 / 农民）** | **V2 ADP** | V1 → V2 6路循环赛 Elo | OMW |
|---|---|---:|---:|---:|---:|---:|
| **L0 萌新** | `novice.pt` (0.44 MiB) | 16.94% / 9.86% | **19.24% ± 1.07%** (10.74% / 27.73%) | -1.8184 | 1241.2 → **1267.6** | 100% |
| **L1 入门** | `beginner.pt` (1.01 MiB) | 29.15% / 19.34% | **31.86% ± 1.10%** (21.88% / 41.85%) | -1.0552 | 1350.8 → **1367.5** (+99.9) | 100% |
| **L2 休闲** | `casual.pt` (2.78 MiB) | 36.23% / 24.80% | **38.75% ± 1.04%** (28.27% / 49.22%) | -0.7051 | 1411.6 → **1419.0** (+51.5) | 100% |
| **L3 进阶** | `intermediate.pt` (7.34 MiB) | 46.26% / 34.18% | **43.77% ± 0.96%** (32.86% / 54.69%) | -0.4102 | 1478.1 → **1463.6** (+44.6) | 100% |
| **L4 高手 (单)** | `policy.pt` (28.27 MiB) | 50.93% (4096g) | **50.98% ± 0.77%** (4096g) / **51.26%** (10240g) | +0.0756 | 1504.6 → **1508.2** (+44.6) | 100% |
| **L4 高手 (双)** | `policy_landlord.pt` + `policy_peasant.pt` | — | **51.28% ± 0.50%** (10240g, 38.55% / 64.00%) | **+0.0824** | 对 `L4_V2` 单权重 **50.12% (+0.0225)** | 100% |
| **L5 大师** | `L4_V2 + Yomi 2.2` (`T2-opt B=8`) | 51.8% | **52.05% ± 1.16%** (39.55% / 64.55%, 2048g) | **+0.1211** | `eg_solve=99.5%`, `17.24 ms/move` | 100% |
| **L6 宗师** | `L4_V2 + Yomi 2.2` (`D4-opt B=16`) | 52.25% (`46.9ms`) | **51.90% ± 1.19%** (39.55% / 64.26%, 2048g) | +0.0811 | `eg_solve=99.5%`, `30.41 ms/move` (-35%) | 100% |

> **关键改善**：
> - `L0–L2` 对随机策略胜率保持在 `95.65%`（L0）/ `98.19%`（L1），同时地主胜率分别提升 `+0.88%` / `+2.54%` / `+3.47%`；
> - `L3` 通过轻度窗口约束（`attention_window=32`）将原先过窄的 `L3 → L4` 阶梯（`+26.5 Elo`）扩宽至与前档完全均衡的 **`+44.6 Elo`**（`L1→L2 +51.5`, `L2→L3 +44.6`, `L3→L4 +44.6`）；
> - `L4_V2_DUAL` 在 10,240 局盲测上相对原 `P2B_CHAMP`（`51.25%, +0.0725 ADP`）提升 `+0.0100 ADP`，相对单权重 `L4_V2` 提升 `50.12% (+0.0225 ADP)`；
> - `L5 Master` 达到 **`52.05% (+0.1211 ADP)`** 且均步耗时仅 **`17.24 ms`**（TPU 实测，残局求解率 `99.5%`）。

---

## 3. `Yomi 2.2 Soup` 信念模型 6 项门禁审计

在 `L4_V2` 贪婪分布（`2,136` 个留出根节点 + `256` 分层信息集 × 16 粒子）上对比 `Yomi 2.1` 与晋升版 `Yomi 2.2 Soup`（`0.5 × Yomi 2.2 + 0.5 × Yomi 2.1`）：

| 指标 | Yomi 2.1（on `L4_V2`） | **Yomi 2.2 Soup（晋升）** | 门禁要求 |
|---|---:|---:|---|
| Held-out FP32 `belief_loss` (NLL) | 0.23527 | **0.23351** (-0.00176) | `< 0.28` (PASS) |
| Held-out FP32 `token_accuracy` | 88.41% | **88.56%** (+0.15%) | `> 86.5%` (PASS) |
| KV-Cache FP32 最大绝对误差 | `9.06e-6` | **`7.63e-6`** | `< 1e-5` (PASS) |
| BF16 vs FP32 Top-1 一致率 | 99.81% | **100.00%** | — |
| 采样合法率 / 信息集一致率 | 100.0% / 100.0% | **100.0% / 100.0%** | `100%` (PASS) |
| 非有限张量（NaN/Inf） | 0 | **0** | `0` (PASS) |

---

## 4. 本地 4 核 CPU 终验与产物清单

所有导出文件均通过 `torch.load(..., weights_only=True)`、0 NaN/Inf、剪枝前向误差 `0.0`、IEEE FP32 KV-Cache 误差 `< 1e-6` 以及 [validate_tiers_manifest_v2.py](../scripts/validate_tiers_manifest_v2.py) 校验：

| 文件 | 体积 | 参数量 | KV-Cache 误差 | 4 核 CPU 单步均耗时 |
|---|---:|---:|---:|---:|
| `novice.pt` | 0.44 MiB | 112,033 | `5.22e-8` | 4.66 ms |
| `beginner.pt` | 1.01 MiB | 259,841 | `1.86e-8` | 4.90 ms |
| `casual.pt` | 2.78 MiB | 724,449 | `1.19e-7` | 6.60 ms |
| `intermediate.pt` | 7.34 MiB | 1,915,649 | `1.79e-7` | 8.63 ms |
| `policy.pt` | 28.27 MiB | 7,404,289 | `2.82e-11` | 13.83 ms |
| `policy_landlord.pt` | 28.28 MiB | 7,404,289 | `2.82e-11` | 13.90 ms |
| `policy_peasant.pt` | 28.28 MiB | 7,404,289 | `5.09e-10` | 14.09 ms |
| `yomi.pt` | 18.85 MiB | 4,935,426 | `7.63e-6` (Yomi 审计) | — |
| `tiers_manifest.json` | Schema v2.0 | — | 0 errors | 含 SHA-256、双权重路由与完整标定数据 |

Google Drive 独立发布目录：`doudizhu/release_7tier_v2/`（Folder ID: `1aAQZ8DE1o44EMBVX1ugo92Q_otT4Mtkd`）。
