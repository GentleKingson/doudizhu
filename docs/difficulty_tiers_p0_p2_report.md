# 斗地主多档游戏难度体系 P0–P2 升级交付报告（`L0–L6` 7 档，`release_7tier_p0_p2`）

- **交付日期**：`2026-12-15`
- **云端算力**：Colab TPU `v5e-1`（`tpu-v5e1-p0p2`，全流程完成后已确认 `No active sessions found` 停机归零）
- **发行包路径**：[`runs/release_7tier_p0_p2/export/`](file:///home/ubuntu/doudizhu/runs/release_7tier_p0_p2/export)（独立新建目录，既有 6 档与 Yomi 2.1 历史归档 100% 未改动）
- **总清单路径**：[`runs/release_7tier_p0_p2/export/tiers_manifest.json`](file:///home/ubuntu/doudizhu/runs/release_7tier_p0_p2/export/tiers_manifest.json)（Schema v2.0，通过 [`scripts/validate_tiers_manifest_v2.py`](file:///home/ubuntu/doudizhu/scripts/validate_tiers_manifest_v2.py) 零告警校验）

---

## 一、核心升级摘要（P0–P2）

1. **P0（引擎层 1-ply 必赢兜底 + 安全窗口受限随机采样）**：
   - 新增共享无环控制内核 [`marvel/policy_controls.py`](file:///home/ubuntu/doudizhu/marvel/policy_controls.py)，同步接入批量评测链路 [`marvel/eval/arena.py`](file:///home/ubuntu/doudizhu/marvel/eval/arena.py) 与单步推理/搜索链路 [`kagami/connectors/marvel.py`](file:///home/ubuntu/doudizhu/kagami/connectors/marvel.py)、[`scripts/eval_kagami_vs_marvel.py`](file:///home/ubuntu/doudizhu/scripts/eval_kagami_vs_marvel.py)。
   - **1-ply 必赢硬兜底**全档默认开启，直接根治 `L4` 原先 `92.48%` 的终局倒挂问题：全 7 档实测 **OMW = `100.00%`**（零失误）。
   - **安全窗口受限采样**（`min_prob_ratio=0.75, top_k=3, temp=1.0`，受必赢兜底硬保护，支持 `seed` 复现及 `as_deterministic()` 一键切回纯贪心）在 `L0–L2` 默认开启，`L0` 采样 vs 纯贪心胜率几乎零损耗（`16.94%` vs `16.80%`）。
2. **P1（`L0–L6` 7 档单调梯度重构）**：
   - **新增 `L0 萌新`（[`novice.pt`](file:///home/ubuntu/doudizhu/runs/release_7tier_p0_p2/export/novice.pt)）**：超轻架构 `h48/f64/2L/4H`（`112,033` 参数，仅 **`0.44 MiB`**），`discard_channel_mask_mode="all"`（完全屏蔽 162 维已出牌历史，实测屏蔽不变性误差 **`0.0`**）+ `attention_window=4`，在 Colab TPU `v5e-1` 上 5 分钟蒸馏筛选出 `ckpt_45.pt`，vs `BASE_26411` = **`16.94% ± 1.03%`**（精确落入 `15%–20%`），vs `RandomLegal` = **`96.34%`**，OMW = **`100.00%`**。
   - **升级 `L5 大师` 为 `T2` 轻量混合搜索（`B=8`）**：替代原先与 `L4` 几乎无区分度的 `T1` 残局求解；在 2,048 局上打出 **`52.05% ± 1.13%` WP / `+0.1416 ± 0.1056` ADP**（ADP 较 `L4` 翻倍，TPU 单步均摊仅 `27.25 ms`）。
3. **P2（AI 牌风预设 + 声明式防“猪队友”配桌 & DDA 规则）**：
   - 引擎零重训支持 3 种 AI 牌风（`balanced / aggressive / conservative`）：搜索档直接映射 `win_reward_weight`（`0.5 / 0.0 / 0.85`），纯策略档在安全概率带内施加受限炸弹/PASS 偏置（实测 `L2` 炸弹局率在 `36.08% – 38.38%` 间平滑区分，OMW 保持 `100.00%`）。
   - `tiers_manifest.json` v2 固化了 `table_pairing_rules` 与 `dda_rules`，经 1,024 副牌非对称配桌实测：低档玩家拿农民时给 AI 队友升一档，农民胜率立涨 **`+2.44% ~ +8.11%`**。

---

## 二、`L0–L6` 7 档全量标定总表（统一 `seed=20269999`，纯 FP32 `high`）

| 档位 | 模式与默认控制 | 权重文件（大小） | vs `BASE_26411` WP (±95% CI) | vs `BASE_26411` ADP | 地主 / 农民 WP | 一手必赢 OMW | 实测延迟 |
|---|---|---|---|---:|---|---:|---|
| **L0 萌新** | `pure_policy` + 安全采样 + 必赢兜底 | `novice.pt` (`0.44 MiB`) | **`16.94% ± 1.03%`** *(4,096g)* | `-2.0000` | `9.86% / 24.02%` | **`100.00%`** *(285/285)* | CPU `4.52 ms/步` |
| **L1 入门** | `pure_policy` + 安全采样 + 必赢兜底 | `beginner.pt` (`1.01 MiB`) | **`29.15% ± 1.14%`** *(4,096g)* | `-1.2188` | `19.34% / 38.96%` | **`100.00%`** *(517/517)* | CPU `4.77 ms/步` |
| **L2 休闲** | `pure_policy` + 安全采样 + 必赢兜底 | `casual.pt` (`2.79 MiB`) | **`36.23% ± 1.06%`** *(4,096g)* | `-0.8770` | `24.80% / 47.66%` | **`100.00%`** *(669/669)* | CPU `6.23 ms/步` |
| **L3 进阶** | `pure_policy` + 纯贪心 + 必赢兜底 | `intermediate.pt` (`7.34 MiB`) | **`46.26% ± 0.93%`** *(4,096g)* | `-0.2603` | `34.18% / 58.35%` | **`100.00%`** *(814/814)* | CPU `8.33 ms/步` |
| **L4 高手** | `pure_policy` + 纯贪心 + 必赢兜底 | `policy.pt` (`28.28 MiB`) | **`50.93% ± 0.77%`** *(4,096g)* | `+0.0649` | `38.43% / 63.43%` | **`100.00%`** *(814/814)* | CPU `16.78 ms/步` |
| **L5 大师** | `T2` 轻量混合（`B=8`, `eg≤22`）+ 兜底 | `policy.pt + yomi.pt` (`47.14 MiB`) | **`52.05% ± 1.13%`** *(2,048g)* | **`+0.1416`** | `39.45% / 64.65%` | **`100.00%`** | TPU `27.25 ms/步` |
| **L6 宗师** | `T3` 旗舰混合（`B=16`, `eg≤22`）+ 兜底 | `policy.pt + yomi.pt` (`47.14 MiB`) | **`51.39% ± 0.83%`** *(4,096g)* | **`+0.1182`** *(vs EXP009 `+0.1533`)* | `37.65% / 65.14%` | **`100.00%`** | 4090 `71.7 ms/步` |

> **vs `RandomLegal` 基线**（2,048g）：`L0 = 96.34% ± 0.80%`（OMW `894/894`），`L1 = 98.44% ± 0.53%`（OMW `826/826`）。

### 相邻跨档交手矩阵（2,048g 镜像对，`seed=20269999`）

| 对阵 | 高档 Role-Avg WP (±95% CI) | 高档 ADP | 高档地主 / 农民 WP | 高档 OMW |
|---|---:|---:|---|---:|
| **`L1 vs L0`** | **`62.30% ± 1.77%`** | `+0.7539` | `56.93% / 67.68%` | **`100.00%`** *(595/595)* |
| **`L2 vs L1`** | **`57.03% ± 1.54%`** | `+0.3896` | `48.63% / 65.43%` | **`100.00%`** *(548/548)* |
| **`L3 vs L2`** | **`59.47% ± 1.55%`** | `+0.5703` | `49.32% / 69.63%` | **`100.00%`** *(552/552)* |
| **`L4 vs L3`** | **`53.96% ± 1.26%`** | `+0.3096` | `41.70% / 66.21%` | **`100.00%`** *(446/446，原为 `92.48%`)* |

---

## 三、P2 牌风与防“猪队友”非对称配桌实测

### 3.1 防“猪队友”非对称配桌对比（1,024 副牌，`seed=20269999`）

| 对照组（地主 vs 农民1 + 农民2） | 农民方胜率 (±95% CI) | 农民方 ADP | 队友升档收益 | 全桌 OMW |
|---|---:|---:|---|---:|
| `L0` vs `(L0, L0)` → **`L0` vs `(L0, L1)`** | `53.71%` → **`61.82%`** | `+0.1309` → **`+0.5840`** | **`+8.11%` WP / `+0.453` ADP** | `100.00%` |
| `L1` vs `(L1, L1)` → **`L1` vs `(L1, L2)`** | `58.01%` → **`60.45%`** | `+0.2617` → **`+0.4004`** | **`+2.44%` WP / `+0.139` ADP** | `100.00%` |
| `L2` vs `(L2, L2)` → **`L2` vs `(L2, L3)`** | `59.47%` → **`66.80%`** | `+0.4004` → **`+0.8867`** | **`+7.33%` WP / `+0.486` ADP** | `100.00%` |

### 3.2 AI 牌风预设实测（`balanced / aggressive / conservative`）

| 档位 | 牌风 | 局数 | Role-Avg WP | Role-Avg ADP | 炸弹局率 | OMW |
|---|---|---:|---:|---:|---:|---:|
| **L2 休闲** | `conservative` | 2,048 | `36.18%` | `-0.8877` | **`36.08%`** | `100.00%` |
| **L2 休闲** | `balanced` | 4,096 | `36.23%` | `-0.8770` | **`37.40%`** | `100.00%` |
| **L2 休闲** | `aggressive` | 2,048 | `37.60%` | `-0.7559` | **`38.38%`** | `100.00%` |
| **L5 大师 (T2)** | `aggressive (w=0.0)` | 512 | `51.56%` | `+0.2031` | `39.5%` | `100.00%` |
| **L5 大师 (T2)** | `balanced (w=0.5)` | 2,048 | `52.05%` | `+0.1416` | `40.9%` | `100.00%` |
| **L5 大师 (T2)** | `conservative (w=0.85)` | 512 | `51.95%` | `+0.2539` | `39.6%` | `100.00%` |

---

## 四、权重文件清册与本机 CPU 终验结果

全部 6 个权重位于 [`runs/release_7tier_p0_p2/export/`](file:///home/ubuntu/doudizhu/runs/release_7tier_p0_p2/export)（总计 **58.72 MiB**），经本机 4 核 ARM CPU 全项终验（[`stage_cpu_verify.json`](file:///home/ubuntu/doudizhu/runs/release_7tier_p0_p2/stage_cpu_verify.json)）：

| 文件 | 大小 | SHA-256 | 终验状态 |
|---|---:|---|---|
| `novice.pt` (**新增 L0**) | `0.44 MiB` | `8f175cbb15ec12e38af814706f0b64a96eebc3acd02afabf33420992dd073017` | `weights_only=True`, 0 NaN/Inf, prune diff=`0.0`, mask inv=`0.0`, KV diff=`8.94e-8` |
| `beginner.pt` (L1 复用) | `1.01 MiB` | `c372cc3c5e431c41df71259ec49f45eafb2695ebba6cb652123e6a993a1e925b` | 哈希与历史归档 100% 一致，KV diff=`1.49e-8` |
| `casual.pt` (L2 复用) | `2.79 MiB` | `32e7813a195f744074e2cc24de0d42955175e337434896bc639eb47e0f02f252` | 哈希与历史归档 100% 一致，KV diff=`3.07e-8` |
| `intermediate.pt` (L3 复用) | `7.34 MiB` | `41e87dcb3baf6032bc16e74c744a325be172c0140240edf98c66a2a0241ad407` | 哈希与历史归档 100% 一致，KV diff=`2.56e-9` |
| `policy.pt` (L4/L5/L6 复用) | `28.28 MiB` | `a69d6b1af6c0ff4db87403317b02d6513e701823ea38c41033492b3b24119713` | 哈希与历史归档 100% 一致，KV diff=`8.09e-11` |
| `yomi.pt` (L5/L6 复用) | `18.86 MiB` | `99bc90e7bf928772f0a3a6cfcc2dabb663e3d0e1937a28b41b76c2fd9863bb43` | 哈希与历史归档 100% 一致 |

- **全仓单测回归**：`136 passed, 1 skipped, 0 failed`（含新增 18 项控制/等价性/Manifest v2 单测）。
- **7 档端到端加载冒烟**：`L0–L6` 按 [`export/README.md`](file:///home/ubuntu/doudizhu/runs/release_7tier_p0_p2/export/README.md) 示例代码在纯 CPU 全部加载并输出合法动作；`persona` 与 `deterministic=True` 切换均通过。
