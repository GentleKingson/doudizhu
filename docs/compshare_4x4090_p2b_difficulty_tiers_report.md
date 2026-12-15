# Phase 2B 难度分档交付报告（6 档初版 `L1–L6`）

> **版本说明**：本文档记录首版 6 档（`L1–L6`）轻量蒸馏与发行包；后续已升级为 7 档（新增 `L0 萌新`、引擎层 1-ply 必赢兜底、安全窗口采样、`L5` 升级 `T2` 及 AI 牌风/配桌规则），最新版本见 [difficulty_tiers_p0_p2_report.md](difficulty_tiers_p0_p2_report.md)。本文保留作为 `L1–L3` 权重蒸馏与 `L3` 一手必赢纠偏记录。

- **日期与硬件**：2026-12-06，4×RTX 4090
- **教师模型**：`P2B_EI_CHAMP_SWA3_SOUP`（SHA-256 `004405f9...`）
- **Google Drive 归档**：`doudizhu/release_p2b_difficulty_tiers/`（Folder ID `1TWkezVrMiQ0OvFcBbKaqSQKwnnFzVUAE`；`export/` `1TRjn9QbmbUWBDsVi6M1cjcwTZFzWTTiG`；`evals/` `1OPnJK1biUJl0kM3nw8nBnoAHGhmMWVZv`）

## 1. 6 档架构与天梯评测（`seed=20269999`，纯贪心 FP32 `high`）

`L1–L3` 采用路线 B+（小容量架构 + `DISCARD` 记牌遮罩 + 滑动局部注意力窗口 + `Q-Gap` 软教师 + 蒸馏期 1-ply 必赢纠偏），不改动 C++ 底层且与旧权重前向误差 `0.0`；`L4–L6` 只读复用 `release_p2b_ei_champ_yomi21/export/`。

| 档位 | 权重 / 引擎 | 架构与 Agent 参数量 | 体积 | 记牌遮罩 / 注意力窗口 | 延迟 | vs `BASE_26411` WP (±95% CI) | vs `BASE_26411` ADP | 局数 |
|---|---|---|---:|---|---|---:|---:|---:|
| *(参考)* `RandomLegal` | 合法动作随机 | — | — | 无 | — | `0.49% ± 0.30%` | `-3.4014` | 2,048 |
| **L1 入门** | `beginner.pt` | `v1.3 h64/f96/2L/4H` (`0.26M`) | `1.01 MiB` | `below_2`（仅记 `2/小王/大王`）/ 近 `8` 步 | CPU `4.27 ms` | `28.61% ± 1.12%` *(目标 22–32%)* | `-1.2910` | 4,096 |
| **L2 休闲** | `casual.pt` | `v1.3 h96/f160/3L/4H` (`0.72M`) | `2.79 MiB` | `below_j`（记 `J~王`）/ 近 `20` 步 | CPU `5.81 ms` | `36.60% ± 1.04%` *(目标 34–42%)* | `-0.8281` | 4,096 |
| **L3 进阶** | `intermediate.pt` | `v1.3 h128/f256/4L/4H` (`1.92M`) | `7.34 MiB` | `none` / 全历史 (`0`) | CPU `7.46 ms` | `46.24% ± 0.93%` *(目标 43–48%)* | `-0.2627` | 4,096 |
| *(锚点)* `BASE_26411` | 外部固定锚点 | `v1.3 h128/f256/4L/4H` (`1.92M` Agent / `7.37M` total) | — | 完整 | — | `50.00%` | `0.0000` | — |
| **L4 高手 (T0)** | `policy.pt` | `v1.3 h256/f384/6L/8H` (`7.40M`) | `28.28 MiB` | 完整 | CPU `14.32 ms` | `51.23% ± 0.50%` | `+0.0711` | 10,240 |
| **L5 大师 (T1)** | `policy.pt + yomi.pt` (`endgame-exact`, `tot≤24, B=16`) | `7.40M + 4.94M` | `47.14 MiB` | 完整 + C++ 精确残局 | CPU `14.18 ms` | `51.42% ± 0.79%` | `+0.0698` | 4,096 |
| **L6 宗师 (T3)** | `policy.pt + yomi.pt` (`hybrid`) | `7.40M + 4.94M` | `47.14 MiB` | 完整 + 中局 CRN + 残局精确解 | 4090 `71.7 ms` | `51.39% ± 0.83%` | `+0.1182` | 4,096 |

### 相邻循环赛与 `vs RandomLegal`（`seed=20269999`）

| 对阵 | 局数 | Role-Avg WP (±95% CI, LB) | Role-Avg ADP | 左方地主 / 农民 WP | 炸弹局率 |
|---|---:|---:|---:|---|---:|
| `L1 / L2 / L3 vs RandomLegal` | 2,048 | `98.34%` / `99.02%` / `99.02%` | `+3.13` / `+3.23` / `+3.31` | — | `40.5% / 41.4% / 43.9%` |
| `L2 vs L1` | 4,096 | **`58.42% ± 1.12%`** (`57.30%`) | `+0.4570` | `50.54% / 66.31%` | `29.54%` |
| `L3 vs L2` | 4,096 | **`59.40% ± 1.09%`** (`58.31%`) | `+0.5669` | `49.17% / 69.63%` | `37.23%` |
| `L4 vs L3` | 4,096 | **`54.37% ± 0.91%`** (`53.46%`) | `+0.3213` | `41.94% / 66.80%` | `41.65%` |

## 2. 拟人质检与数值校验

### 2.1 防穿帮与风格质检（4,096 局 vs `BASE_26411`）

| 指标 | 门槛 | L1 (`beginner.pt`) | L2 (`casual.pt`) | L3 (`intermediate.pt`) | 对照：教师 `P2B_EI_CHAMP` |
|---|---|---:|---:|---:|---:|
| 一手必赢率（非平凡，≥2 合法动作） | `≥ 99.5%` | `99.82%` (`540/541`) | `99.69%` (`647/649`) | **`100.00%`** (`815/815`) | `93.84%` *(1,024g)* / `92.48%` *(4,096g)* |
| 炸弹局率（均/局） | `25%–50%` | `33.74%` (`0.389`) | `37.40%` (`0.433`) | `41.99%` (`0.490`) | `42.20%` (`0.495`) |
| 地主 / 农民 WP | 无崩盘 | `18.90% / 38.33%` | `25.54% / 47.66%` | `34.18% / 58.30%` | `38.36% / 64.10%` |

### 2.2 CPU 数值等价与兼容性校验（`stage5_cpu_verify.json`, `18g2_ceHSdfq-u-Wu-iVtUSM6cWu8GQZR`）

- `L1–L4` 全部满足 `weights_only=True`、`0` NaN/Inf、裁剪前后 logits 误差 `0.0`（16 infosets）。
- 全序列 vs 步进 `KVCache` 最大误差（CPU IEEE-754 `highest`）：`L1 1.79e-7`、`L2 4.17e-7`、`L3 9.54e-7`（均 `< 1e-5`）。
- 篡改被遮罩 `DISCARD` 通道后的 logits 误差：`L1 (below_2) = 0.0`、`L2 (below_j) = 0.0`。
- 单测：`test_difficulty_tiers_route_b_plus.py` 14/14 + 既有回归 25/25 通过。

## 3. `L3` 一手必赢纠偏复盘

4×4090 在线蒸馏三档共耗时 `22.3 min`（`L1 ckpt_50`, `L2 ckpt_70` 均一次命中目标）。初版 `L3` 在 4,096 局严检中 `OneMoveWin` 降至 `99.36%`（后期 `ckpt_135/180` 跌至 `95.33%/94.98%`）。

**根因**：教师 `P2B_EI_CHAMP_SWA3_SOUP` 自身非平凡一手必赢率仅 `93.84%`（典型场景：剩 2 张持火箭 `BR` 时对 `['BR', 'PASS']` 选 `PASS`），学生越拟合教师越继承该习惯。

**修复**：在 [marvel/distill.py](../marvel/distill.py) 增加默认关闭的 `--correct-teacher-one-move-win`（基于 `vocab_commit_cards` 精确 1-ply 终局校验，与环境终结真值 499/499 零误差），从 `L3 ckpt_90` 续训 45 步（`~2.5 min`, `endgame_finish_boost=6.0, high_conf_weight=3.0`），`ckpt_105/120/135` 的 OMW 全部达到 `100.00%`（最终锁定 `ckpt_120`：`46.24% ± 0.93%`, `815/815`）。

> 注：后续在 P0–P2 升级中进一步于推理引擎层加入共享 1-ply 必赢硬兜底，使 `L4` 也从 `92.48%` 提升至 `100.00%`。

## 4. 资产清册（Drive）

| 资产 | 体积 | SHA-256（前 16 位） | Drive File ID |
|---|---:|---|---|
| `export/beginner.pt` (L1) | `1.01 MiB` | `c372cc3c5e431c41` | `1ZeWptPI_Jrj2p5wNwswUXk3VPAJXLN92` |
| `export/casual.pt` (L2) | `2.79 MiB` | `32e7813a195f7440` | `1Gn5rTIZ7sio0X2ymIVhUd3Gr_Z9HAvmj` |
| `export/intermediate.pt` (L3) | `7.34 MiB` | `41e87dcb3baf6032` | `1thdVj3_IPnIkGm0i-T_-tEAoqufLdCdb` |
| `export/tiers_manifest.json` (v1) | `19.4 KiB` | `2d804b0d6d53d92c` | `1onqvS4gw2nAtLimov2hfyZZZPymwZou6` |
| `export/policy.pt` (L4–L6, 只读复用) | `28.28 MiB` | `a69d6b1af6c0ff4d` | `1sCck2Uk_tajf7oS9E5j9GcgTyynzOBna` |
| `export/yomi.pt` (L5–L6, 只读复用) | `18.86 MiB` | `99bc90e7bf928772` | `1m_rRJR1uSc8_2Sg9QmkoZP7JGKJQEXlw` |
