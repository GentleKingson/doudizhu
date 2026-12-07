# Phase 2B 难度分档发行交付报告（路线 B+）：L1–L3 拟人化轻量蒸馏与统一 6 档斗地主 AI 发行包

- **全流程执行时间盒**：`2026-12-06T10:57:47Z` → `2026-12-06T11:58Z`（全流程约 **60 分钟 / 1.00 小时**，远低于 120 分钟硬上限）
- **CompShare 4×RTX 4090 精确开机计费时长**：**`40.17 分钟`（`2,410 s` / 约 `0.67 小时`）**，`T_BOOT = 2026-12-06T11:10:32Z` → `T_STOP = 2026-12-06T11:50:42Z`（严格守住 `≤ 75 分钟` 计费红线，**净省 `34.83 分钟`**；终态核验 **`State=Stopped`**）
- **核心结论**：基于总冠军教师 **`P2B_EI_CHAMP_SWA3_SOUP`**（SHA-256 `004405f9...`），在不改动 C++ 底层且 100% 保持旧权重比特级等价（`max_abs_diff == 0.0`）的前提下，通过**路线 B+**（小容量架构 + 显式 `DISCARD` 记牌遮罩 + 滑动局部因果注意力窗口 + `Q-Gap` 遗憾值受限软教师 + 高置信/终局前 4 步加权 + 蒸馏期 1-ply 必赢教师纠偏）成功蒸馏出 **`L1 入门 (1.01 MiB)` / `L2 休闲 (2.79 MiB)` / `L3 进阶 (7.34 MiB)`** 三档拟人化纯 CPU 轻量模型，并与已交付的 **`L4–L6`** 只读整合为统一 **6 档发行清单 [`tiers_manifest.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/tiers_manifest.json)**。全项硬验收红线（严格单调天梯、相邻 4,096 局 95% CI 下界均 `> 53.4%`、一手必赢率 `99.69% – 100.00%`、炸弹局率 `33.7% – 42.0%`、`weights_only=True`、0 NaN/Inf、`KVCache` 误差 `< 1e-6`、纯 CPU `4.27 / 5.81 / 7.46 ms/步`）**100% 全绿通过**。

---

## 一、统一 6 档全景总表（`L1 入门` ~ `L6 宗师`）

> 所有对战均在固定种子 `seed=20269999`、镜像配对发牌、纯贪心 `action_temp=0.0`、FP32 `high`（`amp_dtype="none"`）下评测；`L4–L6` 为已交付 [`release_p2b_ei_champ_yomi21/export/`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export) 只读基准引用。

### 1.1 6 档架构、记牌/记忆机制、硬件延迟与 `vs BASE_26411` 天梯定位

| 档位 | 权重 / 引擎 | 架构与 Agent 参数量 | 模型体积 | 记牌器遮罩 / 注意力窗口 | 实测单步延迟 | `vs BASE_26411` WP (±95% CI) | `vs BASE_26411` ADP (±95% CI) | 局数 (镜像对) |
|---|---|---|---:|---|---|---:|---:|---:|
| *(参考)* `RandomLegal` | 合法动作均匀随机 | — | — | 无记忆 | — | `0.49% ± 0.30%` | `-3.4014 ± 0.1378` | `2,048` (`1,024`) |
| **L1 入门** | [`beginner.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/beginner.pt) | `v1.3` `h64/f96/2L/4H` (`259,841` / `0.26M`) | `1.01 MiB` | `below_2`（仅记 `2/小王/大王`）/ 近 `8` 步 | CPU **`4.27 ms`** *(p50 `4.11` / p95 `4.93`)* | **`28.61% ± 1.12%`** *(目标 `22–32%`)* ✅ | `-1.2910 ± 0.0784` | `4,096` (`2,048`) |
| **L2 休闲** | [`casual.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/casual.pt) | `v1.3` `h96/f160/3L/4H` (`724,449` / `0.72M`) | `2.79 MiB` | `below_j`（记 `J~王`）/ 近 `20` 步 | CPU **`5.81 ms`** *(p50 `5.63` / p95 `6.66`)* | **`36.60% ± 1.04%`** *(目标 `34–42%`)* ✅ | `-0.8281 ± 0.0830` | `4,096` (`2,048`) |
| **L3 进阶** | [`intermediate.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/intermediate.pt) | `v1.3` `h128/f256/4L/4H` (`1,915,649` / `1.92M`) | `7.34 MiB` | `none`（完整记牌）/ 全历史 (`0`) | CPU **`7.46 ms`** *(p50 `7.35` / p95 `8.28`)* | **`46.24% ± 0.93%`** *(目标 `43–48%`)* ✅ | `-0.2627 ± 0.0661` | `4,096` (`2,048`) |
| *(标尺)* `BASE_26411` | 外部固定锚点 | `v1.3` `h256/f384/6L/8H` (`7.40M`) | — | 完整记牌 / 全历史 | — | `50.00%` | `0.0000` | — |
| **L4 高手 (T0)** | [`policy.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export/policy.pt) *(只读引用)* | `v1.3` `h256/f384/6L/8H` (`7,404,289` / `7.40M`) | `28.28 MiB` | 完整记牌 / 全历史 | CPU **`14.32 ms`** | **`51.23% ± 0.50%`** ✅ | `+0.0711 ± 0.0435` | `10,240` (`5,120`) |
| **L5 大师 (T1)** | `policy.pt + yomi.pt` (`endgame-exact`, `tot≤24, B=16`) | `7.40M` Policy + `4.94M` Yomi 2.1 | `47.14 MiB` | 完整记牌 + C++ 精确残局求解 | CPU 均摊 **`14.18 ms`** | **`51.42% ± 0.79%`** ✅ | `+0.0698 ± 0.0575` | `4,096` (`2,048`) |
| **L6 宗师 (T3)** | `policy.pt + yomi.pt` (`hybrid`, `rollout-crn + endgame-exact`) | `7.40M` Policy + `4.94M` Yomi 2.1 | `47.14 MiB` | 完整记牌 + 中局 CRN + 残局精确解 | 4090 均摊 **`71.7 ms`** | **`51.39% ± 0.83%`** ✅ | **`+0.1182 ± 0.0630`** | `4,096` (`2,048`) |

### 1.2 相邻档位高置信循环赛与 `vs RandomLegal` 确认（`seed=20269999`）

| 对阵（左 vs 右） | 局数 (镜像对) | Role-Avg WP (±95% CI) | 95% CI 下界 | Role-Avg ADP (±95% CI) | 左方地主 WP | 左方农民 WP | 炸弹局率 | 门槛判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`L1 入门 vs RandomLegal`** | `2,048` (`1,024`) | **`98.34% ± 0.55%`** | **`97.79%`** | `+3.1279 ± 0.1235` | `97.85%` | `98.83%` | `40.48%` | **PASS (`≫ 50%`)** ✅ |
| **`L2 休闲 vs RandomLegal`** | `2,048` (`1,024`) | **`99.02% ± 0.42%`** | **`98.60%`** | `+3.2295 ± 0.1281` | `98.73%` | `99.32%` | `41.36%` | **PASS (`≫ 50%`)** ✅ |
| **`L3 进阶 vs RandomLegal`** | `2,048` (`1,024`) | **`99.02% ± 0.42%`** | **`98.60%`** | `+3.3086 ± 0.1321` | `98.34%` | `99.71%` | `43.85%` | **PASS (`≫ 50%`)** ✅ |
| **`L2 休闲 vs L1 入门`** | `4,096` (`2,048`) | **`58.42% ± 1.12%`** | **`57.30%`** | `+0.4570 ± 0.0705` | `50.54%` | `66.31%` | `29.54%` | **STRICT PASS (`> 50%`)** ✅ |
| **`L3 进阶 vs L2 休闲`** | `4,096` (`2,048`) | **`59.40% ± 1.09%`** | **`58.31%`** | `+0.5669 ± 0.0775` | `49.17%` | `69.63%` | `37.23%` | **STRICT PASS (`> 50%`)** ✅ |
| **`L4 高手 vs L3 进阶`** | `4,096` (`2,048`) | **`54.37% ± 0.91%`** | **`53.46%`** | `+0.3213 ± 0.0717` | `41.94%` | `66.80%` | `41.65%` | **STRICT PASS (`> 50%`)** ✅ |

> **严格单调性完全成立**：`RandomLegal (0.49%) < L1 (28.61%) < L2 (36.60%) < L3 (46.24%) < BASE_26411 (50.00%) < L4 (51.23%) < L5/L6`，且三组相邻档位 4,096 局交锋 95% CI 下界均以 `+3.46%` ~ `+8.31%` 的显著统计优势高于 `50.0%`！

---

## 二、防穿帮拟人质检与数值等价性验收

### 2.1 防穿帮与拟人风格质检总表（`4,096` 局 `vs BASE_26411`，`seed=20269999`）

| 质检维度 | 硬验收门槛 | **L1 入门 (`beginner.pt`)** | **L2 休闲 (`casual.pt`)** | **L3 进阶 (`intermediate.pt`)** | *(对照)* 教师 `P2B_EI_CHAMP` |
|---|---|---:|---:|---:|---:|
| **一手必赢不放水率（非平凡局面，≥2 合法动作）** | **`≥ 99.5%`** | **`99.82%`** (`540/541`) ✅ | **`99.69%`** (`647/649`) ✅ | **`100.00%`** (`815/815`) ✅ | `93.84%` *(1,024g)* / `92.48%` *(4,096g vs L3)* |
| **一手必赢总命中率（含单动作局面）** | `≥ 99.5%` | `99.91%` | `99.87%` | **`100.00%`** | `96.83%` |
| **一手必赢率（`vs RandomLegal` / 2,048 局）** | `≥ 99.5%` | **`100.00%`** (`860/860`) ✅ | **`99.76%`** (`834/836`) ✅ | **`99.88%`** (`815/816`) ✅ | — |
| **炸弹局率（均值炸弹/局）** | **`25% – 50%`** | **`33.74%`** (`0.389/g`) ✅ | **`37.40%`** (`0.433/g`) ✅ | **`41.99%`** (`0.490/g`) ✅ | `42.20%` (`0.495/g`) |
| **地主角色 WP / ADP** | 无崩盘 | `18.90%` (`-1.812`) ✅ | `25.54%` (`-1.390`) ✅ | `34.18%` (`-0.987`) ✅ | `38.36%` (`-0.679`) |
| **农民角色 WP / ADP** | 无崩盘 | `38.33%` (`-0.771`) ✅ | `47.66%` (`-0.267`) ✅ | `58.30%` (`+0.462`) ✅ | `64.10%` (`+0.821`) |
| **本机 CPU 端到端冒烟一手必赢率（8 局）** | `== 100%` | `100.0%` (`6/6`) ✅ | `100.0%` (`3/3`) ✅ | `100.0%` (`3/3`) ✅ | — |

### 2.2 兼容性、裁剪等价性与 `KVCache` 一致性验收（[`stage5_cpu_verify.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/stage5_cpu_verify.json)）

| 验收项 | 门槛 | **L1 (`beginner.pt`)** | **L2 (`casual.pt`)** | **L3 (`intermediate.pt`)** | **旧权重 `L4 policy.pt`** |
|---|---|---|---|---|---|
| `torch.load(..., weights_only=True)` | `true` | **`true`** ✅ | **`true`** ✅ | **`true`** ✅ | **`true`** ✅ |
| NaN / Inf 张量计数 | `== 0` | **`0 / 0`** ✅ | **`0 / 0`** ✅ | **`0 / 0`** ✅ | **`0 / 0`** ✅ |
| 裁剪后 vs 原完整权重 logits 最大误差（16 infosets） | **`== 0.0`** | **`0.0`** ✅ | **`0.0`** ✅ | **`0.0`** ✅ | **`0.0`** *(vs `p2b_ei_champ_swa3_soup.pt`)* ✅ |
| 全序列 vs 步进 `KVCache` 误差（CPU IEEE-754 `highest`） | **`< 1e-5`** | **`1.79e-7`** *(mean `3.09e-9`)* ✅ | **`4.17e-7`** *(mean `4.70e-9`)* ✅ | **`9.54e-7`** *(mean `7.01e-9`)* ✅ | 保持未改路径 ✅ |
| 被遮罩 `DISCARD` 通道任意篡改后 logits 误差 | **`== 0.0`** | **`0.0`** (`below_2`) ✅ | **`0.0`** (`below_j`) ✅ | `N/A` (`none`) | `N/A` (`none`) |
| 单元测试覆盖（`test_difficulty_tiers_route_b_plus.py` + 回归） | 100% PASS | **14/14 PASS**（含 2-iter CPU 蒸馏冒烟与 `cache_only` 预填充等价） ✅ | — | — | **25/25 回归全绿** ✅ |

---

## 三、资产清册与一键按档位加载推理示例

### 3.1 新交付 `L1–L3` 与统一 6 档总清单资产清册

- **本地发行目录**：[`/home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export)
- **Google Drive 归档目录**：`doudizhu/release_p2b_difficulty_tiers/`（Folder ID：**`1TWkezVrMiQ0OvFcBbKaqSQKwnnFzVUAE`**）
  - 子目录 `export/`（Folder ID：**`1TRjn9QbmbUWBDsVi6M1cjcwTZFzWTTiG`**）
  - 子目录 `evals/`（Folder ID：**`1OPnJK1biUJl0kM3nw8nBnoAHGhmMWVZv`**）
- **只读引用 `L4–L6` 目录**：`doudizhu/release_p2b_ei_champ_yomi21/export/`（Folder ID：**`1CR7Vr-SqMQ24qyjCJoMBncW-um0SMtcR`**，不修改、不重复上传）

| 档位 / 资产 | 本地路径 | 体积 | SHA-256 | MD5 | Google Drive File ID |
|---|---|---:|---|---|---|
| **L1 入门** (`beginner.pt`) | [`export/beginner.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/beginner.pt) | `1,059,757 B` (`1.01 MiB`) | `c372cc3c5e431c41df71259ec49f45eafb2695ebba6cb652123e6a993a1e925b` | `8b8e39863bf43e2c13d03c11744dda1a` | **`1ZeWptPI_Jrj2p5wNwswUXk3VPAJXLN92`** |
| **L2 休闲** (`casual.pt`) | [`export/casual.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/casual.pt) | `2,921,522 B` (`2.79 MiB`) | `32e7813a195f744074e2cc24de0d42955175e337434896bc639eb47e0f02f252` | `f1aea66f7ea9f6dfe58f7936d69cd365` | **`1Gn5rTIZ7sio0X2ymIVhUd3Gr_Z9HAvmj`** |
| **L3 进阶** (`intermediate.pt`) | [`export/intermediate.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/intermediate.pt) | `7,691,791 B` (`7.34 MiB`) | `41e87dcb3baf6032bc16e74c744a325be172c0140240edf98c66a2a0241ad407` | `85f2b6df4e15c618f8b27780de5340c4` | **`1thdVj3_IPnIkGm0i-T_-tEAoqufLdCdb`** |
| **统一 6 档总清单** (`tiers_manifest.json`) | [`export/tiers_manifest.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/tiers_manifest.json) | `19,395 B` | `2d804b0d6d53d92c2ec69e678ee15886f767927be3395c8fb86be5b7a5cfeb73` | `8bc1b936e2156f6c020af94f5ea37ae7` | **`1onqvS4gw2nAtLimov2hfyZZZPymwZou6`** |
| **L4–L6 策略** (`policy.pt`, 只读引用) | [`release_p2b_yomi21/export/policy.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export/policy.pt) | `29,653,643 B` (`28.28 MiB`) | `a69d6b1af6c0ff4db87403317b02d6513e701823ea38c41033492b3b24119713` | `eb1d59fa8c9d87c2a9a850c265a64bf3` | `1sCck2Uk_tajf7oS9E5j9GcgTyynzOBna` |
| **L5–L6 信念** (`yomi.pt`, 只读引用) | [`release_p2b_yomi21/export/yomi.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export/yomi.pt) | `19,771,608 B` (`18.86 MiB`) | `99bc90e7bf928772f0a3a6cfcc2dabb663e3d0e1937a28b41b76c2fd9863bb43` | `f25dad4f093087fa8b3c12444f47dbfa` | `1m_rRJR1uSc8_2Sg9QmkoZP7JGKJQEXlw` |

> 其余配套归档（位于 `release_p2b_difficulty_tiers/`）：`stage3_selection.json`（`13qsp6mM5SUeaUtZNku0_0NV2DSeT_2BI`）、`stage5_cpu_verify.json`（`18g2_ceHSdfq-u-Wu-iVtUSM6cWu8GQZR`）、`l1_metrics.csv.gz`（`17w8CEa1shs2ir3bg381UXoVUzEnjYnk2`）、`l2_metrics.csv.gz`（`1D_Sh6q0V_QL2a4XjGYqEySwJK6rPx7Hg`）、`l3_metrics.csv.gz`（`1Syve8ZtLJgR3PwCJVka3fMnxCtB2q7am`）、`l3_retune_omw_metrics.csv.gz`（`1HoYTmU40W3RU_pBRtxMilWu5xy4S-Zcl`），以及 `evals/` 目录下的全部 10 份终版标定与循环赛 JSON。

### 3.2 一键按档位加载推理 Python 示例（统一读取 `tiers_manifest.json`）

```python
import json
from pathlib import Path
import torch
import nanopokerlib as npl
from kagami.connectors.marvel import MarvelModel
from kagami.search.pending_policy import PendingPolicyQueryService
from scripts.eval_kagami_vs_marvel import SingleProcessKagamiSearcher

MANIFEST_PATH = Path(
    "/home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/export/tiers_manifest.json"
)


def load_doudizhu_ai(tier_id: str, device: str | None = None):
    """Load any DouDiZhu difficulty tier in {'L1', 'L2', 'L3', 'L4', 'L5', 'L6'}."""
    torch.set_float32_matmul_precision("high")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    spec = manifest["tiers"][tier_id.upper()]
    game = npl.doudizhu
    target_device = device or spec["inference"]["device_recommended"]

    if spec["mode"] == "pure_policy":
        # L1 / L2 / L3 / L4: pure neural policy (auto-restores attention_window & discard_channel_mask_mode)
        policy_model = MarvelModel(checkpoint=spec["artifact"]["local_path"], device=target_device)
        query_svc = PendingPolicyQueryService(game=game, policy_model=policy_model)

        def choose_action_str(infoset_str: str, pending_action: str = "") -> str:
            pending_eval, _ = query_svc.evaluate_pending_policies_batch(
                infoset_strs=[infoset_str], pending_actions=[pending_action]
            )[0]
            return pending_eval.action_strs[int(pending_eval.logits.argmax().item())]

        return choose_action_str

    # L5 (T1 endgame-exact on CPU) & L6 (T3 hybrid search on GPU)
    inf_cfg = dict(spec["inference"])
    inf_cfg.pop("device_recommended", None)
    searcher = SingleProcessKagamiSearcher(
        game=game,
        policy_checkpoint=spec["artifacts"]["policy"]["local_path"],
        belief_checkpoint=spec["artifacts"]["belief"]["local_path"],
        device=torch.device(target_device),
        seed=20261206,
        **inf_cfg,
    )
    return searcher.choose_action_str


# 示例调用：
# ai_l1 = load_doudizhu_ai("L1", device="cpu")   # 入门：1.01 MiB, ~4.3 ms/步, ~28.6% vs BASE
# ai_l2 = load_doudizhu_ai("L2", device="cpu")   # 休闲：2.79 MiB, ~5.8 ms/步, ~36.6% vs BASE
# ai_l3 = load_doudizhu_ai("L3", device="cpu")   # 进阶：7.34 MiB, ~7.5 ms/步, ~46.2% vs BASE
# ai_l4 = load_doudizhu_ai("L4", device="cpu")   # 高手：28.3 MiB, ~14.3 ms/步, ~51.2% vs BASE
# ai_l5 = load_doudizhu_ai("L5", device="cpu")   # 大师：CPU 残局精确求解, ~14.2 ms/步均摊
# ai_l6 = load_doudizhu_ai("L6", device="cuda:0")# 宗师：GPU 中残局混合搜索, ADP +0.1182
```

---

## 四、训练轨迹、初筛与 `L3` 精准纠偏复盘

1. **Stage 2 4×RTX 4090 三档在线蒸馏（仅耗时 `22.3 分钟`）**：
   - **L1 入门**（`iter 1→100`，`h64/f96/2L/4H`，`W=8, below_2`，`T=1.8, β=1.2`，`~5.0 分钟`）：初筛 4 个点中 `ckpt_50` 以 `29.49%`（4,096g 确认 `28.61% ± 1.12%`）与 `OMW 100%`（4,096g `99.82%`）一次精准命中；
   - **L2 休闲**（`iter 1→140`，`h96/f160/3L/4H`，`W=20, below_j`，`T=1.35, β=2.2`，`~7.3 分钟`）：初筛 4 个点中 `ckpt_70` 以 `38.18%`（4,096g 确认 `36.60% ± 1.04%`）与 `OMW 100%`（4,096g `99.69%`）精准命中目标中心；
   - **L3 进阶**（`iter 1→180`，`h128/f256/4L/4H`，`W=0, none`，`T=1.10, β=4.0`，`~9.8 分钟`）：初筛 `ckpt_90` 虽落入 `44.14% / 99.53%`，但在 4,096 局严检中 `OneMoveWin` 略跌至 `99.36% (781/786)`，且后期 `ckpt_135/180` 回落至 `95.33% / 94.98%`。
2. **关键根因发现与 2.5 分钟精准纠偏**：
   - 诊断发现教师 `P2B_EI_CHAMP_SWA3_SOUP` 自身在 1,024 局测试中的非平凡一手必赢率为 `93.84% (198/211)`（典型样本为剩余 2 张牌且持火箭 `BR` 时对 `['BR', 'PASS']` 选 `PASS`），因此学生后期越贴近 `π_teacher` 越会继承该残余习惯。
   - 在 [`marvel/distill.py`](file:///home/ubuntu/doudizhu/marvel/distill.py) 中新增默认关闭的蒸馏期目标纠偏开关 `--correct-teacher-one-move-win`（基于 `vocab_commit_cards` 精确 1-ply 终局校验，与环境终结真值 499/499 零误差；**推理期完全零规则、纯神经网络前向**），从 `L3 ckpt_90` 续训仅 45 步（`~2.5 分钟`，`endgame_finish_boost=6.0, high_conf_weight=3.0`），产出 `ckpt_105 / 120 / 135` 在 4,096 局下 `OneMoveWin` 全部跃升至 **`100.00%`（`821/821`、`815/815`、`829/829`）**，最终锁定 `ckpt_120`（`46.24% ± 0.93%` WP、`100.00%` 一手必赢、相邻交锋 `L3 vs L2 = 59.40%`、`L4 vs L3 = 54.37%`）。

---

## 五、CompShare 4×RTX 4090 开关机计费审计与终态核验

- **开机指令时间 (`T_BOOT`)**：`2026-12-06T11:10:32Z`（epoch `1796555432`）
- **实例就绪时间 (`T_BOOT_READY`)**：`2026-12-06T11:12:19Z`（开机就绪 `107 s`）
- **关机请求时间 (`T_STOP_REQ`)**：`2026-12-06T11:50:31Z`
- **确认停机时间 (`T_STOP`)**：`2026-12-06T11:50:42Z`（epoch `1796557842`）
- **实际 GPU 计费总时长**：**`40.17 分钟`（`2,410 秒`）** — 相对 `75.0 分钟` 硬上限**净省 `34.83 分钟`（节省 46.4% 预算）**
- **远端清场核验**：临时训练目录 `/workspace/doudizhu/runs/p2b_difficulty_tiers` 已清理，0 活跃 GPU 进程；`/workspace/doudizhu/shared_ckpts/` 与 `/workspace/doudizhu/data/search_teacher_p2b_hyb/` 完整保留；本机回传 7/7 核心文件 `sha256sum -c` 100% `OK`。
- **终态 `compshare-ctl status` 实测证据**（[`compshare_final_status.txt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_difficulty_tiers/compshare_final_status.txt)）：
  ```text
  [Status] UHostId=uhost-1yj0ybzatxsn Name=host State=Stopped Region=cn-wlcb Zone=cn-wlcb-01 Spec=4x4090/64vCPU/256GiB ChargeType=Postpay
  ```
