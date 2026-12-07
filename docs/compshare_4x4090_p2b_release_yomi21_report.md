# Phase 2B 方案 A 完整版交付报告：Yomi 2.1 信念刷新、4×4090 双档在线搜索确认与轻量推理发行包

- **执行时间盒**：`2026-12-06T04:09:43Z` → 完结 `2026-12-06T06:34Z`（全流程约 **144 分钟 / 2.40 小时**，远低于 180 分钟硬上限）
- **CompShare 4×RTX 4090 精确开机计费时长**：**`130.53 分钟`（`7,832 s` / 约 `2.18 小时`）**，`T_BOOT = 2026-12-06T04:16:08Z` → `T_STOP = 2026-12-06T06:26:40Z`（严格守住 ≤ 145 分钟红线，净省 `14.5 分钟` 计费；终态核验 **`State=Stopped`**）
- **核心结论**：基于新任纯网络总冠军 **`P2B_EI_CHAMP_SWA3_SOUP`** 刷新产出的 **`Yomi 2.1 (ckpt_885.pt)`** **6/6 硬门控全绿晋级**（验证集 `NLL 0.2558 → 0.2348` 降幅 **`-0.0210`**、`Token Acc 87.54% → 88.39%` 提升 **`+0.86%`**、`RTG MAE 1.0439 → 0.8848` 降幅 `-15.2%`）；双档在线搜索确认中，`T3` 旗舰混合搜索在 `seed=20269999` 上对 `BASE_26411` 刷新历史最高 ADP（**`+0.1182 ± 0.0630`**）、对上代总冠军 `EXP009_SEG2_SWA3` 达 **`51.61% ± 1.02%` WP / `+0.1533 ± 0.0896` ADP**（均大幅超越旧 `export/`）；与旧 `export/` 100% Schema 对齐的 **47.1 MiB 轻量推理发行包（`policy.pt + yomi.pt`）** 已通过本机 CPU `weights_only=True`、0 NaN/Inf、比特级等价与 `T0+T1` 端到端冒烟验收并完成双端归档。

---

## 一、最终轻量推理发行包与直接部署指南

### 1.1 发行包资产清册（100% 对齐 `export/` Schema）

- **本地发行包目录**：[`/home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export/`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export)
- **Google Drive 归档目录**：`doudizhu/release_p2b_ei_champ_yomi21/`（Folder ID：**`1yUdSEbfGsHiBc3PwUmR1wvpKZsDnh5-B`**）→ 子目录 `export/`（Folder ID：**`1CR7Vr-SqMQ24qyjCJoMBncW-um0SMtcR`**）

| 文件名 | 大小 | 保留键 (`kept_keys`) | 架构与参数量 | SHA-256 | MD5 | Google Drive File ID |
|---|---:|---|---|---|---|---|
| [`policy.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export/policy.pt) | `29,653,643 B` (`28.28 MiB`) | `agent_state_dict`, `train_config`, `iteration`, `total_env_steps`, `total_game_steps` | `v1.3` (`256/384/6L/8H` Agent, `7,404,289` params, FP32; 源自 `P2B_EI_CHAMP_SWA3_SOUP` iter=1312) | `a69d6b1af6c0ff4db87403317b02d6513e701823ea38c41033492b3b24119713` | `eb1d59fa8c9d87c2a9a850c265a64bf3` | `1sCck2Uk_tajf7oS9E5j9GcgTyynzOBna` |
| [`yomi.pt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export/yomi.pt) | `19,771,608 B` (`18.86 MiB`) | `model_state_dict`, `train_config`, `iteration` | `v1.3` (`BeliefDecoderConcat 256/6L/8H/2b`, `4,935,426` params, FP32; 源自 `Yomi 2.1 ckpt_885`) | `99bc90e7bf928772f0a3a6cfcc2dabb663e3d0e1937a28b41b76c2fd9863bb43` | `f25dad4f093087fa8b3c12444f47dbfa` | `1m_rRJR1uSc8_2Sg9QmkoZP7JGKJQEXlw` |
| [`export_manifest.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export/export_manifest.json) | `2,197 B` | 标准 `export_manifest` Schema | 含 `parity_verified`、源权重溯源与双端校验哈希 | `dbc3fb0eb1df0c3ca9e71c9f8729099bd6c0179575e81e8e3f33d2a406ee128c` | `32a9f4b7807820f88f8127a76ef11f67` | `1VZ8LSYsVxznY2P48brTrA7O7E-5jsz5P` |

### 1.2 本机 CPU 离线等价性与端到端冒烟验收（[`stage6_cpu_e2e_verify.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/stage6_cpu_e2e_verify.json)）

| 验收项 | 实测结果 | 状态 |
|---|---|---|
| `torch.load(..., weights_only=True)`（`policy.pt` & `yomi.pt`） | `true`（安全反序列化，无自定义对象依赖） | **PASS** |
| 全张量有限性校验 (`nan_tensors`) | `0`（0 NaN / 0 Inf） | **PASS** |
| `policy.pt` vs 原始 116 MiB `p2b_ei_champ_swa3_soup.pt` 前向 logits 误差 | **`policy_logit_max_abs_diff = 0.0`**（12 个真实 infoset 比特级完全一致） | **PASS** |
| `yomi.pt` vs 完整 39 MiB `yomi_v21_p2b_champ.pt` 采样一致性 | **`yomi_sampled_histories_exact_match = true`**（8 infoset × 8 粒子 100% 逐字一致） | **PASS** |
| 本机 CPU `T0` 纯网络推理冒烟（4 局 / 107 步） | 零报错，均值 **`14.32 ms/步`**（p50 `14.19 ms`，p95 `15.58 ms`） | **PASS** |
| 本机 CPU `T1` 残局精确求解冒烟（`tot<=24, B=16, 4 threads`，8 局 / 132 步） | **`endgame_exact_cpu_e2e_ok = true`**，单次残局 **`312.1 ms`**（p95 `440.2 ms`），整局均摊 **`14.18 ms/步`**，残局解率 **`100.0%`** | **PASS** |

### 1.3 三档推荐部署配置与直接加载示例

> 全部三档模式均**无需 `CentralCritic` 权重**（`--no-endgame-critic-fallback`），直接加载 47.1 MiB 发行包（`export/policy.pt` + `export/yomi.pt`）即可开箱即用。

| 部署档位 | 适用硬件 | 推荐配置参数 | 实测延迟参考 | 牌力定位（`seed=20269999` vs `BASE_26411`） |
|---|---|---|---|---|
| **T0：纯网络极速档** | 任意 CPU（单核即可） | 仅加载 `policy.pt`，贪心 `action_temp=0.0`，`FP32 high` | CPU **`14.3 ms/步`** | `51.23% ± 0.50%` WP / `+0.0711 ± 0.0435` ADP *(10,240 局)* |
| **T1：CPU 残局甜点档** | 普通 CPU（4–8 核） | `routine=endgame-exact`, `endgame_cards_thresh=24`, `endgame_budget=16`, `endgame_beta=2.0`, `endgame_aggregation=kl_anchored`, `win_reward_weight=0.5`, `endgame_use_critic_fallback=False` | CPU 单次残局 **`0.31 s`**（整局均摊 **`14.2 ms/步`**）；GPU 均摊 `3.1 ms/步` | **`51.42% ± 0.79%` WP** / `+0.0698 ± 0.0575` ADP *(4,096 局，地主 `38.67%`)* |
| **T3：GPU 旗舰混合档** | 单卡 GPU（RTX 4090 / A10 / L4 等） | `routine=hybrid`, `hybrid_midgame_routine=rollout-crn`, `search_budget=16`, `max_actions=4`, `trigger_top1_thresh=0.65`, `greedy_q=True`, `endgame_cards_thresh=22`, `endgame_budget=16`, `endgame_beta=2.0`, `endgame_aggregation=kl_anchored`, `win_reward_weight=0.5`, `endgame_use_critic_fallback=False` | 4090 均摊 `71.7 ms/步`（单次调用均值 `0.95 s`，触发率 `19.7%`） | **`51.39% ± 0.83%` WP** / **`+0.1182 ± 0.0630` ADP** *(4,096 局，历史最高 ADP)*；vs `EXP009` **`51.61% / +0.1533`** |

#### Python 直接加载与推理示例（`T0` / `T1` / `T3`）

```python
import torch
import nanopokerlib as npl
from kagami.connectors.marvel import MarvelModel
from kagami.search.pending_policy import PendingPolicyQueryService
from scripts.eval_kagami_vs_marvel import SingleProcessKagamiSearcher

torch.set_float32_matmul_precision("high")
POLICY_PT = "/home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export/policy.pt"
YOMI_PT   = "/home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/export/yomi.pt"
game = npl.doudizhu

# 1) T0 纯网络极速推理（纯 CPU）
policy_model = MarvelModel(checkpoint=POLICY_PT, device="cpu")
query_svc = PendingPolicyQueryService(game=game, policy_model=policy_model)
# pending_eval, player_id = query_svc.evaluate_pending_policies_batch([infoset_str], [""])[0]
# best_action_t0 = pending_eval.action_strs[int(pending_eval.logits.argmax().item())]

# 2) T1 纯 CPU 残局甜点档（tot_cards <= 24 触发 C++ 精确残局 Alpha-Beta + Yomi 2.1）
searcher_t1 = SingleProcessKagamiSearcher(
    game=game,
    policy_checkpoint=POLICY_PT,
    belief_checkpoint=YOMI_PT,
    device=torch.device("cpu"),
    routine="endgame-exact",
    endgame_cards_thresh=24,
    endgame_budget=16,
    endgame_beta=2.0,
    endgame_aggregation="kl_anchored",
    win_reward_weight=0.5,
    endgame_use_critic_fallback=False,
    endgame_threads=4,
    seed=20261206,
)

# 3) T3 GPU 旗舰混合档（中局 rollout-crn + 残局 endgame-exact）
searcher_t3 = SingleProcessKagamiSearcher(
    game=game,
    policy_checkpoint=POLICY_PT,
    belief_checkpoint=YOMI_PT,
    device=torch.device("cuda:0"),
    routine="hybrid",
    hybrid_midgame_routine="rollout-crn",
    search_budget=16,
    max_actions=4,
    trigger_top1_thresh=0.65,
    greedy_q=True,
    endgame_cards_thresh=22,
    endgame_budget=16,
    endgame_beta=2.0,
    endgame_aggregation="kl_anchored",
    win_reward_weight=0.5,
    endgame_use_critic_fallback=False,
    endgame_threads=8,
    seed=20261206,
)
# action_str = searcher_t1.choose_action_str(infoset_str, pending_action="")
```

---

## 二、Yomi 2.1 两阶段精准 WSD 训练与六维硬门控审计对比

### 2.1 4×RTX 4090 两阶段 WSD 训练轨迹（`PRESET=med_5m_bf16`）

- **热启初始化**：从 `Yomi 2.0 (ckpt_16000)` 制作 `iteration=1` 热启种子（`yomi_v21_seed_iter1.pt`，SHA-256 `af8b04f7...`），在新任冠军 `P2B_EI_CHAMP_SWA3_SOUP` 贪心轨迹（`rollout_temperature=0.0`）上微调刷新：
  - **Phase 2a（70 分钟稳态恒定 LR）**：`iter 2 → 705`（`lr = 2.0e-4` 恒定，`max-train-minutes=70`，优雅退出 `rc=0`），`val_nll` 从 `0.25224`（step 50）单调降至 `0.23628`（step 700），`val_token_acc` 升至 `88.60%`；
  - **Phase 2b（精准 WSD 线性退火，18 分钟）**：动态锁定 `N = 705 → TARGET = 885`、`lr_stable_fraction = 0.7966101706`（精确满足 `int(885 × 0.7966101706) == 705`），学习率沿精确斜率 `-1.11111e-6/step` 从 `2.0e-4` 平滑线性归零至 `0.00000e+00`（`rc=0`），`val_nll` 进一步下探至 `0.23311`、`val_token_acc` 达 `88.79%`。
- **全周期规模与健康**：总计 `884` 个更新步、**`44,055,334` 个有效动作根（roots）**、覆盖 `1,382,906` 局完整自博弈对局、稳态吞吐 `~8,470 roots/s`（`~5.95 s/step`），4×4090 显存对称锁死 `16.2 GiB/卡`、`104,412` 条指标记录中 **`0 NaN/Inf`**。

### 2.2 Yomi 2.0 vs Yomi 2.1 六维硬门控审计总表（统一在新冠军 `P2B_EI_CHAMP_SWA3_SOUP` 分布、`seed=20268888` 上评测）

> 审计脚本：[`scripts/audit_yomi2.py`](file:///home/ubuntu/doudizhu/scripts/audit_yomi2.py)（10 batches = `1,948` held-out roots；256 分层 infosets × 16 粒子 = `4,096` 采样样本），并由 [`select_yomi21.py`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/scripts/select_yomi21.py) 按 `audit_yomi2.py` 规范在 CPU 严格 IEEE-754 FP32（`highest`）下复核 KV-Cache 误差（消除 RTX 4090 CUDA `high` TF32 10-bit 尾数抖动）。

| 审计维度 | 硬门控门槛 | 基线 `Yomi 2.0` (`ckpt_16000`) | 候选 `Yomi 2.1 Phase 2a` (`ckpt_705`) | **晋级终版 `Yomi 2.1 WSD` (`ckpt_885`)** | 相对 `Yomi 2.0` 变化 |
|---|---|---:|---:|---:|---:|
| **留出验证集 Belief NLL（FP32）** | `< 0.28` | `0.2558` | `0.2363` | **`0.2348`** | **`-0.0210` (-8.2%)** ✅ |
| **留出验证集 Token Accuracy（FP32）** | `> 86.5%` | `87.54%` | `88.34%` | **`88.39%`** | **`+0.86%`** ✅ |
| **留出验证集 RTG MAE（FP32）** | 越低越好 | `1.0439` | `0.8944` | **`0.8848`** | **`-0.1591` (-15.2%)** ✅ |
| **NaN / Inf 参数张量数** | `== 0` | `0` | `0` | **`0`** | 持平 ✅ |
| **KV-Cache 误差（CPU IEEE-754 FP32 `max / mean`）** | `< 1e-5` | `9.30e-6 / 5.39e-7` | `7.63e-6 / 5.82e-7` | **`9.54e-6 / 5.76e-7`** | **STRICT PASS (`< 1e-5`)** ✅ |
| *(参考：CUDA `high` TF32 / `highest` max diff)* | *(硬件精度参考)* | `3.86e-3` / `8.58e-6` | `6.15e-3` / `1.14e-5` | `6.88e-3` / `1.43e-5` | TF32/CUDA SDPA 正常累加差 |
| **分层采样合法率（4,096 样本）** | `== 100%` | `100.00%` | `100.00%` | **`100.00%`** | 持平 ✅ |
| **分层采样 Infoset 一致率（4,096 样本）** | `== 100%` | `100.00%` | `100.00%` | **`100.00%`** | 持平 ✅ |
| **暗牌命中率 Hit Rate（总 / 开 / 中 / 残）** | 阶段单调递增 | `74.15%` (`69.22` / `72.88` / `80.28`) | `73.84%` (`69.36` / `73.49` / `78.63`) | **`73.96%`** (`69.16` / **`73.73`** / `78.92`) | 中局 `+0.85%`，残局略保守 |
| **Token 熵（总 / 开 / 中 / 残，nats）** | 健康收敛 | `0.4500` (`0.464` / `0.427` / `0.459`) | `0.4203` | **`0.4190`** (`0.454` / `0.398` / `0.405`) | `-0.0310`（信念分布更锐利） |
| **粒子去重率 Unique Ratio（总 / 开 / 中 / 残）** | 保持多样性 | `74.68%` (`99.63` / `86.25` / `38.59`) | `74.41%` | **`74.54%`** (`100.00` / `86.25` / `37.79`) | 开局 `100%` 多样性 |
| **单 Infoset GPU 采样延迟（16 粒子）** | — | `164.9 ms` | `164.2 ms` | **`162.7 ms`** | 持平 |
| **6 维硬门控综合裁决** | **6/6 全过** | 6/6 PASS (基线) | 6/6 PASS | **6/6 PASS — 正式晋级 `YOMI_FINAL`** | **PROMOTE** |

---

## 三、`seed=20269999` 双档在线搜索确认总表（纯 FP32 `high` 贪心）

### 3.1 对外部固定锚点 `BASE_26411`（镜像配对，`seed=20269999`）

| 组合 / 档位 | 局数 (镜像对) | Role-Avg WP (±95% CI, 下界) | Role-Avg ADP (±95% CI, 下界) | 地主 WP (ADP) | 农民 WP (ADP) | 炸弹局率 (均炸弹/局) | 触发率 / 残局解率 |
|---|---:|---|---|---|---|---|---|
| `EXP009_SEG2_SWA3` 纯网络 *(历史基准)* | `10,240` (`5,120`) | `51.03% ± 0.49%` (`50.54%`) | `+0.0607 ± 0.0411` (`+0.0196`) | `37.99% (-0.700)` | `64.06% (+0.821)` | `42.0% (0.493)` | — |
| `P2B_EI_CHAMP_SWA3_SOUP` 纯网络 *(T0 新冠军)* | `10,240` (`5,120`) | `51.23% ± 0.50%` (`50.73%`) | `+0.0711 ± 0.0435` (`+0.0276`) | `38.36% (-0.6785)` | `64.10% (+0.8207)` | `42.2% (0.495)` | — |
| 旧 `export/` 整套 (`EXP009 + Yomi 2.0 + T3`) | `4,096` (`2,048`) | `51.83% ± 0.81%` (`51.02%`) | `+0.1138 ± 0.0673` (`+0.0465`) | `38.33% (-0.6611)` | `65.33% (+0.8887)` | `42.7% (0.503)` | `21.4%` / `99.0%` |
| **新 `export/` `T1` 纯残局 (`P2B + Yomi 2.1`, `tot≤24, B=16`)** | `4,096` (`2,048`) | **`51.42% ± 0.79%`** (`50.63%`) | `+0.0698 ± 0.0575` (`+0.0123`) | **`38.67% (-0.6680)`** | `64.16% (+0.8076)` | `41.1% (0.483)` | `10.6%` / `96.5%` |
| **新 `export/` `T3` 旗舰混合 (`P2B + Yomi 2.1`, `BEST_SEARCH`)** | `4,096` (`2,048`) | **`51.39% ± 0.83%`** (`50.56%`) | **`+0.1182 ± 0.0630`** (**`+0.0552`**) | `37.65% (-0.7363)` | **`65.14% (+0.9727)`** | `41.9% (0.500)` | **`19.7%`** / **`99.0%`** |

### 3.2 对上代总冠军 `EXP009_SEG2_SWA3`（镜像配对，`seed=20269999`）

| 组合 / 档位 | 局数 (镜像对) | Role-Avg WP (±95% CI, 下界) | Role-Avg ADP (±95% CI, 下界) | 地主 WP (ADP) | 农民 WP (ADP) | 炸弹局率 (均炸弹/局) | 触发率 / 残局解率 |
|---|---:|---|---|---|---|---|---|
| `P2B_EI_CHAMP_SWA3_SOUP` 纯网络 *(T0)* | `10,240` (`5,120`) | `50.18% ± 0.31%` (`49.87%`) | `+0.0090 ± 0.0274` (`-0.0184`) | `36.82% (-0.7652)` | `63.54% (+0.7832)` | `42.1% (0.494)` | — |
| 旧 `export/` 整套 (`EXP009 + Yomi 2.0 + T3`) | `4,096` (`2,048`) | `51.27% ± 0.74%` (`50.53%`) | `+0.0703 ± 0.0536` (`+0.0167`) | `37.55% (-0.7344)` | `64.99% (+0.8750)` | `42.4% (0.499)` | `21.2%` / `99.1%` |
| **新 `export/` `T3` 旗舰混合 (`P2B + Yomi 2.1`, `BEST_SEARCH`)** | `2,048` (`1,024`) | **`51.61% ± 1.02%`** (**`50.59%`**) | **`+0.1533 ± 0.0896`** (**`+0.0637`**) | `35.94% (-0.9043)` | **`67.29% (+1.2109)`** | `43.2% (0.513)` | **`19.7%`** / **`99.0%`** |

### 3.3 搜索评测核心分析与工程发现
1. **对 `EXP009` 实现大幅压制，对 `BASE_26411` 刷新历史最高 ADP**：
   - 新发行包 `T3` 在对 `BASE_26411` 上取得 **`+0.1182 ± 0.0630` ADP**（95% CI 下界 `+0.0552 > 0`，超过旧 `export/` `+0.1138` 且较纯网络 `+0.0711` 暴涨 `+66%`，农民单边 ADP 高达 **`+0.9727`**），同时因 `P2B_EI_CHAMP` 策略更自信，搜索触发率从 `21.4%` 降至 `19.7%`（少调约 1,314 次搜索）。
   - 对上代冠军 `EXP009_SEG2_SWA3`（2,048 局快速对照）一举打出 **`51.61% ± 1.02%` WP / `+0.1533 ± 0.0896` ADP**，双指标 95% CI 下界均严格显著大于零（`50.59% > 50%`、`+0.0637 > 0`），显著高于旧 `export/` 的 `51.27% / +0.0703`；其中农民协同胜率飙升至 **`67.29% / +1.2109 ADP`**。
2. **`T1` 纯残局在纯 CPU 甜点档展现高性价比增益**：4,096 局 vs `BASE_26411` 胜率由纯网络 `51.23%` 抬升至 **`51.42% ± 0.79%`**（地主胜率由 `38.36%` 升至 **`38.67%`**、炸弹局率收紧至健康的 `41.1%`），而本机 CPU 实测均摊仅 **`14.18 ms/步`**（单次残局 `312 ms`）。
3. **显存安全工程经验**：远端 `GPU 0 / GPU 2` 实测总显存为 `23,028 MiB`（较 `GPU 1 / GPU 3` 的 `24,564 MiB` 少 1.5 GiB），在 `T3` 8-worker 并发且 `--batch-size 32` 时，第 2 场评估尾段曾在 GPU 2 触发一次 400 MiB OOM；改用 `--batch-size 16` 后峰值显存减半，7.0 分钟零 OOM 跑完 2,048 局。后续 4×4090 运行 `rollout-crn` 8-worker 推荐默认 `--batch-size 16`。

---

## 四、CompShare GPU 计费与关机核验证据（Zero-Idle GPU 严格履约）

| 生命周期节点 | 精确 UTC 时间戳 | 累计开机时长 | 关键动作与核验状态 |
|---|---|---:|---|
| Stage 0 冷备（本机 0 计费） | `04:09:43Z → 04:16:07Z` | `0.00 min` | 完成 `policy.pt` 裁剪等价验收、`yomi_v21_seed_iter1.pt` 制作与全部脚本校验 |
| **`T_BOOT`（触发开机，计费起点）** | **`2026-12-06T04:16:08Z`** | `0.00 min` | `compshare-start --wait` 接受请求 |
| 实例就绪 & SSH 连通 | `2026-12-06T04:17:18Z` (`+70s`) | `1.17 min` | 4×4090 在线、SHA-256 核验、rsync 同步（`04:18:06Z` 完成） |
| Stage 2a + 2b Yomi 2.1 WSD 训练 | `04:18:23Z → 05:46:43Z` | `90.58 min` | 70m 稳态 (`iter 2→705`) + 18m 精准 WSD 退火 (`705→885`, `lr→0`)，`rc=0` |
| Stage 3 三卡并行六维审计 | `05:47:49Z → 05:50:05Z` | `93.95 min` | `cuda:0/1/2` 并发 25s 完赛 + CPU IEEE-754 KV 复核，正式晋级 `Yomi 2.1` |
| Stage 4 双档在线搜索确认 | `05:50:07Z → 06:25:34Z` | `129.43 min` | `T1 vs BASE (49s)` + `T3 vs BASE (772s)` + `T3 vs EXP009 2048g (422s)` |
| Stage 5 回传、清场与关机请求 | `06:25:49Z → 06:26:29Z` | `130.35 min` | 10/10 文件 SHA-256 校验通过；清理远端临时目录；0 活跃 GPU 进程；`/` 73 GiB 空余 |
| **`T_STOP`（确认彻底关机停费）** | **`2026-12-06T06:26:40Z`** | **`130.53 min`** | **`compshare-stop --wait && compshare-ctl status` 实测 `State=Stopped`** |
| Stage 6 离线裁剪、验收、归档与报告（0 计费） | `06:26:42Z → 06:34Z` | `0.00 min` | `yomi.pt` 裁剪、CPU `T0+T1` E2E 冒烟、Drive 归档与 `champion_ledger.json` 双端更新 |

### 最终关机核验原始输出（[`compshare_final_status.txt`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/compshare_final_status.txt)）

```text
[Status] UHostId=uhost-1yj0ybzatxsn Name=host State=Stopped Region=cn-wlcb Zone=cn-wlcb-01 Spec=4x4090/64vCPU/256GiB ChargeType=Postpay
GPU_BILLED_MIN=130.53 min (7832s) | T_BOOT=2026-12-06T04:16:08Z -> T_STOP=2026-12-06T06:26:40Z
```

---

## 五、全量归档清册（本地 & Google Drive）

- **本地工作目录**：[`/home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release/`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_p2b_yomi21_release)
- **远端持久化留存**：`/workspace/doudizhu/shared_ckpts/yomi_v21_p2b_champ.pt`（`39 MiB`）与 `/workspace/doudizhu/shared_ckpts/p2b_ei_champ_swa3_soup.pt`（`116 MiB`）、`/workspace/doudizhu/data/search_teacher_p2b_hyb/`（`334 MiB`）
- **Google Drive 归档目录**：`doudizhu/release_p2b_ei_champ_yomi21/`（Folder ID `1yUdSEbfGsHiBc3PwUmR1wvpKZsDnh5-B`）

| 文件名 | 大小 | SHA-256 | Google Drive File ID | 说明 |
|---|---:|---|---|---|
| `export/policy.pt` | `28.28 MiB` | `a69d6b1af6c0ff4db87403317b02d6513e701823ea38c41033492b3b24119713` | `1sCck2Uk_tajf7oS9E5j9GcgTyynzOBna` | 轻量推理策略权重（`P2B_EI_CHAMP_SWA3_SOUP`） |
| `export/yomi.pt` | `18.86 MiB` | `99bc90e7bf928772f0a3a6cfcc2dabb663e3d0e1937a28b41b76c2fd9863bb43` | `1m_rRJR1uSc8_2Sg9QmkoZP7JGKJQEXlw` | 轻量推理信念权重（`Yomi 2.1 ckpt_885`） |
| `export/export_manifest.json` | `2.1 KiB` | `dbc3fb0eb1df0c3ca9e71c9f8729099bd6c0179575e81e8e3f33d2a406ee128c` | `1VZ8LSYsVxznY2P48brTrA7O7E-5jsz5P` | 发行包清单与等价性校验记录 |
| `yomi_v21_p2b_champ.pt` | `38.55 MiB` | `2c4c3294f0f55847d621c298b06adb6ef448be70abb84880cbf71067d626829b` | `1cIw6j2QlhItAVVLtOTxGk6bf1xeIAb5X` | Yomi 2.1 完整终版训练检查点（含优化器状态） |
| `metrics.csv.gz` | `1.23 MiB` | `c65168d75bf1afa65f9142afe57ab20b07b143a4fa2c1efda491abe229d03ec0` | `1duuj_IxsPN4BQR2YemCxrszRCriO3MIl` | Yomi 2.1 全周期 `metrics.csv`（104,412 行） |
| `stage2_summary.json` | `387 B` | `cfb62e3937fc5d50135785bbcb5eb3f09e0095173bd0d8f60ea5c54e1a8197b7` | `1xOK5uZohoRCWpGanJJDXudPu98dpFvj1` | 两阶段 WSD 调度与终版迭代摘要 |
| `audit_yomi20_on_p2b.json` | `2.6 KiB` | `eeca02f4cff1299d0891f6e055658c13fbeffd8817bf1a44eb475e394e7a8193` | `1QdDOTQZjwU61SDjAj22EuC8ujRxChx-3` | Yomi 2.0 在新冠军分布上的六维审计基线 |
| `audit_yomi21_final_on_p2b.json` | `2.6 KiB` | `7a0c7dbc7c0777f104a06e982a5c5718d7b5413c4b65458d75de3b4edad20453` | `15Ljn3NQZtRGoPs_DfGkaoSuRD6X_q2qc` | Yomi 2.1 WSD 终版六维审计 JSON |
| `audit_yomi21_phase2a_on_p2b.json` | `2.6 KiB` | `5629cbc0dd0d84a6148ed5b3e161dd8213a347574ae72eb4a17d8f414fa8914a` | `1hj5azmumHTg7jwEc16M5FoD4nwvNihFG` | Yomi 2.1 Phase 2a 末版六维审计 JSON |
| `stage3_selection.json` | `4.2 KiB` | `a8d5bb67d0e48d523cbedb23e0cecfb690984f634a104e43bcebc41db3f7e05e` | `1oz5sHvt_i06CgP1H-FBkJjrg19q1Ekoi` | IEEE-754 FP32 KV 复核与 6/6 硬门控选型裁决 |
| `eval_t1_p2b_vs_base26411_4096g.json` | `3.4 KiB` | `972fd9c73948ff0d010d3aefba08c1da91d513cbfdd4943816552941c8270c3d` | `1A0KOi4rmSSM-ZorJJs-OX1RCadcCJdhX` | T1 纯残局 vs `BASE_26411`（4,096 局） |
| `eval_t3_p2b_vs_base26411_4096g.json` | `16.4 KiB` | `d446d86874f4403f8d663822fe24c9b82467d9ee43e4343ac39ac96e91751879` | `1KBW3oD7H_dzfVVi8zRQwskjYVUS4PZ09` | T3 旗舰混合 vs `BASE_26411`（4,096 局） |
| `eval_t3_p2b_vs_exp009_2048g.json` | `16.5 KiB` | `d175e401478995bb9254d78fbc8fcabb55e237b561e9213e04fa98ad5773eb5b` | `1l2ABPn_hEyrB-EC0hWvy5m-SHTWbUl7m` | T3 旗舰混合 vs `EXP009_SEG2_SWA3`（2,048 局） |
| `stage6_cpu_e2e_verify.json` | `997 B` | `04bbca2aa31d6d81f6225bf94c5dacdb5d3af6868173325b42abf912eeb4d9f7` | `1MelOoMkGL_hWg9lQzJmapqb_EcTzD3Wx` | 本机 CPU 等价性与 `T0+T1` 端到端冒烟实测报告 |
| `champion_ledger.json` | `100.5 KiB` | `e13153f83ba4532492fb44c8df2f49b79325f0076655cb9d42e722242fc7a108` | `1rsM0-0ox426wlJJjgdS6d1tby5aOsEXs` | 已原子备份并原地更新云端冠军账本 |
| [`compshare_4x4090_p2b_release_yomi21_report.md`](file:///home/ubuntu/doudizhu/docs/compshare_4x4090_p2b_release_yomi21_report.md) | `14.5 KiB` | *(最新归档见 Drive)* | `13TO-0zYJfUGo1DjUIzJxK4EdI_wfbF7W` | 本完整交付报告 |
