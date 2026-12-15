# Phase 2B 交付报告：Yomi 2.1 信念刷新、在线搜索确认与轻量推理发行包

- **日期与硬件**：2026-12-06，4×RTX 4090 (64 vCPU, 256 GiB RAM)
- **策略底座**：`P2B_EI_CHAMP_SWA3_SOUP`（22.77M FP32，见 [compshare_4x4090_phase2b_ei_report.md](compshare_4x4090_phase2b_ei_report.md)）
- **Google Drive 归档**：`doudizhu/release_p2b_ei_champ_yomi21/`（Folder ID `1yUdSEbfGsHiBc3PwUmR1wvpKZsDnh5-B`；子目录 `export/` ID `1CR7Vr-SqMQ24qyjCJoMBncW-um0SMtcR`）

## 1. 轻量推理发行包与部署配置

### 1.1 发行包资产（47.14 MiB，对齐 `export/` Schema）

本地目录：`runs/compshare_4x4090_p2b_yomi21_release/export/`

| 文件 | 大小 | 保留键 | 规格 | SHA-256（前 16 位） / MD5 | Drive File ID |
|---|---:|---|---|---|---|
| `policy.pt` | `28.28 MiB` (`29,653,643 B`) | `agent_state_dict`, `train_config`, `iteration`, `total_env_steps`, `total_game_steps` | `v1.3 256/384/6L/8H` Agent (`7,404,289` params, FP32, `P2B_EI_CHAMP` iter 1312) | `a69d6b1af6c0ff4d` / `eb1d59fa8c9d87c2a9a850c265a64bf3` | `1sCck2Uk_tajf7oS9E5j9GcgTyynzOBna` |
| `yomi.pt` | `18.86 MiB` (`19,771,608 B`) | `model_state_dict`, `train_config`, `iteration` | `v1.3 BeliefDecoderConcat 256/6L/8H/2b` (`4,935,426` params, FP32, `Yomi 2.1 ckpt_885`) | `99bc90e7bf928772` / `f25dad4f093087fa8b3c12444f47dbfa` | `1m_rRJR1uSc8_2Sg9QmkoZP7JGKJQEXlw` |
| `export_manifest.json` | `2,197 B` | 标准清单 | 含等价校验与溯源哈希 | `dbc3fb0eb1df0c3c` / `32a9f4b7807820f88f8127a76ef11f67` | `1VZ8LSYsVxznY2P48brTrA7O7E-5jsz5P` |

完整训练检查点 `yomi_v21_p2b_champ.pt`（`38.55 MiB`, Drive ID `1cIw6j2QlhItAVVLtOTxGk6bf1xeIAb5X`）同存于主目录。

### 1.2 本机 CPU 离线校验（`stage6_cpu_e2e_verify.json`, `1MelOoMkGL_hWg9lQzJmapqb_EcTzD3Wx`）

- `weights_only=True` 加载通过，`0` NaN/Inf。
- `policy.pt` vs 116 MiB 完整权重：`policy_logit_max_abs_diff = 0.0`（12 infosets）。
- `yomi.pt` vs 39 MiB 完整权重：`yomi_sampled_histories_exact_match = true`（8 infosets × 8 粒子）。
- CPU `T0` 冒烟（4 局 / 107 步）：均值 `14.32 ms/步`（p50 `14.19 ms`, p95 `15.58 ms`）。
- CPU `T1` 冒烟（`tot<=24, B=16, 4 threads`，8 局 / 132 步）：单次残局 `312.1 ms`（p95 `440.2 ms`），均摊 `14.18 ms/步`，解率 `100.0%`。

### 1.3 三档部署配置（均无需 `CentralCritic`）

| 档位 | 适用硬件 | 关键参数 | 实测延迟 | vs `BASE_26411` (`seed=20269999`) |
|---|---|---|---|---|
| **T0 纯网络** | 任意 CPU | `policy.pt`, `action_temp=0.0`, FP32 `high` | CPU `14.3 ms/步` | `51.23% ± 0.50%` / `+0.0711 ± 0.0435` *(10,240g)* |
| **T1 残局求解** | 4–8 核 CPU | `endgame-exact`, `tot≤24, B=16, kl_anchored β=2.0, w=0.5`, 无 Critic 回退 | CPU 单次 `0.31 s`（均摊 `14.2 ms/步`）；GPU 均摊 `3.1 ms/步` | `51.42% ± 0.79%` / `+0.0698 ± 0.0575` *(4,096g)* |
| **T3 混合搜索** | 单卡 GPU | `hybrid`, 中盘 `rollout-crn (B=16, K=4, t<0.65, gq)` + 残局 `tot≤22, B=16, β=2.0, w=0.5` | 4090 均摊 `71.7 ms/步`（单次 `0.95 s`，触发率 `19.7%`） | `51.39% ± 0.83%` / **`+0.1182 ± 0.0630`** *(4,096g)*；vs `EXP009` `51.61% / +0.1533` |

Python 加载示例：

```python
import torch
import nanopokerlib as npl
from kagami.connectors.marvel import MarvelModel
from kagami.search.pending_policy import PendingPolicyQueryService
from scripts.eval_kagami_vs_marvel import SingleProcessKagamiSearcher

torch.set_float32_matmul_precision("high")
POLICY_PT = "runs/compshare_4x4090_p2b_yomi21_release/export/policy.pt"
YOMI_PT   = "runs/compshare_4x4090_p2b_yomi21_release/export/yomi.pt"
game = npl.doudizhu

# T0 纯网络 (CPU)
policy_model = MarvelModel(checkpoint=POLICY_PT, device="cpu")
query_svc = PendingPolicyQueryService(game=game, policy_model=policy_model)

# T1 残局求解 (CPU)
searcher_t1 = SingleProcessKagamiSearcher(
    game=game, policy_checkpoint=POLICY_PT, belief_checkpoint=YOMI_PT,
    device=torch.device("cpu"), routine="endgame-exact",
    endgame_cards_thresh=24, endgame_budget=16, endgame_beta=2.0,
    endgame_aggregation="kl_anchored", win_reward_weight=0.5,
    endgame_use_critic_fallback=False, endgame_threads=4, seed=20261206,
)

# T3 混合搜索 (GPU)
searcher_t3 = SingleProcessKagamiSearcher(
    game=game, policy_checkpoint=POLICY_PT, belief_checkpoint=YOMI_PT,
    device=torch.device("cuda:0"), routine="hybrid",
    hybrid_midgame_routine="rollout-crn", search_budget=16, max_actions=4,
    trigger_top1_thresh=0.65, greedy_q=True,
    endgame_cards_thresh=22, endgame_budget=16, endgame_beta=2.0,
    endgame_aggregation="kl_anchored", win_reward_weight=0.5,
    endgame_use_critic_fallback=False, endgame_threads=8, seed=20261206,
)
```

## 2. Yomi 2.1 WSD 训练与六维门控审计

从 `Yomi 2.0 (ckpt_16000)` 热启，在 `P2B_EI_CHAMP_SWA3_SOUP` 贪心轨迹（`rollout_temperature=0.0`）上用 4×4090（`PRESET=med_5m_bf16`）训练两阶段 WSD：
- **Phase 2a（70 min，恒定 LR `2.0e-4`）**：`iter 2 → 705`，`val_nll` `0.25224 → 0.23628`。
- **Phase 2b（18 min，WSD 线性退火至 `0`）**：`iter 705 → 885`（`lr_stable_fraction = 0.7966101706`），`val_nll` 降至 `0.23311`。
- **规模**：`884` 步 / `44,055,334` roots / `1,382,906` 局，吞吐 `~8,470 roots/s`，4 卡显存对称 `16.2 GiB`，`0` NaN/Inf。

统一在 `P2B_EI_CHAMP_SWA3_SOUP` 分布（`seed=20268888`，`1,948` held-out roots，256 infosets × 16 粒子 = 4,096 样本）下使用 [scripts/audit_yomi2.py](../scripts/audit_yomi2.py) 审计（`stage3_selection.json`, `1oz5sHvt_i06CgP1H-FBkJjrg19q1Ekoi`）：

| 审计指标 | 门槛 | `Yomi 2.0 (ckpt_16000)` | `Yomi 2.1 Phase 2a (ckpt_705)` | **`Yomi 2.1 WSD (ckpt_885)`** | 相对 2.0 变化 |
|---|---|---:|---:|---:|---:|
| Belief NLL (FP32) | `< 0.28` | `0.2558` | `0.2363` | **`0.2348`** | `-0.0210` (-8.2%) |
| Token Accuracy (FP32) | `> 86.5%` | `87.54%` | `88.34%` | **`88.39%`** | `+0.86%` |
| RTG MAE (FP32) | 越低越好 | `1.0439` | `0.8944` | **`0.8848`** | `-0.1591` (-15.2%) |
| NaN / Inf 张量 | `0` | `0` | `0` | **`0`** | PASS |
| KV-Cache 误差（CPU IEEE FP32 max / mean） | `< 1e-5` | `9.30e-6 / 5.39e-7` | `7.63e-6 / 5.82e-7` | **`9.54e-6 / 5.76e-7`** | PASS |
| 采样合法率 / Infoset 一致率（4,096 样本） | `100%` | `100% / 100%` | `100% / 100%` | **`100% / 100%`** | PASS |
| 暗牌命中率（总 / 开 / 中 / 残） | 递增 | `74.15%` (`69.2/72.9/80.3`) | `73.84%` (`69.4/73.5/78.6`) | `73.96%` (`69.2/73.7/78.9`) | 中局 `+0.85%` |
| Token 熵 (nats) / Unique Ratio | 健康 | `0.4500` / `74.68%` | `0.4203` / `74.41%` | `0.4190` / `74.54%` | 分布更锐利 |
| GPU 单 infoset 采样延迟 (16 粒子) | — | `164.9 ms` | `164.2 ms` | `162.7 ms` | 持平 |

## 3. 在线搜索确认（`seed=20269999`，FP32 `high` 贪心）

### 3.1 vs 固定锚点 `BASE_26411`

| 组合 | 局数 | Role-Avg WP (±95% CI, LB) | Role-Avg ADP (±95% CI, LB) | 地主 / 农民 WP (ADP) | 炸弹局率 | 触发 / 残局解率 |
|---|---:|---:|---:|---|---:|---|
| `EXP009` 纯网络 | 10,240 | `51.03% ± 0.49%` (`50.54%`) | `+0.0607 ± 0.0411` (`+0.0196`) | `37.99% (-0.700)` / `64.06% (+0.821)` | `42.0%` | — |
| `P2B_EI_CHAMP` 纯网络 (T0) | 10,240 | `51.23% ± 0.50%` (`50.73%`) | `+0.0711 ± 0.0435` (`+0.0276`) | `38.36% (-0.679)` / `64.10% (+0.821)` | `42.2%` | — |
| 旧 `export/` (`EXP009+Y2.0+T3`) | 4,096 | `51.83% ± 0.81%` (`51.02%`) | `+0.1138 ± 0.0673` (`+0.0465`) | `38.33% (-0.661)` / `65.33% (+0.889)` | `42.7%` | `21.4% / 99.0%` |
| **新 `T1` (`P2B+Y2.1`, `tot≤24`)** | 4,096 | **`51.42% ± 0.79%`** (`50.63%`) | `+0.0698 ± 0.0575` (`+0.0123`) | **`38.67% (-0.668)`** / `64.16% (+0.808)` | `41.1%` | `10.6% / 96.5%` |
| **新 `T3` (`P2B+Y2.1`, `hybrid`)** | 4,096 | `51.39% ± 0.83%` (`50.56%`) | **`+0.1182 ± 0.0630`** (`+0.0552`) | `37.65% (-0.736)` / **`65.14% (+0.973)`** | `41.9%` | `19.7% / 99.0%` |

### 3.2 vs 上代总冠军 `EXP009_SEG2_SWA3`

| 组合 | 局数 | Role-Avg WP (±95% CI, LB) | Role-Avg ADP (±95% CI, LB) | 地主 / 农民 WP (ADP) | 炸弹局率 |
|---|---:|---:|---:|---|---:|
| `P2B_EI_CHAMP` 纯网络 (T0) | 10,240 | `50.18% ± 0.31%` (`49.87%`) | `+0.0090 ± 0.0274` (`-0.0184`) | `36.82% (-0.765)` / `63.54% (+0.783)` | `42.1%` |
| 旧 `export/` (`EXP009+Y2.0+T3`) | 4,096 | `51.27% ± 0.74%` (`50.53%`) | `+0.0703 ± 0.0536` (`+0.0167`) | `37.55% (-0.734)` / `64.99% (+0.875)` | `42.4%` |
| **新 `T3` (`P2B+Y2.1`, `hybrid`)** | 2,048 | **`51.61% ± 1.02%`** (`50.59%`) | **`+0.1533 ± 0.0896`** (`+0.0637`) | `35.94% (-0.904)` / **`67.29% (+1.211)`** | `43.2%` |

- **显存注意**：在 GPU 0/2 仅 `23,028 MiB`（较 GPU 1/3 少 1.5 GiB）的机器上，8-worker 运行 `T3 rollout-crn` 设 `--batch-size 32` 曾在尾段触发 400 MiB OOM；改为 `--batch-size 16` 后显存减半且零 OOM 完成。
- **关键评测 JSON（Drive）**：`eval_t1_p2b_vs_base26411_4096g.json` (`1A0KOi4rmSSM-ZorJJs-OX1RCadcCJdhX`)、`eval_t3_p2b_vs_base26411_4096g.json` (`1KBW3oD7H_dzfVVi8zRQwskjYVUS4PZ09`)、`eval_t3_p2b_vs_exp009_2048g.json` (`1l2ABPn_hEyrB-EC0hWvy5m-SHTWbUl7m`)。
