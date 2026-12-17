# 7 档平滑阶梯（方案一）与 Yomi 极速训练优化落地计划

本文基于对仓库现有代码（`yomi/`、`kagami/`、`marvel/`、`nanopokerlib/`）及历史实测数据的逐行核对制定，核心目标有两个：
1. **打破 `L4–L6` 顶档拥挤**：先通过算法与信念升级拉高 `L6 宗师` 的真实上限，再将 `L0–L6` 按等距 Elo（每档 `+45 ± 5 Elo`）与人类技能树重排，使 `L0–L5` 全部纯 CPU 毫秒级运行、且 7 档体感与胜率均匀平滑递增。
2. **深度压榨 `Yomi` 训练吞吐**：彻底解决单卡 Colab `TPU v5e-1` 上 `yomi.train` 仅 `~227 roots/s` 且 `R=256` 即 OOM 的瓶颈，将 `5M / 19M` 训练提速至 **`8×–20×`**，让单卡 Colab 3–4 小时训练 `Yomi 19M` 成为现实。

---

## 一、现状核对与目标阶梯

### 1.1 当前 V2 实测 Elo 分布（6 路循环赛，15,360 局，`BASE_26411 = 1500`）

| 档位 | V2 实测 Elo | 档间差 | 痛点诊断 |
|---|---:|---:|---|
| `L0` 萌新 | 1267.6 | — | 正常 |
| `L1` 入门 | 1367.5 | **+99.9** | 与 `L0` 断崖过大（`L1` 打 `L0` 胜率 ~64%） |
| `L2` 休闲 | 1419.0 | +51.5 | 正常 |
| `L3` 进阶 | 1463.6 | +44.6 | 正常 |
| `L4` 高手 | 1508.2 | +44.6 | **满血 7.4M 放得太靠下**，顶死高端空间 |
| `L5` 大师 | ~1514 | **+6** | 与 `L4` 体感几乎无差别 |
| `L6` 宗师 | ~1513 | **-1** | `rollout-crn` 偏置 + 关掉 `minp6`/Critic 回退，预算翻倍未提分 |

### 1.2 方案一目标阶梯（总跨度 `1270 → 1540+`，每档稳定 `+40~50 Elo`）

| 档位 | 目标 Elo | 档间差 | 核心解锁技能 | 底座与推理方式 | CPU 均耗时 |
|---|---:|---:|---|---|---:|
| **L0 萌新** | **1270** | — | 会按规则出牌、100% OMW、不乱炸，不记牌 | `0.44M` (`W=4, mask=all`) + 收尾护栏 | ~4.7 ms |
| **L1 入门** | **1315** | **+45** | 只记王/2，基本压大牌 | `1.01M` (`W=8, mask=below_2`) + 权重插值钉点 | ~4.9 ms |
| **L2 休闲** | **1360** | **+45** | 记 J 以上中大牌、基本农民让单 | `2.78M` (`W=16, mask=below_j`) + 权重插值 | ~6.6 ms |
| **L3 进阶** | **1405** | **+45** | 中程全牌记忆、打法稳健 | `7.34M` (`W=24`) + 权重插值 / 轻度采样 | ~8.6 ms |
| **L4 高手** | **1455** | **+50** | 全牌记忆 + 完整全局大局观（零随机贪婪） | `7.34M` 全视野（`W=0, mask=none`） | ~8.6 ms |
| **L5 大师** | **1510** | **+55** | 职业级直觉 + 地主/农民双脑专精 | **`28.3M` 双权重 `L4_V2_DUAL`**（0 搜索） | ~14.0 ms |
| **L6 宗师** | **1540+** | **+30~40** | 读牌猜手牌 + 2-ply 反制算路 + 残局精确算死 | **`L4_V2_DUAL` + 升级搜索 + `Yomi 19M` + C++ 残局(`tot<=24`)** | GPU / 搜索 |

> **附带收益**：`L0–L5` 六个档位全部零搜索纯 CPU 毫秒级运行（4.7–14 ms），仅最高档 `L6` 占用 GPU/搜索算力；并且所有 `L0–L5` 架构参数量零膨胀。

---

## 二、深度挖掘：Yomi 训练速度极限优化方案（TPU `v5e-1` 目标提速 `8×–20×`）

在刚完成的 Stage 2E 实测中，`yomi.train`（4.94M BF16）在 `v5e-1` 上 `--rollout-batch-size 256` 直接 OOM，`64` 仅跑到 `~8.8 s/step`（约 **`227 roots/s`**），不到 `v5e-1` 算力上限（197 TFLOPS BF16）的 5%。

逐行核对代码后定位出 **8 个确切瓶颈**，全部可零精度风险修复：

### 2.1 代码级 8 大瓶颈与对应优化

| 编号 | 瓶颈位置（已核对源码） | 根因分析 | 优化措施 | 预期收益 |
|---|---|---|---|---|
| **Y1** | [yomi/training/step.py](../yomi/training/step.py#L297-L322) | `_iter_tpu_static_chunks()` 将整批所有 micro-batch 一次性 `.to(target_device)` 塞进列表常驻 TPU HBM（`R=256` 时约 18 份 `512×177` 同时占位导致 OOM）；且 `_TPU_YOMI_MICRO_BATCH=512` 硬编码不可调 | 改为**流式逐块生成器**（每次仅 1 个 micro-batch 在 TPU HBM，算完立刻释放）+ 新增 `--tpu-micro-batch-size`（5M 用 `512`、19M 用 `256`） | **HBM 降 4×–8×**，彻底解除 `R=512` OOM 限制 |
| **Y2** | [yomi/training/step.py](../yomi/training/step.py#L306-L307) & [yomi/model.py](../yomi/model.py#L463-L474) | TPU 端直接按整张量宽度 `T_obs=177` 算，**完全未启用已验证的 RoPE 保真动态截断**（`obs_pos_offset=177`）；斗地主 95%+ root 有效历史长度 `< 80`（均值 ~30），导致每步都在 219 长度上做 $O(L^2)$ 注意力 | TPU 训练前按 `obs_prefix_mask.sum(1)` **排序并分桶到静态 `T_obs ∈ (32, 64, 96, 177)`**，透传 `obs_pos_offset=177`（Phase 2A 已证与满长 177 四位小数一致，误差 `<1e-5`） | Attention FLOPs **降 5.3×**，训练步直接提速 **2.5×–3.0×** |
| **Y3** | [yomi/training/step.py](../yomi/training/step.py#L446-L448) | TPU micro-batch 循环内每块调用 `_metrics_from_loss_output()`，触发 **5 次 `.detach().cpu().item()` 主机同步**，彻底打断 `defer_and_fuse` 异步流水线 | 改为 TPU 设备端张量累加（`loss_acc`, `nll_acc`, `acc_acc`, `rtg_acc`），所有 chunk 及 `clip_and_step_fn()` 结束后**仅同步 1 次** | 消除 chunk 间全部主机等待，提速 **1.25×–1.4×** |
| **Y4** | [yomi/training/trainer.py](../yomi/training/trainer.py#L61-L69) & [step.py](../yomi/training/step.py#L431-L445) | 仅编译了 `model.forward` 与 `clip_and_step_fn`，损失函数与 `backward()` 走 eager 逐算子发射 | 参照 [vrpo.py](../marvel/training/vrpo.py) 的 `compile_train_step`，将单微步 **`forward + masked_nll + rtg_huber + backward`** 融合成单一 `torch.compile(backend="tpu", dynamic=False)` 静态图 | 消除图边界调度开销，提速 **1.3×–1.5×** |
| **Y5** | [yomi/training/workflow.py](../yomi/training/workflow.py#L189) & [L237-L257](../yomi/training/workflow.py#L237-L257) | TPU 端强制 `use_action_vocab=False` 且未启用 `action_encoder_mode="vocab"`，同时仅用单流小批量 `R=64` 采对局（MXU 严重吃不满） | TPU 端开启 `action_encoder_mode="vocab"` + `use_sparse_encoding=False` + `rollout_batch_size=512` + **双流乒乓采样**（`tpu_rollout_streams=2`，复用 VRPO 实测 `183 g/s` 管线） | 采样速度从 `~35 g/s` 升至 **`180–220 g/s`（5×–6×）** |
| **Y6** | [yomi/runtime/sampler.py](../yomi/runtime/sampler.py#L467-L593) & [L610-L632](../yomi/runtime/sampler.py#L610-L632) | 每步对所有活跃环境把 `[B, 177, 3, L_obs]` 强制转 **`int64`**（8 字节/元素）深拷贝存进 `_pending_roots`；完局时 Python 循环对 12 个字段逐条 `torch.stack` | ① 全部 token/mask 改存紧凑 **`uint8` / `int16`**（内存与 H2D 带宽直降 **4×–8×**）；② 每局仅存 1 份 episode 级 `obs_tokens[T_ep, 3, L_obs]`（`uint8`），完局后向量化按 `step_idx` 切片并直接组装分桶张量 | CPU 采集开销与 RAM 占用 **降 8×–15×** |
| **Y7** | [yomi/config.py](../yomi/config.py#L59) & [trainer.py](../yomi/training/trainer.py#L252-L253) | 默认 `param_stats_interval=1`，**每步**遍历全部 TPU 参数计算范数并回传主机 | 默认/训练参数改为 `--param-stats-interval 50` | 消除每步全参主机同步（+10–15%） |
| **Y8** | **架构级加速（固定策略监督学习专属）**：Streaming Epoch Refresh / 异步预取 | `Yomi` 训练时策略 `L4_V2_DUAL` **100% 冻结**，不存在 RL 策略漂移；现有循环“采 1 批 → 训 1 步 → 扔掉”，TPU 有 ~50% 时间空等 CPU 采样 | 提供两档模式：<br>① **在线异步预取**（后台线程提前采下一批与 TPU 训练重叠）；<br>② **Streaming Epoch Refresh**（专攻 `19M`）：用优化后的 `R=512` 双流管线 **5 分钟** 采出 ~5.5 万局（约 **200 万条唯一 `uint8` 压缩 roots**，仅占 ~1.8 GiB 内存），TPU **100% 满载无采样等待**连训 2 个 epoch（~10–12 分钟），随后自动刷新下一批 200 万条全新对局 | TPU 利用率从 `<40%` 推至 **`>92%`**，吞吐再翻 **2×–2.5×** |

### 2.2 Yomi 优化前后吞吐与 `19M` 训练时间预估（单卡 Colab `TPU v5e-1`）

| 模式 | `Yomi 5M` 吞吐 | `Yomi 19M` 吞吐 | 训练 1,500 万 root-steps 耗时（`19M`） | 数值等价校验门槛 |
|---|---:|---:|---:|---|
| 现状（Stage 2E 实测） | ~227 roots/s | OOM / <100 roots/s | 40+ 小时（不可行） | — |
| 落地 **Y1–Y7**（纯在线优化） | ~1,800–2,600 roots/s | ~1,000–1,500 roots/s | ~2.8–4.2 小时 | 满长 177 vs 分桶 RoPE logit 误差 `<1e-5` |
| 落地 **Y1–Y8**（Streaming Refresh） | **~4,000–5,500 roots/s** | **~2,200–3,200 roots/s** | **~1.5–2.0 小时**（3–4h 可刷 3,000 万+ roots） | 6 项 `audit_yomi2.py` 全过 |

---

## 三、Step 1 落地计划：攻关 `L6 宗师`（把顶档真正推到 `1535–1545+ Elo`）

核对 [compshare_4x4090_phase1_gonogo_report.md](compshare_4x4090_phase1_gonogo_report.md) 历史实测后发现一个重要线索：**在老模型 `EXP009 + Yomi 2.0 (NLL=0.263)` 上，`R3_minp6_beta4_b64`（提前残局 `min_player_cards<=6` + Critic 回退 + `kl_anchored β=4.0` + `B=64`）与 `HYB(Route 2 Critic-Lookahead + Route 3 minp6)` 就已经打到 `52.09% (+0.1309 ADP)` vs `BASE_26411`、`51.00% (+0.0797)` vs 自身纯策略（`z=+4.78σ`）**；而 V2 Stage 3 测试 `L6` 时关掉了 `minp6` 和 Critic 回退且只用了 `B=16` 和单权重。

在此基础上叠加 5 项新升级，按顺序小步验证（每步都用同种子配对评测确认净收益才合入）：

### Phase 1.1 — 零训练立即可测的搜索与残局升级（本地改代码 + 单次 Colab 快速验证 ~1.5h）

1. **双权重接入 Kagami 搜索底座（`kagami/connectors/marvel.py`, `scripts/eval_kagami_vs_marvel.py`）**
   - 新增 `DualRoleMarvelModel`（支持 `--landlord-checkpoint` / `--peasant-checkpoint`，按当前行动座位 `player_id == 0` 自动分流至地主 `policy_landlord.pt` 与农民 `policy_peasant.pt`），供先验评估、中局 lookahead 子节点策略及 rollout 共用。
   - **验证**：纯双权重 `L5` 对单权重 `L4_V2` 已确认 `+0.0225 ADP`；接入搜索后验证 `L6` 零延迟损耗继承该增益。
2. **修复 TPU 端高粒子预算桶表（`kagami/connectors/yomi.py`）**
   - 核对 [kagami/connectors/yomi.py](../kagami/connectors/yomi.py#L25-L27)：将 `_YOMI_TOTAL_BUCKETS` 扩展为 `(16, 32, 64, 128, 256, 512)`，`_YOMI_INF_B_BUCKETS` 扩展为 `(1, 4, 8, 16, 32)`，彻底解除 `B=24/32/64` 在 TPU 静态缓存上的越界/编译异常。
3. **贝叶斯粒子历史似然重加权（`kagami/search/particle_reweight.py` + 接入 `endgame_solver.py` / `symmetric_lookahead.py`）**
   - `Yomi` 采样 `B=32/64` 个候选历史 `h_i` 后，不再等权平均：回放最近 `K=4~6` 步非己方真实出牌动作，批量调用 `DualRoleMarvelModel` 计算每个粒子下对手实际动作的对数似然：
     $$w_i \propto \exp\left(\tau_{\text{like}} \sum_{t \in \text{opp}(K)} \log \pi_{\text{prior}}(a_t^{\text{obs}} \mid I_{\text{opp}}(h_i, t))\right)$$
   - `tau_like ∈ {0.0, 0.3, 0.6, 1.0}` 可配并加最小权重地板（防有效粒子数 ESS 坍缩），在 `EndgameExactSearchEngine` 与中局 Lookahead 中用加权均值替代等权均值。
4. **中局搜索升级：从 `rollout-crn` 升级为“加权反制 Critic-Lookahead + `minp6` 早残局”**
   - 核对 [kagami/search/symmetric_lookahead.py](../kagami/search/symmetric_lookahead.py#L144-L168)：目前已具备 `D=1/2` 批量 Critic-Lookahead，存在两处可强化点：
     - 支持粒子加权聚合（接入 1.1.3 的贝叶斯粒子权重）；
     - 开放 `child_policy_temp` 锐化（如 `0.3–0.5`）与 `opponent_top_k` 反制评估，让中局展开更贴近强对手的针对性应对而非均匀先验；
     - 联合启用 Phase 1 已证实有效的 **`endgame_min_player_cards=6` + `Critic` 未完解回退 + `kl_anchored (β=3.0~4.0)` + `B=32/64`**。
5. **C++ 残局精确求解器深化（[doudizhu_endpoint_endgame.hpp](../nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_endgame.hpp)）**
   - **根层先验排序**：允许传入策略先验顺序（对 `root` 候选按 `L4` 先验从高到低排），优先搜主线触发更早 Alpha-Beta 截断；
   - **必然压制短路（Dominance Pruning）**：在自由领出（`active_type == 0`）且手牌中存在两步内必然绝对压死清光的牌型（如对手最大单张低于己方单张且己方只剩 2 手牌），直接提前返回精确终局值；
   - **两阶段节点保护**：当 `tot ∈ [22, 24]` 节点紧张时，先用 `w=1.0`（纯胜负二值边界）快速锁定胜负手，再在剩余预算内精算炸弹倍率，目标将 `tot <= 24` 完解率从 `94.2%` 拉升至 **`>= 99%`**、`single_p95 < 500ms`。
   - **单测**：在 `nanopokerlib` + `pytest` 跑全量随机残局精确 minimax 一致性校验（`atol=1e-9`）。

### Phase 1.2 — 落地 Yomi 极速引擎（Y1–Y8）并训练 `L6` 专属 `Yomi 2.3 (19.44M)`（Colab `v5e-1` ~4–5h）

1. **先做 10 分钟 TPU 吞吐与精度对齐验证**（在 `v5e-1` 上验证 Y1–Y8）：
   - 核对长度分桶 RoPE 截断与满长 `177` 的前向/梯度等价性（误差 `< 1e-5`）；
   - 记录 5M 与 19M 的实测 `roots/s` 与 HBM 峰值，锁定最优 `--tpu-micro-batch-size` 与刷新周期。
2. **训练 `Yomi 2.3 (19.44M)`（`h=512, 6L, 8H, 2b + RTG`）**：
   - 使用 `L4_V2_DUAL` 冻结策略生成训练分布；
   - 采用 Streaming Epoch Refresh（每轮 200 万唯一 roots 训 2 epoch，共刷 6–8 轮 ≈ 2,500 万–3,200 万 root-steps，WSD 衰减 15%）；
   - 执行 [scripts/audit_yomi2.py](../scripts/audit_yomi2.py) 6 项严格审计（并新增在 `L4_V2_DUAL` 分布上的对照）；
   - **晋升门槛**：6/6 门禁全过，且 `val_nll < 0.220`（优于 `Yomi 2.2` 的 `0.2335`）、中局猜牌命中率 `>= 77%`、残局 `>= 84%`。

### Phase 1.3 — `L6 宗师` 独立门禁确认（Colab `v5e-1` ~40min）

- 在未见确认集 `seed=20269999` 跑 **4,096 局**（2,048 组镜像对）：
  1. `L6_V3 vs BASE_26411`（验收目标：WP **`>= 53.0%–54.0%`**，ADP **`>= +0.18`**）；
  2. `L6_V3 vs L5_V2_DUAL`（验收目标：WP **`>= 52.0%–54.0%`**，95% CI 下界 `> 50.5%`，对应相对 `L5` 净增 **`+15 ~ +30+ Elo`**，炸弹局率无异常膨胀）。

---

## 四、Step 2 落地计划：全 7 档平滑等距重排与双验收

确定 `L6_V3` 最终 Elo 后（假设落在 `1535–1545`），执行全 7 档精准对齐，确保 **`L0–L5` 全纯 CPU 毫秒级运行且每档间隔均匀**。

### Phase 2.1 — 角色不对称采样与“价值受限失误”护栏（`marvel/policy_controls.py`）

1. **角色不对称控制（消除低档“当农民太简单、当地主太难”的割裂感）**：
   - 在 `PolicyControlConfig` 中新增可选的 `landlord_min_prob_ratio` / `peasant_min_prob_ratio`（及对应 `action_temp`），默认 `None` 向后兼容；
   - 在 `L0–L3` 上对地主位略收紧（如 `0.85`）、对农民位略放松（如 `0.65`），使玩家在两个座位感受到的难度曲线重合。
2. **农民队友配桌护栏**：
   - 在 `tiers_manifest.json` 的 `table_pairing_rules` 中细化：玩家坐农民位时，队友 AI 自动采用该档“收紧版控制”（提高 `teammate_finish_pass_bias` + 禁止低概率随机失误），把难度差异集中在对手侧而非“坑队友”。

### Phase 2.2 — 同架构权重插值精准钉点（零训练，Colab `v5e-1` ~20min）

编写 `scripts/calibrate_tier_interpolation.py`（新脚本），利用已有蒸馏轨迹检查点（`runs/release_7tier_v2/stage3/` 与 `runs/release_7tier_p0_p2/` 中的同架构检查点，如无多点则快速补采 10 分钟稠密轨迹）：
- 对 `L0 / L1 / L2 / L3 / L4` 逐档在相邻检查点 $(\theta_A, \theta_B)$ 之间做 **二分搜索权重插值** $\theta(\alpha) = (1-\alpha)\theta_A + \alpha\theta_B$；
- 每档以 **目标等距 Elo（`1270 / 1315 / 1360 / 1405 / 1455`）± 3 Elo** 为收敛条件自动锁点：
  - `L0`（0.44 MiB）：钉 `~1270 Elo`（现有 V2 `1267.6` 已精准达标，几乎无需重训）；
  - `L1`（1.01 MiB）：从偏高的 `1367.5` 下调插值精准钉 `~1315 Elo`（彻底消除 `L0→L1` +100 Elo 断崖！）；
  - `L2`（2.78 MiB）：插值精准钉 `~1360 Elo`；
  - `L3`（7.34 MiB，`W=24` 或 `W=32`）：插值精准钉 `~1405 Elo`；
  - `L4`（7.34 MiB，全视野 `W=0, mask=none`，贪婪）：插值精准钉 `~1455–1470 Elo`（CPU 仅 **8.6 ms**！）；
  - `L5`（28.3 MiB 双权重 `L4_V2_DUAL`）：固定在 **`~1510–1512 Elo`**（CPU 仅 **14.0 ms**！）；
  - `L6`（宗师强搜完整体）：锁定在 **`~1535–1545+ Elo`**。

### Phase 2.3 — 双重终验与独立发版（`runs/release_7tier_v3/export/`）

1. **云端双验收（Colab `v5e-1` ~45min，随后立即关闭实例确认零活跃会话）**：
   - **完整 7 档循环赛 Elo 矩阵**（`L0–L5` + `BASE_26411` 全配对 1,024g/对 + `L6` 与 `L4/L5/BASE_26411` 配对 2,048–4,096g），检验相邻档位增量全部落在 **`+30 ~ +55 Elo`** 且严格单调；
   - **固定人类代理（`L3`）直线测试**：用 `L3` 分别坐地主/农民对阵 `L0–L6`，验证代理胜率单调平滑下降且单档内地主/农民体感落差可控；
   - **基础底线**：全 7 档 `OMW = 100.0%`，`L0` 对随机 `>= 94%`，`L1` 对随机 `>= 97%`。
2. **本地 4 核 CPU 终验与独立归档**：
   - 全部导出至独立目录 `runs/release_7tier_v3/export/`（`release_7tier_p0_p2` 与 `release_7tier_v2` 保持只读不动）；
   - 验证 `weights_only=True`、0 NaN/Inf、剪枝误差 `0.0`、IEEE FP32 KV-Cache `< 1e-6`、CPU 单步延迟零退化（`L0–L5` 全部 `4.6–14.5 ms`）、`validate_tiers_manifest_v2.py` 0 errors 及全量 `pytest` 通过；
   - 同步至 Google Drive 独立新目录 `doudizhu/release_7tier_v3/` 并更新报告。

---

## 五、资源预算与风险控制

| 阶段 | 主要内容 | 预计 Colab `v5e-1` 耗时 | 预计消耗 Compute Units (`3.43/h`) |
|---|---|---:|---:|
| Phase 1.1 | `L6` 搜索升级（双权重 + 粒子重加权 + Lookahead/minp6 + C++ 残局）消融验证 | ~1.5 h | ~5.1 |
| Phase 1.2 | Yomi Y1–Y8 吞吐基准 + 训练 `Yomi 2.3 (19.44M)` + 6 项审计 | ~4.5 h | ~15.4 |
| Phase 1.3 | `L6_V3` 4,096 局双对手确认门禁（vs `BASE` & vs `L5`） | ~0.8 h | ~2.7 |
| Phase 2.2–2.3 | `L0–L4` 权重插值钉点 + 全 7 档循环赛 Elo + 玩家代理直线验收 | ~1.2 h | ~4.1 |
| **合计** | 全链路（含心跳保活 + 增量落盘，结束后立刻 `colab stop`） | **~8.0 h** | **~27.4 CU**（账号余额 >1,700 CU，极充裕） |

**关键风险与兜底**：
- **若贝叶斯粒子重加权在某 $\tau_{\text{like}}$ 下造成有效粒子数坍缩**：通过消融网格 `tau_like ∈ {0.0, 0.3, 0.6}` + 最小权重地板保底，严格按配对门禁胜率择优，负收益项直接回退。
- **若 `Yomi 19M` 在 `v5e-1` 上 16 GiB HBM 紧张**：通过 Y1（流式逐块）+ `--tpu-micro-batch-size 128/256` + `bf16` 控制单块峰值显存 `< 8 GiB`，零 OOM 风险。
- **所有历史权重（V1 / V2）只读隔离**：任何阶段不达标均可秒级回退，零破坏性变更。
