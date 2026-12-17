# 架构与推理运行时说明

本文记录评测入口、搜索引擎、共享推理控制及双权重路由的实际代码契约，不重复安装和训练命令。

## 评测运行时与权重定位

`evaluations.run` 采用主进程加 Socket Worker 模式（`evaluations.core.socket_worker`）：主进程负责批量发牌、汇总和写日志，每个 Agent 在独立子进程里运行。

接受的 Agent 规格：

- 外部基线：`perfectdou`、`douzero`、`fpdou`
- 纯策略：`marvel=<policy_checkpoint>[?action_temp=...]`
- 搜索：`marvel@yomi=<policy_checkpoint>@<belief_checkpoint>[?routine=local-subgame|update-equiv&search_beta=...&search_budget=...&search_floor=...]`

权重定位器经 `CheckpointStore.resolve_checkpoint_file_path(...)` 解析，支持本地路径和 `wandb:<entity>/<project>/<run_id>[:<iteration>]`。

由于单芯片 Colab TPU 存在设备进程独占锁，TPU 评测不走多进程 Socket 架构，统一用单进程脚本 `scripts/eval_doudizhu_strength.py`（纯策略与推理控制）和 `scripts/eval_kagami_vs_marvel.py`（单卡或多卡搜索）。

## 搜索引擎（`kagami/search/`）

仓库里存在两类搜索入口：

1. Socket 评测专用（`kagami/search/routines.py`）：
   - `local-subgame`：采样 Yomi 粒子，用 `CentralCritic` 评估叶子节点并执行先验锚定 PCFR（`default_local_search_floor(B) = min(16, B)`）。
   - `update-equiv`：旧版 rollout 近似更新（`pi_new(a) ∝ pi_old(a) * exp(search_beta * q(a))`）。
2. 单进程评测与线上 `L6` 引擎（`scripts/eval_kagami_vs_marvel.py`、`cpp_inference/python/ddz_ggml_l6.py`）：
   - `hybrid`：当前 V3 `L6` 默认路线。中局运行 `D=1` 锐化 `critic-lookahead`（`child_policy_temp=0.4`、`B=16`、`max_actions=6`），进入残局阈值（总余牌 `<= 24` 或任一家余牌 `<= 6`）切换为 `endgame-exact`（`B=32`、`beta=4.0`、`kl_anchored`，超节点预算时回退 `CentralCritic`）。全流程支持 `top1` 触发门控、`max_wall_ms` 硬超时回退 `L5` 和共享父前缀 KV-Cache 复用。
   - `endgame-exact`：调用多线程 C++ 两队零和 PVS Alpha-Beta 求解器（`nanopokerlib.doudizhu.solve_endgame_histories`），内置 `TT_SIZE = 2^19` 置换表、2-slot Killer Move 和两手必胜压制短路（Dominance Pruning），聚合方式可选 `kl_anchored` 或 `expected`。
   - `critic-lookahead`：对称多步 Critic 前瞻（`kagami/search/symmetric_lookahead.py`），支持粒子批去重与子节点策略温度锐化。
   - `rollout-crn`：同随机种子（CRN）决定化模拟 rollout，支持贪心去重与 `greedy_q` / KL 锚定选择。

`L5` 及 `L6` 根节点支持按座位分流双权重：地主（`player_id == 0`）走 `policy_landlord`，农民（`player_id in {1, 2}`）走 `policy_peasant`。Python 侧实现为 `kagami/connectors/marvel.py` 中的 `DualRoleMarvelModel`，C++ 侧在 `cpp_inference/src/c_api.cpp` 和 `pybind_module.cpp` 中维持双 Runner 同步推进。

## 策略推理控制（`marvel/policy_controls.py`）

推理控制在不改训练权重的前提下约束出牌行为，供批量评测（`marvel/eval/arena.py`）、Python 单步/搜索（`kagami/connectors/marvel.py`）和 C++ 引擎（`cpp_inference/src/policy_control.cpp`）三方共用同一语义。

`PolicyControlConfig` 实际字段如下：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `force_one_move_win` | `True` | 1-ply 必赢硬兜底，有合法一手出完动作时屏蔽其余动作 |
| `sampling_mode` | `"greedy"` | `"greedy"` 或 `"bounded_regret"`（在 `top_k` 且 `p >= min_prob_ratio * p_max` 内采样） |
| `min_prob_ratio` / `top_k` / `action_temp` | `0.75` / `3` / `1.0` | 受限采样窗口与温度 |
| `landlord_min_prob_ratio` / `peasant_min_prob_ratio` | `None` | 按地主/农民分别覆盖 `min_prob_ratio` |
| `landlord_action_temp` / `peasant_action_temp` | `None` | 按地主/农民分别覆盖 `action_temp` |
| `persona` | `"balanced"` | `"balanced"` / `"aggressive"` / `"conservative"` |
| `persona_bomb_logit_delta` / `persona_pass_logit_delta` | `None` | 手动覆盖牌风对炸弹和 PASS 的 logit 偏移（默认 `±0.35` / `∓0.20`） |
| `persona_max_prob_drop_ratio` | `0.50` | 仅对满足 `p >= ratio * p_max` 的候选施加偏置，防止选出低质量动作 |
| `teammate_finish_pass_bias` | `0.0` | 农民队友剩余 `<= 2` 张时，在安全概率带内抬高 PASS 权重 |
| `endgame_greedy_self_cards` | `0` | 己方手牌数不大于该阈值时强制切回贪心 |
| `no_random_bomb_in_sampling` | `False` | `bounded_regret` 采样窗口中剔除非 top-1 的炸弹候选 |

动作后处理按固定顺序执行：

1. 非法动作清零并重归一化。
2. 若开启 `force_one_move_win` 且存在直接清光手牌的合法提交动作，直接锁定必赢动作并跳过后续偏置与采样。
3. 在 `persona_max_prob_drop_ratio` 定义的安全概率带内，叠加牌风（炸弹/PASS）和队友报单让牌的 logit 偏移。
4. 按 `sampling_mode` 执行贪心或受限采样；若触发 `endgame_greedy_self_cards` 则退回贪心，若开启 `no_random_bomb_in_sampling` 则从随机候选中移除非 top-1 炸弹。

搜索档（`L6`）不走纯策略 logit 偏置；`resolve_search_persona_win_weight` 直接将 `persona` 映射到效用函数 `u(r; w) = (1 - w)·r + w·sign(r)·(2, 1, 1)` 的胜负权重 `w`：`aggressive = 0.0`、`balanced = 0.5`、`conservative = 0.85`。

七档发版的具体配置与 `tiers_manifest.json` Schema v2 见 [difficulty_tiers.md](difficulty_tiers.md)。
