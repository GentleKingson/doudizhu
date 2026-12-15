# Task Checklist: `doudizhu` P0–P2 多档难度体系升级（`L0–L6`）

> 对应实施计划：[tasks/plan.md](file:///home/ubuntu/doudizhu/tasks/plan.md)

---

## Wave 0 & Wave 1：本机代码与脚本改造

### Task 1: 实现共享推理控制核心 `marvel/policy_controls.py`
**Execution:** Wave 0（串行打底；与 Task 4 可并行）  
**Description:** 在 `marvel/policy_controls.py` 中实现统一的 `PolicyControlConfig` 与纯函数动作后处理管线，涵盖 1-ply 一手必赢硬兜底、受安全边界保护的纯策略牌风偏置（`aggressive / balanced / conservative`）、搜索档牌风到 `win_reward_weight` 的映射，以及受必赢兜底硬约束的安全窗口受限随机采样（支持显式 `rng`/seed 复现）。

**Acceptance criteria:**
- [x] 当任意合法动作出牌张数等于当前手牌数时，无论采样温度或牌风设置如何，`force_one_move_win=True` 100% 选择必赢动作。
- [x] `bounded_regret` 采样仅从满足 `p >= min_prob_ratio * p_max` 且在 `top_k` 内的候选中抽取，相同 `seed` 100% 可复现；`deterministic=True` / `greedy` 模式与原 `argmax` 比特级等价。
- [x] 纯策略牌风偏置受安全边界限制，不覆盖 1-ply 必赢且在单测中能可测地调节炸弹/PASS 倾向；搜索牌风映射输出 `aggressive=0.0 / balanced=0.5 / conservative=0.85`。

**Verification:**
- [x] Tests pass: `/home/ubuntu/doudizhu/.venv/bin/pytest marvel/tests/test_policy_controls.py -v`
- [x] Manual check: 构造“剩一手必赢但原 logits 偏 PASS”的边界用例，确认兜底生效。

**Dependencies:** None  
**Files likely touched:**
- `marvel/policy_controls.py`
- `marvel/tests/test_policy_controls.py`

**Estimated scope:** Small (2 files)

---

### Task 2: 接入批量评测链路 `marvel/eval/arena.py` 与非对称配桌评测
**Execution:** Wave 1（并行支线 A，与 Task 3 并行）  
**Description:** 将 `PolicyControlConfig` 注入 `MarvelCheckpointPolicy` 与 `scripts/eval_doudizhu_strength.py`，支持批量千局评测下统计 OMW、炸弹率与受控采样多样性；并在 arena 评测中新增“非对称农民队友”配桌模式（地主、农民1、农民2 可分别绑定不同档位策略），用于定量验证 P2 防“猪队友”策略。

**Acceptance criteria:**
- [x] `MarvelCheckpointPolicy` 默认不传 `policy_controls` 时与历史行为 100% 兼容（零破坏性变更）。
- [x] 传入 `force_one_move_win=True`、`bounded_regret`、`persona` 后可在批量评测中生效并正确汇总 `one_move_win_rate`、`bomb_game_rate` 与动作分布指标。
- [x] 新增非对称配桌评测入口（支持指定地主/农民A/农民B 三个独立策略并镜像轮换评测），有独立单测覆盖。

**Verification:**
- [x] Tests pass: `/home/ubuntu/doudizhu/.venv/bin/pytest marvel/tests/test_arena_controls.py marvel/tests/test_difficulty_tiers_route_b_plus.py -v`
- [x] Manual check: 本机 CPU 对 `L4 (policy.pt)` 跑 16 局对比测试，确认开启 `force_one_move_win=True` 后 OMW = `100%`。

**Dependencies:** Task 1  
**Files likely touched:**
- `marvel/eval/arena.py`
- `scripts/eval_doudizhu_strength.py`
- `marvel/tests/test_arena_controls.py`

**Estimated scope:** Medium (3 files)

---

### Task 3: 接入单步推理与搜索链路 `kagami/connectors/marvel.py` 与 `eval_kagami_vs_marvel.py`
**Execution:** Wave 1（并行支线 B，与 Task 2 并行）  
**Description:** 在 `MarvelModel`（纯策略单步推理）与 `SingleProcessKagamiSearcher`（`L5 T2` / `L6 T3` 搜索推理）中接入 `PolicyControlConfig`，支持 1-ply 必赢兜底、安全窗口采样与 `persona` 预设（搜索档自动映射到 `win_reward_weight`），并补齐 `L5 (T2)`（`hybrid` + `search_budget=8`）参数透传与跨路径等价性测试。

**Acceptance criteria:**
- [x] `MarvelModel` + `PendingPolicyQueryService` 与 `MarvelCheckpointPolicy` 在相同 infoset 与配置下输出完全一致的动作与兜底结果。
- [x] `SingleProcessKagamiSearcher` 支持 `force_one_move_win` 与 `persona` 预设，且不破坏现有 `T0/T1/T3` 评测 CLI 与默认参数。
- [x] 新增 `L5 (T2)` 配置冒烟通过，既有 `kagami/tests/` 全绿。

**Verification:**
- [x] Tests pass: `/home/ubuntu/doudizhu/.venv/bin/pytest kagami/tests/ -v`
- [x] Manual check: 本机 CPU 验证 `L4` 单步推理与 `L5` 残局/混合分支在必赢残局 100% 出必赢牌。

**Dependencies:** Task 1  
**Files likely touched:**
- `kagami/connectors/marvel.py`
- `scripts/eval_kagami_vs_marvel.py`
- `kagami/tests/test_kagami_policy_controls.py`

**Estimated scope:** Medium (3 files)

---

### Task 4: 准备 `L0 萌新` 蒸馏脚本与 `tiers_manifest.json` v2 Schema 校验器
**Execution:** Wave 0/1（并行支线 C，可与 Task 1–3 全程并行）  
**Description:** 参照现有 `L1–L3` 蒸馏脚本编写 `L0 萌新` 蒸馏与多 checkpoint 筛选脚本（`discard_channel_mask_mode="all"`、`attention_window=4`、超轻架构 `h48/f64/2L/4H`、保留 `--correct-teacher-one-move-win`），同时编写 `tiers_manifest.json` v2 Schema 校验器（覆盖 `L0–L6`、`policy_controls`、`personas`、`table_pairing_rules`、`dda_rules`）。

**Acceptance criteria:**
- [x] `L0` 蒸馏脚本支持干跑/参数检查且包含多步 checkpoint 保存（`iter 15/30/50/75/100`）与 `extract_light_checkpoint.py` 导出流程。
- [x] `validate_tiers_manifest_v2.py` 可严格校验 7 档文件存在性、SHA-256、新增 P0/P2 字段合法性，并对非法配置返回非零退出码。
- [x] 有对应单测覆盖合法与非法 manifest 用例。

**Verification:**
- [x] Tests pass: `/home/ubuntu/doudizhu/.venv/bin/pytest marvel/tests/test_tiers_manifest_v2.py -v`
- [x] Manual check: `bash -n scripts/train_tier_l0_novice.sh` 语法检查通过。

**Dependencies:** None（字段命名在 Checkpoint 1 前与 Task 1 对齐）  
**Files likely touched:**
- `scripts/train_tier_l0_novice.sh`
- `scripts/validate_tiers_manifest_v2.py`
- `marvel/tests/test_tiers_manifest_v2.py`

**Estimated scope:** Medium (3 files)

---

## Checkpoint 1: 本机代码与单测关口（上云前必过）
- [x] 全仓本机单测通过：`/home/ubuntu/doudizhu/.venv/bin/pytest marvel/tests/ kagami/tests/ -v`
- [x] 本机 CPU 冒烟通过：`L1–L4` 兜底、安全窗口采样、seed 复现、3 种牌风切换均无报错
- [x] 与用户确认云端算力选择（4×4090 vs Colab TPU）后再启动云端实例

---

## Wave 2：云端蒸馏与千局标定

### Task 5: 云端蒸馏 `L0 萌新` 并筛选导出 `novice.pt`
**Execution:** Wave 2（云端并行 A，与 Task 6 可同时运行）  
**Description:** 在云端 GPU/TPU 上以 `p2b_ei_champ_swa3_soup.pt` 为 Teacher 跑 `L0 萌新` 在线蒸馏，在保存的多步 checkpoint 中筛选出 vs `BASE_26411` 精确落在 `15%–20%`、vs `RandomLegal > 90%`、`OMW = 100%` 的最佳权重，导出轻量 `novice.pt`（`< 1 MiB`，`weights_only=True`）。

**Acceptance criteria:**
- [x] 选定 checkpoint 满足 `15% <= role_avg_wp_vs_base <= 20%`、`role_avg_wp_vs_random >= 90%`、`one_move_win_rate == 100%`。
- [x] 导出的 `novice.pt` 体积 `<= 1.0 MiB`，与全量 ckpt 前向 logits 误差 `0.0`，`discard_channel_mask_invariance_diff == 0.0`。

**Verification:**
- [x] 云端筛选汇总 JSON 与日志回传本地；导出校验 0 NaN/Inf。

**Dependencies:** Checkpoint 1 (Task 4)  
**Files likely touched:**
- `runs/release_7tier_p0_p2/l0_novice/*`（产物目录，非源码）

**Estimated scope:** Small (cloud run + artifact export)

---

### Task 6: 云端标定既有权重升级项（`L1–L2` 采样、`L4` 兜底、`L5 T2`、P2 实测）
**Execution:** Wave 2（云端并行 B，与 Task 5 可同时运行；4×4090 上可再按卡并行）  
**Description:** 利用本地已齐全的既有权重（`beginner.pt`, `casual.pt`, `intermediate.pt`, `policy.pt`, `yomi.pt`, `ckpt_26411.pt`）执行千局标定：调优并锁定 `L1–L2` 安全窗口采样参数，确认 `L4` 1-ply 兜底后 OMW 达 `100%`，标定 `L5 (T2, B=8)` vs `BASE_26411`（4,096g），并跑完 AI 牌风对比与非对称防猪队友配桌对比。

**Acceptance criteria:**
- [x] `L1/L2` 开启默认安全窗口采样后 OMW = `100%`、相对原贪心基准胜率漂移可控且仍保持清晰递增梯度。
- [x] `L4` 开启 1-ply 兜底后 4,096 局 OMW = **`100.00%`**（修复原 `92.48%` 倒挂），WP/ADP 不低于原 `51.23% / +0.0711`。
- [x] `L5 (T2, B=8)` 4,096 局 vs `BASE_26411` 在 ADP 上显著高于 `L4`，且单步延迟显著低于 `L6 (T3)`。
- [x] 产出 P2 牌风对比（`aggressive / balanced / conservative`）与非对称农民队友配桌实测 JSON。

**Verification:**
- [x] 所有评测 JSON 回传本地并记录固定 seed（`20269999`）与 95% CI。

**Dependencies:** Checkpoint 1 (Task 2, Task 3)  
**Files likely touched:**
- `runs/release_7tier_p0_p2/evals/*`（产物目录，非源码）

**Estimated scope:** Medium (cloud eval batch)

---

### Task 7: 云端补跑 `L0` 跨档标定并回收云端实例
**Execution:** Wave 2 收口（串行于 Task 5）  
**Description:** `novice.pt` 锁定后，在云端补跑 `L0`（默认开启安全窗口采样）对 `BASE_26411`（4,096g）、对 `RandomLegal`（2,048g）、`L1 vs L0`（2,048g）以及 `L0` 参与的非对称配桌实测；所有结果回传本地后立即关停云端实例并核验终态。

**Acceptance criteria:**
- [x] `L0` 完整 4,096g / 2,048g 评测 JSON 与 `L1 vs L0` 跨档胜率回传本地。
- [x] `L1 vs L0` 胜率呈明显优势（预期 `>= 58%`），与 `L0 → L1 → L2 → L3 → L4 → L5 → L6` 单调递进一致。
- [x] 云端实例确认停止（无计费残留）。

**Verification:**
- [x] 检查云端控制面状态为 `Stopped` / `No active sessions found`。

**Dependencies:** Task 5, Task 2  
**Files likely touched:**
- `runs/release_7tier_p0_p2/evals/*`

**Estimated scope:** Small (cloud eval + shutdown)

---

## Checkpoint 2: 云端数据与门控关口
- [x] 所有标定 JSON 齐全且通过 `L0` 胜率区间、全档 OMW = `100%`、`L5 > L4` ADP 门控
- [x] 核实云端算力已完全停止

---

## Wave 3：发行包组装与本机终验

### Task 8: 组装新版 7 档发行包与 `tiers_manifest.json` v2
**Execution:** Wave 3（串行）  
**Description:** 在独立新目录 `runs/release_7tier_p0_p2/export/` 组装 7 档权重（`novice.pt` + 只读复用原 5 个权重文件）、生成新版 `tiers_manifest.json`（含 `L0–L6` 完整标定指标、SHA-256、`policy_controls`、`personas`、`table_pairing_rules`、`dda_rules`）及精简加载说明 `README.md`，不改动历史归档目录。

**Acceptance criteria:**
- [x] `runs/release_7tier_p0_p2/export/tiers_manifest.json` 通过 `scripts/validate_tiers_manifest_v2.py` 零告警校验。
- [x] 既有 `runs/compshare_4x4090_p2b_difficulty_tiers/` 与 `runs/compshare_4x4090_p2b_yomi21_release/` 内所有既有文件 SHA-256 未发生任何变更。

**Verification:**
- [x] Run: `/home/ubuntu/doudizhu/.venv/bin/python scripts/validate_tiers_manifest_v2.py runs/release_7tier_p0_p2/export/tiers_manifest.json`

**Dependencies:** Checkpoint 2 (Task 6, Task 7)  
**Files likely touched:**
- `runs/release_7tier_p0_p2/export/tiers_manifest.json`
- `runs/release_7tier_p0_p2/export/README.md`
- `scripts/build_tiers_manifest_v2.py`

**Estimated scope:** Medium (3 files)

---

### Task 9: 本机 CPU 终验、全仓回归与交付报告
**Execution:** Wave 3（串行收尾）  
**Description:** 在本机 4 核 CPU 对 `runs/release_7tier_p0_p2/` 执行端到端终验（`weights_only=True`、0 NaN/Inf、SHA-256、KV-Cache FP32 误差、`L0–L6` 冒烟含必赢兜底/seed 复现/牌风切换），运行全仓库 `pytest` 回归，并撰写交付报告 `docs/difficulty_tiers_p0_p2_report.md`。

**Acceptance criteria:**
- [x] 7 档全部通过 `weights_only=True`、0 NaN/Inf、SHA-256、CPU 冒烟与全仓 `pytest` 回归。
- [x] 交付报告完整汇总 `L0–L6` 实测表、P0 必赢/采样收益、P2 牌风与配桌数据，以及云端耗时/复现命令。

**Verification:**
- [x] Tests pass: `/home/ubuntu/doudizhu/.venv/bin/pytest marvel/tests/ kagami/tests/ -v`
- [x] Manual check: 本机 CPU 跑通 `README.md` 中的 7 档一键加载示例代码。

**Dependencies:** Task 8  
**Files likely touched:**
- `docs/difficulty_tiers_p0_p2_report.md`
- `runs/release_7tier_p0_p2/stage_cpu_verify.json`

**Estimated scope:** Small (2 files)

---

## Checkpoint 3: 最终完成确认
- [x] 全部 9 项任务验收条件达成
- [x] 汇报给用户并确认是否需要将新版 7 档发行包同步上传至 Google Drive 新目录（已同步至 `doudizhu/release_7tier_p0_p2/`，`1p1HyTKuYm01PbQhENEociqgMHMnIOw5F`）
