# 任务清单：斗地主 P0–P2 多档难度体系升级（`L0–L6`）

> 实施计划：[tasks/plan.md](plan.md) ｜ 交付报告：[docs/difficulty_tiers_p0_p2_report.md](../docs/difficulty_tiers_p0_p2_report.md)

## Wave 0 & Wave 1：本机引擎与脚本改造

- [x] **Task 1：`marvel/policy_controls.py`**
  - 实现 `PolicyControlConfig`：1-ply 必赢硬兜底、安全边界内纯策略牌风偏置（`aggressive / balanced / conservative`）、搜索档 `persona -> win_reward_weight`（`0.0 / 0.5 / 0.85`）、以及支持 `seed` 复现的安全窗口受限采样。
  - 验证：`.venv/bin/pytest marvel/tests/test_policy_controls.py -v`
- [x] **Task 2：`marvel/eval/arena.py` 与 `scripts/eval_doudizhu_strength.py`**
  - 将 `PolicyControlConfig` 接入 `MarvelCheckpointPolicy`（默认无破坏性变更），新增非对称农民队友配桌评测模式。
  - 验证：`.venv/bin/pytest marvel/tests/test_arena_controls.py marvel/tests/test_difficulty_tiers_route_b_plus.py -v`
- [x] **Task 3：`kagami/connectors/marvel.py` 与 `scripts/eval_kagami_vs_marvel.py`**
  - 在 `MarvelModel` 与 `SingleProcessKagamiSearcher` 接入 `PolicyControlConfig`，补齐 `L5 (T2, B=8)` 与搜索牌风透传，新增跨路径逐手等价单测。
  - 验证：`.venv/bin/pytest kagami/tests/ -v`
- [x] **Task 4：`scripts/train_tier_l0_novice.sh` 与 `scripts/validate_tiers_manifest_v2.py`**
  - 新增 `L0` 蒸馏脚本（`h48/f64/2L/4H`, `discard_channel_mask_mode="all"`, `attention_window=4`）与 `tiers_manifest.json` v2 校验器及单测。
  - 验证：`.venv/bin/pytest marvel/tests/test_tiers_manifest_v2.py -v` & `bash -n scripts/train_tier_l0_novice.sh`
- [x] **Checkpoint 1**：本机 `marvel/tests/` + `kagami/tests/` 全通过，CPU 完成 `L1–L4` 控制开关与牌风冒烟。

## Wave 2：Colab TPU `v5e-1` 蒸馏与标定

- [x] **Task 5**：蒸馏并导出 `L0 萌新` `novice.pt`（`0.44 MiB`，vs `BASE_26411` `16.94%`，vs `RandomLegal` `96.34%`，OMW `100%`，遮罩不变性误差 `0.0`）。
- [x] **Task 6**：标定 `L1–L2` 安全窗口采样、`L4` 1-ply 兜底（OMW `92.48% → 100.00%`）、`L5 (T2, B=8)`（`52.05% / +0.1416`）、P2 牌风对比与非对称配桌实测。
- [x] **Task 7**：补跑 `L0` 跨档标定（`L1 vs L0 = 62.30%`）并停机确认 `No active sessions found`。
- [x] **Checkpoint 2**：全档 OMW `100%`、单调梯度达标、云端会话清零。

## Wave 3：组装、终验与归档

- [x] **Task 8**：组装 `runs/release_7tier_p0_p2/export/` 与 `tiers_manifest.json` v2（通过 `scripts/validate_tiers_manifest_v2.py` 校验，历史目录零修改）。
- [x] **Task 9**：本机 CPU 终验（`weights_only=True`、0 NaN/Inf、SHA-256、KV-Cache 误差 `< 1e-7`、7 档加载冒烟）、全仓单测（`136 passed, 1 skipped`）、交付报告完成并同步至 Google Drive `doudizhu/release_7tier_p0_p2/`（`1p1HyTKuYm01PbQhENEociqgMHMnIOw5F`）。
