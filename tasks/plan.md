# 实施计划：斗地主 P0–P2 多档难度体系升级（`L0–L6`）

> **状态**：已完成（2026-12-15）。实测与交付记录见 [docs/difficulty_tiers_p0_p2_report.md](../docs/difficulty_tiers_p0_p2_report.md)，执行清单见 [tasks/todo.md](todo.md)。

## 目标与范围

在不封装业务层微服务、不修改既有 `L1–L3` / `policy.pt` / `yomi.pt` 权重的前提下，完成引擎推理控制改造、`L0 萌新` 蒸馏、`L5` 升级为 `T2` 轻量混合搜索、AI 牌风预设及声明式配桌/DDA 规则，向后兼容旧 `L1–L6` 编号并输出独立 7 档发行目录与 `tiers_manifest.json` v2。

## 架构决策

- **共享控制内核放 `marvel/policy_controls.py`**：仓库依赖方向为 `kagami -> marvel`，控制逻辑放在 `marvel` 避免循环依赖，供批量评测（`marvel/eval/arena.py`）与单步/搜索推理（`kagami/connectors/marvel.py`、`scripts/eval_kagami_vs_marvel.py`）共用。
- **动作后处理顺序**：`1-ply 必赢兜底（硬约束） -> 纯策略牌风偏置（安全边界内） -> 安全窗口受限采样（p >= min_prob_ratio * p_max 且 top_k 内，支持 seed 复现）`。
- **搜索档牌风映射**：`L5 (T2)` / `L6 (T3)` 的 `persona` 映射到 `win_reward_weight`（`aggressive=0.0` / `balanced=0.5` / `conservative=0.85`）。
- **声明式配桌与 DDA**：`table_pairing_rules` 与 `dda_rules` 写入 `tiers_manifest.json` v2，仓库仅在评测中验证非对称农民队友组合，不引入有状态业务调度器。
- **历史归档只读**：所有新产物写入 `runs/release_7tier_p0_p2/`，不修改旧目录。

## 执行波次与依赖

```mermaid
flowchart TD
    T1["Task 1 [Wave 0]: marvel/policy_controls.py"]
    T4["Task 4 [Wave 0/1]: L0 蒸馏脚本 + manifest v2 校验器"]
    T2["Task 2 [Wave 1]: 接入 arena.py + 非对称配桌"]
    T3["Task 3 [Wave 1]: 接入 kagami + L5(T2)/搜索牌风"]
    CP1{{"Checkpoint 1: 本机全套单测 + CPU 冒烟"}}
    T5["Task 5 [Wave 2]: 云端蒸馏 L0 导出 novice.pt"]
    T6["Task 6 [Wave 2]: 云端标定 L1-L2/L4/L5/P2"]
    T7["Task 7 [Wave 2]: L0 跨档标定 + 停机"]
    CP2{{"Checkpoint 2: 门控通过 + 云端已停"}}
    T8["Task 8 [Wave 3]: 组装 7 档发行包 + manifest v2"]
    T9["Task 9 [Wave 3]: 本机 CPU 终验 + 报告"]

    T1 --> T2 & T3
    T2 & T3 & T4 --> CP1
    CP1 --> T5 & T6
    T5 --> T7
    T6 & T7 --> CP2 --> T8 --> T9
```

## 任务状态

- [x] **Task 1**：实现共享推理控制核心 `marvel/policy_controls.py`
- [x] **Task 2**：接入批量评测 `marvel/eval/arena.py` 与非对称配桌评测
- [x] **Task 3**：接入单步/搜索链路 `kagami/connectors/marvel.py` 与 `scripts/eval_kagami_vs_marvel.py`
- [x] **Task 4**：准备 `L0 萌新` 蒸馏脚本与 `tiers_manifest.json` v2 校验器
- [x] **Checkpoint 1**：本机单测与 CPU 冒烟通过
- [x] **Task 5**：Colab TPU `v5e-1` 蒸馏 `L0 萌新` 并筛选导出 `novice.pt`（`0.44 MiB`）
- [x] **Task 6**：云端标定 `L1–L2` 采样、`L4` 兜底、`L5 (T2)`、P2 牌风与非对称配桌
- [x] **Task 7**：云端补跑 `L0` 跨档标定并停机回收
- [x] **Checkpoint 2**：全档 OMW `100%`、`L0` 落入 15–20%、`L5 > L4` ADP、云端会话已停
- [x] **Task 8**：组装 `runs/release_7tier_p0_p2/export/` 与 `tiers_manifest.json` v2
- [x] **Task 9**：本机 CPU 终验、全仓回归（`136 passed`）、报告输出并同步至 Google Drive

## 主要风险与处理

| 风险 | 对策 |
|---|---|
| `L0` 单次蒸馏未落入 15%–20% | 密集保存多步 ckpt（`iter 15..100`）择优；必要时调 `teacher_temp` 二次微调 |
| `L1–L2` 采样导致胜率偏离或重叠 | 先小样本扫 `min_prob_ratio`，控制胜率漂移 `≤ 1.5%` 后再跑 4,096 局 |
| `arena.py` 与 `kagami` 兜底/牌风行为不一致 | 统一调用 `marvel/policy_controls.py`，单测逐手验证等价性 |
| 云端算力空转 | 本机测试通过再上云；完成后立即停机确认 |
