# Implementation Plan: `doudizhu` P0–P2 多档游戏难度体系升级（`L0–L6`）

## Overview

基于已确认的改造意图，在**不封装业务层 SDK/微服务、不动既有 `L1–L3` / `policy.pt` / `yomi.pt` 权重文件**的前提下，完成引擎核心改造、新权重 `L0 萌新` 蒸馏、`L5` 升级为 `T2` 轻量混合搜索、AI 牌风预设与声明式配桌/DDA 规则落地，最终交付向后兼容旧 `L1–L6` 编号的 **7 档（`L0–L6`）** 发行包、新版 `tiers_manifest.json` 及完整实测报告。

## Architecture Decisions

- **共享控制内核放 `marvel/policy_controls.py`（零循环依赖）**：代码库依赖方向为 `kagami -> marvel`（`marvel` 不依赖 `kagami`）。将 1-ply 一手必赢兜底、安全窗口受限采样与纯策略牌风偏置封装在 `marvel/policy_controls.py`，可同时被批量评测链路（`marvel/eval/arena.py`）和单步推理/搜索链路（`kagami/connectors/marvel.py`、`scripts/eval_kagami_vs_marvel.py`）共用，确保训练评测与实际推理 100% 行为一致。
- **动作后处理严格顺序**：`1-ply 必赢兜底（硬约束） -> 牌风安全偏置（受限 delta） -> 安全窗口受限采样（仅在 p >= min_prob_ratio * p_max 且 top_k 内按 seed 采样）`。任何采样与风格偏置都绝不能破坏必赢最后一手。
- **搜索档牌风映射**：`L5 (T2)` / `L6 (T3)` 的 `persona` 直接映射到现有搜索参数 `win_reward_weight`（`aggressive=0.0` / `balanced=0.5` / `conservative=0.85`），零权重重训。
- **非对称配桌与 DDA 保持声明式**：在 `tiers_manifest.json` 中固化 `table_pairing_rules` 与 `dda_rules`，仅在评测脚本中支持“地主 vs (农民A, 农民B)”非对称组合验证，不在本仓库引入有状态业务调度器。
- **历史归档只读保护**：所有新产物输出到独立新目录（如 `runs/release_7tier_p0_p2/`），不修改 `runs/compshare_4x4090_p2b_difficulty_tiers/` 与 `runs/compshare_4x4090_p2b_yomi21_release/` 原文件。

## Dependency Graph & Serial vs. Parallel Execution Waves

```mermaid
flowchart TD
    T1["Task 1 [Wave 0 - 串行打底]<br/>marvel/policy_controls.py 核心"]
    T4["Task 4 [Wave 0/1 - 可提前并行]<br/>L0 蒸馏脚本 + manifest v2 Schema"]

    T2["Task 2 [Wave 1 - 并行 A]<br/>接入 marvel/eval/arena.py<br/>+ 非对称配桌评测"]
    T3["Task 3 [Wave 1 - 并行 B]<br/>接入 kagami/connectors/marvel.py<br/>+ L5(T2)/搜索牌风"]

    CP1{{"Checkpoint 1<br/>本机全套单测 + CPU 烟雾全绿"}}

    T5["Task 5 [Wave 2 - 云端并行 A]<br/>云端蒸馏 L0 萌新 + 筛选导出 novice.pt"]
    T6["Task 6 [Wave 2 - 云端并行 B]<br/>云端标定现有权重<br/>L1-L2采样 / L4兜底 / L5(T2) / P2实测"]

    T7["Task 7 [Wave 2 - 串行收口]<br/>云端补跑 L0 跨档标定 + 停机回收"]

    CP2{{"Checkpoint 2<br/>门控全绿 + 云端实例已停"}}

    T8["Task 8 [Wave 3 - 串行]<br/>组装 7 档发行包 + manifest v2"]
    T9["Task 9 [Wave 3 - 串行]<br/>本机 CPU 终验 + 全仓回归 + 报告"]

    T1 --> T2
    T1 --> T3
    T2 --> CP1
    T3 --> CP1
    T4 --> CP1
    CP1 --> T5
    CP1 --> T6
    T5 --> T7
    T7 --> CP2
    T6 --> CP2
    CP2 --> T8
    T8 --> T9
```

### 串行 vs. 并行判定总结

| 阶段 | 任务 | 执行方式 | 原因 |
|---|---|---|---|
| **Wave 0** | Task 1（内核） & Task 4（脚本/Schema） | **可并行** | Task 4 仅准备蒸馏配方和 Schema 草案，与 Task 1 无代码冲突 |
| **Wave 1** | Task 2（`marvel/arena`） & Task 3（`kagami/search`） | **强依赖 Task 1（串行于 Wave 0），Task 2 与 Task 3 彼此可并行** | 两者共享 Task 1 契约，但改动文件集完全正交 |
| **Gate** | Checkpoint 1 | **强制串行汇聚** | 必须在本机 4 核 CPU 跑通全部单测与冒烟后再开云端算力，避免上云排障烧费用 |
| **Wave 2** | Task 5（`L0` 蒸馏） & Task 6（已有权重标定） | **可并行（甚至 4×4090 同机 4 卡并行）** | Task 6 全用本地既有权重，不依赖 `novice.pt`；`L0` 网络极小（`h48/f64`），单卡即可 ~5-8 分钟完成 |
| **Wave 2 收口** | Task 7（`L0` 跨档标定） | **串行于 Task 5** | 必须等 `novice.pt` 选定后才能跑 `L0 vs BASE`、`L1 vs L0` 与 `L0` 配桌实测 |
| **Wave 3** | Task 8（打包） → Task 9（终验与报告） | **严格串行** | 打包依赖全部标定 JSON；终验依赖最终发行包落盘 |

## Task List

### Wave 0 & Wave 1: 本机引擎与脚本改造
- [ ] Task 1: 实现共享推理控制核心 `marvel/policy_controls.py`（1-ply 必赢兜底 + 安全窗口采样 + 牌风偏置）
- [ ] Task 2: 接入批量评测链路 `marvel/eval/arena.py` 与非对称配桌评测支持
- [ ] Task 3: 接入单步推理与搜索链路 `kagami/connectors/marvel.py` 与 `scripts/eval_kagami_vs_marvel.py`（含 `L5 T2` 与搜索牌风）
- [ ] Task 4: 准备 `L0 萌新` 蒸馏脚本与 `tiers_manifest.json` v2 Schema 校验器

### Checkpoint 1: 本机代码关口（上云前必过）
- [ ] 本机 `pytest` 全部通过（既有测试 + 新增控制/等价性单测）
- [ ] 本机 CPU 完成 `L1–L4` 控制开关、必赢兜底、seed 可复现与牌风冒烟

### Wave 2: 云端蒸馏与千局标定
- [ ] Task 5: 云端蒸馏 `L0 萌新` 并筛选导出 `novice.pt`
- [ ] Task 6: 云端标定既有权重升级项（`L1–L2` 采样、`L4` 兜底、`L5 T2`、P2 牌风与非对称配桌）
- [ ] Task 7: 云端补跑 `L0` 跨档标定（`L0 vs BASE` / `L0 vs Random` / `L1 vs L0`）并确认停机回收

### Checkpoint 2: 云端数据关口
- [ ] `L0` 精确落入 `15%–20%` vs `BASE_26411` 且 OMW = `100%`
- [ ] 全档 `L0–L6` OMW = `100%`、`L5 (T2)` ADP 显著高于 `L4`、7 档梯度单调清晰
- [ ] 云端实例状态确认已停止

### Wave 3: 发行包组装与终验
- [ ] Task 8: 组装新版 7 档发行目录与 `tiers_manifest.json` v2（只读复用既有权重，不覆盖旧归档）
- [ ] Task 9: 本机 CPU 全量终验（`weights_only=True`、SHA-256、KV-Cache 误差、7 档冒烟、全仓 `pytest`）并输出交付报告

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| `L0` 蒸馏一次没正好落在 `15%–20%` vs `BASE`（偏强或偏弱） | Medium | 一次训练密集保存 `iter 15/30/50/75/100` 多个 ckpt 择优；若仍偏强，利用 `discard_channel_mask_mode="all"` + `attention_window=4` + `teacher_temp=2.2~2.8` 快速二次微调（单次仅 ~5 分钟） |
| `L1–L2` 开启安全窗口采样后胜率掉落过多导致与相邻档重叠 | Medium | 先在云端用 512 局快速扫 `min_prob_ratio`（如 `0.65 / 0.75 / 0.85`），锁定胜率漂移 `<= 1.5%` 且动作多样性显著的甜点参数后再跑 4,096 局正式标定 |
| `arena.py` 与 `kagami` 两条路径的 1-ply 必赢判定或炸弹识别出现细微差异 | High | 全部统一调用 `marvel/policy_controls.py`，并在 Task 3 中新增跨路径逐手等价性单测（对比相同 infoset 下两者输出动作与 logits 100% 一致） |
| 云端机时浪费或忘记关机 | High | 严格卡住 Checkpoint 1（本机全绿才上云）；Wave 2 将 Task 5 与 Task 6 合并在同一云端会话内并行跑完，拉回数据后立即执行停机核验 |

## Open Questions

- 云端 Wave 2 优先使用 **CompShare 4×RTX 4090**（最适合同机 4 卡并行跑完 `L0` 蒸馏 + `L5 T2` CUDA 搜索标定，预计总计费 `~30–40 分钟`），还是先用 **Colab TPU v5e-1** 跑 `L0` 与纯策略标定？执行 Wave 2 前确认一次即可，不影响 Wave 0–1 本机先行开发。
