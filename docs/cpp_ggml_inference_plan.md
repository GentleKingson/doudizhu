# 斗地主全 7 档 C++ / `ggml` CPU 加速推理改造方案与实施计划

本文沉淀经逐项确认后的 C++ / `ggml` 推理引擎架构设计与三阶段实施计划，面向 V3 全 7 档模型（[difficulty_tiers_v3_report.md](difficulty_tiers_v3_report.md)）实现脱离 PyTorch 的高性能 CPU 推理，同时预留零改图切 GPU / 端侧后端的扩展能力。

---

## 一、核心设计决策（已锁定）

| 决策项 | 锁定方案 | 关键理由 |
|---|---|---|
| **与 `llama.cpp` 的关系** | 仅以 `git submodule` 引入官方 `ggml`（或 `llama.cpp/ggml` 子目录）+ 复用 `gguf-py`；**不魔改 `libllama` 文本运行时** | 本仓库模型含 3 玩家并行、Gated Attention、动态动作点积、46 候选 Yomi 闭环解码，与 LLM 抽象冲突；直接用 `ggml` 仅需 ~1,000 行 C++，零上游合并冲突 |
| **交付形态** | 核心 C++20 静态/动态库 `libddz_ggml`（暴露极简纯 C ABI `ddz_engine.h`）+ 薄封装 `pybind11` 模块 `ddz_ggml` | 零 Python 依赖便于嵌入 C++/Go/Rust/Node 游戏服或包成 HTTP/gRPC 服务，同时可用现有 Python 评测框架做严格回归 |
| **目标硬件与量化** | Linux 服务器 CPU 优先（覆盖 **ARM64 Neoverse/Graviton `asimddp`** 与 **x86_64 AVX2/AVX-512**）；双格式导出 **FP32（对齐基线）+ `Q8_0`（线上主力）** | 单桌 `B=1` 解码为纯内存带宽受限；`Q8_0` 省 ~3.7× 带宽（`L5` 权重 `7.8 MiB`、`Yomi 2.3` `20.5 MiB` 可常驻 L3），且相对 `Q4` 几乎零胜率损；Norm/Softmax/Attention 累加保持 FP32 |
| **档位范围与分期** | 全 7 档分 3 期递进：**Stage 1 (`L0–L5` 纯策略) → Stage 2 (`Yomi 2.3` C++ 37 步闭环) → Stage 3 (`CentralCritic` + `L6` 混合搜索)** | 每期独立可验证、可上线；Stage 1 搭好全部公共 Transformer 积木与 GGUF 工具链，后续两期直接复用 |
| **会话与调用契约** | **双模并存**：默认有状态 `TableSession`（每桌持有增量 KV-Cache）+ 无状态 `act_from_infoset(infoset_str)` 兜底 | 兼顾常规对局最低延迟与断线重连/无粘性负载均衡的容错需求 |
| **并发与超时保护** | 只读 `mmap` 权重全局共享；每桌/请求独立轻量 Scratch + KV Context；`L0–L5` 默认 **1 线程/请求**，`L6` 可配多线程（默认 4 线程）+ **`max_wall_ms` 硬超时自动回退 `L5` 双权重** | `L0–L5` 无锁多桌高 QPS；`L6` 保证单桌延迟上限且不引入复杂跨桌动态合批 |
| **模块与职责边界** | 独立 CMake 工程 `cpp_inference/` 直接 `#include` [nanopokerlib/cpp](../nanopokerlib/cpp) 头文件；C++ 内置 **1-ply OMW + 角色不对称采样 + 3 套 Persona + 双权重路由 + `L6` 搜索**；配桌规则与 DDA 留业务服 | 牌局内决策全闭环零跨语言开销；大厅匹配与玩家画像策略解耦 |
| **GGUF 拆分粒度** | 拆分为 **9 个独立 `.gguf` 文件**（`novice / beginner / casual / intermediate / expert / policy_landlord / policy_peasant / critic / yomi`）+ `tiers_manifest_gguf.json` | 与 V3 `export/` 一一对应，按需加载不浪费内存；`L5` 不加载 `critic.gguf` |

---

## 二、系统架构与目录规划

### 2.1 仓库新增目录结构

```text
third_party/
└── ggml/                           # git submodule 锁定官方 ggml（仅编 ggml-base + ggml-cpu；可开关 cuda/metal/vulkan）
cpp_inference/
├── CMakeLists.txt                  # C++20 工程：链接 ggml + #include ../nanopokerlib/cpp + 可选 pybind11
├── include/
│   └── ddz_engine.h                # 纯 C ABI 头文件（Engine / TableSession / MoveResult / Config）
├── src/
│   ├── gguf_loader.hpp/.cpp        # mmap 读取 .gguf 权重与元数据（含 attention_window / mask_mode / policy_controls）
│   ├── transformer_block.hpp/.cpp  # 公共积木：RMSNorm + Gated Attn + NeoX RoPE + SwiGLU + 滑窗 KV-Cache
│   ├── res_gated_mlp.hpp/.cpp      # ResGatedMLP（state_mlp / critic_mixer 复用）
│   ├── marvel_runner.hpp/.cpp      # L0–L5 Agent 推理图（支持增量 T=1 与无状态前缀 Prefill + 双权重路由）
│   ├── policy_control.hpp/.cpp     # 1-ply OMW 必赢兜底 + bounded_regret + 角色不对称控制 + 3 Persona 偏置
│   ├── yomi_runner.hpp/.cpp        # Stage 2：Yomi 2.3 Prefill + 37 步 C++ 闭环批量采样（含 Y14 46 候选矩阵）
│   ├── critic_runner.hpp/.cpp      # Stage 3：CentralCritic 3 玩家 critic_mixer + 收缩点积 Q 值图
│   ├── kagami_search.hpp/.cpp      # Stage 3：L6 混合搜索（D=1 锐化 Critic-Lookahead + 残局直连 + kl_anchored + max_wall_ms）
│   ├── c_api.cpp                   # ddz_engine.h C ABI 实现
│   └── pybind_module.cpp           # 薄封装 Python 模块 ddz_ggml（仅用于对接现有评测与对齐单测）
├── tools/
│   └── export_gguf.py              # 复用 gguf-py：将 runs/release_7tier_v3/export/*.pt 转 9 个 .gguf（FP32 + Q8_0）
└── tests/
    ├── test_stage1_parity.py       # Stage 1：L0–L5 FP32 误差<1e-5、KV 一致性、OMW/控制一致、Q8_0 2048局门禁
    ├── test_stage2_yomi.py         # Stage 2：Yomi 2.3 FP32 误差<1e-5、100%合法/一致、Q8_0 NLL 门禁与 CPU 提速
    └── test_stage3_l6.py           # Stage 3：Critic 对齐、L6 全链路对齐、max_wall_ms 回退与端到端延迟/胜率验收
```

> **对 `nanopokerlib` 的唯一轻量扩展（Stage 2）**：在 [doudizhu_endpoint_methods_belief.hpp](../nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_methods_belief.hpp) 中将现有 `expand_belief_prefix_strs` 内部的状态机抽出一份**零字符串 C++ 结构体接口**（输入紧凑手牌/出牌状态与当前步索引，直接输出下一层的 46 候选合法 bitmask 与转移后状态），供 `yomi_runner.cpp` 同进程直调，彻底消除 37 步 Python 字符串拼装与解析。

---

## 三、模型算子映射与离线预计算规范（`.gguf` 契约）

### 3.1 三个核心架构的精准映射要点

1. **通用 Transformer Block（[transformer.py](../marvel/model/transformer.py)）**：
   - `RMSNorm`：`ggml_rms_norm(ctx, x, 1e-6f)` + 逐元素乘权重。
   - `RoPE`：本仓库 `rotate_half` 为前/后半切分（NeoX 风格，`theta=10000`），必须使用 `ggml_rope_ext(..., GGML_ROPE_TYPE_NEOX)`。
   - **Gated Causal Attention**：`q/k/v` 按标准多头算完注意力输出 `attn_out` 后，额外计算 `gate = ggml_sigmoid(ctx, ggml_add(ggml_mul_mat(W_gate, x), b_gate))`，做 `ggml_mul(attn_out, gate)` 再过 `o_proj`。
   - **滑窗 KV-Cache（`L0–L4`）**：按元数据 `ddz.attention_window`（`4/8/20/32`，`0` 表示全视野）在 Attention mask 中屏蔽 `pos < cur_pos - W + 1` 的槽位。
   - `SwiGLU`：`W_down * (ggml_silu(W_gate * x) * (W_up * x))`（Transformer 层 `ffn_ratio=2`，`ResGatedMLP` 层 `ffn_ratio=1`）。
2. **`Agent`（`L0–L5`，[base.py](../marvel/model/base.py) & [agent.py](../marvel/model/agent.py)）**：
   - **离线固化动作词表**：`export_gguf.py` 加载 `action_tokens_embed` + `action_mlp` + `logit_head`，离线算出 `[V_act, D_feat]` 矩阵 `action_vocab_scored`（已预乘 `logit_head.weight`）直接写入 `.gguf`，附带 `logit_head.bias`。推理时只按合法动作 `action_id` 查表做点积，**省去全部 `action_mlp` 实时计算**。
   - **通道掩码**：读取元数据 `ddz.discard_channel_mask_mode`（`all/below_2/below_j/none`），加载时预建 `float[C]` 掩码向量。
3. **`Yomi 2.3`（19.44M，[yomi/model.py](../yomi/model.py)）**：
   - **离线固化 Y14 46-候选矩阵**：斗地主全部合法三元组仅 45 个 + PAD = 46 个。导出时离线算好 `cand_vocab_proj [46, 512]`（已过 `belief_out_embed → belief_out_mlp` 并预乘 `candidate_logit_head.weight`）+ `cand_logit_bias [1]` 写入 `yomi.gguf`，**解码时省去全部 `belief_out_mlp`**。
   - 剔除仅训练期使用的 `reward_to_go_head` / `reward_to_go_query`，进一步瘦身。
   - 采样流程：对当前信息集执行 **1 次 Prefill** 生成公共 KV-Cache，再将 `B=16/32` 个粒子打包成 batch 并行执行最多 37 步 Decode，在共享前缀 KV 上仅追加各自 37 步私有 KV。
4. **`CentralCritic`（15.37M，[critic.py](../marvel/model/critic.py)）**：
   - 同样离线固化 `action_vocab_scored [V_act, D_feat]`（预乘 `value_head.weight`），推理时 3 玩家 `f_state` 拼接过 `critic_mixer` 后，与候选动作向量做点积直接得 3 玩家 Q 值。

### 3.2 9 个独立 `.gguf` 产物与预期体积（`Q8_0` vs 当前 FP32 `.pt`）

| `.gguf` 文件 | 对应档位 | 原 FP32 `.pt` | 预估 `Q8_0 .gguf` | 备注 |
|---|---|---:|---:|---|
| `novice.gguf` | `L0` | 0.44 MiB | ~0.20 MiB | 含预固化 `action_vocab` + L0 控制元数据 |
| `beginner.gguf` | `L1` | 1.01 MiB | ~0.40 MiB | 同上 |
| `casual.gguf` | `L2` | 2.78 MiB | ~0.95 MiB | 同上 |
| `intermediate.gguf` | `L3` | 7.34 MiB | ~2.30 MiB | 同上 |
| `expert.gguf` | `L4` | 7.33 MiB | ~2.30 MiB | 全视野贪婪 |
| `policy_landlord.gguf` | `L5 / L6` 地主 | 28.28 MiB | **~8.0 MiB** | `L5` 纯 CPU 仅加载此文件 + 农民文件 |
| `policy_peasant.gguf` | `L5 / L6` 农民 | 28.28 MiB | **~8.0 MiB** | 同上 |
| `critic.gguf` | `L6` 估值 | 58.63 MiB | **~16.5 MiB** | 仅 `L6` 按需加载（独立拆出，不拖累 `L5`） |
| `yomi.gguf` | `L6` 信念 | 74.18 MiB | **~20.8 MiB** | 含 Y14 46 候选矩阵，剔除 RTG 训练头 |

### 3.3 量化边界规则（防掉点硬约束）
- **量化为 `Q8_0`**：所有 `dim >= 2` 且 `in_features % 32 == 0` 的 Linear 权重（Attention `q/k/v/o/gate`、SwiGLU `gate/up/down`、`ResGatedMLP` 线性层）。
- **保持 `FP32`**：所有 `RMSNorm` 权重、所有 bias、Embedding 查表行、预固化的 `action_vocab_scored` 与 `cand_vocab_proj`（体积极小但直接决定 logit 排序精度）、KV-Cache 计算中间态与 Softmax 累加。

---

## 四、极简 C ABI 契约设计（`include/ddz_engine.h`）

```c
// 1. 全局只读引擎（加载 1 份 mmap 权重，跨线程安全共享）
ddz_engine_t* ddz_engine_create(const char* manifest_gguf_json, const ddz_engine_opts_t* opts);
void          ddz_engine_destroy(ddz_engine_t* eng);

// 2. 有状态单桌会话（持有增量 KV-Cache 与 C++ nanopokerlib 对局状态，每桌 1 个）
ddz_session_t* ddz_session_create(ddz_engine_t* eng, int tier_id /*0..6*/, const ddz_session_opts_t* opts);
int            ddz_session_reset_deal(ddz_session_t* sess, const char* initial_deal_str);
int            ddz_session_apply_action(ddz_session_t* sess, int player_id, const char* action_str);
int            ddz_session_act(ddz_session_t* sess, ddz_move_result_t* out); // 返回最佳动作 + 耗时/是否触发搜索
void           ddz_session_destroy(ddz_session_t* sess);

// 3. 无状态兜底接口（断线重连 / 无粘性负载均衡：单次调用内重建前缀并决策）
int ddz_engine_act_from_infoset(
    ddz_engine_t* eng,
    int tier_id,
    const char* infoset_str,
    const ddz_act_opts_t* opts,     // persona / max_wall_ms / seed / n_threads
    ddz_move_result_t* out
);
```

- **线程安全契约**：`ddz_engine_t` 内部权重只读无锁，支持任意多线程并发调用 `ddz_engine_act_from_infoset` 或持有各自独立的 `ddz_session_t`；`ddz_session_t` 非跨线程共享（每桌独占），支持对象池复用预分配的 `ggml_gallocr` buffer（0 次热路径 `malloc`）。

---

## 五、三阶段详细实施计划与验收门禁

### Stage 1：`ggml` 底座 + GGUF 工具链 + `L0–L5` 纯策略引擎（预计 3–5 天）

1. **基础设施**：
   - 将官方 `ggml`（锁定稳定 commit）添加为 `third_party/ggml` submodule；编写 `cpp_inference/CMakeLists.txt`（开启 `-O3`、ARM64 `asimddp/fp16` 与 x86_64 `AVX2/FMA` 自动探测，预留 `-DGGML_CUDA=ON` 等开关）。
   - 编写 `cpp_inference/tools/export_gguf.py`，完成 V3 全部 9 个 `.gguf`（FP32 与 `Q8_0` 两套）导出及 `tiers_manifest_gguf.json` 生成。
2. **核心实现**：
   - 实现 `gguf_loader`、`transformer_block`（Gated Attention + NeoX RoPE + SwiGLU + 滑窗 KV-Cache）、`res_gated_mlp`、`marvel_runner`（有状态 `T=1` 增量 + 无状态前缀 Prefill + `L5` 双权重路由）。
   - 实现 `policy_control`（1-ply OMW 必赢兜底、角色不对称 `bounded_regret` 采样、3 套 Persona 偏置）。
   - 封装 `c_api.cpp` 与 `pybind_module.cpp`。
3. **Stage 1 验收门禁（全部通过才进 Stage 2）**：
   - **FP32 数值等价**：`L0–L5` 所有模型在随机 256 个盘面上与 PyTorch 的 action logits `max_abs_diff < 1e-5`；有状态增量 KV-Cache 与无状态整序列 Prefill 误差 `< 1e-5`；`novice` 弃牌掩码不变性误差 `0.0`。
   - **护栏等价**：1-ply OMW 命中率 `100.0%`，3 套 Persona 与角色不对称采样逻辑通过镜像单测。
   - **`Q8_0` 牌力无损门禁**：`L5`（及 `L0/L3` 抽检）`ggml Q8_0 vs PyTorch FP32` 跑 **2,048 局配对盲测**，角色均值胜率落在 **`[49.5%, 50.5%]`**。
   - **4 核 CPU 延迟目标**：单线程下 `L0–L4 ≤ 2.0 ms/步`，`L5 ≤ 4.5 ms/步`（相对 PyTorch 提速 `3.5×–10×`）。

### Stage 2：`Yomi 2.3 (19.44M)` `ggml` 引擎 + 零字符串 37 步 C++ 闭环（预计 5–7 天）

1. **`nanopokerlib` 零字符串接口**：
   - 在 [doudizhu_endpoint_methods_belief.hpp](../nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_methods_belief.hpp) 中抽离无字符串状态推进函数，直接输出 46 候选合法 bitmask 与转移后牌局状态（不破坏既有 Python 绑定，并补 C++ 单测）。
2. **`YomiRunner` 实现**：
   - 复用 `transformer_block`，实现 `prefill_belief_prefix`（1 次前缀计算）+ `decode_belief_batch`（共享前缀 KV + `B=16/32` 粒子并行 37 步解码 + 预固化 46 候选矩阵点积 + 掩码温度采样）。
3. **Stage 2 验收门禁**：
   - **FP32 数值等价**：`Yomi 2.3` 全序列与增量 KV-Cache 在 16 个盘面上与 PyTorch 的候选 logits `max_abs_diff < 1e-5`。
   - **`Q8_0` 质量门禁**：在 [audit_yomi2.py](../scripts/audit_yomi2.py) 同分布 256 盘面 / 2,000+ roots 上验证：合法率 `100.0%`、信息集一致率 `100.0%`、`val_nll` 相对 FP32（`0.21279`）退化 **`≤ +0.0015 nats`**（即 `≤ 0.2143`）。
   - **4 核 CPU 延迟目标**：`Yomi 2.3` `B=16 ≤ 160 ms`，`B=32 ≤ 250 ms`（相对当前 PyTorch CPU `876 ms / 1,139 ms` 提速 **`5×–7×`**）。

### Stage 3：`CentralCritic` + `L6` 完整混合搜索 C++ 化（预计 5–7 天）

1. **`CriticRunner` 实现**：
   - 加载 `critic.gguf`，实现 3 玩家 `f_state → critic_mixer → 收缩点积 Q 值` 批量评估图（支持 `B*K` 子节点一次性前向）。
2. **`KagamiSearch` C++ 闭环**：
   - 移植 [symmetric_lookahead.py](../kagami/search/symmetric_lookahead.py)（中局 `D=1` 锐化 Critic-Lookahead：`B=16, child_policy_temp=0.4, max_actions=6`）与 [endgame_solver.py](../kagami/search/endgame_solver.py)（早残局 `tot≤24 / min_p≤6, B=32, β=4.0, kl_anchored` + Critic 未完解回退）。
   - 同进程直调 [doudizhu_endpoint_endgame.hpp](../nanopokerlib/cpp/games/doudizhu/endpoint/doudizhu_endpoint_endgame.hpp) 多线程残局求解器。
   - 内置 `max_wall_ms`（默认 `1500 ms`）硬超时守卫：任意阶段触达预算时立刻中止展开并安全回退 `L5` 双权重先验动作。
3. **Stage 3 验收门禁**：
   - **Critic 对齐**：FP32 3 玩家 Q 值与 PyTorch `max_abs_diff < 1e-5`。
   - **端到端牌力门禁**：C++ `L6_V3 (Q8_0)` 对阵 PyTorch `L5_V2_DUAL` 跑 **1,024–2,048 局配对盲测**，保持显著正向领先（WP `> 50.8%`、正 ADP、OMW `100%`）。
   - **硬超时与鲁棒性**：注入 `max_wall_ms = 50 / 300 / 1500` 压测，0 崩溃、0 非法动作、超限时延迟偏差 `< 20 ms`。
   - **4 核 CPU 延迟目标**：`L6_V3` 全对局均步 **`≤ 45–60 ms/步`**，触发搜索均值 **`≤ 250–350 ms/次`**。

---

## 六、关键风险与应对

| 风险 | 应对措施 |
|---|---|
| 本机未全局安装 `cmake`（已核实） | 检查 `.venv/bin/cmake` 或通过 `apt`/pip 装 `cmake + ninja`；`CMakeLists.txt` 保持标准离线可编译，不依赖外网拉取 |
| ARM64 (`Neoverse-N1`) 与 x86_64 指令集差异 | `ggml-cpu` 原生同时支持 ARM `asimddp`（SDOT）与 x86 `AVX2/AVX-512`；CI/构建脚本按 `CMAKE_SYSTEM_PROCESSOR` 自动启对应标志 |
| `Q8_0` 对 `Yomi` 或 `Critic` 细微数值敏感 | 若某子模块 `Q8_0` 触发门禁告警（如 `Yomi` NLL 退化 `> 0.0015`），直接对该模块改用 **`FP16`**（仍有 2× 带宽提速且近似无损）或混合精度（仅 Attention/FFN 量化，输出层 FP32） |
| 滑窗 KV-Cache（`L0–L4`）边界对齐 | 固定以现有 [test_v3_search_and_yomi_accel.py](../marvel/tests/test_v3_search_and_yomi_accel.py) 与 `build_tiers_manifest_v3_release.py` 相同的 6 局随机盘面做逐层逐 token 差值校验 |
