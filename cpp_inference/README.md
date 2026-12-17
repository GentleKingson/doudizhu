# DouDiZhu C++ / `ggml` CPU 推理引擎 (`cpp_inference`)

基于官方 `ggml`（`third_party/ggml`, `v1.3.0`）实现的斗地主全 7 档（`L0–L6`）CPU 推理引擎。核心静态库 `libddz_ggml_core.a` 暴露纯 C11 ABI（`include/ddz_engine.h`），**零 Python / PyTorch 依赖**，可被 C/C++、Go（cgo）、Rust（FFI）或游戏服务端直接嵌入；另提供薄 `pybind11` 封装 `ddz_ggml` 用于精度验证、压测及零 PyTorch `L6` 混合搜索（`python/ddz_ggml_l6.py`）。

## 目录结构

- `tools/export_gguf.py`：将 V3 发布目录（`runs/release_7tier_v3/export/`）全部 9 个权重导出为独立 `.gguf`（支持 `fp32` 与 `q8_0`）及 `tiers_manifest_gguf.json`。导出时预计算并内嵌动作词表矩阵 `action_vocab.scored` 与 Y14 46 项信念候选表 `yomi.cand_vocab_proj`。
- `include/ddz_engine.h`：纯 C11 ABI 头文件（共享只读权重引擎 + 每桌独立 KV-Cache 会话 + 无状态前缀回退）。
- `src/gguf_loader.{hpp,cpp}`：`AgentModel`、`YomiModel`、`CriticModel` 权重加载器与 `PolicyControl` JSON 解析。
- `src/transformer_block.{hpp,cpp}`：通用 `RMSNorm`、`SwiGLU`、`ResGatedMLP`、Gated Causal Attention + NeoX RoPE + 滑动窗口 KV-Cache（2D 批展平 GEMM + `GGML_LLAMAFILE` 分块微内核）。
- `src/marvel_runner.{hpp,cpp}`：`L0–L5` 增量 KV-Cache 推理、无状态前缀评估、批量子策略评估与共享父前缀 KV-Cache 子策略评估。
- `src/yomi_runner.{hpp,cpp}`：`Yomi 2.3`（19.44M）引擎，内置纯 C++ 零字符串斗地主合法性约束与无损**活跃唯一前缀树压缩**（相同前缀粒子共享 KV-Cache 槽位、进入全强制尾步即刻退役，支持 `max_wall_ms` 步间硬超时）。
- `src/critic_runner.{hpp,cpp}`：`CentralCritic`（15.37M）引擎，仅在最终步执行 `state_mlp + critic_mixer`，并支持共享父前缀 KV-Cache 与跨粒子 `root_pid` 前缀去重。
- `src/policy_control.{hpp,cpp}`：1-ply 必赢兜底（OMW）、3 种 Persona（`balanced` / `aggressive` / `conservative`）、队友冲刺让牌偏置、角色非对称 `bounded_regret` 采样。
- `python/ddz_ggml_l6.py`：零 PyTorch `L6_V3` 混合搜索封装（双权重 `L5` 根节点 + 提前残局精确 Alpha-Beta + 中局 `D=1` 锐化 Critic-Lookahead + `max_wall_ms` 硬超时回退 `L5`）。

## 编译与导出

```bash
# 1. 导出全部 9 个 V3 权重为 Q8_0 GGUF（总计 66.2 MiB，含 tiers_manifest_gguf.json）
.venv/bin/python cpp_inference/tools/export_gguf.py \
  --v3-export-dir runs/release_7tier_v3/export \
  --out-dir runs/release_7tier_v3/gguf_q8_0 \
  --quant q8_0

# 2. 编译纯 C++ 核心库 libddz_ggml_core.a、纯 C11 测试 test_c_api 及 pybind11 模块 ddz_ggml
.venv/bin/cmake -S cpp_inference -B cpp_inference/build -G Ninja
.venv/bin/cmake --build cpp_inference/build -j4

# 若仅需纯 C/C++ 核心库（无 Python 环境）：
cmake -S cpp_inference -B cpp_inference/build -G Ninja -DDDZ_BUILD_PYTHON=OFF
cmake --build cpp_inference/build -j4
```

## 验证命令

```bash
# 纯 C11 ABI 冒烟与零 Python 依赖校验
./cpp_inference/build/test_c_api runs/release_7tier_v3/gguf_q8_0
ldd ./cpp_inference/build/test_c_api

# Stage 1: L0-L5 FP32 精度对齐、KV-Cache 一致性、通道掩码不变性与 CPU 测速
.venv/bin/python cpp_inference/tests/test_stage1_parity.py

# Stage 1: PolicyControl 对齐、4 线程 L5 测速与 Q8_0 2,048 局配对零掉点门禁
.venv/bin/python cpp_inference/tests/test_stage1_q8_gate.py --num-deals 1024

# Stage 2: Yomi 2.3 FP32 精度对齐、Q8_0 NLL 门禁、100% 合法性与 4 核 CPU 延迟
.venv/bin/python cpp_inference/tests/test_stage2_yomi.py

# Stage 3: CentralCritic 精度与测速、零 PyTorch L6 延迟拆解与 max_wall_ms 压测
.venv/bin/python cpp_inference/tests/test_stage3_critic_and_l6.py

# Stage 3: 共享父前缀 KV-Cache 逐 bit 一致性与 L6_V3 (ggml Q8_0) 配对对局验收
.venv/bin/python cpp_inference/tests/test_stage3_l6_gate.py --num-deals 256 --workers 4
```

## 实测验收结果（ARM64 Neoverse-N1 4 核 CPU）

### 体积对比（全部 9 个 V3 权重）

- `FP32` GGUF 总计：`245 MiB`
- `Q8_0` GGUF 总计：**`66.2 MiB`**（`novice 1.52 MiB` / `beginner 1.59 MiB` / `casual 2.23 MiB` / `intermediate 3.57 MiB` / `expert 3.57 MiB` / `policy_landlord 9.15 MiB` / `policy_peasant 9.15 MiB` / `critic 17.23 MiB` / `yomi 18.18 MiB`）

### 精度对齐与非回归门禁

- **Stage 1 (`L0–L5` 全 7 个策略权重)**：
  - FP32 vs PyTorch：`max_prob_diff = 1.85e-6 ~ 7.99e-6`（`< 1e-5`），`top1 = 100.00%`；KV-Cache vs 无状态前缀 `1.12e-8 ~ 1.19e-6`；`novice` 通道掩码不变性 `0.0`。
  - `PolicyControl`（OMW + 3 种 Persona + 队友冲刺让牌）：`max_prob_diff <= 2.84e-8`。
  - `Q8_0` vs PyTorch FP32 2,048 局配对对局（`L5_DUAL`）：胜率 **`49.95%`**（`LL=36.72%`, `PE=63.18%`, `ADP=-0.0029`），`OMW = 100.00%`。
  - 纯 C11 ABI（`test_c_api`）：`L0–L5` 全部通过，`ldd` 验证零 Python / PyTorch 依赖。
- **Stage 2 (`Yomi 2.3`, 19.44M)**：
  - FP32 vs PyTorch：`max_prob_diff = 1.91e-6`，增量 KV-Cache `4.77e-7`。
  - `Q8_0` `val_nll`（80 条真实轨迹，2,217 步）：`0.48790` vs PyTorch `0.48865`（**`delta = -0.00075 nats`**，优于 `<= +0.0015` 门禁）。
  - 合法性与确定化一致性：**`320/320 (100%)`**；活跃唯一前缀树压缩无损节省 **`33.7%`** NN 解码步。
- **Stage 3 (`CentralCritic` 15.37M + 零 PyTorch `L6_V3`)**：
  - `CentralCritic` FP32 vs PyTorch：`max_abs_diff = 1.88e-5`（相对误差 `< 1e-5`）；共享父前缀 KV-Cache 逐 bit 一致（`Agent = 0.00e+00`, `Critic = 0.00e+00`）。
  - `L6_V3 (ggml Q8_0)` vs `L5_V3_DUAL` 512 局配对验收（9,471 步，3,199 次搜索）：胜率 **`50.20% ± 1.58%`**，`ADP = +0.0273`，`OMW = 100.00% (106/106)`，0 异常。
  - `max_wall_ms = 50 ms` 硬超时压测：均耗 `14.8 ms`、最大 `55.6 ms`（安全回退 `L5`）。

### 4 核 CPU 延迟对比

| 模块 / 档位 | PyTorch FP32 | `ggml Q8_0` | 加速比 |
|---|---:|---:|---:|
| `L0_novice` (1t) | `4.06 ms` | **`0.10 ms`** | **`39.2×`** |
| `L1_beginner` (1t) | `4.56 ms` | **`0.13 ms`** | **`36.1×`** |
| `L2_casual` (1t) | `6.15 ms` | **`0.28 ms`** | **`21.9×`** |
| `L3 / L4` (1t) | `8.36 ms` | **`0.52 ms`** | **`16.0×`** |
| `L5` 单角色 (1t / 4t) | `16.2 ms` / `14.3 ms` | **`1.97 ms`** / **`0.92 ms`** | **`8.2×` / `15.5×`** |
| `Yomi 2.3` `B=8 / 16 / 32` (4t) | `475 / 687 / 909 ms` | **`92.0 / 148.9 / 253.7 ms`** | **`5.2× / 4.6× / 3.6×`** |
| `L6_V3` 完整对局 (4t, 33.8% 触发) | `~375 ms` (同触发率) | **`125.1 ms`**（p50 `1.9 ms`，非搜索 `2.2 ms`） | **`~3.0×`** |

