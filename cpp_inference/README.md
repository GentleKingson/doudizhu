# C++ / `ggml` CPU 推理引擎（`cpp_inference`）

基于官方 `ggml`（`third_party/ggml`, `v1.3.0`）实现的斗地主全 7 档（`L0–L6`）CPU 推理引擎。核心静态库 `libddz_ggml_core.a` 暴露纯 C11 ABI（[include/ddz_engine.h](include/ddz_engine.h)），不链接 Python 或 PyTorch，可直接集成进 C/C++、Go（cgo）或 Rust（FFI）服务端；另提供薄 `pybind11` 封装 `ddz_ggml` 用于回归验证和零 PyTorch `L6` 混合搜索（[python/ddz_ggml_l6.py](python/ddz_ggml_l6.py)）。

## 文件说明

- `tools/export_gguf.py`：把 `runs/release_7tier_v3/export/` 下 9 个权重导出为独立 `.gguf`（`fp32` 与 `q8_0`）及 `tiers_manifest_gguf.json`。导出阶段预计算动作词表矩阵 `action_vocab.scored` 与 Y14 46 项信念候选表 `yomi.cand_vocab_proj`，策略控制参数按强类型 `ddz.ctrl.*` KV 写入。
- `include/ddz_engine.h` / `src/c_api.cpp`：纯 C11 接口。全局 `ddz_engine_t` 共享只读权重并内置线程安全的无状态 `MarvelRunner` 复用池（零 KV-Cache 分配），每桌 `ddz_session_t` 持有独立增量 KV-Cache。
- `src/gguf_loader.{hpp,cpp}`：`AgentModel`、`YomiModel`、`CriticModel` 权重与强类型 `ddz.ctrl.*` KV 加载器。
- `src/transformer_block.{hpp,cpp}`：共享 `GgmlBackendRuntime`（`ggml_backend_cpu_init` + 持久化休眠线程池 + `ggml_gallocr_t` 自动复用中间激活内存）、`KvCacheState`、`RMSNorm`、`SwiGLU`、`ResGatedMLP`、Gated Causal Attention + NeoX RoPE 与滑动窗口 KV-Cache（2D 批展平 GEMM + `GGML_LLAMAFILE`）。
- `src/marvel_runner.{hpp,cpp}`：`L0–L5` 增量 KV-Cache 步进、单玩家无状态前缀评估、批量子策略评估与共享父前缀 KV-Cache 评估。KV-Cache 按需惰性分配。
- `src/yomi_runner.{hpp,cpp}`：`Yomi 2.3`（19.44M）引擎，内置纯 C++ 零字符串斗地主合法性约束与无损活跃唯一前缀树压缩（相同前缀粒子共享 KV 槽位、进入全强制尾步即刻退役，支持 `max_wall_ms` 步间硬超时）。
- `src/critic_runner.{hpp,cpp}`：`CentralCritic`（15.37M）引擎，仅在最终步计算 `state_mlp + critic_mixer`，支持共享父前缀 KV-Cache 与跨粒子 `root_pid` 去重。
- `src/policy_control.{hpp,cpp}`：与 `marvel/policy_controls.py` 对齐的 1-ply 必赢兜底（OMW）、3 种牌风、队友报单让牌偏置和角色不对称采样，直接复用无 `pybind11` 依赖的 [doudizhu_constants.hpp](../nanopokerlib/cpp/games/doudizhu/doudizhu_constants.hpp)。
- `src/pybind_module.cpp` / `python/ddz_ggml_l6.py`：Python 绑定（运行时 `controls_json` 覆盖通过标准库 `json.loads` 解析）及零 PyTorch `L6_V3` 混合搜索封装。

## 导出与编译

```bash
# 1. 导出全部 9 个 V3 权重为 Q8_0 GGUF（总计 66.2 MiB，含 tiers_manifest_gguf.json）
.venv/bin/python cpp_inference/tools/export_gguf.py \
  --v3-export-dir runs/release_7tier_v3/export \
  --out-dir runs/release_7tier_v3/gguf_q8_0 \
  --quant q8_0

# 2. 编译纯 C++ 核心库 libddz_ggml_core.a、纯 C11 测试 test_c_api 和 pybind11 模块 ddz_ggml
.venv/bin/cmake -S cpp_inference -B cpp_inference/build -G Ninja
.venv/bin/cmake --build cpp_inference/build -j4

# 无 Python 环境时仅编 C/C++ 核心库：
cmake -S cpp_inference -B cpp_inference/build -G Ninja -DDDZ_BUILD_PYTHON=OFF
cmake --build cpp_inference/build -j4
```

## 验证命令

```bash
# 纯 C11 ABI 冒烟与零 Python 链接检查
./cpp_inference/build/test_c_api runs/release_7tier_v3/gguf_q8_0
ldd ./cpp_inference/build/test_c_api

# Stage 1：L0-L5 FP32 对齐、KV-Cache 一致性、通道掩码不变性与 CPU 测速
.venv/bin/python cpp_inference/tests/test_stage1_parity.py

# Stage 1：PolicyControl 对齐、4 线程 L5 测速与 Q8_0 2,048 局配对门禁
.venv/bin/python cpp_inference/tests/test_stage1_q8_gate.py --num-deals 1024

# Stage 2：Yomi 2.3 FP32 对齐、Q8_0 NLL 门禁、100% 合法性与 4 核 CPU 延迟
.venv/bin/python cpp_inference/tests/test_stage2_yomi.py

# Stage 3：CentralCritic 精度与测速、零 PyTorch L6 延迟拆解与 max_wall_ms 超时压测
.venv/bin/python cpp_inference/tests/test_stage3_critic_and_l6.py

# Stage 3：共享父前缀 KV-Cache 一致性与 L6_V3 (ggml Q8_0) 配对对局验收
.venv/bin/python cpp_inference/tests/test_stage3_l6_gate.py --num-deals 256 --workers 4
```

## 实测结果（ARM64 Neoverse-N1 4 核 CPU）

### 权重体积（全部 9 个 V3 权重）

- FP32 GGUF 总计 `245 MiB`。
- Q8_0 GGUF 总计 `66.2 MiB`：`novice 1.52 MiB`、`beginner 1.59 MiB`、`casual 2.23 MiB`、`intermediate 3.57 MiB`、`expert 3.57 MiB`、`policy_landlord 9.15 MiB`、`policy_peasant 9.15 MiB`、`critic 17.23 MiB`、`yomi 18.18 MiB`。

### 精度对齐与非回归门禁

- `L0–L5`（7 个策略权重）：FP32 vs PyTorch `max_prob_diff = 1.85e-6 ~ 7.99e-6`（`< 1e-5`），`top1 = 100.00%`；KV-Cache vs 无状态前缀 `1.19e-7 ~ 1.85e-6`；`novice` 弃牌掩码不变性 `0.0`。`PolicyControl`（OMW + 3 种牌风 + 队友让牌）`max_prob_diff <= 2.84e-8`。
- `L5_DUAL` `Q8_0` vs PyTorch FP32（2,048 局配对）：胜率 `49.95%`（地主 `36.72%`，农民 `63.18%`，`ADP = -0.0029`），`OMW = 100.00%`。纯 C11 `test_c_api` 覆盖 `L0–L5` 且 `ldd` 仅依赖 `libm / libstdc++ / libgcc_s / libc`。
- `Yomi 2.3`（19.44M）：FP32 vs PyTorch `max_prob_diff = 1.91e-6`，增量 KV-Cache `7.15e-7`；`Q8_0` 在 80 条真实轨迹（2,217 步）上 `val_nll = 0.48807` vs PyTorch `0.48865`（`delta = -0.00059 nats`，优于 `<= +0.0015` 门禁）；320/320 采样合法且可确定化，前缀树压缩无损省去 `33.7%` NN 解码步。
- `CentralCritic`（15.37M）与零 PyTorch `L6_V3`：Critic FP32 `max_abs_diff = 1.88e-5`；共享父前缀 KV-Cache 与整序列评估逐 bit 一致（`Agent = 0.00e+00`, `Critic = 0.00e+00`）。`L6_V3 (Q8_0)` vs `L5_V3_DUAL` 512 局配对验收（9,471 步，3,199 次搜索）：胜率 `50.20% ± 1.58%`，`ADP = +0.0273`，`OMW = 100.00%`（106/106）。`max_wall_ms = 50 ms` 超时压测均耗 `14.9 ms`、最大 `55.0 ms`。

### 4 核 CPU 延迟对比

| 模块 / 档位 | PyTorch FP32 | `ggml Q8_0` | 加速比 |
|---|---:|---:|---:|
| `L0_novice` (1t) | 4.05 ms | 0.13 ms（p95 0.16 ms） | 31.7× |
| `L1_beginner` (1t) | 4.54 ms | 0.13 ms（p95 0.16 ms） | 34.5× |
| `L2_casual` (1t) | 6.06 ms | 0.26 ms（p95 0.30 ms） | 23.0× |
| `L3 / L4` (1t) | 8.18 ms | 0.46 ms（p95 0.50 ms） | 17.9× |
| `L5` 单角色 (1t / 4t) | 16.52 ms / 14.58 ms | 1.67 ms / 0.82 ms（p95 0.88 ms） | 9.9× / 17.9× |
| `Yomi 2.3` `B=8 / 16 / 32` (4t) | 516 / 640 / 858 ms | 98.7 / 149.5 / 257.3 ms | 5.2× / 4.3× / 3.3× |
| `L6_V3` 完整对局 (4t, 33.8% 触发) | ~375 ms（同触发率） | 123.7 ms（p50 2.0 ms，非搜索 2.1 ms） | ~3.0× |
