# Phase 2A：4×RTX 4090 全栈三线训练引擎极限性能优化、自动化网格调优与最优配置档案报告

- **执行日期与时间盒**：2026-12-05，`T0 = 05:30:27Z` → 收口 `~08:52Z`（总耗时 **~3.36 小时**，严格控制在 3–4 小时时间盒及 4.0 小时硬上限内）
- **目标算力节点**：`compshare`（`ssh -J cn2sg compshare`），4× NVIDIA GeForce RTX 4090（24,564 MiB VRAM/卡，450W TDP，PCIe `SYS` 无 NVLink）、56 vCPU（AMD EPYC 7542）、256 GiB RAM、128 GiB `/dev/shm`、PyTorch `2.13.0+cu132` / Triton `3.7.1` / NCCL `2.29.7`
- **基准资产（SHA-256 校验未改动）**：
  - 现役总冠军 `exp009_seg2_swa3.pt`（`v1.3 256/384/6L/8H/4s/2a/2f`，`22.77M`，SHA-256 `25c475f2593c57fe126ccd19b65f9f80d99b62928a3c884abce935d1fe3f99ec`）
  - 固定外部锚点 `base_26411.pt`（`v1.3 128/256/4L`，`7.37M`，SHA-256 `37a3fad22020cb6796b8def67d0928a8f3afc5700dc20629f2a3dcae891f93bd`）
  - 锁定 Yomi 2.0 `yomi_exp002_ckpt_15000.pt`（`v1.3 h256/6L/8H/2b + RTG`，`4.94M`，SHA-256 `1b6d3afc293771f4d4440bcc6873508836a0996db12412285c634ba406259aae`）
  - 冠军账本 `runs/drive_stage/champion_ledger.json`（SHA-256 `1f911c8e2cde388317a33d70dbf1af367f6d7d2f91133d86fdc1f5a0a898217a`，**0 修改**）

---

## 一、核心结论与三线总览对比表

Phase 2A 通过 **NCCL 2.29.7 容器 POSIX SHM 修复（通信提速 7.06×）**、**4-Rank OpenMP 线程悬崖根治（`OMP=8` 消除 4× 抖动）**、**CUDA 双流异步 `step_packed` + Pin Memory 采样流水线**、**DDP `no_sync()` / `gradient_as_bucket_view` / 精确并行方差归约 / Rank-0 广播防死锁重构**、**CUDA 静态分桶 `torch.compile(inductor)`**、**Yomi RoPE 位置保真动态切片 (`obs_pos_offset`)** 以及**端到端离线搜索教师导出/4卡蒸馏管线打通**，在无 NVLink 的 4×RTX 4090 上全面实现 **88.7%–94.0% 的 4 卡弱扩展效率**，所有三条训练线均达成甚至大幅超额完成验收门槛。

### 1.1 全栈三线吞吐总览（vs Phase 1 基线 & TPU `v5e-1` 参考）

| 训练引擎 / 任务线 | 模型规模 | 精度模式 | Phase 1 未优化基线（4×4090） | TPU `v5e-1` 参考（BF16） | **Phase 2A 4×4090 实测最优** | 1×4090 同配参考 | **4 卡弱扩展效率** | **vs Phase 1 提速** | **vs TPU `v5e-1` 倍率** | 峰值显存 / 卡 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **VRPO（默认安全档 · C=8192）** | `22.77M` | **纯 FP32 (`high`)** | `183.0 g/s` (`C=4096`) | `171.9 g/s` | **`646.9 g/s`** (`12.66 s/it`) | `176.5 g/s` | **90.9%** (`3.63×`) | **3.53×** | **3.76×** | `15,468 MiB` |
| **VRPO（同口径快速迭代 · C=4096）** | `22.77M` | **纯 FP32 (`high`)** | `183.0 g/s` (`C=4096`) | `171.9 g/s` | **`618.9 g/s`** (`6.62 s/it`) | `176.5 g/s` | — | **3.38×** | **3.60×** | `15,223 MiB` |
| **VRPO（含对手池安全显存档 · u=64）** | `22.77M` | **纯 FP32 (`high`)** | `183.0 g/s` (`C=4096`) | `171.9 g/s` | **`603.4 g/s`** (`6.79 s/it`) | — | — | **3.30×** | **3.51×** | `7,916 MiB`（含池 `17,174 MiB`） |
| **VRPO（解耦高吞吐档）** | `22.77M` | **BF16 Rollout + FP32 Learner** | `183.0 g/s` | `171.9 g/s` | **`798.5 g/s`** (`10.26 s/it`) | `237.2 g/s` | **84.2%** (`3.37×`) | **4.36×** | **4.65×** | `12,282 MiB` |
| **VRPO（全 BF16 Eager 帕累托）** | `22.77M` | **全 BF16 (Eager)** | `220.5 g/s` | `171.9 g/s` | **`818.5 g/s`** (`10.01 s/it`) | `244.5 g/s` | **83.7%** (`3.35×`) | **3.71×** | **4.76×** | `10,659 MiB` |
| **在线蒸馏 (`marvel/distill.py`)** | `22.77M→22.77M` | **纯 FP32 (Compiled)** | — | — | **`584.9 g/s`** (`7.00 s/it`) | `157.7 g/s` (`eager`) | **89.6%** (`eager 565.0`) | — | — | `12,091 MiB` |
| **在线蒸馏 (`marvel/distill.py`)** | `22.77M→22.77M` | **BF16 (Eager 稳健)** | — | — | **`651.7 g/s`** (`6.28 s/it`) | — | — | — | — | `8,944 MiB` |
| **离线搜索教师蒸馏 (`train_search_distill`)** | `22.77M` | **BF16 (Eager, `b=256`)** | — | — | **`7,520.5 samples/s`** | `2,120.4 samples/s` | **88.7%** (`3.55×`) | — | — | `3,586 MiB` |
| **离线搜索教师蒸馏 (`train_search_distill`)** | `22.77M` | **纯 FP32 (Eager, `b=256`)** | — | — | **`6,425.2 samples/s`** | `1,261.3` (`b=128`) | **90.9%** (`b=128: 4,585.8`) | — | — | `4,876 MiB` |
| **Yomi 2.0 信念网络（含 RoPE 保真修复）** | `4.94M` | **BF16 (Eager, `R=512`)** | — | — | **`8,172 roots/s`** (`R=256: 6,321`) | `1,679 roots/s` (`R=64`) | **94.0%** (`R=256 vs R=64`) | — | — | `15,271 MiB` |
| **Yomi 2.0 信念网络（含 RoPE 保真修复）** | `4.94M` | **纯 FP32 (Eager, `R=512`)** | — | — | **`7,448 roots/s`** (`R=256: 5,877`) | `1,584 roots/s` (`R=64`) | **93.4%** (`R=256 vs R=64`) | — | — | `11,102 MiB` |
| **大模型扩容前瞻 · MARVEL VRPO** | **`58.04M`** | **纯 FP32 (Compiled, `u=64`)** | — | — | **`278.0 g/s`** (`14.74 s/it`) | — | — | **1.52×** (`vs 22M基线`) | **1.62×** (`vs 22M TPU`) | `14,816 MiB` |
| **大模型扩容前瞻 · MARVEL VRPO** | **`58.04M`** | **BF16 (Eager / Comp)** | — | — | **`323.1 / 457.7 g/s`** | — | — | — | — | `11,376 / 12,527 MiB` |
| **大模型扩容前瞻 · 在线扩容蒸馏** | **`22.77M→58.04M`** | **BF16 (Eager / Comp)** | — | — | **`501.9 / 599.2 g/s`** | — | — | — | — | `8,661 / 10,891 MiB` |
| **大模型扩容前瞻 · Yomi 2.0** | **`19.44M`** | **BF16 / FP32 (Eager)** | — | — | **`5,525 / 4,111 roots/s`** | — | — | — | — | `15,357 / 10,890 MiB` |

> **关键量化门槛达标核验**：
> - 纯 FP32(`high`) 4×4090 VRPO 吞吐达到 **`646.9 g/s`**（`C=8192`）与 **`618.9 g/s`**（`C=4096`），**3.38×–3.53×** 于 Phase 1 基线（`183.0 g/s`），**3.60×–3.76×** 于 TPU `v5e-1` BF16（`171.9 g/s`），4 卡弱扩展效率 **90.9%**（目标 ≥75%）。
> - 解耦/BF16 VRPO 达到 **`798.5–818.5 g/s`**，离线搜索蒸馏达到 **`7,520.5 samples/s`**（30 万样本 × 6 epoch 仅需 **4.0 分钟**），Yomi 2.0 达到 **`8,172 roots/s`**（4 卡弱扩展效率 **94.0%**）。

---

## 二、逐项技术改造与归因消融（Attribution Ablation）

### 2.1 NCCL 2.29.7 容器通信根因诊断与 7.06× 通信提速

Phase 1 中默认 `torchrun` 直接崩溃并报错：`ncclSystemError: Error while attaching to shared memory segment /dev/shm/nccl- (size 0)`，被迫退回全 Socket（`NCCL_SHM_DISABLE=1`）。我们编写 [`scripts/bench_nccl_4x4090.py`](file:///home/ubuntu/doudizhu/scripts/bench_nccl_4x4090.py) 对 27 组环境变量矩阵进行了系统排查（结果归档于 [`nccl_matrix.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_phase2a_perf/nccl_matrix.json) 与 [`nccl_shm_followup.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_phase2a_perf/nccl_shm_followup.json)）：

- **根因定位**：NCCL 2.29.7 + CUDA 13.2 默认开启 `NCCL_CUMEM_ENABLE=1`，在无完整 IPC 命名空间权限的容器内导入 CUMEM 共享主机内存失败，进而回退到损坏的 0 字节 `/dev/shm/nccl-0\xff` 文件描述符导致崩溃。
- **根治方案**：显式设置 **`NCCL_CUMEM_ENABLE=0 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo`**，立刻恢复原生 POSIX `/dev/shm` mmap 共享内存通道！

| NCCL 配置名称 | 核心环境变量 | 91 MiB FP32 AllReduce | 91 MiB BusBW | 45.5 MiB BF16 AllReduce | 45.5 MiB BusBW | 1 MiB 延迟 | 状态与工程结论 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `default_debug` | 默认（`CUMEM=1`） | — | — | — | — | — | **崩溃**（`/dev/shm/nccl-` size 0） |
| `socket_baseline`（Phase 1） | `SHM=0 P2P=0 IB=0` | `107.40 ms` | `1.33 GB/s` | `53.08 ms` | `1.35 GB/s` | `1.824 ms` | 可跑但严重通信瓶颈 |
| `socket_lo_4x4` | `SHM=0 SOCKET_IFNAME=lo NTHREADS=4 NSOCKS=4` | `59.95 ms` | `2.39 GB/s` | `30.10 ms` | `2.38 GB/s` | `0.905 ms` | Socket 调优上限（仅 1.79×） |
| `cumem0_p2p0_tree` | `CUMEM=0 P2P=0 ALGO=Tree` | `47.82 ms` | `2.99 GB/s` | `22.80 ms` | `3.14 GB/s` | `0.394 ms` | Tree 算法在 4 卡 SHM 下退化 |
| `cumem0_p2p0_cudamemcpy` | `CUMEM=0 P2P=0 SHM_USE_CUDA_MEMCPY=1` | `14.55 ms` | `9.84 GB/s` | `7.29 ms` | `9.82 GB/s` | `0.298 ms` | **禁用**：真实多线程 VRPO 存在死锁/超时风险 |
| **`cumem0_p2p0_lo`（锁定最优）** | **`CUMEM=0 P2P=1(off) IB=1(off) IFNAME=lo`** | **`15.22 ms`** | **`9.40 GB/s`** | **`7.51 ms`** | **`9.54 GB/s`** | **`0.194 ms`** | **稳健最优：91M 提速 7.06×，1M 延迟降 9.40×** |

### 2.2 4×4090 VRPO 逐项归因消融与各阶段耗时拆解

固定同一全局批量与口径（`22.77M`, 纯 FP32 `high`, `C=4096 = 1024/rank`, `R=2048 = 512/rank`, `MB=4, GA=8 -> micro=32`, `ep=2/2`, `OMP=8`），逐层叠加每项工程改造的真实收益（完整数据见 [`configs/cuda_4x4090_vrpo_med.json`](file:///home/ubuntu/doudizhu/configs/cuda_4x4090_vrpo_med.json)）：

| 消融步骤 | 卡数 | `iter_total` | `collect` | `critic_eval` | `replay_add` | `replay_h2d` | `policy_upd` | `critic_upd` | 平均 `T` | 显存 / 卡 | **吞吐 (`g/s`)** | **单步净增益** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| `1gpu_baseline_unopt` | 1 | `10.71 s` | `4.05 s` | `0.39 s` | `0.178 s` | `0.035 s` | `2.54 s` | `3.51 s` | `177 / 177` | `8,752 MiB` | `95.6` | 单卡基线 |
| `1gpu_optimized_eager` | 1 | `8.74 s` | `3.58 s` | `0.25 s` | `0.011 s` | `0.006 s` | `2.15 s` | `2.74 s` | `107 / 86.9` | `5,833 MiB` | `117.2` | 单卡 +22.6%，显存 -33.4% |
| `4gpu_socket_nosync0_unopt` | 4 | `18.68 s` | `4.35 s` | `0.40 s` | `0.192 s` | `0.049 s` | `5.26 s` | `8.43 s` | `177 / 177` | `8,839 MiB` | `219.2` | 4卡未改造基线（57.3%效率） |
| `+ NCCL_CUMEM_ENABLE=0` (POSIX SHM) | 4 | `12.33 s` | `4.36 s` | `0.40 s` | `0.193 s` | `0.067 s` | `3.24 s` | `4.07 s` | `177 / 177` | `8,839 MiB` | **`332.2`** | **+51.6%**（pol -38%，crit -52%） |
| `+ no_sync() + gav + no_bcast_buf` | 4 | `11.49 s` | `4.26 s` | `0.40 s` | `0.211 s` | `0.070 s` | `2.88 s` | `3.68 s` | `177 / 177` | `8,811 MiB` | **`356.4`** | **+7.3%**（消除 7/8 冗余 AllReduce） |
| `+ CUDA step_packed + S=2 + PinH2D` | 4 | `11.09 s` | `3.80 s` | `0.40 s` | `0.017 s` | `0.028 s` | `3.22 s` | `3.62 s` | `177 / 177` | `7,316 MiB` | **`369.3`** | **+3.6%**（col -11%，radd -92%，显存 -17%） |
| `+ CUDA 动态序列截断 (Eager)` | 4 | `9.90 s` | `3.71 s` | `0.25 s` | `0.012 s` | `0.013 s` | `3.01 s` | `2.89 s` | `101 / 86.5` | `5,725 MiB` | **`413.9`** | **+12.1%**（ce -38%，crit -20%，显存 -22%） |
| `+ CUDA torch.compile (静态桶 T=128)` | 4 | **`7.17 s`** | **`2.98 s`** | **`0.21 s`** | `0.021 s` | `0.011 s` | **`1.99 s`** | **`1.96 s`** | `128 / 128` | `5,856 MiB` | **`571.1`** | **+38.0%**（col -20%，pol -34%，crit -32%） |
| `+ 网格调优 (C=8192, R=4096, u=128)` | 4 | `12.66 s` | `5.29 s` | `0.46 s` | `0.042 s` | `0.032 s` | `3.15 s` | `3.69 s` | `128 / 128` | `15,468 MiB` | **`646.9`** | **+13.3%**（总计较未优化 4卡 **+195%**） |

### 2.3 五项重大隐蔽工程缺陷发现与现场根治（实测防坑沉淀）

1. **4-Rank OpenMP 线程悬崖（`OMP >= 12` 吞吐暴跌 4.0×）**：
   - 网格实测 `C4096_R2048_u128_S2_Eager` 下：`OMP=8` 为 **`502.2 g/s`**（`pol=2.02s`），`OMP=12` 骤降至 **`138.3 g/s`**（`pol=21.62s`），`OMP=14` 暴跌至 **`125.5 g/s`**（`pol=23.00s`）。
   - **根因**：4 个进程 × 12–14 OpenMP 线程 + 后台 replay prefetch 线程 + sampler 双流 CPU 线程 + NCCL proxy 线程发生严重 libgomp spin-wait futex 争抢（结合 `nvidia-smi topo -m` 绑核亲和区间）。
   - **根治**：在 [`marvel/runtime/distributed.py`](file:///home/ubuntu/doudizhu/marvel/runtime/distributed.py) 将多卡自动 OpenMP 线程上限锁为 `min(8, avail_cpus // world_size)`，全部启动脚本默认 `OMP_NUM_THREADS=8`。
2. **Yomi 2.0 动态序列截断导致 RoPE 位置偏移（`val_nll` 退化 `+0.036`）→ `obs_pos_offset` 精确保真修复**：
   - 对比 `4gpu_fp32_R256_I177_mb512_nodyns`（`4,326 roots/s`, `val_nll=0.2578, acc=0.8756`）与初版 `dyns`（`5,920 roots/s`, `val_nll=0.2942, acc=0.8582`）时，发现截断 `obs_prefix_tokens` 使拼接在后的 `state_row` 与 `belief_rows` 的 RoPE 位置索引从 `177, 178..` 前移至 `target_t, target_t+1..`，与预训练权重 `yomi_exp002_ckpt_15000.pt` 及 `kagami` 推理（固定 `T_obs=177`）失配。
   - **根治**：在 [`yomi/model.py`](file:///home/ubuntu/doudizhu/yomi/model.py) 为 `BeliefDecoderConcat.forward()` 新增可选参数 `obs_pos_offset`，[`yomi/training/step.py`](file:///home/ubuntu/doudizhu/yomi/training/step.py) 在动态切片时透传原始 `orig_t_obs=177`，生成精确 `position_ids = [0..target_t-1, 177, 178..]`。修复后复测：FP32 **`5,876.9 roots/s`**（`trn: 3.40s -> 1.83s`，**-46.2%**），**`val_nll=0.257786, acc=0.87556`**（与满长 177 四位小数完全一致！单测断言 logit 最大误差 `< 1e-5`）。
3. **4 卡 DDP 多进程同时写盘竞态与 `--max-train-minutes` 边界死锁**：
   - 在 [`marvel/training/workflow.py`](file:///home/ubuntu/doudizhu/marvel/training/workflow.py) 与 [`yomi/training/workflow.py`](file:///home/ubuntu/doudizhu/yomi/training/workflow.py) 的 `save()` 内补充 `if not self.runtime.is_primary: return` 防御护栏，彻底根绝非主 rank 并发写 `ckpt_*.pt.tmp` 竞态；在 [`vrpo.py`](file:///home/ubuntu/doudizhu/marvel/training/vrpo.py)、[`distill.py`](file:///home/ubuntu/doudizhu/marvel/distill.py)、[`yomi/training/trainer.py`](file:///home/ubuntu/doudizhu/yomi/training/trainer.py) 中仅由 rank 0 广播 `(time_budget_hit, should_stop)`，杜绝跨 rank 时钟微差引发 DDP 死锁。
4. **`opponent_pool` 在编译态下的动态形状对齐与显存裕度校准**：
   - 同步修复 [`marvel/runtime/opponent_pool.py`](file:///home/ubuntu/doudizhu/marvel/runtime/opponent_pool.py) 在 CUDA 编译模式下统一使用 `seq_buckets=(128,)`（消除 opponent pool 触发动态形状重编译）。
   - Stage 4 稳态冒烟发现：纯自博弈仅占 `15.2 GiB` 的 `u=128` 叠加 2 个锚点对手 + `seat_mask` 编译图后显存升至 `23.5 GiB` 并触发 OOM；切换为 **`u=64`（`C=4096` 时 `GA=4`，`C=8192` 时 `GA=8`）** 后，峰值显存稳定回落至 **`17,174 MiB`（4 卡逐 MiB 对称，保留 7.4 GiB 裕度）**，且吞吐几乎无损（`603.4+ g/s`）。
5. **PyTorch 2.13 Inductor + BF16 Backward 数值稳定性边界定位**：
   - 跨 VRPO 与在线蒸馏一致发现：在 `Agent` 含 `masked_fill(finfo.min)` 的完整训练反向中，**`BF16 + torch.compile(inductor)`** 在大 batch 多步后可能出现 `avail_probs` NaN（无论 `muon_cast_dtype` 为 `bf16` 还是 `fp32`）；而 **纯 FP32 + `torch.compile(inductor)`（`646.9 g/s`）**、**解耦 BF16 Rollout + FP32 Learner + `torch.compile`（`798.5 g/s`）** 与 **全 BF16 Eager（`818.5 g/s`）** 均 100% 数值稳定零 NaN。此外，离线搜索蒸馏与 Yomi 因 batch/序列维高度动态，Inductor 动态编译易失败，采用 Eager + 静态/动态切片即可达到 88.7%–94.0% 扩展效率且零预热开销。

---

## 三、精度帕累托分析与数值安全结论（Precision Pareto）

### 3.1 VRPO 三档精度帕累托（`22.77M`, `C=8192, R=4096, MB=4, GA=4`）

| 精度档位 | 1×4090 吞吐 | **4×4090 吞吐** | 4 卡效率 | `collect` | `policy_upd` | `critic_upd` | 峰值显存 / 卡 | 数值稳定性 | 推荐适用场景 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **纯 FP32 (`high`) + Compiled** | `176.5 g/s` | **`641.5–646.9 g/s`** | **90.9%** | `5.29 s` | `3.15 s` | `3.69 s` | `15,468 MiB` | **100% 稳定（0 伪裁剪）** | **默认正式冲榜首选**（尤其 `clip_coef=0.02` 精调） |
| **BF16 Rollout + FP32 Learner + Compiled** | `237.2 g/s` | **`798.5 g/s`** (+24.5%) | **84.2%** | `2.59 s` | `3.46 s` | `3.69 s` | `12,282 MiB` | **稳定**（见下审计） | 早期大探索或 `clip_coef >= 0.05` 阶段 |
| **全 BF16 (Eager)** | `244.5 g/s` | **`818.5 g/s`** (+27.6%) | **83.7%** | `3.42 s` | `3.22 s` | `2.97 s` | `10,659 MiB` | **稳定（必须 Eager）** | 极速预研/大规模 58M 摸底 |
| 全 BF16 + Compiled (`inductor`) | — | FAIL (`NaN`) | — | — | — | — | — | **禁用**（Inductor BF16 bwd NaN） | 禁止使用 |

**同批状态精确数值审计（64 局 / 2,501 决策步，`exp009_seg2_swa3.pt`）**：
- BF16 vs FP32 策略概率差异：`mean |Δp| = 0.000878`, `p99 |Δp| = 0.01367`, `max |Δp| = 0.04765`
- BF16 vs FP32 Critic Q 值差异：`mean |ΔQ| = 0.00975`, `p99 |ΔQ| = 0.07162`, `max |ΔQ| = 0.22263`；Iter-0 `qv_lbd_loss` 差值仅 `0.000218` (`0.33662` vs `0.33684`)
- **解耦模式重要度采样比率审计 (`r = π_FP32(a|s) / π_BF16(a|s)`)**：`mean |r-1| = 0.00398`, **`p99 |r-1| = 0.05000`**, `max |r-1| = 0.11147`；在紧裁剪 `clip_coef = 0.02` 下，**Iter-0 即触发 `6.16%` 伪裁剪**（`kl_ref = 6.25e-5`），而纯 FP32 Iter-0 裁剪率为 `0.00%`。
- **结论**：严格锁定 **纯 FP32 (`high`) + Compiled** 为 Phase 2B 正式 VRPO 默认安全档；若使用解耦档加速（`+24.5%`），需确保 `clip_coef >= 0.05`。

### 3.2 蒸馏与 Yomi 2.0 精度无损性判定（FP32 vs BF16）

| 训练线 | 验证口径 | FP32 (`high`) 指标 | BF16 指标 | 精度差异 (`BF16 - FP32`) | 速度收益 | **最终推荐精度** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **离线搜索教师蒸馏** (`3k` HYB, 10 ep, `eff_B=512`) | `policy_kl` / `top1_agree` / `q_mae` | `0.0817` / `0.9983` / `0.2215` | `0.0821` / `0.9973` / `0.2219` | `+0.0004` / `-0.0010` / `+0.0004` | `+17.0%` (`b=256`: `7,521 vs 6,425 samp/s`) | **推荐 BF16 (Eager)**（零退化，显存 `-26%`） |
| **在线蒸馏** (`22.77M`, `C=4096`) | 4 iter `policy_kl` / `top1_agree` | `0.5337` / `0.7097` (`comp`) | `0.5530` / `0.6917` (`eager`) | 微小（冷启初期） | `+11.4%` (`651.7 vs 584.9 g/s`)，58M `+24%` | **推荐 BF16 (Eager)**（稳健；精调可选 FP32 comp） |
| **Yomi 2.0 信念模型** (`4.94M`, 同种子 22–24步, RoPE保真) | 留出 `val_nll` / `val_acc` / `val_rtg_mae` | `0.25454` / `0.87700` / `1.1079` | `0.25473` / `0.87684` / `1.1221` | **`+0.00019` / `-0.00016`** / `+0.014` | `+9.7%`（`4.94M`: `8,172 vs 7,448`）；**`+34.4%`**（`19.44M`: `5,525 vs 4,111`） | **推荐 BF16 (Eager)**（NLL/Acc 零退化，19M 扩容优势显著） |

---

## 四、最优配置速查表与大模型扩容显存边界（Active + Preview）

所有最优参数已沉淀为 4 份机器可读 JSON 档案与 3 份一键启动脚本（内置最优 `NCCL_CUMEM_ENABLE=0` 与 `OMP_NUM_THREADS=8`）：

### 4.1 现役规模（`22.77M` MARVEL / `4.94M` Yomi）与扩容前瞻（`58.04M` MARVEL / `19.44M` Yomi）速查表

| 档位 / Preset | 对应 JSON 档案与启动脚本 | 关键超参（全局 `C/R/MB/GA/u/compile/amp`） | 实测吞吐 | 峰值 VRAM / 卡 | OOM 边界与安全备注 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **VRPO 22.77M 安全峰值** | [`cuda_4x4090_vrpo_med.json`](file:///home/ubuntu/doudizhu/configs/cuda_4x4090_vrpo_med.json)<br>`PRESET=safe_fp32_c8192 bash scripts/launch_4x4090_vrpo.sh` | FP32 `high`, `C=8192, R=4096, MB=4, GA=8 (u=64)` 或纯自博弈 `GA=4 (u=128)`, `S=2, Comp(T=128), OMP=8` | **`646.9 g/s`** (`u=128`)<br>~`620+ g/s` (`u=64`) | `15,468 MiB` (`u=128`)<br>`~11–17 GiB` (`u=64`含池) | `C=8192, u=256` 达 `23,173 MiB` 逼近极限；开 `opponent_pool` 必须用 **`u=64`** |
| **VRPO 22.77M 快速反馈** | `PRESET=safe_fp32_c4096 bash scripts/launch_4x4090_vrpo.sh` | FP32 `high`, `C=4096, R=4096, MB=4, GA=4 (u=64)`, `S=2, Comp(T=128), OMP=8` | **`603–619 g/s`** (`6.6–6.8 s/it`) | `7,916 MiB`（含池 `17,174 MiB`） | Stage 4 30 iter + 3 probes + 9 pool iters 零 OOM 验证通过 |
| **离线搜索教师蒸馏 22.77M** | [`cuda_4x4090_distill_med.json`](file:///home/ubuntu/doudizhu/configs/cuda_4x4090_distill_med.json)<br>`MODE=offline bash scripts/launch_4x4090_search_distill.sh` | BF16 Eager, `b=256/rank (eff=1024)`, `GA=1, workers=4, OMP=8`, `endgame_w=2.0, bomb_w=3.0` | **`7,520.5 samples/s`** (`FP32: 6,425.2`) | `3,586 MiB` (`FP32: 4,876 MiB`) | `b=512` 达带宽平台 (`7,503 samp/s`)；禁用 `--use-compile` |
| **在线蒸馏 22.77M→22.77M** | `MODE=online_22m bash scripts/launch_4x4090_search_distill.sh` | BF16 Eager, `C=4096, R=2048, MB=4, GA=2 (u=128), S=2, dyn-slice` | **`651.7 g/s`** (`FP32 Comp: 584.9`) | `8,944 MiB` (`FP32 Comp: 12,091 MiB`) | `BF16 Comp u=128` 不稳定，推荐 BF16 Eager 或 FP32 Comp |
| **Yomi 2.0 4.94M** | [`cuda_4x4090_yomi_med.json`](file:///home/ubuntu/doudizhu/configs/cuda_4x4090_yomi_med.json)<br>`PRESET=med_5m_bf16 bash scripts/launch_4x4090_yomi.sh` | BF16 Eager (`FP32: med_5m_fp32`), `R=512, I=177, mb=1024 (FP32: 512)`, RoPE 保真 `dyn-slice`, `OMP=8` | **`8,172 roots/s`** (`FP32: 7,448`) | `15,271 MiB` (`FP32: 11,102 MiB`) | FP32 `mb=1024` 占 `20,886 MiB`；禁用 `--use-compile` |
| **前瞻 · MARVEL 58.04M VRPO** | [`cuda_4x4090_scale_preview.json`](file:///home/ubuntu/doudizhu/configs/cuda_4x4090_scale_preview.json)<br>`PRESET=scale_58m_fp32 bash scripts/launch_4x4090_vrpo.sh` | `384/512/8L/8H/4s/2a/3f` (`58,038,274` params); FP32 Comp `C=4096, R=2048, GA=4 (u=64)` | **`278.0 g/s`** (`BF16 Eager: 323.1`, `Comp: 457.7`) | `14,816 MiB` (`BF16: 11,376 MiB`) | **OOM 边界**：FP32 `u=128` > 24 GiB OOM；FP32 安全上限 **`u=64`**（9.7 GiB 裕度） |
| **前瞻 · 22.77M→58.04M 在线扩容** | `MODE=online_58m bash scripts/launch_4x4090_search_distill.sh` | BF16 Eager, `C=4096, R=2048, MB=4, GA=4 (u=64)` | **`501.9 g/s`** (`BF16 Comp: 599.2`, `FP32: 403.4`) | `8,661 MiB` (`Comp: 10,891 MiB`) | Stage 4 15 iters 稳态实测 `504.4 g/s`，15.5 GiB 显存裕度 |
| **前瞻 · Yomi 2.0 19.44M** | `PRESET=large_19m_bf16 bash scripts/launch_4x4090_yomi.sh` | `h512/6L/8H/2b + RTG` (`19,439,106` params); BF16 Eager `R=512, mb=512` (`FP32: R=256, mb=256`) | **`5,525 roots/s`** (`FP32: 4,111`) | `15,357 MiB` (`FP32: 10,890 MiB`) | **OOM 边界**：BF16 `mb=1024` > 24 GiB OOM；FP32 `mb=512` 达 `21,035 MiB`，安全推荐 `mb=256` |

---

## 五、三线稳态冒烟验证、双机回归测试、清场与双端归档证据

### 5.1 Stage 4 三线真实 CLI 4×4090 稳态冒烟摘要（详细数据见 [`smokes_summary.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_phase2a_perf/smokes/smokes_summary.json)）

1. **VRPO 4×4090 生产入口冒烟（`torchrun -m marvel.train`，纯 FP32 `high`，续训 `exp009_seg2_swa3.pt`，`u=64`, `--opponent-pool-prob 0.25`, `--probe-interval 15`, `--max-train-minutes 5.5`）**：
   - 运行 **30 轮完整迭代（`iter 1257–1286`，`122,880` 局）**，触发 **9 轮双锚点对手池自博弈** 与 **3 次贪心双锚点微探针**（单次双锚点 256 局仅耗时 `9.8s`）：
     - `iter 1257`: `anchor0 (exp009)` WP=`0.5000`, ADP=`-0.0117`; `anchor1 (base_26411)` WP=`0.5293`, ADP=`+0.1016`
     - `iter 1260`: `anchor0` WP=`0.4980`, ADP=`-0.0156`; `anchor1` WP=`0.5254`, ADP=`+0.0820`
     - `iter 1275`: `anchor0` WP=`0.5000`, ADP=`+0.0156`; `anchor1` WP=`0.5234`, ADP=`+0.0938`
   - 稳态指标收敛健康且 **0 NaN / 0 Inf / 0 死锁**：`critic/qv_lbd_loss: 0.4401 → 0.2566`、`agent/kl_unif: 0.7720 → 0.7404`、`agent/clip_frac: 0.1539 → 0.1318`，成功原子保存 `ckpt_1275.pt` 与时间预算收口 `ckpt_1286.pt`（各 `206 MiB`）。
   - **4 卡硬件均衡度**：GPU 0/1/2/3 峰值显存 **`17,174 / 17,174 / 17,174 / 17,174 MiB`**（4 卡完全对称，剩余 7.4 GiB），平均利用率 `70.1% / 72.1% / 69.0% / 71.9%`（峰值均 100%），最高温度 `60–63°C`。
2. **蒸馏双管线冒烟（在线扩容 + 离线搜索教师）**：
   - **在线扩容蒸馏 (`torchrun -m marvel.distill`，`22.77M → 58.04M`，BF16 Eager，15 轮 / `61,440` 局)**：稳态 **`8.12 s/it` (`504.4 g/s`)**，仅用 2.1 分钟即实现 `policy_kl: 0.6441 → 0.4452`、`critic_huber: 1.2564 → 0.4385`、`critic_mae: 1.2708 → 0.6389`（0 NaN），4 卡峰值显存 `8,968–9,008 MiB`，保存 `ckpt_15.pt`（`519 MiB`）。
   - **离线搜索教师导出与 4 卡蒸馏 (`export_search_teacher_dataset.py` + `train_search_distill.py`)**：
     - 导出端用真实 `HYB_r2_t092_r3_minp6_b64_beta4` 引擎导出 **3,000 条高熵决策样本**（8 分片共 `3.486 MiB`，**`1,218.5 B/样本`**，30 万条仅占 **`348.6 MiB`**；阶段分布 `2,664 midgame / 334 endgame / 2 bomb_divergence`，`base_diverged_rate=2.37%`；含 8 进程冷启动总吞吐 `14.52 dec/s`，详见 [`search_teacher_3k_manifest.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_phase2a_perf/search_teacher_3k_manifest.json)）。
     - 蒸馏端等有效批量（`eff_B = 512`，10 epochs，stage weights `endgame=2.0, bomb_div=3.0`）三组对齐验证：**4 卡 BF16 (`4,567.6 samp/s`, `ep10 kl=0.0821, top1=0.9973, q_mae=0.2219`)**、**4 卡 FP32 (`4,726.5 samp/s`, `ep10 kl=0.0817, top1=0.9983, q_mae=0.2215`)**、**1 卡 BF16 GA=4 (`1,301.0 samp/s`, `ep10 kl=0.0844, top1=0.9977, q_mae=0.2296`)** 收敛轨迹严格一致，保存 `search_distill_final.pt`（`87 MiB`）。
3. **Yomi 2.0 4×4090 生产入口冒烟（`torchrun -m yomi.train`，续训 `yomi_exp002_ckpt_15000.pt`，含 RoPE 保真动态切片）**：
   - **FP32 (`high`, `R=512, mb=512`)**：22 步（`1,092,479` roots / `150.4s` = **`7,264 roots/s` 含 2 次验证**），`val_nll: 0.25546 → 0.25454`，`val_acc: 0.87655 → 0.87700`，峰值显存 `11,812–11,850 MiB`，保存 `ckpt_15022.pt`（`39 MiB`）。
   - **BF16 (`R=512, mb=1024`)**：24 步（`1,193,085` roots / `153.5s` = **`7,773 roots/s` 含 2 次验证**），`val_nll: 0.25572 → 0.25473`（差 `+0.00019`），`val_acc: 0.87639 → 0.87684`（差 `-0.00016`），峰值显存 `16,264–16,312 MiB`，保存 `ckpt_15024.pt`（`39 MiB`）。两者均 0 NaN、4 卡对称、时间预算平滑退出。

### 5.2 双机全套回归测试与远端零残留清场核验

- **本机 CPU 全套单测**：`pytest kagami/tests/test_search_exp011_parity.py marvel/tests/test_stage0_post_training.py marvel/tests/test_torchtpu_migration.py marvel/tests/test_cuda_4x4090_ddp.py -q` → **`50 passed, 1 skipped in 134.23s`**（仅跳过 1 项 CUDA 专属测试，CPU/TPU 向后兼容性 100% 保持）。
- **远端 `compshare` CUDA 全套单测**：同命令 → **`51 passed in 125.10s`**（0 failed, 0 skipped，100% 全绿）。
- **远端清场与健康核验（2026-12-05T08:47:21Z）**：
  - 临时目录已彻底删除：`/dev/shm/doudizhu_perf_tmp`、`/tmp/torchinductor_*`、`/root/.cache/pip`
  - `nvidia-smi --query-compute-apps`：**空 (`[]`)**，4× RTX 4090 全部 `0%` 利用率、`1 MiB / 24564 MiB`、`27–30°C`、`15–32W`
  - 磁盘与共享内存：`/` 剩余 **`47 GiB / 50 GiB`（仅用 7%，远高于 30 GiB 红线）**；`/dev/shm` 剩余 **`128 GiB / 128 GiB`（仅用 1%）**
  - `compshare:8080` Nginx 监控面板：**1 master + 2 workers (`PID 11527/11528/11529`) 正常运行，`curl -sI http://127.0.0.1:8080` 返回 `HTTP/1.1 200 OK`**
  - 全部 3 个远端核心权重与本机 `champion_ledger.json` SHA-256 逐字节校验未变动。

### 5.3 核心代码改动清单与双端归档索引（本地 + Google Drive）

- **本机核心代码改造（已单向 `rsync` 同步至远端 `/workspace/doudizhu`）**：
  - 分布式与采样底座：[`marvel/runtime/distributed.py`](file:///home/ubuntu/doudizhu/marvel/runtime/distributed.py)、[`marvel/runtime/orchestra.py`](file:///home/ubuntu/doudizhu/marvel/runtime/orchestra.py)、[`marvel/runtime/sampler.py`](file:///home/ubuntu/doudizhu/marvel/runtime/sampler.py)、[`marvel/runtime/compilation.py`](file:///home/ubuntu/doudizhu/marvel/runtime/compilation.py)、[`marvel/buffer.py`](file:///home/ubuntu/doudizhu/marvel/buffer.py)、[`marvel/model/tensordict.py`](file:///home/ubuntu/doudizhu/marvel/model/tensordict.py)、[`marvel/model/trainable.py`](file:///home/ubuntu/doudizhu/marvel/model/trainable.py)、[`marvel/optim/common.py`](file:///home/ubuntu/doudizhu/marvel/optim/common.py)、[`marvel/config.py`](file:///home/ubuntu/doudizhu/marvel/config.py)
  - 三线训练引擎与搜索蒸馏：[`marvel/training/vrpo.py`](file:///home/ubuntu/doudizhu/marvel/training/vrpo.py)、[`marvel/training/workflow.py`](file:///home/ubuntu/doudizhu/marvel/training/workflow.py)、[`marvel/runtime/opponent_pool.py`](file:///home/ubuntu/doudizhu/marvel/runtime/opponent_pool.py)、[`marvel/distill.py`](file:///home/ubuntu/doudizhu/marvel/distill.py)、[`scripts/eval_kagami_vs_marvel.py`](file:///home/ubuntu/doudizhu/scripts/eval_kagami_vs_marvel.py)、[`scripts/export_search_teacher_dataset.py`](file:///home/ubuntu/doudizhu/scripts/export_search_teacher_dataset.py)、[`scripts/train_search_distill.py`](file:///home/ubuntu/doudizhu/scripts/train_search_distill.py)、[`yomi/config.py`](file:///home/ubuntu/doudizhu/yomi/config.py)、[`yomi/model.py`](file:///home/ubuntu/doudizhu/yomi/model.py)、[`yomi/runtime/sampler.py`](file:///home/ubuntu/doudizhu/yomi/runtime/sampler.py)、[`yomi/training/step.py`](file:///home/ubuntu/doudizhu/yomi/training/step.py)、[`yomi/training/trainer.py`](file:///home/ubuntu/doudizhu/yomi/training/trainer.py)、[`yomi/training/workflow.py`](file:///home/ubuntu/doudizhu/yomi/training/workflow.py)
  - 压测、调优与单测：[`scripts/bench_nccl_4x4090.py`](file:///home/ubuntu/doudizhu/scripts/bench_nccl_4x4090.py)、[`scripts/cuda_4x4090_autotune.py`](file:///home/ubuntu/doudizhu/scripts/cuda_4x4090_autotune.py)、[`marvel/tests/test_cuda_4x4090_ddp.py`](file:///home/ubuntu/doudizhu/marvel/tests/test_cuda_4x4090_ddp.py)
- **Google Drive 归档清册**（父目录 `doudizhu/` ID: `1sb6iLR3s9gDNQ8Su_Wio5VKLMK6-Ut--`；本次新目录 `compshare_4x4090_phase2a_perf_tuning/` ID: **`1YkDndw3taklRW73KYxYHmJFC_uHVJv_d`**）：

| 归档文件 | 本地路径 | Google Drive File ID | 说明 |
| :--- | :--- | :--- | :--- |
| `cuda_4x4090_vrpo_med.json` | [`configs/cuda_4x4090_vrpo_med.json`](file:///home/ubuntu/doudizhu/configs/cuda_4x4090_vrpo_med.json) | `1phoTCDjEF_rkfISZFM88QnkZLC58gzHB` | VRPO 消融、15点网格、精度帕累托与数值审计 |
| `cuda_4x4090_distill_med.json` | [`configs/cuda_4x4090_distill_med.json`](file:///home/ubuntu/doudizhu/configs/cuda_4x4090_distill_med.json) | `1hqEEngSXg1IkIMZH0LEm-BMZbDjOGg1y` | 在线蒸馏 + 离线搜索蒸馏 4×4090 最优档案 |
| `cuda_4x4090_yomi_med.json` | [`configs/cuda_4x4090_yomi_med.json`](file:///home/ubuntu/doudizhu/configs/cuda_4x4090_yomi_med.json) | `1jFYVQeBZBDKMzgoxKCi_1mYf0vA1rX8K` | Yomi 2.0 网格、RoPE 保真验证与 FP32/BF16 对齐 |
| `cuda_4x4090_scale_preview.json` | [`configs/cuda_4x4090_scale_preview.json`](file:///home/ubuntu/doudizhu/configs/cuda_4x4090_scale_preview.json) | `1N8gNpQwS7Uv23Oo-PQXymkzs9ONrxrVH` | 58.04M MARVEL & 19.44M Yomi 扩容显存/吞吐标定 |
| `nccl_matrix.json` | [`runs/compshare_4x4090_phase2a_perf/nccl_matrix.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_phase2a_perf/nccl_matrix.json) | `1tjsFrAfwvoLlusoIbmj_U5xHRJ7WeFel` | 17 组 NCCL 通信矩阵基准原始数据 |
| `nccl_shm_followup.json` | [`runs/compshare_4x4090_phase2a_perf/nccl_shm_followup.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_phase2a_perf/nccl_shm_followup.json) | `19dKA9tWOj5Buibgy4jYpQC2ohk-sp_X9` | 10 组 POSIX SHM 细化基准原始数据 |
| `search_teacher_3k_manifest.json` | [`runs/compshare_4x4090_phase2a_perf/search_teacher_3k_manifest.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_phase2a_perf/search_teacher_3k_manifest.json) | `1Bx02Ef-AJZ_Oe0aXwJV4TTjoYGCwxmQr` | 3,000 条真实 HYB 搜索教师样本元数据清单 |
| `vrpo_bf16_pareto_followup.json` | [`runs/compshare_4x4090_phase2a_perf/vrpo_bf16_pareto_followup.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_phase2a_perf/vrpo_bf16_pareto_followup.json) | `1Uy8xf8GZdoVhFWHJNuraa6jNHWWv13r3` | 全 BF16 Eager vs Compiled 专项复测数据 |
| `smokes_summary.json` | [`runs/compshare_4x4090_phase2a_perf/smokes/smokes_summary.json`](file:///home/ubuntu/doudizhu/runs/compshare_4x4090_phase2a_perf/smokes/smokes_summary.json) | `1vx4ZTO85kOmnbB9SpdC4xRsqScOh6izZ` | Stage 4 三线稳态冒烟、探针与 4 卡均衡遥测汇总 |
| `launch_4x4090_vrpo.sh` | [`scripts/launch_4x4090_vrpo.sh`](file:///home/ubuntu/doudizhu/scripts/launch_4x4090_vrpo.sh) | `1ZJixuMhhRe0yfQSESCRFVtepufBcDrnO` | 4×4090 VRPO 一键启动脚本（含 6 档 Preset） |
| `launch_4x4090_search_distill.sh` | [`scripts/launch_4x4090_search_distill.sh`](file:///home/ubuntu/doudizhu/scripts/launch_4x4090_search_distill.sh) | `1vGS-AxeiiihwIb-2ukcBg5P431ZAua66` | 4×4090 导出/离线蒸馏/在线扩容一键启动脚本 |
| `launch_4x4090_yomi.sh` | [`scripts/launch_4x4090_yomi.sh`](file:///home/ubuntu/doudizhu/scripts/launch_4x4090_yomi.sh) | `1n1jPPEklXrLuOWu8Adqq_td3skDYy-z6` | 4×4090 Yomi 2.0 一键启动脚本（4.94M & 19.44M） |
| `compshare_4x4090_phase2a_perf_tuning_report.md` | [`docs/compshare_4x4090_phase2a_perf_tuning_report.md`](file:///home/ubuntu/doudizhu/docs/compshare_4x4090_phase2a_perf_tuning_report.md) | `1fhcIB_OxPX14g5LccjQIxwEnrUuH2w6v` | 本完整 Phase 2A 调优报告 |

---

## 六、Phase 2B 正式 Expert Iteration 冲榜与大模型扩容墙钟预算测算

基于 Phase 2A 实测稳态吞吐，可直接精准规划下一阶段（Phase 2B）三条冲榜主线及精确墙钟时间：

| Phase 2B 任务主线 | 执行命令（一键复用） | 目标样本 / 规模 | 实测吞吐依据 | **预计墙钟时间** | 磁盘 / 显存需求 |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Track A-1：30 万条 HYB 搜索教师数据集导出** | `MODE=export bash scripts/launch_4x4090_search_distill.sh --target-samples 300000 --out-dir /workspace/doudizhu/data/search_teacher_300k` | `300,000` 高熵决策步 | `29.49 dec/s`（Phase 1 稳态）至 `14.5 dec/s`（含冷启软分布） | **2.8 – 4.5 h** | 磁盘仅 **`349 MiB`** |
| **Track A-2：4×4090 离线搜索教师蒸馏 (`22.77M`)** | `MODE=offline bash scripts/launch_4x4090_search_distill.sh --dataset-dir ... --init-checkpoint shared_ckpts/exp009_seg2_swa3.pt --epochs 6 --save-checkpoint` | `300k × 6 ep = 1.8M` 步 | `7,520.5 samples/s` (BF16) / `6,425.2` (FP32) | **4.0 – 4.7 min** | `3.6–4.9 GiB/卡` |
| **Track A-3：4×4090 纯 FP32 VRPO 精调冲榜 (`22.77M`)** | `PRESET=safe_fp32_c8192 bash scripts/launch_4x4090_vrpo.sh --resume-from ... --opponent-pool-prob 0.25 --probe-interval 50` | `5M – 10M` 对局 | `603–647 g/s` (`2.17M–2.33M g/h`) | **2.2 – 4.6 h**（对比 TPU 需 16.2 h） | `11–17 GiB/卡`（`u=64` 安全） |
| **Track B-1：`22.77M → 58.04M` 在线扩容冷启蒸馏** | `MODE=online_58m bash scripts/launch_4x4090_search_distill.sh --teacher-checkpoint shared_ckpts/exp009_seg2_swa3.pt --total-iterations 500` | `2.05M` 对局 | `501.9 g/s` (BF16 Eager) / `599.2` (Comp) | **0.95 – 1.13 h** | `8.7–10.9 GiB/卡` |
| **Track B-2：`58.04M` 纯 FP32 VRPO 大模型冲榜** | `PRESET=scale_58m_fp32 bash scripts/launch_4x4090_vrpo.sh --resume-from ... --opponent-pool-prob 0.25` | `5M – 10M` 对局 | `278.0 g/s` (`1.00M g/h`, 纯 FP32 Comp) | **5.0 – 10.0 h** | `14.8 GiB/卡`（9.7 GiB 裕度） |
| **Track C：Yomi 2.0 同步升级（`4.94M` 续训 / `19.44M` 扩容）** | `PRESET=med_5m_bf16` 或 `large_19m_bf16 bash scripts/launch_4x4090_yomi.sh ...` | `100M` roots | `8,172 roots/s` (`4.94M`) / `5,525` (`19.44M`) | **3.4 h** (`4.94M`) / **5.0 h** (`19.44M`) | `15.3–15.4 GiB/卡` |

**建议 Phase 2B 执行顺序**：
1. 先跑 **Track A**（总计仅 **~6–9 小时**完成「30 万 HYB 搜索教师导出 → 4 分钟离线蒸馏 → 5M–10M 纯 FP32 VRPO 精调 + 全量双角色评测」），以最低风险冲击现役总冠军 `exp009_seg2_swa3.pt`；
2. 同步或接续推进 **Track B**（`1.1 h` `22.77M→58.04M` 在线扩容蒸馏 + `5–10 h` `58.04M` 纯 FP32 VRPO），验证 `2.55×` 模型容量能否进一步打破 22.77M 策略与 Q 值拟合上限；
3. 待新总冠军落地后，用 **Track C**（`3.4–5.0 h`）基于新冠军策略分布重训或扩容 Yomi 2.0，为下一轮 Expert Iteration 提供更精准的隐信息信念采样器。
