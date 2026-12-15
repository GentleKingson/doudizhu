# Phase 2A：4×RTX 4090 三线训练引擎性能优化与配置档案

- **日期与硬件**：2026-12-05，4×RTX 4090 (24.5 GiB/卡，PCIe `SYS` 无 NVLink)、56 vCPU (AMD EPYC 7542)、256 GiB RAM、PyTorch `2.13.0+cu132` / Triton `3.7.1` / NCCL `2.29.7`
- **Google Drive 归档**：`doudizhu/compshare_4x4090_phase2a_perf_tuning/`（Folder ID `1YkDndw3taklRW73KYxYHmJFC_uHVJv_d`）
- **配置档案**：[cuda_4x4090_vrpo_med.json](../configs/cuda_4x4090_vrpo_med.json)、[cuda_4x4090_distill_med.json](../configs/cuda_4x4090_distill_med.json)、[cuda_4x4090_yomi_med.json](../configs/cuda_4x4090_yomi_med.json)、[cuda_4x4090_scale_preview.json](../configs/cuda_4x4090_scale_preview.json)

## 1. 三线吞吐总览（vs Phase 1 基线 & TPU `v5e-1`）

| 任务线 | 模型规模 | 精度模式 | Phase 1 (4×4090) | TPU `v5e-1` (BF16) | **Phase 2A 4×4090** | 1×4090 参考 | 4 卡效率 | 峰值显存 / 卡 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **VRPO 默认安全档 (`C=8192`)** | `22.77M` | 纯 FP32 (`high`) | `183.0 g/s` | `171.9 g/s` | **`646.9 g/s`** (`12.66 s/it`) | `176.5 g/s` | `90.9%` | `15,468 MiB` |
| **VRPO 快速迭代 (`C=4096`)** | `22.77M` | 纯 FP32 (`high`) | `183.0 g/s` | `171.9 g/s` | **`618.9 g/s`** (`6.62 s/it`) | `176.5 g/s` | — | `15,223 MiB` |
| **VRPO 含对手池 (`u=64`)** | `22.77M` | 纯 FP32 (`high`) | `183.0 g/s` | `171.9 g/s` | **`603.4 g/s`** (`6.79 s/it`) | — | — | `7,916 MiB`（含池 `17,174`） |
| VRPO 解耦高吞吐 | `22.77M` | BF16 Rollout + FP32 Learner | `183.0 g/s` | `171.9 g/s` | **`798.5 g/s`** (`10.26 s/it`) | `237.2 g/s` | `84.2%` | `12,282 MiB` |
| VRPO 全 BF16 (Eager) | `22.77M` | 全 BF16 (Eager) | `220.5 g/s` | `171.9 g/s` | **`818.5 g/s`** (`10.01 s/it`) | `244.5 g/s` | `83.7%` | `10,659 MiB` |
| 在线蒸馏 (`marvel/distill.py`) | `22.77M→22.77M` | FP32 (Comp) / BF16 (Eager) | — | — | `584.9` / **`651.7 g/s`** | `157.7 g/s` | `89.6%` | `12,091` / `8,944 MiB` |
| 离线搜索蒸馏 (`train_search_distill`) | `22.77M` | BF16 / FP32 (Eager, `b=256`) | — | — | **`7,520.5`** / `6,425.2 samp/s` | `2,120.4 samp/s` | `88.7%` / `90.9%` | `3,586` / `4,876 MiB` |
| Yomi 2.0（含 RoPE 保真修复） | `4.94M` | BF16 / FP32 (Eager, `R=512`) | — | — | **`8,172`** / `7,448 roots/s` | `1,679` / `1,584` (`R=64`) | `94.0%` / `93.4%` | `15,271` / `11,102 MiB` |
| 前瞻：MARVEL VRPO | `58.04M` | FP32 (Comp, `u=64`) / BF16 (Eager/Comp) | — | — | **`278.0`** / `323.1` / `457.7 g/s` | — | — | `14,816` / `11,376` / `12,527 MiB` |
| 前瞻：在线扩容蒸馏 | `22.77M→58.04M` | BF16 (Eager / Comp) | — | — | `501.9` / **`599.2 g/s`** | — | — | `8,661` / `10,891 MiB` |
| 前瞻：Yomi 2.0 | `19.44M` | BF16 / FP32 (Eager) | — | — | **`5,525`** / `4,111 roots/s` | — | — | `15,357` / `10,890 MiB` |

## 2. 关键优化与归因消融

### 2.1 NCCL 2.29.7 容器 SHM 修复（通信提速 7.06×）

通过 [scripts/bench_nccl_4x4090.py](../scripts/bench_nccl_4x4090.py) 排查 27 组矩阵：NCCL 2.29.7 + CUDA 13.2 默认 `NCCL_CUMEM_ENABLE=1` 在受限容器 IPC 下导入 CUMEM 失败并退回损坏的 0 字节 `/dev/shm/nccl-`。设置 **`NCCL_CUMEM_ENABLE=0 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo`** 恢复原生 POSIX `/dev/shm` mmap：

| NCCL 配置 | 91 MiB FP32 AllReduce (BusBW) | 45.5 MiB BF16 AllReduce (BusBW) | 1 MiB 延迟 | 说明 |
|---|---:|---:|---:|---|
| 默认 (`CUMEM=1`) | — | — | — | 崩溃（`/dev/shm/nccl-` size 0） |
| `SHM=0 P2P=0 IB=0`（Phase 1） | `107.40 ms` (`1.33 GB/s`) | `53.08 ms` (`1.35 GB/s`) | `1.824 ms` | 全 Socket 瓶颈 |
| `SHM=0 lo NTHREADS=4 NSOCKS=4` | `59.95 ms` (`2.39 GB/s`) | `30.10 ms` (`2.38 GB/s`) | `0.905 ms` | Socket 上限 |
| `CUMEM=0 P2P=0 SHM_USE_CUDA_MEMCPY=1` | `14.55 ms` (`9.84 GB/s`) | `7.29 ms` (`9.82 GB/s`) | `0.298 ms` | **禁用**：多线程 VRPO 有死锁风险 |
| **`CUMEM=0 P2P=0 IB=0 IFNAME=lo`（锁定）** | **`15.22 ms` (`9.40 GB/s`)** | **`7.51 ms` (`9.54 GB/s`)** | **`0.194 ms`** | **91M 提速 7.06×，1M 延迟降 9.40×** |

### 2.2 4×4090 VRPO 逐层归因消融

固定 `22.77M`, FP32 `high`, `C=4096 (1024/rank)`, `R=2048 (512/rank)`, `MB=4, GA=8 (u=32)`, `ep=2/2`, `OMP=8`：

| 叠加步骤 | 卡数 | `iter_s` | `collect` | `critic_eval` | `policy_upd` | `critic_upd` | 显存 / 卡 | 吞吐 (`g/s`) | 单步净增 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1gpu_baseline_unopt` | 1 | `10.71` | `4.05` | `0.39` | `2.54` | `3.51` | `8,752 MiB` | `95.6` | 单卡基线 |
| `1gpu_optimized_eager` | 1 | `8.74` | `3.58` | `0.25` | `2.15` | `2.74` | `5,833 MiB` | `117.2` | +22.6% |
| `4gpu_socket_nosync0_unopt` | 4 | `18.68` | `4.35` | `0.40` | `5.26` | `8.43` | `8,839 MiB` | `219.2` | 4 卡未优化（57.3%） |
| `+ NCCL_CUMEM_ENABLE=0` | 4 | `12.33` | `4.36` | `0.40` | `3.24` | `4.07` | `8,839 MiB` | `332.2` | **+51.6%** |
| `+ no_sync() + gav + no_bcast_buf` | 4 | `11.49` | `4.26` | `0.40` | `2.88` | `3.68` | `8,811 MiB` | `356.4` | +7.3% |
| `+ CUDA step_packed + S=2 + PinH2D` | 4 | `11.09` | `3.80` | `0.40` | `3.22` | `3.62` | `7,316 MiB` | `369.3` | +3.6%（显存 -17%） |
| `+ CUDA 动态序列截断 (Eager)` | 4 | `9.90` | `3.71` | `0.25` | `3.01` | `2.89` | `5,725 MiB` | `413.9` | **+12.1%** |
| `+ CUDA torch.compile (T=128)` | 4 | **`7.17`** | `2.98` | `0.21` | `1.99` | `1.96` | `5,856 MiB` | **`571.1`** | **+38.0%** |
| `+ 网格调优 (C=8192, R=4096, u=128)` | 4 | `12.66` | `5.29` | `0.46` | `3.15` | `3.69` | `15,468 MiB` | **`646.9`** | **+13.3%**（总计 +195%） |

### 2.3 五项实测工程缺陷与修复

1. **4-Rank OpenMP 线程悬崖（`OMP >= 12` 吞吐暴跌 4×）**：`C4096_R2048_u128_Eager` 下 `OMP=8` 为 `502.2 g/s`，`OMP=12` 跌至 `138.3 g/s`，`OMP=14` 跌至 `125.5 g/s`（4 进程 × OpenMP 线程 + prefetch/sampler/NCCL proxy 争抢 libgomp futex）。已在 [distributed.py](../marvel/runtime/distributed.py) 将多卡默认上限锁为 `min(8, avail_cpus // world_size)`。
2. **Yomi 动态截断导致 RoPE 位置偏移（`val_nll +0.036`）**：截断 `obs_prefix_tokens` 使后续 `state_row`/`belief_rows` 的 RoPE 索引从 `177, 178..` 前移。在 [yomi/model.py](../yomi/model.py) 新增 `obs_pos_offset`，由 [yomi/training/step.py](../yomi/training/step.py) 透传 `orig_t_obs=177`。修复后 FP32 达 `5,876.9 roots/s`（`trn` 降 46.2%），`val_nll=0.257786` / `acc=0.87556` 与满长 177 四位小数一致（logit 误差 `< 1e-5`）。
3. **DDP 并发写盘与时长边界死锁**：在 `marvel/training/workflow.py` 与 `yomi/training/workflow.py` 的 `save()` 加 `if not self.runtime.is_primary: return`；在 `vrpo.py`/`distill.py`/`yomi/training/trainer.py` 由 rank 0 广播 `(time_budget_hit, should_stop)`。
4. **`opponent_pool` 编译形状与显存校准**：在 [opponent_pool.py](../marvel/runtime/opponent_pool.py) 统一 CUDA 编译 `seq_buckets=(128,)`。开双锚对手池时 `u=128` 显存升至 `23.5 GiB` 会 OOM，切换 `u=64`（`C=4096` 时 `GA=4`，`C=8192` 时 `GA=8`）后 4 卡显存对称稳在 `17,174 MiB`（吞吐 `603.4+ g/s`）。
5. **PyTorch 2.13 Inductor + BF16 反向 NaN**：含 `masked_fill(finfo.min)` 的 `Agent` 在 `BF16 + inductor` 下多步后可能出现 `avail_probs` NaN（无论 `muon_cast_dtype`）。**禁用全 BF16 + Compiled**；纯 FP32 + Compiled、解耦 BF16 Rollout + FP32 Learner + Compiled、全 BF16 Eager 均稳定零 NaN。离线蒸馏与 Yomi 维度动态，统一使用 Eager。

## 3. 精度帕累托与数值安全

### 3.1 VRPO 精度审计（`exp009_seg2_swa3.pt`，64 局 / 2,501 步）

- BF16 vs FP32：`mean |Δp| = 0.000878`（`p99 = 0.01367`, `max = 0.04765`）；`mean |ΔQ| = 0.00975`（`p99 = 0.07162`, `max = 0.22263`）。
- 解耦模式重要度比率 `r = π_FP32 / π_BF16`：`p99 |r-1| = 0.05000`, `max = 0.11147`；紧裁剪 `clip_coef=0.02` 下 Iter-0 触发 `6.16%` 伪裁剪（纯 FP32 为 `0.00%`）。
- **结论**：正式 VRPO 精调锁定**纯 FP32 (`high`) + Compiled**；解耦模式（`798.5 g/s`，+24.5%）仅建议在 `clip_coef >= 0.05` 时使用。

### 3.2 蒸馏与 Yomi 2.0（FP32 vs BF16）

| 训练线 | 验证指标 | FP32 (`high`) | BF16 | 差异 (`BF16 - FP32`) | 推荐 |
|---|---|---|---|---|---|
| 离线搜索蒸馏 (`3k` HYB, 10 ep) | `policy_kl / top1 / q_mae` | `0.0817 / 0.9983 / 0.2215` | `0.0821 / 0.9973 / 0.2219` | `+0.0004 / -0.0010 / +0.0004` | **BF16 Eager**（+17%，显存 -26%） |
| 在线蒸馏 (`22.77M`) | 4 iter `policy_kl / top1` | `0.5337 / 0.7097` (Comp) | `0.5530 / 0.6917` (Eager) | 微小 | **BF16 Eager**（+11.4%） |
| Yomi 2.0 (`4.94M`, RoPE 保真) | `val_nll / acc / rtg_mae` | `0.25454 / 0.87700 / 1.1079` | `0.25473 / 0.87684 / 1.1221` | `+0.00019 / -0.00016 / +0.014` | **BF16 Eager**（+9.7%；19M +34.4%） |

## 4. 启动脚本与 Preset 速查

三个一键脚本均内置 `NCCL_CUMEM_ENABLE=0` 与 `OMP_NUM_THREADS=8`：

| 任务 | 启动命令 | 关键参数 | 吞吐 | 峰值显存 / OOM 边界 |
|---|---|---|---|---|
| VRPO 22.77M (`C=8192`) | `PRESET=safe_fp32_c8192 bash scripts/launch_4x4090_vrpo.sh` | FP32 `high`, `C=8192, R=4096, MB=4, GA=8 (u=64)` | `620–647 g/s` | `11–17 GiB`（开对手池必须 `u=64`） |
| VRPO 22.77M (`C=4096`) | `PRESET=safe_fp32_c4096 bash scripts/launch_4x4090_vrpo.sh` | FP32 `high`, `C=4096, R=4096, MB=4, GA=4 (u=64)` | `603–619 g/s` | `7.9 GiB`（含池 `17.2 GiB`） |
| 离线搜索蒸馏 22.77M | `MODE=offline bash scripts/launch_4x4090_search_distill.sh` | BF16 Eager, `b=256/rank`, `endgame_w=2.0, bomb_w=3.0` | `7,521 samp/s` | `3.6 GiB`（禁用 compile） |
| 在线蒸馏 22M / 58M | `MODE=online_22m\|online_58m bash scripts/launch_4x4090_search_distill.sh` | BF16 Eager, `C=4096, R=2048, u=128/64` | `652 / 502 g/s` | `8.9 / 8.7 GiB` |
| Yomi 2.0 5M / 19M | `PRESET=med_5m_bf16\|large_19m_bf16 bash scripts/launch_4x4090_yomi.sh` | BF16 Eager, `R=512, mb=1024/512`, RoPE `dyn-slice` | `8,172 / 5,525 r/s` | `15.3 / 15.4 GiB`（19M `mb=1024` OOM） |
| VRPO 58.04M 前瞻 | `PRESET=scale_58m_fp32 bash scripts/launch_4x4090_vrpo.sh` | `384/512/8L/8H`, FP32 Comp, `C=4096, u=64` | `278.0 g/s` | `14.8 GiB`（FP32 `u=128` OOM） |

## 5. 稳态冒烟与回归测试

- **VRPO 4×4090 冒烟**（30 iters / `122,880` 局，含 9 轮双锚对手池与 3 次贪心微探针）：`0` NaN/Inf/死锁，4 卡显存对称 `17,174 MiB`，`qv_lbd_loss: 0.4401 → 0.2566`。
- **在线扩容 (`22.77M→58.04M`) 冒烟**（15 iters）：`504.4 g/s`，`policy_kl: 0.6441 → 0.4452`，`critic_mae: 1.2708 → 0.6389`。
- **离线搜索导出 + 蒸馏冒烟**：3,000 条 HYB 样本仅占 `3.486 MiB`（`1,218.5 B/样本`），1 卡 GA=4 vs 4 卡 FP32/BF16 等有效批量收敛一致。
- **Yomi 2.0 冒烟**：FP32 `7,264 roots/s` (`val_nll 0.25454`)、BF16 `7,773 roots/s` (`val_nll 0.25473`)，0 NaN。
- **单测回归**：本地 CPU `50 passed, 1 skipped`；远端 4×4090 `51 passed`。

> 后续基于本档案执行的 Phase 2B 完整 Expert Iteration 见 [compshare_4x4090_phase2b_ei_report.md](compshare_4x4090_phase2b_ei_report.md)。
