# DouDiZhu

斗地主策略训练、信念建模、在线搜索与部署推理代码库。支持本机 CPU、多卡 CUDA（4×RTX 4090 DDP）、Colab TorchTPU（`v5e-1`）训练与评测，以及脱离 PyTorch 的 C++ / `ggml` 全 7 档 CPU 推理引擎。

## 目录结构

- `marvel/`：策略与价值网络训练（`vrpo` / `ippo`）、离线与在线蒸馏（`marvel/distill.py`）、共享推理控制（`marvel/policy_controls.py`）和镜像配对评测（`marvel/eval/`）。
- `yomi/`：暗牌信念模型训练与自回归手牌采样。
- `kagami/`：斗地主推理连接器与搜索算法（`local-subgame`、`update-equiv`、`rollout-crn`、`critic-lookahead`、`endgame-exact`、`hybrid`）。
- `evaluations/`：多智能体评测主循环、Socket Worker 及外部基线接入（`perfectdou`、`douzero`、`fpdou`）。
- `nanopokerlib/`：C++/pybind11 斗地主环境、bit-pack 步进、语义信息集/历史解析、信念监督生成与多线程 C++ Alpha-Beta 残局求解器。
- `cpp_inference/`：基于官方 `ggml`（`third_party/ggml`）的 C++20 推理引擎与纯 C11 ABI，支持全 7 档 `L0–L6` CPU 推理。
- `configs/`：Colab TPU（`tpu_v5e1_*.json`、`tpu_v6e1_vrpo.json`）与 4×RTX 4090（`cuda_4x4090_*.json`）训练配置。
- `scripts/`：硬件启动脚本、性能分析与自动调参、配对评测、权重插值标定及 manifest 校验工具。

## 环境安装

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel cmake ninja
python -m pip install -e .[dev]
python -m pip install -v --no-build-isolation -e nanopokerlib
```

可选组件：

```bash
# W&B 日志
python -m pip install -e .[wandb]

# PerfectDou 外部基线（需要独立 Python 3.7 环境）
bash scripts/setup-perfectdou.sh --name perfectdou37
```

若需要纯 C/C++ 或 `ggml` CPU 推理，构建方式见 [cpp_inference/README.md](cpp_inference/README.md)。

## 常用命令

训练 MARVEL（支持 `vrpo` 与 `ippo`，默认 `game_name=doudizhu`）：

```bash
python -m marvel.train --algo-name vrpo --game-name doudizhu
python -m marvel.train --algo-name ippo --game-name doudizhu
```

基于冻结策略权重训练 Yomi 信念模型：

```bash
python -m yomi.train \
  --game-name doudizhu \
  --policy-checkpoint-path /path/to/policy.pt
```

离线搜索蒸馏（Expert Iteration）：

```bash
python scripts/train_search_distill.py --help
```

硬件一键启动脚本位于 `scripts/`：`launch_tpu_vrpo.sh`、`launch_4x4090_vrpo.sh`、`launch_4x4090_yomi.sh`、`launch_4x4090_search_distill.sh`。

外部基线 Socket 评测（`evaluations.run` 仅接受 `local-subgame` 和 `update-equiv` 两种搜索例程）：

```bash
python -m evaluations.run doudizhu \
  perfectdou \
  marvel=/path/to/policy.pt?action_temp=0 \
  --num-games 1024 --batch-size 128 --workers-per-gpu 2 \
  --eval-data external/PerfectDou/eval_data_10k.pkl \
  --logdir runs/doudizhu

python -m evaluations.run doudizhu \
  perfectdou \
  'marvel@yomi=/path/to/policy.pt@/path/to/belief.pt?routine=local-subgame&search_budget=64' \
  --num-games 1024 --batch-size 128
```

不依赖外部基线的镜像配对评测（含 `hybrid`、`endgame-exact`、`critic-lookahead` 与 `rollout-crn`）：

```bash
python scripts/eval_doudizhu_strength.py <policy_a.pt> <policy_b.pt|heuristic|random> --num-deals 512 --seed 20260401
python scripts/eval_kagami_vs_marvel.py --help
```

回归测试：

```bash
python -m compileall evaluations kagami marvel yomi
python -m pytest -q -m "not integration"
```

## 文档索引

- [docs/architecture.md](docs/architecture.md)：搜索例程、策略推理控制（`PolicyControlConfig`）、双权重路由与评测运行时说明。
- [docs/difficulty_tiers.md](docs/difficulty_tiers.md)：当前 V3 七档难度体系（`L0–L6`）、`Yomi 2.3`（Y1–Y19 TPU 引擎）、`L6` 混合搜索与 V0–V2 历史归档。
- [cpp_inference/README.md](cpp_inference/README.md)：C++ / `ggml` CPU 推理引擎、GGUF 导出、编译校验与 4 核 ARM64 实测数据。
- [docs/tpu_v5e1.md](docs/tpu_v5e1.md)：Colab TorchTPU `v5e-1` 适配、吞吐调优、常用命令与后训练实测记录。
- [docs/cuda_4x4090.md](docs/cuda_4x4090.md)：4×RTX 4090 DDP / NCCL 调优、启动配方、Go/No-Go 与 Expert Iteration 实测记录。
- [nanopokerlib/cpp/games/doudizhu/README.md](nanopokerlib/cpp/games/doudizhu/README.md)：C++ token 词表、288 维观测通道与语义信息集/历史字符串契约。

## License

MIT，见 [LICENSE](LICENSE)。
