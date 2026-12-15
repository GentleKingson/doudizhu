# Dou Dizhu

Training, belief modeling, online search, and evaluation stack for Dou Dizhu (MARVEL, Yomi, Kagami, and `nanopokerlib`), supporting CPU, CUDA (including 4×RTX 4090 DDP), and native TorchTPU (`v5e-1`).

## Repository Layout

- `marvel/`: policy/critic training (`vrpo`, `ippo`), offline search distillation (`marvel/distill.py`), inference controls (`marvel/policy_controls.py`), and paired duplicate-deal evaluation (`marvel/eval/`).
- `yomi/`: belief-model training and autoregressive hidden-card sampling.
- `kagami/`: Dou Dizhu inference engine and search routines (`local-subgame`, `update-equiv`, `rollout-crn`, `critic-lookahead`, `endgame-exact`, `hybrid`).
- `evaluations/`: multi-agent host loop, socket workers, and baseline runners (`perfectdou`, `douzero`, `fpdou`, `marvel`, `marvel@yomi`).
- `nanopokerlib/`: C++/pybind11 runtime for environment stepping, bit-packed step outputs, history parsing/reconstruction, belief supervision, and C++ Alpha-Beta endgame solving.
- `configs/`: hardware-tuned training presets for Colab TPU (`tpu_v5e1_*.json`, `tpu_v6e1_vrpo.json`) and 4×RTX 4090 (`cuda_4x4090_*.json`).
- `scripts/`: training launchers, autotuning/profiling tools, evaluation suites, and difficulty-tier manifest builders/validators.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel cmake ninja
python -m pip install -e .[dev]
python -m pip install -v --no-build-isolation -e nanopokerlib
```

Optional extras:

```bash
# W&B logging
python -m pip install -e .[wandb]

# PerfectDou external baseline
bash scripts/setup-perfectdou.sh --name perfectdou37
```

## Training

MARVEL (`vrpo` and `ippo`, default `game_name=doudizhu`):

```bash
python -m marvel.train --algo-name vrpo --game-name doudizhu
python -m marvel.train --algo-name ippo --game-name doudizhu
```

Yomi belief model from a frozen MARVEL policy checkpoint:

```bash
python -m yomi.train \
  --game-name doudizhu \
  --policy-checkpoint-path /path/to/policy.pt
```

Offline search distillation (Expert Iteration):

```bash
python scripts/train_search_distill.py --help
```

Hardware launchers are under `scripts/` (`launch_tpu_vrpo.sh`, `launch_4x4090_vrpo.sh`, `launch_4x4090_yomi.sh`, `launch_4x4090_search_distill.sh`). Checkpoint locators accept local paths or `wandb:<entity>/<project>/<run_id>[:<iteration>]` via `CheckpointStore.resolve_checkpoint_file_path(...)`.

## Evaluation & Search

Socket-based evaluator:

```bash
python -m evaluations.run doudizhu \
  perfectdou \
  marvel=/path/to/policy.pt?action_temp=0 \
  --num-games 1024 \
  --batch-size 128 \
  --workers-per-gpu 2 \
  --eval-data external/PerfectDou/eval_data_10k.pkl \
  --logdir runs/doudizhu
```

Search-backed MARVEL agent (`marvel@yomi=<policy>@<belief>`):

```bash
python -m evaluations.run doudizhu \
  perfectdou \
  'marvel@yomi=/path/to/policy.pt@/path/to/belief.pt?routine=hybrid&search_beta=2' \
  --num-games 1024 \
  --batch-size 128
```

Direct paired duplicate-deal benchmarks:

```bash
python scripts/eval_doudizhu_strength.py <policy_a.pt> <policy_b.pt|heuristic|random> --num-deals 512 --seed 20260401
python scripts/eval_kagami_vs_marvel.py --help
```

## Validation

```bash
python -m compileall evaluations kagami marvel yomi
python -m pytest -q -m "not integration"
```

Integration tests comparing against PerfectDou require the optional `external/PerfectDou` checkout and its Python 3.7 environment.

## Documentation

- [docs/doudizhu.md](docs/doudizhu.md): evaluation surface, search routines, policy controls, and runtime architecture.
- [docs/tpu_migration.md](docs/tpu_migration.md): native TorchTPU (`v5e-1`) migration, optimizations, and CLI recipes.
- [docs/difficulty_tiers_p0_p2_report.md](docs/difficulty_tiers_p0_p2_report.md): current 7-tier (`L0–L6`) difficulty release and `tiers_manifest.json` v2 validation.
- [docs/tpu_v5e1_post_training_results.md](docs/tpu_v5e1_post_training_results.md): TPU `v5e-1` post-training, Yomi 2.0, and online search results.
- [docs/compshare_4x4090_phase1_gonogo_report.md](docs/compshare_4x4090_phase1_gonogo_report.md), [phase2a](docs/compshare_4x4090_phase2a_perf_tuning_report.md), [phase2b](docs/compshare_4x4090_phase2b_ei_report.md), [release yomi2.1](docs/compshare_4x4090_p2b_release_yomi21_report.md), [legacy 6-tier](docs/compshare_4x4090_p2b_difficulty_tiers_report.md): 4×RTX 4090 scaling, Expert Iteration, Yomi 2.1, and release reports.
- [nanopokerlib/cpp/games/doudizhu/README.md](nanopokerlib/cpp/games/doudizhu/README.md): C++ token vocabulary, 288 observation channels, and semantic infoset/history contracts.

## License

MIT. See [LICENSE](LICENSE).
