# Dou Dizhu Technical Notes

## Evaluation Surface

Socket evaluator entrypoint:

```bash
python -m evaluations.run doudizhu <agent> [<agent> ...] --batch-size <N>
```

Accepted agent specs:

- `perfectdou`, `douzero`, `fpdou`
- `marvel=<policy_checkpoint>[?action_temp=...]`
- `marvel@yomi=<policy_checkpoint>@<belief_checkpoint>[?routine=...&search_budget=...]`

Checkpoint locators accept local paths or `wandb:<entity>/<project>/<run_id>[:<iteration>]`, resolved through `CheckpointStore.resolve_checkpoint_file_path(...)`.

For paired duplicate-deal evaluations without external baselines, use `scripts/eval_doudizhu_strength.py` (pure policy / policy controls) and `scripts/eval_kagami_vs_marvel.py` (Kagami search vs MARVEL).

## Search Routines (`kagami/search/`)

- `hybrid`: midgame CRN rollouts (`rollout-crn`) combined with exact C++ Alpha-Beta endgame solving (`endgame-exact`) when remaining cards fall below the configured threshold. Supports lossless greedy rollout dedup, static-shape shared prefill (`KVCache.copy_from_indexed`), role-aware routing/KL anchoring, `top1 - top2` margin gating, and wall-time caps (`max_wall_ms`).
- `rollout-crn`: Common-Random-Number determinized rollouts over Yomi belief particles with top-K pruning and `greedy_q` or KL-anchored selection.
- `endgame-exact`: multi-threaded C++ two-team zero-sum Alpha-Beta solver with transposition table (`nanopokerlib.doudizhu.solve_endgame_histories`), anchored to the policy prior via `kl_anchored` or `expected` aggregation.
- `local-subgame`: default legacy Kagami path — samples Yomi particles, evaluates leaves with the qvalue `CentralCritic` from the policy checkpoint, and solves with prior-anchored PCFR (`default_local_search_floor(search_budget) = min(16, search_budget)`).
- `update-equiv`: older rollout-backed update-equivalent path (`pi_new(a) proportional to pi_old(a) * exp(search_beta * q(a))`).
- `critic-lookahead`: symmetric multi-step critic lookahead (evaluated and retired in favor of `hybrid`).

## Policy Inference Controls (`marvel/policy_controls.py`)

Pure-policy difficulty tiers support deterministic/stochastic controls without retraining:

- `action_temp`, `top_p`, `top_k`, `logit_noise_std`, `eps_greedy`
- `anti_suicide_win_override`: 1-ply forced-win override when an immediate winning move is legal
- `bomb_logit_bias` and `pass_logit_bias`
- `phase_temp_schedule`: piecewise temperature scaling across opening / midgame / endgame card-count buckets

Difficulty tiers are packaged via `tiers_manifest.json` v2 (see [difficulty_tiers_p0_p2_report.md](difficulty_tiers_p0_p2_report.md)).

## Runtime Shape

In `evaluations.run`, the host owns game batching, result aggregation, event recording, and progress reporting, while agents run as socket workers (`evaluations.core.socket_worker`). A MARVEL+Yomi worker loads:

- the policy checkpoint for direct action probabilities,
- the Yomi checkpoint for belief sampling,
- the policy checkpoint's `CentralCritic` when running `local-subgame` or critic fallbacks (skipped when `--no-endgame-critic-fallback` is set).

## Training Surface

- MARVEL RL (`vrpo` / `ippo`): `python -m marvel.train --algo-name vrpo --game-name doudizhu` (supports CPU, CUDA DDP, and TorchTPU `v5e-1`).
- Yomi belief model: `python -m yomi.train --game-name doudizhu --policy-checkpoint-path <policy_checkpoint>` (shares MARVEL's distributed setup, logging, checkpointing, and rollout sampler).
- Offline search distillation: `marvel/distill.py` / `scripts/train_search_distill.py` (KL-anchored supervision from exported search-teacher datasets).
