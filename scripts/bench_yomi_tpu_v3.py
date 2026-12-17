#!/usr/bin/env python3
"""Benchmark Yomi TPU speedups (Y1-Y8 legacy vs Y9-Y13 pure-bucket fused prefetch) and RoPE parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from marvel.device import import_tpu_if_available, is_tpu_device, tpu_eager_mode_context
from yomi.config import ModelConfig, TrainConfig
from yomi.model import BeliefDecoderConcat
from yomi.training.step import (
    PureBucketBatchPlanner,
    TpuChunkPrefetcher,
    TpuSuperStepPrefetcher,
    _compute_loss_output_from_batch,
    _materialize_super_step_tensors,
    _yield_tpu_static_chunks,
    make_fused_tpu_forward_loss,
    make_tpu_compiled_loss_fn,
    run_prebuilt_tpu_training_step,
    run_super_tpu_training_step,
    run_training_step,
)
from yomi.training.workflow import YomiTrainingWorkflow


def _parse_buckets(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description = "Benchmark Yomi TPU engines and profile bottlenecks.")
    parser.add_argument("--policy-checkpoint", type = Path, required = True)
    parser.add_argument("--device", type = str, default = "tpu")
    parser.add_argument("--hidden-size", type = int, default = 512)
    parser.add_argument("--num-layers", type = int, default = 6)
    parser.add_argument("--num-heads", type = int, default = 8)
    parser.add_argument("--belief-layers", type = int, default = 2)
    parser.add_argument("--rollout-batch-size", type = int, default = 512)
    parser.add_argument("--tpu-micro-batch-size", type = int, default = 256)
    parser.add_argument("--tpu-short-micro-batch-size", type = int, default = 512)
    parser.add_argument("--tpu-short-obs-threshold", type = int, default = 64)
    parser.add_argument("--tpu-bucket-micro-batches", type = str, default = "")
    parser.add_argument("--obs-buckets", type = str, default = "32,64,96,177")
    parser.add_argument("--grad-accum-steps", type = int, default = 8)
    parser.add_argument("--metric-sync-interval", type = int, default = 10)
    parser.add_argument("--streaming-refresh-roots", type = int, default = 65536)
    parser.add_argument("--steps", type = int, default = 30)
    parser.add_argument("--warmup-steps", type = int, default = 6)
    parser.add_argument("--amp-dtype", type = str, default = "bf16")
    parser.add_argument("--pure-fused", action = "store_true", default = False)
    parser.add_argument("--no-prefetch", action = "store_true", default = False)
    parser.add_argument("--validate-supervision", action = "store_true", default = False)
    parser.add_argument("--output-json", type = Path, default = None)
    args = parser.parse_args()

    if str(args.device).lower() != "cpu":
        import_tpu_if_available()

    obs_buckets = _parse_buckets(args.obs_buckets)
    cfg = TrainConfig(
        game_name = "doudizhu",
        policy_checkpoint_path = str(args.policy_checkpoint),
        device = str(args.device),
        rollout_batch_size = int(args.rollout_batch_size),
        collect_interval = 32,
        collect_warmup_steps = 0,
        use_compile = True,
        amp_dtype = str(args.amp_dtype),
        tpu_micro_batch_size = int(args.tpu_micro_batch_size),
        tpu_short_micro_batch_size = int(args.tpu_short_micro_batch_size),
        tpu_short_obs_threshold = int(args.tpu_short_obs_threshold),
        tpu_bucket_micro_batches = str(args.tpu_bucket_micro_batches),
        tpu_obs_buckets = obs_buckets,
        tpu_compile_train_step = True,
        tpu_prefetch_batches = not bool(args.no_prefetch),
        tpu_metric_sync_interval = int(args.metric_sync_interval),
        compact_root_storage = True,
        validate_supervision = bool(args.validate_supervision),
        model = ModelConfig(
            history_dim = int(args.hidden_size),
            decoder_layers = int(args.num_layers),
            decoder_heads = int(args.num_heads),
            belief_layers = int(args.belief_layers),
            enable_reward_to_go_head = True,
        ),
    )

    workflow = YomiTrainingWorkflow(cfg, game = cfg.game)
    with workflow, tpu_eager_mode_context("defer_and_fuse"):
        device = workflow.device
        if is_tpu_device(device):
            torch.set_float32_matmul_precision("medium")
        pad_token = int(workflow.game.PAD_TOKEN)
        policy = workflow.load_frozen_policy(checkpoint_path = args.policy_checkpoint)
        collector = workflow.make_action_root_collector(policy = policy, pad_token = pad_token)

        # Warmup collector XLA graph once before timing steady-state collect
        _ = collector.collect(collect_interval = 32)

        # Instrument collector breakdown
        t_capture = 0.0
        t_rollout = 0.0
        t_flush = 0.0
        orig_capture = collector._capture_current_roots
        orig_rollout = collector.sampler.rollout_step
        orig_flush = collector._flush_completed_envs

        def _timed_capture():
            nonlocal t_capture
            t0 = time.perf_counter()
            r = orig_capture()
            t_capture += time.perf_counter() - t0
            return r

        def _timed_rollout(*a, **kw):
            nonlocal t_rollout
            t0 = time.perf_counter()
            r = orig_rollout(*a, **kw)
            t_rollout += time.perf_counter() - t0
            return r

        def _timed_flush(*a, **kw):
            nonlocal t_flush
            t0 = time.perf_counter()
            r = orig_flush(*a, **kw)
            t_flush += time.perf_counter() - t0
            return r

        collector._capture_current_roots = _timed_capture  # type: ignore[method-assign]
        collector.sampler.rollout_step = _timed_rollout  # type: ignore[method-assign]
        collector._flush_completed_envs = _timed_flush  # type: ignore[method-assign]

        t_c0 = time.perf_counter()
        pool = collector.collect_min_roots(collect_interval = 32, min_roots = int(args.streaming_refresh_roots))
        t_c1 = time.perf_counter()
        pool_n = int(pool.batch_size[0])
        collect_s = max(t_c1 - t_c0, 1e-6)
        collect_rps = pool_n / collect_s
        pool_bytes = sum(t.numel() * t.element_size() for _, t in pool.items())

        # Bucket histogram
        obs_lens = pool["obs_prefix_mask"].to(dtype = torch.int32).sum(dim = 1)
        planner = PureBucketBatchPlanner(
            pool,
            obs_buckets = obs_buckets,
            long_micro_batch = int(args.tpu_micro_batch_size),
            short_micro_batch = int(args.tpu_short_micro_batch_size),
            short_obs_threshold = int(args.tpu_short_obs_threshold),
            bucket_micro_batches = str(args.tpu_bucket_micro_batches),
        )
        bucket_hist = {int(b): int(idxs.numel()) for b, idxs in planner.bucket_indices.items()}
        bucket_pct = {b: round(100.0 * cnt / max(pool_n, 1), 2) for b, cnt in bucket_hist.items()}
        avg_bucket_t = sum(b * cnt for b, cnt in bucket_hist.items()) / max(pool_n, 1)

        print(
            f"[Bench Collect Steady] R={args.rollout_batch_size} roots={pool_n} "
            f"time={collect_s:.2f}s rps={collect_rps:.1f} ram={pool_bytes / 1e6:.1f}MB "
            f"(rollout={t_rollout:.2f}s capture={t_capture:.2f}s flush={t_flush:.2f}s)",
            flush = True,
        )
        print(f"[Bench Buckets] hist={bucket_hist} pct={bucket_pct} avg_T_obs={avg_bucket_t:.1f}", flush = True)

        model_base = BeliefDecoderConcat(game = workflow.game, model_cfg = cfg.model).to(device)
        n_params = sum(p.numel() for p in model_base.parameters())
        optimizer = model_base.configure_optimizer(lr = float(cfg.base_lr), optimizer = cfg.optimizer)
        model_params = list(model_base.parameters())
        grad_max_norm_f = float(cfg.optimizer.grad_max_norm)

        def _clip_and_step() -> None:
            torch.nn.utils.clip_grad_norm_(model_params, grad_max_norm_f)
            optimizer.step()

        clip_and_step_fn = (
            torch.compile(_clip_and_step, backend = "tpu", dynamic = False)
            if is_tpu_device(device)
            else _clip_and_step
        )

        # Verify FP32 RoPE parity on TPU using uncompiled model_base (Y17: avoid duplicate XLA graph in HBM!)
        probe = pool[: int(args.tpu_micro_batch_size)]
        model_base.eval()
        with torch.inference_mode():
            for cb, sv, sn, orig_t in _yield_tpu_static_chunks(
                probe,
                pad_token = pad_token,
                target_device = device,
                micro_batch = int(args.tpu_micro_batch_size),
                obs_buckets = (177,),
                sort_by_obs_len = False,
            ):
                ref_loss = float(
                    _compute_loss_output_from_batch(
                        model = model_base,
                        batch = cb,
                        pad_token = pad_token,
                        reward_to_go_loss_weight = 1.0,
                        amp_dtype = "none",
                        sequence_valid_mask = sv,
                        obs_pos_offset = orig_t,
                    )["loss"].detach().cpu().item()
                )
            bkt_loss = 0.0
            for cb, sv, sn, orig_t in _yield_tpu_static_chunks(
                probe,
                pad_token = pad_token,
                target_device = device,
                micro_batch = int(args.tpu_micro_batch_size),
                obs_buckets = obs_buckets,
                sort_by_obs_len = True,
            ):
                bkt_loss += float(
                    _compute_loss_output_from_batch(
                        model = model_base,
                        batch = cb,
                        pad_token = pad_token,
                        reward_to_go_loss_weight = 1.0,
                        amp_dtype = "none",
                        sequence_valid_mask = sv,
                        obs_pos_offset = orig_t,
                    )["loss"].detach().cpu().item()
                ) * (float(sn) / float(probe.batch_size[0]))
        rope_diff = abs(ref_loss - bkt_loss)
        print(f"[Bench RoPE Parity FP32] ref={ref_loss:.7f} bkt={bkt_loss:.7f} diff={rope_diff:.2e}", flush = True)
        if not args.pure_fused:
            model = workflow.prepare(model_base)
            tpu_loss_fn = (
                make_tpu_compiled_loss_fn(
                    reward_to_go_loss_weight = float(cfg.reward_to_go_loss_weight),
                    has_rtg = True,
                    compile_fn = True,
                )
                if is_tpu_device(device)
                else None
            )

        if args.pure_fused:
            fused_fwd_loss = make_fused_tpu_forward_loss(
                model_base,
                pad_token = pad_token,
                reward_to_go_loss_weight = 1.0,
                has_rtg = True,
                amp_dtype = str(args.amp_dtype),
                obs_pos_offset = int(pool["obs_prefix_tokens"].shape[1]),
                compile_fn = is_tpu_device(device),
            )
            # Explicitly warm up EVERY active bucket shape once BEFORE timing so cold XLA compile never pollutes steady-state RPS
            for b_t, b_idxs in planner.bucket_indices.items():
                mb_b = planner._mb_for_bucket(int(b_t))
                w_idx = b_idxs[: min(mb_b, int(b_idxs.numel()))]
                st_dev, sc = _materialize_super_step_tensors(
                    pool,
                    step_chunks = [(w_idx, int(b_t), mb_b)],
                    pad_token = pad_token,
                    has_rtg = True,
                    target_device = device,
                )
                run_super_tpu_training_step(
                    fused_fwd_loss = fused_fwd_loss,
                    model_params = model_params,
                    optimizer = optimizer,
                    super_tensors_dev = st_dev,
                    sub_counts = sc,
                    grad_max_norm = grad_max_norm_f,
                    clip_and_step_fn = clip_and_step_fn,
                    sync_metrics = True,
                )

            gen = torch.Generator(device = "cpu")
            gen.manual_seed(42)
            all_steps: list[tuple[torch.Tensor, int, int, int]] = []
            need_steps = int(args.warmup_steps) + int(args.steps) + 2
            while len(all_steps) < need_steps:
                all_steps.extend(
                    planner.build_epoch_super_steps(gen, grad_accum_steps = int(args.grad_accum_steps))
                )
            all_steps = all_steps[:need_steps]

            with TpuSuperStepPrefetcher(
                pool,
                all_steps,
                pad_token = pad_token,
                has_rtg = True,
                target_device = device,
                max_prefetch = 2,
                enabled = not bool(args.no_prefetch),
            ) as prefetcher:
                it = iter(prefetcher)
                for _ in range(int(args.warmup_steps)):
                    st_dev, sc = next(it)
                    run_super_tpu_training_step(
                        fused_fwd_loss = fused_fwd_loss,
                        model_params = model_params,
                        optimizer = optimizer,
                        super_tensors_dev = st_dev,
                        sub_counts = sc,
                        grad_max_norm = grad_max_norm_f,
                        clip_and_step_fn = clip_and_step_fn,
                        sync_metrics = True,
                    )
                t_tr0 = time.perf_counter()
                total_trained = 0
                last_m: dict[str, float] | None = None
                for s_idx in range(int(args.steps)):
                    st_dev, sc = next(it)
                    is_last = (s_idx == int(args.steps) - 1)
                    sync_now = is_last or ((s_idx + 1) % int(args.metric_sync_interval) == 0)
                    m, b_n = run_super_tpu_training_step(
                        fused_fwd_loss = fused_fwd_loss,
                        model_params = model_params,
                        optimizer = optimizer,
                        super_tensors_dev = st_dev,
                        sub_counts = sc,
                        grad_max_norm = grad_max_norm_f,
                        clip_and_step_fn = clip_and_step_fn,
                        sync_metrics = sync_now,
                    )
                    total_trained += b_n
                    if m is not None:
                        last_m = m
                t_tr1 = time.perf_counter()
        else:
            step_roots = int(args.tpu_micro_batch_size) * int(args.grad_accum_steps)
            perm = torch.randperm(pool_n)
            non_meta = tuple(k for k in pool.keys() if not k.startswith("collection_"))
            from marvel.model.tensordict import TensorDict

            def _slice(step_idx: int) -> TensorDict:
                s = (step_idx * step_roots) % max(1, pool_n - step_roots)
                idx = perm[s : s + step_roots]
                return TensorDict({k: pool[k].index_select(0, idx) for k in non_meta}, batch_size = [step_roots], device = pool.device)

            for w in range(int(args.warmup_steps)):
                run_training_step(
                    model = model,
                    optimizer = optimizer,
                    batch = _slice(w),
                    pad_token = pad_token,
                    grad_max_norm = grad_max_norm_f,
                    reward_to_go_loss_weight = 1.0,
                    amp_dtype = str(args.amp_dtype),
                    clip_and_step_fn = clip_and_step_fn,
                    tpu_micro_batch_size = int(args.tpu_micro_batch_size),
                    tpu_obs_buckets = obs_buckets,
                    tpu_loss_fn = tpu_loss_fn,
                )
            t_tr0 = time.perf_counter()
            total_trained = 0
            last_m = None
            for s_idx in range(int(args.steps)):
                b = _slice(int(args.warmup_steps) + s_idx)
                last_m = run_training_step(
                    model = model,
                    optimizer = optimizer,
                    batch = b,
                    pad_token = pad_token,
                    grad_max_norm = grad_max_norm_f,
                    reward_to_go_loss_weight = 1.0,
                    amp_dtype = str(args.amp_dtype),
                    clip_and_step_fn = clip_and_step_fn,
                    tpu_micro_batch_size = int(args.tpu_micro_batch_size),
                    tpu_obs_buckets = obs_buckets,
                    tpu_loss_fn = tpu_loss_fn,
                )
                total_trained += int(b.batch_size[0])
            t_tr1 = time.perf_counter()

        train_rps = total_trained / max(t_tr1 - t_tr0, 1e-6)
        e2e_rps_1ep = pool_n / ((pool_n / collect_rps) + (pool_n / train_rps))
        e2e_rps_2ep = (2.0 * pool_n) / ((pool_n / collect_rps) + (2.0 * pool_n / train_rps))
        e2e_rps_3ep = (3.0 * pool_n) / ((pool_n / collect_rps) + (3.0 * pool_n / train_rps))
        avg_seq_len = avg_bucket_t + 40.0
        flops_per_root = 6.0 * (n_params * 0.95) * avg_seq_len + 12.0 * int(args.num_layers) * int(args.hidden_size) * (avg_seq_len ** 2)
        est_tflops = train_rps * flops_per_root / 1e12
        est_mfu_pct = 100.0 * est_tflops / 197.0

        summary = {
            "mode": "pure_fused" if args.pure_fused else "legacy_y1_y8",
            "params_m": n_params / 1e6,
            "hidden_size": int(args.hidden_size),
            "num_layers": int(args.num_layers),
            "rollout_batch_size": int(args.rollout_batch_size),
            "tpu_micro_batch_size": int(args.tpu_micro_batch_size),
            "tpu_short_micro_batch_size": int(args.tpu_short_micro_batch_size),
            "tpu_short_obs_threshold": int(args.tpu_short_obs_threshold),
            "obs_buckets": list(obs_buckets),
            "grad_accum_steps": int(args.grad_accum_steps),
            "metric_sync_interval": int(args.metric_sync_interval),
            "amp_dtype": str(args.amp_dtype),
            "collect_rps": collect_rps,
            "collect_breakdown_sec": {
                "total": collect_s,
                "rollout": t_rollout,
                "capture": t_capture,
                "flush": t_flush,
            },
            "bucket_pct": bucket_pct,
            "avg_bucket_t_obs": avg_bucket_t,
            "train_rps": train_rps,
            "e2e_rps_1ep": e2e_rps_1ep,
            "e2e_rps_2ep": e2e_rps_2ep,
            "e2e_rps_3ep": e2e_rps_3ep,
            "est_tflops": est_tflops,
            "est_mfu_pct": est_mfu_pct,
            "rope_fp32_diff": rope_diff,
            "pool_ram_mb": pool_bytes / 1e6,
            "last_loss": last_m.get("loss") if last_m else None,
        }
        print(
            f"[Bench Summary ({summary['mode']})] params={summary['params_m']:.2f}M "
            f"collect={collect_rps:.1f} rps | train={train_rps:.1f} rps ({est_tflops:.1f} TFLOPS, MFU={est_mfu_pct:.1f}%) | "
            f"E2E(1/2/3ep)={e2e_rps_1ep:.1f}/{e2e_rps_2ep:.1f}/{e2e_rps_3ep:.1f} rps | RoPE_diff={rope_diff:.2e}",
            flush = True,
        )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents = True, exist_ok = True)
            args.output_json.write_text(json.dumps(summary, indent = 2), encoding = "utf-8")


if __name__ == "__main__":
    main()
