#!/usr/bin/env python3
"""Automated 4xRTX 4090 grid autotuner, attribution ablator, precision Pareto auditor,
and large-scale (~58M MARVEL / ~19.4M Yomi) capacity calibrator.

Covers all three training engines:
  1. VRPO (ablation, 4x4090 grid sweep, precision Pareto + numerical IS-ratio parity)
  2. Distillation (Online `marvel/distill.py` + Offline Search Teacher `train_search_distill.py`)
  3. Yomi 2.0 (`BeliefDecoderConcat` 4x4090 DDP + held-out NLL/acc FP32 vs BF16 parity)
  4. Large-scale preview (~58.04M MARVEL VRPO + 22.77M->58.04M online distill, ~19.44M Yomi)
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from marvel.buffer import (
    BufferConfig,
    TrajectoryBuffer,
    select_dynamic_seq_len,
    slice_rollout_dynamic,
    slice_rollout_to_bucket,
    slice_rollout_to_len,
    supports_bitpacked_channels,
    trajectory_field_specs,
)
from marvel.config import ModelConfig, TrainConfig
from marvel.device import autocast_context, parse_amp_dtype
from marvel.distill import compute_critic_distill_loss, compute_policy_distill_loss
from marvel.model import Agent, CentralCritic
from marvel.optim.common import apply_learning_rate
from marvel.runtime.compilation import ModuleCompiler
from marvel.runtime.distributed import DistributedRuntime
from marvel.runtime.sampler import Sampler, SamplerConfig
from marvel.training.gae import compute_gae_from_qvalue, compute_gae_from_value_and_qpred
from marvel.training.losses import compute_clipped_pg_loss, compute_qvalue_loss_from_pred
from marvel.utils import get_game_attr, set_global_seed
from yomi.config import ModelConfig as YomiModelConfig, TrainConfig as YomiTrainConfig
from yomi.model import BeliefDecoderConcat
from yomi.training.step import compute_batch_metrics, run_training_step
from yomi.training.workflow import YomiTrainingWorkflow


OPTIMAL_NCCL_ENV: dict[str, str] = {
    "NCCL_CUMEM_ENABLE": "0",
    "NCCL_P2P_DISABLE": "1",
    "NCCL_IB_DISABLE": "1",
    "NCCL_SOCKET_IFNAME": "lo",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "WANDB_DISABLED": "true",
}

SOCKET_NCCL_ENV: dict[str, str] = {
    "NCCL_SHM_DISABLE": "1",
    "NCCL_P2P_DISABLE": "1",
    "NCCL_IB_DISABLE": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "WANDB_DISABLED": "true",
}

MARVEL_ARCHS: dict[str, dict[str, Any]] = {
    "med_22m": {
        "architecture": "v1.3",
        "history_dim": 256,
        "feature_dim": 384,
        "decoder_layers": 6,
        "decoder_heads": 8,
        "state_layers": 4,
        "action_layers": 2,
        "fuse_layers": 2,
    },
    "large_58m": {
        "architecture": "v1.3",
        "history_dim": 384,
        "feature_dim": 512,
        "decoder_layers": 8,
        "decoder_heads": 8,
        "state_layers": 4,
        "action_layers": 2,
        "fuse_layers": 3,
    },
}

YOMI_ARCHS: dict[str, dict[str, Any]] = {
    "med_5m": {
        "architecture": "v1.3",
        "history_dim": 256,
        "decoder_layers": 6,
        "decoder_heads": 8,
        "belief_layers": 2,
        "enable_reward_to_go_head": True,
    },
    "large_19m": {
        "architecture": "v1.3",
        "history_dim": 512,
        "decoder_layers": 6,
        "decoder_heads": 8,
        "belief_layers": 2,
        "enable_reward_to_go_head": True,
    },
}


def _ddp_sync(model: nn.Module, *, should_sync: bool):
    if should_sync:
        return nullcontext()
    no_sync = getattr(model, "no_sync", None)
    return no_sync() if callable(no_sync) else nullcontext()


def _unwrap_ddp_only(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def _max_vram_mib_across_ranks(dist_rt: DistributedRuntime, device: torch.device) -> float:
    local_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    if dist_rt.enabled and device.type == "cuda":
        t = torch.tensor([local_mib], dtype = torch.float32, device = device)
        dist.all_reduce(t, op = dist.ReduceOp.MAX)
        return float(t.item())
    return local_mib


# ---------------------------------------------------------------------------
# Worker 1: VRPO stage-by-stage benchmark (supports 1x or 4x DDP + ablations)
# ---------------------------------------------------------------------------

def _worker_vrpo(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True

    dist_rt = DistributedRuntime.from_env("cuda")
    device = dist_rt.device
    world_size = dist_rt.world_size
    set_global_seed(int(args.seed), offset = dist_rt.rank)

    local_collect = int(args.collect_batch_size) // world_size
    local_rollout = int(args.rollout_batch_size) // world_size
    assert local_collect > 0 and local_rollout > 0

    use_static_buckets = bool(args.use_compile)
    active_buckets = (128,) if use_static_buckets else ()
    dyn_slice = bool(args.dynamic_slice) and (not use_static_buckets)
    model_cfg = ModelConfig(**MARVEL_ARCHS[args.arch])
    cfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu",
        device = str(device),
        model = model_cfg,
        use_compile = bool(args.use_compile),
        compile_backend = "inductor",
        compile_dynamic_shapes = False,
        amp_dtype = args.amp_dtype,
        rollout_amp_dtype = args.rollout_amp_dtype,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        tpu_seq_buckets = active_buckets,
        cuda_dynamic_seq_slice = dyn_slice,
        rollout_streams = int(args.rollout_streams),
        collect_batch_size = int(args.collect_batch_size),
        rollout_batch_size = int(args.rollout_batch_size),
        mini_batches = int(args.mini_batches),
        grad_accum_steps = int(args.grad_accum_steps),
        replay_buffer_scale = 8,
        seed = int(args.seed),
    )
    cfg.optimizer.muon_cast_dtype = args.muon_cast_dtype
    cfg.optimizer.fused_adamw = bool(args.fused_adamw)

    agent_base = Agent(cfg, enable_value_head = False).to(device)
    critic_base = CentralCritic(cfg, output_mode = "qvalue").to(device)
    if args.init_checkpoint and Path(args.init_checkpoint).exists() and args.arch == "med_22m":
        payload = torch.load(str(args.init_checkpoint), map_location = device, weights_only = False)
        agent_base.load_checkpoint_payload(payload, checkpoint_state_key = "agent_state_dict", eval_mode = False, freeze_parameters = False)
        critic_base.load_checkpoint_payload(payload, checkpoint_state_key = "critic_state_dict", eval_mode = False, freeze_parameters = False)
        payload = None

    total_params = sum(p.numel() for p in agent_base.parameters()) + sum(p.numel() for p in critic_base.parameters())
    agent_opt = agent_base.configure_optimizer(lr = 2e-4, optimizer = cfg.optimizer)
    critic_opt = critic_base.configure_optimizer(lr = 2e-4, optimizer = cfg.optimizer)

    compiler = ModuleCompiler.from_cfg(cfg)
    agent_c = compiler.compile(agent_base) if args.use_compile else agent_base
    critic_c = compiler.compile(critic_base) if args.use_compile else critic_base

    ddp_broadcast = not bool(args.enable_no_sync)
    agent_model = dist_rt.wrap_model(
        agent_c,
        gradient_as_bucket_view = bool(args.enable_no_sync),
        broadcast_buffers = ddp_broadcast,
        bucket_cap_mb = 50,
    )
    critic_model = dist_rt.wrap_model(
        critic_c,
        gradient_as_bucket_view = bool(args.enable_no_sync),
        broadcast_buffers = ddp_broadcast,
        bucket_cap_mb = 50,
    )
    agent_infer = _unwrap_ddp_only(agent_model) if args.enable_no_sync else agent_model
    critic_infer = _unwrap_ddp_only(critic_model) if args.enable_no_sync else critic_model

    def _pol_post(mb, mb_q, probs_new, clip_t, reg_t):
        gae = compute_gae_from_qvalue(mb, mb_q.detach(), avail_probs_new = probs_new.detach(), discount_gamma = 1.0, gae_lambda = 0.95)
        pg = compute_clipped_pg_loss(mb, clip_coef = clip_t, avail_probs_new = probs_new, player_advantage = gae.player_advantage.detach())
        return pg.pg_loss_mean + reg_t * pg.kl_unif_mean, pg.pg_loss_mean.detach(), pg.kl_unif_mean.detach(), pg.kl_ref_mean.detach(), pg.clip_frac.detach()

    def _crit_post(mb, taken_q, val_pi):
        gae = compute_gae_from_value_and_qpred(mb, value = val_pi.detach(), qvalue_pred = taken_q.detach(), discount_gamma = 1.0, gae_lambda = 0.95)
        ql = compute_qvalue_loss_from_pred(mb, taken_q, qvalue_lbd_true = gae.qvalue_lbd_true.detach(), qvalue_td1_true = gae.qvalue_td1_true.detach())
        return ql.qv_lbd_loss_mean, ql.qv_td1_loss_mean.detach()

    if args.use_compile:
        pol_post_fn = torch.compile(_pol_post, backend = "inductor", dynamic = False)
        crit_post_fn = torch.compile(_crit_post, backend = "inductor", dynamic = False)
    else:
        pol_post_fn = _pol_post
        crit_post_fn = _crit_post

    clip_t = torch.tensor(0.02, dtype = torch.float32, device = device)
    reg_t = torch.tensor(0.10, dtype = torch.float32, device = device)
    T_horizon = int(get_game_attr(cfg.game, "max_game_horizon"))
    amp_dtype = parse_amp_dtype(args.amp_dtype)
    dyn_align = 8

    buf_dev = "cpu" if args.use_packed else str(device)
    sampler = Sampler(
        config = SamplerConfig(
            game = cfg.game,
            device = device,
            buffer_device = buf_dev,
            rollout_batch_size = local_rollout,
            collect_batch_size = local_collect,
            env_seed = int(args.seed) + dist_rt.rank,
            amp_dtype = args.amp_dtype,
            rollout_amp_dtype = args.rollout_amp_dtype,
            seq_buckets = active_buckets,
            dynamic_seq_slice = dyn_slice,
            dynamic_seq_align = dyn_align,
            rollout_streams = int(args.rollout_streams) if args.use_packed else 1,
            use_action_vocab = True,
        )
    )
    pack_ch = bool(getattr(sampler, "_pack_channels_bits", False))
    replay_keys = (
        "num_steps",
        "player_ids",
        "obs_tokens",
        "obs_channels",
        "avail_action_ids",
        "avail_weights",
        "action_taken",
        "rewards",
    )
    replay_specs = trajectory_field_specs(
        cfg.game,
        compact = True,
        keys = replay_keys,
        include_action_ids = True,
        pack_channels_bits = pack_ch,
    )
    replay_buf = TrajectoryBuffer(
        max(8 * local_collect, local_collect),
        BufferConfig(game = cfg.game, device = "cpu", field_specs = replay_specs, compact = True),
    )

    def _sample_replay_host(batch_n: int):
        b = replay_buf.sample(batch_n, keys = replay_keys, cast_to_long = False)
        if active_buckets:
            b = slice_rollout_to_bucket(b, horizon = T_horizon, bucket_lens = active_buckets)
        elif dyn_slice:
            b = slice_rollout_dynamic(b, horizon = T_horizon, align = dyn_align, min_len = 16)
        return b

    def _to_dev(host_b):
        if args.use_packed and host_b.device.type == "cpu":
            d = host_b.pin_memory().to(device, non_blocking = True)
        else:
            d = host_b.to(device)
        return TrajectoryBuffer.restore_long_dtypes(d)

    mini_batch_size = max(1, math.ceil(local_collect / int(args.mini_batches)))
    micro_batch_size = max(1, math.ceil(mini_batch_size / max(1, int(args.grad_accum_steps))))
    prefetch_pool = ThreadPoolExecutor(max_workers = 1) if args.aux_epochs > 1 else None

    torch.cuda.reset_peak_memory_stats(device)
    iters_rec: list[dict[str, float]] = []
    try:
        for it in range(int(args.warmup_iters) + int(args.measure_iters)):
            torch.cuda.synchronize(device)
            dist_rt.barrier()
            t_iter0 = time.perf_counter()

            # 1. Collect
            t0 = time.perf_counter()
            rollout = sampler.collect(agent_model = agent_model)
            torch.cuda.synchronize(device)
            t_collect = time.perf_counter() - t0

            rollout_T = int(rollout["player_ids"].shape[1])
            ns_cpu = (
                sampler.last_collect_batch_cpu["num_steps"]
                if (sampler.last_collect_batch_cpu is not None and sampler.last_collect_batch_cpu["num_steps"].device.type == "cpu")
                else rollout["num_steps"].detach().cpu()
            ) if dyn_slice else None

            # 2. Critic eval
            t0 = time.perf_counter()
            with torch.no_grad():
                if dyn_slice and ns_cpu is not None and local_collect > micro_batch_size:
                    roll_q = None
                    for s in range(0, local_collect, micro_batch_size):
                        e = min(s + micro_batch_size, local_collect)
                        ch_r = rollout[s:e]
                        t_c = select_dynamic_seq_len(ns_cpu[s:e], horizon = rollout_T, align = dyn_align, min_len = 16)
                        if t_c < rollout_T:
                            ch_r = slice_rollout_to_len(ch_r, target_t = t_c, horizon = rollout_T)
                        with autocast_context(device, amp_dtype = amp_dtype):
                            qo = critic_infer(rollout = ch_r).qvalues.detach().float()
                        if roll_q is None:
                            roll_q = torch.zeros((local_collect, rollout_T, qo.shape[2], qo.shape[3]), dtype = torch.float32, device = device)
                        roll_q[s:e, :t_c] = qo
                else:
                    qs = []
                    for s in range(0, local_collect, micro_batch_size):
                        e = min(s + micro_batch_size, local_collect)
                        with autocast_context(device, amp_dtype = amp_dtype):
                            qs.append(critic_infer(rollout = rollout[s:e]).qvalues.detach().float())
                    roll_q = torch.cat(qs, dim = 0)
            torch.cuda.synchronize(device)
            t_ceval = time.perf_counter() - t0

            # 3. Replay add + early prefetch
            t0 = time.perf_counter()
            r_src = sampler.last_collect_batch_cpu if sampler.last_collect_batch_cpu is not None else rollout
            replay_buf.add(r_src)
            t_radd = time.perf_counter() - t0
            next_fut: Future | None = prefetch_pool.submit(_sample_replay_host, local_collect) if (prefetch_pool is not None and args.aux_epochs > 1) else None

            # 4. Policy update
            t0 = time.perf_counter()
            last_pg_vals = (0.0, 0.0, 0.0, 0.0)
            mb_Ts: list[int] = []
            for _ep in range(int(args.policy_epochs)):
                if dyn_slice and ns_cpu is not None:
                    perm_cpu = torch.randperm(local_collect)
                    perm = perm_cpu.to(device, non_blocking = True)
                else:
                    perm_cpu = None
                    perm = torch.randperm(local_collect, device = device)
                for s in range(0, local_collect, mini_batch_size):
                    e = min(s + mini_batch_size, local_collect)
                    agent_opt.zero_grad(set_to_none = True)
                    num_m = max(1, math.ceil((e - s) / micro_batch_size))
                    inv_m = 1.0 / float(num_m)
                    for mi, ms in enumerate(range(s, e, micro_batch_size)):
                        me = min(ms + micro_batch_size, e)
                        should_sync = (mi == num_m - 1) or (not bool(args.enable_no_sync))
                        mb_idx = perm[ms:me]
                        mb = rollout[mb_idx]
                        mb_q = roll_q[mb_idx]
                        if dyn_slice and ns_cpu is not None and perm_cpu is not None:
                            t_mb = select_dynamic_seq_len(ns_cpu[perm_cpu[ms:me]], horizon = rollout_T, align = dyn_align, min_len = 16)
                            mb_Ts.append(t_mb)
                            if t_mb < rollout_T:
                                mb = slice_rollout_to_len(mb, target_t = t_mb, horizon = rollout_T)
                                mb_q = mb_q[:, :t_mb].contiguous()
                        else:
                            mb_Ts.append(rollout_T)
                        with _ddp_sync(agent_model, should_sync = should_sync):
                            with autocast_context(device, amp_dtype = amp_dtype):
                                oa = agent_model(rollout = mb)
                            loss, pg_m, klu_m, klr_m, cf_m = pol_post_fn(mb, mb_q, oa.avail_probs.float(), clip_t, reg_t)
                            (loss if num_m == 1 else (loss * inv_m)).backward()
                        last_pg_vals = (float(pg_m.item()), float(klu_m.item()), float(klr_m.item()), float(cf_m.item()))
                    nn.utils.clip_grad_norm_(agent_base.parameters(), cfg.optimizer.grad_max_norm)
                    agent_opt.step()
            torch.cuda.synchronize(device)
            t_pol = time.perf_counter() - t0

            # 5. Critic update
            t0 = time.perf_counter()
            t_replay_h2d = 0.0
            cb = rollout.select(*replay_keys)
            cb_ns_cpu = ns_cpu
            last_qv = 0.0
            with autocast_context(device, amp_dtype = amp_dtype):
                agent_base.refresh_action_vocab_cache()
            try:
                for aux_ep in range(int(args.aux_epochs)):
                    if aux_ep > 0 and prefetch_pool is not None and aux_ep + 1 < int(args.aux_epochs):
                        next_fut = prefetch_pool.submit(_sample_replay_host, local_collect)
                    elif aux_ep > 0:
                        next_fut = None
                    cb_T = int(cb["player_ids"].shape[1])
                    if dyn_slice:
                        if cb_ns_cpu is None:
                            cb_ns_cpu = cb["num_steps"].detach().cpu()
                        perm_cpu = torch.randperm(local_collect)
                        perm = perm_cpu.to(device, non_blocking = True)
                    else:
                        perm_cpu = None
                        perm = torch.randperm(local_collect, device = device)
                    for s in range(0, local_collect, mini_batch_size):
                        e = min(s + mini_batch_size, local_collect)
                        critic_opt.zero_grad(set_to_none = True)
                        num_m = max(1, math.ceil((e - s) / micro_batch_size))
                        inv_m = 1.0 / float(num_m)
                        for mi, ms in enumerate(range(s, e, micro_batch_size)):
                            me = min(ms + micro_batch_size, e)
                            should_sync = (mi == num_m - 1) or (not bool(args.enable_no_sync))
                            mb = cb[perm[ms:me]]
                            if dyn_slice and cb_ns_cpu is not None and perm_cpu is not None:
                                t_mb = select_dynamic_seq_len(cb_ns_cpu[perm_cpu[ms:me]], horizon = cb_T, align = dyn_align, min_len = 16)
                                if t_mb < cb_T:
                                    mb = slice_rollout_to_len(mb, target_t = t_mb, horizon = cb_T)
                            with torch.no_grad():
                                with autocast_context(device, amp_dtype = amp_dtype):
                                    probs_new = agent_infer(rollout = mb).avail_probs.float()
                            with _ddp_sync(critic_model, should_sync = should_sync):
                                with autocast_context(device, amp_dtype = amp_dtype):
                                    cout = critic_model(rollout = mb, avail_probs_for_value = probs_new)
                                qv_loss, _ = crit_post_fn(mb, cout.taken_qvalues.float(), cout.state_values.float())
                                (qv_loss if num_m == 1 else (qv_loss * inv_m)).backward()
                            last_qv = float(qv_loss.detach().item())
                        nn.utils.clip_grad_norm_(critic_base.parameters(), cfg.optimizer.grad_max_norm)
                        critic_opt.step()
                    if aux_ep + 1 < int(args.aux_epochs):
                        th0 = time.perf_counter()
                        host_r = next_fut.result() if next_fut is not None else _sample_replay_host(local_collect)
                        cb_ns_cpu = host_r["num_steps"].detach().cpu() if dyn_slice else None
                        cb = _to_dev(host_r)
                        torch.cuda.synchronize(device)
                        t_replay_h2d += time.perf_counter() - th0
            finally:
                agent_base.clear_action_vocab_cache()
            torch.cuda.synchronize(device)
            t_crit = time.perf_counter() - t0 - t_replay_h2d
            dist_rt.barrier()
            t_total = time.perf_counter() - t_iter0

            iters_rec.append({
                "iter": it,
                "warmup": it < int(args.warmup_iters),
                "rollout_T": rollout_T,
                "avg_mb_T": sum(mb_Ts) / max(len(mb_Ts), 1),
                "collect_total": t_collect,
                "critic_eval": t_ceval,
                "replay_add": t_radd,
                "replay_sample_h2d": t_replay_h2d,
                "policy_update": t_pol,
                "critic_update": t_crit,
                "iter_total": t_total,
                "games_per_sec": int(args.collect_batch_size) / max(t_total, 1e-9),
                "pg_loss": last_pg_vals[0],
                "kl_unif": last_pg_vals[1],
                "kl_ref": last_pg_vals[2],
                "clip_frac": last_pg_vals[3],
                "qv_lbd_loss": last_qv,
            })
    finally:
        sampler.close()
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait = True)

    peak_vram = _max_vram_mib_across_ranks(dist_rt, device)
    if dist_rt.is_primary:
        steady = [r for r in iters_rec if not r["warmup"]] or iters_rec
        keys = ("collect_total", "critic_eval", "replay_add", "replay_sample_h2d", "policy_update", "critic_update", "iter_total", "rollout_T", "avg_mb_T")
        avg = {k: round(sum(r[k] for r in steady) / len(steady), 4) for k in keys}
        avg["games_per_sec"] = round(int(args.collect_batch_size) / max(avg["iter_total"], 1e-9), 2)
        avg["warmup_iter0_sec"] = round(iters_rec[0]["iter_total"], 4) if iters_rec else 0.0
        finite = all(
            math.isfinite(r["pg_loss"]) and math.isfinite(r["qv_lbd_loss"]) and abs(r["qv_lbd_loss"]) < 1e5
            for r in iters_rec
        )
        out = {
            "mode": "vrpo",
            "world_size": world_size,
            "arch": args.arch,
            "total_params": total_params,
            "micro_batch_per_rank": micro_batch_size,
            "mini_batch_per_rank": mini_batch_size,
            "finite": finite,
            "peak_vram_mib": round(peak_vram, 1),
            "steady_avg": avg,
            "last_metrics": {
                "pg_loss": round(iters_rec[-1]["pg_loss"], 6),
                "kl_unif": round(iters_rec[-1]["kl_unif"], 6),
                "kl_ref": round(iters_rec[-1]["kl_ref"], 6),
                "clip_frac": round(iters_rec[-1]["clip_frac"], 6),
                "qv_lbd_loss": round(iters_rec[-1]["qv_lbd_loss"], 6),
            },
            "iterations": iters_rec,
        }
        Path(args.out_json).write_text(json.dumps(out, indent = 2) + "\n", encoding = "utf-8")

    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Worker 2: Online Expansion Distillation benchmark (1x or 4x DDP)
# ---------------------------------------------------------------------------

def _worker_distill_online(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True

    dist_rt = DistributedRuntime.from_env("cuda")
    device = dist_rt.device
    world_size = dist_rt.world_size
    set_global_seed(int(args.seed), offset = dist_rt.rank)

    local_collect = int(args.collect_batch_size) // world_size
    local_rollout = int(args.rollout_batch_size) // world_size

    use_static_buckets = bool(args.use_compile)
    active_buckets = (128,) if use_static_buckets else ()
    dyn_slice = not use_static_buckets
    student_cfg = TrainConfig(
        algo_name = "distill",
        game_name = "doudizhu",
        device = str(device),
        model = ModelConfig(**MARVEL_ARCHS[args.arch]),
        use_compile = bool(args.use_compile),
        compile_backend = "inductor",
        compile_dynamic_shapes = False,
        amp_dtype = args.amp_dtype,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        tpu_seq_buckets = active_buckets,
        cuda_dynamic_seq_slice = dyn_slice,
        collect_batch_size = int(args.collect_batch_size),
        rollout_batch_size = int(args.rollout_batch_size),
        mini_batches = int(args.mini_batches),
        grad_accum_steps = int(args.grad_accum_steps),
        seed = int(args.seed),
    )
    student_cfg.optimizer.muon_cast_dtype = args.muon_cast_dtype
    student_cfg.optimizer.fused_adamw = True

    t_payload = torch.load(str(args.init_checkpoint), map_location = device, weights_only = False)
    t_cfg = Agent.resolve_checkpoint_config(t_payload, cfg = None)
    t_cfg.device = str(device)
    t_cfg.action_encoder_mode = "vocab"
    t_cfg.use_sparse_encoding = False
    teacher_agent_base = Agent(t_cfg, enable_value_head = False).to(device)
    teacher_agent_base.load_checkpoint_payload(t_payload, checkpoint_state_key = "agent_state_dict", eval_mode = True, freeze_parameters = True)
    teacher_critic_base = CentralCritic(t_cfg, output_mode = "qvalue").to(device)
    teacher_critic_base.load_checkpoint_payload(t_payload, checkpoint_state_key = "critic_state_dict", eval_mode = True, freeze_parameters = True)
    t_payload = None

    student_agent_base = Agent(student_cfg, enable_value_head = False).to(device)
    student_critic_base = CentralCritic(student_cfg, output_mode = "qvalue").to(device)
    student_params = sum(p.numel() for p in student_agent_base.parameters()) + sum(p.numel() for p in student_critic_base.parameters())
    a_opt = student_agent_base.configure_optimizer(lr = 1e-3, optimizer = student_cfg.optimizer)
    c_opt = student_critic_base.configure_optimizer(lr = 1e-3, optimizer = student_cfg.optimizer)

    compiler = ModuleCompiler.from_cfg(student_cfg)
    teacher_agent = compiler.compile(teacher_agent_base) if args.use_compile else teacher_agent_base
    teacher_critic = compiler.compile(teacher_critic_base) if args.use_compile else teacher_critic_base
    s_agent = dist_rt.wrap_model(compiler.compile(student_agent_base) if args.use_compile else student_agent_base, gradient_as_bucket_view = True, broadcast_buffers = False, bucket_cap_mb = 50)
    s_critic = dist_rt.wrap_model(compiler.compile(student_critic_base) if args.use_compile else student_critic_base, gradient_as_bucket_view = True, broadcast_buffers = False, bucket_cap_mb = 50)

    amp_dtype = parse_amp_dtype(args.amp_dtype)
    dyn_align = 8
    sampler = Sampler(
        config = SamplerConfig(
            game = student_cfg.game,
            device = device,
            buffer_device = "cpu",
            rollout_batch_size = local_rollout,
            collect_batch_size = local_collect,
            env_seed = int(args.seed) + dist_rt.rank,
            amp_dtype = args.amp_dtype,
            seq_buckets = active_buckets,
            dynamic_seq_slice = dyn_slice,
            dynamic_seq_align = dyn_align,
            rollout_streams = 2,
            use_action_vocab = True,
        )
    )
    mini_batch_size = max(1, math.ceil(local_collect / int(args.mini_batches)))
    micro_batch_size = max(1, math.ceil(mini_batch_size / max(1, int(args.grad_accum_steps))))
    torch.cuda.reset_peak_memory_stats(device)
    iters_rec: list[dict[str, float]] = []
    try:
        for it in range(int(args.warmup_iters) + int(args.measure_iters)):
            torch.cuda.synchronize(device)
            dist_rt.barrier()
            t_iter0 = time.perf_counter()

            t0 = time.perf_counter()
            rollout = sampler.collect(agent_model = teacher_agent)
            torch.cuda.synchronize(device)
            t_collect = time.perf_counter() - t0

            rollout_T = int(rollout["player_ids"].shape[1])
            ns_cpu = sampler.last_collect_batch_cpu["num_steps"] if sampler.last_collect_batch_cpu is not None else rollout["num_steps"].detach().cpu()

            t0 = time.perf_counter()
            with torch.inference_mode(), autocast_context(device, amp_dtype = amp_dtype):
                teacher_agent_base.refresh_action_vocab_cache()
                teacher_critic_base.refresh_action_vocab_cache()
            with torch.no_grad():
                t_probs_all = None
                t_q_all = None
                for s in range(0, local_collect, micro_batch_size):
                    e = min(s + micro_batch_size, local_collect)
                    ch = rollout[s:e]
                    t_c = rollout_T
                    if dyn_slice:
                        t_c = select_dynamic_seq_len(ns_cpu[s:e], horizon = rollout_T, align = dyn_align, min_len = 16)
                        if t_c < rollout_T:
                            ch = slice_rollout_to_len(ch, target_t = t_c, horizon = rollout_T)
                    with autocast_context(device, amp_dtype = amp_dtype):
                        tp = teacher_agent(rollout = ch).avail_probs.detach().float()
                        tq = teacher_critic(rollout = ch).qvalues.detach().float()
                    if t_probs_all is None:
                        t_probs_all = torch.zeros((local_collect, rollout_T, tp.shape[2]), dtype = torch.float32, device = device)
                        t_q_all = torch.zeros((local_collect, rollout_T, tq.shape[2], tq.shape[3]), dtype = torch.float32, device = device)
                    t_probs_all[s:e, :t_c] = tp
                    t_q_all[s:e, :t_c] = tq
            torch.cuda.synchronize(device)
            t_teacher = time.perf_counter() - t0

            t0 = time.perf_counter()
            last_m = (0.0, 0.0, 0.0, 0.0)
            for _ep in range(int(args.policy_epochs)):
                perm_cpu = torch.randperm(local_collect)
                perm = perm_cpu.to(device, non_blocking = True)
                for s in range(0, local_collect, mini_batch_size):
                    e = min(s + mini_batch_size, local_collect)
                    a_opt.zero_grad(set_to_none = True)
                    c_opt.zero_grad(set_to_none = True)
                    num_m = max(1, math.ceil((e - s) / micro_batch_size))
                    inv_m = 1.0 / float(num_m)
                    for mi, ms in enumerate(range(s, e, micro_batch_size)):
                        me = min(ms + micro_batch_size, e)
                        should_sync = (mi == num_m - 1)
                        mb_idx = perm[ms:me]
                        mb = rollout[mb_idx]
                        mb_tp = t_probs_all[mb_idx]
                        mb_tq = t_q_all[mb_idx]
                        if dyn_slice:
                            t_mb = select_dynamic_seq_len(ns_cpu[perm_cpu[ms:me]], horizon = rollout_T, align = dyn_align, min_len = 16)
                            if t_mb < rollout_T:
                                mb = slice_rollout_to_len(mb, target_t = t_mb, horizon = rollout_T)
                                mb_tp = mb_tp[:, :t_mb].contiguous()
                                mb_tq = mb_tq[:, :t_mb].contiguous()
                        with _ddp_sync(s_agent, should_sync = should_sync):
                            with autocast_context(device, amp_dtype = amp_dtype):
                                sp = s_agent(rollout = mb).avail_probs.float()
                            kl, agree = compute_policy_distill_loss(mb, student_probs = sp, teacher_probs = mb_tp)
                            (kl if num_m == 1 else (kl * inv_m)).backward()
                        with _ddp_sync(s_critic, should_sync = should_sync):
                            with autocast_context(device, amp_dtype = amp_dtype):
                                sq = s_critic(rollout = mb).qvalues.float()
                            qh, qm = compute_critic_distill_loss(mb, student_qvalues = sq, teacher_qvalues = mb_tq, huber_delta = 10.0)
                            (qh if num_m == 1 else (qh * inv_m)).backward()
                        last_m = (float(kl.detach().item()), float(agree.detach().item()), float(qh.detach().item()), float(qm.detach().item()))
                    nn.utils.clip_grad_norm_(student_agent_base.parameters(), student_cfg.optimizer.grad_max_norm)
                    a_opt.step()
                    nn.utils.clip_grad_norm_(student_critic_base.parameters(), student_cfg.optimizer.grad_max_norm)
                    c_opt.step()
            torch.cuda.synchronize(device)
            t_train = time.perf_counter() - t0
            dist_rt.barrier()
            t_total = time.perf_counter() - t_iter0
            iters_rec.append({
                "iter": it,
                "warmup": it < int(args.warmup_iters),
                "collect_total": t_collect,
                "teacher_eval": t_teacher,
                "student_update": t_train,
                "iter_total": t_total,
                "games_per_sec": int(args.collect_batch_size) / max(t_total, 1e-9),
                "policy_kl": last_m[0],
                "top1_agree": last_m[1],
                "critic_huber": last_m[2],
                "critic_mae": last_m[3],
            })
    finally:
        sampler.close()

    peak_vram = _max_vram_mib_across_ranks(dist_rt, device)
    if dist_rt.is_primary:
        steady = [r for r in iters_rec if not r["warmup"]] or iters_rec
        avg = {
            k: round(sum(r[k] for r in steady) / len(steady), 4)
            for k in ("collect_total", "teacher_eval", "student_update", "iter_total")
        }
        avg["games_per_sec"] = round(int(args.collect_batch_size) / max(avg["iter_total"], 1e-9), 2)
        out = {
            "mode": "distill_online",
            "world_size": world_size,
            "arch": args.arch,
            "student_params": student_params,
            "micro_batch_per_rank": micro_batch_size,
            "amp_dtype": args.amp_dtype,
            "use_compile": bool(args.use_compile),
            "peak_vram_mib": round(peak_vram, 1),
            "steady_avg": avg,
            "last_metrics": {
                "policy_kl": round(iters_rec[-1]["policy_kl"], 5),
                "top1_agree": round(iters_rec[-1]["top1_agree"], 5),
                "critic_huber": round(iters_rec[-1]["critic_huber"], 5),
                "critic_mae": round(iters_rec[-1]["critic_mae"], 5),
            },
            "iterations": iters_rec,
        }
        Path(args.out_json).write_text(json.dumps(out, indent = 2) + "\n", encoding = "utf-8")

    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Worker 3: Yomi 2.0 4x4090 DDP benchmark (with held-out NLL/acc check)
# ---------------------------------------------------------------------------

def _worker_yomi(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True

    y_cfg = YomiTrainConfig(
        game_name = "doudizhu",
        device = "cuda",
        seed = int(args.seed),
        policy_checkpoint_path = str(args.init_checkpoint),
        total_iterations = int(args.warmup_iters) + int(args.measure_iters),
        rollout_batch_size = int(args.rollout_batch_size),
        collect_interval = int(args.collect_interval),
        collect_warmup_steps = int(args.yomi_warmup_steps),
        use_compile = bool(args.use_compile),
        compile_policy = False,
        compile_dynamic_shapes = True,
        amp_dtype = args.amp_dtype,
        cuda_micro_batch_size = int(args.micro_batch_size),
        cuda_dynamic_seq_slice = bool(args.dynamic_slice),
        logging_dir = str(Path(args.out_json).parent / "yomi_tmp_log"),
        model = YomiModelConfig(**YOMI_ARCHS[args.arch]),
    )
    y_cfg.optimizer.muon_cast_dtype = args.muon_cast_dtype
    y_cfg.optimizer.fused_adamw = True

    runtime = YomiTrainingWorkflow(y_cfg, game = y_cfg.game)
    set_global_seed(int(args.seed), offset = runtime.rank)
    with runtime:
        device = runtime.device
        pad_token = int(runtime.game.PAD_TOKEN)
        policy = runtime.load_frozen_policy(checkpoint_path = args.init_checkpoint)
        model_base = BeliefDecoderConcat(game = runtime.game, model_cfg = y_cfg.model).to(device)
        if args.yomi_checkpoint and Path(args.yomi_checkpoint).exists() and args.arch == "med_5m":
            ck = torch.load(str(args.yomi_checkpoint), map_location = device, weights_only = False)
            model_base.load_state_dict(ck["model_state_dict"], strict = True)
            ck = None
        total_params = sum(p.numel() for p in model_base.parameters())
        optimizer = model_base.configure_optimizer(lr = float(y_cfg.base_lr), optimizer = y_cfg.optimizer)
        model = runtime.prepare(model_base)
        collector = runtime.make_action_root_collector(policy = policy, pad_token = pad_token)
        if int(args.yomi_warmup_steps) > 0:
            collector.warm_start_staggered(
                warmup_steps = int(args.yomi_warmup_steps),
                global_env_start = int(runtime.rank) * int(runtime.local_rollout_batch_size),
                global_env_count = int(y_cfg.rollout_batch_size),
                seed = int(args.seed) + 104729 * (int(runtime.rank) + 1),
            )

        # Fixed validation batch for FP32 vs BF16 parity comparison
        val_batch = collector.collect(collect_interval = int(args.collect_interval))
        torch.cuda.reset_peak_memory_stats(device)
        iters_rec: list[dict[str, float]] = []
        for it in range(int(args.warmup_iters) + int(args.measure_iters)):
            torch.cuda.synchronize(device)
            runtime.barrier()
            t_iter0 = time.perf_counter()

            t0 = time.perf_counter()
            batch = collector.collect(collect_interval = int(args.collect_interval))
            torch.cuda.synchronize(device)
            t_col = time.perf_counter() - t0

            t0 = time.perf_counter()
            step_m = run_training_step(
                model = model,
                optimizer = optimizer,
                batch = batch,
                pad_token = pad_token,
                grad_max_norm = float(y_cfg.optimizer.grad_max_norm),
                reward_to_go_loss_weight = float(y_cfg.reward_to_go_loss_weight),
                amp_dtype = args.amp_dtype,
                micro_batch_size = int(args.micro_batch_size),
                dynamic_seq_slice = bool(args.dynamic_slice),
            )
            torch.cuda.synchronize(device)
            runtime.barrier()
            t_trn = time.perf_counter() - t0
            t_tot = time.perf_counter() - t_iter0

            local_roots = int(batch.batch_size[0])
            tot_roots = int(runtime.reduce_sum(local_roots) or local_roots)
            iters_rec.append({
                "iter": it,
                "warmup": it < int(args.warmup_iters),
                "roots": tot_roots,
                "collect_sec": t_col,
                "train_sec": t_trn,
                "iter_total": t_tot,
                "roots_per_sec": tot_roots / max(t_tot, 1e-9),
                "loss": float(step_m["loss"]),
                "belief_loss": float(step_m["belief_loss"]),
                "token_acc": float(step_m["token_accuracy"]),
            })

        val_m = compute_batch_metrics(
            model = model,
            batch = val_batch,
            pad_token = pad_token,
            reward_to_go_loss_weight = float(y_cfg.reward_to_go_loss_weight),
            amp_dtype = args.amp_dtype,
            micro_batch_size = int(args.micro_batch_size),
            dynamic_seq_slice = bool(args.dynamic_slice),
        )
        v_n = float(val_batch.batch_size[0])
        v_tot = float(runtime.reduce_sum(v_n) or v_n)
        val_nll = float(runtime.reduce_sum(float(val_m["belief_loss"]) * v_n) or 0.0) / max(v_tot, 1.0)
        val_acc = float(runtime.reduce_sum(float(val_m["token_accuracy"]) * v_n) or 0.0) / max(v_tot, 1.0)
        peak_vram = _max_vram_mib_across_ranks(runtime.distributed, device)

        if runtime.is_primary:
            steady = [r for r in iters_rec if not r["warmup"]] or iters_rec
            avg_tot = sum(r["iter_total"] for r in steady) / len(steady)
            avg_col = sum(r["collect_sec"] for r in steady) / len(steady)
            avg_trn = sum(r["train_sec"] for r in steady) / len(steady)
            avg_roots = sum(r["roots"] for r in steady) / len(steady)
            out = {
                "mode": "yomi",
                "world_size": runtime.world_size,
                "arch": args.arch,
                "total_params": total_params,
                "rollout_batch_size": int(args.rollout_batch_size),
                "collect_interval": int(args.collect_interval),
                "micro_batch_size": int(args.micro_batch_size),
                "amp_dtype": args.amp_dtype,
                "use_compile": bool(args.use_compile),
                "peak_vram_mib": round(peak_vram, 1),
                "steady_avg": {
                    "collect_sec": round(avg_col, 4),
                    "train_sec": round(avg_trn, 4),
                    "iter_total": round(avg_tot, 4),
                    "steps_per_sec": round(1.0 / max(avg_tot, 1e-9), 3),
                    "avg_roots_per_step": round(avg_roots, 1),
                    "roots_per_sec": round(avg_roots / max(avg_tot, 1e-9), 1),
                },
                "val_metrics": {
                    "val_roots": int(v_tot),
                    "val_nll": round(val_nll, 6),
                    "val_token_acc": round(val_acc, 6),
                },
                "iterations": iters_rec,
            }
            Path(args.out_json).write_text(json.dumps(out, indent = 2) + "\n", encoding = "utf-8")


# ---------------------------------------------------------------------------
# Worker 4: Fixed-batch VRPO Precision Numerical Audit (FP32 vs Decoupled vs BF16)
# ---------------------------------------------------------------------------

def _run_vrpo_precision_numerical_audit(init_ckpt: Path, out_json: Path) -> dict[str, Any]:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    payload = torch.load(str(init_ckpt), map_location = device, weights_only = False)
    cfg = Agent.resolve_checkpoint_config(payload, cfg = None)
    cfg.device = str(device)
    cfg.action_encoder_mode = "vocab"
    cfg.use_sparse_encoding = False

    agent = Agent(cfg, enable_value_head = False).to(device).eval()
    agent.load_checkpoint_payload(payload, checkpoint_state_key = "agent_state_dict", eval_mode = True, freeze_parameters = True)
    critic = CentralCritic(cfg, output_mode = "qvalue").to(device).eval()
    critic.load_checkpoint_payload(payload, checkpoint_state_key = "critic_state_dict", eval_mode = True, freeze_parameters = True)
    payload = None

    set_global_seed(20261205)
    sampler = Sampler(
        config = SamplerConfig(
            game = cfg.game,
            device = device,
            buffer_device = "cpu",
            rollout_batch_size = 64,
            collect_batch_size = 64,
            env_seed = 20261205,
            amp_dtype = "none",
            rollout_amp_dtype = "none",
            dynamic_seq_slice = True,
            rollout_streams = 2,
            use_action_vocab = True,
        )
    )
    try:
        batch = sampler.collect(agent_model = agent)
    finally:
        sampler.close()

    # Compare FP32 vs BF16 forward probs & critic Q-values on identical collected states
    with torch.no_grad():
        p_fp32 = agent(rollout = batch).avail_probs.float()
        with autocast_context(device, amp_dtype = "bf16"):
            p_bf16 = agent(rollout = batch).avail_probs.float()
        q_fp32 = critic(rollout = batch).qvalues.float()
        with autocast_context(device, amp_dtype = "bf16"):
            q_bf16 = critic(rollout = batch).qvalues.float()

    B, T = batch["player_ids"].shape
    time_mask = torch.arange(T, device = device).unsqueeze(0) < batch["num_steps"].unsqueeze(1)
    act_mask = time_mask & (batch["player_ids"] >= 0)
    avail_mask = (batch["avail_weights"] > 0) & act_mask.unsqueeze(-1)
    p_diff = (p_fp32 - p_bf16).abs()[avail_mask]
    q_diff = (q_fp32 - q_bf16).abs()[avail_mask.unsqueeze(-1).expand_as(q_fp32)]

    # Compute exact IS ratio r = pi_fp32(a|s) / pi_bf16(a|s) simulating Decoupled (BF16 rollout -> FP32 learner)
    batch_bf16_ref = batch.clone()
    batch_bf16_ref.set("avail_probs", p_bf16)
    batch_fp32_ref = batch.clone()
    batch_fp32_ref.set("avail_probs", p_fp32)

    gae_fp32 = compute_gae_from_qvalue(batch_fp32_ref, q_fp32, avail_probs_new = p_fp32)
    pg_fp32 = compute_clipped_pg_loss(batch_fp32_ref, clip_coef = 0.02, avail_probs_new = p_fp32, player_advantage = gae_fp32.player_advantage)

    gae_dec = compute_gae_from_qvalue(batch_bf16_ref, q_fp32, avail_probs_new = p_fp32)
    pg_dec = compute_clipped_pg_loss(batch_bf16_ref, clip_coef = 0.02, avail_probs_new = p_fp32, player_advantage = gae_dec.player_advantage)

    gae_bf16 = compute_gae_from_qvalue(batch_bf16_ref, q_bf16, avail_probs_new = p_bf16)
    pg_bf16 = compute_clipped_pg_loss(batch_bf16_ref, clip_coef = 0.02, avail_probs_new = p_bf16, player_advantage = gae_bf16.player_advantage)

    act_taken = batch["action_taken"].to(dtype = torch.long)
    p32_taken = p_fp32.gather(dim = -1, index = act_taken.unsqueeze(-1)).squeeze(-1)[act_mask]
    p16_taken = p_bf16.gather(dim = -1, index = act_taken.unsqueeze(-1)).squeeze(-1)[act_mask]
    is_ratio_err = (p32_taken / p16_taken.clamp(min = 1e-9) - 1.0).abs()

    # Critic Huber loss comparison at iter 0
    c_out_32 = critic(rollout = batch_fp32_ref, avail_probs_for_value = p_fp32)
    cg_32 = compute_gae_from_value_and_qpred(batch_fp32_ref, value = c_out_32.state_values.float(), qvalue_pred = c_out_32.taken_qvalues.float())
    ql_32 = compute_qvalue_loss_from_pred(batch_fp32_ref, c_out_32.taken_qvalues.float(), qvalue_lbd_true = cg_32.qvalue_lbd_true, qvalue_td1_true = cg_32.qvalue_td1_true)

    with autocast_context(device, amp_dtype = "bf16"):
        c_out_16 = critic(rollout = batch_bf16_ref, avail_probs_for_value = p_bf16)
    cg_16 = compute_gae_from_value_and_qpred(batch_bf16_ref, value = c_out_16.state_values.float(), qvalue_pred = c_out_16.taken_qvalues.float())
    ql_16 = compute_qvalue_loss_from_pred(batch_bf16_ref, c_out_16.taken_qvalues.float(), qvalue_lbd_true = cg_16.qvalue_lbd_true, qvalue_td1_true = cg_16.qvalue_td1_true)

    res = {
        "num_games": 64,
        "num_acting_steps": int(act_mask.sum().item()),
        "rollout_prob_diff_bf16_vs_fp32": {
            "mean_abs_diff": float(p_diff.mean().item()),
            "p99_abs_diff": float(torch.quantile(p_diff, 0.99).item()),
            "max_abs_diff": float(p_diff.max().item()),
        },
        "critic_q_diff_bf16_vs_fp32": {
            "mean_abs_diff": float(q_diff.mean().item()),
            "p99_abs_diff": float(torch.quantile(q_diff, 0.99).item()),
            "max_abs_diff": float(q_diff.max().item()),
        },
        "decoupled_is_ratio_err": {
            "mean_abs_r_minus_1": float(is_ratio_err.mean().item()),
            "p99_abs_r_minus_1": float(torch.quantile(is_ratio_err, 0.99).item()),
            "max_abs_r_minus_1": float(is_ratio_err.max().item()),
            "iter0_clip_frac_at_002": float(pg_dec.clip_frac.item()),
            "iter0_kl_ref": float(pg_dec.kl_ref_mean.item()),
        },
        "iter0_loss_comparison": {
            "fp32_pg_loss": float(pg_fp32.pg_loss_mean.item()),
            "decoupled_pg_loss": float(pg_dec.pg_loss_mean.item()),
            "bf16_pg_loss": float(pg_bf16.pg_loss_mean.item()),
            "fp32_qv_lbd_loss": float(ql_32.qv_lbd_loss_mean.item()),
            "bf16_qv_lbd_loss": float(ql_16.qv_lbd_loss_mean.item()),
            "qv_lbd_abs_diff": abs(float(ql_32.qv_lbd_loss_mean.item()) - float(ql_16.qv_lbd_loss_mean.item())),
        },
    }
    out_json.write_text(json.dumps(res, indent = 2) + "\n", encoding = "utf-8")
    return res


# ---------------------------------------------------------------------------
# Subprocess Launcher Helpers
# ---------------------------------------------------------------------------

def _launch_torchrun(
    *,
    nproc: int,
    script: Path,
    script_args: list[str],
    omp_threads: int,
    out_json: Path,
    socket_nccl: bool = False,
    timeout_sec: int = 300,
) -> dict[str, Any]:
    torchrun_bin = str(Path(sys.executable).parent / "torchrun")
    if out_json.exists():
        out_json.unlink()
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("NCCL_"):
            env.pop(k, None)
    env.update(SOCKET_NCCL_ENV if socket_nccl else OPTIMAL_NCCL_ENV)
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["MKL_NUM_THREADS"] = str(omp_threads)
    env["OPENBLAS_NUM_THREADS"] = str(omp_threads)

    if nproc == 1:
        cmd = [sys.executable, str(script), *script_args, "--out-json", str(out_json)]
    else:
        cmd = [
            torchrun_bin,
            "--standalone",
            f"--nproc_per_node={nproc}",
            str(script),
            *script_args,
            "--out-json",
            str(out_json),
        ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            env = env,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = timeout_sec,
            check = False,
        )
        wall = time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "wall_sec": float(timeout_sec), "error": f"Timeout {timeout_sec}s"}

    if proc.returncode != 0 or not out_json.exists():
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-1000:]
        status = "oom" if "out of memory" in tail.lower() else "failed"
        return {"status": status, "returncode": int(proc.returncode), "wall_sec": round(wall, 2), "error": tail}

    data = json.loads(out_json.read_text(encoding = "utf-8"))
    data["status"] = "ok"
    data["wall_sec"] = round(wall, 2)
    return data


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------

def _run_vrpo_suite(args: argparse.Namespace) -> dict[str, Any]:
    tmp = Path(args.tmp_dir) / "vrpo"
    tmp.mkdir(parents = True, exist_ok = True)
    self_path = Path(__file__).resolve()
    ckpt = str(args.policy_checkpoint)

    # 1. Attribution ablation (fixed global C=4096 = 1024/rank, R=2048 = 512/rank, MB=4, GA=8 -> micro=32, FP32 high)
    ablation_specs = [
        ("1gpu_baseline_unopt", 1, 1024, 512, 4, 8, 1, False, False, False, False, 8, False),
        ("1gpu_optimized_eager", 1, 1024, 512, 4, 8, 2, True, True, True, False, 8, False),
        ("4gpu_socket_nosync0_unopt", 4, 4096, 2048, 4, 8, 1, False, False, False, False, 8, True),
        ("4gpu_nccl_shm_only", 4, 4096, 2048, 4, 8, 1, False, False, False, False, 8, False),
        ("4gpu_plus_nosync", 4, 4096, 2048, 4, 8, 1, True, False, False, False, 8, False),
        ("4gpu_plus_packed_s2", 4, 4096, 2048, 4, 8, 2, True, True, False, False, 8, False),
        ("4gpu_plus_dynslice", 4, 4096, 2048, 4, 8, 2, True, True, True, False, 8, False),
        ("4gpu_plus_compile_static128", 4, 4096, 2048, 4, 8, 2, True, True, False, True, 8, False),
    ]
    ablations: list[dict[str, Any]] = []
    print("\n=== [VRPO 1/3] Attribution Ablation (22.77M, FP32 high, ep=2/2) ===", flush = True)
    for name, nproc, C, R, MB, GA, streams, no_sync, packed, dyns, comp, omp, sock in ablation_specs:
        w_args = [
            "--worker", "vrpo",
            "--arch", "med_22m",
            "--init-checkpoint", ckpt,
            "--collect-batch-size", str(C),
            "--rollout-batch-size", str(R),
            "--mini-batches", str(MB),
            "--grad-accum-steps", str(GA),
            "--rollout-streams", str(streams),
            "--amp-dtype", "none",
            "--rollout-amp-dtype", "none",
            "--muon-cast-dtype", "fp32",
            "--policy-epochs", "2",
            "--aux-epochs", "2",
            "--warmup-iters", "2" if comp else "1",
            "--measure-iters", "3",
        ]
        if not no_sync:
            w_args.append("--disable-no-sync")
        if not packed:
            w_args.append("--disable-packed")
        if not dyns:
            w_args.append("--disable-dynamic-slice")
        if comp:
            w_args.append("--use-compile")
        print(f"  [Ablation] {name} (N={nproc}, C={C}, R={R}, GA={GA})...", flush = True)
        res = _launch_torchrun(
            nproc = nproc,
            script = self_path,
            script_args = w_args,
            omp_threads = omp,
            out_json = tmp / f"abl_{name}.json",
            socket_nccl = sock,
            timeout_sec = 360,
        )
        res["name"] = name
        ablations.append(res)
        if res["status"] == "ok":
            sa = res["steady_avg"]
            print(
                f"    -> {sa['games_per_sec']:.1f} g/s ({sa['iter_total']:.2f}s/it; col={sa['collect_total']:.2f}s "
                f"ce={sa['critic_eval']:.2f}s pol={sa['policy_update']:.2f}s crit={sa['critic_update']:.2f}s "
                f"vram={res['peak_vram_mib']:.0f}MiB)",
                flush = True,
            )
        else:
            print(f"    -> {res['status'].upper()}: {str(res.get('error', ''))[-200:]}", flush = True)

    # 2. 4x4090 VRPO Grid Sweep (FP32 high)
    # Sweep micro_batch in {32, 64, 128, 256}, R in {1024, 2048, 4096}, C in {2048, 4096, 8192},
    # rollout_streams in {1, 2}, use_compile in {False, True}, omp in {8, 12, 14}.
    grid_specs = [
        # (name, C, R, MB, GA, streams, comp, omp)
        ("C4096_R2048_u64_S2_Eager_OMP8",   4096, 2048, 4, 4, 2, False, 8),
        ("C4096_R2048_u128_S2_Eager_OMP8",  4096, 2048, 4, 2, 2, False, 8),
        ("C4096_R2048_u256_S2_Eager_OMP8",  4096, 2048, 4, 1, 2, False, 8),
        ("C4096_R4096_u128_S2_Eager_OMP8",  4096, 4096, 4, 2, 2, False, 8),
        ("C4096_R1024_u128_S2_Eager_OMP8",  4096, 1024, 4, 2, 2, False, 8),
        ("C2048_R2048_u128_S2_Eager_OMP8",  2048, 2048, 4, 1, 2, False, 8),
        ("C8192_R4096_u128_S2_Eager_OMP8",  8192, 4096, 4, 4, 2, False, 8),
        ("C8192_R4096_u256_S2_Eager_OMP8",  8192, 4096, 4, 2, 2, False, 8),
        ("C4096_R2048_u128_S1_Eager_OMP8",  4096, 2048, 4, 2, 1, False, 8),
        ("C4096_R2048_u128_S2_Eager_OMP12", 4096, 2048, 4, 2, 2, False, 12),
        ("C4096_R2048_u128_S2_Eager_OMP14", 4096, 2048, 4, 2, 2, False, 14),
        ("C4096_R2048_u64_S2_Comp_OMP8",    4096, 2048, 4, 4, 2, True,  8),
        ("C4096_R2048_u128_S2_Comp_OMP8",   4096, 2048, 4, 2, 2, True,  8),
        ("C4096_R4096_u128_S2_Comp_OMP8",   4096, 4096, 4, 2, 2, True,  8),
        ("C8192_R4096_u128_S2_Comp_OMP8",   8192, 4096, 4, 4, 2, True,  8),
    ]
    grid_results: list[dict[str, Any]] = []
    print("\n=== [VRPO 2/3] 4x4090 Grid Sweep (22.77M, FP32 high, ep=2/2) ===", flush = True)
    for name, C, R, MB, GA, streams, comp, omp in grid_specs:
        w_args = [
            "--worker", "vrpo",
            "--arch", "med_22m",
            "--init-checkpoint", ckpt,
            "--collect-batch-size", str(C),
            "--rollout-batch-size", str(R),
            "--mini-batches", str(MB),
            "--grad-accum-steps", str(GA),
            "--rollout-streams", str(streams),
            "--amp-dtype", "none",
            "--rollout-amp-dtype", "none",
            "--muon-cast-dtype", "fp32",
            "--policy-epochs", "2",
            "--aux-epochs", "2",
            "--warmup-iters", "2" if comp else "1",
            "--measure-iters", "3",
        ]
        if comp:
            w_args.append("--use-compile")
        print(f"  [Grid] {name}...", flush = True)
        res = _launch_torchrun(
            nproc = 4,
            script = self_path,
            script_args = w_args,
            omp_threads = omp,
            out_json = tmp / f"grid_{name}.json",
            timeout_sec = 360,
        )
        res["name"] = name
        res["candidate"] = {
            "collect_batch_size": C,
            "rollout_batch_size": R,
            "mini_batches": MB,
            "grad_accum_steps": GA,
            "micro_batch_per_rank": (C // 4) // (MB * GA),
            "rollout_streams": streams,
            "use_compile": comp,
            "omp_threads": omp,
        }
        grid_results.append(res)
        if res["status"] == "ok":
            sa = res["steady_avg"]
            print(
                f"    -> {sa['games_per_sec']:.1f} g/s ({sa['iter_total']:.2f}s/it; col={sa['collect_total']:.2f}s "
                f"pol={sa['policy_update']:.2f}s crit={sa['critic_update']:.2f}s vram={res['peak_vram_mib']:.0f}MiB)",
                flush = True,
            )
        else:
            print(f"    -> {res['status'].upper()}: {str(res.get('error', ''))[-200:]}", flush = True)

    feasible = [r for r in grid_results if r["status"] == "ok" and r.get("finite", False) and r["peak_vram_mib"] <= 21500.0]
    feasible.sort(key = lambda r: r["steady_avg"]["games_per_sec"], reverse = True)
    winner = feasible[0]
    wc = winner["candidate"]
    # Also find best C=4096 config for apples-to-apples Phase 1 comparison
    feasible_c4096 = [r for r in feasible if r["candidate"]["collect_batch_size"] == 4096]
    winner_c4096 = feasible_c4096[0] if feasible_c4096 else winner

    # 3. Precision Pareto on Winner (+ 1x4090 weak-scaling counterparts!)
    print(f"\n=== [VRPO 3/3] Precision Pareto on Winner ({winner['name']}) + 1x4090 Weak Scaling ===", flush = True)
    pareto_specs = [
        ("4gpu_fp32_safe",       4, wc["collect_batch_size"],      wc["rollout_batch_size"],      "none", "none", "fp32"),
        ("4gpu_decoupled_bf16r", 4, wc["collect_batch_size"],      wc["rollout_batch_size"],      "none", "bf16", "fp32"),
        ("4gpu_full_bf16",       4, wc["collect_batch_size"],      wc["rollout_batch_size"],      "bf16", "bf16", "bf16"),
        ("1gpu_fp32_safe",       1, wc["collect_batch_size"] // 4, wc["rollout_batch_size"] // 4, "none", "none", "fp32"),
        ("1gpu_decoupled_bf16r", 1, wc["collect_batch_size"] // 4, wc["rollout_batch_size"] // 4, "none", "bf16", "fp32"),
        ("1gpu_full_bf16",       1, wc["collect_batch_size"] // 4, wc["rollout_batch_size"] // 4, "bf16", "bf16", "bf16"),
    ]
    pareto_results: dict[str, Any] = {}
    for pname, nproc, C, R, amp, ramp, mcast in pareto_specs:
        w_args = [
            "--worker", "vrpo",
            "--arch", "med_22m",
            "--init-checkpoint", ckpt,
            "--collect-batch-size", str(C),
            "--rollout-batch-size", str(R),
            "--mini-batches", str(wc["mini_batches"]),
            "--grad-accum-steps", str(wc["grad_accum_steps"]),
            "--rollout-streams", str(wc["rollout_streams"]),
            "--amp-dtype", amp,
            "--rollout-amp-dtype", ramp,
            "--muon-cast-dtype", mcast,
            "--policy-epochs", "2",
            "--aux-epochs", "2",
            "--warmup-iters", "2" if wc["use_compile"] else "1",
            "--measure-iters", "4",
        ]
        if wc["use_compile"]:
            w_args.append("--use-compile")
        print(f"  [Pareto] {pname}...", flush = True)
        res = _launch_torchrun(
            nproc = nproc,
            script = self_path,
            script_args = w_args,
            omp_threads = wc["omp_threads"],
            out_json = tmp / f"pareto_{pname}.json",
            timeout_sec = 360,
        )
        pareto_results[pname] = res
        if res["status"] == "ok":
            sa = res["steady_avg"]
            print(f"    -> {sa['games_per_sec']:.1f} g/s ({sa['iter_total']:.2f}s/it, vram={res['peak_vram_mib']:.0f}MiB)", flush = True)

    num_audit = _run_vrpo_precision_numerical_audit(Path(ckpt), tmp / "precision_num_audit.json")
    print(
        f"  [NumAudit] BF16 rollout vs FP32 max_p_diff={num_audit['rollout_prob_diff_bf16_vs_fp32']['max_abs_diff']:.5f} "
        f"| IS ratio p99|r-1|={num_audit['decoupled_is_ratio_err']['p99_abs_r_minus_1']:.5f} "
        f"| iter0 clip_frac={num_audit['decoupled_is_ratio_err']['iter0_clip_frac_at_002']:.5f} "
        f"| iter0 kl_ref={num_audit['decoupled_is_ratio_err']['iter0_kl_ref']:.6f}",
        flush = True,
    )

    return {
        "hardware": "4xRTX 4090 (24GiB, PCIe SYS) + 56 vCPU EPYC 7542",
        "nccl_env": OPTIMAL_NCCL_ENV,
        "arch": "med_22m (v1.3 256/384/6L/8H, 22.77M)",
        "winner_fp32_safe": winner,
        "winner_c4096_fp32_safe": winner_c4096,
        "precision_pareto": pareto_results,
        "precision_numerical_audit": num_audit,
        "attribution_ablation": ablations,
        "grid_results": grid_results,
    }


def _run_distill_suite(args: argparse.Namespace) -> dict[str, Any]:
    tmp = Path(args.tmp_dir) / "distill"
    tmp.mkdir(parents = True, exist_ok = True)
    self_path = Path(__file__).resolve()
    ckpt = str(args.policy_checkpoint)

    # 1. Online Distillation (22.77M -> 22.77M) on 4x4090 + 1x4090 baseline
    online_specs = [
        ("1gpu_fp32_C1024_u64_eager",  1, 1024, 512,  4, 4, "none", "fp32", False),
        ("4gpu_fp32_C4096_u64_eager",  4, 4096, 2048, 4, 4, "none", "fp32", False),
        ("4gpu_fp32_C4096_u128_eager", 4, 4096, 2048, 4, 2, "none", "fp32", False),
        ("4gpu_fp32_C4096_u128_comp",  4, 4096, 2048, 4, 2, "none", "fp32", True),
        ("4gpu_bf16_C4096_u128_eager", 4, 4096, 2048, 4, 2, "bf16", "bf16", False),
        ("4gpu_bf16_C4096_u128_comp",  4, 4096, 2048, 4, 2, "bf16", "bf16", True),
        ("4gpu_bf16_C4096_u256_comp",  4, 4096, 2048, 4, 1, "bf16", "bf16", True),
        ("1gpu_bf16_C1024_u128_comp",  1, 1024, 512,  4, 2, "bf16", "bf16", True),
    ]
    online_results: list[dict[str, Any]] = []
    print("\n=== [Distill 1/2] Online Distillation Grid (22.77M -> 22.77M) ===", flush = True)
    for name, nproc, C, R, MB, GA, amp, mcast, comp in online_specs:
        w_args = [
            "--worker", "distill_online",
            "--arch", "med_22m",
            "--init-checkpoint", ckpt,
            "--collect-batch-size", str(C),
            "--rollout-batch-size", str(R),
            "--mini-batches", str(MB),
            "--grad-accum-steps", str(GA),
            "--amp-dtype", amp,
            "--muon-cast-dtype", mcast,
            "--policy-epochs", "2",
            "--warmup-iters", "2" if comp else "1",
            "--measure-iters", "3",
        ]
        if comp:
            w_args.append("--use-compile")
        print(f"  [OnlineDistill] {name}...", flush = True)
        res = _launch_torchrun(
            nproc = nproc,
            script = self_path,
            script_args = w_args,
            omp_threads = 8,
            out_json = tmp / f"online_{name}.json",
            timeout_sec = 360,
        )
        res["name"] = name
        online_results.append(res)
        if res["status"] == "ok":
            sa = res["steady_avg"]
            lm = res["last_metrics"]
            print(
                f"    -> {sa['games_per_sec']:.1f} g/s ({sa['iter_total']:.2f}s/it, vram={res['peak_vram_mib']:.0f}MiB) "
                f"kl={lm['policy_kl']:.4f} top1={lm['top1_agree']:.4f} q_mae={lm['critic_mae']:.4f}",
                flush = True,
            )
        else:
            print(f"    -> {res['status'].upper()}: {str(res.get('error', ''))[-200:]}", flush = True)

    # 2. Offline Search Teacher Distillation (3,000 real HYB samples)
    offline_script = Path(__file__).resolve().parent / "train_search_distill.py"
    offline_specs = [
        ("1gpu_fp32_b128_eager", 1, 128, 1, "none", "fp32", False),
        ("4gpu_fp32_b64_eager",  4, 64,  1, "none", "fp32", False),
        ("4gpu_fp32_b128_eager", 4, 128, 1, "none", "fp32", False),
        ("4gpu_fp32_b256_eager", 4, 256, 1, "none", "fp32", False),
        ("4gpu_fp32_b256_comp",  4, 256, 1, "none", "fp32", True),
        ("4gpu_bf16_b128_eager", 4, 128, 1, "bf16", "bf16", False),
        ("4gpu_bf16_b256_eager", 4, 256, 1, "bf16", "bf16", False),
        ("4gpu_bf16_b256_comp",  4, 256, 1, "bf16", "bf16", True),
        ("4gpu_bf16_b512_eager", 4, 512, 1, "bf16", "bf16", False),
        ("1gpu_bf16_b256_eager", 1, 256, 1, "bf16", "bf16", False),
    ]
    offline_results: list[dict[str, Any]] = []
    print("\n=== [Distill 2/2] Offline Search Teacher Distillation Grid (3k real HYB samples) ===", flush = True)
    for name, nproc, bsz, ga, amp, mcast, comp in offline_specs:
        s_args = [
            "--dataset-dir", str(args.search_dataset_dir),
            "--init-checkpoint", ckpt,
            "--out-dir", str(tmp / f"off_out_{name}"),
            "--epochs", "4",
            "--batch-size", str(bsz),
            "--grad-accum-steps", str(ga),
            "--amp-dtype", amp,
            "--muon-cast-dtype", mcast,
            "--endgame-weight", "2.0",
            "--bomb-div-weight", "3.0",
            "--num-workers", "4",
        ]
        if comp:
            s_args.append("--use-compile")
        print(f"  [OfflineDistill] {name}...", flush = True)
        res = _launch_torchrun(
            nproc = nproc,
            script = offline_script,
            script_args = s_args,
            omp_threads = 8,
            out_json = tmp / f"offline_{name}.json",
            timeout_sec = 300,
        )
        res["name"] = name
        offline_results.append(res)
        if res["status"] == "ok":
            last_ep = res["epochs"][-1]
            print(
                f"    -> {res['steady_samples_per_sec']:.1f} samples/s (vram={res['peak_vram_mib']:.0f}MiB) "
                f"kl={last_ep['policy_kl']:.4f} top1={last_ep['top1_agree']:.4f} q_mae={last_ep['critic_mae']:.4f}",
                flush = True,
            )
        else:
            print(f"    -> {res['status'].upper()}: {str(res.get('error', ''))[-200:]}", flush = True)

    return {
        "hardware": "4xRTX 4090 + 56 vCPU",
        "nccl_env": OPTIMAL_NCCL_ENV,
        "online_distill_results": online_results,
        "offline_search_distill_results": offline_results,
    }


def _run_yomi_suite(args: argparse.Namespace) -> dict[str, Any]:
    tmp = Path(args.tmp_dir) / "yomi"
    tmp.mkdir(parents = True, exist_ok = True)
    self_path = Path(__file__).resolve()

    yomi_specs = [
        # (name, nproc, R_global, interval, mb, amp, mcast, comp, dyns)
        ("1gpu_fp32_R64_I177_mb512_eager",   1, 64,  177, 512,  "none", "fp32", False, True),
        ("1gpu_bf16_R64_I177_mb512_eager",   1, 64,  177, 512,  "bf16", "bf16", False, True),
        ("4gpu_fp32_R128_I177_mb512_eager",  4, 128, 177, 512,  "none", "fp32", False, True),
        ("4gpu_fp32_R256_I177_mb512_nodyns",  4, 256, 177, 512,  "none", "fp32", False, False),
        ("4gpu_fp32_R256_I177_mb512_eager",  4, 256, 177, 512,  "none", "fp32", False, True),
        ("4gpu_fp32_R256_I177_mb1024_eager", 4, 256, 177, 1024, "none", "fp32", False, True),
        ("4gpu_fp32_R256_I128_mb512_eager",  4, 256, 128, 512,  "none", "fp32", False, True),
        ("4gpu_fp32_R512_I177_mb512_eager",  4, 512, 177, 512,  "none", "fp32", False, True),
        ("4gpu_fp32_R256_I177_mb512_comp",   4, 256, 177, 512,  "none", "fp32", True,  True),
        ("4gpu_bf16_R256_I177_mb512_eager",  4, 256, 177, 512,  "bf16", "bf16", False, True),
        ("4gpu_bf16_R256_I177_mb1024_eager", 4, 256, 177, 1024, "bf16", "bf16", False, True),
        ("4gpu_bf16_R512_I177_mb1024_eager", 4, 512, 177, 1024, "bf16", "bf16", False, True),
        ("4gpu_bf16_R256_I177_mb1024_comp",  4, 256, 177, 1024, "bf16", "bf16", True,  True),
        ("4gpu_bf16_R512_I177_mb1024_comp",  4, 512, 177, 1024, "bf16", "bf16", True,  True),
    ]
    results: list[dict[str, Any]] = []
    print("\n=== [Yomi 2.0] 4x4090 Grid Sweep (4.94M, FP32 vs BF16 + Val Parity) ===", flush = True)
    for name, nproc, R, interval, mb, amp, mcast, comp, dyns in yomi_specs:
        w_args = [
            "--worker", "yomi",
            "--arch", "med_5m",
            "--init-checkpoint", str(args.policy_checkpoint),
            "--yomi-checkpoint", str(args.yomi_checkpoint),
            "--rollout-batch-size", str(R),
            "--collect-interval", str(interval),
            "--micro-batch-size", str(mb),
            "--amp-dtype", amp,
            "--muon-cast-dtype", mcast,
            "--yomi-warmup-steps", "32",
            "--warmup-iters", "2" if comp else "1",
            "--measure-iters", "4",
        ]
        if comp:
            w_args.append("--use-compile")
        if not dyns:
            w_args.append("--disable-dynamic-slice")
        print(f"  [Yomi] {name}...", flush = True)
        res = _launch_torchrun(
            nproc = nproc,
            script = self_path,
            script_args = w_args,
            omp_threads = 8,
            out_json = tmp / f"yomi_{name}.json",
            timeout_sec = 300,
        )
        res["name"] = name
        results.append(res)
        if res["status"] == "ok":
            sa = res["steady_avg"]
            vm = res["val_metrics"]
            print(
                f"    -> {sa['roots_per_sec']:.0f} roots/s ({sa['steps_per_sec']:.2f} steps/s; col={sa['collect_sec']:.2f}s "
                f"trn={sa['train_sec']:.2f}s vram={res['peak_vram_mib']:.0f}MiB) val_nll={vm['val_nll']:.4f} acc={vm['val_token_acc']:.4f}",
                flush = True,
            )
        else:
            print(f"    -> {res['status'].upper()}: {str(res.get('error', ''))[-200:]}", flush = True)

    return {
        "hardware": "4xRTX 4090 + 56 vCPU",
        "nccl_env": OPTIMAL_NCCL_ENV,
        "arch": "med_5m (v1.3 h256/6L/8H/2b, 4.94M)",
        "results": results,
    }


def _run_scale_preview_suite(args: argparse.Namespace) -> dict[str, Any]:
    tmp = Path(args.tmp_dir) / "scale"
    tmp.mkdir(parents = True, exist_ok = True)
    self_path = Path(__file__).resolve()
    ckpt = str(args.policy_checkpoint)

    # 1. MARVEL ~58.04M (v1.3 384/512/8L/8H/4s/2a/3f) VRPO
    vrpo_58m_specs = [
        ("58m_vrpo_fp32_C4096_R2048_u32",       4096, 2048, 4, 8, "none", "none", "fp32", False),
        ("58m_vrpo_fp32_C4096_R2048_u64",       4096, 2048, 4, 4, "none", "none", "fp32", False),
        ("58m_vrpo_fp32_C4096_R2048_u64_comp",  4096, 2048, 4, 4, "none", "none", "fp32", True),
        ("58m_vrpo_fp32_C4096_R2048_u128",      4096, 2048, 4, 2, "none", "none", "fp32", False),
        ("58m_vrpo_bf16_C4096_R2048_u64",       4096, 2048, 4, 4, "bf16", "bf16", "bf16", False),
        ("58m_vrpo_bf16_C4096_R2048_u128",      4096, 2048, 4, 2, "bf16", "bf16", "bf16", False),
        ("58m_vrpo_bf16_C4096_R2048_u128_comp", 4096, 2048, 4, 2, "bf16", "bf16", "bf16", True),
    ]
    vrpo_58m: list[dict[str, Any]] = []
    print("\n=== [ScalePreview 1/3] MARVEL ~58.04M 4x4090 VRPO ===", flush = True)
    for name, C, R, MB, GA, amp, ramp, mcast, comp in vrpo_58m_specs:
        w_args = [
            "--worker", "vrpo",
            "--arch", "large_58m",
            "--collect-batch-size", str(C),
            "--rollout-batch-size", str(R),
            "--mini-batches", str(MB),
            "--grad-accum-steps", str(GA),
            "--rollout-streams", "2",
            "--amp-dtype", amp,
            "--rollout-amp-dtype", ramp,
            "--muon-cast-dtype", mcast,
            "--policy-epochs", "2",
            "--aux-epochs", "2",
            "--warmup-iters", "2" if comp else "1",
            "--measure-iters", "2",
        ]
        if comp:
            w_args.append("--use-compile")
        print(f"  [ScaleVRPO] {name}...", flush = True)
        res = _launch_torchrun(nproc = 4, script = self_path, script_args = w_args, omp_threads = 8, out_json = tmp / f"{name}.json", timeout_sec = 360)
        res["name"] = name
        vrpo_58m.append(res)
        if res["status"] == "ok":
            sa = res["steady_avg"]
            print(f"    -> {sa['games_per_sec']:.1f} g/s ({sa['iter_total']:.2f}s/it, vram={res['peak_vram_mib']:.0f}MiB)", flush = True)
        else:
            print(f"    -> {res['status'].upper()}: {str(res.get('error', ''))[-180:]}", flush = True)

    # 2. Online Expansion Distillation (22.77M -> 58.04M)
    distill_58m_specs = [
        ("22m_to_58m_distill_fp32_u32",       4096, 2048, 4, 8, "none", "fp32", False),
        ("22m_to_58m_distill_fp32_u64",       4096, 2048, 4, 4, "none", "fp32", False),
        ("22m_to_58m_distill_bf16_u64",       4096, 2048, 4, 4, "bf16", "bf16", False),
        ("22m_to_58m_distill_bf16_u128",      4096, 2048, 4, 2, "bf16", "bf16", False),
        ("22m_to_58m_distill_bf16_u128_comp", 4096, 2048, 4, 2, "bf16", "bf16", True),
    ]
    distill_58m: list[dict[str, Any]] = []
    print("\n=== [ScalePreview 2/3] Online Expansion Distill (22.77M -> 58.04M) ===", flush = True)
    for name, C, R, MB, GA, amp, mcast, comp in distill_58m_specs:
        w_args = [
            "--worker", "distill_online",
            "--arch", "large_58m",
            "--init-checkpoint", ckpt,
            "--collect-batch-size", str(C),
            "--rollout-batch-size", str(R),
            "--mini-batches", str(MB),
            "--grad-accum-steps", str(GA),
            "--amp-dtype", amp,
            "--muon-cast-dtype", mcast,
            "--policy-epochs", "2",
            "--warmup-iters", "2" if comp else "1",
            "--measure-iters", "2",
        ]
        if comp:
            w_args.append("--use-compile")
        print(f"  [ScaleDistill] {name}...", flush = True)
        res = _launch_torchrun(nproc = 4, script = self_path, script_args = w_args, omp_threads = 8, out_json = tmp / f"{name}.json", timeout_sec = 360)
        res["name"] = name
        distill_58m.append(res)
        if res["status"] == "ok":
            sa = res["steady_avg"]
            print(f"    -> {sa['games_per_sec']:.1f} g/s ({sa['iter_total']:.2f}s/it, vram={res['peak_vram_mib']:.0f}MiB)", flush = True)
        else:
            print(f"    -> {res['status'].upper()}: {str(res.get('error', ''))[-180:]}", flush = True)

    # 3. Yomi 2.0 ~19.44M (v1.3 h512/6L/8H/2b)
    yomi_19m_specs = [
        ("19m_yomi_fp32_R256_I177_mb256", 256, 177, 256, "none", "fp32", False),
        ("19m_yomi_fp32_R256_I177_mb512", 256, 177, 512, "none", "fp32", False),
        ("19m_yomi_bf16_R256_I177_mb512", 256, 177, 512, "bf16", "bf16", False),
        ("19m_yomi_bf16_R512_I177_mb512", 512, 177, 512, "bf16", "bf16", False),
        ("19m_yomi_bf16_R512_I177_mb1024", 512, 177, 1024, "bf16", "bf16", False),
    ]
    yomi_19m: list[dict[str, Any]] = []
    print("\n=== [ScalePreview 3/3] Yomi 2.0 ~19.44M 4x4090 ===", flush = True)
    for name, R, interval, mb, amp, mcast, comp in yomi_19m_specs:
        w_args = [
            "--worker", "yomi",
            "--arch", "large_19m",
            "--init-checkpoint", ckpt,
            "--rollout-batch-size", str(R),
            "--collect-interval", str(interval),
            "--micro-batch-size", str(mb),
            "--amp-dtype", amp,
            "--muon-cast-dtype", mcast,
            "--yomi-warmup-steps", "32",
            "--warmup-iters", "2" if comp else "1",
            "--measure-iters", "3",
        ]
        if comp:
            w_args.append("--use-compile")
        print(f"  [ScaleYomi] {name}...", flush = True)
        res = _launch_torchrun(nproc = 4, script = self_path, script_args = w_args, omp_threads = 8, out_json = tmp / f"{name}.json", timeout_sec = 300)
        res["name"] = name
        yomi_19m.append(res)
        if res["status"] == "ok":
            sa = res["steady_avg"]
            print(f"    -> {sa['roots_per_sec']:.0f} roots/s ({sa['steps_per_sec']:.2f} steps/s, vram={res['peak_vram_mib']:.0f}MiB)", flush = True)
        else:
            print(f"    -> {res['status'].upper()}: {str(res.get('error', ''))[-180:]}", flush = True)

    return {
        "hardware": "4xRTX 4090 (24GiB VRAM/card; target safe headroom <= 20,480 MiB)",
        "nccl_env": OPTIMAL_NCCL_ENV,
        "marvel_58m_arch": MARVEL_ARCHS["large_58m"],
        "yomi_19m_arch": YOMI_ARCHS["large_19m"],
        "marvel_58m_vrpo": vrpo_58m,
        "marvel_22m_to_58m_distill": distill_58m,
        "yomi_19m": yomi_19m,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type = str, default = "", choices = ["", "vrpo", "distill_online", "yomi"])
    parser.add_argument("--suite", type = str, default = "vrpo", choices = ["vrpo", "distill", "yomi", "scale", "all"])
    parser.add_argument("--arch", type = str, default = "med_22m")
    parser.add_argument("--init-checkpoint", type = str, default = "")
    parser.add_argument("--policy-checkpoint", type = Path, default = Path("/workspace/doudizhu/shared_ckpts/exp009_seg2_swa3.pt"))
    parser.add_argument("--yomi-checkpoint", type = Path, default = Path("/workspace/doudizhu/shared_ckpts/yomi_exp002_ckpt_15000.pt"))
    parser.add_argument("--search-dataset-dir", type = Path, default = Path("/dev/shm/doudizhu_perf_tmp/search_teacher_3k"))
    parser.add_argument("--collect-batch-size", type = int, default = 4096)
    parser.add_argument("--rollout-batch-size", type = int, default = 2048)
    parser.add_argument("--mini-batches", type = int, default = 4)
    parser.add_argument("--grad-accum-steps", type = int, default = 4)
    parser.add_argument("--micro-batch-size", type = int, default = 512)
    parser.add_argument("--collect-interval", type = int, default = 177)
    parser.add_argument("--yomi-warmup-steps", type = int, default = 32)
    parser.add_argument("--rollout-streams", type = int, default = 2)
    parser.add_argument("--policy-epochs", type = int, default = 2)
    parser.add_argument("--aux-epochs", type = int, default = 2)
    parser.add_argument("--amp-dtype", type = str, default = "none")
    parser.add_argument("--rollout-amp-dtype", type = str, default = "auto")
    parser.add_argument("--muon-cast-dtype", type = str, default = "fp32")
    parser.add_argument("--use-compile", action = "store_true")
    parser.add_argument("--disable-no-sync", dest = "enable_no_sync", action = "store_false")
    parser.add_argument("--disable-packed", dest = "use_packed", action = "store_false")
    parser.add_argument("--disable-dynamic-slice", dest = "dynamic_slice", action = "store_false")
    parser.add_argument("--disable-fused-adamw", dest = "fused_adamw", action = "store_false")
    parser.set_defaults(enable_no_sync = True, use_packed = True, dynamic_slice = True, fused_adamw = True)
    parser.add_argument("--warmup-iters", type = int, default = 1)
    parser.add_argument("--measure-iters", type = int, default = 3)
    parser.add_argument("--seed", type = int, default = 42)
    parser.add_argument("--tmp-dir", type = Path, default = Path("/dev/shm/doudizhu_perf_tmp/autotune"))
    parser.add_argument("--out-dir", type = Path, default = Path("/dev/shm/doudizhu_perf_tmp/configs"))
    parser.add_argument("--out-json", type = Path, default = Path("/dev/shm/doudizhu_perf_tmp/out.json"))
    args = parser.parse_args()

    if args.worker == "vrpo":
        _worker_vrpo(args)
        return
    if args.worker == "distill_online":
        _worker_distill_online(args)
        return
    if args.worker == "yomi":
        _worker_yomi(args)
        return

    args.out_dir.mkdir(parents = True, exist_ok = True)
    if args.suite in ("vrpo", "all"):
        r = _run_vrpo_suite(args)
        (args.out_dir / "cuda_4x4090_vrpo_med.json").write_text(json.dumps(r, indent = 2) + "\n", encoding = "utf-8")
    if args.suite in ("distill", "all"):
        r = _run_distill_suite(args)
        (args.out_dir / "cuda_4x4090_distill_med.json").write_text(json.dumps(r, indent = 2) + "\n", encoding = "utf-8")
    if args.suite in ("yomi", "all"):
        r = _run_yomi_suite(args)
        (args.out_dir / "cuda_4x4090_yomi_med.json").write_text(json.dumps(r, indent = 2) + "\n", encoding = "utf-8")
    if args.suite in ("scale", "all"):
        r = _run_scale_preview_suite(args)
        (args.out_dir / "cuda_4x4090_scale_preview.json").write_text(json.dumps(r, indent = 2) + "\n", encoding = "utf-8")


if __name__ == "__main__":
    main()
