#!/usr/bin/env python3
"""Stage-by-stage VRPO throughput profiler for TPU v6e-1 / CPU / CUDA."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn

from marvel.buffer import BufferConfig, TrajectoryBuffer, trajectory_field_specs
from marvel.config import TrainConfig
from marvel.device import (
    autocast_context,
    import_tpu_if_available,
    is_tpu_device,
    parse_amp_dtype,
    resolve_device,
    synchronize_device,
)
from marvel.model import Agent, CentralCritic
from marvel.optim import apply_learning_rate
from marvel.runtime.compilation import ModuleCompiler
from marvel.runtime.sampler import Sampler, SamplerConfig
from marvel.training.gae import compute_gae_from_qvalue
from marvel.training.losses import compute_clipped_pg_loss, compute_qvalue_loss
from marvel.utils import set_global_seed


def profile_vrpo(
    *,
    device: str = "tpu",
    game_name: str = "doudizhu",
    collect_batch_size: int = 256,
    rollout_batch_size: int = 256,
    mini_batches: int = 4,
    policy_epochs: int = 2,
    aux_phase_epochs: int = 2,
    replay_buffer_scale: int = 4,
    use_compile: bool = True,
    compile_backend: str = "auto",
    amp_dtype_str: str = "bf16",
    muon_cast_dtype: str = "fp32",
    action_encoder_mode: str = "vocab",
    use_sparse_encoding: bool = False,
    replay_buffer_compact: bool = True,
    chunked_critic_eval: bool = True,
    warmup_iters: int = 1,
    measure_iters: int = 3,
    seed: int = 42,
    matmul_precision: str = "high",
) -> dict[str, Any]:
    import_tpu_if_available()
    torch.set_float32_matmul_precision(matmul_precision)
    set_global_seed(seed)
    dev = resolve_device(device)
    amp_dtype = parse_amp_dtype(amp_dtype_str)

    cfg = TrainConfig(
        algo_name = "vrpo",
        game_name = game_name,
        device = str(dev),
        use_compile = use_compile,
        compile_backend = compile_backend,
        amp_dtype = amp_dtype_str,
        use_sparse_encoding = use_sparse_encoding,
        action_encoder_mode = action_encoder_mode,
        collect_batch_size = collect_batch_size,
        rollout_batch_size = rollout_batch_size,
        mini_batches = mini_batches,
        replay_buffer_scale = replay_buffer_scale,
        seed = seed,
    )
    cfg.optimizer.muon_cast_dtype = muon_cast_dtype
    cfg.vrpo.policy_epochs = policy_epochs
    cfg.vrpo.aux_phase_epochs = aux_phase_epochs
    cfg.vrpo.replay_buffer_compact = replay_buffer_compact
    cfg.vrpo.chunked_critic_eval = chunked_critic_eval

    agent_base = Agent(cfg, enable_value_head = False).to(dev)
    critic_base = CentralCritic(cfg, output_mode = "qvalue").to(dev)
    agent_opt = agent_base.configure_optimizer(lr = cfg.vrpo.base_lr, optimizer = cfg.optimizer)
    critic_opt = critic_base.configure_optimizer(lr = cfg.vrpo.base_lr, optimizer = cfg.optimizer)

    compiler = ModuleCompiler.from_cfg(cfg)
    agent = compiler.compile(agent_base)
    critic = compiler.compile(critic_base)

    compile_step = use_compile and is_tpu_device(dev)
    a_params = list(agent_base.parameters())
    c_params = list(critic_base.parameters())
    if compile_step:
        a_opt_step = torch.compile(agent_opt.step, backend = "tpu", dynamic = False)
        c_opt_step = torch.compile(critic_opt.step, backend = "tpu", dynamic = False)
        a_clip = torch.compile(lambda: nn.utils.clip_grad_norm_(a_params, cfg.optimizer.grad_max_norm), backend = "tpu", dynamic = False)
        c_clip = torch.compile(lambda: nn.utils.clip_grad_norm_(c_params, cfg.optimizer.grad_max_norm), backend = "tpu", dynamic = False)
        gae_fn = torch.compile(compute_gae_from_qvalue, backend = "tpu", dynamic = False)
        pg_fn = torch.compile(compute_clipped_pg_loss, backend = "tpu", dynamic = False)
        qv_fn = torch.compile(compute_qvalue_loss, backend = "tpu", dynamic = False)
    else:
        a_opt_step = agent_opt.step
        c_opt_step = critic_opt.step
        a_clip = lambda: nn.utils.clip_grad_norm_(a_params, cfg.optimizer.grad_max_norm)
        c_clip = lambda: nn.utils.clip_grad_norm_(c_params, cfg.optimizer.grad_max_norm)
        gae_fn = compute_gae_from_qvalue
        pg_fn = compute_clipped_pg_loss
        qv_fn = compute_qvalue_loss

    buf_dev = torch.device("cpu") if is_tpu_device(dev) else dev
    sampler = Sampler(
        config = SamplerConfig(
            game = cfg.game,
            device = dev,
            buffer_device = buf_dev,
            rollout_batch_size = rollout_batch_size,
            collect_batch_size = collect_batch_size,
            amp_dtype = amp_dtype,
            env_seed = seed,
        )
    )
    use_vocab_ids = bool(agent_base._use_action_vocab() and critic_base._use_action_vocab())
    replay_keys = (
        "num_steps",
        "player_ids",
        "obs_tokens",
        "obs_channels",
        "avail_action_ids" if use_vocab_ids else "avail_tokens",
        "avail_weights",
        "action_taken",
        "rewards",
    )
    replay_specs = trajectory_field_specs(
        cfg.game,
        compact = replay_buffer_compact,
        keys = replay_keys,
        include_action_ids = use_vocab_ids,
    )
    replay_buf = TrajectoryBuffer(
        max(replay_buffer_scale * collect_batch_size, 1),
        BufferConfig(game = cfg.game, device = buf_dev, field_specs = replay_specs, compact = replay_buffer_compact),
    )

    stages = [
        "collect_total",
        "critic_eval_rollout",
        "replay_add",
        "policy_update",
        "critic_update",
        "iter_total",
    ]
    per_iter: list[dict[str, float]] = []
    mini_batch_size = max(1, math.ceil(collect_batch_size / mini_batches))

    prefetch_pool = ThreadPoolExecutor(max_workers = 1) if (buf_dev != dev and aux_phase_epochs > 1) else None
    try:
        for it in range(warmup_iters + measure_iters):
            synchronize_device(dev)
            t_iter0 = time.perf_counter()

            # 1. Collect
            t0 = time.perf_counter()
            rollout = sampler.collect(agent_model = agent)
            synchronize_device(dev)
            t_collect = time.perf_counter() - t0

            # 2. Critic eval on rollout
            t0 = time.perf_counter()
            with torch.no_grad():
                if chunked_critic_eval and collect_batch_size > mini_batch_size:
                    qs = []
                    for s in range(0, collect_batch_size, mini_batch_size):
                        e = min(s + mini_batch_size, collect_batch_size)
                        with autocast_context(dev, amp_dtype = amp_dtype):
                            qs.append(critic(rollout = rollout[s:e]).qvalues.detach().float())
                    roll_q = torch.cat(qs, dim = 0)
                else:
                    with autocast_context(dev, amp_dtype = amp_dtype):
                        roll_q = critic(rollout = rollout).qvalues.detach().float()
            synchronize_device(dev)
            t_ceval = time.perf_counter() - t0

            # 3. Replay add (CPU-direct when available) + early prefetch overlapping policy phase!
            t0 = time.perf_counter()
            replay_src = sampler.last_collect_batch_cpu if (sampler.last_collect_batch_cpu is not None and buf_dev.type == "cpu") else rollout
            replay_buf.add(replay_src)
            synchronize_device(dev)
            t_radd = time.perf_counter() - t0

            next_fut: Future | None = None
            if prefetch_pool is not None and aux_phase_epochs > 1:
                next_fut = prefetch_pool.submit(
                    replay_buf.sample,
                    collect_batch_size,
                    keys = replay_keys,
                    cast_to_long = False,
                )

            # 4. Policy update
            t0 = time.perf_counter()
            last_pg = None
            for _ep in range(policy_epochs):
                perm = torch.randperm(collect_batch_size, device = dev)
                for s in range(0, collect_batch_size, mini_batch_size):
                    e = min(s + mini_batch_size, collect_batch_size)
                    idx = perm[s:e]
                    mb = rollout[idx]
                    with autocast_context(dev, amp_dtype = amp_dtype):
                        oa = agent(rollout = mb)
                    probs_new = oa.avail_probs.float()
                    with torch.no_grad():
                        gae = gae_fn(mb, roll_q[idx], avail_probs_new = probs_new, discount_gamma = cfg.discount_gamma, gae_lambda = cfg.ppo.gae_lambda)
                    pg = pg_fn(mb, clip_coef = 0.02, avail_probs_new = probs_new, player_advantage = gae.player_advantage)
                    loss = pg.pg_loss_mean + 0.05 * pg.kl_unif_mean
                    agent_opt.zero_grad(set_to_none = True)
                    loss.backward()
                    a_clip()
                    a_opt_step()
                    last_pg = pg.pg_loss_mean.detach()
            synchronize_device(dev)
            t_pol = time.perf_counter() - t0

            # 5. Critic update
            t0 = time.perf_counter()
            collect_batch = rollout.select(*replay_keys).to(dev)
            last_qv = None
            with autocast_context(dev, amp_dtype = amp_dtype):
                agent_base.refresh_action_vocab_cache()
            try:
                for aux_ep in range(aux_phase_epochs):
                    if aux_ep > 0 and prefetch_pool is not None and aux_ep + 1 < aux_phase_epochs:
                        next_fut = prefetch_pool.submit(
                            replay_buf.sample,
                            collect_batch_size,
                            keys = replay_keys,
                            cast_to_long = False,
                        )
                    elif aux_ep > 0:
                        next_fut = None
                    perm = torch.randperm(collect_batch_size, device = dev)
                    for s in range(0, collect_batch_size, mini_batch_size):
                        e = min(s + mini_batch_size, collect_batch_size)
                        mb = collect_batch[perm[s:e]]
                        with torch.no_grad():
                            with autocast_context(dev, amp_dtype = amp_dtype):
                                probs_new = agent(rollout = mb).avail_probs.float()
                        with autocast_context(dev, amp_dtype = amp_dtype):
                            qv = critic(rollout = mb).qvalues.float()
                        with torch.no_grad():
                            gae = gae_fn(mb, qv, avail_probs_new = probs_new, discount_gamma = cfg.discount_gamma, gae_lambda = cfg.vrpo.gae_lambda)
                        ql = qv_fn(mb, qv, qvalue_lbd_true = gae.qvalue_lbd_true, qvalue_td1_true = gae.qvalue_td1_true)
                        critic_opt.zero_grad(set_to_none = True)
                        ql.qv_lbd_loss_mean.backward()
                        c_clip()
                        c_opt_step()
                        last_qv = ql.qv_lbd_loss_mean.detach()
                    if aux_ep + 1 < aux_phase_epochs:
                        host_r = next_fut.result() if next_fut is not None else replay_buf.sample(collect_batch_size, keys = replay_keys, cast_to_long = False)
                        collect_batch = TrajectoryBuffer.restore_long_dtypes(host_r.to(dev))
            finally:
                agent_base.clear_action_vocab_cache()
            synchronize_device(dev)
            t_crit = time.perf_counter() - t0
            t_total = time.perf_counter() - t_iter0

            rec = {
                "iter": it,
                "warmup": it < warmup_iters,
                "collect_total": t_collect,
                "critic_eval_rollout": t_ceval,
                "replay_add": t_radd,
                "policy_update": t_pol,
                "critic_update": t_crit,
                "iter_total": t_total,
                "games_per_sec": collect_batch_size / max(t_total, 1e-9),
                "pg_loss": float(last_pg.cpu().item()) if last_pg is not None else 0.0,
                "qv_lbd_loss": float(last_qv.cpu().item()) if last_qv is not None else 0.0,
            }
            per_iter.append(rec)
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait = True)

    steady = [r for r in per_iter if not r["warmup"]]
    summary = {k: sum(r[k] for r in steady) / max(len(steady), 1) for k in stages}
    summary["games_per_sec"] = collect_batch_size / max(summary["iter_total"], 1e-9)
    summary["warmup_iter0_sec"] = per_iter[0]["iter_total"] if per_iter else 0.0
    return {
        "config": {
            "device": str(dev),
            "game_name": game_name,
            "collect_batch_size": collect_batch_size,
            "rollout_batch_size": rollout_batch_size,
            "mini_batches": mini_batches,
            "policy_epochs": policy_epochs,
            "aux_phase_epochs": aux_phase_epochs,
            "use_compile": use_compile,
            "compile_backend": compile_backend,
            "amp_dtype": amp_dtype_str,
            "muon_cast_dtype": muon_cast_dtype,
            "action_encoder_mode": action_encoder_mode,
            "use_sparse_encoding": use_sparse_encoding,
            "replay_buffer_compact": replay_buffer_compact,
            "chunked_critic_eval": chunked_critic_eval,
        },
        "steady_avg": summary,
        "iterations": per_iter,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default = "tpu")
    p.add_argument("--game-name", default = "doudizhu")
    p.add_argument("--collect-batch-size", type = int, default = 256)
    p.add_argument("--rollout-batch-size", type = int, default = 256)
    p.add_argument("--mini-batches", type = int, default = 4)
    p.add_argument("--policy-epochs", type = int, default = 2)
    p.add_argument("--aux-phase-epochs", type = int, default = 2)
    p.add_argument("--use-compile", action = "store_true")
    p.add_argument("--no-compile", dest = "use_compile", action = "store_false")
    p.set_defaults(use_compile = True)
    p.add_argument("--amp-dtype", default = "bf16")
    p.add_argument("--muon-cast-dtype", default = "fp32")
    p.add_argument("--action-encoder-mode", default = "vocab")
    p.add_argument("--use-sparse-encoding", action = "store_true")
    p.add_argument("--warmup-iters", type = int, default = 1)
    p.add_argument("--measure-iters", type = int, default = 3)
    p.add_argument("--matmul-precision", default = "high")
    p.add_argument("--out-json", type = Path, default = None)
    args = p.parse_args()

    res = profile_vrpo(
        device = args.device,
        game_name = args.game_name,
        collect_batch_size = args.collect_batch_size,
        rollout_batch_size = args.rollout_batch_size,
        mini_batches = args.mini_batches,
        policy_epochs = args.policy_epochs,
        aux_phase_epochs = args.aux_phase_epochs,
        use_compile = args.use_compile,
        amp_dtype_str = args.amp_dtype,
        muon_cast_dtype = args.muon_cast_dtype,
        action_encoder_mode = args.action_encoder_mode,
        use_sparse_encoding = args.use_sparse_encoding,
        warmup_iters = args.warmup_iters,
        measure_iters = args.measure_iters,
        matmul_precision = args.matmul_precision,
    )
    txt = json.dumps(res, indent = 2)
    print(txt)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents = True, exist_ok = True)
        args.out_json.write_text(txt + "\n", encoding = "utf-8")


if __name__ == "__main__":
    main()
