#!/usr/bin/env python3
"""Stage-by-stage VRPO throughput profiler for TPU v5e-1 / CPU / CUDA."""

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

from marvel.buffer import (
    BufferConfig,
    TrajectoryBuffer,
    slice_rollout_to_bucket,
    supports_bitpacked_channels,
    trajectory_field_specs,
)
from marvel.config import ModelConfig, TrainConfig
from marvel.device import (
    autocast_context,
    import_tpu_if_available,
    is_tpu_device,
    parse_amp_dtype,
    resolve_device,
    synchronize_device,
    tpu_eager_mode_context,
)
from marvel.model import Agent, CentralCritic
from marvel.runtime.compilation import ModuleCompiler
from marvel.runtime.sampler import Sampler, SamplerConfig
from marvel.training.gae import compute_gae_from_qvalue, compute_gae_from_value_and_qpred
from marvel.training.losses import compute_clipped_pg_loss, compute_qvalue_loss_from_pred
from marvel.utils import get_game_attr, set_global_seed


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "base": {
        "architecture": "v1.3",
        "history_dim": 128,
        "feature_dim": 256,
        "decoder_layers": 4,
        "decoder_heads": 4,
        "state_layers": 3,
        "action_layers": 2,
        "fuse_layers": 2,
    },
    "mxu-med": {
        "architecture": "v1.3",
        "history_dim": 256,
        "feature_dim": 384,
        "decoder_layers": 6,
        "decoder_heads": 8,
        "state_layers": 4,
        "action_layers": 2,
        "fuse_layers": 2,
    },
    "mxu-large": {
        "architecture": "v1.3",
        "history_dim": 256,
        "feature_dim": 512,
        "decoder_layers": 6,
        "decoder_heads": 8,
        "state_layers": 4,
        "action_layers": 3,
        "fuse_layers": 2,
    },
}


def profile_vrpo(
    *,
    device: str = "tpu",
    game_name: str = "doudizhu",
    model_preset: str = "base",
    collect_batch_size: int = 512,
    rollout_batch_size: int = 512,
    mini_batches: int = 4,
    grad_accum_steps: int = 1,
    policy_epochs: int = 2,
    aux_phase_epochs: int = 2,
    replay_buffer_scale: int = 16,
    use_compile: bool = True,
    compile_backend: str = "auto",
    amp_dtype_str: str = "bf16",
    muon_cast_dtype: str = "bf16",
    action_encoder_mode: str = "vocab",
    use_sparse_encoding: bool = False,
    replay_buffer_compact: bool = True,
    chunked_critic_eval: bool = True,
    rollout_streams: int = 2,
    seq_buckets: tuple[int, ...] = (128,),
    eager_mode: str = "defer_and_fuse",
    warmup_iters: int = 1,
    measure_iters: int = 4,
    seed: int = 42,
    matmul_precision: str = "medium",
) -> dict[str, Any]:
    import_tpu_if_available()
    torch.set_float32_matmul_precision(matmul_precision)
    set_global_seed(seed)
    dev = resolve_device(device)
    on_tpu = is_tpu_device(dev)
    amp_dtype = parse_amp_dtype(amp_dtype_str)

    if model_preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown model_preset={model_preset!r}; expected one of {sorted(MODEL_PRESETS)}.")
    model_cfg = ModelConfig(**MODEL_PRESETS[model_preset])
    cfg = TrainConfig(
        algo_name = "vrpo",
        game_name = game_name,
        device = str(dev),
        model = model_cfg,
        use_compile = use_compile,
        compile_backend = compile_backend,
        amp_dtype = amp_dtype_str,
        tpu_matmul_precision = matmul_precision,
        tpu_eager_mode = eager_mode,
        tpu_seq_buckets = seq_buckets,
        tpu_rollout_streams = rollout_streams,
        use_sparse_encoding = use_sparse_encoding,
        action_encoder_mode = action_encoder_mode,
        collect_batch_size = collect_batch_size,
        rollout_batch_size = rollout_batch_size,
        mini_batches = mini_batches,
        grad_accum_steps = grad_accum_steps,
        replay_buffer_scale = replay_buffer_scale,
        seed = seed,
    )
    cfg.optimizer.muon_cast_dtype = muon_cast_dtype
    cfg.ppo.agent_epoch = policy_epochs
    cfg.vrpo.aux_epoch = aux_phase_epochs
    cfg.vrpo.replay_buffer_compact = replay_buffer_compact
    cfg.chunked_critic_eval = chunked_critic_eval

    T_horizon = int(get_game_attr(cfg.game, "max_game_horizon"))
    active_buckets = tuple(seq_buckets) if on_tpu else ()

    agent_base = Agent(cfg, enable_value_head = False).to(dev)
    critic_base = CentralCritic(cfg, output_mode = "qvalue").to(dev)
    agent_opt = agent_base.configure_optimizer(lr = cfg.vrpo.base_lr, optimizer = cfg.optimizer)
    critic_opt = critic_base.configure_optimizer(lr = cfg.vrpo.base_lr, optimizer = cfg.optimizer)

    compiler = ModuleCompiler.from_cfg(cfg)
    agent = compiler.compile(agent_base)
    critic = compiler.compile(critic_base)

    compile_step = use_compile and on_tpu
    a_params = list(agent_base.parameters())
    c_params = list(critic_base.parameters())

    def _a_clip_step() -> None:
        nn.utils.clip_grad_norm_(a_params, cfg.optimizer.grad_max_norm)
        agent_opt.step()

    def _c_clip_step() -> None:
        nn.utils.clip_grad_norm_(c_params, cfg.optimizer.grad_max_norm)
        critic_opt.step()

    def _pol_post(mb, mb_q, probs_new, clip_t, reg_t):
        gae = compute_gae_from_qvalue(
            mb,
            mb_q.detach(),
            avail_probs_new = probs_new.detach(),
            discount_gamma = cfg.discount_gamma,
            gae_lambda = cfg.ppo.gae_lambda,
        )
        pg = compute_clipped_pg_loss(
            mb,
            clip_coef = clip_t,
            avail_probs_new = probs_new,
            player_advantage = gae.player_advantage.detach(),
        )
        return pg.pg_loss_mean + reg_t * pg.kl_unif_mean, pg.pg_loss_mean.detach()

    def _crit_post(mb, taken_q, val_pi):
        gae = compute_gae_from_value_and_qpred(
            mb,
            value = val_pi.detach(),
            qvalue_pred = taken_q.detach(),
            discount_gamma = cfg.discount_gamma,
            gae_lambda = cfg.vrpo.gae_lambda,
        )
        ql = compute_qvalue_loss_from_pred(
            mb,
            taken_q,
            qvalue_lbd_true = gae.qvalue_lbd_true.detach(),
            qvalue_td1_true = gae.qvalue_td1_true.detach(),
        )
        return ql.qv_lbd_loss_mean, ql.qv_td1_loss_mean.detach()

    if compile_step:
        a_clip_step = torch.compile(_a_clip_step, backend = "tpu", dynamic = False)
        c_clip_step = torch.compile(_c_clip_step, backend = "tpu", dynamic = False)
        pol_post_fn = torch.compile(_pol_post, backend = "tpu", dynamic = False)
        crit_post_fn = torch.compile(_crit_post, backend = "tpu", dynamic = False)
    else:
        a_clip_step = _a_clip_step
        c_clip_step = _c_clip_step
        pol_post_fn = _pol_post
        crit_post_fn = _crit_post

    clip_t = torch.tensor(0.02, dtype = torch.float32, device = dev)
    reg_t = torch.tensor(0.05, dtype = torch.float32, device = dev)

    buf_dev = torch.device("cpu") if on_tpu else dev
    use_vocab_ids = bool(agent_base._use_action_vocab() and critic_base._use_action_vocab())
    sampler = Sampler(
        config = SamplerConfig(
            game = cfg.game,
            device = dev,
            buffer_device = buf_dev,
            rollout_batch_size = rollout_batch_size,
            collect_batch_size = collect_batch_size,
            amp_dtype = amp_dtype,
            env_seed = seed,
            seq_buckets = active_buckets,
            rollout_streams = rollout_streams if on_tpu else 1,
            use_action_vocab = use_vocab_ids,
        )
    )
    pack_ch = bool(getattr(sampler, "_pack_channels_bits", False) or (on_tpu and replay_buffer_compact and supports_bitpacked_channels(cfg.game)))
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
        pack_channels_bits = pack_ch,
    )
    replay_buf = TrajectoryBuffer(
        max(replay_buffer_scale * collect_batch_size, 1),
        BufferConfig(game = cfg.game, device = buf_dev, field_specs = replay_specs, compact = replay_buffer_compact),
    )

    def _sample_replay_host(batch_n: int):
        b = replay_buf.sample(batch_n, keys = replay_keys, cast_to_long = False)
        if active_buckets:
            b = slice_rollout_to_bucket(b, horizon = T_horizon, bucket_lens = active_buckets)
        return b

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
    micro_batch_size = max(1, math.ceil(mini_batch_size / max(1, grad_accum_steps)))

    prefetch_pool = ThreadPoolExecutor(max_workers = 1) if (buf_dev != dev and aux_phase_epochs > 1) else None
    try:
      with tpu_eager_mode_context(eager_mode if on_tpu else "default"):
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
                if chunked_critic_eval and collect_batch_size > micro_batch_size:
                    qs = []
                    for s in range(0, collect_batch_size, micro_batch_size):
                        e = min(s + micro_batch_size, collect_batch_size)
                        chunk_r = rollout[s:e].clone() if (on_tpu and s > 0) else rollout[s:e]
                        with autocast_context(dev, amp_dtype = amp_dtype):
                            qs.append(critic(rollout = chunk_r).qvalues.detach().float())
                    roll_q = torch.cat(qs, dim = 0)
                else:
                    with autocast_context(dev, amp_dtype = amp_dtype):
                        roll_q = critic(rollout = rollout).qvalues.detach().float()
            synchronize_device(dev)
            t_ceval = time.perf_counter() - t0

            # 3. Replay add + early prefetch overlapping policy phase
            t0 = time.perf_counter()
            replay_src = sampler.last_collect_batch_cpu if (sampler.last_collect_batch_cpu is not None and buf_dev.type == "cpu") else rollout
            replay_buf.add(replay_src)
            t_radd = time.perf_counter() - t0

            next_fut: Future | None = None
            if prefetch_pool is not None and aux_phase_epochs > 1:
                next_fut = prefetch_pool.submit(_sample_replay_host, collect_batch_size)

            # 4. Policy update
            t0 = time.perf_counter()
            last_pg = None
            for _ep in range(policy_epochs):
                perm = torch.randperm(collect_batch_size, device = dev)
                for s in range(0, collect_batch_size, mini_batch_size):
                    e = min(s + mini_batch_size, collect_batch_size)
                    agent_opt.zero_grad(set_to_none = True)
                    num_micro = max(1, math.ceil((e - s) / micro_batch_size))
                    inv_micro = 1.0 / float(num_micro)
                    for ms in range(s, e, micro_batch_size):
                        me = min(ms + micro_batch_size, e)
                        mb_idx = perm[ms:me]
                        mb = rollout[mb_idx]
                        with autocast_context(dev, amp_dtype = amp_dtype):
                            oa = agent(rollout = mb)
                        loss, pg_m = pol_post_fn(mb, roll_q[mb_idx], oa.avail_probs.float(), clip_t, reg_t)
                        (loss if num_micro == 1 else (loss * inv_micro)).backward()
                        last_pg = pg_m
                    a_clip_step()
            synchronize_device(dev)
            t_pol = time.perf_counter() - t0

            # 5. Critic update (taken-only grad + detached expected V_pi)
            t0 = time.perf_counter()
            collect_batch = rollout.select(*replay_keys)
            if collect_batch.device != dev:
                collect_batch = collect_batch.to(dev)
            last_qv = None
            with autocast_context(dev, amp_dtype = amp_dtype):
                agent_base.refresh_action_vocab_cache()
            try:
                for aux_ep in range(aux_phase_epochs):
                    if aux_ep > 0 and prefetch_pool is not None and aux_ep + 1 < aux_phase_epochs:
                        next_fut = prefetch_pool.submit(_sample_replay_host, collect_batch_size)
                    elif aux_ep > 0:
                        next_fut = None
                    perm = torch.randperm(collect_batch_size, device = dev)
                    for s in range(0, collect_batch_size, mini_batch_size):
                        e = min(s + mini_batch_size, collect_batch_size)
                        critic_opt.zero_grad(set_to_none = True)
                        num_micro = max(1, math.ceil((e - s) / micro_batch_size))
                        inv_micro = 1.0 / float(num_micro)
                        for ms in range(s, e, micro_batch_size):
                            me = min(ms + micro_batch_size, e)
                            mb = collect_batch[perm[ms:me]]
                            with torch.no_grad():
                                with autocast_context(dev, amp_dtype = amp_dtype):
                                    probs_new = agent(rollout = mb).avail_probs.float()
                            with autocast_context(dev, amp_dtype = amp_dtype):
                                cout = critic(rollout = mb, avail_probs_for_value = probs_new)
                            qv_loss, _ = crit_post_fn(mb, cout.taken_qvalues.float(), cout.state_values.float())
                            (qv_loss if num_micro == 1 else (qv_loss * inv_micro)).backward()
                            last_qv = qv_loss.detach()
                        c_clip_step()
                    if aux_ep + 1 < aux_phase_epochs:
                        host_r = next_fut.result() if next_fut is not None else _sample_replay_host(collect_batch_size)
                        collect_batch = host_r.to(dev)
                        if not on_tpu and replay_buffer_compact:
                            collect_batch = TrajectoryBuffer.restore_long_dtypes(collect_batch)
            finally:
                agent_base.clear_action_vocab_cache()
            synchronize_device(dev)
            t_crit = time.perf_counter() - t0
            t_total = time.perf_counter() - t_iter0

            rec = {
                "iter": it,
                "warmup": it < warmup_iters,
                "T_bucket": int(rollout["player_ids"].shape[1]),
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
        sampler.close()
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
            "grad_accum_steps": grad_accum_steps,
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
            "rollout_streams": rollout_streams,
            "seq_buckets": list(seq_buckets),
            "eager_mode": eager_mode,
        },
        "steady_avg": summary,
        "iterations": per_iter,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default = "tpu")
    p.add_argument("--game-name", default = "doudizhu")
    p.add_argument("--model-preset", default = "base", choices = sorted(MODEL_PRESETS.keys()))
    p.add_argument("--collect-batch-size", type = int, default = 512)
    p.add_argument("--rollout-batch-size", type = int, default = 512)
    p.add_argument("--mini-batches", type = int, default = 4)
    p.add_argument("--grad-accum-steps", type = int, default = 1)
    p.add_argument("--policy-epochs", type = int, default = 2)
    p.add_argument("--aux-phase-epochs", type = int, default = 2)
    p.add_argument("--use-compile", action = "store_true")
    p.add_argument("--no-compile", dest = "use_compile", action = "store_false")
    p.set_defaults(use_compile = True)
    p.add_argument("--amp-dtype", default = "bf16")
    p.add_argument("--muon-cast-dtype", default = "bf16")
    p.add_argument("--action-encoder-mode", default = "vocab")
    p.add_argument("--use-sparse-encoding", action = "store_true")
    p.add_argument("--rollout-streams", type = int, default = 2)
    p.add_argument("--warmup-iters", type = int, default = 1)
    p.add_argument("--measure-iters", type = int, default = 4)
    p.add_argument("--matmul-precision", default = "medium")
    p.add_argument("--out-json", type = Path, default = None)
    args = p.parse_args()

    res = profile_vrpo(
        device = args.device,
        game_name = args.game_name,
        model_preset = args.model_preset,
        collect_batch_size = args.collect_batch_size,
        rollout_batch_size = args.rollout_batch_size,
        mini_batches = args.mini_batches,
        grad_accum_steps = args.grad_accum_steps,
        policy_epochs = args.policy_epochs,
        aux_phase_epochs = args.aux_phase_epochs,
        use_compile = args.use_compile,
        amp_dtype_str = args.amp_dtype,
        muon_cast_dtype = args.muon_cast_dtype,
        action_encoder_mode = args.action_encoder_mode,
        use_sparse_encoding = args.use_sparse_encoding,
        rollout_streams = args.rollout_streams,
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
