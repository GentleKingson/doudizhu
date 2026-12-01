#!/usr/bin/env python3
"""Comprehensive TorchTPU v6e-1 hardware probe, numerical parity test, and VRPO stage profiler."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import nanopokerlib as npl
from marvel.config import TrainConfig
from marvel.device import (
    autocast_context,
    import_tpu_if_available,
    is_tpu_available,
    is_tpu_device,
    parse_amp_dtype,
    resolve_device,
    synchronize_device,
    tpu_device_count,
)
from marvel.model import Agent, CentralCritic, KVCache
from marvel.model.tensordict import TensorDict
from marvel.runtime.compilation import ModuleCompiler, TorchCompileSettings
from marvel.training.gae import compute_gae_from_qvalue, compute_gae_from_value
from marvel.training.losses import compute_clipped_pg_loss, compute_qvalue_loss, compute_value_loss
from marvel.utils import set_global_seed
from yomi.config import ModelConfig as YomiModelConfig
from yomi.model import BeliefDecoderConcat
from yomi.training.loss import masked_belief_candidate_nll, masked_reward_to_go_huber


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def probe_tpu_stack() -> dict[str, Any]:
    """Probe VM hardware, torch_tpu APIs, compile/AMP/Generator support, and env vars."""
    import_tpu_if_available()
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "is_tpu_available": is_tpu_available(),
        "tpu_device_count": tpu_device_count(),
        "env_tpu": {k: v for k, v in os.environ.items() if any(t in k.upper() for t in ("TPU", "XLA", "TORCH", "LIBTPU", "PJRT"))},
    }
    try:
        import torch_tpu  # type: ignore

        info["torch_tpu_version"] = getattr(torch_tpu, "__version__", "unknown")
        info["torch_tpu_file"] = getattr(torch_tpu, "__file__", "unknown")
        info["torch_tpu_attrs"] = sorted(a for a in dir(torch_tpu) if not a.startswith("__"))[:80]
    except Exception as e:
        info["torch_tpu_import_error"] = repr(e)

    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is not None:
        info["torch_tpu_namespace_attrs"] = sorted(a for a in dir(tpu_mod) if not a.startswith("__"))[:80]

    # Check libtpu / jax / torch_xla versions if present
    for pkg in ("libtpu", "torch_xla", "jax"):
        try:
            import importlib.metadata as md

            info[f"{pkg}_dist_version"] = md.version(pkg)
        except Exception:
            pass

    if not is_tpu_available():
        return info

    dev = resolve_device("tpu")
    info["resolved_device"] = str(dev)

    # Probe basic ops, bf16 autocast, Generator, multinomial, compile(backend="tpu")
    probes: dict[str, Any] = {}

    # 1. Basic matmul
    try:
        t0 = time.perf_counter()
        a = torch.randn((512, 512), device = dev)
        b = a @ a.T
        synchronize_device(dev)
        probes["matmul_fp32"] = {"ok": True, "ms": (time.perf_counter() - t0) * 1000.0, "sum": float(b.sum().cpu().item())}
    except Exception as e:
        probes["matmul_fp32"] = {"ok": False, "error": repr(e)}

    # 2. BF16 autocast + SDPA + LayerNorm + RMSNorm
    try:
        q = torch.randn((4, 8, 64, 32), device = dev)
        k = torch.randn((4, 8, 64, 32), device = dev)
        v = torch.randn((4, 8, 64, 32), device = dev)
        with autocast_context(dev, amp_dtype = torch.bfloat16):
            out = F.scaled_dot_product_attention(q, k, v, is_causal = True)
        synchronize_device(dev)
        probes["autocast_bf16_sdpa"] = {"ok": True, "dtype": str(out.dtype), "finite": bool(torch.isfinite(out).all().cpu().item())}
    except Exception as e:
        probes["autocast_bf16_sdpa"] = {"ok": False, "error": repr(e)}

    # 3. torch.multinomial on TPU
    try:
        p = torch.softmax(torch.randn((64, 35), device = dev), dim = -1)
        idx = torch.multinomial(p, num_samples = 1)
        synchronize_device(dev)
        probes["multinomial"] = {"ok": True, "dtype": str(idx.dtype), "shape": list(idx.shape)}
    except Exception as e:
        probes["multinomial"] = {"ok": False, "error": repr(e)}

    # 4. torch.Generator(device="tpu")
    try:
        g = torch.Generator(device = dev).manual_seed(42)
        r = torch.rand((16,), generator = g, device = dev)
        synchronize_device(dev)
        probes["tpu_generator"] = {"ok": True, "sample": float(r[0].cpu().item())}
    except Exception as e:
        probes["tpu_generator"] = {"ok": False, "error": repr(e)}

    # 5. torch.compile(backend="tpu")
    try:
        lin = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256)).to(dev)
        compiled = torch.compile(lin, backend = "tpu", dynamic = False)
        x = torch.randn((64, 256), device = dev)
        t0 = time.perf_counter()
        y1 = compiled(x)
        synchronize_device(dev)
        t_compile = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        y2 = compiled(x)
        synchronize_device(dev)
        t_run = (time.perf_counter() - t1) * 1000.0
        probes["compile_tpu"] = {
            "ok": True,
            "compile_plus_first_ms": round(t_compile, 2),
            "second_run_ms": round(t_run, 2),
            "max_diff_vs_eager": float((y2 - lin(x)).abs().max().cpu().item()),
        }
    except Exception as e:
        probes["compile_tpu"] = {"ok": False, "error": repr(e)}

    # 6. Memory info if available
    for fn_name in ("mem_get_info", "memory_allocated", "max_memory_allocated", "get_device_properties", "get_device_name"):
        fn = getattr(tpu_mod, fn_name, None) if tpu_mod is not None else None
        if callable(fn):
            try:
                probes[f"torch.tpu.{fn_name}"] = repr(fn())
            except Exception as e:
                probes[f"torch.tpu.{fn_name}"] = f"err: {e!r}"

    info["probes"] = probes
    return info


def run_numerical_parity(golden_path: Path | None, game_name: str = "doudizhu") -> dict[str, Any]:
    """Compare TPU eager FP32, compiled FP32, and compiled BF16 against CPU golden reference."""
    dev = resolve_device("tpu")
    results: dict[str, Any] = {"device": str(dev), "game_name": game_name, "modes": {}}

    if golden_path is not None and golden_path.exists():
        ref = torch.load(golden_path, map_location = "cpu", weights_only = False)
        rollout_cpu = TensorDict(ref["rollout"], batch_size = [int(ref["rollout"]["player_ids"].shape[0])], device = "cpu")
        agent_sd = ref["agent_state_dict"]
        critic_sd = ref["critic_state_dict"]
        ref_probs = ref["avail_probs"]
        ref_sv = ref["state_values"]
        ref_qv = ref["qvalues"]
        ref_gae_q = ref["gae_q"]
        ref_pg_loss = float(ref["pg_loss"])
        ref_val_loss = float(ref["val_loss"])
        ref_qv_lbd_loss = float(ref["qv_lbd_loss"])
        ref_a_grads = ref["agent_grads"]
        ref_c_grads = ref["critic_grads"]
        results["golden_source"] = str(golden_path)
    else:
        # Generate CPU reference on the fly using original sparse mode
        set_global_seed(1234)
        cfg_ref = TrainConfig(
            game_name = game_name,
            device = "cpu",
            use_compile = False,
            use_sparse_encoding = True,
            action_encoder_mode = "sparse",
            seed = 1234,
        )
        from marvel.runtime.sampler import Sampler, SamplerConfig

        agent_ref = Agent(cfg_ref, enable_value_head = True)
        critic_ref = CentralCritic(cfg_ref, output_mode = "qvalue")
        agent_sd = {k: v.detach().clone() for k, v in agent_ref.state_dict().items()}
        critic_sd = {k: v.detach().clone() for k, v in critic_ref.state_dict().items()}
        sampler = Sampler(
            config = SamplerConfig(game = cfg_ref.game, device = "cpu", rollout_batch_size = 8, collect_batch_size = 8, env_seed = 1234)
        )
        with torch.no_grad():
            rollout_cpu = sampler.collect(agent_model = agent_ref.eval())
        agent_ref.train()
        critic_ref.train()
        oa = agent_ref(rollout = rollout_cpu)
        oc = critic_ref(rollout = rollout_cpu)
        with torch.no_grad():
            gae = compute_gae_from_qvalue(rollout_cpu, oc.qvalues.detach().float(), avail_probs_new = oa.avail_probs.detach().float())
            gae_v = compute_gae_from_value(rollout_cpu, oa.state_values.detach().float())
        pg = compute_clipped_pg_loss(rollout_cpu, clip_coef = 0.02, avail_probs_new = oa.avail_probs.float(), player_advantage = gae.player_advantage)
        sv_pred_cpu = oa.state_values.float().gather(2, rollout_cpu["player_ids"].clamp(min = 0).unsqueeze(-1)).squeeze(-1)
        vl = compute_value_loss(
            rollout_cpu,
            player_state_value_pred = sv_pred_cpu,
            player_state_value_target = gae_v.player_state_value,
        )
        ql = compute_qvalue_loss(rollout_cpu, oc.qvalues.float(), qvalue_lbd_true = gae.qvalue_lbd_true, qvalue_td1_true = gae.qvalue_td1_true)
        (pg.pg_loss_mean + 0.1 * pg.kl_unif_mean + vl.value_loss_mean).backward()
        ql.qv_lbd_loss_mean.backward()
        ref_probs = oa.avail_probs.detach().cpu()
        ref_sv = oa.state_values.detach().cpu()
        ref_qv = oc.qvalues.detach().cpu()
        ref_gae_q = gae.qvalue_lbd_true.detach().cpu()
        ref_pg_loss = float(pg.pg_loss_mean.item())
        ref_val_loss = float(vl.value_loss_mean.item())
        ref_qv_lbd_loss = float(ql.qv_lbd_loss_mean.item())
        ref_a_grads = {k: p.grad.detach().cpu().clone() for k, p in agent_ref.named_parameters() if p.grad is not None}
        ref_c_grads = {k: p.grad.detach().cpu().clone() for k, p in critic_ref.named_parameters() if p.grad is not None}
        results["golden_source"] = "generated_on_host_cpu"

    rollout_tpu = rollout_cpu.to(dev)
    synchronize_device(dev)

    test_cases = [
        ("tpu_fp32_eager_vocab", False, "fp32", "vocab"),
        ("tpu_fp32_compile_vocab", True, "fp32", "vocab"),
        ("tpu_bf16_compile_vocab", True, "bf16", "vocab"),
    ]

    for name, use_compile, amp_str, mode in test_cases:
        amp_dtype = parse_amp_dtype(amp_str)
        cfg = TrainConfig(
            game_name = game_name,
            device = str(dev),
            use_compile = use_compile,
            compile_backend = "tpu",
            amp_dtype = amp_str,
            use_sparse_encoding = False,
            action_encoder_mode = mode,
            seed = 1234,
        )
        agent = Agent(cfg, enable_value_head = True).to(dev)
        critic = CentralCritic(cfg, output_mode = "qvalue").to(dev)
        agent.load_state_dict(agent_sd, strict = True)
        critic.load_state_dict(critic_sd, strict = True)
        agent.train()
        critic.train()

        compiler = ModuleCompiler.from_cfg(cfg)
        agent_fn = compiler.compile(agent)
        critic_fn = compiler.compile(critic)

        t0 = time.perf_counter()
        with autocast_context(dev, amp_dtype = amp_dtype):
            oa = agent_fn(rollout = rollout_tpu)
            oc = critic_fn(rollout = rollout_tpu)
        with torch.no_grad():
            gae = compute_gae_from_qvalue(rollout_tpu, oc.qvalues.detach().float(), avail_probs_new = oa.avail_probs.detach().float())
            gae_v = compute_gae_from_value(rollout_tpu, oa.state_values.detach().float())
        pg = compute_clipped_pg_loss(rollout_tpu, clip_coef = 0.02, avail_probs_new = oa.avail_probs.float(), player_advantage = gae.player_advantage)
        sv_pred_tpu = oa.state_values.float().gather(2, rollout_tpu["player_ids"].clamp(min = 0).unsqueeze(-1)).squeeze(-1)
        vl = compute_value_loss(
            rollout_tpu,
            player_state_value_pred = sv_pred_tpu,
            player_state_value_target = gae_v.player_state_value,
        )
        ql = compute_qvalue_loss(rollout_tpu, oc.qvalues.float(), qvalue_lbd_true = gae.qvalue_lbd_true, qvalue_td1_true = gae.qvalue_td1_true)
        (pg.pg_loss_mean + 0.1 * pg.kl_unif_mean + vl.value_loss_mean).backward()
        ql.qv_lbd_loss_mean.backward()
        synchronize_device(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        a_cos = [
            _cos_sim(p.grad.cpu(), ref_a_grads[k])
            for k, p in agent.named_parameters()
            if p.grad is not None and k in ref_a_grads
        ]
        c_cos = [
            _cos_sim(p.grad.cpu(), ref_c_grads[k])
            for k, p in critic.named_parameters()
            if p.grad is not None and k in ref_c_grads
        ]
        a_finite = all(bool(torch.isfinite(p.grad).all().cpu().item()) for p in agent.parameters() if p.grad is not None)
        c_finite = all(bool(torch.isfinite(p.grad).all().cpu().item()) for p in critic.parameters() if p.grad is not None)

        results["modes"][name] = {
            "elapsed_ms": round(elapsed_ms, 2),
            "probs_max_diff": float((oa.avail_probs.detach().float().cpu() - ref_probs).abs().max().item()),
            "probs_mean_diff": float((oa.avail_probs.detach().float().cpu() - ref_probs).abs().mean().item()),
            "sv_max_diff": float((oa.state_values.detach().float().cpu() - ref_sv).abs().max().item()),
            "qv_max_diff": float((oc.qvalues.detach().float().cpu() - ref_qv).abs().max().item()),
            "gae_q_max_diff": float((gae.qvalue_lbd_true.detach().float().cpu() - ref_gae_q).abs().max().item()),
            "pg_loss_diff": abs(float(pg.pg_loss_mean.detach().cpu().item()) - ref_pg_loss),
            "val_loss_diff": abs(float(vl.value_loss_mean.detach().cpu().item()) - ref_val_loss),
            "qv_lbd_loss_diff": abs(float(ql.qv_lbd_loss_mean.detach().cpu().item()) - ref_qv_lbd_loss),
            "agent_grad_min_cos": min(a_cos) if a_cos else 0.0,
            "agent_grad_mean_cos": float(np.mean(a_cos)) if a_cos else 0.0,
            "critic_grad_min_cos": min(c_cos) if c_cos else 0.0,
            "critic_grad_mean_cos": float(np.mean(c_cos)) if c_cos else 0.0,
            "grads_finite": a_finite and c_finite,
        }

    # KVCache parity on TPU
    cfg_kv = TrainConfig(game_name = game_name, device = str(dev), use_compile = False, use_sparse_encoding = False, action_encoder_mode = "vocab")
    agent_kv = Agent(cfg_kv, enable_value_head = False).to(dev).eval()
    agent_kv.load_state_dict({k: v for k, v in agent_sd.items() if k in agent_kv.state_dict()}, strict = False)
    agent_kv.refresh_action_vocab_cache()
    B = int(rollout_tpu["player_ids"].shape[0])
    T = int(cfg_kv.game.MAX_GAME_HORIZON)
    with torch.no_grad():
        full_p = agent_kv(rollout = rollout_tpu, use_cache = False).avail_probs
        kv = KVCache(
            agent_kv.decoder_n_layers,
            B * int(cfg_kv.game.NUM_PLAYERS),
            max_ctx_len = T,
            num_heads = agent_kv.decoder.config.num_key_value_heads,
            head_dim = agent_kv.decoder.config.hidden_size // agent_kv.decoder.config.num_attention_heads,
            dtype = torch.float32,
            device = dev,
            sliding_window = False,
        )
        outs = []
        for t in range(8):
            step_td = TensorDict(
                {
                    "num_steps": torch.ones(B, dtype = torch.long, device = dev),
                    "player_ids": rollout_tpu["player_ids"][:, t : t + 1],
                    "obs_tokens": rollout_tpu["obs_tokens"][:, t : t + 1],
                    "obs_channels": rollout_tpu["obs_channels"][:, t : t + 1],
                    "avail_tokens": rollout_tpu["avail_tokens"][:, t : t + 1],
                    "avail_weights": rollout_tpu["avail_weights"][:, t : t + 1],
                },
                batch_size = [B],
                device = dev,
            )
            outs.append(agent_kv(rollout = step_td, use_cache = True, past_key_values = kv).avail_probs)
        cat_p = torch.cat(outs, dim = 1)
        synchronize_device(dev)
        results["kvcache_tpu_max_diff"] = float((cat_p - full_p[:, :8]).abs().max().cpu().item())

    # Yomi parity on TPU
    set_global_seed(77)
    game = getattr(npl, game_name)
    y_cpu = BeliefDecoderConcat(game = game, model_cfg = YomiModelConfig())
    y_tpu = BeliefDecoderConcat(game = game, model_cfg = YomiModelConfig()).to(dev)
    y_tpu.load_state_dict(y_cpu.state_dict(), strict = True)
    B_y, T_obs = 4, 16
    S = int(game.MAX_BELIEF_ROWS)
    A_y = int(game.MAX_BELIEF_CANDIDATES)
    E = int(game.MAX_BELIEF_TOKENS)
    C = int(game.NUM_CHANNELS)
    y_in_cpu = {
        "obs_prefix_tokens": torch.randint(0, int(game.NUM_TOKENS), (B_y, T_obs, int(game.MAX_OBSERVATION_TOKENS))),
        "obs_prefix_mask": torch.ones((B_y, T_obs), dtype = torch.long),
        "state_channels": torch.randn((B_y, C)),
        "belief_input_tokens": torch.randint(0, int(game.NUM_TOKENS), (B_y, S, E)),
        "candidate_tokens": torch.randint(0, int(game.NUM_TOKENS), (B_y, S, A_y, E)),
        "candidate_valid": torch.ones((B_y, S, A_y), dtype = torch.long),
        "reward_to_go_input_tokens": torch.randint(0, int(game.NUM_TOKENS), (B_y, S + 1, E)),
    }
    y_in_tpu = {k: v.to(dev) for k, v in y_in_cpu.items()}
    o_cpu = y_cpu(**y_in_cpu)
    o_tpu = y_tpu(**y_in_tpu)
    synchronize_device(dev)
    results["yomi_tpu_logits_max_diff"] = float((o_tpu.logits.detach().float().cpu() - o_cpu.logits.detach().float()).abs().max().item())
    results["yomi_tpu_rtg_max_diff"] = float((o_tpu.reward_to_go.detach().float().cpu() - o_cpu.reward_to_go.detach().float()).abs().max().item())

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-only", action = "store_true")
    parser.add_argument("--golden", type = Path, default = None)
    parser.add_argument("--game-name", default = "doudizhu")
    parser.add_argument("--out-json", type = Path, default = None)
    args = parser.parse_args()

    out: dict[str, Any] = {"probe": probe_tpu_stack()}
    if not args.probe_only and out["probe"].get("is_tpu_available"):
        out["parity"] = run_numerical_parity(args.golden, game_name = args.game_name)

    txt = json.dumps(out, indent = 2)
    print(txt)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents = True, exist_ok = True)
        args.out_json.write_text(txt + "\n", encoding = "utf-8")


if __name__ == "__main__":
    main()
