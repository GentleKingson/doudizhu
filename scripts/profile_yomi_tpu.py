#!/usr/bin/env python3
"""Pinpoint every ms & graph break in Yomi TPU training step (fwd, bwd, opt, H2D, peak mb)."""

from __future__ import annotations

import os
import time
import torch

from marvel.device import import_tpu_if_available, tpu_eager_mode_context
import nanopokerlib as npl
from yomi.config import ModelConfig, TrainConfig
from yomi.model import BeliefDecoderConcat
from yomi.training.step import make_fused_tpu_forward_loss


def main() -> None:
    import_tpu_if_available()
    device = torch.device("tpu")
    torch.set_float32_matmul_precision("medium")

    game = npl.doudizhu
    m_cfg = ModelConfig(
        history_dim = 512,
        decoder_layers = 6,
        decoder_heads = 8,
        belief_layers = 2,
        enable_reward_to_go_head = True,
    )
    cfg = TrainConfig(device = "tpu", amp_dtype = "bf16", model = m_cfg)

    with tpu_eager_mode_context("defer_and_fuse"):
        model = BeliefDecoderConcat(game = game, model_cfg = m_cfg).to(device)
        opt = model.configure_optimizer(lr = float(cfg.base_lr), optimizer = cfg.optimizer)
        params = list(model.parameters())

        def _clip_step() -> None:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        clip_step = torch.compile(_clip_step, backend = "tpu", dynamic = False)
        fused = make_fused_tpu_forward_loss(
            model,
            pad_token = int(game.PAD_TOKEN),
            reward_to_go_loss_weight = 1.0,
            has_rtg = True,
            amp_dtype = "bf16",
            obs_pos_offset = 177,
            compile_fn = True,
        )

        # Synthetic valid static-shape batch (no frozen policy in HBM!)
        for B, T in [(512, 48), (1024, 48)]:
            print(f"\n=== PROFILING B={B}, T={T} (NO policy in HBM) ===", flush = True)
            obs_tok = torch.zeros((B, T, int(game.MAX_OBSERVATION_TOKENS)), dtype = torch.uint8, device = device)
            obs_msk = torch.ones((B, T), dtype = torch.uint8, device = device)
            state_ch = torch.zeros((B, int(game.NUM_CHANNELS)), dtype = torch.uint8, device = device)
            bel_in = torch.zeros((B, int(game.MAX_BELIEF_ROWS), int(game.MAX_BELIEF_TOKENS)), dtype = torch.uint8, device = device)
            cand_tok = torch.zeros((B, int(game.MAX_BELIEF_ROWS), int(game.MAX_BELIEF_CANDIDATES), int(game.MAX_BELIEF_TOKENS)), dtype = torch.uint8, device = device)
            cand_tok[..., 0] = 2
            cand_tok[..., 1] = 13
            cand_tok[..., 2] = 90
            cand_val = torch.ones((B, int(game.MAX_BELIEF_ROWS), int(game.MAX_BELIEF_CANDIDATES)), dtype = torch.uint8, device = device)
            tgt_idx = torch.zeros((B, int(game.MAX_BELIEF_ROWS)), dtype = torch.int8, device = device)
            tgt_tok = torch.zeros((B, int(game.MAX_BELIEF_ROWS), int(game.MAX_BELIEF_TOKENS)), dtype = torch.uint8, device = device)
            tgt_msk = torch.ones((B, int(game.MAX_BELIEF_ROWS)), dtype = torch.uint8, device = device)
            seq_val = torch.ones((B,), dtype = torch.bool, device = device)
            w_t = torch.tensor(1.0, dtype = torch.float32, device = device)
            rtg = torch.zeros((B,), dtype = torch.float32, device = device)
            rtg_m = torch.ones((B,), dtype = torch.uint8, device = device)

            # Warmup 3 steps
            for _ in range(3):
                opt.zero_grad(set_to_none = True)
                out = fused(obs_tok, obs_msk, state_ch, bel_in, cand_tok, cand_val, tgt_idx, tgt_tok, tgt_msk, seq_val, w_t, rtg, rtg_m)
                out[0].backward()
                clip_step()
            _ = out[1].detach().cpu().item()

            # Time 20 pure fwd+bwd+opt steps (ZERO H2D!)
            t0 = time.perf_counter()
            for _ in range(20):
                opt.zero_grad(set_to_none = True)
                out = fused(obs_tok, obs_msk, state_ch, bel_in, cand_tok, cand_val, tgt_idx, tgt_tok, tgt_msk, seq_val, w_t, rtg, rtg_m)
                out[0].backward()
                clip_step()
            _ = out[1].detach().cpu().item()
            dt = time.perf_counter() - t0
            rps = (20 * B) / dt
            avg_seq = T + 40
            n_p = sum(p.numel() for p in params)
            flops = 6.0 * (n_p * 0.95) * avg_seq + 12.0 * 6 * 512 * (avg_seq ** 2)
            tflops = rps * flops / 1e12
            print(f"[PURE TPU] B={B} T={T}: {dt/20*1000:.2f} ms/step | {rps:.1f} rps | {tflops:.1f} TFLOPS ({100*tflops/197:.1f}% MFU)", flush = True)

            # Time 20 fwd-only vs fwd+bwd (no opt)
            t_f0 = time.perf_counter()
            for _ in range(20):
                out = fused(obs_tok, obs_msk, state_ch, bel_in, cand_tok, cand_val, tgt_idx, tgt_tok, tgt_msk, seq_val, w_t, rtg, rtg_m)
            _ = out[1].detach().cpu().item()
            dt_f = time.perf_counter() - t_f0

            t_fb0 = time.perf_counter()
            for _ in range(20):
                opt.zero_grad(set_to_none = True)
                out = fused(obs_tok, obs_msk, state_ch, bel_in, cand_tok, cand_val, tgt_idx, tgt_tok, tgt_msk, seq_val, w_t, rtg, rtg_m)
                out[0].backward()
            _ = out[1].detach().cpu().item()
            dt_fb = time.perf_counter() - t_fb0
            print(f"[BREAKDOWN] fwd={dt_f/20*1000:.2f}ms | fwd+bwd={dt_fb/20*1000:.2f}ms | opt_step={(dt-dt_fb)/20*1000:.2f}ms", flush = True)


if __name__ == "__main__":
    main()
