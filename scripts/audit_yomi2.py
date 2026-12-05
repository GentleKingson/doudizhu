#!/usr/bin/env python3
"""Comprehensive Yomi 2.0 belief model audit script.

Verifies:
  1. Weight health (0 NaN/Inf, param count, checkpoint metadata).
  2. Incremental KV-Cache vs full-sequence forward parity (max abs diff < 1e-5 in FP32)
     and bf16-vs-fp32 sampling consistency.
  3. Held-out validation NLL / token_acc / RTG MAE on fresh EXP009_SEG2_SWA3 (FP32 high)
     greedy rollouts, broken down by opening/midgame/endgame.
  4. Stratified 256-infoset sampling audit (opening / midgame / endgame):
     - Legal & history consistency pass rate (`reconstruct_env` + exact infoset match)
     - Per-card hidden-hand accuracy (hit rate) & belief entropy across card-count buckets
     - Particle uniqueness ratio and single-call latency.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import nanopokerlib as npl
from kagami.connectors.yomi import YomiBeliefModel
from kagami.search.utility import count_remaining_cards_from_history_or_infoset
from marvel.device import autocast_context, import_tpu_if_available, is_tpu_device, resolve_device
from marvel.env_batch import EnvStepBatch
from marvel.eval.arena import MarvelCheckpointPolicy
from marvel.model import Agent
from marvel.runtime.checkpoints import CheckpointManager
from marvel.runtime.sampler import Sampler, SamplerConfig
from yomi.runtime.sampler import CompletedEpisodeRootCollector
from yomi.training.step import compute_batch_metrics


class _CpuCfg:
    device = torch.device("cpu")


def _extract_current_hands_from_history(history_str: str) -> list[Counter[str]]:
    """Compute current remaining hand Counter per player (0=L, 1=P1, 2=P2) from full history_str."""
    hands: list[Counter[str]] = [Counter(), Counter(), Counter()]
    parts = [p.strip() for p in str(history_str).split("|") if p.strip()]
    for seg in parts:
        if "+" in seg:
            tag, cards = seg.split("+", 1)
            pid = {"L": 0, "P1": 1, "P2": 2}[tag.strip().upper()]
            hands[pid].update(cards.strip().upper())
        elif "-" in seg:
            tag, cards = seg.split("-", 1)
            pay = cards.strip().upper()
            if pay and pay != "PASS":
                pid = {"L": 0, "P1": 1, "P2": 2}[tag.strip().upper()]
                hands[pid].subtract(pay)
                hands[pid] = +hands[pid]
    return hands


def _card_assignment_hit_rate(true_hands: list[Counter[str]], pred_hands: list[Counter[str]], view_pid: int) -> float:
    """Fraction of hidden opponent cards assigned to the correct opponent."""
    opps = [p for p in (0, 1, 2) if p != int(view_pid)]
    total_hidden = sum(sum(true_hands[p].values()) for p in opps)
    if total_hidden <= 0:
        return 1.0
    hits = 0
    for p in opps:
        overlap = true_hands[p] & pred_hands[p]
        hits += sum(overlap.values())
    return float(hits) / float(total_hidden)


def _check_kv_cache_parity(yomi_wrapper: YomiBeliefModel, infoset_strs: list[str], device: torch.device) -> dict[str, float]:
    """Compare full-sequence model.forward() vs prefill_belief_prefix + decode_belief_step()."""
    game = yomi_wrapper.game
    model = yomi_wrapper._model
    batch = game.parse_infoset_strs(list(infoset_strs), [""] * len(infoset_strs))
    obs_tokens_np = np.asarray(batch.observations.tokens, dtype = np.int64)
    obs_channels_np = np.asarray(batch.observations.channels, dtype = np.int64)
    num_steps_np = np.asarray(batch.num_steps, dtype = np.int64)
    pids_np = np.asarray(batch.player_ids, dtype = np.int64)

    B, T_obs, _, obs_w = obs_tokens_np.shape
    C = int(obs_channels_np.shape[-1])
    obs_prefix_tokens_np = np.full((B, T_obs, obs_w), int(game.PAD_TOKEN), dtype = np.int64)
    obs_prefix_mask_np = np.zeros((B, T_obs), dtype = np.int64)
    state_channels_np = np.zeros((B, C), dtype = np.int64)
    for b in range(B):
        n = int(num_steps_np[b])
        p = int(pids_np[b, n - 1])
        obs_prefix_tokens_np[b] = obs_tokens_np[b, :, p, :]
        obs_prefix_mask_np[b, :n] = 1
        state_channels_np[b] = obs_channels_np[b, n - 1, p, :]

    obs_t = torch.as_tensor(obs_prefix_tokens_np, dtype = torch.long, device = device)
    mask_t = torch.as_tensor(obs_prefix_mask_np, dtype = torch.long, device = device)
    ch_t = torch.as_tensor(state_channels_np, dtype = torch.float32, device = device)

    S = int(game.MAX_BELIEF_ROWS)
    A = int(game.MAX_BELIEF_CANDIDATES)
    E = int(game.MAX_BELIEF_TOKENS)
    pad = int(game.PAD_TOKEN)

    belief_in = torch.full((B, S, E), pad, dtype = torch.long, device = device)
    cand_tok = torch.full((B, S, A, E), pad, dtype = torch.long, device = device)
    cand_val = torch.zeros((B, S, A), dtype = torch.long, device = device)
    prefixes = [""] * B

    inc_logits_list = []
    inc_logits_bf16_list = []
    active_mask_steps = []
    with torch.inference_mode():
        past_kv, attn_mask = model.prefill_belief_prefix(
            obs_prefix_tokens = obs_t,
            obs_prefix_mask = mask_t,
            state_channels = ch_t,
            num_samples = 1,
        )
        with autocast_context(device, amp_dtype = "bf16" if is_tpu_device(device) else "none"):
            past_kv_bf16, attn_mask_bf16 = model.prefill_belief_prefix(
                obs_prefix_tokens = obs_t,
                obs_prefix_mask = mask_t,
                state_channels = ch_t,
                num_samples = 1,
            )
        step_in = torch.full((B, E), pad, dtype = torch.long, device = device)
        for row_idx in range(S):
            dec = game.expand_belief_prefix_strs(list(infoset_strs), list(prefixes))
            ct = torch.as_tensor(np.asarray(dec["candidate_tokens"], dtype = np.int64), dtype = torch.long, device = device)
            cv = torch.as_tensor(np.asarray(dec["candidate_valid"], dtype = np.int64), dtype = torch.long, device = device)
            cand_tok[:, row_idx] = ct
            cand_val[:, row_idx] = cv
            belief_in[:, row_idx] = step_in
            active = cv.any(dim = -1)
            active_mask_steps.append(active.clone())

            logits_fp32, past_kv, attn_mask = model.decode_belief_step(
                belief_input_token_step = step_in,
                candidate_tokens_step = ct,
                candidate_valid_step = cv,
                past_key_values = past_kv,
                attention_mask = attn_mask,
            )
            inc_logits_list.append(logits_fp32.float())

            with autocast_context(device, amp_dtype = "bf16" if is_tpu_device(device) else "none"):
                logits_bf16, past_kv_bf16, attn_mask_bf16 = model.decode_belief_step(
                    belief_input_token_step = step_in,
                    candidate_tokens_step = ct,
                    candidate_valid_step = cv,
                    past_key_values = past_kv_bf16,
                    attention_mask = attn_mask_bf16,
                )
            inc_logits_bf16_list.append(logits_bf16.float())

            # Always advance deterministically via argmax of valid FP32 logits
            valid_b = cv.to(dtype = torch.bool)
            masked = logits_fp32.float().masked_fill(~valid_b, -1e9)
            picked = masked.argmax(dim = -1)
            row_ar = torch.arange(B, device = device)
            step_in = torch.where(active.unsqueeze(-1), ct[row_ar, picked], torch.full_like(step_in, pad))
            picked_np = picked.detach().cpu().numpy()
            active_np = active.detach().cpu().numpy()
            bstrs = dec["candidate_belief_strs"]
            for b in range(B):
                if active_np[b]:
                    prefixes[b] = str(bstrs[b][int(picked_np[b])]).strip()

        full_out = model(
            obs_prefix_tokens = obs_t,
            obs_prefix_mask = mask_t,
            state_channels = ch_t,
            belief_input_tokens = belief_in,
            candidate_tokens = cand_tok,
            candidate_valid = cand_val,
        )

    inc_logits = torch.stack(inc_logits_list, dim = 1)  # [B, S, A]
    inc_logits_bf16 = torch.stack(inc_logits_bf16_list, dim = 1)
    full_logits = full_out.logits.float()
    valid_mask = cand_val.to(dtype = torch.bool)
    diff_fp32 = (full_logits - inc_logits).abs()[valid_mask]
    max_diff = float(diff_fp32.max().item()) if diff_fp32.numel() > 0 else 0.0
    mean_diff = float(diff_fp32.mean().item()) if diff_fp32.numel() > 0 else 0.0

    # Compare FP32 vs BF16 softmax probability max diff and top1 agreement
    p_fp32 = torch.softmax(inc_logits.masked_fill(~valid_mask, -1e9), dim = -1)
    p_bf16 = torch.softmax(inc_logits_bf16.masked_fill(~valid_mask, -1e9), dim = -1)
    prob_diff_bf16 = (p_fp32 - p_bf16).abs()[valid_mask]
    active_rows = valid_mask.any(dim = -1)
    agree_bf16 = (
        (p_fp32.argmax(dim = -1) == p_bf16.argmax(dim = -1))[active_rows].float().mean().item()
        if bool(active_rows.any().item())
        else 1.0
    )

    return {
        "kv_cache_max_abs_diff_fp32": max_diff,
        "kv_cache_mean_abs_diff_fp32": mean_diff,
        "bf16_vs_fp32_max_prob_diff": float(prob_diff_bf16.max().item()) if prob_diff_bf16.numel() > 0 else 0.0,
        "bf16_vs_fp32_mean_prob_diff": float(prob_diff_bf16.mean().item()) if prob_diff_bf16.numel() > 0 else 0.0,
        "bf16_vs_fp32_top1_agree": float(agree_bf16),
        "num_checked_positions": int(valid_mask.sum().item()),
    }


def _compute_token_entropy_on_infosets(
    yomi_wrapper: YomiBeliefModel,
    infoset_strs: list[str],
    device: torch.device,
) -> list[float]:
    """Compute average per-step binary/candidate entropy (nats) for each infoset along greedy belief decode."""
    game = yomi_wrapper.game
    model = yomi_wrapper._model
    B = len(infoset_strs)
    batch = game.parse_infoset_strs(list(infoset_strs), [""] * B)
    obs_tokens_np = np.asarray(batch.observations.tokens, dtype = np.int64)
    obs_channels_np = np.asarray(batch.observations.channels, dtype = np.int64)
    num_steps_np = np.asarray(batch.num_steps, dtype = np.int64)
    pids_np = np.asarray(batch.player_ids, dtype = np.int64)

    _, T_obs, _, obs_w = obs_tokens_np.shape
    C = int(obs_channels_np.shape[-1])
    obs_prefix_tokens_np = np.full((B, T_obs, obs_w), int(game.PAD_TOKEN), dtype = np.int64)
    obs_prefix_mask_np = np.zeros((B, T_obs), dtype = np.int64)
    state_channels_np = np.zeros((B, C), dtype = np.int64)
    for b in range(B):
        n = int(num_steps_np[b])
        p = int(pids_np[b, n - 1])
        obs_prefix_tokens_np[b] = obs_tokens_np[b, :, p, :]
        obs_prefix_mask_np[b, :n] = 1
        state_channels_np[b] = obs_channels_np[b, n - 1, p, :]

    obs_t = torch.as_tensor(obs_prefix_tokens_np, dtype = torch.long, device = device)
    mask_t = torch.as_tensor(obs_prefix_mask_np, dtype = torch.long, device = device)
    ch_t = torch.as_tensor(state_channels_np, dtype = torch.float32, device = device)

    S = int(game.MAX_BELIEF_ROWS)
    E = int(game.MAX_BELIEF_TOKENS)
    pad = int(game.PAD_TOKEN)
    prefixes = [""] * B
    ent_sums = np.zeros(B, dtype = np.float64)
    ent_counts = np.zeros(B, dtype = np.int64)

    with torch.inference_mode():
        past_kv, attn_mask = model.prefill_belief_prefix(
            obs_prefix_tokens = obs_t,
            obs_prefix_mask = mask_t,
            state_channels = ch_t,
            num_samples = 1,
        )
        step_in = torch.full((B, E), pad, dtype = torch.long, device = device)
        for _ in range(S):
            dec = game.expand_belief_prefix_strs(list(infoset_strs), list(prefixes))
            ct = torch.as_tensor(np.asarray(dec["candidate_tokens"], dtype = np.int64), dtype = torch.long, device = device)
            cv = torch.as_tensor(np.asarray(dec["candidate_valid"], dtype = np.int64), dtype = torch.long, device = device)
            active = cv.any(dim = -1)
            if not bool(active.any().item()):
                break
            logits_fp32, past_kv, attn_mask = model.decode_belief_step(
                belief_input_token_step = step_in,
                candidate_tokens_step = ct,
                candidate_valid_step = cv,
                past_key_values = past_kv,
                attention_mask = attn_mask,
            )
            valid_b = cv.to(dtype = torch.bool)
            masked = logits_fp32.float().masked_fill(~valid_b, -1e9)
            probs = torch.softmax(masked, dim = -1)
            log_probs = torch.log(probs.clamp(min = 1e-12))
            ent = -(probs * log_probs * valid_b.float()).sum(dim = -1).detach().cpu().numpy()
            n_valid = valid_b.sum(dim = -1).detach().cpu().numpy()
            picked = masked.argmax(dim = -1)
            row_ar = torch.arange(B, device = device)
            step_in = torch.where(active.unsqueeze(-1), ct[row_ar, picked], torch.full_like(step_in, pad))
            picked_np = picked.detach().cpu().numpy()
            active_np = active.detach().cpu().numpy()
            bstrs = dec["candidate_belief_strs"]
            for b in range(B):
                if active_np[b]:
                    if n_valid[b] >= 2:
                        ent_sums[b] += float(ent[b])
                        ent_counts[b] += 1
                    prefixes[b] = str(bstrs[b][int(picked_np[b])]).strip()
    return [float(ent_sums[b] / max(int(ent_counts[b]), 1)) for b in range(B)]


def main() -> None:
    parser = argparse.ArgumentParser(description = "Comprehensive Yomi 2.0 belief model audit.")
    parser.add_argument("--belief-checkpoint", type = Path, required = True)
    parser.add_argument("--policy-checkpoint", type = Path, required = True)
    parser.add_argument("--device", type = str, default = "tpu")
    parser.add_argument("--seed", type = int, default = 20268888)
    parser.add_argument("--num-infosets", type = int, default = 256)
    parser.add_argument("--num-samples", type = int, default = 16)
    parser.add_argument("--val-batches", type = int, default = 10)
    parser.add_argument("--output-json", type = Path, required = True)
    args = parser.parse_args()

    if str(args.device).lower() != "cpu":
        import_tpu_if_available()
    dev = resolve_device(args.device, allow_fallback = True)
    game = npl.doudizhu

    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        # 1. Load Yomi 2.0 & check weight health
        yomi = YomiBeliefModel.load_from_checkpoint(checkpoint = args.belief_checkpoint, device = dev, game = game)
        nan_count = 0
        total_params = 0
        for p in yomi._model.parameters():
            total_params += int(p.numel())
            if not bool(torch.isfinite(p).all().item()):
                nan_count += 1
        print(f"[YomiAudit] Loaded {args.belief_checkpoint.name}: params={total_params:,}, nan_tensors={nan_count}", flush = True)
        assert nan_count == 0, f"Yomi checkpoint contains {nan_count} non-finite parameter tensors!"

        # 2. Held-out validation pass using EXP009_SEG2_SWA3 in FP32 high
        policy_agent = CheckpointManager.load_model_from_checkpoint(
            args.policy_checkpoint,
            model_cls = Agent,
            device = dev,
            eval_mode = True,
            freeze_parameters = True,
        )
        if hasattr(policy_agent, "refresh_action_vocab_cache"):
            with torch.inference_mode():
                policy_agent.refresh_action_vocab_cache()
        pol_call = (
            torch.compile(policy_agent, backend = "tpu", dynamic = False)
            if is_tpu_device(dev)
            else policy_agent
        )
        sampler = Sampler(
            config = SamplerConfig(
                game = game,
                device = dev,
                buffer_device = "cpu" if is_tpu_device(dev) else None,
                rollout_batch_size = 64,
                collect_batch_size = 0,
                sampling_temperature = 0.0,
                env_seed = int(args.seed),
                amp_dtype = "none",
                use_action_vocab = False if is_tpu_device(dev) else None,
            )
        )
        collector = CompletedEpisodeRootCollector(
            sampler = sampler,
            policy = pol_call,
            game = game,
            pad_token = int(game.PAD_TOKEN),
        )
        val_chunks = [collector.collect(collect_interval = 6) for _ in range(int(args.val_batches))]
        val_batch = collector._cat_chunks(val_chunks)
        val_rows = int(val_batch.batch_size[0])
        val_metrics_fp32 = compute_batch_metrics(
            model = yomi._model,
            batch = val_batch,
            pad_token = int(game.PAD_TOKEN),
            reward_to_go_loss_weight = 0.5,
            amp_dtype = "none",
        )
        val_metrics_bf16 = compute_batch_metrics(
            model = yomi._model,
            batch = val_batch,
            pad_token = int(game.PAD_TOKEN),
            reward_to_go_loss_weight = 0.5,
            amp_dtype = "bf16" if is_tpu_device(dev) else "none",
        )
        print(
            f"[YomiAudit] Held-out val ({val_rows} roots): "
            f"FP32 nll={val_metrics_fp32['belief_loss']:.4f}, acc={val_metrics_fp32['token_accuracy']*100:.2f}%, "
            f"rtg_mae={val_metrics_fp32.get('reward_to_go_mae', 0.0):.3f} | "
            f"BF16 nll={val_metrics_bf16['belief_loss']:.4f}, acc={val_metrics_bf16['token_accuracy']*100:.2f}%",
            flush = True,
        )

        # 3. Collect stratified 256 (infoset_str, true_history_str, phase) samples from EXP009_SEG2_SWA3 self-play
        target_n = int(args.num_infosets)
        per_bucket = {
            "opening": target_n // 3,
            "midgame": target_n // 3,
            "endgame": target_n - 2 * (target_n // 3),
        }
        buckets: dict[str, list[tuple[str, str, int, int]]] = {"opening": [], "midgame": [], "endgame": []}

        arena_pol = MarvelCheckpointPolicy(
            name = "EXP009_SEG2_SWA3",
            checkpoint = args.policy_checkpoint,
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = is_tpu_device(dev),
            tpu_matmul_precision = "high",
        )
        B_col = 32
        arena_pol.prepare(batch_size = B_col, game = game)
        rng = np.random.default_rng(int(args.seed) + 777)
        envs = game.EnvBatch(B_col)
        sb = envs.reset(int(args.seed) + 1234)
        parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
        h_strs = envs.advance_history_strs([""] * B_col)
        seen_infosets: set[str] = set()
        step_counter = 0
        try:
            while any(len(buckets[k]) < per_bucket[k] for k in buckets) and step_counter < 2000:
                step_counter += 1
                pids = parsed["player_ids"].numpy()
                w = parsed["avail_weights"].numpy()
                toks = parsed["avail_tokens"].numpy()
                is_com = np.asarray(sb.available_actions.is_commit, dtype = bool)
                ch = arena_pol.act_step(parsed_step = parsed, rng = rng)
                for i in range(B_col):
                    if pids[i] < 0:
                        ch[i] = 0

                # Sample non-pending decision points
                if step_counter % 3 == 0:
                    cand_idx = [
                        i for i in range(B_col)
                        if int(pids[i]) >= 0 and h_strs[i] and int(np.flatnonzero(w[i] > 0).size) >= 2
                    ]
                    if cand_idx:
                        inf_list = list(game.infoset_str_from_history_strs([h_strs[i] for i in cand_idx]))
                        for pos, env_i in enumerate(cand_idx):
                            inf_s = str(inf_list[pos])
                            if inf_s in seen_infosets:
                                continue
                            # Skip mid-sequence pending states (check parse_infoset_str succeeds with "")
                            rem_l, rem_p1, rem_p2 = count_remaining_cards_from_history_or_infoset(inf_s)
                            tot_rem = rem_l + rem_p1 + rem_p2
                            if tot_rem >= 38:
                                bname = "opening"
                            elif tot_rem >= 22:
                                bname = "midgame"
                            else:
                                bname = "endgame"
                            if len(buckets[bname]) < per_bucket[bname]:
                                try:
                                    game.parse_infoset_str(inf_s, "")
                                    seen_infosets.add(inf_s)
                                    buckets[bname].append((inf_s, str(h_strs[env_i]), int(pids[env_i]), int(tot_rem)))
                                except Exception:
                                    pass

                sb = envs.step(game.actions_from_np(toks[np.arange(B_col), ch]))
                parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
                nh = envs.advance_history_strs(h_strs)
                t = np.asarray(sb.is_terminal, dtype = bool)
                for i in range(B_col):
                    if t[i]:
                        nh[i] = ""
                h_strs = nh
                if bool(t.any()):
                    arena_pol.reset_envs(t)
        finally:
            arena_pol.close()

        all_samples = buckets["opening"] + buckets["midgame"] + buckets["endgame"]
        print(
            f"[YomiAudit] Collected stratified infosets: opening={len(buckets['opening'])}, "
            f"midgame={len(buckets['midgame'])}, endgame={len(buckets['endgame'])}",
            flush = True,
        )

        # 4. KV-Cache vs full-sequence parity check on 16 diverse infosets (IEEE-754 FP32 on CPU + native device)
        kv_check_infosets = [item[0] for item in all_samples[:16]]
        kv_parity_dev = _check_kv_cache_parity(yomi, kv_check_infosets, device = dev)
        if is_tpu_device(dev):
            yomi_cpu = YomiBeliefModel.load_from_checkpoint(
                checkpoint = args.belief_checkpoint,
                device = "cpu",
                game = game,
                use_static_cache = False,
            )
            kv_parity_cpu = _check_kv_cache_parity(yomi_cpu, kv_check_infosets[:8], device = torch.device("cpu"))
            kv_parity = {
                "kv_cache_max_abs_diff_fp32": kv_parity_cpu["kv_cache_max_abs_diff_fp32"],
                "kv_cache_mean_abs_diff_fp32": kv_parity_cpu["kv_cache_mean_abs_diff_fp32"],
                "kv_cache_max_abs_diff_tpu_high": kv_parity_dev["kv_cache_max_abs_diff_fp32"],
                "kv_cache_mean_abs_diff_tpu_high": kv_parity_dev["kv_cache_mean_abs_diff_fp32"],
                "bf16_vs_fp32_max_prob_diff": kv_parity_dev["bf16_vs_fp32_max_prob_diff"],
                "bf16_vs_fp32_mean_prob_diff": kv_parity_dev["bf16_vs_fp32_mean_prob_diff"],
                "bf16_vs_fp32_top1_agree": kv_parity_dev["bf16_vs_fp32_top1_agree"],
                "num_checked_positions_cpu": kv_parity_cpu["num_checked_positions"],
                "num_checked_positions_tpu": kv_parity_dev["num_checked_positions"],
            }
            del yomi_cpu
        else:
            kv_parity = kv_parity_dev
        print(f"[YomiAudit] KV-Cache parity: {kv_parity}", flush = True)

        # 5. Sample B particles per infoset & audit legality, consistency, hit-rate, entropy, uniqueness, latency
        phase_stats: dict[str, dict[str, Any]] = {}
        overall_total = 0
        overall_legal = 0
        overall_consistent = 0
        overall_hit_rates: list[float] = []
        overall_entropies: list[float] = []
        overall_unique_ratios: list[float] = []
        single_latencies_ms: list[float] = []

        for phase_name in ("opening", "midgame", "endgame"):
            items = buckets[phase_name]
            inf_list = [x[0] for x in items]
            ent_list = []
            for s0 in range(0, len(inf_list), 16):
                ent_list.extend(_compute_token_entropy_on_infosets(yomi, inf_list[s0 : s0 + 16], device = dev))

            p_total = 0
            p_legal = 0
            p_consistent = 0
            p_hits: list[float] = []
            p_uniq: list[float] = []

            # Batch sample in chunks of 16 infosets for speed, plus time 8 individual infosets for single-call latency
            for s0 in range(0, len(items), 16):
                chunk = items[s0 : s0 + 16]
                chunk_infs = [x[0] for x in chunk]
                sampled_groups = yomi.sample_determinized_histories(
                    infoset_strs = chunk_infs,
                    num_samples = int(args.num_samples),
                    temperature = 1.0,
                    seed = int(args.seed) + s0 * 31,
                )
                for (inf_s, true_h, view_pid, _tot_rem), samples in zip(chunk, sampled_groups):
                    true_hands = _extract_current_hands_from_history(true_h)
                    uniq_h: set[str] = set()
                    for smp in samples:
                        p_total += 1
                        overall_total += 1
                        h_pred = str(smp.history_str)
                        uniq_h.add(h_pred)
                        try:
                            game.reconstruct_env(h_pred, "", 0)
                            p_legal += 1
                            overall_legal += 1
                            if str(game.infoset_str_from_history_str(h_pred)) == inf_s:
                                p_consistent += 1
                                overall_consistent += 1
                            pred_hands = _extract_current_hands_from_history(h_pred)
                            hr = _card_assignment_hit_rate(true_hands, pred_hands, view_pid)
                            p_hits.append(hr)
                            overall_hit_rates.append(hr)
                        except Exception:
                            pass
                    ur = float(len(uniq_h)) / float(max(len(samples), 1))
                    p_uniq.append(ur)
                    overall_unique_ratios.append(ur)

            # Time 4 single-infoset calls (warm)
            for idx_t in range(min(4, len(inf_list))):
                t0 = time.perf_counter()
                _ = yomi.sample_determinized_histories(
                    infoset_strs = [inf_list[idx_t]],
                    num_samples = int(args.num_samples),
                    temperature = 1.0,
                    seed = int(args.seed) + 999 + idx_t,
                )
                single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            overall_entropies.extend(ent_list)
            phase_stats[phase_name] = {
                "num_infosets": len(items),
                "total_samples": p_total,
                "legality_pass_rate": float(p_legal / max(p_total, 1)),
                "infoset_consistency_rate": float(p_consistent / max(p_total, 1)),
                "mean_card_hit_rate": float(np.mean(p_hits)) if p_hits else 0.0,
                "mean_token_entropy_nats": float(np.mean(ent_list)) if ent_list else 0.0,
                "mean_unique_ratio": float(np.mean(p_uniq)) if p_uniq else 0.0,
            }

        assert torch.get_float32_matmul_precision() == "high", (
            f"Matmul precision drifted to {torch.get_float32_matmul_precision()}"
        )

        gates = {
            "val_nll_lt_0_28": bool(val_metrics_fp32["belief_loss"] < 0.28),
            "val_token_acc_gt_86_5": bool(val_metrics_fp32["token_accuracy"] > 0.865),
            "zero_nan_inf": bool(nan_count == 0),
            "kv_cache_err_lt_1e5": bool(kv_parity["kv_cache_max_abs_diff_fp32"] < 1e-5),
            "legality_100pct": bool(overall_legal == overall_total and overall_total > 0),
            "consistency_100pct": bool(overall_consistent == overall_total and overall_total > 0),
        }

        payload = {
            "belief_checkpoint": str(args.belief_checkpoint),
            "policy_checkpoint": str(args.policy_checkpoint),
            "device": str(dev),
            "total_params": total_params,
            "nan_tensors": nan_count,
            "heldout_validation": {
                "num_roots": val_rows,
                "seed": int(args.seed),
                "fp32": val_metrics_fp32,
                "bf16": val_metrics_bf16,
            },
            "kv_cache_parity": kv_parity,
            "stratified_sampling_audit": {
                "num_infosets": len(all_samples),
                "num_samples_per_infoset": int(args.num_samples),
                "total_samples": overall_total,
                "legality_pass_rate": float(overall_legal / max(overall_total, 1)),
                "infoset_consistency_rate": float(overall_consistent / max(overall_total, 1)),
                "mean_card_hit_rate": float(np.mean(overall_hit_rates)) if overall_hit_rates else 0.0,
                "mean_token_entropy_nats": float(np.mean(overall_entropies)) if overall_entropies else 0.0,
                "mean_unique_ratio": float(np.mean(overall_unique_ratios)) if overall_unique_ratios else 0.0,
                "single_infoset_mean_ms": float(np.mean(single_latencies_ms)) if single_latencies_ms else 0.0,
                "by_phase": phase_stats,
            },
            "gates": gates,
            "all_gates_passed": bool(all(gates.values())),
        }
        args.output_json.parent.mkdir(parents = True, exist_ok = True)
        args.output_json.write_text(json.dumps(payload, indent = 2) + "\n", encoding = "utf-8")
        print(json.dumps(payload, indent = 2), flush = True)
    finally:
        torch.set_float32_matmul_precision(prev_prec)


if __name__ == "__main__":
    main()
