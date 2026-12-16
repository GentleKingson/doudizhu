#!/usr/bin/env python3
"""High-throughput 4x4090 + 56-core offline search teacher dataset exporter.

Reuses the Phase 1 validated HYB_r2_t092_r3_minp6_b64_beta4 search engine
(Route 2 1-ply Critic Lookahead + Route 3 minp6 KL-Anchored Endgame Solver)
in FP32(high) across multiple GPU workers to stream compact `.pt` shards
containing high-entropy critical decisions (legal_actions >= 3, top1_prob < thresh):
  - Compact prefix `obs_tokens` (uint8, ragged flat + lengths for minimal RAM/disk)
  - Bit-packed `obs_channels_last` (uint8 [N, P, C//8]) at the target decision step
  - `avail_action_ids` (int16 [N, A]), `avail_weights` (float32 [N, A])
  - `teacher_probs` (float32 [N, A]): search posterior distribution pi_search(.|s)
  - `teacher_qvalues` (float32 [N, A]) & `q_valid_mask` (bool [N, A]): acting-player Q(s, a)
  - `player_id` (int8 [N]), `stage_id` (int8 [N]: 0=midgame, 1=endgame, 2=bomb_divergence)
  - `base_diverged` (bool [N]) & `endgame_solved_frac` (float32 [N])
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import nanopokerlib as npl
from eval_kagami_vs_marvel import SingleProcessKagamiSearcher, decide_search_trigger
from kagami.search.utility import count_remaining_cards_from_history_or_infoset
from marvel.buffer import pack_obs_channels_bits, supports_bitpacked_channels
from marvel.env_batch import EnvStepBatch
from marvel.eval.arena import MarvelCheckpointPolicy
from marvel.model.action_vocab import build_doudizhu_action_vocab, lookup_action_vocab_ids_np


def _is_bomb_action_str(act: str) -> bool:
    s = str(act).strip().upper()
    if not s or s == "PASS":
        return False
    if s in {"BR", "RB", "DX", "XD"}:
        return True
    if "?" in s and len(s) >= 5 and len(set(s[:4])) == 1:
        return True
    if len(s) == 4 and len(set(s)) == 1:
        return True
    return False


class _PackedCpuCfg:
    def __init__(self, vocab_spec: Any, num_tokens: int) -> None:
        self.device = torch.device("cpu")
        self.action_vocab_spec = vocab_spec
        self.action_vocab_num_tokens = int(num_tokens)


def _flush_shard(
    *,
    samples: list[dict[str, Any]],
    out_dir: Path,
    worker_id: int,
    shard_idx: int,
    game: Any,
    shard_prefix: str = "shard",
) -> dict[str, Any]:
    """Pack collected samples into a compact ragged-prefix `.pt` shard."""
    n = len(samples)
    P = int(game.NUM_PLAYERS)
    A = int(game.MAX_AVAILABLE_ACTIONS)
    L_obs = int(game.MAX_OBSERVATION_TOKENS)
    C_packed = int(game.NUM_CHANNELS) // 8 if supports_bitpacked_channels(game) else int(game.NUM_CHANNELS)

    lengths = np.asarray([int(s["num_steps"]) for s in samples], dtype = np.int16)
    offsets = np.zeros(n + 1, dtype = np.int64)
    np.cumsum(lengths, out = offsets[1:])
    total_steps = int(offsets[-1])

    obs_tokens_flat = np.empty((total_steps, P, L_obs), dtype = np.uint8)
    obs_channels_last = np.empty((n, P, C_packed), dtype = np.uint8)
    avail_action_ids = np.empty((n, A), dtype = np.int16)
    avail_weights = np.empty((n, A), dtype = np.float32)
    teacher_probs = np.empty((n, A), dtype = np.float32)
    teacher_qvalues = np.empty((n, A), dtype = np.float32)
    q_valid_mask = np.empty((n, A), dtype = np.bool_)
    player_ids = np.empty((n,), dtype = np.int8)
    stage_ids = np.empty((n,), dtype = np.int8)
    base_diverged = np.empty((n,), dtype = np.bool_)
    endgame_solved_frac = np.empty((n,), dtype = np.float32)

    for i, s in enumerate(samples):
        st, en = int(offsets[i]), int(offsets[i + 1])
        obs_tokens_flat[st:en] = s["obs_tokens"]
        obs_channels_last[i] = s["obs_channels_last"]
        avail_action_ids[i] = s["avail_action_ids"]
        avail_weights[i] = s["avail_weights"]
        teacher_probs[i] = s["teacher_probs"]
        teacher_qvalues[i] = s["teacher_qvalues"]
        q_valid_mask[i] = s["q_valid_mask"]
        player_ids[i] = s["player_id"]
        stage_ids[i] = s["stage_id"]
        base_diverged[i] = s["base_diverged"]
        endgame_solved_frac[i] = s["endgame_solved_frac"]

    prefix = str(shard_prefix or "shard").strip() or "shard"
    shard_path = out_dir / f"{prefix}_w{worker_id:02d}_{shard_idx:04d}.pt"
    payload = {
        "schema_version": 1,
        "game_name": "doudizhu",
        "bitpacked_channels": supports_bitpacked_channels(game),
        "num_samples": n,
        "num_steps": torch.from_numpy(lengths),
        "obs_offsets": torch.from_numpy(offsets),
        "obs_tokens_flat": torch.from_numpy(obs_tokens_flat),
        "obs_channels_last": torch.from_numpy(obs_channels_last),
        "avail_action_ids": torch.from_numpy(avail_action_ids),
        "avail_weights": torch.from_numpy(avail_weights),
        "teacher_probs": torch.from_numpy(teacher_probs),
        "teacher_qvalues": torch.from_numpy(teacher_qvalues),
        "q_valid_mask": torch.from_numpy(q_valid_mask),
        "player_id": torch.from_numpy(player_ids),
        "stage_id": torch.from_numpy(stage_ids),
        "base_diverged": torch.from_numpy(base_diverged),
        "endgame_solved_frac": torch.from_numpy(endgame_solved_frac),
    }
    tmp_path = shard_path.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(shard_path)
    size_bytes = shard_path.stat().st_size
    return {
        "path": shard_path.name,
        "num_samples": n,
        "midgame": int(np.sum(stage_ids == 0)),
        "endgame": int(np.sum(stage_ids == 1)),
        "bomb_divergence": int(np.sum(stage_ids == 2)),
        "routine": int(np.sum(stage_ids == 3)),
        "diverged_count": int(np.sum(base_diverged)),
        "size_bytes": int(size_bytes),
    }


def _export_worker(kwargs: dict[str, Any]) -> dict[str, Any]:
    worker_id = int(kwargs["worker_id"])
    threads = max(1, int(kwargs["worker_threads"]))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.set_float32_matmul_precision("high")
    dev_str = str(kwargs["device"]).strip().lower()
    if dev_str.startswith("tpu"):
        import torch_tpu  # noqa: F401
        dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
        if dynamo_cfg is not None:
            if hasattr(dynamo_cfg, "cache_size_limit") and int(dynamo_cfg.cache_size_limit) < 64:
                dynamo_cfg.cache_size_limit = 64
            if hasattr(dynamo_cfg, "accumulated_cache_size_limit") and int(dynamo_cfg.accumulated_cache_size_limit) < 128:
                dynamo_cfg.accumulated_cache_size_limit = 128
    dev = torch.device(dev_str)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    game = npl.doudizhu
    vocab_spec = build_doudizhu_action_vocab(game)
    assert vocab_spec is not None
    step_cfg = _PackedCpuCfg(vocab_spec, int(game.NUM_TOKENS))
    pack_ch = supports_bitpacked_channels(game)
    T_max = int(game.MAX_GAME_HORIZON)
    P = int(game.NUM_PLAYERS)
    A = int(game.MAX_AVAILABLE_ACTIONS)
    L_obs = int(game.MAX_OBSERVATION_TOKENS)

    out_dir = Path(kwargs["out_dir"])
    target_samples = int(kwargs["target_samples"])
    shard_size = max(1, int(kwargs["shard_size"]))
    eff_batch = max(1, int(kwargs["batch_size"]))
    deadline_epoch = kwargs.get("deadline_epoch")
    worker_t0 = time.perf_counter()
    stopped_by_time_limit = False

    def _time_limit_reached() -> bool:
        nonlocal stopped_by_time_limit
        if deadline_epoch is not None and time.time() >= float(deadline_epoch):
            stopped_by_time_limit = True
            return True
        return False

    pol = MarvelCheckpointPolicy(
        name = "teacher_base",
        checkpoint = kwargs["policy_checkpoint"],
        device = dev,
        action_temp = float(kwargs["play_temperature"]),
        amp_dtype = "none",
        use_compile = (dev.type == "tpu"),
        tpu_matmul_precision = "high",
    )
    searcher = SingleProcessKagamiSearcher(
        game = game,
        policy_checkpoint = kwargs["policy_checkpoint"],
        belief_checkpoint = kwargs["belief_checkpoint"],
        device = dev,
        routine = kwargs["routine"],
        search_budget = int(kwargs["midgame_budget"]),
        search_beta = float(kwargs["midgame_beta"]),
        belief_temp = 1.0,
        search_temp = 1.0,
        action_temp = 0.0,
        seed = int(kwargs["seed"]),
        win_reward_weight = 0.5,
        max_actions = int(kwargs["max_actions"]),
        top_p = 0.98,
        lookahead_depth = int(kwargs["lookahead_depth"]),
        greedy_q = bool(kwargs.get("greedy_q", False)),
        endgame_cards_thresh = int(kwargs["endgame_cards_thresh"]),
        endgame_min_player_cards = int(kwargs["endgame_min_player_cards"]),
        endgame_aggregation = "kl_anchored",
        endgame_max_nodes = int(kwargs["endgame_max_nodes"]),
        endgame_threads = int(kwargs["endgame_threads"]),
        endgame_budget = int(kwargs["endgame_budget"]),
        endgame_beta = float(kwargs["endgame_beta"]),
        endgame_use_critic_fallback = not bool(kwargs.get("no_endgame_critic_fallback", False)),
        hybrid_midgame_routine = str(kwargs.get("hybrid_midgame_routine", "critic-lookahead")),
        yomi_batch_max_particles = int(kwargs["yomi_batch_max_particles"]),
        search_amp_dtype = None,
        force_one_move_win = bool(kwargs.get("force_one_move_win", False)),
        landlord_search_beta = kwargs.get("landlord_search_beta"),
        landlord_endgame_cards_thresh = kwargs.get("landlord_endgame_cards_thresh"),
        landlord_endgame_beta = kwargs.get("landlord_endgame_beta"),
    )

    pol.prepare(batch_size = eff_batch, game = game)
    envs = game.EnvBatch(eff_batch)
    rng = np.random.default_rng(int(kwargs["seed"]) + 777)

    # Per-env rolling history of obs_tokens [eff_batch, T_max, P, L_obs] uint8
    hist_obs_tokens = np.zeros((eff_batch, T_max, P, L_obs), dtype = np.uint8)
    hist_step = np.zeros(eff_batch, dtype = np.int32)

    samples_buf: list[dict[str, Any]] = []
    shards_meta: list[dict[str, Any]] = []
    total_exported = 0
    total_games = 0
    total_moves = 0
    shard_idx = 0
    chunk_idx = 0

    try:
        while total_exported < target_samples and not _time_limit_reached():
            chunk_seed = int(kwargs["seed"]) + chunk_idx * 100003
            chunk_idx += 1
            sb = envs.reset(chunk_seed)
            parsed = EnvStepBatch.from_env_step(sb, step_cfg)
            history_strs = envs.advance_history_strs([""] * eff_batch)
            pending_actions = [""] * eff_batch
            pol.reset_envs(np.ones(eff_batch, dtype = bool))
            hist_step.fill(0)
            completed = np.zeros(eff_batch, dtype = bool)

            while not bool(completed.all()) and total_exported < target_samples and not _time_limit_reached():
                pids = parsed["player_ids"].numpy()
                weights = parsed["avail_weights"].numpy()
                toks = parsed["avail_tokens"].numpy()
                aids = parsed["avail_action_ids"].numpy()
                obs_tok_step = parsed["obs_tokens"].numpy().astype(np.uint8, copy = False)
                obs_ch_step = parsed["obs_channels"]
                is_com = np.asarray(sb.available_actions.is_commit, dtype = bool)

                # Record current obs_tokens into rolling prefix buffer BEFORE stepping
                for i in range(eff_batch):
                    if not completed[i]:
                        t_i = int(hist_step[i])
                        if t_i < T_max:
                            hist_obs_tokens[i, t_i] = obs_tok_step[i]
                            hist_step[i] = t_i + 1

                chosen = pol.act_step(parsed_step = parsed, rng = rng)
                t1_probs = pol.last_top1_probs if pol.last_top1_probs is not None else np.zeros(eff_batch)
                t1_margins = pol.last_top1_margin if pol.last_top1_margin is not None else np.ones(eff_batch)
                base_probs_batch = pol.last_probs
                low_ent_prob = float(kwargs.get("low_entropy_keep_prob", 0.0) or 0.0)
                shard_prefix = str(kwargs.get("shard_prefix", "shard"))
                packed_ch_all: np.ndarray | None = None

                need_idx: list[int] = []
                need_kind: list[str] = []
                routine_idx: list[int] = []
                for i in range(eff_batch):
                    if completed[i] or int(pids[i]) < 0:
                        continue
                    total_moves += 1
                    legal = np.flatnonzero(weights[i] > 0)
                    if legal.size < 2:
                        continue
                    if legal.size < 3:
                        if low_ent_prob > 0.0 and float(rng.random()) < low_ent_prob:
                            routine_idx.append(i)
                        continue
                    rem_l, rem_p1, rem_p2 = count_remaining_cards_from_history_or_infoset(history_strs[i])
                    tot_rem = rem_l + rem_p1 + rem_p2
                    min_rem = min(rem_l, rem_p1, rem_p2)
                    kind, _reason = decide_search_trigger(
                        routine = str(kwargs["routine"]),
                        player_id = int(pids[i]),
                        tot_rem = tot_rem,
                        min_rem = min_rem,
                        top1_prob = float(t1_probs[i]),
                        top1_margin = float(t1_margins[i]),
                        trigger_top1_thresh = float(kwargs["midgame_top1_thresh"]),
                        trigger_margin_thresh = float(kwargs.get("trigger_margin_thresh", 1.0)),
                        endgame_cards_thresh = int(kwargs["endgame_cards_thresh"]),
                        landlord_endgame_cards_thresh = kwargs.get("landlord_endgame_cards_thresh"),
                        endgame_min_player_cards = int(kwargs["endgame_min_player_cards"]),
                        endgame_trigger_top1_thresh = float(kwargs["endgame_top1_thresh"]),
                    )
                    if kind is not None:
                        need_idx.append(i)
                        need_kind.append(kind)
                    elif low_ent_prob > 0.0 and float(rng.random()) < low_ent_prob:
                        routine_idx.append(i)

                if routine_idx and base_probs_batch is not None:
                    packed_ch_all = (
                        pack_obs_channels_bits(obs_ch_step).numpy()
                        if pack_ch
                        else obs_ch_step.numpy().astype(np.uint8, copy = False)
                    )
                    for env_i in routine_idx:
                        if total_exported >= target_samples:
                            break
                        bp = np.where(weights[env_i] > 0, np.maximum(base_probs_batch[env_i], 0.0), 0.0).astype(np.float32)
                        bsum = float(bp.sum())
                        if bsum <= 1e-9 or not np.isfinite(bsum):
                            continue
                        bp /= bsum
                        t_len = int(hist_step[env_i])
                        samples_buf.append({
                            "num_steps": t_len,
                            "obs_tokens": hist_obs_tokens[env_i, :t_len].copy(),
                            "obs_channels_last": packed_ch_all[env_i].copy(),
                            "avail_action_ids": aids[env_i].astype(np.int16, copy = True),
                            "avail_weights": weights[env_i].astype(np.float32, copy = True),
                            "teacher_probs": bp,
                            "teacher_qvalues": np.zeros((A,), dtype = np.float32),
                            "q_valid_mask": np.zeros((A,), dtype = np.bool_),
                            "player_id": int(pids[env_i]),
                            "stage_id": 3,
                            "base_diverged": False,
                            "endgame_solved_frac": -1.0,
                        })
                        total_exported += 1
                        if len(samples_buf) >= shard_size:
                            sh_meta = _flush_shard(
                                samples = samples_buf,
                                out_dir = out_dir,
                                worker_id = worker_id,
                                shard_idx = shard_idx,
                                game = game,
                                shard_prefix = shard_prefix,
                            )
                            shards_meta.append(sh_meta)
                            w_elapsed = max(time.perf_counter() - worker_t0, 1e-6)
                            print(
                                f"[Export w{worker_id:02d} ({kwargs['device']}) shard={shard_idx:04d}] "
                                f"samples={total_exported}/{target_samples} ({total_exported / w_elapsed:.2f} dec/s, "
                                f"{w_elapsed / 60.0:.1f}m) | mid={sh_meta['midgame']} eg={sh_meta['endgame']} "
                                f"bdiv={sh_meta['bomb_divergence']} rout={sh_meta['routine']} "
                                f"div={sh_meta['diverged_count']}/{sh_meta['num_samples']}",
                                flush = True,
                            )
                            samples_buf.clear()
                            shard_idx += 1

                if need_idx:
                    if _time_limit_reached():
                        break
                    infs = [str(x) for x in game.infoset_str_from_history_strs([history_strs[i] for i in need_idx])]
                    pends = [pending_actions[i] for i in need_idx]
                    out_infos = searcher.choose_actions_batch(
                        infoset_strs = infs,
                        pending_actions = pends,
                        search_kinds = need_kind,
                    )
                    if packed_ch_all is None:
                        packed_ch_all = (
                            pack_obs_channels_bits(obs_ch_step).numpy()
                            if pack_ch
                            else obs_ch_step.numpy().astype(np.uint8, copy = False)
                        )
                    for env_i, info in zip(need_idx, out_infos, strict = False):
                        if total_exported >= target_samples:
                            break
                        legal = np.flatnonzero(weights[env_i] > 0)
                        if len(info.action_strs) != int(legal.size) or not info.action_probs:
                            continue

                        t_probs = np.zeros((A,), dtype = np.float32)
                        t_qvals = np.zeros((A,), dtype = np.float32)
                        q_mask = np.zeros((A,), dtype = np.bool_)
                        for slot_pos, a_str in enumerate(info.action_strs):
                            slot_idx = int(legal[slot_pos])
                            t_probs[slot_idx] = float(info.action_probs.get(a_str, 0.0))
                            if a_str in info.action_values and np.isfinite(info.action_values[a_str]):
                                t_qvals[slot_idx] = float(info.action_values[a_str])
                                q_mask[slot_idx] = True
                        p_sum = float(t_probs.sum())
                        if p_sum <= 1e-9 or not np.isfinite(p_sum):
                            continue
                        t_probs /= p_sum

                        # Identify base greedy action string for divergence / bomb-divergence tagging
                        base_slot_pos = int(np.nonzero(legal == chosen[env_i])[0][0]) if bool(np.any(legal == chosen[env_i])) else 0
                        base_act_str = info.action_strs[base_slot_pos]
                        search_act_str = info.action_str
                        diverged = (search_act_str != base_act_str)
                        bomb_div = diverged and (_is_bomb_action_str(base_act_str) or _is_bomb_action_str(search_act_str))
                        if bomb_div:
                            stage_id = 2
                        elif info.search_kind == "endgame":
                            stage_id = 1
                        else:
                            stage_id = 0

                        t_len = int(hist_step[env_i])
                        samples_buf.append({
                            "num_steps": t_len,
                            "obs_tokens": hist_obs_tokens[env_i, :t_len].copy(),
                            "obs_channels_last": packed_ch_all[env_i].copy(),
                            "avail_action_ids": aids[env_i].astype(np.int16, copy = True),
                            "avail_weights": weights[env_i].astype(np.float32, copy = True),
                            "teacher_probs": t_probs,
                            "teacher_qvalues": t_qvals,
                            "q_valid_mask": q_mask,
                            "player_id": int(pids[env_i]),
                            "stage_id": stage_id,
                            "base_diverged": diverged,
                            "endgame_solved_frac": float(info.endgame_solved_frac) if info.endgame_solved_frac is not None else -1.0,
                        })
                        total_exported += 1
                        if len(samples_buf) >= shard_size:
                            sh_meta = _flush_shard(
                                samples = samples_buf,
                                out_dir = out_dir,
                                worker_id = worker_id,
                                shard_idx = shard_idx,
                                game = game,
                                shard_prefix = shard_prefix,
                            )
                            shards_meta.append(sh_meta)
                            w_elapsed = max(time.perf_counter() - worker_t0, 1e-6)
                            print(
                                f"[Export w{worker_id:02d} ({kwargs['device']}) shard={shard_idx:04d}] "
                                f"samples={total_exported}/{target_samples} ({total_exported / w_elapsed:.2f} dec/s, "
                                f"{w_elapsed / 60.0:.1f}m) | mid={sh_meta['midgame']} eg={sh_meta['endgame']} "
                                f"bdiv={sh_meta['bomb_divergence']} rout={sh_meta['routine']} "
                                f"div={sh_meta['diverged_count']}/{sh_meta['num_samples']}",
                                flush = True,
                            )
                            samples_buf.clear()
                            shard_idx += 1

                for i in range(eff_batch):
                    if int(pids[i]) < 0:
                        chosen[i] = 0

                nc_idx = [
                    i for i in range(eff_batch)
                    if not completed[i] and int(pids[i]) >= 0 and not bool(is_com[i, chosen[i]])
                ]
                for i in range(eff_batch):
                    if completed[i] or int(pids[i]) < 0 or bool(is_com[i, chosen[i]]):
                        pending_actions[i] = ""
                if nc_idx:
                    nc_infs = list(game.infoset_str_from_history_strs([history_strs[i] for i in nc_idx]))
                    for pos, env_i in enumerate(nc_idx):
                        legal = np.flatnonzero(weights[env_i] > 0)
                        dec = game.parse_infoset_str(str(nc_infs[pos]), pending_actions[env_i])
                        a_strs = [str(s).strip() for s in dec.last_available_action_strs]
                        w_i = np.asarray(dec.last_available_actions.weights, dtype = np.float64)
                        valid_a = [a_strs[int(k)] for k in np.flatnonzero(w_i > 0.0)]
                        slot_pos = int(np.nonzero(legal == chosen[env_i])[0][0])
                        pending_actions[env_i] = valid_a[slot_pos]

                sb = envs.step(game.actions_from_np(toks[np.arange(eff_batch), chosen]))
                parsed = EnvStepBatch.from_env_step(sb, step_cfg)
                nh = envs.advance_history_strs(history_strs)
                term = np.asarray(sb.is_terminal, dtype = bool)
                for i in range(eff_batch):
                    if term[i]:
                        if not completed[i]:
                            completed[i] = True
                            total_games += 1
                        nh[i] = ""
                        pending_actions[i] = ""
                        hist_step[i] = 0
                history_strs = nh
                if bool(term.any()):
                    pol.reset_envs(term)
    finally:
        if samples_buf:
            sh_meta = _flush_shard(
                samples = samples_buf,
                out_dir = out_dir,
                worker_id = worker_id,
                shard_idx = shard_idx,
                game = game,
                shard_prefix = str(kwargs.get("shard_prefix", "shard")),
            )
            shards_meta.append(sh_meta)
            samples_buf.clear()
        if stopped_by_time_limit:
            w_elapsed = max(time.perf_counter() - worker_t0, 1e-6)
            print(
                f"[Export w{worker_id:02d}] Time limit reached -> flushed {total_exported} samples "
                f"across {len(shards_meta)} shard(s) in {w_elapsed / 60.0:.2f}m.",
                flush = True,
            )
        pol.close()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "worker_id": worker_id,
        "device": kwargs["device"],
        "exported_samples": total_exported,
        "games_completed": total_games,
        "total_moves": total_moves,
        "stopped_by_time_limit": bool(stopped_by_time_limit),
        "shards": shards_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description = "Export high-entropy search teacher dataset across 4x4090.")
    parser.add_argument("--policy-checkpoint", type = Path, required = True)
    parser.add_argument("--belief-checkpoint", type = Path, required = True)
    parser.add_argument("--out-dir", type = Path, required = True)
    parser.add_argument("--target-samples", type = int, default = 3000)
    parser.add_argument("--shard-size", type = int, default = 1000)
    parser.add_argument("--devices", type = str, default = "cuda:0,cuda:1,cuda:2,cuda:3")
    parser.add_argument("--num-workers", type = int, default = 8)
    parser.add_argument("--worker-threads", type = int, default = 4)
    parser.add_argument("--endgame-threads", type = int, default = 7)
    parser.add_argument("--batch-size", type = int, default = 64)
    parser.add_argument("--routine", type = str, default = "hybrid", choices = ["hybrid", "endgame-exact", "critic-lookahead", "rollout-crn"])
    parser.add_argument("--hybrid-midgame-routine", type = str, default = "critic-lookahead", choices = ["critic-lookahead", "rollout-crn"])
    parser.add_argument("--greedy-q", action = "store_true")
    parser.add_argument("--no-endgame-critic-fallback", action = "store_true")
    parser.add_argument("--force-one-move-win", action = "store_true")
    parser.add_argument("--trigger-margin-thresh", type = float, default = 1.0)
    parser.add_argument("--landlord-search-beta", type = float, default = None)
    parser.add_argument("--landlord-endgame-cards-thresh", type = int, default = None)
    parser.add_argument("--landlord-endgame-beta", type = float, default = None)
    parser.add_argument("--low-entropy-keep-prob", type = float, default = 0.0, help = "Fraction of non-search legal steps to record as stage_id=3 routine anti-forgetting anchors.")
    parser.add_argument("--shard-prefix", type = str, default = "shard", help = "Filename prefix for shards (useful for parallel multi-VM exports).")
    parser.add_argument("--midgame-budget", type = int, default = 16)
    parser.add_argument("--midgame-beta", type = float, default = 1.0)
    parser.add_argument("--midgame-top1-thresh", type = float, default = 0.90)
    parser.add_argument("--endgame-top1-thresh", type = float, default = 0.90)
    parser.add_argument("--endgame-cards-thresh", type = int, default = 20)
    parser.add_argument("--endgame-min-player-cards", type = int, default = 6)
    parser.add_argument("--endgame-budget", type = int, default = 64)
    parser.add_argument("--endgame-beta", type = float, default = 4.0)
    parser.add_argument("--endgame-max-nodes", type = int, default = 150000)
    parser.add_argument("--max-actions", type = int, default = 6)
    parser.add_argument("--lookahead-depth", type = int, default = 1)
    parser.add_argument("--yomi-batch-max-particles", type = int, default = 2048)
    parser.add_argument("--play-temperature", type = float, default = 0.0)
    parser.add_argument("--max-minutes", type = float, default = 0.0, help = "Wall-clock soft limit in minutes (<= 0 disables). Flushes pending shard and writes manifest.json cleanly on expiry.")
    parser.add_argument("--seed", type = int, default = 20261205)
    args = parser.parse_args()

    t0 = time.perf_counter()
    deadline_epoch = (time.time() + float(args.max_minutes) * 60.0) if float(args.max_minutes) > 0.0 else None

    args.out_dir.mkdir(parents = True, exist_ok = True)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    n_workers = max(1, int(args.num_workers))
    base_per_worker = args.target_samples // n_workers
    rem = args.target_samples % n_workers

    worker_jobs: list[dict[str, Any]] = []
    for w in range(n_workers):
        w_target = base_per_worker + (1 if w < rem else 0)
        if w_target <= 0:
            continue
        worker_jobs.append({
            "worker_id": w,
            "device": devices[w % len(devices)],
            "policy_checkpoint": str(args.policy_checkpoint),
            "belief_checkpoint": str(args.belief_checkpoint),
            "out_dir": str(args.out_dir),
            "target_samples": w_target,
            "shard_size": int(args.shard_size),
            "batch_size": int(args.batch_size),
            "worker_threads": int(args.worker_threads),
            "endgame_threads": int(args.endgame_threads),
            "routine": args.routine,
            "hybrid_midgame_routine": args.hybrid_midgame_routine,
            "greedy_q": bool(args.greedy_q),
            "no_endgame_critic_fallback": bool(args.no_endgame_critic_fallback),
            "force_one_move_win": bool(args.force_one_move_win),
            "trigger_margin_thresh": float(args.trigger_margin_thresh),
            "landlord_search_beta": args.landlord_search_beta,
            "landlord_endgame_cards_thresh": args.landlord_endgame_cards_thresh,
            "landlord_endgame_beta": args.landlord_endgame_beta,
            "low_entropy_keep_prob": float(args.low_entropy_keep_prob),
            "shard_prefix": str(args.shard_prefix),
            "midgame_budget": int(args.midgame_budget),
            "midgame_beta": float(args.midgame_beta),
            "midgame_top1_thresh": float(args.midgame_top1_thresh),
            "endgame_top1_thresh": float(args.endgame_top1_thresh),
            "endgame_cards_thresh": int(args.endgame_cards_thresh),
            "endgame_min_player_cards": int(args.endgame_min_player_cards),
            "endgame_budget": int(args.endgame_budget),
            "endgame_beta": float(args.endgame_beta),
            "endgame_max_nodes": int(args.endgame_max_nodes),
            "max_actions": int(args.max_actions),
            "lookahead_depth": int(args.lookahead_depth),
            "yomi_batch_max_particles": int(args.yomi_batch_max_particles),
            "play_temperature": float(args.play_temperature),
            "deadline_epoch": deadline_epoch,
            "seed": int(args.seed) + w * 999983,
        })

    if len(worker_jobs) == 1:
        worker_results = [_export_worker(worker_jobs[0])]
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers = len(worker_jobs), mp_context = ctx) as pool:
            worker_results = list(pool.map(_export_worker, worker_jobs))
    elapsed = time.perf_counter() - t0

    all_shards = [sh for wr in worker_results for sh in wr["shards"]]
    total_samples = sum(int(sh["num_samples"]) for sh in all_shards)
    total_mid = sum(int(sh["midgame"]) for sh in all_shards)
    total_eg = sum(int(sh["endgame"]) for sh in all_shards)
    total_bdiv = sum(int(sh["bomb_divergence"]) for sh in all_shards)
    total_rout = sum(int(sh.get("routine", 0)) for sh in all_shards)
    total_div = sum(int(sh["diverged_count"]) for sh in all_shards)
    total_bytes = sum(int(sh["size_bytes"]) for sh in all_shards)
    total_games = sum(int(wr["games_completed"]) for wr in worker_results)
    stopped_by_time_limit = any(bool(wr.get("stopped_by_time_limit", False)) for wr in worker_results)

    manifest = {
        "schema_version": 1,
        "routine": args.routine,
        "devices": devices,
        "num_workers": len(worker_jobs),
        "target_samples": int(args.target_samples),
        "max_minutes": float(args.max_minutes),
        "stopped_by_time_limit": stopped_by_time_limit,
        "elapsed_sec": round(elapsed, 3),
        "samples_per_sec": round(total_samples / max(elapsed, 1e-9), 3),
        "projected_300k_hours": round((300_000.0 / max(total_samples / max(elapsed, 1e-9), 1e-9)) / 3600.0, 3) if total_samples > 0 else 0.0,
        "total_samples": total_samples,
        "total_games_completed": total_games,
        "stage_counts": {
            "midgame": total_mid,
            "endgame": total_eg,
            "bomb_divergence": total_bdiv,
            "routine": total_rout,
        },
        "base_diverged_count": total_div,
        "base_diverged_rate": round(total_div / max(total_samples, 1), 4),
        "total_size_mib": round(total_bytes / (1024 * 1024), 3),
        "bytes_per_sample": round(total_bytes / max(total_samples, 1), 1),
        "projected_300k_mib": round((total_bytes / max(total_samples, 1)) * 300_000.0 / (1024 * 1024), 1),
        "shards": all_shards,
        "workers": worker_results,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_tmp = args.out_dir / "manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent = 2) + "\n", encoding = "utf-8")
    manifest_tmp.replace(manifest_path)
    print(
        f"[ExportDone] samples={total_samples} ({manifest['samples_per_sec']:.2f} dec/s, "
        f"elapsed={elapsed / 60.0:.2f}m, time_limit_hit={stopped_by_time_limit}, "
        f"300k~={manifest['projected_300k_hours']:.2f}h) | mid={total_mid} eg={total_eg} bomb_div={total_bdiv} "
        f"div_rate={manifest['base_diverged_rate']*100:.1f}% | size={manifest['total_size_mib']:.2f} MiB "
        f"({manifest['bytes_per_sample']:.0f} B/sample, 300k~={manifest['projected_300k_mib']:.0f} MiB)",
        flush = True,
    )


if __name__ == "__main__":
    main()
