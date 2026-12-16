#!/usr/bin/env python3
"""High-throughput 4x4090 DDP offline search-teacher distillation trainer.

Trains MARVEL Agent (Policy KL) + CentralCritic (acting-player Q-Value Huber)
from compact `.pt` shards produced by `scripts/export_search_teacher_dataset.py`.

Key performance & quality design:
  - `torchrun --nproc_per_node=4` + `DistributedSampler` + multi-worker `DataLoader`
    (`pin_memory=True`, `persistent_workers=True`)
  - Dynamic sequence padding per mini-batch (aligned to 8/16) -> zero wasted full-horizon padding
  - Exact single-step (T=1) state/mixer/action scoring at `t = num_steps - 1` after causal decoder
    -> mathematically identical to full-T forward at step `t` with ~50x less head FLOPs & VRAM
  - Stage weighting (`endgame_weight`, `bomb_div_weight`) to amplify high-leverage endgame signals
  - Standard MARVEL checkpoint schema output (`agent_state_dict`, `agent_resume_state_dict`,
    `critic_state_dict`, `train_config`, `iteration`) ready for `marvel.train --resume-from` or arena eval
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from marvel.config import ModelConfig, OptimizerConfig, TrainConfig
from marvel.device import autocast_context, is_tpu_device, parse_amp_dtype, tpu_eager_mode_context
from marvel.model import Agent, CentralCritic
from marvel.model.action_vocab import build_doudizhu_action_vocab
from marvel.model.checkpointable import save_checkpoint_payload_file
from marvel.optim.common import apply_learning_rate
from marvel.policy_controls import DouDiZhuActionAnalyzer
from marvel.runtime.checkpoints import CheckpointManager, CheckpointState, build_checkpoint_payload_from_state
from marvel.runtime.distributed import DistributedRuntime
from marvel.training.losses import _huber_loss_elementwise
from marvel.utils import set_global_seed, unwrap_distributed_module


class SearchTeacherShardDataset(Dataset):
    """In-memory ragged-prefix dataset loaded from search-teacher `.pt` shards."""

    def __init__(self, shard_dir: Path) -> None:
        shard_paths = sorted(shard_dir.glob("shard*.pt"))
        if not shard_paths:
            raise FileNotFoundError(f"No shard*.pt files found in {shard_dir}")

        self.shards: list[dict[str, torch.Tensor]] = []
        self.cum_counts: list[int] = [0]
        for sp in shard_paths:
            data = torch.load(str(sp), map_location = "cpu", weights_only = False)
            n = int(data["num_samples"])
            if n <= 0:
                continue
            self.shards.append(data)
            self.cum_counts.append(self.cum_counts[-1] + n)
        self.total = self.cum_counts[-1]
        if self.total <= 0:
            raise ValueError(f"Loaded 0 samples from {shard_dir}")

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Binary search shard
        lo, hi = 0, len(self.shards) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if idx < self.cum_counts[mid + 1]:
                hi = mid
            else:
                lo = mid + 1
        local_idx = idx - self.cum_counts[lo]
        sh = self.shards[lo]
        st = int(sh["obs_offsets"][local_idx].item())
        en = int(sh["obs_offsets"][local_idx + 1].item())
        return {
            "num_steps": sh["num_steps"][local_idx],
            "obs_tokens": sh["obs_tokens_flat"][st:en],  # [L, P, L_obs] uint8
            "obs_channels_last": sh["obs_channels_last"][local_idx],  # [P, C_packed] uint8
            "avail_action_ids": sh["avail_action_ids"][local_idx],  # [A] int16
            "avail_weights": sh["avail_weights"][local_idx],  # [A] float32
            "teacher_probs": sh["teacher_probs"][local_idx],  # [A] float32
            "teacher_qvalues": sh["teacher_qvalues"][local_idx],  # [A] float32
            "q_valid_mask": sh["q_valid_mask"][local_idx],  # [A] bool
            "player_id": sh["player_id"][local_idx],  # scalar int8
            "stage_id": sh["stage_id"][local_idx],  # scalar int8
        }


def make_collate_fn(*, align: int = 8, pad_token: int = 0, static_seq_len: int = 0):
    def _collate(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        B = len(items)
        lengths = torch.stack([it["num_steps"] for it in items]).to(dtype = torch.long)
        max_l = int(lengths.max().item())
        if int(static_seq_len) > 0:
            T_pad = max(int(static_seq_len), max_l)
        else:
            a = max(1, int(align))
            T_pad = max(a, ((max_l + a - 1) // a) * a)
        sample_obs = items[0]["obs_tokens"]
        P, L_obs = int(sample_obs.shape[1]), int(sample_obs.shape[2])
        obs_tokens = torch.full((B, T_pad, P, L_obs), fill_value = int(pad_token), dtype = torch.uint8)
        for i, it in enumerate(items):
            l_i = int(lengths[i].item())
            obs_tokens[i, :l_i] = it["obs_tokens"]
        return {
            "num_steps": lengths,
            "obs_tokens": obs_tokens,
            "obs_channels_last": torch.stack([it["obs_channels_last"] for it in items]),
            "avail_action_ids": torch.stack([it["avail_action_ids"] for it in items]),
            "avail_weights": torch.stack([it["avail_weights"] for it in items]),
            "teacher_probs": torch.stack([it["teacher_probs"] for it in items]),
            "teacher_qvalues": torch.stack([it["teacher_qvalues"] for it in items]),
            "q_valid_mask": torch.stack([it["q_valid_mask"] for it in items]),
            "player_id": torch.stack([it["player_id"] for it in items]).to(dtype = torch.long),
            "stage_id": torch.stack([it["stage_id"] for it in items]).to(dtype = torch.long),
        }

    return _collate


class LastStepAgentWrapper(nn.Module):
    """Exact single-step target wrapper around MARVEL Agent for fast offline step distillation."""

    def __init__(self, agent: Agent) -> None:
        super().__init__()
        self.agent = agent

    def forward(
        self,
        num_steps: torch.Tensor,         # [B]
        obs_tokens: torch.Tensor,        # [B, T, P, L_obs]
        obs_channels_last: torch.Tensor, # [B, P, C or C//8]
        player_id: torch.Tensor,         # [B]
        avail_action_ids: torch.Tensor,  # [B, A]
        avail_weights: torch.Tensor,     # [B, A]
    ) -> torch.Tensor:
        m = self.agent
        device = obs_tokens.device
        B, T, P, _ = obs_tokens.shape
        time_mask = m._build_time_mask(num_steps, T, device = device)
        flat_time_mask = time_mask.repeat_interleave(P, dim = 0)
        flat_player_ids = torch.arange(P, device = device).expand(B, P).reshape(-1, 1).expand(-1, T)
        flat_obs_tokens = m._flatten_players(obs_tokens, name = "obs_tokens")

        decoded, _ = m._encode_history(
            flat_obs_tokens,
            flat_player_ids,
            flat_time_mask,
            use_cache = False,
            past_key_values = None,
        )
        decoded_btph = m._unflatten_players(decoded, batch_size = B, name = "decoded")  # [B, T, P, H]
        last_idx = (num_steps - 1).clamp(min = 0, max = T - 1)
        b_idx = torch.arange(B, device = device)
        last_decoded_bph = decoded_btph[b_idx, last_idx].unsqueeze(1)  # [B, 1, P, H]
        last_obs_ch = obs_channels_last.unsqueeze(1)  # [B, 1, P, C_or_C8]

        acting_players = player_id.clamp(min = 0).unsqueeze(1)  # [B, 1]
        player_mask = (player_id >= 0).unsqueeze(1)  # [B, 1]
        player_oh = F.one_hot(acting_players.to(dtype = torch.long), num_classes = P).unsqueeze(-1)
        acting_decoded = (last_decoded_bph * player_oh.to(dtype = last_decoded_bph.dtype)).sum(dim = 2)
        if m._is_packed_obs_channels(last_obs_ch):
            acting_obs_channels = (
                last_obs_ch.to(dtype = torch.int32) * player_oh.to(dtype = torch.int32)
            ).sum(dim = 2).to(dtype = torch.uint8)
        else:
            acting_obs_channels = (
                last_obs_ch.to(dtype = last_decoded_bph.dtype) * player_oh.to(dtype = last_decoded_bph.dtype)
            ).sum(dim = 2)

        player_state = m._encode_state_features(acting_decoded, acting_obs_channels, player_mask)  # [B, 1, D]
        avail_w = avail_weights.unsqueeze(1)  # [B, 1, A]
        avail_mask = (avail_w != 0) & player_mask.unsqueeze(-1)
        vocab_encoded = m._get_action_vocab_encoded()  # [V, D]
        action_ids = avail_action_ids.to(dtype = torch.long).unsqueeze(1)  # [B, 1, A]
        weight = m.logit_head.weight.squeeze(0).to(dtype = player_state.dtype)
        proj_state = player_state * weight
        avail_logits = m._score_actions_vocab_embed(proj_state, vocab_encoded, action_ids)
        if m.logit_head.bias is not None:
            avail_logits = avail_logits + m.logit_head.bias.to(dtype = avail_logits.dtype)

        mask_value = torch.finfo(avail_logits.dtype).min
        avail_logits = avail_logits.masked_fill(~avail_mask, mask_value)
        log_prior = avail_w.clamp(min = 1e-9).log().to(dtype = avail_logits.dtype)
        avail_logits = avail_logits + avail_mask.to(dtype = avail_logits.dtype) * log_prior
        probs = torch.softmax(avail_logits.float(), dim = -1)
        probs = probs * avail_mask.to(dtype = probs.dtype)
        return probs.squeeze(1)  # [B, A]


class LastStepCriticWrapper(nn.Module):
    """Exact single-step target wrapper around MARVEL CentralCritic for fast offline Q-value distillation."""

    def __init__(self, critic: CentralCritic) -> None:
        super().__init__()
        self.critic = critic

    def forward(
        self,
        num_steps: torch.Tensor,         # [B]
        obs_tokens: torch.Tensor,        # [B, T, P, L_obs]
        obs_channels_last: torch.Tensor, # [B, P, C or C//8]
        player_id: torch.Tensor,         # [B]
        avail_action_ids: torch.Tensor,  # [B, A]
        avail_weights: torch.Tensor,     # [B, A]
    ) -> torch.Tensor:
        m = self.critic
        device = obs_tokens.device
        B, T, P, _ = obs_tokens.shape
        time_mask = m._build_time_mask(num_steps, T, device = device)
        flat_time_mask = time_mask.repeat_interleave(P, dim = 0)
        flat_player_ids = torch.arange(P, device = device).expand(B, P).reshape(-1, 1).expand(-1, T)
        flat_obs_tokens = m._flatten_players(obs_tokens, name = "obs_tokens")

        decoded, _ = m._encode_history(
            flat_obs_tokens,
            flat_player_ids,
            flat_time_mask,
            use_cache = False,
            past_key_values = None,
        )
        decoded_btph = m._unflatten_players(decoded, batch_size = B, name = "decoded")  # [B, T, P, H]
        last_idx = (num_steps - 1).clamp(min = 0, max = T - 1)
        b_idx = torch.arange(B, device = device)
        last_decoded_flat = decoded_btph[b_idx, last_idx].reshape(B * P, 1, -1)  # [B*P, 1, H]
        last_obs_ch_flat = obs_channels_last.reshape(B * P, 1, -1)  # [B*P, 1, C_or_C8]
        ones_mask_flat = torch.ones((B * P, 1), dtype = torch.bool, device = device)
        ones_mask_b = torch.ones((B, 1), dtype = torch.bool, device = device)

        fused_flat = m._encode_state_features(last_decoded_flat, last_obs_ch_flat, ones_mask_flat)
        fused = m._unflatten_players(fused_flat, batch_size = B, name = "fused_state")  # [B, 1, P, D]
        mixed_state = m._mix_critic_state(fused, ones_mask_b)  # [B, 1, P, D]

        avail_w = avail_weights.unsqueeze(1)
        avail_mask = avail_w != 0
        vocab_encoded = m._get_action_vocab_encoded()  # [V, D]
        action_ids = avail_action_ids.to(dtype = torch.long).unsqueeze(1)  # [B, 1, A]
        action_feats = F.embedding(action_ids, vocab_encoded)  # [B, 1, A, D]
        weight = m.value_head.weight.squeeze(0).to(dtype = mixed_state.dtype)
        proj_state = mixed_state * weight  # [B, 1, P, D]
        # Select acting player's projected state [B, 1, D] to produce acting-player Q(s, a) [B, A]
        acting_players = player_id.clamp(min = 0)
        p_oh = F.one_hot(acting_players, num_classes = P).to(dtype = proj_state.dtype).view(B, 1, P, 1)
        acting_proj = (proj_state * p_oh).sum(dim = 2)  # [B, 1, D]
        q_act = torch.matmul(action_feats.to(dtype = acting_proj.dtype), acting_proj.unsqueeze(-1)).squeeze(-1)  # [B, 1, A]
        if m.value_head.bias is not None:
            q_act = q_act + m.value_head.bias.to(dtype = q_act.dtype).view(1, 1, 1)
        q_act = q_act.masked_fill(~avail_mask, 0.0)
        return q_act.squeeze(1)  # [B, A]


def _ddp_sync_context(model: nn.Module, *, should_sync: bool):
    if should_sync:
        return nullcontext()
    no_sync = getattr(model, "no_sync", None)
    return no_sync() if callable(no_sync) else nullcontext()


def compute_weighted_search_policy_loss(
    student_probs: torch.Tensor,
    teacher_probs: torch.Tensor,
    avail_weights: torch.Tensor,
    sample_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    avail_mask = avail_weights != 0
    avail_f = avail_mask.to(dtype = student_probs.dtype)
    eps = 1e-9
    p_t = teacher_probs * avail_f
    p_s = student_probs * avail_f
    kl_per = (p_t * ((p_t + eps).log() - (p_s + eps).log()) * avail_f).sum(dim = -1)  # [B]
    w_sum = sample_weights.sum().clamp(min = 1e-9)
    kl_loss = (kl_per * sample_weights).sum() / w_sum

    neg_inf = -1.0
    t_top1 = torch.where(avail_mask, teacher_probs, torch.full_like(teacher_probs, neg_inf)).argmax(dim = -1)
    s_top1 = torch.where(avail_mask, student_probs, torch.full_like(student_probs, neg_inf)).argmax(dim = -1)
    agree = (t_top1 == s_top1).to(dtype = student_probs.dtype).mean()
    return kl_loss, agree


def compute_weighted_search_critic_loss(
    student_q: torch.Tensor,
    teacher_q: torch.Tensor,
    q_valid_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    huber_delta: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask_f = q_valid_mask.to(dtype = student_q.dtype)  # [B, A]
    per_act_huber = _huber_loss_elementwise(student_q, teacher_q, delta = float(huber_delta)) * mask_f
    per_act_ae = (student_q - teacher_q).abs() * mask_f
    row_cnt = mask_f.sum(dim = -1)  # [B]
    has_q = (row_cnt > 0).to(dtype = student_q.dtype)
    row_huber = per_act_huber.sum(dim = -1) / row_cnt.clamp(min = 1.0)
    row_mae = per_act_ae.sum(dim = -1) / row_cnt.clamp(min = 1.0)
    eff_w = sample_weights * has_q
    w_sum = eff_w.sum().clamp(min = 1e-9)
    return (row_huber * eff_w).sum() / w_sum, (row_mae * has_q).sum() / has_q.sum().clamp(min = 1.0)


def build_vocab_commit_cards_lut(game: Any) -> torch.Tensor:
    """Build int32 [V] table giving committed cards played for each action-vocab entry (0 for non-commit/PASS)."""
    vocab_spec = build_doudizhu_action_vocab(game)
    assert vocab_spec is not None
    analyzer = DouDiZhuActionAnalyzer(game)
    toks = vocab_spec.vocab_tokens.detach().cpu().numpy()  # [V, L_act]
    # Infer commit flag per vocab row: PASS, rocket, solo/pair, straight/sisters/trio_chain, trio/quad+NoKicker.
    # For safety, use DouDiZhu token semantics directly: non-commit prefixes have kicker-count != NoKicker or missing end.
    c = toks[:, 1]
    t3 = toks[:, 3]
    is_commit = (
        (c == analyzer.c_solo)
        | (c == analyzer.c_pair)
        | (c == analyzer.c_rocket)
        | (c == analyzer.c_straight)
        | (c == analyzer.c_sisters)
        | (c == analyzer.c_trio_chain)
        | (((c == analyzer.c_trio) | (c == analyzer.c_quad)) & (t3 == analyzer.t_no_kicker))
    )
    cards = analyzer.commit_cards_played(toks, is_commit)
    return torch.from_numpy(cards.astype("int32"))


def apply_one_move_win_correction(
    teacher_probs: torch.Tensor,      # [B, A]
    avail_action_ids: torch.Tensor,   # [B, A]
    avail_weights: torch.Tensor,      # [B, A]
    obs_channels_last: torch.Tensor,  # [B, P, C or C//8]
    player_id: torch.Tensor,          # [B]
    vocab_commit_cards: torch.Tensor, # [V] int32 on CPU
) -> torch.Tensor:
    """Override teacher_probs on rows where a legal 1-ply commit move empties the acting player's hand."""
    obs_np = obs_channels_last.detach().cpu().numpy()
    pids_np = player_id.detach().cpu().numpy()
    self_cnt = torch.from_numpy(DouDiZhuActionAnalyzer.self_hand_card_counts(obs_np, pids_np)).to(
        device = teacher_probs.device, dtype = torch.long
    )
    aids = avail_action_ids.to(dtype = torch.long).clamp(min = 0, max = vocab_commit_cards.shape[0] - 1)
    lut_dev = vocab_commit_cards.to(device = teacher_probs.device, dtype = torch.long)
    commit_cards = lut_dev[aids]
    win_mask = (avail_weights > 0) & (commit_cards > 0) & (commit_cards == self_cnt.unsqueeze(1))
    has_win = win_mask.any(dim = -1)
    if not bool(has_win.any().item()):
        return teacher_probs
    win_f = win_mask.to(dtype = teacher_probs.dtype)
    win_unif = win_f / win_f.sum(dim = -1, keepdim = True).clamp(min = 1.0)
    return torch.where(has_win.unsqueeze(-1), win_unif, teacher_probs)


def main() -> None:
    parser = argparse.ArgumentParser(description = "Offline search-teacher distillation trainer (CUDA DDP / TPU / CPU).")
    parser.add_argument("--dataset-dir", type = Path, required = True)
    parser.add_argument("--init-checkpoint", type = Path, required = True)
    parser.add_argument("--out-dir", type = Path, required = True)
    parser.add_argument("--device", type = str, default = "auto", help = "'auto', 'cuda', 'tpu', or 'cpu'")
    parser.add_argument("--epochs", type = int, default = 4)
    parser.add_argument("--batch-size", type = int, default = 256, help = "Per-rank micro-batch size")
    parser.add_argument("--grad-accum-steps", type = int, default = 1)
    parser.add_argument("--static-seq-len", type = int, default = 0, help = "Static padded sequence length (0=dynamic; defaults to 128 on TPU)")
    parser.add_argument("--lr", type = float, default = 2e-4)
    parser.add_argument("--min-lr", type = float, default = 2e-5)
    parser.add_argument("--critic-loss-weight", type = float, default = 1.0)
    parser.add_argument("--anchor-kl-coef", type = float, default = 0.0, help = "KL(pi_init || pi_student) anchor coefficient to prevent routine-step forgetting")
    parser.add_argument("--correct-one-move-win", action = "store_true", help = "Override teacher_probs on legal 1-ply winning states")
    parser.add_argument("--huber-delta", type = float, default = 10.0)
    parser.add_argument("--endgame-weight", type = float, default = 2.0)
    parser.add_argument("--bomb-div-weight", type = float, default = 3.0)
    parser.add_argument("--routine-weight", type = float, default = 1.0)
    parser.add_argument("--amp-dtype", type = str, default = "none")
    parser.add_argument("--muon-cast-dtype", type = str, default = "fp32")
    parser.add_argument("--use-compile", action = "store_true")
    parser.add_argument("--num-workers", type = int, default = 4)
    parser.add_argument("--seed", type = int, default = 20261205)
    parser.add_argument("--save-checkpoint", action = "store_true")
    parser.add_argument("--out-json", type = Path, default = None)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True

    req_dev = str(args.device or "auto").strip().lower()
    if req_dev == "auto":
        req_dev = "cuda" if torch.cuda.is_available() else "cpu"
    if req_dev.startswith("tpu"):
        import torch_tpu  # noqa: F401
    dist_rt = DistributedRuntime.from_env(req_dev)
    device = dist_rt.device
    on_tpu = is_tpu_device(device)
    set_global_seed(args.seed, offset = dist_rt.rank)

    # Load base checkpoint config & weights
    payload = torch.load(str(args.init_checkpoint), map_location = "cpu", weights_only = False)
    cfg = Agent.resolve_checkpoint_config(payload, cfg = None)
    cfg.device = str(device)
    cfg.action_encoder_mode = "vocab"
    cfg.use_sparse_encoding = False
    cfg.optimizer.muon_cast_dtype = args.muon_cast_dtype
    cfg.optimizer.fused_adamw = (device.type == "cuda")

    agent_base = Agent(cfg, enable_value_head = False).to(device)
    agent_base.load_checkpoint_payload(
        payload,
        checkpoint_state_key = "agent_state_dict",
        eval_mode = False,
        freeze_parameters = False,
    )
    anchor_wrap: nn.Module | None = None
    if float(args.anchor_kl_coef) > 0.0:
        anchor_agent = Agent(cfg, enable_value_head = False).to(device)
        anchor_agent.load_checkpoint_payload(
            payload,
            checkpoint_state_key = "agent_state_dict",
            eval_mode = True,
            freeze_parameters = True,
        )
        anchor_wrap = LastStepAgentWrapper(anchor_agent).to(device).eval()

    critic_base = CentralCritic(cfg, output_mode = "qvalue").to(device)
    if float(args.critic_loss_weight) > 0.0 and "critic_state_dict" in payload:
        critic_base.load_checkpoint_payload(
            payload,
            checkpoint_state_key = "critic_state_dict",
            eval_mode = False,
            freeze_parameters = False,
        )
    payload = None

    agent_opt = agent_base.configure_optimizer(lr = args.lr, optimizer = cfg.optimizer)
    critic_opt = critic_base.configure_optimizer(lr = args.lr, optimizer = cfg.optimizer)

    agent_wrap: nn.Module = LastStepAgentWrapper(agent_base).to(device)
    critic_wrap: nn.Module = LastStepCriticWrapper(critic_base).to(device)
    if args.use_compile and device.type == "cuda":
        agent_wrap = torch.compile(agent_wrap, backend = "inductor", dynamic = True)
        critic_wrap = torch.compile(critic_wrap, backend = "inductor", dynamic = True)
        if anchor_wrap is not None:
            anchor_wrap = torch.compile(anchor_wrap, backend = "inductor", dynamic = True)
    elif args.use_compile and on_tpu:
        agent_wrap = torch.compile(agent_wrap, backend = "tpu", dynamic = False)
        critic_wrap = torch.compile(critic_wrap, backend = "tpu", dynamic = False)
        if anchor_wrap is not None:
            anchor_wrap = torch.compile(anchor_wrap, backend = "tpu", dynamic = False)
    agent_model = dist_rt.wrap_model(agent_wrap, gradient_as_bucket_view = True, broadcast_buffers = False)
    critic_model = dist_rt.wrap_model(critic_wrap, gradient_as_bucket_view = True, broadcast_buffers = False)

    dataset = SearchTeacherShardDataset(args.dataset_dir)
    sampler = (
        DistributedSampler(dataset, num_replicas = dist_rt.world_size, rank = dist_rt.rank, shuffle = True, seed = args.seed)
        if dist_rt.enabled
        else None
    )
    static_len = int(args.static_seq_len)
    if static_len <= 0 and on_tpu:
        static_len = 128
    align = 16 if args.use_compile else 8
    collate = make_collate_fn(align = align, pad_token = int(cfg.game.PAD_TOKEN), static_seq_len = static_len)
    nw = max(0, int(args.num_workers))
    loader = DataLoader(
        dataset,
        batch_size = int(args.batch_size),
        shuffle = (sampler is None),
        sampler = sampler,
        num_workers = nw,
        pin_memory = (device.type == "cuda"),
        persistent_workers = (nw > 0),
        collate_fn = collate,
        drop_last = (on_tpu and len(dataset) >= int(args.batch_size)),
    )

    grad_accum = max(1, int(args.grad_accum_steps))
    total_opt_steps = max(1, math.ceil(len(loader) / grad_accum) * int(args.epochs))
    global_opt_step = 0
    stage_weight_lut = torch.tensor(
        [1.0, float(args.endgame_weight), float(args.bomb_div_weight), float(args.routine_weight)],
        dtype = torch.float32,
        device = device,
    )
    vocab_commit_cards = build_vocab_commit_cards_lut(cfg.game) if args.correct_one_move_win else None
    amp_dtype = parse_amp_dtype(args.amp_dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    tpu_ctx = tpu_eager_mode_context("defer_and_fuse") if on_tpu else nullcontext()
    epoch_history: list[dict[str, float]] = []
    with tpu_ctx:
        for epoch in range(1, int(args.epochs) + 1):
            if sampler is not None:
                sampler.set_epoch(epoch)
            agent_model.train()
            critic_model.train()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_ep0 = time.perf_counter()

            ep_samples = 0
            ep_kl_sum = 0.0
            ep_agree_sum = 0.0
            ep_qhuber_sum = 0.0
            ep_qmae_sum = 0.0
            n_batches = len(loader)
            agent_opt.zero_grad(set_to_none = True)
            if args.critic_loss_weight > 0.0:
                critic_opt.zero_grad(set_to_none = True)

            for b_idx, batch in enumerate(loader):
                is_last_batch = (b_idx == n_batches - 1)
                accum_pos = b_idx % grad_accum
                should_sync = (accum_pos == grad_accum - 1) or is_last_batch
                window_start = b_idx - accum_pos
                window_len = min(grad_accum, n_batches - window_start)
                inv_accum = 1.0 / float(max(window_len, 1))

                if accum_pos == 0:
                    progress = min(max(float(global_opt_step) / float(max(total_opt_steps - 1, 1)), 0.0), 1.0)
                    lr_now = args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
                    apply_learning_rate(agent_opt, lr_now)
                    apply_learning_rate(critic_opt, lr_now)

                nb = (device.type == "cuda")
                num_steps = batch["num_steps"].to(device, non_blocking = nb)
                obs_tokens = batch["obs_tokens"].to(device, non_blocking = nb)
                obs_ch_last = batch["obs_channels_last"].to(device, non_blocking = nb)
                aids = batch["avail_action_ids"].to(device, non_blocking = nb)
                avail_w = batch["avail_weights"].to(device, non_blocking = nb)
                t_probs_cpu = batch["teacher_probs"]
                if vocab_commit_cards is not None:
                    t_probs_cpu = apply_one_move_win_correction(
                        t_probs_cpu,
                        batch["avail_action_ids"],
                        batch["avail_weights"],
                        batch["obs_channels_last"],
                        batch["player_id"],
                        vocab_commit_cards,
                    )
                t_probs = t_probs_cpu.to(device, non_blocking = nb)
                t_qvals = batch["teacher_qvalues"].to(device, non_blocking = nb)
                q_mask = batch["q_valid_mask"].to(device, non_blocking = nb)
                player_id = batch["player_id"].to(device, non_blocking = nb)
                stage_id = batch["stage_id"].to(device, non_blocking = nb).clamp(min = 0, max = 3)
                sample_w = stage_weight_lut[stage_id]
                bsz = int(num_steps.shape[0])

                with _ddp_sync_context(agent_model, should_sync = should_sync):
                    with autocast_context(device, amp_dtype = amp_dtype):
                        s_probs = agent_model(num_steps, obs_tokens, obs_ch_last, player_id, aids, avail_w).float()
                    kl_loss, agree = compute_weighted_search_policy_loss(s_probs, t_probs, avail_w, sample_w)
                    total_pol_loss = kl_loss
                    if anchor_wrap is not None and float(args.anchor_kl_coef) > 0.0:
                        with torch.no_grad(), autocast_context(device, amp_dtype = amp_dtype):
                            a_probs = anchor_wrap(num_steps, obs_tokens, obs_ch_last, player_id, aids, avail_w).float()
                        anc_kl, _ = compute_weighted_search_policy_loss(
                            s_probs, a_probs, avail_w, torch.ones_like(sample_w)
                        )
                        total_pol_loss = total_pol_loss + float(args.anchor_kl_coef) * anc_kl
                    (total_pol_loss * inv_accum).backward()

                if args.critic_loss_weight > 0.0:
                    with _ddp_sync_context(critic_model, should_sync = should_sync):
                        with autocast_context(device, amp_dtype = amp_dtype):
                            s_q = critic_model(num_steps, obs_tokens, obs_ch_last, player_id, aids, avail_w).float()
                        q_huber, q_mae = compute_weighted_search_critic_loss(
                            s_q,
                            t_qvals,
                            q_mask,
                            sample_w,
                            huber_delta = args.huber_delta,
                        )
                        (q_huber * (float(args.critic_loss_weight) * inv_accum)).backward()
                else:
                    q_huber = torch.zeros((), device = device)
                    q_mae = torch.zeros((), device = device)

                if should_sync:
                    nn.utils.clip_grad_norm_(agent_base.parameters(), cfg.optimizer.grad_max_norm)
                    agent_opt.step()
                    agent_opt.zero_grad(set_to_none = True)
                    if args.critic_loss_weight > 0.0:
                        nn.utils.clip_grad_norm_(critic_base.parameters(), cfg.optimizer.grad_max_norm)
                        critic_opt.step()
                        critic_opt.zero_grad(set_to_none = True)
                    global_opt_step += 1

                ep_samples += bsz
                ep_kl_sum += float(kl_loss.detach().item()) * bsz
                ep_agree_sum += float(agree.detach().item()) * bsz
                ep_qhuber_sum += float(q_huber.detach().item()) * bsz
                ep_qmae_sum += float(q_mae.detach().item()) * bsz

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dist_rt.barrier()
            ep_sec = time.perf_counter() - t_ep0
            tot_samples = float(dist_rt.reduce_sum(ep_samples) or ep_samples)
            kl_avg = float(dist_rt.reduce_sum(ep_kl_sum) or ep_kl_sum) / max(tot_samples, 1.0)
            agree_avg = float(dist_rt.reduce_sum(ep_agree_sum) or ep_agree_sum) / max(tot_samples, 1.0)
            qhuber_avg = float(dist_rt.reduce_sum(ep_qhuber_sum) or ep_qhuber_sum) / max(tot_samples, 1.0)
            qmae_avg = float(dist_rt.reduce_sum(ep_qmae_sum) or ep_qmae_sum) / max(tot_samples, 1.0)
            sps = tot_samples / max(ep_sec, 1e-9)

            rec = {
                "epoch": epoch,
                "samples": int(tot_samples),
                "elapsed_sec": round(ep_sec, 4),
                "samples_per_sec": round(sps, 2),
                "policy_kl": round(kl_avg, 6),
                "top1_agree": round(agree_avg, 5),
                "critic_huber": round(qhuber_avg, 6),
                "critic_mae": round(qmae_avg, 6),
            }
            epoch_history.append(rec)
            if dist_rt.is_primary:
                print(
                    f"[SearchDistill ep={epoch}/{args.epochs}] {sps:.1f} samples/s ({ep_sec:.2f}s) | "
                    f"kl={kl_avg:.4f} top1={agree_avg:.4f} q_huber={qhuber_avg:.4f} q_mae={qmae_avg:.4f}",
                    flush = True,
                )

    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    max_vram_mib = peak_vram_mib
    if dist_rt.enabled and device.type == "cuda":
        t_v = torch.tensor([peak_vram_mib], dtype = torch.float32, device = device)
        dist.all_reduce(t_v, op = dist.ReduceOp.MAX)
        max_vram_mib = float(t_v.item())

    if dist_rt.is_primary:
        args.out_dir.mkdir(parents = True, exist_ok = True)
        if args.save_checkpoint:
            state = CheckpointState({
                "agent_resume_state_dict": agent_base,
                "agent_state_dict": agent_base,
                "critic_state_dict": critic_base,
                "iteration": max(1, int(args.epochs)),
                "total_env_steps": 0,
                "total_game_steps": 0,
            })
            ckpt_payload = build_checkpoint_payload_from_state(state)
            ckpt_payload["train_config"] = asdict(cfg)
            save_checkpoint_payload_file(ckpt_payload, args.out_dir / "search_distill_final.pt")

        steady = epoch_history[1:] if len(epoch_history) > 1 else epoch_history
        steady_sps = sum(r["samples_per_sec"] for r in steady) / max(len(steady), 1)
        summary = {
            "world_size": dist_rt.world_size,
            "amp_dtype": args.amp_dtype,
            "muon_cast_dtype": args.muon_cast_dtype,
            "use_compile": bool(args.use_compile),
            "batch_size_per_rank": int(args.batch_size),
            "global_effective_batch": int(args.batch_size) * dist_rt.world_size * grad_accum,
            "grad_accum_steps": grad_accum,
            "endgame_weight": float(args.endgame_weight),
            "bomb_div_weight": float(args.bomb_div_weight),
            "dataset_samples": len(dataset),
            "steady_samples_per_sec": round(steady_sps, 2),
            "peak_vram_mib": round(max_vram_mib, 1),
            "epochs": epoch_history,
        }
        out_json = args.out_json or (args.out_dir / "search_distill_summary.json")
        out_json.parent.mkdir(parents = True, exist_ok = True)
        out_json.write_text(json.dumps(summary, indent = 2) + "\n", encoding = "utf-8")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
