"""CPU unit tests for Phase 2B Route B+ difficulty tiers:
- Backwards-compatible loading & bit-exact parity for legacy checkpoints (`p2b_ei_champ_swa3_soup.pt`).
- `discard_channel_mask_mode` exact channel zeroing & invariance (unpacked + bit-packed).
- `attention_window` locality boundary & full-sequence vs KVCache (step-by-step + cache_only prefill) parity.
- Q-gap soft teacher targets & confidence/endgame step-weighted policy distillation loss.
- End-to-end 2-iter `marvel.distill` CPU smoke test (critic_loss_weight=0, q_gap_beta>0, DAgger + KVCache).
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import tyro

import nanopokerlib as npl
from marvel.config import ModelConfig, TrainConfig, deserialize_train_config
from marvel.distill import (
    DistillConfig,
    JointDistillTrainer,
    build_soft_teacher_targets,
    compute_policy_distill_loss,
)
from marvel.env_batch import EnvStepBatch
from marvel.model import Agent, KVCache
from marvel.model.tensordict import TensorDict
from marvel.runtime.checkpoints import CheckpointManager

REPO_ROOT = Path(__file__).resolve().parents[2]
TEACHER_CKPT = REPO_ROOT / "runs/compshare_4x4090_phase2b_ei/final_ckpts/p2b_ei_champ_swa3_soup.pt"
POLICY_EXPORT_CKPT = REPO_ROOT / "runs/compshare_4x4090_p2b_yomi21_release/export/policy.pt"


class _CpuCfg:
    device = torch.device("cpu")


def _collect_real_rollout(*, batch_size: int = 2, max_steps: int = 36, seed: int = 20261206) -> TensorDict:
    """Collect a small real DouDiZhu trajectory batch with length >= 32 (non-padded valid steps)."""
    game = npl.doudizhu
    envs = game.EnvBatch(batch_size)
    sb = envs.reset(seed)
    parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
    rng = np.random.default_rng(seed + 17)

    obs_tokens_steps = []
    obs_channels_steps = []
    player_ids_steps = []
    avail_tokens_steps = []
    avail_weights_steps = []
    done = np.zeros(batch_size, dtype = bool)
    num_steps = np.zeros(batch_size, dtype = np.int64)

    for _ in range(max_steps):
        if bool(done.all()):
            break
        obs_tokens_steps.append(parsed["obs_tokens"].clone())
        obs_channels_steps.append(parsed["obs_channels"].clone())
        player_ids_steps.append(parsed["player_ids"].clone())
        avail_tokens_steps.append(parsed["avail_tokens"].clone())
        avail_weights_steps.append(parsed["avail_weights"].clone())

        w = parsed["avail_weights"].numpy()
        toks = parsed["avail_tokens"].numpy()
        chosen = np.zeros(batch_size, dtype = np.int64)
        for i in range(batch_size):
            legal = np.flatnonzero(w[i] > 0)
            chosen[i] = int(rng.choice(legal)) if legal.size > 0 else 0
            if not done[i]:
                num_steps[i] += 1

        sb = envs.step(game.actions_from_np(toks[np.arange(batch_size), chosen]))
        parsed = EnvStepBatch.from_env_step(sb, _CpuCfg())
        done |= parsed.outcome["is_terminal"].numpy().astype(bool)

    return TensorDict(
        {
            "num_steps": torch.from_numpy(num_steps).long(),
            "player_ids": torch.stack(player_ids_steps, dim = 1).long(),
            "obs_tokens": torch.stack(obs_tokens_steps, dim = 1).long(),
            "obs_channels": torch.stack(obs_channels_steps, dim = 1).to(dtype = torch.uint8),
            "avail_tokens": torch.stack(avail_tokens_steps, dim = 1).long(),
            "avail_weights": torch.stack(avail_weights_steps, dim = 1).float(),
        },
        batch_size = [batch_size],
        device = torch.device("cpu"),
    )


def _make_small_cfg(*, attention_window: int = 0, discard_mode: str = "none", decoder_layers: int = 2) -> TrainConfig:
    return TrainConfig(
        game_name = "doudizhu",
        device = "cpu",
        use_compile = False,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 64,
            feature_dim = 96,
            decoder_layers = decoder_layers,
            decoder_heads = 4,
            state_layers = 2,
            action_layers = 2,
            fuse_layers = 1,
            attention_window = attention_window,
            discard_channel_mask_mode = discard_mode,
        ),
    )


def _pack_channels_bits(ch: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, dtype = torch.uint8, device = ch.device)
    grouped = (ch.to(dtype = torch.uint8).reshape(*ch.shape[:-1], -1, 8) & 1) << shifts
    return grouped.sum(dim = -1, dtype = torch.uint8)


def _allocate_kv(agent: Agent, batch_size: int) -> KVCache:
    dc = agent.decoder.config
    return KVCache(
        agent.decoder_n_layers,
        batch_size * agent.num_players,
        max_ctx_len = agent.max_game_horizon,
        num_heads = dc.num_attention_heads,
        head_dim = dc.hidden_size // dc.num_attention_heads,
        dtype = torch.float32,
        device = torch.device("cpu"),
        sliding_window = False,
    )


def test_legacy_checkpoint_backwards_compat_and_bit_exact_parity() -> None:
    if not TEACHER_CKPT.is_file() or not POLICY_EXPORT_CKPT.is_file():
        pytest.skip("Legacy teacher/export checkpoints not present locally.")

    torch.set_float32_matmul_precision("highest")
    payload = torch.load(TEACHER_CKPT, map_location = "cpu", weights_only = True)
    cfg = deserialize_train_config(payload["train_config"])
    assert cfg is not None
    assert cfg.model.attention_window == 0
    assert cfg.model.discard_channel_mask_mode == "none"

    agent_full = CheckpointManager.load_model_from_checkpoint(
        TEACHER_CKPT,
        model_cls = Agent,
        device = torch.device("cpu"),
    )
    agent_export = CheckpointManager.load_model_from_checkpoint(
        POLICY_EXPORT_CKPT,
        model_cls = Agent,
        device = torch.device("cpu"),
    )
    assert agent_full.attention_window == 0
    assert agent_full.discard_channel_mask_mode == "none"
    assert agent_full._channel_keep_mask is None

    rollout = _collect_real_rollout(batch_size = 2, max_steps = 28, seed = 20269999)
    with torch.inference_mode():
        p_full = agent_full(rollout = rollout, use_cache = False).avail_probs
        p_export = agent_export(rollout = rollout, use_cache = False).avail_probs
    assert torch.isfinite(p_full).all()
    assert float((p_full - p_export).abs().max().item()) == 0.0


@pytest.mark.parametrize("mode", ["all", "below_2", "below_j"])
@pytest.mark.parametrize("bitpacked", [False, True])
def test_discard_channel_mask_invariance(mode: str, bitpacked: bool) -> None:
    torch.manual_seed(42)
    cfg = _make_small_cfg(attention_window = 0, discard_mode = mode)
    agent = Agent(cfg).eval()
    assert agent._channel_keep_mask is not None
    keep = agent._channel_keep_mask
    assert keep.shape == (288,)
    # Non-DISCARD channels must always remain 1.0
    assert float(keep[:108].min().item()) == 1.0
    assert float(keep[270:].min().item()) == 1.0

    masked_indices: list[int] = []
    kept_discard_indices: list[int] = []
    for p in range(3):
        base = 108 + p * 54
        if mode == "all":
            masked_indices.extend(range(base, base + 54))
        elif mode == "below_2":
            masked_indices.extend(range(base, base + 48))
            kept_discard_indices.extend(range(base + 48, base + 54))
        elif mode == "below_j":
            masked_indices.extend(range(base, base + 32))
            kept_discard_indices.extend(range(base + 32, base + 54))

    assert all(float(keep[i].item()) == 0.0 for i in masked_indices)
    assert all(float(keep[i].item()) == 1.0 for i in kept_discard_indices)

    rollout = _collect_real_rollout(batch_size = 2, max_steps = 28, seed = 77)
    ch_orig = rollout["obs_channels"].clone()
    ch_mut_masked = ch_orig.clone()
    # Flip all masked DISCARD channels to arbitrary 0/1 values
    ch_mut_masked[..., masked_indices] = 1 - ch_mut_masked[..., masked_indices]

    if bitpacked:
        r_a = rollout.clone()
        r_b = rollout.clone()
        r_a.set("obs_channels", _pack_channels_bits(ch_orig))
        r_b.set("obs_channels", _pack_channels_bits(ch_mut_masked))
    else:
        r_a = rollout
        r_b = rollout.clone()
        r_b.set("obs_channels", ch_mut_masked)

    with torch.inference_mode():
        p_a = agent(rollout = r_a, use_cache = False).avail_probs
        p_b = agent(rollout = r_b, use_cache = False).avail_probs
    assert float((p_a - p_b).abs().max().item()) == 0.0

    # Mutating a kept DISCARD channel (when any exist) should change outputs.
    if kept_discard_indices:
        ch_mut_kept = ch_orig.clone()
        ch_mut_kept[..., kept_discard_indices] = 1 - ch_mut_kept[..., kept_discard_indices]
        r_c = rollout.clone()
        r_c.set("obs_channels", _pack_channels_bits(ch_mut_kept) if bitpacked else ch_mut_kept)
        with torch.inference_mode():
            p_c = agent(rollout = r_c, use_cache = False).avail_probs
        assert float((p_a - p_c).abs().max().item()) > 0.0


@pytest.mark.parametrize(
    ("window", "mode"),
    [(8, "below_2"), (20, "below_j"), (0, "none")],
)
def test_sliding_window_full_vs_kvcache_and_prefill_parity(window: int, mode: str) -> None:
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(123)
    cfg = _make_small_cfg(attention_window = window, discard_mode = mode, decoder_layers = 3)
    agent = Agent(cfg).eval()

    rollout = _collect_real_rollout(batch_size = 2, max_steps = 36, seed = 2026)
    B, T = rollout["player_ids"].shape
    assert T >= 32 and int(rollout["num_steps"].min().item()) >= 28

    # 1) Full-sequence forward
    with torch.inference_mode():
        full_probs = agent(rollout = rollout, use_cache = False).avail_probs

    # 2) Pure step-by-step KVCache forward
    kv_step = _allocate_kv(agent, B)
    step_probs_list = []
    with torch.inference_mode():
        for t in range(T):
            valid_t = (t < rollout["num_steps"]).long()
            step_r = TensorDict(
                {
                    "num_steps": valid_t,
                    "player_ids": rollout["player_ids"][:, t : t + 1],
                    "obs_tokens": rollout["obs_tokens"][:, t : t + 1],
                    "obs_channels": rollout["obs_channels"][:, t : t + 1],
                    "avail_tokens": rollout["avail_tokens"][:, t : t + 1],
                    "avail_weights": rollout["avail_weights"][:, t : t + 1],
                },
                batch_size = [B],
                device = torch.device("cpu"),
            )
            out_t = agent(rollout = step_r, use_cache = True, past_key_values = kv_step)
            step_probs_list.append(out_t.avail_probs)
    kv_probs = torch.cat(step_probs_list, dim = 1)

    valid_mask = (
        (torch.arange(T).unsqueeze(0) < rollout["num_steps"].unsqueeze(1))
        & (rollout["player_ids"] >= 0)
    ).unsqueeze(-1)
    max_diff_step = float((full_probs - kv_probs).abs().masked_fill(~valid_mask, 0.0).max().item())
    assert max_diff_step < 1e-5, f"window={window}, mode={mode}: step KV diff={max_diff_step}"

    # 3) Prefix cache_only=True prefill (first 16 steps) + KVCache continuation (steps 16..T-1)
    prefill_len = 16
    kv_prefill = _allocate_kv(agent, B)
    prefill_steps = rollout["num_steps"].clamp(max = prefill_len)
    prefill_rollout = TensorDict(
        {
            "num_steps": prefill_steps,
            "obs_tokens": rollout["obs_tokens"][:, :prefill_len],
        },
        batch_size = [B],
        device = torch.device("cpu"),
    )
    cont_probs_list = []
    with torch.inference_mode():
        agent(rollout = prefill_rollout, use_cache = True, past_key_values = kv_prefill, cache_only = True)
        for t in range(prefill_len, T):
            valid_t = (t < rollout["num_steps"]).long()
            step_r = TensorDict(
                {
                    "num_steps": valid_t,
                    "player_ids": rollout["player_ids"][:, t : t + 1],
                    "obs_tokens": rollout["obs_tokens"][:, t : t + 1],
                    "obs_channels": rollout["obs_channels"][:, t : t + 1],
                    "avail_tokens": rollout["avail_tokens"][:, t : t + 1],
                    "avail_weights": rollout["avail_weights"][:, t : t + 1],
                },
                batch_size = [B],
                device = torch.device("cpu"),
            )
            out_t = agent(rollout = step_r, use_cache = True, past_key_values = kv_prefill)
            cont_probs_list.append(out_t.avail_probs)
    cont_probs = torch.cat(cont_probs_list, dim = 1)
    cont_valid = valid_mask[:, prefill_len:]
    max_diff_prefill = float(
        (full_probs[:, prefill_len:] - cont_probs).abs().masked_fill(~cont_valid, 0.0).max().item()
    )
    assert max_diff_prefill < 1e-5, f"window={window}, mode={mode}: prefill+KV diff={max_diff_prefill}"


def test_single_layer_attention_window_exact_boundary() -> None:
    """For a 1-layer decoder with window W=8, output at t=8 must ignore token at t=0 and see t=1."""
    torch.manual_seed(99)
    cfg = _make_small_cfg(attention_window = 8, discard_mode = "none", decoder_layers = 1)
    agent = Agent(cfg).eval()
    B, T = 1, 12
    toks = torch.randint(1, 30, (B, T, 5), dtype = torch.long)
    pids = torch.zeros((B, T), dtype = torch.long)
    tmask = torch.ones((B, T), dtype = torch.bool)

    toks_p0 = toks.clone()
    toks_p0[0, 0, :] = (toks_p0[0, 0, :] % 20) + 31  # perturb t=0 (outside window for q=8)
    toks_p1 = toks.clone()
    toks_p1[0, 1, :] = (toks_p1[0, 1, :] % 20) + 31  # perturb t=1 (inside window for q=8: 8-1=7 < 8)

    with torch.inference_mode():
        h_base, _ = agent._encode_history(toks, pids, tmask, use_cache = False)
        h_p0, _ = agent._encode_history(toks_p0, pids, tmask, use_cache = False)
        h_p1, _ = agent._encode_history(toks_p1, pids, tmask, use_cache = False)

    assert float((h_base[0, 8] - h_p0[0, 8]).abs().max().item()) == 0.0
    assert float((h_base[0, 7] - h_p0[0, 7]).abs().max().item()) > 0.0
    assert float((h_base[0, 8] - h_p1[0, 8]).abs().max().item()) > 0.0


def test_q_gap_soft_targets_and_step_weighted_policy_loss() -> None:
    B, T, A, P = 1, 6, 3, 3
    rollout = {
        "num_steps": torch.tensor([6], dtype = torch.long),
        "player_ids": torch.tensor([[0, 1, 2, 0, 1, 2]], dtype = torch.long),
        "avail_weights": torch.ones((B, T, A), dtype = torch.float32),
    }
    # Step 0: acting player 0, action 0 optimal (Q=2.0), action 1 close (Q=1.9), action 2 blunder (Q=-2.0)
    t_probs = torch.full((B, T, A), 1.0 / 3.0)
    t_probs[0, 0] = torch.tensor([0.70, 0.25, 0.05])
    t_probs[0, 5] = torch.tensor([0.96, 0.03, 0.01])  # high-conf endgame finish step
    t_q = torch.zeros((B, T, A, P))
    t_q[0, 0, :, 0] = torch.tensor([2.0, 1.9, -2.0])
    t_q[0, 5, :, 2] = torch.tensor([3.0, -1.0, -2.0])

    # Default (temp=1, beta=0) returns exact original teacher_probs
    p_def, conf_def = build_soft_teacher_targets(rollout, teacher_probs = t_probs, teacher_qvalues = t_q)
    assert float((p_def - t_probs).abs().max().item()) == 0.0
    assert abs(float(conf_def[0, 5].item()) - 0.96) < 1e-6

    # Q-gap softened target suppresses blunder (a=2) drastically while smoothing close suboptimal (a=1)
    p_soft, conf_soft = build_soft_teacher_targets(
        rollout,
        teacher_probs = t_probs,
        teacher_qvalues = t_q,
        teacher_temp = 1.8,
        q_gap_beta = 1.5,
    )
    assert float(p_soft[0, 0, 2].item()) < 0.005
    assert float(p_soft[0, 0, 1].item()) > float(t_probs[0, 0, 1].item())
    assert float(p_soft[0, 5, 0].item()) > 0.95
    assert abs(float(conf_soft[0, 5].item()) - 0.96) < 1e-6

    # Weighted loss places much higher weight on step 5 (high-conf + endgame) than step 1 (low-conf midgame)
    s_probs = torch.full((B, T, A), 1.0 / 3.0)
    kl_unif, _ = compute_policy_distill_loss(rollout, student_probs = s_probs, teacher_probs = p_soft)
    kl_w, _ = compute_policy_distill_loss(
        rollout,
        student_probs = s_probs,
        teacher_probs = p_soft,
        teacher_conf = conf_soft,
        high_conf_thresh = 0.88,
        high_conf_weight = 3.0,
        low_conf_thresh = 0.65,
        low_conf_weight = 0.25,
        endgame_finish_boost = 4.0,
    )
    assert torch.isfinite(kl_unif) and torch.isfinite(kl_w)
    assert float(kl_w.item()) > float(kl_unif.item())


def test_distill_2iter_cpu_smoke_route_b_plus(tmp_path: Path) -> None:
    if not TEACHER_CKPT.is_file():
        pytest.skip("Teacher checkpoint p2b_ei_champ_swa3_soup.pt not found locally.")

    log_dir = tmp_path / "smoke_l1"
    cfg = DistillConfig(
        game_name = "doudizhu",
        device = "cpu",
        logging_dir = str(log_dir),
        seed = 20261206,
        use_compile = False,
        amp_dtype = "none",
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        rollout_streams = 1,
        teacher_checkpoint = str(TEACHER_CKPT),
        total_iterations = 2,
        checkpoint_interval = 2,
        collect_batch_size = 4,
        rollout_batch_size = 4,
        mini_batches = 2,
        grad_accum_steps = 1,
        distill_epochs = 1,
        critic_loss_weight = 0.0,
        teacher_temp = 1.5,
        q_gap_beta = 1.5,
        high_conf_thresh = 0.88,
        high_conf_weight = 3.0,
        low_conf_thresh = 0.65,
        low_conf_weight = 0.25,
        endgame_finish_boost = 4.0,
        dagger_start_iteration = 1,
        dagger_every = 1,
        greedy_rollout_every = 2,
        distill_lr = 1.0e-3,
        distill_min_lr = 1.0e-4,
        agent_merging_beta = 0.95,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 64,
            feature_dim = 96,
            decoder_layers = 2,
            decoder_heads = 4,
            state_layers = 2,
            action_layers = 2,
            fuse_layers = 1,
            attention_window = 8,
            discard_channel_mask_mode = "below_2",
        ),
    )
    JointDistillTrainer(cfg).run()

    ckpt_path = log_dir / "checkpoints" / "ckpt_2.pt"
    assert ckpt_path.is_file(), f"Expected checkpoint at {ckpt_path}"
    payload = torch.load(ckpt_path, map_location = "cpu", weights_only = True)
    assert "agent_state_dict" in payload
    assert "critic_state_dict" not in payload
    assert "critic_optimizer_state_dict" not in payload
    assert int(payload["iteration"]) == 2

    reloaded = CheckpointManager.load_model_from_checkpoint(
        ckpt_path,
        model_cls = Agent,
        device = torch.device("cpu"),
    )
    assert reloaded.attention_window == 8
    assert reloaded.discard_channel_mask_mode == "below_2"
    rollout = _collect_real_rollout(batch_size = 2, max_steps = 24, seed = 999)
    with torch.inference_mode():
        probs = reloaded(rollout = rollout, use_cache = False).avail_probs
    assert torch.isfinite(probs).all()


def test_tyro_cli_parses_all_tier_flags() -> None:
    cli_args = [
        "--teacher-checkpoint", "/tmp/teacher.pt",
        "--amp-dtype", "bf16",
        "--optimizer.muon-cast-dtype", "bf16",
        "--no-use-compile",
        "--cuda-dynamic-seq-slice",
        "--action-encoder-mode", "vocab",
        "--use-sparse-encoding", "False",
        "--rollout-streams", "2",
        "--collect-batch-size", "4096",
        "--rollout-batch-size", "2048",
        "--mini-batches", "4",
        "--grad-accum-steps", "2",
        "--distill-epochs", "2",
        "--critic-loss-weight", "0",
        "--model.history-dim", "64",
        "--model.feature-dim", "96",
        "--model.decoder-layers", "2",
        "--model.decoder-heads", "4",
        "--model.state-layers", "2",
        "--model.action-layers", "2",
        "--model.fuse-layers", "1",
        "--model.attention-window", "8",
        "--model.discard-channel-mask-mode", "below_2",
        "--teacher-temp", "1.8",
        "--q-gap-beta", "1.2",
        "--high-conf-thresh", "0.88",
        "--high-conf-weight", "3.0",
        "--low-conf-thresh", "0.65",
        "--low-conf-weight", "0.25",
        "--endgame-finish-boost", "4.0",
        "--dagger-start-iteration", "15",
        "--dagger-every", "2",
        "--greedy-rollout-every", "4",
        "--distill-lr", "1.5e-3",
        "--distill-min-lr", "1.5e-4",
        "--agent-merging-beta", "0.95",
        "--max-train-minutes", "8",
        "--total-iterations", "100",
        "--checkpoint-interval", "25",
    ]
    parsed = tyro.cli(DistillConfig, args = cli_args)
    assert parsed.model.attention_window == 8
    assert parsed.model.discard_channel_mask_mode == "below_2"
    assert parsed.critic_loss_weight == 0.0
    assert parsed.q_gap_beta == 1.2
    assert parsed.teacher_temp == 1.8
    assert parsed.endgame_finish_boost == 4.0
    assert parsed.use_sparse_encoding is False
