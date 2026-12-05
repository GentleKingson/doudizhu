"""Unit and numerical-parity tests for Phase 2A 4xRTX 4090 CUDA/DDP optimizations."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import nanopokerlib as npl
from marvel.buffer import (
    pack_obs_channels_bits,
    select_dynamic_seq_len,
    slice_rollout_dynamic,
    supports_bitpacked_channels,
)
from marvel.config import ModelConfig, TrainConfig
from marvel.distill import DistillConfig, JointDistillTrainer
from marvel.model import Agent, CentralCritic
from marvel.model.tensordict import TensorDict
from marvel.runtime.checkpoints import CheckpointState, build_checkpoint_payload_from_state
from marvel.runtime.distributed import DistributedRuntime
from marvel.runtime.sampler import Sampler, SamplerConfig
from marvel.training.gae import compute_gae_from_qvalue, compute_gae_from_value_and_qpred
from marvel.training.losses import compute_clipped_pg_loss, compute_qvalue_loss_from_pred
from marvel.training.vrpo import VRPOTrainer
from marvel.utils import set_global_seed
from train_search_distill import LastStepAgentWrapper, LastStepCriticWrapper
from yomi.config import ModelConfig as YomiModelConfig
from yomi.model import BeliefDecoderConcat
from yomi.training.step import _slice_yomi_obs_dynamic, compute_batch_metrics, run_training_step


def _tiny_model_cfg(hidden: int = 32) -> ModelConfig:
    return ModelConfig(
        architecture = "v1.3",
        history_dim = hidden,
        feature_dim = hidden,
        decoder_layers = 1,
        decoder_heads = 2,
        state_layers = 1,
        action_layers = 1,
        fuse_layers = 1,
    )


def test_distributed_omp_thread_even_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DistributedRuntime, "_available_cpu_count", staticmethod(lambda: 56))
    monkeypatch.delenv("OMP_NUM_THREADS", raising = False)
    monkeypatch.delenv("MARVEL_KEEP_OMP_1", raising = False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")

    ctx = DistributedRuntime.init_from_env("cpu")
    assert ctx.world_size == 1
    assert torch.get_num_threads() == 56

    # Explicit OMP_NUM_THREADS > 1 is always preserved
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    _ = DistributedRuntime.init_from_env("cpu")
    assert torch.get_num_threads() == 7


def test_dynamic_seq_slice_gae_and_loss_parity() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_global_seed(101)
    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = str(dev),
        use_compile = False,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        model = _tiny_model_cfg(32),
    )
    agent = Agent(cfg, enable_value_head = False).to(dev).eval()
    critic = CentralCritic(cfg, output_mode = "qvalue").to(dev).eval()

    sampler = Sampler(
        config = SamplerConfig(
            game = cfg.game,
            device = dev,
            buffer_device = "cpu",
            rollout_batch_size = 8,
            collect_batch_size = 8,
            env_seed = 101,
            use_action_vocab = True,
            dynamic_seq_slice = False,
        )
    )
    try:
        full_rollout = sampler.collect(agent_model = agent)
    finally:
        sampler.close()

    T_full = int(full_rollout["player_ids"].shape[1])
    # Artificially ensure max(num_steps) < T_full so dynamic slicing actually trims trailing padding
    trimmed_steps = full_rollout["num_steps"].clamp(max = max(4, T_full // 2))
    full_rollout = full_rollout.clone()
    full_rollout.set("num_steps", trimmed_steps)

    dyn_rollout = slice_rollout_dynamic(full_rollout, horizon = T_full, align = 8, min_len = 8)
    T_dyn = int(dyn_rollout["player_ids"].shape[1])
    assert T_dyn < T_full
    assert T_dyn == select_dynamic_seq_len(trimmed_steps, horizon = T_full, align = 8, min_len = 8)

    with torch.no_grad():
        a_full = agent(rollout = full_rollout).avail_probs.float()
        a_dyn = agent(rollout = dyn_rollout).avail_probs.float()
        c_full = critic(rollout = full_rollout).qvalues.float()
        c_dyn = critic(rollout = dyn_rollout).qvalues.float()

    assert float((a_full[:, :T_dyn] - a_dyn).abs().max().item()) < 1e-5
    assert float((c_full[:, :T_dyn] - c_dyn).abs().max().item()) < 1e-5

    gae_full = compute_gae_from_qvalue(full_rollout, c_full, avail_probs_new = a_full)
    gae_dyn = compute_gae_from_qvalue(dyn_rollout, c_dyn, avail_probs_new = a_dyn)
    assert float((gae_full.player_advantage[:, :T_dyn] - gae_dyn.player_advantage).abs().max().item()) < 1e-5

    pg_full = compute_clipped_pg_loss(
        full_rollout,
        clip_coef = 0.02,
        avail_probs_new = a_full,
        player_advantage = gae_full.player_advantage,
    )
    pg_dyn = compute_clipped_pg_loss(
        dyn_rollout,
        clip_coef = 0.02,
        avail_probs_new = a_dyn,
        player_advantage = gae_dyn.player_advantage,
    )
    assert abs(float(pg_full.pg_loss_mean.item()) - float(pg_dyn.pg_loss_mean.item())) < 1e-5
    assert abs(float(pg_full.kl_unif_mean.item()) - float(pg_dyn.kl_unif_mean.item())) < 1e-5

    c_val_full = critic(rollout = full_rollout, avail_probs_for_value = a_full)
    c_val_dyn = critic(rollout = dyn_rollout, avail_probs_for_value = a_dyn)
    cg_full = compute_gae_from_value_and_qpred(
        full_rollout,
        value = c_val_full.state_values.float(),
        qvalue_pred = c_val_full.taken_qvalues.float(),
    )
    cg_dyn = compute_gae_from_value_and_qpred(
        dyn_rollout,
        value = c_val_dyn.state_values.float(),
        qvalue_pred = c_val_dyn.taken_qvalues.float(),
    )
    ql_full = compute_qvalue_loss_from_pred(
        full_rollout,
        c_val_full.taken_qvalues.float(),
        qvalue_lbd_true = cg_full.qvalue_lbd_true,
        qvalue_td1_true = cg_full.qvalue_td1_true,
    )
    ql_dyn = compute_qvalue_loss_from_pred(
        dyn_rollout,
        c_val_dyn.taken_qvalues.float(),
        qvalue_lbd_true = cg_dyn.qvalue_lbd_true,
        qvalue_td1_true = cg_dyn.qvalue_td1_true,
    )
    assert abs(float(ql_full.qv_lbd_loss_mean.item()) - float(ql_dyn.qv_lbd_loss_mean.item())) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required for dual-stream packed CUDA test")
def test_cuda_dual_stream_packed_sampler_and_decoupled_rollout_amp() -> None:
    set_global_seed(77)
    dev = torch.device("cuda:0")
    cfg = TrainConfig(
        game_name = "doudizhu",
        device = str(dev),
        use_compile = False,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        model = _tiny_model_cfg(32),
    )
    agent = Agent(cfg, enable_value_head = False).to(dev).eval()

    sampler = Sampler(
        config = SamplerConfig(
            game = cfg.game,
            device = dev,
            buffer_device = "cpu",
            rollout_batch_size = 64,
            collect_batch_size = 64,
            env_seed = 77,
            amp_dtype = "none",
            rollout_amp_dtype = "bf16",
            rollout_streams = 2,
            dynamic_seq_slice = True,
            use_action_vocab = True,
        )
    )
    try:
        assert sampler._use_packed_env is True
        assert sampler._use_packed_tpu_step is True
        assert sampler._pack_channels_bits is True
        assert sampler._rollout_streams == 2
        assert sampler._rollout_amp_dtype == torch.bfloat16
        assert sampler._amp_dtype is None

        batch = sampler.collect(agent_model = agent)
        assert batch.device.type == "cuda"
        assert int(batch["num_steps"].shape[0]) == 64
        assert int(batch["player_ids"].shape[1]) <= int(cfg.game.MAX_GAME_HORIZON)
        assert "avail_action_ids" in batch.keys()
        assert torch.isfinite(batch["avail_probs"]).all()
        assert torch.isfinite(batch["rewards"]).all()
        # Verify forward pass in FP32 learner on dynamically sliced BF16-collected batch
        out = agent(rollout = batch)
        assert torch.isfinite(out.avail_probs).all()
    finally:
        sampler.close()


def test_last_step_search_distill_wrappers_match_full_models() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_global_seed(202)
    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = str(dev),
        use_compile = False,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        model = _tiny_model_cfg(32),
    )
    agent = Agent(cfg, enable_value_head = False).to(dev).eval()
    critic = CentralCritic(cfg, output_mode = "qvalue").to(dev).eval()

    sampler = Sampler(
        config = SamplerConfig(
            game = cfg.game,
            device = dev,
            buffer_device = "cpu",
            rollout_batch_size = 8,
            collect_batch_size = 8,
            env_seed = 202,
            use_action_vocab = True,
            dynamic_seq_slice = False,
        )
    )
    try:
        rollout = sampler.collect(agent_model = agent)
    finally:
        sampler.close()

    # Pick an active acting step (player_ids >= 0) per trajectory as our target prefix endpoint
    B, T = rollout["player_ids"].shape
    pids = rollout["player_ids"]
    valid_acting = (torch.arange(T, device = dev).unsqueeze(0) < rollout["num_steps"].unsqueeze(1)) & (pids >= 0)
    chosen_steps = []
    for b in range(B):
        idxs = valid_acting[b].nonzero(as_tuple = False).squeeze(-1)
        chosen_steps.append(int(idxs[len(idxs) // 2].item()) + 1)
    prefix_lens = torch.tensor(chosen_steps, dtype = torch.long, device = dev)
    last_idx = prefix_lens - 1
    b_idx = torch.arange(B, device = dev)

    # Full forward on prefix-truncated rollout
    prefix_rollout = rollout.clone()
    prefix_rollout.set("num_steps", prefix_lens)
    with torch.no_grad():
        full_probs = agent(rollout = prefix_rollout).avail_probs[b_idx, last_idx].float()
        full_q_all = critic(rollout = prefix_rollout).qvalues[b_idx, last_idx].float()  # [B, A, P]
        act_pids = pids[b_idx, last_idx].to(dtype = torch.long).clamp(min = 0)
        full_q_act = full_q_all[b_idx, :, act_pids]  # [B, A]

        obs_ch = prefix_rollout["obs_channels"][b_idx, last_idx]
        aids = prefix_rollout["avail_action_ids"][b_idx, last_idx]
        aw = prefix_rollout["avail_weights"][b_idx, last_idx]

        wrap_a = LastStepAgentWrapper(agent)
        wrap_c = LastStepCriticWrapper(critic)
        fast_probs = wrap_a(prefix_lens, prefix_rollout["obs_tokens"], obs_ch, act_pids, aids, aw).float()
        fast_q_act = wrap_c(prefix_lens, prefix_rollout["obs_tokens"], obs_ch, act_pids, aids, aw).float()

    assert float((full_probs - fast_probs).abs().max().item()) < 1e-5
    assert float((full_q_act - fast_q_act).abs().max().item()) < 1e-5


def test_yomi_dynamic_obs_slice_and_microbatch_parity() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_global_seed(303)
    game = npl.doudizhu_tiny
    m_cfg = YomiModelConfig(
        architecture = "v1.3",
        decoder_layers = 1,
        decoder_heads = 2,
        history_dim = 32,
        belief_layers = 1,
        enable_reward_to_go_head = True,
    )
    model_a = BeliefDecoderConcat(game = game, model_cfg = m_cfg).to(dev)
    model_b = BeliefDecoderConcat(game = game, model_cfg = m_cfg).to(dev)
    model_b.load_state_dict(model_a.state_dict(), strict = True)

    B = 8
    T_obs = 64
    S = int(game.MAX_BELIEF_ROWS)
    A = int(game.MAX_BELIEF_CANDIDATES)
    E = int(game.MAX_BELIEF_TOKENS)
    L_obs = int(game.MAX_OBSERVATION_TOKENS)
    C = int(game.NUM_CHANNELS)
    pad_tok = int(game.PAD_TOKEN)

    obs_lens = torch.tensor([10, 14, 22, 18, 12, 20, 8, 16], dtype = torch.long)
    obs_mask = (torch.arange(T_obs).unsqueeze(0) < obs_lens.unsqueeze(1)).long()
    obs_toks = torch.randint(1, int(game.NUM_TOKENS), (B, T_obs, L_obs), dtype = torch.long)
    obs_toks = obs_toks * obs_mask.unsqueeze(-1) + pad_tok * (1 - obs_mask.unsqueeze(-1))

    belief_len = torch.full((B,), min(3, S), dtype = torch.long)
    row_active = torch.arange(S).unsqueeze(0) < belief_len.unsqueeze(1)
    cand_valid = row_active.unsqueeze(-1).expand(B, S, A).long()
    cand_toks = torch.full((B, S, A, E), pad_tok, dtype = torch.long)
    rand_cands = torch.randint(1, int(game.NUM_TOKENS), (B, S, A, E), dtype = torch.long)
    cand_toks = torch.where(row_active.unsqueeze(-1).unsqueeze(-1), rand_cands, cand_toks)
    target_idx = torch.where(row_active, torch.zeros((B, S), dtype = torch.long), torch.full((B, S), -1, dtype = torch.long))
    target_toks = torch.where(row_active.unsqueeze(-1), cand_toks[:, :, 0, :], torch.full((B, S, E), pad_tok, dtype = torch.long))
    belief_in = torch.full_like(target_toks, pad_tok)
    if S > 1:
        belief_in[:, 1:] = target_toks[:, :-1]

    batch = TensorDict(
        {
            "obs_prefix_tokens": obs_toks,
            "obs_prefix_mask": obs_mask,
            "state_channels": torch.rand((B, C), dtype = torch.float32),
            "belief_input_tokens": belief_in,
            "candidate_tokens": cand_toks,
            "candidate_valid": cand_valid,
            "belief_target_index": target_idx,
            "belief_length": belief_len,
            "belief_target_tokens": target_toks,
            "belief_target_mask": row_active.long(),
            "reward_to_go": torch.randn((B,), dtype = torch.float32),
            "reward_to_go_mask": torch.ones((B,), dtype = torch.long),
        },
        batch_size = [B],
        device = torch.device("cpu"),
    )

    sliced = _slice_yomi_obs_dynamic(batch, align = 8, min_len = 8)
    assert int(sliced["obs_prefix_tokens"].shape[1]) == 24

    # Verify RoPE-preserving obs_pos_offset gives bit-accurate logit & RTG equivalence vs full T_obs=64
    with torch.no_grad():
        b_dev = batch.to(dev)
        s_dev = sliced.to(dev)
        out_full = model_a(
            obs_prefix_tokens = b_dev["obs_prefix_tokens"],
            obs_prefix_mask = b_dev["obs_prefix_mask"],
            state_channels = b_dev["state_channels"],
            belief_input_tokens = b_dev["belief_input_tokens"],
            candidate_tokens = b_dev["candidate_tokens"],
            candidate_valid = b_dev["candidate_valid"],
        )
        out_sliced = model_a(
            obs_prefix_tokens = s_dev["obs_prefix_tokens"],
            obs_prefix_mask = s_dev["obs_prefix_mask"],
            state_channels = s_dev["state_channels"],
            belief_input_tokens = s_dev["belief_input_tokens"],
            candidate_tokens = s_dev["candidate_tokens"],
            candidate_valid = s_dev["candidate_valid"],
            obs_pos_offset = T_obs,
        )
        valid_mask = b_dev["candidate_valid"].to(dtype = torch.bool)
        assert float((out_full.logits[valid_mask] - out_sliced.logits[valid_mask]).abs().max().item()) < 1e-5

    m_full = compute_batch_metrics(
        model = model_a,
        batch = batch,
        pad_token = pad_tok,
        micro_batch_size = 0,
        dynamic_seq_slice = False,
    )
    m_mb = compute_batch_metrics(
        model = model_b,
        batch = batch,
        pad_token = pad_tok,
        micro_batch_size = 4,
        dynamic_seq_slice = True,
    )
    assert abs(m_full["loss"] - m_mb["loss"]) < 1e-5
    assert abs(m_full["token_accuracy"] - m_mb["token_accuracy"]) < 1e-5

    opt_a = torch.optim.SGD(model_a.parameters(), lr = 1e-2)
    opt_b = torch.optim.SGD(model_b.parameters(), lr = 1e-2)
    run_training_step(
        model = model_a,
        optimizer = opt_a,
        batch = batch,
        pad_token = pad_tok,
        grad_max_norm = 10.0,
        micro_batch_size = 0,
        dynamic_seq_slice = False,
    )
    run_training_step(
        model = model_b,
        optimizer = opt_b,
        batch = batch,
        pad_token = pad_tok,
        grad_max_norm = 10.0,
        micro_batch_size = 4,
        dynamic_seq_slice = True,
    )
    for (ka, pa), (kb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert ka == kb
        assert float((pa - pb).abs().max().item()) < 1e-4


def test_vrpo_and_online_distill_with_grad_accum_and_opp_pool(tmp_path: Path) -> None:
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. Create a tiny teacher/anchor checkpoint
    base_cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = dev_str,
        use_compile = False,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        model = _tiny_model_cfg(32),
    )
    a0 = Agent(base_cfg, enable_value_head = False).to(dev_str)
    c0 = CentralCritic(base_cfg, output_mode = "qvalue").to(dev_str)
    st = CheckpointState({
        "agent_resume_state_dict": a0,
        "agent_state_dict": a0,
        "critic_state_dict": c0,
        "iteration": 1,
        "total_env_steps": 0,
        "total_game_steps": 0,
    })
    payload = build_checkpoint_payload_from_state(st)
    from dataclasses import asdict
    payload["train_config"] = asdict(base_cfg)
    ckpt_path = tmp_path / "anchor.pt"
    torch.save(payload, str(ckpt_path))

    # 2. Short VRPO with opponent pool + probe + grad_accum=2
    v_cfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = dev_str,
        use_compile = False,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        seed = 11,
        logging_dir = str(tmp_path / "vrpo_run"),
        total_iterations = 2,
        checkpoint_interval = 2,
        rollout_batch_size = 8,
        collect_batch_size = 8,
        mini_batches = 2,
        grad_accum_steps = 2,
        replay_buffer_scale = 2,
        opponent_pool_prob = 1.0,
        opponent_pool_checkpoints = (str(ckpt_path),),
        opponent_pool_batch_size = 4,
        probe_interval = 2,
        probe_deals = 4,
        probe_batch_size = 4,
        model = _tiny_model_cfg(32),
    )
    v_cfg.ppo.agent_epoch = 1
    v_cfg.vrpo.aux_epoch = 2
    v_cfg.vrpo.replay_buffer_device = "cpu"
    v_cfg.vrpo.replay_buffer_compact = True
    VRPOTrainer(v_cfg).run()
    assert (tmp_path / "vrpo_run" / "checkpoints" / "ckpt_2.pt").exists()

    # 3. Short Online Expansion Distillation (32 -> 48 hidden) with grad_accum=2
    d_cfg = DistillConfig(
        game_name = "doudizhu_tiny",
        device = dev_str,
        use_compile = False,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        teacher_checkpoint = str(ckpt_path),
        seed = 13,
        logging_dir = str(tmp_path / "distill_run"),
        total_iterations = 2,
        checkpoint_interval = 2,
        rollout_batch_size = 8,
        collect_batch_size = 8,
        mini_batches = 2,
        grad_accum_steps = 2,
        distill_epochs = 1,
        model = _tiny_model_cfg(48),
    )
    JointDistillTrainer(d_cfg).run()
    assert (tmp_path / "distill_run" / "checkpoints" / "ckpt_2.pt").exists()


def test_search_distill_checkpoint_resume_and_arena_compat(tmp_path: Path) -> None:
    """Verify train_search_distill.py exported checkpoint loads cleanly in arena and VRPO resume."""
    import json
    import subprocess
    import numpy as np
    from dataclasses import asdict
    from marvel.eval.arena import MarvelCheckpointPolicy, evaluate_head_to_head
    from marvel.model.checkpointable import save_checkpoint_payload_file
    from export_search_teacher_dataset import _flush_shard

    base_cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        model = _tiny_model_cfg(32),
    )
    a0 = Agent(base_cfg, enable_value_head = False)
    c0 = CentralCritic(base_cfg, output_mode = "qvalue")
    st = CheckpointState({
        "agent_resume_state_dict": a0,
        "agent_state_dict": a0,
        "critic_state_dict": c0,
        "iteration": 1,
        "total_env_steps": 0,
        "total_game_steps": 0,
    })
    payload = build_checkpoint_payload_from_state(st)
    payload["train_config"] = asdict(base_cfg)
    init_ckpt = tmp_path / "init.pt"
    save_checkpoint_payload_file(payload, init_ckpt)

    # Create a tiny valid shard compatible with SearchTeacherShardDataset
    game = base_cfg.game
    sampler = Sampler(
        config = SamplerConfig(
            game = game,
            device = torch.device("cpu"),
            buffer_device = "cpu",
            rollout_batch_size = 4,
            collect_batch_size = 4,
            env_seed = 42,
            use_action_vocab = True,
            dynamic_seq_slice = False,
        )
    )
    try:
        rollout = sampler.collect(agent_model = a0)
    finally:
        sampler.close()

    ds_dir = tmp_path / "ds"
    ds_dir.mkdir(parents = True, exist_ok = True)
    pack_ch = supports_bitpacked_channels(game)
    samples = []
    for b in range(4):
        n_steps = int(rollout["num_steps"][b].item())
        t_idx = max(0, n_steps // 2)
        while t_idx < n_steps and int(rollout["player_ids"][b, t_idx].item()) < 0:
            t_idx += 1
        if t_idx >= n_steps:
            t_idx = 0
        obs_ch = rollout["obs_channels"][b : b + 1, t_idx]
        ch_np = pack_obs_channels_bits(obs_ch).squeeze(0).numpy() if pack_ch else obs_ch.squeeze(0).numpy().astype(np.uint8)
        aw = rollout["avail_weights"][b, t_idx].numpy().astype(np.float32)
        legal = np.flatnonzero(aw > 0)
        tp = np.zeros_like(aw)
        tp[legal] = 1.0 / max(len(legal), 1)
        tq = np.zeros_like(aw)
        qm = np.zeros_like(aw, dtype = np.bool_)
        qm[legal] = True
        samples.append({
            "num_steps": t_idx + 1,
            "obs_tokens": rollout["obs_tokens"][b, : t_idx + 1].numpy().astype(np.uint8),
            "obs_channels_last": ch_np,
            "avail_action_ids": rollout["avail_action_ids"][b, t_idx].numpy().astype(np.int16),
            "avail_weights": aw,
            "teacher_probs": tp,
            "teacher_qvalues": tq,
            "q_valid_mask": qm,
            "player_id": max(0, int(rollout["player_ids"][b, t_idx].item())),
            "stage_id": 0,
            "base_diverged": False,
            "endgame_solved_frac": -1.0,
        })
    sh_meta = _flush_shard(samples = samples, out_dir = ds_dir, worker_id = 0, shard_idx = 0, game = game)
    assert sh_meta["num_samples"] == 4

    out_dir = tmp_path / "distill_out"
    cmd = [
        sys.executable,
        str(_REPO_ROOT / "scripts" / "train_search_distill.py"),
        "--dataset-dir", str(ds_dir),
        "--init-checkpoint", str(init_ckpt),
        "--out-dir", str(out_dir),
        "--epochs", "1",
        "--batch-size", "2",
        "--num-workers", "0",
        "--amp-dtype", "none",
        "--muon-cast-dtype", "fp32",
        "--save-checkpoint",
    ]
    subprocess.run(cmd, check = True, cwd = str(_REPO_ROOT))
    distilled_ckpt = out_dir / "search_distill_final.pt"
    assert distilled_ckpt.exists()

    # 1. Verify MarvelCheckpointPolicy & arena eval
    pol_l = MarvelCheckpointPolicy(name = "distilled", checkpoint = distilled_ckpt, device = "cpu")
    pol_r = MarvelCheckpointPolicy(name = "init", checkpoint = init_ckpt, device = "cpu")
    res = evaluate_head_to_head(
        left_policy = pol_l,
        right_policy = pol_r,
        game_name = "doudizhu_tiny",
        num_deals = 2,
        batch_size = 2,
        seed = 123,
    )
    assert res.num_deals == 2

    # 2. Verify VRPO resume with --no-resume-optimizer
    v_cfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        action_encoder_mode = "vocab",
        use_sparse_encoding = False,
        seed = 19,
        logging_dir = str(tmp_path / "vrpo_resume"),
        resume_from = str(distilled_ckpt),
        resume_optimizer = False,
        total_iterations = 2,
        checkpoint_interval = 2,
        rollout_batch_size = 4,
        collect_batch_size = 4,
        mini_batches = 2,
        grad_accum_steps = 1,
        replay_buffer_scale = 2,
        model = _tiny_model_cfg(32),
    )
    v_cfg.ppo.agent_epoch = 1
    v_cfg.vrpo.aux_epoch = 1
    v_cfg.vrpo.replay_buffer_device = "cpu"
    VRPOTrainer(v_cfg).run()
    assert (tmp_path / "vrpo_resume" / "checkpoints" / "ckpt_2.pt").exists()


def test_export_search_teacher_cli_max_minutes_and_launcher_syntax() -> None:
    import subprocess
    res = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "export_search_teacher_dataset.py"), "--help"],
        check = True,
        capture_output = True,
        text = True,
    )
    assert "--max-minutes" in res.stdout
    subprocess.run(
        ["bash", "-n", str(_REPO_ROOT / "scripts" / "launch_4x4090_search_distill.sh")],
        check = True,
    )
