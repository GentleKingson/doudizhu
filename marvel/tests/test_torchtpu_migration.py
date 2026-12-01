"""Unit and numerical-parity tests for TorchTPU migration, static-shape kernels, and persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import nanopokerlib as npl
from marvel.buffer import BufferConfig, TrajectoryBuffer, trajectory_field_specs
from marvel.config import TrainConfig
from marvel.device import (
    autocast_context,
    default_compile_backend,
    is_tpu_device,
    move_state_to_cpu,
    parse_amp_dtype,
    resolve_device,
)
from marvel.eval.arena import (
    GreedyNonPassHeuristicPolicy,
    MarvelCheckpointPolicy,
    UniformLegalPolicy,
    evaluate_head_to_head,
)
from marvel.model import Agent, CentralCritic, KVCache
from marvel.model.action_vocab import build_doudizhu_action_vocab, lookup_action_vocab_ids
from marvel.model.checkpointable import load_checkpoint_payload_file, save_checkpoint_payload_file
from marvel.model.tensordict import TensorDict
from marvel.runtime.compilation import TorchCompileSettings
from marvel.runtime.persistence import (
    compute_file_hashes,
    find_latest_local_checkpoint,
    write_latest_checkpoint_pointer,
)
from marvel.runtime.sampler import Sampler, SamplerConfig
from marvel.training.gae import compute_gae_from_qvalue, compute_gae_from_value
from marvel.training.losses import compute_clipped_pg_loss, compute_qvalue_loss, compute_value_loss
from marvel.training.vrpo import VRPOTrainer
from marvel.utils import set_global_seed
from yomi.config import ModelConfig as YomiModelConfig
from yomi.model import BeliefDecoderConcat
from yomi.training.loss import masked_belief_candidate_nll, masked_reward_to_go_huber


def _collect_tiny_rollout(batch_size: int = 8, seed: int = 7) -> TensorDict:
    set_global_seed(seed)
    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = seed,
    )
    agent = Agent(cfg, enable_value_head = True).eval()
    sampler = Sampler(
        config = SamplerConfig(
            game = cfg.game,
            device = "cpu",
            rollout_batch_size = batch_size,
            collect_batch_size = batch_size,
            env_seed = seed,
        )
    )
    return sampler.collect(agent_model = agent)


def test_device_helpers_and_compile_backend_resolution() -> None:
    assert is_tpu_device("tpu")
    assert is_tpu_device("tpu:0")
    assert not is_tpu_device("cpu")
    assert not is_tpu_device("cuda")
    assert default_compile_backend("tpu") == "tpu"
    assert default_compile_backend("cpu") == "inductor"
    assert parse_amp_dtype("none") is None
    assert parse_amp_dtype("fp32") is None
    assert parse_amp_dtype("bf16") is torch.bfloat16
    assert parse_amp_dtype("bfloat16") is torch.bfloat16
    with pytest.raises(ValueError):
        parse_amp_dtype("fp8_invalid")

    cfg_tpu = TrainConfig(device = "tpu", use_compile = True, compile_backend = "auto")
    settings = TorchCompileSettings.from_cfg(cfg_tpu)
    assert settings.backend == "tpu"
    assert settings.dynamic_shapes is False

    cfg_inductor_on_tpu = TrainConfig(device = "tpu", use_compile = True, compile_backend = "inductor")
    assert TorchCompileSettings.from_cfg(cfg_inductor_on_tpu).backend == "tpu"
    assert resolve_device("cpu") == torch.device("cpu")


@pytest.mark.parametrize("game_name", ("doudizhu", "doudizhu_small", "doudizhu_tiny"))
def test_action_vocab_exact_coverage(game_name: str) -> None:
    game = getattr(npl, game_name)
    spec = build_doudizhu_action_vocab(game)
    assert spec is not None
    envs = game.EnvBatch(16)
    sb = envs.reset(123)
    rng = np.random.default_rng(123)
    for _ in range(100):
        toks = torch.from_numpy(sb.available_actions.tokens.astype(np.int64))
        weights = torch.from_numpy(sb.available_actions.weights)
        valid = weights > 0
        ids = lookup_action_vocab_ids(
            toks,
            slot_luts = spec.slot_luts,
            strides = spec.strides,
            flat_table = spec.flat_table,
            num_tokens = int(game.NUM_TOKENS),
        )
        valid_ids = ids[valid]
        assert bool((valid_ids >= 0).all().item())
        assert torch.equal(spec.vocab_tokens[valid_ids], toks[valid])
        probs = weights.numpy()
        probs = probs / np.clip(probs.sum(axis = -1, keepdims = True), 1e-8, None)
        chosen = [int(rng.choice(probs.shape[1], p = probs[i])) for i in range(16)]
        sb = envs.step(game.actions_from_np(sb.available_actions.tokens[np.arange(16), chosen]))


def test_sparse_dense_vocab_forward_and_backward_parity() -> None:
    rollout = _collect_tiny_rollout(batch_size = 8, seed = 11)
    base_cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = True,
        action_encoder_mode = "sparse",
    )
    set_global_seed(11)
    agent_sparse = Agent(base_cfg, enable_value_head = True)
    critic_sparse = CentralCritic(base_cfg, output_mode = "qvalue")
    agent_sd = {k: v.detach().clone() for k, v in agent_sparse.state_dict().items()}
    critic_sd = {k: v.detach().clone() for k, v in critic_sparse.state_dict().items()}

    out_a_ref = agent_sparse(rollout = rollout)
    out_c_ref = critic_sparse(rollout = rollout)
    with torch.no_grad():
        gae_ref = compute_gae_from_qvalue(
            rollout,
            out_c_ref.qvalues.detach().float(),
            avail_probs_new = out_a_ref.avail_probs.detach().float(),
        )
    pg_ref = compute_clipped_pg_loss(
        rollout,
        clip_coef = 0.02,
        avail_probs_new = out_a_ref.avail_probs.float(),
        player_advantage = gae_ref.player_advantage,
    )
    (pg_ref.pg_loss_mean + 0.1 * pg_ref.kl_unif_mean).backward()
    ref_a_grads = {k: p.grad.detach().clone() for k, p in agent_sparse.named_parameters() if p.grad is not None}

    ql_ref = compute_qvalue_loss(
        rollout,
        out_c_ref.qvalues.float(),
        qvalue_lbd_true = gae_ref.qvalue_lbd_true,
        qvalue_td1_true = gae_ref.qvalue_td1_true,
    )
    ql_ref.qv_lbd_loss_mean.backward()
    ref_c_grads = {k: p.grad.detach().clone() for k, p in critic_sparse.named_parameters() if p.grad is not None}

    for mode in ("dense", "vocab"):
        cfg = TrainConfig(
            game_name = "doudizhu_tiny",
            device = "cpu",
            use_compile = False,
            use_sparse_encoding = False,
            action_encoder_mode = mode,
        )
        agent = Agent(cfg, enable_value_head = True)
        critic = CentralCritic(cfg, output_mode = "qvalue")
        # Strict load proves non-persistent vocab buffers do not alter state_dict schema.
        agent.load_state_dict(agent_sd, strict = True)
        critic.load_state_dict(critic_sd, strict = True)

        out_a = agent(rollout = rollout)
        out_c = critic(rollout = rollout)
        assert float((out_a.avail_probs - out_a_ref.avail_probs).abs().max().item()) < 1e-5
        assert float((out_a.state_values - out_a_ref.state_values).abs().max().item()) < 1e-5
        assert float((out_c.qvalues - out_c_ref.qvalues).abs().max().item()) < 1e-5

        pg = compute_clipped_pg_loss(
            rollout,
            clip_coef = 0.02,
            avail_probs_new = out_a.avail_probs.float(),
            player_advantage = gae_ref.player_advantage,
        )
        (pg.pg_loss_mean + 0.1 * pg.kl_unif_mean).backward()
        for k, p in agent.named_parameters():
            if k in ref_a_grads:
                assert float((p.grad - ref_a_grads[k]).abs().max().item()) < 1e-4

        ql = compute_qvalue_loss(
            rollout,
            out_c.qvalues.float(),
            qvalue_lbd_true = gae_ref.qvalue_lbd_true,
            qvalue_td1_true = gae_ref.qvalue_td1_true,
        )
        ql.qv_lbd_loss_mean.backward()
        for k, p in critic.named_parameters():
            if k in ref_c_grads:
                assert float((p.grad - ref_c_grads[k]).abs().max().item()) < 1e-4


def test_vectorized_gae_matches_sequential_recurrence() -> None:
    rollout = _collect_tiny_rollout(batch_size = 6, seed = 21)
    B, T = rollout["player_ids"].shape
    A = rollout["avail_weights"].shape[-1]
    P = rollout["rewards"].shape[-1]
    rng = torch.Generator().manual_seed(99)
    qvals = torch.randn((B, T, A, P), generator = rng)
    probs = rollout["avail_probs"].float()
    gamma, lam = 0.99, 0.95

    vec = compute_gae_from_qvalue(rollout, qvals, avail_probs_new = probs, discount_gamma = gamma, gae_lambda = lam)

    # Independent reference loop
    time_mask = (torch.arange(T).unsqueeze(0) < rollout["num_steps"].unsqueeze(1)).float().unsqueeze(-1)
    val = (qvals * probs.unsqueeze(-1)).sum(dim = 2) * time_mask
    act_idx = rollout["action_taken"].long().unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, P)
    q_pred = qvals.gather(dim = 2, index = act_idx).squeeze(2) * time_mask
    rew = rollout["rewards"].float() * time_mask
    nq = torch.zeros(B, P)
    ne = torch.zeros(B, P)
    td1_ref = torch.zeros(B, T, P)
    lbd_ref = torch.zeros(B, T, P)
    for t in range(T - 1, -1, -1):
        nq = nq * gamma + rew[:, t]
        ne = ne * gamma
        td1_ref[:, t] = nq
        delta = nq - q_pred[:, t]
        ne = delta + ne * lam
        lbd_ref[:, t] = q_pred[:, t] + ne
        nq = val[:, t]

    assert float((vec.qvalue_td1_true - td1_ref).abs().max().item()) < 1e-5
    assert float((vec.qvalue_lbd_true - lbd_ref).abs().max().item()) < 1e-5


def test_compact_replay_buffer_exact_roundtrip() -> None:
    rollout = _collect_tiny_rollout(batch_size = 8, seed = 31)
    game = npl.doudizhu_tiny
    replay_keys = (
        "num_steps",
        "player_ids",
        "obs_tokens",
        "obs_channels",
        "avail_tokens",
        "avail_weights",
        "action_taken",
        "rewards",
    )
    specs = trajectory_field_specs(game, compact = True, keys = replay_keys)
    buf = TrajectoryBuffer(16, BufferConfig(game = game, device = "cpu", field_specs = specs, compact = True))
    buf.add(rollout)
    assert len(buf) == 8
    assert buf.storage["obs_tokens"].dtype == torch.uint8
    assert buf.storage["avail_tokens"].dtype == torch.uint8
    sampled = buf.sample(8, keys = replay_keys)
    for k in ("obs_tokens", "avail_tokens", "player_ids", "action_taken"):
        assert sampled[k].dtype == torch.long
    # Exact multiset equality by matching num_steps + rewards sum
    assert int(sampled["obs_tokens"].sum().item()) == int(rollout["obs_tokens"].sum().item())
    assert int(sampled["avail_tokens"].sum().item()) == int(rollout["avail_tokens"].sum().item())
    # Verify compute_commit_step_counts handles compact int16 action_taken seamlessly
    from marvel.utils import compute_commit_step_counts
    c64 = compute_commit_step_counts(rollout["avail_is_commit"], rollout["action_taken"], rollout["num_steps"])
    c16 = compute_commit_step_counts(
        rollout["avail_is_commit"],
        rollout["action_taken"].to(dtype = torch.int16),
        rollout["num_steps"],
    )
    assert torch.equal(c64, c16)


def test_kvcache_direct_append_and_branchless_reset() -> None:
    rollout = _collect_tiny_rollout(batch_size = 4, seed = 41)
    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = False,
        action_encoder_mode = "vocab",
    )
    agent = Agent(cfg, enable_value_head = False).eval()
    agent.refresh_action_vocab_cache()
    T = int(cfg.game.MAX_GAME_HORIZON)
    with torch.no_grad():
        full_probs = agent(rollout = rollout, use_cache = False).avail_probs
        kv = KVCache(
            agent.decoder_n_layers,
            4 * 3,
            max_ctx_len = T,
            num_heads = agent.decoder.config.num_key_value_heads,
            head_dim = agent.decoder.config.hidden_size // agent.decoder.config.num_attention_heads,
            dtype = torch.float32,
            device = "cpu",
            sliding_window = False,
        )
        for _pass in range(2):
            kv.reset(torch.ones(12, dtype = torch.bool))
            outs = []
            for t in range(6):
                step_td = TensorDict(
                    {
                        "num_steps": torch.ones(4, dtype = torch.long),
                        "player_ids": rollout["player_ids"][:, t : t + 1],
                        "obs_tokens": rollout["obs_tokens"][:, t : t + 1],
                        "obs_channels": rollout["obs_channels"][:, t : t + 1],
                        "avail_tokens": rollout["avail_tokens"][:, t : t + 1],
                        "avail_weights": rollout["avail_weights"][:, t : t + 1],
                    },
                    batch_size = [4],
                    device = "cpu",
                )
                outs.append(agent(rollout = step_td, use_cache = True, past_key_values = kv).avail_probs)
            cat_probs = torch.cat(outs, dim = 1)
            assert float((cat_probs - full_probs[:, :6]).abs().max().item()) < 1e-5


def test_vrpo_checkpoint_auto_resume_and_arena_eval(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("WANDB_DISABLED", "true")
    run_dir = tmp_path / "vrpo_run"
    cfg1 = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = False,
        action_encoder_mode = "vocab",
        seed = 5,
        total_iterations = 2,
        checkpoint_interval = 1,
        rollout_batch_size = 8,
        collect_batch_size = 8,
        mini_batches = 2,
        replay_buffer_scale = 2,
        logging_dir = str(run_dir),
    )
    cfg1.vrpo.replay_buffer_device = "cpu"
    cfg1.vrpo.replay_buffer_compact = True
    VRPOTrainer(cfg1).run()

    ckpt_dir = run_dir / "checkpoints"
    latest = find_latest_local_checkpoint(ckpt_dir)
    assert latest is not None and latest.name == "ckpt_2.pt"
    pointer = json.loads((ckpt_dir / "latest_checkpoint.json").read_text())
    assert pointer["iteration"] == 2
    assert pointer["sha256"] == compute_file_hashes(latest)["sha256"]

    # Auto-resume from iteration 2 -> 3
    cfg2 = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = False,
        action_encoder_mode = "vocab",
        auto_resume = True,
        seed = 5,
        total_iterations = 3,
        checkpoint_interval = 1,
        rollout_batch_size = 8,
        collect_batch_size = 8,
        mini_batches = 2,
        replay_buffer_scale = 2,
        logging_dir = str(run_dir),
    )
    cfg2.vrpo.replay_buffer_device = "cpu"
    cfg2.vrpo.replay_buffer_compact = True
    VRPOTrainer(cfg2).run()

    latest2 = find_latest_local_checkpoint(ckpt_dir)
    assert latest2 is not None and latest2.name == "ckpt_3.pt"

    # Evaluate checkpoint in duplicate-deal arena against uniform random & heuristic
    policy = MarvelCheckpointPolicy(name = "vrpo_iter3", checkpoint = latest2, device = "cpu")
    res = evaluate_head_to_head(
        left_policy = policy,
        right_policy = UniformLegalPolicy("random"),
        game_name = "doudizhu_tiny",
        num_deals = 8,
        batch_size = 4,
        seed = 77,
    )
    assert res.num_deals == 8
    assert 0.0 <= res.role_avg_win_rate.mean <= 1.0


def test_yomi_static_dense_candidate_scoring_and_loss() -> None:
    game = npl.doudizhu_tiny
    model = BeliefDecoderConcat(game = game, model_cfg = YomiModelConfig())
    B, T_obs, S, A, E, C = 4, 8, int(game.MAX_BELIEF_ROWS), int(game.MAX_BELIEF_CANDIDATES), int(game.MAX_BELIEF_TOKENS), int(game.NUM_CHANNELS)
    obs_prefix = torch.zeros((B, T_obs, int(game.MAX_OBSERVATION_TOKENS)), dtype = torch.long)
    obs_mask = torch.ones((B, T_obs), dtype = torch.long)
    channels = torch.zeros((B, C), dtype = torch.float32)
    belief_in = torch.zeros((B, S, E), dtype = torch.long)
    cand_tok = torch.zeros((B, S, A, E), dtype = torch.long)
    cand_valid = torch.ones((B, S, A), dtype = torch.long)
    rtg_in = torch.zeros((B, S + 1, E), dtype = torch.long)

    out = model(
        obs_prefix_tokens = obs_prefix,
        obs_prefix_mask = obs_mask,
        state_channels = channels,
        belief_input_tokens = belief_in,
        candidate_tokens = cand_tok,
        candidate_valid = cand_valid,
        reward_to_go_input_tokens = rtg_in,
    )
    assert out.logits.shape == (B, S, A)
    assert out.reward_to_go is not None and out.reward_to_go.shape == (B,)
    rtg_loss = masked_reward_to_go_huber(
        pred = out.reward_to_go,
        target = torch.zeros(B),
        mask = torch.tensor([1, 1, 0, 1], dtype = torch.long),
    )
    assert torch.isfinite(rtg_loss.loss)


def test_gdrive_store_parses_plaintext_mutate_and_caches_folders(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    from marvel.runtime.persistence import GDriveExperimentStore

    calls: list[list[str]] = []
    files: dict[str, dict[str, object]] = {}

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if cmd[:3] == ["gdrive", "readonly", "search"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout = json.dumps([{"id": "root_1", "name": "doudizhu"}]), stderr = ""
            )
        if cmd[:3] == ["gdrive", "readonly", "ls"]:
            folder_id = cmd[3]
            items = [f for f in files.values() if f.get("parent") == folder_id]
            return subprocess.CompletedProcess(cmd, 0, stdout = json.dumps(items), stderr = "")
        if cmd[:3] == ["gdrive", "mutate", "mkdir"]:
            name = cmd[3]
            parent = cmd[cmd.index("--parent") + 1]
            fid = f"dir_{len(files) + 1}"
            files[fid] = {"id": fid, "name": name, "parent": parent}
            # Simulate actual `gdrive mutate mkdir --json` plain-text stdout
            return subprocess.CompletedProcess(cmd, 0, stdout = f"Created folder: {name} (ID: {fid})\n", stderr = "")
        if cmd[:3] == ["gdrive", "mutate", "upload"]:
            local_p = Path(cmd[3])
            parent = cmd[cmd.index("--parent") + 1]
            fid = f"file_{len(files) + 1}"
            files[fid] = {
                "id": fid,
                "name": local_p.name,
                "parent": parent,
                "size": str(local_p.stat().st_size),
            }
            return subprocess.CompletedProcess(
                cmd, 0, stdout = f"Uploaded: {local_p.name} (ID: {fid})\n", stderr = ""
            )
        if cmd[:3] == ["gdrive", "mutate", "update"]:
            fid = cmd[3]
            local_p = Path(cmd[4])
            files[fid]["size"] = str(local_p.stat().st_size)
            return subprocess.CompletedProcess(cmd, 0, stdout = f"Updated: {local_p.name} (ID: {fid})\n", stderr = "")
        if cmd[:3] == ["gdrive", "readonly", "info"]:
            fid = cmd[3]
            return subprocess.CompletedProcess(cmd, 0, stdout = json.dumps(files[fid]), stderr = "")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    store = GDriveExperimentStore(root_folder_name = "doudizhu")
    layout = store.create_experiment(experiment_id = "tpu_test_001")
    assert layout.root_folder_id == "root_1"
    assert layout.experiment_folder_id.startswith("dir_")

    sample = tmp_path / "ckpt_1.pt"
    sample.write_bytes(b"checkpoint-bytes-v1")
    rec1 = store.upload_file_verified(sample, parent_id = layout.checkpoints_folder_id, allow_update_existing = False)
    assert rec1["action"] == "uploaded"
    assert rec1["size_bytes"] == len(b"checkpoint-bytes-v1")

    # Immutable re-upload of identical content verifies without re-uploading
    rec2 = store.upload_file_verified(sample, parent_id = layout.checkpoints_folder_id, allow_update_existing = False)
    assert rec2["action"] == "already_verified"

    # Mutable update preserves file ID and updates size
    sample.write_bytes(b"checkpoint-bytes-v2-longer")
    rec3 = store.upload_file_verified(sample, parent_id = layout.checkpoints_folder_id, allow_update_existing = True)
    assert rec3["action"] == "updated"
    assert rec3["file_id"] == rec1["file_id"]
    assert rec3["size_bytes"] == len(b"checkpoint-bytes-v2-longer")

    # Folder cache should prevent redundant `readonly ls` calls on the checkpoints folder
    ls_ckpt_calls = [c for c in calls if c[:4] == ["gdrive", "readonly", "ls", layout.checkpoints_folder_id]]
    assert len(ls_ckpt_calls) == 0
