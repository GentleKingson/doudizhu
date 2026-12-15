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


def test_no_weight_decay_survives_parameter_replacement_for_tpu_move() -> None:
    """Simulate nn.Module._apply on PrivateUse1/TPU which replaces nn.Parameter instances."""
    cfg = TrainConfig(game_name = "doudizhu_tiny", device = "cpu", use_compile = False)
    agent = Agent(cfg, enable_value_head = True)
    critic = CentralCritic(cfg, output_mode = "qvalue")
    yomi = BeliefDecoderConcat(game = npl.doudizhu_tiny, model_cfg = YomiModelConfig())

    for model in (agent, critic, yomi):
        wd_before, nowd_before, names_before = model._group_params_for_wd()
        # Replace every Parameter with a fresh nn.Parameter (drops parameter-level custom attrs)
        for mod in model.modules():
            for pname, p in list(mod._parameters.items()):
                if p is not None:
                    mod._parameters[pname] = nn.Parameter(p.detach().clone(), requires_grad = p.requires_grad)
        wd_after, nowd_after, names_after = model._group_params_for_wd()
        assert names_after == names_before
        assert len(wd_after) == len(wd_before)
        assert len(nowd_after) == len(nowd_before)
        # Ensure output heads and input projections stay out of Muon/WD
        for forbidden in ("logit_head.weight", "value_head.weight", "state_mlp.0.weight", "action_mlp.0.weight", "candidate_logit_head.weight", "reward_to_go_head.weight"):
            assert forbidden not in names_after


def test_cross_device_optimizer_resume_and_tensor_clip_coef() -> None:
    cfg = TrainConfig(game_name = "doudizhu_tiny", device = "cpu", use_compile = False)
    agent = Agent(cfg, enable_value_head = False)
    opt = agent.configure_optimizer(lr = 4e-4, optimizer = cfg.optimizer)
    # Run one step so state is populated
    for p in agent.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    opt.step()

    # Mutate saved state_dict to mimic a TPU BF16 checkpoint (capturable=True, 0D tensor lr, muon bf16 cast_dtype)
    sd = opt.state_dict()
    for sub in sd["optimizers"].values():
        for g in sub["param_groups"]:
            g["lr"] = torch.tensor(4e-4, dtype = torch.float32)
            if "capturable" in g:
                g["capturable"] = True
            if "cast_dtype" in g:
                g["cast_dtype"] = torch.bfloat16

    agent2 = Agent(cfg, enable_value_head = False)
    opt2 = agent2.configure_optimizer(lr = 4e-4, optimizer = cfg.optimizer)
    opt2.load_state_dict(sd)
    # Must normalize Muon cast_dtype back to float32 on CPU to avoid slow bf16 fallback
    for sub in opt2.optimizers.values():
        for g in sub.param_groups:
            if "cast_dtype" in g:
                assert g["cast_dtype"] == torch.float32
    # Must execute cleanly on CPU without capturable AssertionError
    for p in agent2.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    opt2.step()

    # Verify tensor clip_coef matches float clip_coef exactly
    rollout = _collect_tiny_rollout(batch_size = 4, seed = 17)
    probs = rollout["avail_probs"].float()
    adv = torch.randn(rollout["player_ids"].shape)
    out_f = compute_clipped_pg_loss(rollout, clip_coef = 0.02, avail_probs_new = probs, player_advantage = adv)
    out_t = compute_clipped_pg_loss(
        rollout,
        clip_coef = torch.tensor(0.02, dtype = torch.float32),
        avail_probs_new = probs,
        player_advantage = adv,
    )
    assert torch.allclose(out_f.pg_loss_mean, out_t.pg_loss_mean, atol = 1e-7)
    assert torch.allclose(out_f.clip_frac, out_t.clip_frac, atol = 1e-7)


def _pack_channels_bits(obs_channels: torch.Tensor) -> torch.Tensor:
    """Pack binary {0, 1} obs_channels [..., C] (C % 8 == 0) into uint8 [..., C // 8]."""
    assert obs_channels.shape[-1] % 8 == 0
    bits = obs_channels.to(dtype = torch.uint8).reshape(*obs_channels.shape[:-1], -1, 8)
    shifts = torch.arange(8, dtype = torch.uint8, device = obs_channels.device)
    return (bits << shifts).sum(dim = -1, dtype = torch.int32).to(dtype = torch.uint8)


def test_bitpacked_channels_agent_and_critic_exact_parity() -> None:
    rollout = _collect_tiny_rollout(batch_size = 4, seed = 61)
    # Build packed copy with compact integer dtypes (uint8/int16)
    packed_rollout = rollout.clone()
    packed_rollout["obs_channels"] = _pack_channels_bits(rollout["obs_channels"])
    packed_rollout["obs_tokens"] = rollout["obs_tokens"].to(dtype = torch.uint8)
    packed_rollout["player_ids"] = rollout["player_ids"].to(dtype = torch.int16)
    packed_rollout["action_taken"] = rollout["action_taken"].to(dtype = torch.int16)

    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = False,
        action_encoder_mode = "vocab",
    )
    torch.manual_seed(123)
    agent_a = Agent(cfg, enable_value_head = True)
    agent_b = Agent(cfg, enable_value_head = True)
    agent_b.load_state_dict(agent_a.state_dict())

    out_a = agent_a(rollout = rollout)
    out_b = agent_b(rollout = packed_rollout)
    assert float((out_a.avail_probs - out_b.avail_probs).abs().max().item()) < 1e-6
    assert float((out_a.state_values - out_b.state_values).abs().max().item()) < 1e-6

    (out_a.avail_probs.pow(2).sum() + out_a.state_values.pow(2).sum()).backward()
    (out_b.avail_probs.pow(2).sum() + out_b.state_values.pow(2).sum()).backward()
    for (n, pa), (_, pb) in zip(agent_a.named_parameters(), agent_b.named_parameters()):
        assert pa.grad is not None and pb.grad is not None
        assert float((pa.grad - pb.grad).abs().max().item()) < 1e-5, f"agent grad mismatch on {n}"

    critic_a = CentralCritic(cfg, output_mode = "qvalue")
    critic_b = CentralCritic(cfg, output_mode = "qvalue")
    critic_b.load_state_dict(critic_a.state_dict())
    cq_a = critic_a(rollout = rollout).qvalues
    cq_b = critic_b(rollout = packed_rollout).qvalues
    assert float((cq_a - cq_b).abs().max().item()) < 1e-6


def test_agent_vocab_matmul_vs_embed_fwd_and_bwd_parity() -> None:
    torch.manual_seed(9)
    B, T, A, V, D = 4, 16, 35, 1081, 64
    proj1 = torch.randn(B, T, D, requires_grad = True)
    vocab1 = torch.randn(V, D, requires_grad = True)
    proj2 = proj1.detach().clone().requires_grad_(True)
    vocab2 = vocab1.detach().clone().requires_grad_(True)
    action_ids = torch.randint(0, V, (B, T, A))
    grad_out = torch.randn(B, T, A)

    logits_embed = Agent._score_actions_vocab_embed(proj1, vocab1, action_ids)
    logits_matmul = Agent._score_actions_vocab_matmul(proj2, vocab2, action_ids)
    assert float((logits_embed - logits_matmul).abs().max().item()) < 1e-5

    (logits_embed * grad_out).sum().backward()
    (logits_matmul * grad_out).sum().backward()
    assert float((proj1.grad - proj2.grad).abs().max().item()) < 1e-5
    assert float((vocab1.grad - vocab2.grad).abs().max().item()) < 1e-5


def test_critic_taken_only_training_pair_fwd_and_bwd_exact_parity() -> None:
    from marvel.training.gae import compute_gae_from_value_and_qpred
    from marvel.training.losses import compute_qvalue_loss_from_pred

    rollout = _collect_tiny_rollout(batch_size = 4, seed = 73)
    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = False,
        action_encoder_mode = "vocab",
    )
    torch.manual_seed(42)
    agent = Agent(cfg, enable_value_head = False)
    with torch.no_grad():
        avail_probs_new = agent(rollout = rollout).avail_probs.float()

    critic_ref = CentralCritic(cfg, output_mode = "qvalue")
    critic_fast = CentralCritic(cfg, output_mode = "qvalue")
    critic_fast.load_state_dict(critic_ref.state_dict())

    # Reference path: full [B, T, A, P] qvalues -> compute_gae_from_qvalue -> compute_qvalue_loss
    q_ref = critic_ref(rollout = rollout).qvalues.float()
    with torch.no_grad():
        gae_ref = compute_gae_from_qvalue(
            rollout,
            q_ref,
            avail_probs_new = avail_probs_new,
            discount_gamma = 0.99,
            gae_lambda = 0.95,
        )
    loss_ref = compute_qvalue_loss(
        rollout,
        q_ref,
        qvalue_lbd_true = gae_ref.qvalue_lbd_true,
        qvalue_td1_true = gae_ref.qvalue_td1_true,
    )
    loss_ref.qv_lbd_loss_mean.backward()

    # Fast path: taken-only grad + detached V_pi -> compute_gae_from_value_and_qpred -> compute_qvalue_loss_from_pred
    out_fast = critic_fast(rollout = rollout, avail_probs_for_value = avail_probs_new)
    assert out_fast.qvalues is None
    assert out_fast.taken_qvalues is not None and out_fast.state_values is not None
    assert out_fast.taken_qvalues.requires_grad
    assert not out_fast.state_values.requires_grad
    with torch.no_grad():
        gae_fast = compute_gae_from_value_and_qpred(
            rollout,
            value = out_fast.state_values.float(),
            qvalue_pred = out_fast.taken_qvalues.detach().float(),
            discount_gamma = 0.99,
            gae_lambda = 0.95,
        )
    loss_fast = compute_qvalue_loss_from_pred(
        rollout,
        out_fast.taken_qvalues.float(),
        qvalue_lbd_true = gae_fast.qvalue_lbd_true,
        qvalue_td1_true = gae_fast.qvalue_td1_true,
    )
    loss_fast.qv_lbd_loss_mean.backward()

    assert float((gae_ref.player_advantage - gae_fast.player_advantage).abs().max().item()) < 1e-5
    assert float((gae_ref.qvalue_lbd_true - gae_fast.qvalue_lbd_true).abs().max().item()) < 1e-5
    assert float((gae_ref.qvalue_td1_true - gae_fast.qvalue_td1_true).abs().max().item()) < 1e-5
    assert float((loss_ref.qv_lbd_loss_mean - loss_fast.qv_lbd_loss_mean).abs().item()) < 1e-6
    assert float((loss_ref.qv_td1_loss_mean - loss_fast.qv_td1_loss_mean).abs().item()) < 1e-6

    for (name, p_ref), (_, p_fast) in zip(critic_ref.named_parameters(), critic_fast.named_parameters()):
        if p_ref.grad is None:
            assert p_fast.grad is None, f"Unexpected grad on {name}"
        else:
            assert p_fast.grad is not None, f"Missing grad on {name}"
            diff = float((p_ref.grad - p_fast.grad).abs().max().item())
            assert diff < 1e-5, f"Critic grad mismatch on {name}: max_diff={diff}"


def test_kvcache_prefix_prefill_and_fused_reset_parity() -> None:
    rollout = _collect_tiny_rollout(batch_size = 4, seed = 88)
    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = False,
        action_encoder_mode = "vocab",
    )
    agent = Agent(cfg, enable_value_head = False).eval()
    T = int(cfg.game.MAX_GAME_HORIZON)
    prefix_bucket = min(16, T - 1)
    prefix_lens = torch.tensor([4, 6, 3, 5], dtype = torch.long)
    prefix_td = TensorDict(
        {
            "num_steps": prefix_lens,
            "obs_tokens": rollout["obs_tokens"][:, :prefix_bucket],
        },
        batch_size = [4],
        device = "cpu",
    )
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
        # Static prefix prefill where prefix_bucket < max_past_len
        agent(rollout = prefix_td, use_cache = True, past_key_values = kv, cache_only = True)
        # Step 1 further per env at each env's prefix_len, resetting env 2 inside forward()
        reset_mask = torch.tensor([False, False, True, False], dtype = torch.bool)
        next_t = torch.where(reset_mask, torch.zeros_like(prefix_lens), prefix_lens)
        idx = torch.arange(4)
        step_td = TensorDict(
            {
                "num_steps": torch.ones(4, dtype = torch.long),
                "player_ids": rollout["player_ids"][idx, next_t].unsqueeze(1),
                "obs_tokens": rollout["obs_tokens"][idx, next_t].unsqueeze(1),
                "obs_channels": rollout["obs_channels"][idx, next_t].unsqueeze(1),
                "avail_tokens": rollout["avail_tokens"][idx, next_t].unsqueeze(1),
                "avail_weights": rollout["avail_weights"][idx, next_t].unsqueeze(1),
            },
            batch_size = [4],
            device = "cpu",
        )
        step_out = agent(
            rollout = step_td,
            use_cache = True,
            past_key_values = kv,
            kv_reset_mask = reset_mask,
        ).avail_probs[:, 0]
        expected = full_probs[idx, next_t]
        assert float((step_out - expected).abs().max().item()) < 1e-5


def test_vectorized_compute_gae_from_value_matches_reference_loop() -> None:
    from marvel.training.gae import compute_gae_from_value

    def ref_loop(rollout_td, state_values, gamma, lam):
        num_steps = rollout_td["num_steps"]
        player_ids = rollout_td["player_ids"]
        rewards = rollout_td["rewards"].to(state_values.dtype)
        B, T, P = rewards.shape
        device = rewards.device
        time_range = torch.arange(T, device = device).unsqueeze(0)
        history_mask = time_range < num_steps.unsqueeze(1)
        player_mask = history_mask & (player_ids >= 0)
        hf = history_mask.to(state_values.dtype).unsqueeze(-1)
        rewards = rewards * hf
        state_values = state_values * hf
        adv = torch.zeros((B, T), device = device, dtype = state_values.dtype)
        val_t_out = torch.zeros((B, T), device = device, dtype = state_values.dtype)
        rb = torch.zeros(B, P, device = device, dtype = state_values.dtype)
        dnv = torch.zeros(B, P, device = device, dtype = state_values.dtype)
        gae = torch.zeros(B, P, device = device, dtype = state_values.dtype)
        pr = torch.arange(P, device = device).view(1, P)
        for t in range(T - 1, -1, -1):
            rb = rewards[:, t] + gamma * rb
            dnv = gamma * dnv
            gae = gamma * lam * gae
            ap = player_ids[:, t].unsqueeze(-1)
            am = (ap == pr) & (ap >= 0) & history_mask[:, t].unsqueeze(-1)
            mf = am.to(state_values.dtype)
            delta = rb + dnv - state_values[:, t]
            gae = torch.where(am, delta + gae, gae)
            mg = gae * mf
            adv[:, t] = mg.sum(dim = -1)
            val_t_out[:, t] = ((state_values[:, t] + mg) * mf).sum(dim = -1)
            rb = torch.where(am, torch.zeros_like(rb), rb)
            dnv = torch.where(am, state_values[:, t], dnv)
        pmf = player_mask.to(state_values.dtype)
        return adv * pmf, val_t_out * pmf

    torch.manual_seed(2026)
    B, T, P = 6, 32, 3
    num_steps = torch.tensor([0, 1, 10, 21, 32, 17], dtype = torch.long)
    player_ids = torch.randint(-2, P, (B, T), dtype = torch.long)
    rewards = torch.randn(B, T, P) * 5.0
    state_values = torch.randn(B, T, P) * 3.0
    td = TensorDict(
        {"num_steps": num_steps, "player_ids": player_ids, "rewards": rewards},
        batch_size = [B],
    )
    for gamma in (0.0, 0.5, 0.99, 1.0):
        for lam in (0.0, 0.95, 1.0):
            ref_adv, ref_val = ref_loop(td, state_values, gamma, lam)
            out = compute_gae_from_value(td, state_values, discount_gamma = gamma, gae_lambda = lam)
            assert float((out.player_advantage - ref_adv).abs().max().item()) < 1e-5, (gamma, lam)
            assert float((out.player_state_value - ref_val).abs().max().item()) < 1e-5, (gamma, lam)


def test_cpp_env_batch_step_packed_and_tpu_packet_bit_exact_parity() -> None:
    import numpy as np
    from marvel.model.action_vocab import build_doudizhu_action_vocab, lookup_action_vocab_ids_np

    game = npl.doudizhu_tiny
    vocab = build_doudizhu_action_vocab(game)
    assert vocab is not None
    N = 8
    env_ref = game.EnvBatch(N)
    env_fast = game.EnvBatch(N)
    slot_luts = [t.to(dtype = torch.int32).tolist() for t in vocab.slot_luts]
    strides = [int(s) for s in vocab.strides]
    flat_table = vocab.flat_table.numpy().astype(np.int16)
    env_fast.set_action_vocab_lut(slot_luts, strides, flat_table, int(game.NUM_TOKENS))

    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = False,
        action_encoder_mode = "vocab",
    )
    agent = Agent(cfg, enable_value_head = False).eval()
    T = int(game.MAX_GAME_HORIZON)
    kv_ref = KVCache(
        agent.decoder_n_layers, N * 3, max_ctx_len = T,
        num_heads = agent.decoder.config.num_key_value_heads,
        head_dim = agent.decoder.config.hidden_size // agent.decoder.config.num_attention_heads,
        dtype = torch.float32, device = "cpu", sliding_window = False,
    )
    kv_pkt = KVCache(
        agent.decoder_n_layers, N * 3, max_ctx_len = T,
        num_heads = agent.decoder.config.num_key_value_heads,
        head_dim = agent.decoder.config.hidden_size // agent.decoder.config.num_attention_heads,
        dtype = torch.float32, device = "cpu", sliding_window = False,
    )

    step_ref = env_ref.reset(1234)
    packed = env_fast.reset_packed(
        1234, pack_channels_bits = True, obs_tokens_u8 = True, include_avail_tokens = True, build_tpu_packet = True
    )
    rng = np.random.default_rng(7)
    off_reset = int(game.MAX_AVAILABLE_ACTIONS) * 4 + int(game.MAX_AVAILABLE_ACTIONS) * 2 + 1
    pending_reset = np.zeros(N, dtype = np.uint8)

    for _step in range(25):
        ref_obs = step_ref.observations
        ref_av = step_ref.available_actions
        assert np.array_equal(step_ref.rewards, packed["rewards"])
        assert np.array_equal(step_ref.is_terminal.astype(bool), packed["is_terminal"])
        assert np.array_equal(step_ref.player_ids.astype(np.int16), packed["player_ids"])
        assert np.array_equal(ref_obs.tokens.astype(np.uint8), packed["obs_tokens"])
        assert np.array_equal(ref_av.weights, packed["avail_weights"])
        assert np.array_equal(ref_av.is_commit.astype(bool), packed["avail_is_commit"])
        ref_aids = lookup_action_vocab_ids_np(ref_av.tokens, vocab, int(game.NUM_TOKENS))
        assert np.array_equal(ref_aids, packed["avail_action_ids"])
        unpacked_ch = agent._unpack_obs_channels(torch.from_numpy(packed["obs_channels"]), dtype = torch.uint8).numpy()
        assert np.array_equal(ref_obs.channels.astype(np.uint8), unpacked_ch)

        # Compare Agent.forward(rollout=...) vs Agent.forward(packed_step=...) with fused KV reset
        with torch.no_grad():
            if pending_reset.any():
                kv_ref.reset(torch.from_numpy(pending_reset != 0).repeat_interleave(3))
            td_ref = TensorDict(
                {
                    "num_steps": torch.ones(N, dtype = torch.long),
                    "player_ids": torch.from_numpy(step_ref.player_ids.astype(np.int64)).unsqueeze(1),
                    "obs_tokens": torch.from_numpy(ref_obs.tokens.astype(np.int64)).unsqueeze(1),
                    "obs_channels": torch.from_numpy(ref_obs.channels.astype(np.uint8)).unsqueeze(1),
                    "avail_weights": torch.from_numpy(ref_av.weights).unsqueeze(1),
                    "avail_action_ids": torch.from_numpy(ref_aids).unsqueeze(1),
                },
                batch_size = [N],
            )
            out_ref = agent(rollout = td_ref, use_cache = True, past_key_values = kv_ref).avail_probs
            pkt = packed["tpu_packet"].copy()
            pkt[:, off_reset] = pending_reset
            pending_reset.fill(0)
            out_pkt = agent(
                rollout = None,
                use_cache = True,
                past_key_values = kv_pkt,
                packed_step = torch.from_numpy(pkt),
                packed_num_actions = int(game.MAX_AVAILABLE_ACTIONS),
                packed_obs_tokens = int(game.MAX_OBSERVATION_TOKENS),
                packed_channel_dim = int(game.NUM_CHANNELS) // 8,
            ).avail_probs
            assert float((out_ref - out_pkt).abs().max().item()) < 1e-6

        # Pick legal random action per env
        weights = ref_av.weights
        chosen = np.array([int(rng.choice(np.flatnonzero(weights[i] > 0))) for i in range(N)], dtype = np.int32)
        ref_acts = game.actions_from_np(ref_av.tokens[np.arange(N), chosen])
        step_ref = env_ref.step(ref_acts)
        packed = env_fast.step_packed(
            chosen, pack_channels_bits = True, obs_tokens_u8 = True, include_avail_tokens = True, build_tpu_packet = True
        )
        pending_reset = packed["is_terminal"].astype(np.uint8)


def test_slice_rollout_to_bucket_and_ring_commit_buffer() -> None:
    from marvel.buffer import select_seq_bucket, slice_rollout_to_bucket

    rollout = _collect_tiny_rollout(batch_size = 8, seed = 91)
    T = int(rollout["player_ids"].shape[1])
    max_s = int(rollout["num_steps"].max().item())
    bucket = max_s
    assert select_seq_bucket(rollout["num_steps"], horizon = T, bucket_lens = (bucket,)) == bucket
    sliced = slice_rollout_to_bucket(rollout, horizon = T, bucket_lens = (bucket,))
    assert int(sliced["player_ids"].shape[1]) == bucket
    assert int(sliced["obs_tokens"].shape[1]) == bucket

    # Verify Sampler ring commit buffer wraps cleanly across multiple collect() calls
    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        use_sparse_encoding = False,
        action_encoder_mode = "vocab",
    )
    agent = Agent(cfg, enable_value_head = False).eval()
    sampler = Sampler(
        config = SamplerConfig(
            game = cfg.game,
            device = "cpu",
            rollout_batch_size = 6,
            collect_batch_size = 5,
            env_seed = 11,
            use_action_vocab = True,
        )
    )
    assert sampler._use_packed_env
    for _ in range(4):
        b = sampler.collect(agent_model = agent)
        assert b.batch_size == torch.Size([5])
        assert int(b["num_steps"].min().item()) > 0
        assert "avail_action_ids" in b.keys()
    sampler.close()


def test_train_config_time_budget_and_retention_validation() -> None:
    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        max_train_hours = 1.5,
        max_train_minutes = 30.0,
        max_checkpoints_to_keep = 5,
    )
    assert abs(cfg.max_train_seconds - (1.5 * 3600.0 + 30.0 * 60.0)) < 1e-6
    assert cfg.max_checkpoints_to_keep == 5

    for bad_kwargs in (
        {"max_train_hours": -0.5},
        {"max_train_minutes": -1.0},
        {"checkpoint_minutes": -1.0},
        {"max_checkpoints_to_keep": -1},
    ):
        with pytest.raises(ValueError):
            TrainConfig(game_name = "doudizhu_tiny", device = "cpu", **bad_kwargs)


def test_checkpoint_manager_retention_numeric_sort_and_protection(tmp_path: Path) -> None:
    from marvel.runtime.checkpoints import CheckpointManager

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents = True, exist_ok = True)
    for step in (2, 9, 10, 100):
        (ckpt_dir / f"ckpt_{step}.pt").write_bytes(f"step-{step}".encode())
    pointer = ckpt_dir / "latest_checkpoint.json"
    pointer.write_text('{"iteration": 100}\n', encoding = "utf-8")
    unrelated = ckpt_dir / "notes.txt"
    unrelated.write_text("keep me", encoding = "utf-8")

    # max_to_keep=0 disables pruning
    assert CheckpointManager.prune_old_checkpoints(ckpt_dir, max_to_keep = 0) == []
    assert len(CheckpointManager.list_numbered_checkpoints(ckpt_dir)) == 4

    # max_to_keep=2 keeps newest numerically (10 and 100, NOT lexicographic 2 and 9)
    pruned = CheckpointManager.prune_old_checkpoints(ckpt_dir, max_to_keep = 2)
    assert sorted(p.name for p in pruned) == ["ckpt_2.pt", "ckpt_9.pt"]
    remaining = [p.name for _, p in CheckpointManager.list_numbered_checkpoints(ckpt_dir)]
    assert remaining == ["ckpt_10.pt", "ckpt_100.pt"]
    assert pointer.exists()
    assert unrelated.exists()


def test_vrpo_and_ippo_time_budget_stop_flush_and_retention(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from marvel.runtime.checkpoints import CheckpointManager
    from marvel.training.ippo import IPPOTrainer
    from marvel.training.vrpo import VRPOTrainer
    from marvel.training.workflow import TrainingWorkflow

    # Simulate a deterministic monotonic clock ticking 30s per iteration check:
    # - VRPO: checkpoint_interval=1, max_checkpoints_to_keep=2 -> saves 1,2,3 -> prunes 1 -> keeps [2, 3].
    # - IPPO: checkpoint_interval=2, max_checkpoints_to_keep=1 -> saves 2 periodically, time-budget flushes 3 -> prunes 2 -> keeps [3].
    cases = (
        ("vrpo", VRPOTrainer, 1, 2, [2, 3]),
        ("ippo", IPPOTrainer, 2, 1, [3]),
    )
    orig_enter = TrainingWorkflow.__enter__
    for algo_name, trainer_cls, ckpt_interval, max_keep, expected_kept in cases:
        run_dir = tmp_path / f"{algo_name}_time_budget"
        fake_now = {"t": 1000.0}

        def _fake_elapsed(self) -> float:
            fake_now["t"] += 30.0
            return fake_now["t"] - self._train_start_monotonic

        monkeypatch.setattr(TrainingWorkflow, "elapsed_train_seconds", _fake_elapsed)
        monkeypatch.setattr(
            TrainingWorkflow,
            "__enter__",
            lambda self: (orig_enter(self), setattr(self, "_train_start_monotonic", 1000.0))[0],
        )

        cfg = TrainConfig(
            algo_name = algo_name,
            game_name = "doudizhu_tiny",
            device = "cpu",
            logging_dir = str(run_dir),
            use_compile = False,
            use_sparse_encoding = False,
            action_encoder_mode = "vocab",
            total_iterations = 0,
            max_train_minutes = 1.5,  # 90s -> stops after iter 3 (30, 60, 90)
            checkpoint_interval = ckpt_interval,
            max_checkpoints_to_keep = max_keep,
            rollout_batch_size = 4,
            collect_batch_size = 4,
            mini_batches = 1,
            replay_buffer_scale = 2,
        )
        cfg.ppo.agent_epoch = 1
        cfg.vrpo.aux_epoch = 1
        trainer_cls(cfg).run()

        ckpt_dir = run_dir / "checkpoints"
        kept = [step for step, _ in CheckpointManager.list_numbered_checkpoints(ckpt_dir)]
        assert kept == expected_kept, f"{algo_name}: expected checkpoints {expected_kept}, got {kept}"
        latest_meta = json.loads((ckpt_dir / "latest_checkpoint.json").read_text(encoding = "utf-8"))
        assert int(latest_meta["iteration"]) == 3


def test_gdrive_store_prune_experiment_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    from marvel.runtime.persistence import GDriveExperimentStore

    store = GDriveExperimentStore(root_folder_id = "root123")
    trashed_calls: list[list[str]] = []

    def _fake_run(args: list[str], *, expect_json: bool = True, max_retries: int = 6):
        del expect_json, max_retries
        trashed_calls.append(list(args))
        return {"ok": True}

    monkeypatch.setattr(store, "_run_gdrive", _fake_run)
    manifest = {
        "checkpoints": {
            "ckpt_5.pt": {"file_id": "id_5", "name": "ckpt_5.pt", "sha256": "aaa"},
            "ckpt_10.pt": {"file_id": "id_10", "name": "ckpt_10.pt", "sha256": "bbb"},
            "ckpt_50.pt": {"file_id": "id_50", "name": "ckpt_50.pt", "sha256": "ccc"},
            "ckpt_100.pt": {"file_id": "id_100", "name": "ckpt_100.pt", "sha256": "ddd"},
        }
    }
    store._folder_cache["ckpt_folder"] = {
        k: {"id": v["file_id"], "name": k} for k, v in manifest["checkpoints"].items()
    }

    pruned = store.prune_experiment_checkpoints(
        manifest,
        max_to_keep = 2,
        checkpoints_folder_id = "ckpt_folder",
    )
    assert set(pruned) == {"ckpt_5.pt", "ckpt_10.pt"}
    assert set(manifest["checkpoints"].keys()) == {"ckpt_50.pt", "ckpt_100.pt"}
    assert set(manifest["pruned_checkpoints"].keys()) == {"ckpt_5.pt", "ckpt_10.pt"}
    assert sorted(call for call in trashed_calls) == [
        ["mutate", "trash", "id_10"],
        ["mutate", "trash", "id_5"],
    ]
    assert set(store._folder_cache["ckpt_folder"].keys()) == {"ckpt_50.pt", "ckpt_100.pt"}


def test_orchestrator_budget_and_retention_resolution() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "tpu_orchestrator_mod",
        Path(__file__).resolve().parents[2] / "scripts" / "tpu_orchestrator.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Explicit CLI flags override train_args and drive_keep inherits local_keep by default
    budget, local_k, drive_k, cleaned = mod.resolve_effective_budget_and_retention(
        ["--algo-name", "vrpo", "--max-train-hours", "1", "--max-checkpoints-to-keep", "10"],
        max_train_hours = 23.5,
        max_checkpoints_to_keep = 4,
        drive_max_checkpoints = -1,
    )
    assert abs(budget - 23.5 * 3600.0) < 1e-6
    assert local_k == 4
    assert drive_k == 4
    assert "--max-train-hours" not in cleaned
    assert "--max-train-minutes" not in cleaned
    assert cleaned[-2:] == ["--max-checkpoints-to-keep", "4"]

    # 2. Fallback to train_args after `--` and independent Drive retention override (0 = keep all on Drive)
    budget2, local_k2, drive_k2, cleaned2 = mod.resolve_effective_budget_and_retention(
        ["--algo-name", "vrpo", "--max-train-minutes=90", "--max-checkpoints-to-keep=3"],
        drive_max_checkpoints = 0,
    )
    assert abs(budget2 - 5400.0) < 1e-6
    assert local_k2 == 3
    assert drive_k2 == 0
    assert cleaned2[-2:] == ["--max-checkpoints-to-keep", "3"]


def test_monitor_downsampling_and_static_snapshot_generation(tmp_path: Path) -> None:
    import importlib.util
    import json
    from marvel.runtime.monitor import (
        PRIMARY_METRIC_KEYS,
        build_monitor_site,
        downsample_series,
        update_experiment_snapshot,
    )

    # 1. Extrema-preserving downsampling on 40,000-step (24h+) series with an injected spike
    n = 40000
    steps = list(range(1, n + 1))
    vals = [0.1 + 0.00001 * i for i in range(n)]
    vals[12345] = 9.876  # sharp loss spike that MUST survive downsampling
    vals[25000] = -4.321  # sharp dip that MUST survive downsampling
    ds_steps, ds_vals = downsample_series(steps, vals, max_points = 1500, keep_tail = 16)
    assert len(ds_steps) <= 1500
    assert ds_steps == sorted(ds_steps)
    assert ds_steps[0] == 1
    assert ds_steps[-16:] == steps[-16:]
    assert 9.876 in ds_vals
    assert -4.321 in ds_vals

    # 2. Build full static site + fast incremental live update
    runs_dir = tmp_path / "drive_stage"
    out_dir = tmp_path / "monitor_site"
    exp_a = runs_dir / "tpu_v5e1_exp001_hist"
    (exp_a / "logs").mkdir(parents = True)
    (exp_a / "checkpoints").mkdir(parents = True)
    (exp_a / "launch_config.json").write_text(
        json.dumps({"tpu_type": "v5e1", "session": "s1", "train_args": ["--collect-batch-size", "1024", "--total-iterations", "100"]}),
        encoding = "utf-8",
    )
    (exp_a / "logs" / "train.log").write_text(
        "Training: 1/100 [00:40<1:00:00, 40.00s/step]\n"
        "Training: 10/100 [01:02<03:30,  2.25s/step]\n"
        "Training: 20/100 [01:25<03:00,  2.24s/step]\n",
        encoding = "utf-8",
    )
    csv_lines = ["step,key,value"]
    for s in range(1, 6):
        csv_lines.append(f"{s},agent/kl_unif,{0.05 + 0.01 * s}")
        csv_lines.append(f"{s},agent/kl_ref,0.0005")
        csv_lines.append(f"{s},agent/clip_frac,0.22")
        csv_lines.append(f"{s},critic/qv_lbd_loss,{0.5 - 0.02 * s}")
        csv_lines.append(f"{s},statistics/game_steps_mean,{60.0 - s}")
        csv_lines.append(f"{s},statistics/return0_mean,0.15")
        csv_lines.append(f"{s},statistics/env_steps_total,{s * 80000}")
    (exp_a / "logs" / "metrics.csv").write_text("\n".join(csv_lines) + "\n", encoding = "utf-8")

    idx = build_monitor_site(runs_dir = runs_dir, output_dir = out_dir)
    assert idx["experiment_count"] == 1
    assert (out_dir / "index.html").is_file()
    assert (out_dir / "data" / "index.json").is_file()
    snap_a = json.loads((out_dir / "data" / "experiments" / "tpu_v5e1_exp001_hist.json").read_text(encoding = "utf-8"))
    assert snap_a["summary"]["current_step"] == 5
    assert snap_a["summary"]["games_per_sec"] is not None and snap_a["summary"]["games_per_sec"] > 450.0
    assert set(snap_a["charts"].keys()) == set(PRIMARY_METRIC_KEYS)

    # 3. Incremental live experiment snapshot sorts RUNNING ahead of COMPLETED and records remaining budget
    exp_b = runs_dir / "tpu_v5e1_exp002_live"
    (exp_b / "logs").mkdir(parents = True)
    spec = importlib.util.spec_from_file_location(
        "tpu_orchestrator_mon",
        Path(__file__).resolve().parents[2] / "scripts" / "tpu_orchestrator.py",
    )
    assert spec is not None and spec.loader is not None
    orch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orch)

    live_csv = exp_b / "logs" / "metrics.csv"
    orch.apply_incremental_metrics_chunk(live_csv, chunk = b"step,key,value\n1,agent/kl_unif,0.061\n", reset = True)
    orch.apply_incremental_metrics_chunk(live_csv, chunk = b"2,agent/kl_unif,0.072\n", reset = False)
    snap_b = update_experiment_snapshot(
        exp_dir = exp_b,
        output_dir = out_dir,
        live_state = {
            "status": "RUNNING",
            "session": "doudizhu-live",
            "tpu_type": "v5e1",
            "max_train_seconds": 84600.0,
            "remaining_budget_sec": 72000.0,
            "iter_sec": 2.25,
            "drive_max_checkpoints": 8,
            "heartbeat_at_unix": 1796200000.0,
        },
    )
    assert snap_b["summary"]["status"] == "RUNNING"
    assert snap_b["summary"]["current_step"] == 2
    assert snap_b["summary"]["remaining_budget_sec"] == 72000.0
    assert snap_b["summary"]["checkpoints"]["drive_max_keep"] == 8

    merged_idx = json.loads((out_dir / "data" / "index.json").read_text(encoding = "utf-8"))
    assert merged_idx["experiment_count"] == 2
    assert merged_idx["active_experiment_id"] == "tpu_v5e1_exp002_live"
    assert merged_idx["experiments"][0]["experiment_id"] == "tpu_v5e1_exp002_live"


def test_orchestrator_multi_anchor_opponent_checkpoints_and_probe_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import tyro

    spec = importlib.util.spec_from_file_location(
        "tpu_orchestrator_multi",
        Path(__file__).resolve().parents[2] / "scripts" / "tpu_orchestrator.py",
    )
    assert spec is not None and spec.loader is not None
    orch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orch)

    # 1. Comma-separated and single-path parsing (backward compatible)
    assert orch.parse_opponent_checkpoint_specs(None) == []
    assert orch.parse_opponent_checkpoint_specs(" /a/ckpt0.pt ") == ["/a/ckpt0.pt"]
    assert orch.parse_opponent_checkpoint_specs("/a/ckpt0.pt, /b/ckpt1.pt ,") == [
        "/a/ckpt0.pt",
        "/b/ckpt1.pt",
    ]

    # 2. Staging uploads each anchor to inputs/opponent_anchor_<i>.pt in order
    recorded: list[tuple[str, str]] = []

    def _fake_ensure(*, session, local_or_gdrive, remote_path, local_stage_dir, drive_store):
        del session, local_stage_dir, drive_store
        recorded.append((local_or_gdrive, remote_path))
        return remote_path

    monkeypatch.setattr(orch, "_ensure_remote_input_file", _fake_ensure)

    single_paths = orch.stage_opponent_checkpoints(
        session = "s1",
        opponent_checkpoint = "/local/base.pt",
        remote_run_dir = "/content/doudizhu_runs/exp009",
        local_stage_dir = tmp_path,
        drive_store = None,
    )
    assert single_paths == ["/content/doudizhu_runs/exp009/inputs/opponent_anchor_0.pt"]

    recorded.clear()
    dual_paths = orch.stage_opponent_checkpoints(
        session = "s1",
        opponent_checkpoint = "/local/base.pt,/local/champ.pt",
        remote_run_dir = "/content/doudizhu_runs/exp009",
        local_stage_dir = tmp_path,
        drive_store = None,
    )
    assert dual_paths == [
        "/content/doudizhu_runs/exp009/inputs/opponent_anchor_0.pt",
        "/content/doudizhu_runs/exp009/inputs/opponent_anchor_1.pt",
    ]
    assert recorded == [
        ("/local/base.pt", "/content/doudizhu_runs/exp009/inputs/opponent_anchor_0.pt"),
        ("/local/champ.pt", "/content/doudizhu_runs/exp009/inputs/opponent_anchor_1.pt"),
    ]

    # 3. Multi-value CLI flag stripping + tyro round-trip for dual anchors and probe defaults/flags
    raw_args = [
        "--algo-name", "vrpo",
        "--opponent-pool-checkpoints", "/old/a.pt", "/old/b.pt",
        "--probe-interval", "150",
        "--probe-deals", "512",
        "--probe-batch-size", "256",
        "--probe-seed", "20261202",
    ]
    cleaned = orch._strip_cli_flags(
        raw_args,
        {"--opponent-pool-checkpoints"},
        multi_value_flags = {"--opponent-pool-checkpoints"},
    ) + ["--opponent-pool-checkpoints", *dual_paths, "--max-train-hours", "0"]
    cfg = tyro.cli(TrainConfig, args = cleaned)
    assert cfg.opponent_pool_checkpoints == tuple(dual_paths)
    assert cfg.probe_interval == 150
    assert cfg.probe_deals == 512
    assert cfg.probe_batch_size == 256
    assert cfg.probe_seed == 20261202

    default_cfg = TrainConfig(game_name = "doudizhu_tiny", device = "cpu")
    assert default_cfg.probe_interval == 0
    for bad in ({"probe_interval": -1}, {"probe_deals": 0}, {"probe_batch_size": 0}):
        with pytest.raises(ValueError):
            TrainConfig(game_name = "doudizhu_tiny", device = "cpu", **bad)


def test_packed_h2d_roundtrip_and_slice_storage_offset_zero() -> None:
    from marvel.buffer import (
        pack_tensordict_for_h2d,
        slice_rollout_to_len,
        unpack_tensordict_from_h2d,
    )

    rollout = _collect_tiny_rollout(batch_size = 8, seed = 77)
    rollout["dummy_bool"] = (rollout["player_ids"] >= 0)
    flat_u8, manifest, bs = pack_tensordict_for_h2d(rollout)
    assert flat_u8.dtype == torch.uint8 and flat_u8.dim() == 1
    unpacked = unpack_tensordict_from_h2d(flat_u8, manifest, bs, torch.device("cpu"))
    assert list(unpacked.batch_size) == [8]
    for k in rollout.keys():
        assert unpacked[k].storage_offset() == 0, f"{k} has non-zero storage_offset"
        assert torch.equal(unpacked[k], rollout[k]), f"Bit mismatch on key {k}"

    # Verify slice_rollout_to_len produces storage_offset == 0 even when given a non-zero-offset batch slice (including 1D num_steps)
    T = int(rollout["player_ids"].shape[1])
    sub = rollout[2:6]
    assert sub["num_steps"].storage_offset() != 0
    sliced = slice_rollout_to_len(sub, target_t = max(4, T // 2), horizon = T)
    for k in sliced.keys():
        assert sliced[k].storage_offset() == 0, f"Sliced key {k} kept non-zero storage_offset"
        if rollout[k].dim() >= 2 and int(rollout[k].shape[1]) == T:
            assert int(sliced[k].shape[1]) == max(4, T // 2)
            assert torch.equal(sliced[k], rollout[k][2:6, : max(4, T // 2)])
        else:
            assert torch.equal(sliced[k], rollout[k][2:6])


def test_valid_step_weighted_length_sorted_ga_and_opp_pool_sampling() -> None:
    from types import SimpleNamespace
    from marvel.runtime.opponent_pool import HistoricalOpponentPool
    from marvel.training.vrpo import _compute_game_valid_counts_cpu, _select_static_bucket_for_len

    # 1. Exact per-game valid step counts
    num_steps = torch.tensor([3, 5, 2], dtype = torch.long)
    player_ids = torch.tensor(
        [
            [-1, 0, 1, 2, 0],
            [0, 1, 2, 0, 1],
            [-1, -1, 0, 1, 2],
        ],
        dtype = torch.long,
    )
    seat_mask = torch.tensor(
        [
            [False, True, False, True, True],
            [True, False, True, False, True],
            [False, False, True, True, True],
        ],
        dtype = torch.bool,
    )
    crit_cnt = _compute_game_valid_counts_cpu(num_steps, player_ids, min_pid = -1)
    pol_cnt = _compute_game_valid_counts_cpu(num_steps, player_ids, min_pid = 0)
    pol_sm_cnt = _compute_game_valid_counts_cpu(num_steps, player_ids, seat_mask_cpu = seat_mask, min_pid = 0)
    assert torch.equal(crit_cnt, torch.tensor([3, 5, 2], dtype = torch.long))
    assert torch.equal(pol_cnt, torch.tensor([2, 5, 0], dtype = torch.long))
    assert torch.equal(pol_sm_cnt, torch.tensor([1, 3, 0], dtype = torch.long))
    assert _select_static_bucket_for_len(48, (48, 64, 80, 112), 112) == 48
    assert _select_static_bucket_for_len(65, (48, 64, 80, 112), 112) == 80
    assert _select_static_bucket_for_len(113, (48, 64, 80, 112), 177) == 177

    # 2. Vectorized opponent-pool mixed sampling (exact one-hot at temp=0.0, valid probs at temp=1.0)
    learner_p = torch.tensor([[0.1, 0.7, 0.2], [0.6, 0.4, 0.0]], dtype = torch.float32)
    opp_p = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.9, 0.0]], dtype = torch.float32)
    parsed_stub = {
        "player_ids": torch.tensor([0, 1], dtype = torch.long),
        "avail_weights": torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype = torch.float32),
    }
    learner_is_ll = torch.tensor([True, True], dtype = torch.bool)

    pool_t0 = SimpleNamespace(_opponent_temperature = 0.0, _A = 3, _torch_rng = torch.Generator().manual_seed(123))
    act0, bp0, sm0 = HistoricalOpponentPool._sample_mixed_vectorized(
        pool_t0, learner_p, opp_p, parsed_stub, learner_is_ll
    )
    assert torch.equal(sm0, torch.tensor([True, False], dtype = torch.bool))
    assert int(act0[1].item()) == 1
    assert torch.allclose(bp0[1], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.allclose(bp0[0], learner_p[0])

    pool_t1 = SimpleNamespace(_opponent_temperature = 1.0, _A = 3, _torch_rng = torch.Generator().manual_seed(123))
    act1, bp1, sm1 = HistoricalOpponentPool._sample_mixed_vectorized(
        pool_t1, learner_p, opp_p, parsed_stub, learner_is_ll
    )
    assert torch.equal(sm1, torch.tensor([True, False], dtype = torch.bool))
    assert torch.allclose(bp1[0], learner_p[0])
    assert torch.allclose(bp1[1], opp_p[1])
    assert int(act1[1].item()) in {0, 1}


