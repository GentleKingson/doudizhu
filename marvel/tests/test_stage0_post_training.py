"""Unit tests for Stage 0 post-training infrastructure:
- Streaming lightweight checkpoint extraction from `.pt.gz`
- DouDiZhu mixed win/loss GAE reward shaping
- Role-balanced advantage normalization (Landlord vs Peasant)
- VRPO Critic warmup iterations
- Optional Muon cast_dtype override on TPU resume
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

from marvel.config import ModelConfig, TrainConfig
from marvel.model import Agent, CentralCritic
from marvel.model.tensordict import TensorDict
from marvel.optim.common import normalize_optimizer_for_device
from marvel.runtime.checkpoints import CheckpointState, build_checkpoint_payload_from_state
from marvel.training.gae import compute_gae_from_qvalue, mix_doudizhu_win_rewards
from marvel.training.losses import compute_clipped_pg_loss
from marvel.training.vrpo import VRPOTrainer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from extract_light_checkpoint import extract_light_checkpoint  # noqa: E402


def test_mix_doudizhu_win_rewards_exact_and_immutable() -> None:
    rewards = torch.zeros((2, 4, 3), dtype = torch.float32)
    rewards[0, 3] = torch.tensor([8.0, -4.0, -4.0])  # 2 bombs, landlord wins
    rewards[1, 1] = torch.tensor([-4.0, 2.0, 2.0])   # 1 bomb, peasants win
    before = rewards.clone()

    assert mix_doudizhu_win_rewards(rewards, 0.0) is rewards

    r_half = mix_doudizhu_win_rewards(rewards, 0.5)
    torch.testing.assert_close(r_half[0, 3], torch.tensor([5.0, -2.5, -2.5]))
    torch.testing.assert_close(r_half[1, 1], torch.tensor([-3.0, 1.5, 1.5]))
    torch.testing.assert_close(r_half.sum(dim = -1), torch.zeros((2, 4)))

    r_075 = mix_doudizhu_win_rewards(rewards, 0.75)
    torch.testing.assert_close(r_075[0, 3], torch.tensor([3.5, -1.75, -1.75]))
    torch.testing.assert_close(r_075[1, 1], torch.tensor([-2.5, 1.25, 1.25]))

    r_win = mix_doudizhu_win_rewards(rewards, 1.0)
    torch.testing.assert_close(r_win[0, 3], torch.tensor([2.0, -1.0, -1.0]))
    torch.testing.assert_close(r_win[1, 1], torch.tensor([-2.0, 1.0, 1.0]))

    # Original tensor untouched
    assert torch.equal(rewards, before)

    # Verify GAE consumes rewards_override cleanly
    rollout = TensorDict(
        {
            "num_steps": torch.tensor([4, 2]),
            "player_ids": torch.tensor([[0, 1, 2, 0], [2, 0, -2, -2]]),
            "action_taken": torch.zeros((2, 4), dtype = torch.long),
            "rewards": rewards,
        },
        batch_size = [2],
    )
    qvals = torch.zeros((2, 4, 2, 3))
    probs = torch.full((2, 4, 2), 0.5)
    gae_mixed = compute_gae_from_qvalue(
        rollout,
        qvals,
        avail_probs_new = probs,
        gae_lambda = 1.0,
        rewards_override = r_half,
    )
    torch.testing.assert_close(
        gae_mixed.player_advantage,
        torch.tensor([[5.0, -2.5, -2.5, 5.0], [1.5, -3.0, 0.0, 0.0]]),
        atol = 1e-6,
        rtol = 0.0,
    )
    assert torch.equal(rollout["rewards"], before)


def test_role_balanced_advantage_equalizes_landlord_and_peasant_scales() -> None:
    B, T, A = 4, 4, 3
    player_ids = torch.tensor(
        [
            [0, 1, 2, 0],
            [0, 1, 2, 0],
            [0, 1, 2, 0],
            [0, 1, 2, 0],
        ],
        dtype = torch.long,
    )
    num_steps = torch.full((B,), T, dtype = torch.long)
    action_taken = torch.zeros((B, T), dtype = torch.long)
    avail_weights = torch.ones((B, T, A), dtype = torch.float32)
    avail_probs_ref = torch.full((B, T, A), 1.0 / A, dtype = torch.float32)
    avail_probs_new = avail_probs_ref.clone().requires_grad_(True)

    # Landlord advantages have 2x magnitude vs peasants, matching DouDiZhu's (+2/-1/-1) payoff scale.
    adv = torch.tensor(
        [
            [4.0, -1.0, -1.0, 2.0],
            [-4.0, 1.0, 1.0, -2.0],
            [2.0, -0.5, -0.5, 4.0],
            [-2.0, 0.5, 0.5, -4.0],
        ],
        dtype = torch.float32,
    )
    rollout = TensorDict(
        {
            "num_steps": num_steps,
            "player_ids": player_ids,
            "action_taken": action_taken,
            "avail_weights": avail_weights,
            "avail_probs": avail_probs_ref,
        },
        batch_size = [B],
    )

    out_global = compute_clipped_pg_loss(
        rollout,
        clip_coef = 0.2,
        avail_probs_new = avail_probs_new,
        player_advantage = adv,
        role_balanced_advantage = False,
    )
    grad_global = torch.autograd.grad(out_global.pg_loss_mean, avail_probs_new)[0]
    ll_grad_global = grad_global[player_ids == 0].abs().mean().item()
    pe_grad_global = grad_global[player_ids > 0].abs().mean().item()
    assert ll_grad_global > 3.0 * pe_grad_global

    avail_probs_new2 = avail_probs_ref.clone().requires_grad_(True)
    out_bal = compute_clipped_pg_loss(
        rollout,
        clip_coef = 0.2,
        avail_probs_new = avail_probs_new2,
        player_advantage = adv,
        role_balanced_advantage = True,
    )
    grad_bal = torch.autograd.grad(out_bal.pg_loss_mean, avail_probs_new2)[0]
    ll_grad_bal = grad_bal[player_ids == 0].abs().mean().item()
    pe_grad_bal = grad_bal[player_ids > 0].abs().mean().item()
    assert abs(ll_grad_bal - pe_grad_bal) / max(ll_grad_bal, 1e-8) < 1e-5


def test_vrpo_critic_warmup_freezes_actor_then_unfreezes(tmp_path: Path) -> None:
    cfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = 7,
        logging_dir = str(tmp_path / "warmup_run"),
        total_iterations = 3,
        checkpoint_interval = 1,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_batch_size = 4,
        mini_batches = 2,
        replay_buffer_scale = 2,
        doudizhu_win_reward_weight = 0.5,
        critic_warmup_iterations = 2,
        role_balanced_advantage = True,
        agent_merging_beta = 0.99,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 32,
            feature_dim = 32,
            decoder_layers = 1,
            decoder_heads = 2,
            state_layers = 1,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    cfg.ppo.agent_epoch = 1
    cfg.vrpo.aux_epoch = 1
    cfg.vrpo.replay_buffer_device = "cpu"
    cfg.vrpo.replay_buffer_compact = True

    VRPOTrainer(cfg).run()

    ckpt1 = torch.load(str(tmp_path / "warmup_run" / "checkpoints" / "ckpt_1.pt"), map_location = "cpu")
    ckpt2 = torch.load(str(tmp_path / "warmup_run" / "checkpoints" / "ckpt_2.pt"), map_location = "cpu")
    ckpt3 = torch.load(str(tmp_path / "warmup_run" / "checkpoints" / "ckpt_3.pt"), map_location = "cpu")

    # During warmup (iter 1 & 2), actor weights are identical; critic weights move.
    for k in ckpt1["agent_resume_state_dict"]:
        assert torch.equal(ckpt1["agent_resume_state_dict"][k], ckpt2["agent_resume_state_dict"][k])
    critic_changed_12 = any(
        not torch.equal(ckpt1["critic_state_dict"][k], ckpt2["critic_state_dict"][k])
        for k in ckpt1["critic_state_dict"]
    )
    assert critic_changed_12

    # On iter 3 (after warmup=2), actor weights update.
    actor_changed_23 = any(
        not torch.equal(ckpt2["agent_resume_state_dict"][k], ckpt3["agent_resume_state_dict"][k])
        for k in ckpt2["agent_resume_state_dict"]
    )
    assert actor_changed_23

    # Verify metrics recorded train/critic_warmup flags accurately
    warmup_flags: dict[int, float] = {}
    with (tmp_path / "warmup_run" / "metrics.csv").open(encoding = "utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["key"] == "train/critic_warmup":
                warmup_flags[int(row["step"])] = float(row["value"])
    assert warmup_flags == {1: 1.0, 2: 1.0, 3: 0.0}


def test_stream_extract_light_checkpoint_from_pt_gz(tmp_path: Path) -> None:
    cfg = TrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 32,
            feature_dim = 32,
            decoder_layers = 1,
            decoder_heads = 2,
            state_layers = 1,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    agent_base = Agent(cfg, enable_value_head = False)
    agent_merged = Agent(cfg, enable_value_head = False)
    critic_base = CentralCritic(cfg, output_mode = "qvalue")
    agent_opt = agent_base.configure_optimizer(lr = 4e-4, optimizer = cfg.optimizer)
    critic_opt = critic_base.configure_optimizer(lr = 4e-4, optimizer = cfg.optimizer)
    for p in agent_base.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    agent_opt.step()
    for p in critic_base.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    critic_opt.step()

    state = CheckpointState({
        "agent_resume_state_dict": agent_base,
        "critic_state_dict": critic_base,
        "agent_state_dict": agent_merged,
        "agent_optimizer_state_dict": agent_opt,
        "critic_optimizer_state_dict": critic_opt,
        "iteration": 26411,
        "total_env_steps": 123456,
        "total_game_steps": 65432,
    })
    payload = build_checkpoint_payload_from_state(state)
    # Append simulated bulky CUDA replay & sampler blobs after model/optimizer tensors
    payload["replay_buffer_state_dict"] = {"storage": {"big_blob": torch.zeros((256, 256), dtype = torch.uint8)}}
    payload["sampler_state_dict"] = {"kv": torch.zeros((128, 128), dtype = torch.float32)}
    payload["rng_state"] = {"torch_cpu": torch.get_rng_state()}
    from dataclasses import asdict
    payload["train_config"] = asdict(cfg)

    raw_pt = tmp_path / "full_snapshot.pt"
    gz_pt = tmp_path / "full_snapshot.pt.gz"
    torch.save(payload, str(raw_pt))
    with raw_pt.open("rb") as src, gzip.open(gz_pt, "wb", compresslevel = 1) as dst:
        dst.write(src.read())

    out_pt = tmp_path / "ckpt_26411.pt"
    summary = extract_light_checkpoint(gz_pt, out_pt, verify_load_and_step = True)
    assert summary["verification"]["verified"] is True
    assert summary["verification"]["iteration"] == 26411
    assert set(summary["dropped_keys"]) == {"replay_buffer_state_dict", "sampler_state_dict", "rng_state"}
    assert summary["nan_count"] == 0 and summary["inf_count"] == 0

    reloaded = torch.load(str(out_pt), map_location = "cpu")
    for k, v in payload["agent_resume_state_dict"].items():
        assert torch.equal(reloaded["agent_resume_state_dict"][k], v)
    for k, v in payload["critic_state_dict"].items():
        assert torch.equal(reloaded["critic_state_dict"][k], v)


def test_normalize_optimizer_muon_cast_dtype_override(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = TrainConfig(game_name = "doudizhu_tiny", device = "cpu", use_compile = False)
    agent = Agent(cfg, enable_value_head = False)
    opt = agent.configure_optimizer(lr = 4e-4, optimizer = cfg.optimizer)

    # Simulate TPU normalization with explicit bf16 cast_dtype override
    monkeypatch.setattr("marvel.optim.common.is_tpu_device", lambda _d: True)
    normalize_optimizer_for_device(opt, muon_cast_dtype = torch.bfloat16)
    for group in opt.optimizers["muon"].param_groups:
        assert group["cast_dtype"] == torch.bfloat16
        assert isinstance(group["lr"], torch.Tensor)
    for group in opt.optimizers["adamw"].param_groups:
        assert group["capturable"] is True


def test_yomi_time_budget_auto_resume_and_kagami_single_process_eval(tmp_path: Path) -> None:
    from yomi.config import ModelConfig as YomiModelConfig, TrainConfig as YomiTrainConfig
    from yomi.training.trainer import BeliefTrainer
    from eval_kagami_vs_marvel import evaluate_kagami_vs_marvel

    # 1. Create a tiny MARVEL checkpoint with both Agent and CentralCritic
    mcfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = 11,
        logging_dir = str(tmp_path / "marvel_tiny"),
        total_iterations = 1,
        checkpoint_interval = 1,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_batch_size = 4,
        mini_batches = 2,
        replay_buffer_scale = 2,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 32,
            feature_dim = 32,
            decoder_layers = 1,
            decoder_heads = 2,
            state_layers = 1,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    mcfg.ppo.agent_epoch = 1
    mcfg.vrpo.aux_epoch = 1
    mcfg.vrpo.replay_buffer_device = "cpu"
    VRPOTrainer(mcfg).run()
    marvel_ckpt = tmp_path / "marvel_tiny" / "checkpoints" / "ckpt_1.pt"
    assert marvel_ckpt.is_file()

    # 2. Train Yomi for 1 iter with max_checkpoints_to_keep=2, then auto_resume to iter 2
    yomi_dir = tmp_path / "yomi_tiny"
    ycfg1 = YomiTrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        policy_checkpoint_path = str(marvel_ckpt),
        logging_dir = str(yomi_dir),
        run_name = "yomi_tiny",
        total_iterations = 1,
        checkpoint_interval = 1,
        validation_interval = 1,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_interval = 4,
        collect_warmup_steps = 0,
        use_compile = False,
        max_checkpoints_to_keep = 2,
        model = YomiModelConfig(
            architecture = "v1.3",
            history_dim = 32,
            decoder_layers = 1,
            decoder_heads = 2,
            belief_layers = 1,
            enable_reward_to_go_head = True,
        ),
    )
    BeliefTrainer(ycfg1).run()
    assert (yomi_dir / "checkpoints" / "ckpt_1.pt").is_file()

    ycfg2 = YomiTrainConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        policy_checkpoint_path = str(marvel_ckpt),
        logging_dir = str(yomi_dir),
        run_name = "yomi_tiny",
        auto_resume = True,
        total_iterations = 2,
        checkpoint_interval = 1,
        validation_interval = 1,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_interval = 4,
        collect_warmup_steps = 0,
        use_compile = False,
        model = ycfg1.model,
    )
    BeliefTrainer(ycfg2).run()
    yomi_ckpt = yomi_dir / "checkpoints" / "ckpt_2.pt"
    assert yomi_ckpt.is_file()

    # 3. Run single-process paired eval for BOTH local-subgame and critic-1step!
    for routine in ("local-subgame", "critic-1step"):
        res = evaluate_kagami_vs_marvel(
            policy_checkpoint = marvel_ckpt,
            belief_checkpoint = yomi_ckpt,
            game_name = "doudizhu_tiny",
            device = "cpu",
            routine = routine,
            num_deals = 2,
            batch_size = 2,
            seed = 123,
            search_budget = 2,
            search_floor = 1 if routine == "local-subgame" else None,
            search_beta = 1.0,
        )
        assert res.num_deals == 2
        assert res.search_calls > 0
        assert 0.0 <= res.role_avg_win_rate.mean <= 1.0


def test_joint_distill_scales_architecture_with_dagger_and_resumes_in_vrpo(tmp_path: Path) -> None:
    from marvel.distill import DistillConfig, JointDistillTrainer
    from marvel.eval.arena import MarvelCheckpointPolicy, evaluate_head_to_head

    # 1. Produce a small Teacher checkpoint (history_dim=32, 1L/2H)
    teacher_dir = tmp_path / "teacher"
    tcfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = 21,
        logging_dir = str(teacher_dir),
        total_iterations = 1,
        checkpoint_interval = 1,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_batch_size = 4,
        mini_batches = 2,
        replay_buffer_scale = 2,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 32,
            feature_dim = 32,
            decoder_layers = 1,
            decoder_heads = 2,
            state_layers = 1,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    tcfg.ppo.agent_epoch = 1
    tcfg.vrpo.aux_epoch = 1
    tcfg.vrpo.replay_buffer_device = "cpu"
    VRPOTrainer(tcfg).run()
    teacher_ckpt = teacher_dir / "checkpoints" / "ckpt_1.pt"
    assert teacher_ckpt.is_file()

    # 2. Distill into a LARGER Student architecture (history_dim=64, 2L/4H) with DAgger on iter 2
    distill_dir = tmp_path / "student_distill"
    dcfg = DistillConfig(
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = 22,
        logging_dir = str(distill_dir),
        teacher_checkpoint = str(teacher_ckpt),
        total_iterations = 2,
        checkpoint_interval = 2,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_batch_size = 4,
        mini_batches = 2,
        distill_lr = 1e-3,
        distill_epochs = 1,
        greedy_rollout_every = 1,
        dagger_start_iteration = 2,
        dagger_every = 1,
        agent_merging_beta = 0.0,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 64,
            feature_dim = 64,
            decoder_layers = 2,
            decoder_heads = 4,
            state_layers = 2,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    JointDistillTrainer(dcfg).run()
    student_ckpt = distill_dir / "checkpoints" / "ckpt_2.pt"
    assert student_ckpt.is_file()

    # Verify metrics include policy_kl, critic_huber, critic_mae, and dagger_rollout=1.0 on step 2
    seen_metrics: dict[str, list[float]] = {}
    with (distill_dir / "metrics.csv").open(encoding = "utf-8") as fh:
        for row in csv.DictReader(fh):
            seen_metrics.setdefault(row["key"], []).append(float(row["value"]))
    assert "distill/policy_kl" in seen_metrics
    assert "distill/critic_mae" in seen_metrics
    assert seen_metrics["distill/dagger_rollout"] == [0.0, 1.0]

    # 3. Verify distilled checkpoint loads cleanly into Arena head-to-head vs Teacher
    p_student = MarvelCheckpointPolicy(name = "student", checkpoint = student_ckpt, device = "cpu", action_temp = 0.0)
    p_teacher = MarvelCheckpointPolicy(name = "teacher", checkpoint = teacher_ckpt, device = "cpu", action_temp = 0.0)
    eval_res = evaluate_head_to_head(
        left_policy = p_student,
        right_policy = p_teacher,
        game_name = "doudizhu_tiny",
        num_deals = 4,
        batch_size = 4,
        seed = 99,
    )
    assert eval_res.num_deals == 4

    # 4. Verify distilled checkpoint resumes cleanly into VRPOTrainer with resume_optimizer=False
    vrpo_dir = tmp_path / "student_vrpo"
    vcfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = 23,
        logging_dir = str(vrpo_dir),
        resume_from = str(student_ckpt),
        resume_optimizer = False,
        total_iterations = 3,
        checkpoint_interval = 1,
        param_stats_interval = 10,
        critic_warmup_iterations = 1,
        role_balanced_advantage = True,
        doudizhu_win_reward_weight = 0.5,
        rollout_batch_size = 4,
        collect_batch_size = 4,
        mini_batches = 2,
        replay_buffer_scale = 2,
        model = dcfg.model,
    )
    vcfg.ppo.agent_epoch = 1
    vcfg.vrpo.aux_epoch = 1
    vcfg.vrpo.replay_buffer_device = "cpu"
    VRPOTrainer(vcfg).run()
    assert (vrpo_dir / "checkpoints" / "ckpt_3.pt").is_file()


def test_vrpo_historical_opponent_pool_cross_arch_and_rolling_snapshots(tmp_path: Path) -> None:
    # 1. Create a smaller frozen anchor checkpoint (32/1L)
    anchor_dir = tmp_path / "anchor"
    acfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = 31,
        logging_dir = str(anchor_dir),
        total_iterations = 1,
        checkpoint_interval = 1,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_batch_size = 4,
        mini_batches = 2,
        replay_buffer_scale = 2,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 32,
            feature_dim = 32,
            decoder_layers = 1,
            decoder_heads = 2,
            state_layers = 1,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    acfg.ppo.agent_epoch = 1
    acfg.vrpo.aux_epoch = 1
    acfg.vrpo.replay_buffer_device = "cpu"
    VRPOTrainer(acfg).run()
    anchor_ckpt = anchor_dir / "checkpoints" / "ckpt_1.pt"
    assert anchor_ckpt.is_file()

    # 2. Train a larger model (64/2L) with opponent_pool_prob=1.0 after iter 1 fills replay,
    #    plus rolling snapshots every 1 iter.
    pool_dir = tmp_path / "pool_vrpo"
    pcfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = 32,
        logging_dir = str(pool_dir),
        total_iterations = 3,
        checkpoint_interval = 3,
        param_stats_interval = 10,
        rollout_batch_size = 4,
        collect_batch_size = 4,
        mini_batches = 2,
        replay_buffer_scale = 2,
        role_balanced_advantage = True,
        doudizhu_win_reward_weight = 0.5,
        opponent_pool_prob = 1.0,
        opponent_pool_checkpoints = (str(anchor_ckpt),),
        opponent_pool_snapshot_interval = 1,
        opponent_pool_max_snapshots = 2,
        opponent_pool_batch_size = 2,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 64,
            feature_dim = 64,
            decoder_layers = 2,
            decoder_heads = 4,
            state_layers = 2,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    pcfg.ppo.agent_epoch = 1
    pcfg.vrpo.aux_epoch = 2
    pcfg.vrpo.replay_buffer_device = "cpu"
    VRPOTrainer(pcfg).run()
    assert (pool_dir / "checkpoints" / "ckpt_3.pt").is_file()

    metrics_by_key: dict[str, list[float]] = {}
    with (pool_dir / "metrics.csv").open(encoding = "utf-8") as fh:
        for row in csv.DictReader(fh):
            metrics_by_key.setdefault(row["key"], []).append(float(row["value"]))
    # Iter 1 is self-play (fills replay), iter 2 & 3 use opponent pool!
    assert metrics_by_key["opponent_pool/active"] == [0.0, 1.0, 1.0]
    assert len(metrics_by_key["opponent_pool/role_avg_wp"]) == 2
    assert all(0.0 <= wp <= 1.0 for wp in metrics_by_key["opponent_pool/role_avg_wp"])


def test_batch_precomputed_adv_norm_matches_across_grad_accum_steps(tmp_path: Path) -> None:
    torch.manual_seed(1234)
    B, T, A = 8, 6, 4
    player_ids = torch.tensor(
        [[0, 1, 2, 0, 1, 2] for _ in range(B)],
        dtype = torch.long,
    )
    num_steps = torch.full((B,), T, dtype = torch.long)
    action_taken = torch.randint(0, A, (B, T), dtype = torch.long)
    avail_weights = torch.ones((B, T, A), dtype = torch.float32)
    ref_logits = torch.randn((B, T, A), dtype = torch.float32)
    new_logits = ref_logits + 0.05 * torch.randn((B, T, A), dtype = torch.float32)
    avail_probs_ref = torch.softmax(ref_logits, dim = -1)
    avail_probs_new_base = torch.softmax(new_logits, dim = -1)

    # Deliberately give each 2-sample micro-batch a distinct mean and scale so micro-batch
    # normalization would diverge sharply from whole-batch normalization.
    adv = torch.cat(
        [
            torch.randn((2, T)) * 0.5 + 3.0,
            torch.randn((2, T)) * 2.5 - 2.0,
            torch.randn((2, T)) * 0.2 + 0.5,
            torch.randn((2, T)) * 4.0 - 1.5,
        ],
        dim = 0,
    )
    seat_mask = torch.ones((B, T), dtype = torch.bool)
    seat_mask[:, 0] = False  # verify seat_mask consistency across both modes

    mask_f = seat_mask.to(dtype = torch.float32)
    valid_cnt = mask_f.sum().clamp(min = 1.0)
    global_mean = (adv * mask_f).sum() / valid_cnt
    global_std = torch.sqrt((((adv - global_mean) * mask_f) ** 2).sum() / (mask_f.sum() - 1.0).clamp(min = 1.0))

    rollout = TensorDict(
        {
            "num_steps": num_steps,
            "player_ids": player_ids,
            "action_taken": action_taken,
            "avail_weights": avail_weights,
            "avail_probs": avail_probs_ref,
        },
        batch_size = [B],
    )

    # grad_accum_steps=1 (single full batch)
    probs_ga1 = avail_probs_new_base.clone().detach().requires_grad_(True)
    out_ga1 = compute_clipped_pg_loss(
        rollout,
        clip_coef = 0.05,
        avail_probs_new = probs_ga1,
        player_advantage = adv,
        role_balanced_advantage = False,
        seat_mask = seat_mask,
        adv_norm_mean = global_mean,
        adv_norm_std = global_std,
    )
    out_ga1.pg_loss_mean.backward()
    assert probs_ga1.grad is not None

    # grad_accum_steps=4 (4 micro-batches of 2, using the same precomputed whole-batch stats)
    probs_ga4 = avail_probs_new_base.clone().detach().requires_grad_(True)
    loss_accum = 0.0
    for k in range(4):
        s, e = k * 2, (k + 1) * 2
        out_mb = compute_clipped_pg_loss(
            rollout[s:e],
            clip_coef = 0.05,
            avail_probs_new = probs_ga4[s:e],
            player_advantage = adv[s:e],
            role_balanced_advantage = False,
            seat_mask = seat_mask[s:e],
            adv_norm_mean = global_mean,
            adv_norm_std = global_std,
        )
        torch.testing.assert_close(out_mb.adv_mean, global_mean, atol = 1e-6, rtol = 0.0)
        torch.testing.assert_close(out_mb.adv_std, global_std, atol = 1e-6, rtol = 0.0)
        (out_mb.pg_loss_mean * 0.25).backward()
        loss_accum += float(out_mb.pg_loss_mean.item()) * 0.25
    assert probs_ga4.grad is not None

    assert abs(loss_accum - float(out_ga1.pg_loss_mean.item())) < 1e-6
    torch.testing.assert_close(probs_ga4.grad, probs_ga1.grad, atol = 1e-6, rtol = 1e-5)

    # Confirm backward-compatible None path still normalizes per micro-batch (differs from whole-batch)
    probs_local = avail_probs_new_base.clone().detach().requires_grad_(True)
    for k in range(4):
        s, e = k * 2, (k + 1) * 2
        out_loc = compute_clipped_pg_loss(
            rollout[s:e],
            clip_coef = 0.05,
            avail_probs_new = probs_local[s:e],
            player_advantage = adv[s:e],
            role_balanced_advantage = False,
            seat_mask = seat_mask[s:e],
        )
        (out_loc.pg_loss_mean * 0.25).backward()
    assert probs_local.grad is not None
    assert float((probs_local.grad - probs_ga1.grad).abs().max().item()) > 1e-2

    # End-to-end VRPOTrainer parity: grad_accum_steps=1 vs grad_accum_steps=4 must report identical
    # whole-batch advantage mean/std on the same rollout batch.
    def _run_vrpo(ga_steps: int, tag: str) -> dict[str, float]:
        run_dir = tmp_path / tag
        cfg = TrainConfig(
            algo_name = "vrpo",
            game_name = "doudizhu_tiny",
            device = "cpu",
            use_compile = False,
            seed = 77,
            logging_dir = str(run_dir),
            total_iterations = 1,
            checkpoint_interval = 1,
            param_stats_interval = 10,
            rollout_batch_size = 4,
            collect_batch_size = 8,
            mini_batches = 1,
            grad_accum_steps = ga_steps,
            replay_buffer_scale = 2,
            doudizhu_win_reward_weight = 0.5,
            role_balanced_advantage = False,
            model = ModelConfig(
                architecture = "v1.3",
                history_dim = 32,
                feature_dim = 32,
                decoder_layers = 1,
                decoder_heads = 2,
                state_layers = 1,
                action_layers = 1,
                fuse_layers = 1,
            ),
        )
        cfg.ppo.agent_epoch = 1
        cfg.vrpo.aux_epoch = 1
        cfg.vrpo.replay_buffer_device = "cpu"
        VRPOTrainer(cfg).run()
        out: dict[str, float] = {}
        with (run_dir / "metrics.csv").open(encoding = "utf-8") as fh:
            for row in csv.DictReader(fh):
                out[row["key"]] = float(row["value"])
        return out

    m_ga1 = _run_vrpo(1, "vrpo_ga1")
    m_ga4 = _run_vrpo(4, "vrpo_ga4")
    assert abs(m_ga1["agent_initial/adv_mean"] - m_ga4["agent_initial/adv_mean"]) < 1e-5
    assert abs(m_ga1["agent_initial/adv_std"] - m_ga4["agent_initial/adv_std"]) < 1e-5


def test_opponent_pool_sample_from_probs_zero_temp_returns_exact_onehot() -> None:
    import numpy as np
    from marvel.runtime.opponent_pool import HistoricalOpponentPool

    cfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = 41,
    )
    pool = HistoricalOpponentPool(
        cfg = cfg,
        game = cfg.game,
        device = torch.device("cpu"),
        anchor_checkpoints = (),
        max_rolling_snapshots = 0,
        opponent_temperature = 0.0,
        batch_size = 2,
        seed = 41,
    )

    # Action 0 is illegal (weight=0) despite highest raw prob; legal argmax is action 2.
    probs = np.array([0.90, 0.15, 0.60, 0.25, 0.0], dtype = np.float32)
    weights = np.array([0.0, 1.0, 1.0, 1.0, 0.0], dtype = np.float32)

    chosen, out_p = pool._sample_from_probs(probs, weights, temperature = 0.0)
    assert chosen == 2
    assert out_p.dtype == np.float32
    expected = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype = np.float32)
    np.testing.assert_allclose(out_p, expected, atol = 0.0, rtol = 0.0)

    # Also verify low positive temperature (0.25) sharpens legal distribution cleanly
    chosen_t, out_p_t = pool._sample_from_probs(probs, weights, temperature = 0.25)
    assert chosen_t in (1, 2, 3)
    assert out_p_t.dtype == np.float32
    assert out_p_t[0] == 0.0 and out_p_t[4] == 0.0
    assert abs(float(out_p_t.sum()) - 1.0) < 1e-6
    assert out_p_t[2] > 0.90


def test_opponent_pool_telemetry_split_and_greedy_probe_preserves_matmul_precision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from marvel.eval.arena import MarvelCheckpointPolicy
    from marvel.runtime.opponent_pool import HistoricalOpponentPool

    # 1. Create two frozen anchor checkpoints (small 32/1L + medium 64/2L)
    def _make_anchor(tag: str, hdim: int, layers: int, heads: int, seed: int) -> Path:
        adir = tmp_path / tag
        acfg = TrainConfig(
            algo_name = "vrpo",
            game_name = "doudizhu_tiny",
            device = "cpu",
            use_compile = False,
            seed = seed,
            logging_dir = str(adir),
            total_iterations = 1,
            checkpoint_interval = 1,
            param_stats_interval = 10,
            rollout_batch_size = 4,
            collect_batch_size = 4,
            mini_batches = 2,
            replay_buffer_scale = 2,
            model = ModelConfig(
                architecture = "v1.3",
                history_dim = hdim,
                feature_dim = hdim,
                decoder_layers = layers,
                decoder_heads = heads,
                state_layers = 1,
                action_layers = 1,
                fuse_layers = 1,
            ),
        )
        acfg.ppo.agent_epoch = 1
        acfg.vrpo.aux_epoch = 1
        acfg.vrpo.replay_buffer_device = "cpu"
        VRPOTrainer(acfg).run()
        ckpt = adir / "checkpoints" / "ckpt_1.pt"
        assert ckpt.is_file()
        return ckpt

    anchor0 = _make_anchor("anchor0", 32, 1, 2, seed = 51)
    anchor1 = _make_anchor("anchor1", 64, 2, 4, seed = 52)

    # 2. Directly verify HistoricalOpponentPool.collect() reports opponent_is_anchor accurately
    pool_cfg = TrainConfig(
        algo_name = "vrpo",
        game_name = "doudizhu_tiny",
        device = "cpu",
        use_compile = False,
        seed = 53,
        model = ModelConfig(
            architecture = "v1.3",
            history_dim = 64,
            feature_dim = 64,
            decoder_layers = 2,
            decoder_heads = 4,
            state_layers = 1,
            action_layers = 1,
            fuse_layers = 1,
        ),
    )
    learner = Agent(pool_cfg, enable_value_head = False).eval()
    pool_anchor_only = HistoricalOpponentPool(
        cfg = pool_cfg,
        game = pool_cfg.game,
        device = torch.device("cpu"),
        anchor_checkpoints = (str(anchor0), str(anchor1)),
        max_rolling_snapshots = 0,
        opponent_temperature = 1.0,
        batch_size = 2,
        seed = 53,
    )
    _, _, st_anchor = pool_anchor_only.collect(agent_model = learner, collect_batch_size = 2)
    assert st_anchor["opponent_is_anchor"] is True

    pool_rolling_only = HistoricalOpponentPool(
        cfg = pool_cfg,
        game = pool_cfg.game,
        device = torch.device("cpu"),
        anchor_checkpoints = (),
        max_rolling_snapshots = 2,
        opponent_temperature = 1.0,
        batch_size = 2,
        seed = 54,
    )
    pool_rolling_only.add_snapshot(learner, label = "ema_iter_1")
    _, _, st_rolling = pool_rolling_only.collect(agent_model = learner, collect_batch_size = 2)
    assert st_rolling["opponent_is_anchor"] is False

    # 3. End-to-end VRPOTrainer run verifying:
    #    - source-split opponent_pool/{anchor_wp,anchor_adp,rolling_wp} alongside legacy role_avg_wp
    #    - dual-anchor greedy micro-probe fires at iter = start_iteration + critic_warmup_iters (2) and iter % 2 == 0 (4)
    #    - matmul precision 'high' is strictly restored after MarvelCheckpointPolicy.prepare() mutates it to 'medium'
    orig_prepare = MarvelCheckpointPolicy.prepare
    prepare_calls = {"n": 0}

    def _contaminating_prepare(self, *, batch_size: int, game: Any) -> None:
        prepare_calls["n"] += 1
        torch.set_float32_matmul_precision("medium")
        orig_prepare(self, batch_size = batch_size, game = game)

    monkeypatch.setattr(MarvelCheckpointPolicy, "prepare", _contaminating_prepare)

    # Alternate anchor vs rolling sampling deterministically during VRPO opponent-pool steps
    orig_sample = HistoricalOpponentPool._sample_opponent
    sample_step = {"k": 0}

    def _alternating_sample(self, learner_template: torch.nn.Module):
        sample_step["k"] += 1
        if sample_step["k"] % 2 == 1 or not self._rolling_snapshots:
            return self._anchors[0]
        return orig_sample(self, learner_template) if False else self._sample_rolling_forced(learner_template)

    def _sample_rolling_forced(self, learner_template: torch.nn.Module):
        label, cpu_sd = self._rolling_snapshots[0]
        if self._rolling_runner is None:
            from marvel.runtime.opponent_pool import _PooledPolicyRunner
            opp_agent = Agent(self.cfg, enable_value_head = False).to(self.device).eval()
            for p in opp_agent.parameters():
                p.requires_grad_(False)
            self._rolling_runner = _PooledPolicyRunner(
                name = label,
                agent = opp_agent,
                device = self.device,
                game = self.game,
                amp_dtype = self._amp_dtype,
                use_compile = self._use_compile,
                is_anchor = False,
            )
        self._rolling_runner.base_agent.load_state_dict(cpu_sd, strict = True)
        self._rolling_runner.name = label
        return self._rolling_runner

    monkeypatch.setattr(HistoricalOpponentPool, "_sample_rolling_forced", _sample_rolling_forced, raising = False)
    monkeypatch.setattr(HistoricalOpponentPool, "_sample_opponent", _alternating_sample)

    observed_train_precs: list[str] = []
    orig_agent_forward = Agent.forward

    def _spy_forward(self, *args, **kwargs):
        if self.training:
            observed_train_precs.append(torch.get_float32_matmul_precision())
        return orig_agent_forward(self, *args, **kwargs)

    monkeypatch.setattr(Agent, "forward", _spy_forward)

    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        run_dir = tmp_path / "vrpo_probe_split"
        vcfg = TrainConfig(
            algo_name = "vrpo",
            game_name = "doudizhu_tiny",
            device = "cpu",
            use_compile = False,
            tpu_matmul_precision = "high",
            seed = 55,
            logging_dir = str(run_dir),
            total_iterations = 4,
            checkpoint_interval = 4,
            param_stats_interval = 10,
            critic_warmup_iterations = 1,
            rollout_batch_size = 4,
            collect_batch_size = 4,
            mini_batches = 2,
            replay_buffer_scale = 2,
            doudizhu_win_reward_weight = 0.5,
            agent_merging_beta = 0.99,
            opponent_pool_prob = 1.0,
            opponent_pool_checkpoints = (str(anchor0), str(anchor1)),
            opponent_pool_snapshot_interval = 2,
            opponent_pool_max_snapshots = 4,
            opponent_pool_temperature = 1.0,
            opponent_pool_batch_size = 2,
            probe_interval = 2,
            probe_deals = 2,
            probe_batch_size = 2,
            probe_seed = 20261202,
            model = pool_cfg.model,
        )
        vcfg.ppo.agent_epoch = 1
        vcfg.vrpo.aux_epoch = 1
        vcfg.vrpo.replay_buffer_device = "cpu"
        VRPOTrainer(vcfg).run()

        assert torch.get_float32_matmul_precision() == "high"
        assert prepare_calls["n"] > 0
        assert observed_train_precs and all(p == "high" for p in observed_train_precs)

        rows_by_key: dict[str, list[tuple[int, float]]] = {}
        with (run_dir / "metrics.csv").open(encoding = "utf-8") as fh:
            for row in csv.DictReader(fh):
                rows_by_key.setdefault(row["key"], []).append((int(row["step"]), float(row["value"])))

        # Iter 1 is critic warmup (fills replay); iter 2 (anchor), iter 3 (rolling after iter 2 snap), iter 4 (anchor)
        assert [s for s, _ in rows_by_key["opponent_pool/role_avg_wp"]] == [2, 3, 4]
        assert [s for s, _ in rows_by_key["opponent_pool/anchor_wp"]] == [2, 4]
        assert [s for s, _ in rows_by_key["opponent_pool/anchor_adp"]] == [2, 4]
        assert [s for s, _ in rows_by_key["opponent_pool/rolling_wp"]] == [3]

        # Probe runs on iter 2 (first post-warmup baseline: 1 + 1 = 2) and iter 4 (4 % 2 == 0)
        for idx in (0, 1):
            for suffix in ("wp", "adp", "ll_wp", "pe_wp"):
                key = f"probe/anchor{idx}_{suffix}"
                assert key in rows_by_key, f"Missing probe metric {key}"
                assert [s for s, _ in rows_by_key[key]] == [2, 4]
                if suffix.endswith("wp"):
                    assert all(0.0 <= v <= 1.0 for _, v in rows_by_key[key])
    finally:
        torch.set_float32_matmul_precision(prev_prec)



