from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from marvel.buffer import (
    BufferConfig,
    TrajectoryBuffer,
    pack_tensordict_for_h2d,
    select_dynamic_seq_len,
    select_seq_bucket,
    slice_rollout_dynamic,
    slice_rollout_to_bucket,
    slice_rollout_to_len,
    supports_bitpacked_channels,
    trajectory_field_specs,
    unpack_tensordict_from_h2d,
)
from marvel.config import TrainConfig
from marvel.device import autocast_context, is_tpu_device, resolve_device
from marvel.model import Agent, CentralCritic
from marvel.optim.common import ExponentialMovingAverageUpdater, apply_learning_rate
from marvel.runtime.checkpoints import CheckpointManager, CheckpointState, CheckpointStore
from marvel.runtime.opponent_pool import HistoricalOpponentPool
from marvel.runtime.persistence import GracefulStopGuard
from marvel.training.gae import (
    compute_gae_from_qvalue,
    compute_gae_from_value_and_qpred,
    mix_doudizhu_win_rewards,
)
from marvel.training.losses import (
    compute_clipped_pg_loss,
    compute_qvalue_loss_from_pred,
)
from marvel.training.trainer import AlgorithmTrainer
from marvel.utils import get_game_attr


def _ddp_sync_context(model: torch.nn.Module, *, should_sync: bool):
    if should_sync:
        return nullcontext()
    no_sync = getattr(model, "no_sync", None)
    return no_sync() if callable(no_sync) else nullcontext()


def _unwrap_ddp_only(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DDP) else model


def _compute_game_valid_counts_cpu(
    num_steps_cpu: torch.Tensor,
    player_ids_cpu: torch.Tensor,
    seat_mask_cpu: torch.Tensor | None = None,
    *,
    min_pid: int = 0,
) -> torch.Tensor:
    """Compute exact per-game valid timestep counts on CPU for valid-step-weighted grad accumulation."""
    ns = num_steps_cpu.to(dtype = torch.long, device = "cpu")
    pids = player_ids_cpu.to(device = "cpu")
    T_src = int(pids.shape[1])
    t_range = torch.arange(T_src, dtype = torch.long).unsqueeze(0)
    mask = (t_range < ns.unsqueeze(1)) & (pids >= int(min_pid))
    if seat_mask_cpu is not None:
        sm = seat_mask_cpu.to(dtype = torch.bool, device = "cpu")
        if int(sm.shape[1]) > T_src:
            sm = sm[:, :T_src]
        mask = mask & sm
    return mask.sum(dim = 1).to(dtype = torch.float32)


def _select_static_bucket_for_len(
    max_len: int,
    seq_buckets: tuple[int, ...],
    max_t: int,
) -> int:
    """Return the smallest bucket in *seq_buckets* >= *max_len*, capped by *max_t*."""
    cap = int(max_t)
    ml = int(max_len)
    for b in seq_buckets:
        bi = int(b)
        if bi >= ml:
            return min(bi, cap)
    return cap


class VRPOTrainer(AlgorithmTrainer):
    def run(self) -> None:
        cfg = self.cfg
        runtime = self._make_runtime()
        self._set_seed(runtime)
        game = cfg.game
        rollout_buffer_device = resolve_device(cfg.vrpo.replay_buffer_device, allow_fallback = True)
        amp_dtype = getattr(cfg, "amp_dtype", "none")
        chunked_critic = bool(getattr(cfg, "chunked_critic_eval", True))
        compact_replay = bool(getattr(cfg.vrpo, "replay_buffer_compact", False))
        on_tpu = is_tpu_device(runtime.device)
        on_cuda = runtime.device.type == "cuda"
        T_horizon = int(get_game_attr(game, "max_game_horizon"))
        use_cuda_static_buckets = on_cuda and bool(getattr(cfg, "use_compile", False)) and (not bool(getattr(cfg, "compile_dynamic_shapes", False)))
        seq_buckets = tuple(sorted({int(b) for b in getattr(cfg, "tpu_seq_buckets", (128,)) if int(b) > 0})) if (on_tpu or use_cuda_static_buckets) else ()
        use_tpu_len_buckets_critic = on_tpu and len(seq_buckets) > 1
        use_tpu_len_buckets_policy = use_tpu_len_buckets_critic and (not bool(getattr(cfg, "role_balanced_advantage", False)))
        cuda_dynamic_slice = bool(getattr(cfg, "cuda_dynamic_seq_slice", True)) and on_cuda and (not seq_buckets)
        dynamic_slice_align = 8
        local_collect_batch_size = max(1, int(cfg.collect_batch_size) // max(int(runtime.world_size), 1))
        grad_accum_steps = max(1, int(getattr(cfg, "grad_accum_steps", 1)))
        lazy_zero_beta_ema = float(cfg.agent_merging_beta) == 0.0
        win_reward_weight = float(getattr(cfg, "doudizhu_win_reward_weight", 0.0) or 0.0)
        if not (0.0 <= win_reward_weight <= 1.0):
            raise ValueError(f"doudizhu_win_reward_weight must be in [0.0, 1.0]; got {win_reward_weight}.")
        if win_reward_weight > 0.0 and not str(cfg.game_identifier).startswith("DouDiZhu"):
            raise ValueError("doudizhu_win_reward_weight requires a DouDiZhu game.")
        critic_warmup_iters = max(0, int(getattr(cfg, "critic_warmup_iterations", 0) or 0))
        role_balanced_adv = bool(getattr(cfg, "role_balanced_advantage", False))
        trainable_role = str(getattr(cfg, "trainable_role", "all") or "all").strip().lower()
        if trainable_role not in {"all", "landlord", "peasant"}:
            raise ValueError(f"Unsupported trainable_role '{trainable_role}'.")
        kl_anchor_ckpt = getattr(cfg, "kl_anchor_checkpoint", None)
        kl_anchor_coef = float(getattr(cfg, "kl_anchor_coef", 0.0) or 0.0)
        use_kl_anchor = bool(kl_anchor_ckpt) and kl_anchor_coef > 0.0
        opp_pool_prob = float(getattr(cfg, "opponent_pool_prob", 0.0) or 0.0)
        opp_pool_ckpts = tuple(getattr(cfg, "opponent_pool_checkpoints", ()) or ())
        opp_pool_snap_interval = max(0, int(getattr(cfg, "opponent_pool_snapshot_interval", 0) or 0))
        opp_pool_max_snaps = max(0, int(getattr(cfg, "opponent_pool_max_snapshots", 8) or 0))
        opp_pool_temp = float(getattr(cfg, "opponent_pool_temperature", 0.0) or 0.0)
        opp_pool_batch = max(1, int(getattr(cfg, "opponent_pool_batch_size", 256) or 256))
        use_opp_pool = opp_pool_prob > 0.0 and (bool(opp_pool_ckpts) or opp_pool_snap_interval > 0)
        probe_interval = max(0, int(getattr(cfg, "probe_interval", 0) or 0))
        probe_deals = max(1, int(getattr(cfg, "probe_deals", 512) or 512))
        probe_batch_size = max(1, int(getattr(cfg, "probe_batch_size", 256) or 256))
        probe_seed = int(getattr(cfg, "probe_seed", 20261202))

        with runtime:
            agent_model_base = Agent(cfg, enable_value_head = False).to(runtime.device)
            critic_model_base = CentralCritic(cfg, output_mode = "qvalue").to(runtime.device)
            agent_model_merged = Agent(cfg, enable_value_head = False).to(runtime.device)
            agent_model_merge_updater = ExponentialMovingAverageUpdater(
                model = agent_model_base,
                merged_model = agent_model_merged,
                beta = cfg.agent_merging_beta,
            )

            agent_optimizer = agent_model_base.configure_optimizer(lr = cfg.ppo.base_lr, optimizer = cfg.optimizer)
            critic_optimizer = critic_model_base.configure_optimizer(lr = cfg.vrpo.base_lr, optimizer = cfg.optimizer)

            state = CheckpointState({
                "agent_resume_state_dict": agent_model_base,
                "critic_state_dict": critic_model_base,
                "agent_state_dict": agent_model_merged,
                "agent_optimizer_state_dict": agent_optimizer,
                "critic_optimizer_state_dict": critic_optimizer,
                "iteration": 0,
                "total_env_steps": 0,
                "total_game_steps": 0,
            })
            runtime.resume(state)
            agent_model_merge_updater.set_reference_iteration(state.iteration)

            agent_model = runtime.prepare(agent_model_base)
            critic_model = runtime.prepare(critic_model_base)
            agent_infer_model = _unwrap_ddp_only(agent_model)
            critic_infer_model = _unwrap_ddp_only(critic_model)

            kl_anchor_agent_base: Agent | None = None
            kl_anchor_infer_model: Any | None = None
            if use_kl_anchor:
                anchor_path = CheckpointStore.resolve_checkpoint_file_path(str(kl_anchor_ckpt))
                kl_anchor_agent_base = CheckpointManager.load_model_from_checkpoint(
                    anchor_path,
                    model_cls = Agent,
                    device = runtime.device,
                    checkpoint_state_key = "agent_state_dict",
                    eval_mode = True,
                    freeze_parameters = True,
                )
                if bool(getattr(cfg, "use_compile", False)) and on_tpu:
                    kl_anchor_infer_model = torch.compile(kl_anchor_agent_base, backend = "tpu", dynamic = False)
                else:
                    kl_anchor_infer_model = kl_anchor_agent_base

            opponent_pool: HistoricalOpponentPool | None = None
            opp_pool_rng: torch.Generator | None = None
            if use_opp_pool:
                opponent_pool = HistoricalOpponentPool(
                    cfg = cfg,
                    game = game,
                    device = runtime.device,
                    anchor_checkpoints = opp_pool_ckpts,
                    max_rolling_snapshots = opp_pool_max_snaps,
                    opponent_temperature = opp_pool_temp,
                    batch_size = min(opp_pool_batch, local_collect_batch_size),
                    seed = int(cfg.seed) + 17 * (int(runtime.rank) + 1),
                )
                opp_pool_rng = torch.Generator(device = "cpu")
                opp_pool_rng.manual_seed(int(cfg.seed) + 91823)

            probe_learner_policy: Any | None = None
            probe_anchor_policies: list[Any] | None = None

            def _run_greedy_anchor_probe(cur_iter: int) -> dict[str, float]:
                nonlocal probe_learner_policy, probe_anchor_policies
                from marvel.eval.arena import MarvelCheckpointPolicy, evaluate_head_to_head

                prev_matmul_prec = torch.get_float32_matmul_precision()
                was_merged_training = bool(agent_model_merged.training)
                probe_metrics: dict[str, float] = {}
                try:
                    use_probe_compile = bool(getattr(cfg, "use_compile", False)) and on_tpu
                    if probe_anchor_policies is None:
                        anchor_pols: list[Any] = []
                        if opponent_pool is not None and opponent_pool._anchors:
                            for idx, anchor_runner in enumerate(opponent_pool._anchors):
                                anchor_pols.append(
                                    MarvelCheckpointPolicy(
                                        name = f"anchor{idx}",
                                        agent = anchor_runner.base_agent,
                                        device = runtime.device,
                                        action_temp = 0.0,
                                        amp_dtype = "none",
                                        use_compile = use_probe_compile,
                                    )
                                )
                        else:
                            for idx, raw_ckpt in enumerate(opp_pool_ckpts):
                                ckpt_str = str(raw_ckpt).strip()
                                if not ckpt_str:
                                    continue
                                anchor_pols.append(
                                    MarvelCheckpointPolicy(
                                        name = f"anchor{idx}",
                                        checkpoint = ckpt_str,
                                        device = runtime.device,
                                        action_temp = 0.0,
                                        amp_dtype = "none",
                                        use_compile = use_probe_compile,
                                    )
                                )
                        probe_anchor_policies = anchor_pols

                    if not probe_anchor_policies:
                        return probe_metrics

                    if probe_learner_policy is None:
                        probe_learner_policy = MarvelCheckpointPolicy(
                            name = "learner_ema",
                            agent = agent_model_merged,
                            device = runtime.device,
                            action_temp = 0.0,
                            amp_dtype = "none",
                            use_compile = use_probe_compile,
                        )
                    else:
                        agent_model_merged.eval()

                    eff_batch = min(probe_batch_size, probe_deals)
                    for idx, anchor_pol in enumerate(probe_anchor_policies):
                        res = evaluate_head_to_head(
                            left_policy = probe_learner_policy,
                            right_policy = anchor_pol,
                            game_name = cfg.game_name,
                            num_deals = probe_deals,
                            batch_size = eff_batch,
                            seed = probe_seed,
                        )
                        probe_metrics[f"probe/anchor{idx}_wp"] = float(res.role_avg_win_rate.mean)
                        probe_metrics[f"probe/anchor{idx}_adp"] = float(res.role_avg_avg_gain.mean)
                        probe_metrics[f"probe/anchor{idx}_ll_wp"] = float(res.as_landlord_win_rate.mean)
                        probe_metrics[f"probe/anchor{idx}_pe_wp"] = float(res.as_peasants_win_rate.mean)
                        print(
                            f"[Probe iter={cur_iter}] anchor{idx}: "
                            f"WP={res.role_avg_win_rate.mean:.4f}±{res.role_avg_win_rate.ci95:.4f} "
                            f"ADP={res.role_avg_avg_gain.mean:+.4f}±{res.role_avg_avg_gain.ci95:.4f} "
                            f"LL={res.as_landlord_win_rate.mean:.4f} PE={res.as_peasants_win_rate.mean:.4f} "
                            f"({res.elapsed_sec:.1f}s)",
                            flush = True,
                        )
                finally:
                    if probe_learner_policy is not None:
                        probe_learner_policy.close()
                    if probe_anchor_policies:
                        for ap in probe_anchor_policies:
                            ap.close()
                    if hasattr(agent_model_merged, "clear_action_vocab_cache"):
                        agent_model_merged.clear_action_vocab_cache()
                    agent_model_merged.train(was_merged_training)
                    target_prec = (
                        str(getattr(cfg, "tpu_matmul_precision", "") or "").strip().lower()
                        if on_tpu
                        else ""
                    )
                    restore_prec = (
                        target_prec if target_prec in {"medium", "high", "highest"} else prev_matmul_prec
                    )
                    if restore_prec in {"medium", "high", "highest"}:
                        torch.set_float32_matmul_precision(restore_prec)
                return probe_metrics

            compile_step = (
                bool(getattr(cfg, "use_compile", False))
                and bool(getattr(cfg, "compile_train_step", True))
                and (on_tpu or on_cuda)
            )
            agent_params = list(agent_model_base.parameters())
            critic_params = list(critic_model_base.parameters())

            def _agent_clip_and_step() -> None:
                nn.utils.clip_grad_norm_(agent_params, cfg.optimizer.grad_max_norm)
                agent_optimizer.step()

            def _critic_clip_and_step() -> None:
                nn.utils.clip_grad_norm_(critic_params, cfg.optimizer.grad_max_norm)
                critic_optimizer.step()

            def _policy_post_fwd(
                mb_rollout,
                mb_qvalues,
                mb_avail_probs_new,
                clip_t,
                reg_t,
                seat_mask = None,
                adv_norm_mean = None,
                adv_norm_std = None,
                mb_valid_total = None,
                anchor_probs = None,
                anchor_coef_t = None,
            ):
                gae_rewards = (
                    mix_doudizhu_win_rewards(mb_rollout["rewards"], win_reward_weight)
                    if win_reward_weight > 0.0
                    else None
                )
                avail_probs_for_v = (
                    torch.where(
                        seat_mask.unsqueeze(-1),
                        mb_avail_probs_new.detach(),
                        mb_rollout["avail_probs"].to(dtype = mb_avail_probs_new.dtype),
                    )
                    if seat_mask is not None
                    else mb_avail_probs_new.detach()
                )
                mb_gae = compute_gae_from_qvalue(
                    mb_rollout,
                    mb_qvalues.detach(),
                    avail_probs_new = avail_probs_for_v,
                    discount_gamma = cfg.discount_gamma,
                    gae_lambda = cfg.ppo.gae_lambda,
                    rewards_override = gae_rewards,
                )
                pg_loss = compute_clipped_pg_loss(
                    mb_rollout,
                    clip_coef = clip_t,
                    avail_probs_new = mb_avail_probs_new,
                    player_advantage = mb_gae.player_advantage.detach(),
                    role_balanced_advantage = role_balanced_adv,
                    seat_mask = seat_mask,
                    adv_norm_mean = adv_norm_mean,
                    adv_norm_std = adv_norm_std,
                    anchor_probs = anchor_probs,
                )
                total_loss = pg_loss.pg_loss_mean + reg_t * pg_loss.kl_unif_mean
                if pg_loss.kl_anchor_mean is not None and anchor_coef_t is not None:
                    total_loss = total_loss + anchor_coef_t * pg_loss.kl_anchor_mean
                if mb_valid_total is not None:
                    p_ids = mb_rollout["player_ids"]
                    n_st = mb_rollout["num_steps"]
                    t_r = torch.arange(p_ids.shape[1], device = p_ids.device).unsqueeze(0)
                    pm = (t_r < n_st.unsqueeze(1)) & (p_ids >= 0)
                    if seat_mask is not None:
                        pm = pm & seat_mask.to(dtype = torch.bool, device = p_ids.device)
                    local_valid = pm.to(dtype = total_loss.dtype).sum()
                    total_loss = total_loss * (local_valid / mb_valid_total.clamp(min = 1.0))
                return (
                    total_loss,
                    pg_loss.pg_loss_mean.detach(),
                    pg_loss.kl_unif_mean.detach(),
                    pg_loss.kl_ref_mean.detach(),
                    pg_loss.clip_frac.detach(),
                    pg_loss.adv_mean.detach(),
                    pg_loss.adv_std.detach(),
                )

            def _chunk_adv_moments(chunk_rollout, chunk_qvalues, chunk_seat_mask = None):
                gae_rewards = (
                    mix_doudizhu_win_rewards(chunk_rollout["rewards"], win_reward_weight)
                    if win_reward_weight > 0.0
                    else None
                )
                chunk_gae = compute_gae_from_qvalue(
                    chunk_rollout,
                    chunk_qvalues.detach(),
                    avail_probs_new = chunk_rollout["avail_probs"].to(dtype = chunk_qvalues.dtype),
                    discount_gamma = cfg.discount_gamma,
                    gae_lambda = cfg.ppo.gae_lambda,
                    rewards_override = gae_rewards,
                )
                player_ids = chunk_rollout["player_ids"]
                num_steps = chunk_rollout["num_steps"]
                T_c = player_ids.shape[1]
                time_range = torch.arange(T_c, device = player_ids.device).unsqueeze(0)
                player_mask = (time_range < num_steps.unsqueeze(1)) & (player_ids >= 0)
                if chunk_seat_mask is not None:
                    player_mask = player_mask & chunk_seat_mask.to(dtype = torch.bool, device = player_ids.device)
                mask_f = player_mask.to(dtype = torch.float32)
                adv_f = chunk_gae.player_advantage.to(dtype = torch.float32)
                c_cnt = mask_f.sum()
                c_mean = (adv_f * mask_f).sum() / c_cnt.clamp(min = 1.0)
                c_cent = (adv_f - c_mean) * mask_f
                c_m2 = (c_cent * c_cent).sum()
                return c_cnt, c_mean, c_m2

            def _critic_post_fwd(mb_rollout, mb_taken_qvalues, mb_state_value_pi, mb_valid_total = None):
                gae_rewards = (
                    mix_doudizhu_win_rewards(mb_rollout["rewards"], win_reward_weight)
                    if win_reward_weight > 0.0
                    else None
                )
                mb_gae = compute_gae_from_value_and_qpred(
                    mb_rollout,
                    value = mb_state_value_pi.detach(),
                    qvalue_pred = mb_taken_qvalues.detach(),
                    discount_gamma = cfg.discount_gamma,
                    gae_lambda = cfg.vrpo.gae_lambda,
                    rewards_override = gae_rewards,
                )
                qvalue_loss = compute_qvalue_loss_from_pred(
                    mb_rollout,
                    mb_taken_qvalues,
                    qvalue_lbd_true = mb_gae.qvalue_lbd_true.detach(),
                    qvalue_td1_true = mb_gae.qvalue_td1_true.detach(),
                )
                qv_lbd = qvalue_loss.qv_lbd_loss_mean
                if mb_valid_total is not None:
                    p_ids = mb_rollout["player_ids"]
                    n_st = mb_rollout["num_steps"]
                    t_r = torch.arange(p_ids.shape[1], device = p_ids.device).unsqueeze(0)
                    tm = (t_r < n_st.unsqueeze(1)) & (p_ids >= -1)
                    local_valid = tm.to(dtype = qv_lbd.dtype).sum()
                    qv_lbd = qv_lbd * (local_valid / mb_valid_total.clamp(min = 1.0))
                return (
                    qv_lbd,
                    qvalue_loss.qv_lbd_loss_mean.detach(),
                    qvalue_loss.qv_td1_loss_mean.detach(),
                )

            if compile_step and on_tpu:
                agent_clip_and_step = torch.compile(_agent_clip_and_step, backend = "tpu", dynamic = False)
                critic_clip_and_step = torch.compile(_critic_clip_and_step, backend = "tpu", dynamic = False)
                policy_post_fwd_fn = torch.compile(_policy_post_fwd, backend = "tpu", dynamic = False)
                chunk_adv_moments_fn = torch.compile(_chunk_adv_moments, backend = "tpu", dynamic = False)
                critic_post_fwd_fn = torch.compile(_critic_post_fwd, backend = "tpu", dynamic = False)
            elif compile_step and on_cuda:
                # Keep optimizer clip+step eager on CUDA (AdamW uses fused=True; Muon batches GEMMs by shape)
                # while fusing elementwise GAE/PPO/Huber kernels via Inductor.
                cuda_dyn = not bool(seq_buckets)
                agent_clip_and_step = _agent_clip_and_step
                critic_clip_and_step = _critic_clip_and_step
                policy_post_fwd_fn = torch.compile(_policy_post_fwd, backend = "inductor", dynamic = cuda_dyn)
                chunk_adv_moments_fn = torch.compile(_chunk_adv_moments, backend = "inductor", dynamic = cuda_dyn)
                critic_post_fwd_fn = torch.compile(_critic_post_fwd, backend = "inductor", dynamic = cuda_dyn)
            else:
                agent_clip_and_step = _agent_clip_and_step
                critic_clip_and_step = _critic_clip_and_step
                policy_post_fwd_fn = _policy_post_fwd
                chunk_adv_moments_fn = _chunk_adv_moments
                critic_post_fwd_fn = _critic_post_fwd

            # 0D device tensors avoid recompilations when clip/reg schedules decay after stable_iterations.
            clip_coef_t = torch.tensor(float(cfg.ppo.base_clip_coef), dtype = torch.float32, device = runtime.device)
            reg_coef_t = torch.tensor(float(cfg.ppo.base_reg_coef), dtype = torch.float32, device = runtime.device)
            kl_anchor_coef_t = torch.tensor(float(kl_anchor_coef), dtype = torch.float32, device = runtime.device)
            batch_adv_mean_t = torch.zeros((), dtype = torch.float32, device = runtime.device)
            batch_adv_std_t = torch.ones((), dtype = torch.float32, device = runtime.device)
            mb_valid_total_t = torch.ones((), dtype = torch.float32, device = runtime.device)

            policy_epochs = cfg.ppo.agent_epoch
            aux_phase_epochs = cfg.vrpo.aux_epoch

            use_vocab_ids = bool(
                callable(getattr(agent_model_base, "_use_action_vocab", None))
                and agent_model_base._use_action_vocab()
                and callable(getattr(critic_model_base, "_use_action_vocab", None))
                and critic_model_base._use_action_vocab()
            )
            sampler_pack_ch = bool(getattr(getattr(runtime, "sampler", None), "_pack_channels_bits", False))
            pack_channels = bool(
                sampler_pack_ch or (on_tpu and compact_replay and supports_bitpacked_channels(game))
            )
            replay_keys = (
                "num_steps",
                "player_ids",
                "obs_tokens",
                "obs_channels",
                "avail_action_ids" if use_vocab_ids else "avail_tokens",
                "avail_weights",
                "action_taken",
                "rewards",
            )
            per_rank_capacity = max(cfg.replay_buffer_scale * cfg.collect_batch_size // runtime.world_size, 1)
            specs = trajectory_field_specs(
                game,
                compact = compact_replay,
                keys = replay_keys,
                include_action_ids = use_vocab_ids,
                pack_channels_bits = pack_channels,
            )
            buffer_config = BufferConfig(
                game = cfg.game,
                device = rollout_buffer_device,
                field_specs = specs,
                compact = compact_replay,
            )
            replay_buffer = TrajectoryBuffer(per_rank_capacity, buffer_config)
            use_async_replay = (rollout_buffer_device != runtime.device) and (aux_phase_epochs > 1)
            prefetch_pool = ThreadPoolExecutor(max_workers = 1) if use_async_replay else None

            def _sample_replay_host(batch_n: int):
                batch = replay_buffer.sample(batch_n, keys = replay_keys, cast_to_long = False)
                if seq_buckets:
                    batch = slice_rollout_to_bucket(batch, horizon = T_horizon, bucket_lens = seq_buckets)
                elif cuda_dynamic_slice:
                    batch = slice_rollout_dynamic(
                        batch,
                        horizon = T_horizon,
                        align = dynamic_slice_align,
                        min_len = 16,
                    )
                if on_tpu and batch.device.type == "cpu":
                    ns_cpu = batch["num_steps"].detach().cpu().to(dtype = torch.long)
                    crit_valid_cpu = (
                        _compute_game_valid_counts_cpu(ns_cpu, batch["player_ids"], min_pid = -1)
                        if use_tpu_len_buckets_critic
                        else None
                    )
                    packed = pack_tensordict_for_h2d(batch)
                    return ("tpu_packed", packed, ns_cpu, crit_valid_cpu)
                return batch

            def _to_train_device(host_batch):
                if isinstance(host_batch, tuple) and len(host_batch) == 4 and host_batch[0] == "tpu_packed":
                    _, (flat_cpu, manifest, batch_size), _ns_cpu, _crit_valid_cpu = host_batch
                    flat_dev = flat_cpu.to(runtime.device)
                    return unpack_tensordict_from_h2d(flat_dev, manifest, batch_size, runtime.device)
                if on_cuda and host_batch.device.type == "cpu":
                    dev_batch = host_batch.pin_memory().to(runtime.device, non_blocking = True)
                else:
                    dev_batch = host_batch.to(runtime.device)
                if not on_tpu and compact_replay:
                    dev_batch = TrajectoryBuffer.restore_long_dtypes(dev_batch)
                return dev_batch

            try:
                last_saved_iteration = int(state.iteration)
                with GracefulStopGuard() as stop_guard:
                    for iteration in runtime:
                        sched = self._compute_agent_schedule(iteration)
                        critic_lr = cfg.vrpo.base_lr * sched.critic_lr_scale
                        apply_learning_rate(agent_optimizer, sched.agent_lr)
                        apply_learning_rate(critic_optimizer, critic_lr)
                        clip_coef_t.fill_(float(sched.clip_coef))
                        reg_coef_t.fill_(float(sched.reg_coef))

                        in_critic_warmup = (iteration - runtime.start_iteration) < critic_warmup_iters
                        use_pool_iter = False
                        opp_spec: tuple[bool, int] | None = None
                        if use_opp_pool and opponent_pool is not None:
                            if runtime.is_primary:
                                use_pool_iter = (
                                    opponent_pool.size > 0
                                    and len(replay_buffer) >= local_collect_batch_size
                                    and not in_critic_warmup
                                    and opp_pool_rng is not None
                                    and float(torch.rand((), generator = opp_pool_rng).item()) < opp_pool_prob
                                )
                                if use_pool_iter and runtime.distributed.enabled:
                                    opp_spec = opponent_pool.sample_opponent_spec()
                            if runtime.distributed.enabled:
                                decision = runtime.broadcast_object((use_pool_iter, opp_spec), src = 0)
                                use_pool_iter = bool(decision[0])
                                opp_spec = decision[1]
                        opp_pool_stats: dict[str, object] | None = None
                        pool_cpu_batch = None
                        if use_pool_iter:
                            assert opponent_pool is not None
                            rollout, pool_cpu_batch, opp_pool_stats = opponent_pool.collect(
                                agent_model = agent_model,
                                collect_batch_size = local_collect_batch_size,
                                opponent_spec = opp_spec,
                                trainable_role = trainable_role,
                            )
                            rollout_seat_mask: torch.Tensor | None = rollout["trainable_seat_mask"]
                            rollout_behavior_probs: torch.Tensor | None = rollout["avail_probs"]
                            # Keep rollout TensorDict keys identical to self-play batches for compiled models.
                            rollout_model_keys = tuple(k for k in rollout.keys() if k != "trainable_seat_mask")
                            rollout = rollout.select(*rollout_model_keys)
                        else:
                            rollout = runtime.collect_trajectories(agent_model = agent_model)
                            runtime.log_rollouts(rollout = rollout)
                            rollout_seat_mask = (
                                torch.ones_like(rollout["player_ids"], dtype = torch.bool)
                                if (use_opp_pool or trainable_role != "all")
                                else None
                            )
                            rollout_behavior_probs = None

                        if trainable_role != "all":
                            role_mask = (
                                (rollout["player_ids"] == 0)
                                if trainable_role == "landlord"
                                else (rollout["player_ids"] > 0)
                            )
                            rollout_seat_mask = (
                                role_mask
                                if rollout_seat_mask is None
                                else (rollout_seat_mask & role_mask)
                            )

                        collect_batch_size = int(rollout["num_steps"].shape[0])
                        rollout_T = int(rollout["player_ids"].shape[1])
                        need_rollout_cpu_meta = cuda_dynamic_slice or use_tpu_len_buckets_critic
                        rollout_cpu_src = (
                            pool_cpu_batch
                            if (use_pool_iter and pool_cpu_batch is not None)
                            else (
                                runtime.last_rollout_cpu
                                if (
                                    not use_pool_iter
                                    and runtime.last_rollout_cpu is not None
                                    and runtime.last_rollout_cpu["num_steps"].device.type == "cpu"
                                )
                                else None
                            )
                        )
                        rollout_num_steps_cpu = (
                            (
                                rollout_cpu_src["num_steps"].detach().cpu().to(dtype = torch.long)
                                if rollout_cpu_src is not None
                                else rollout["num_steps"].detach().cpu().to(dtype = torch.long)
                            )
                            if need_rollout_cpu_meta
                            else None
                        )
                        rollout_valid_pol_cpu: torch.Tensor | None = None
                        rollout_valid_crit_cpu: torch.Tensor | None = None
                        if use_tpu_len_buckets_critic and rollout_num_steps_cpu is not None:
                            pids_cpu = (
                                rollout_cpu_src["player_ids"]
                                if rollout_cpu_src is not None
                                else rollout["player_ids"].detach().cpu()
                            )
                            sm_cpu = (
                                pool_cpu_batch["trainable_seat_mask"]
                                if (use_pool_iter and pool_cpu_batch is not None and "trainable_seat_mask" in pool_cpu_batch.keys())
                                else None
                            )
                            if trainable_role != "all":
                                role_cpu = (pids_cpu == 0) if trainable_role == "landlord" else (pids_cpu > 0)
                                sm_cpu = role_cpu if sm_cpu is None else (sm_cpu.to(dtype = torch.bool) & role_cpu)
                            rollout_valid_crit_cpu = _compute_game_valid_counts_cpu(
                                rollout_num_steps_cpu,
                                pids_cpu,
                                min_pid = -1,
                            )
                            if use_tpu_len_buckets_policy:
                                rollout_valid_pol_cpu = _compute_game_valid_counts_cpu(
                                    rollout_num_steps_cpu,
                                    pids_cpu,
                                    seat_mask_cpu = sm_cpu,
                                    min_pid = 0,
                                )

                        # Length-sort rollout once on TPU when multi-bucket slicing is enabled so
                        # critic_eval_rollout and _chunk_adv_moments run tightest static buckets with zero scatter.
                        if use_tpu_len_buckets_critic and rollout_num_steps_cpu is not None:
                            len_order_cpu = torch.argsort(rollout_num_steps_cpu, stable = True)
                            len_order_dev = len_order_cpu.to(runtime.device)
                            rollout = rollout[len_order_dev]
                            if rollout_seat_mask is not None:
                                rollout_seat_mask = rollout_seat_mask[len_order_dev]
                            if rollout_behavior_probs is not None:
                                rollout_behavior_probs = rollout_behavior_probs[len_order_dev]
                            rollout_num_steps_cpu = rollout_num_steps_cpu[len_order_cpu]
                            if rollout_valid_crit_cpu is not None:
                                rollout_valid_crit_cpu = rollout_valid_crit_cpu[len_order_cpu]
                            if rollout_valid_pol_cpu is not None:
                                rollout_valid_pol_cpu = rollout_valid_pol_cpu[len_order_cpu]

                        mini_batch_size = max(1, math.ceil(collect_batch_size / cfg.mini_batches))
                        micro_batch_size = max(1, math.ceil(mini_batch_size / grad_accum_steps))

                        roll_qvalues: torch.Tensor | None = None
                        if not in_critic_warmup:
                            refresh_critic_vocab = getattr(critic_model_base, "refresh_action_vocab_cache", None)
                            clear_critic_vocab = getattr(critic_model_base, "clear_action_vocab_cache", None)
                            if callable(refresh_critic_vocab):
                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                    refresh_critic_vocab()
                            try:
                                with torch.no_grad():
                                    if chunked_critic and collect_batch_size > micro_batch_size:
                                        if cuda_dynamic_slice and rollout_num_steps_cpu is not None:
                                            roll_qvalues = None
                                            for start in range(0, collect_batch_size, micro_batch_size):
                                                end = min(start + micro_batch_size, collect_batch_size)
                                                chunk_rollout = rollout[start:end]
                                                t_chunk = select_dynamic_seq_len(
                                                    rollout_num_steps_cpu[start:end],
                                                    horizon = rollout_T,
                                                    align = dynamic_slice_align,
                                                    min_len = 16,
                                                )
                                                if t_chunk < rollout_T:
                                                    chunk_rollout = slice_rollout_to_len(
                                                        chunk_rollout,
                                                        target_t = t_chunk,
                                                        horizon = rollout_T,
                                                    )
                                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                                    q_out = critic_infer_model(rollout = chunk_rollout).qvalues.detach().float()
                                                if roll_qvalues is None:
                                                    roll_qvalues = torch.zeros(
                                                        (collect_batch_size, rollout_T, q_out.shape[2], q_out.shape[3]),
                                                        dtype = torch.float32,
                                                        device = runtime.device,
                                                    )
                                                roll_qvalues[start:end, :t_chunk] = q_out
                                        elif use_tpu_len_buckets_critic and rollout_num_steps_cpu is not None:
                                            q_chunks = []
                                            for start in range(0, collect_batch_size, micro_batch_size):
                                                end = min(start + micro_batch_size, collect_batch_size)
                                                t_chunk = _select_static_bucket_for_len(
                                                    int(rollout_num_steps_cpu[end - 1].item()),
                                                    seq_buckets,
                                                    rollout_T,
                                                )
                                                chunk_rollout = rollout[start:end]
                                                if t_chunk < rollout_T:
                                                    chunk_rollout = slice_rollout_to_len(
                                                        chunk_rollout,
                                                        target_t = t_chunk,
                                                        horizon = rollout_T,
                                                    )
                                                elif on_tpu and start > 0:
                                                    chunk_rollout = chunk_rollout.clone()
                                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                                    q_out = critic_infer_model(rollout = chunk_rollout).qvalues.detach().float()
                                                if t_chunk < rollout_T:
                                                    q_out = torch.nn.functional.pad(
                                                        q_out,
                                                        (0, 0, 0, 0, 0, rollout_T - t_chunk),
                                                    )
                                                q_chunks.append(q_out)
                                            roll_qvalues = torch.cat(q_chunks, dim = 0)
                                        else:
                                            q_chunks = []
                                            for start in range(0, collect_batch_size, micro_batch_size):
                                                end = min(start + micro_batch_size, collect_batch_size)
                                                chunk_rollout = rollout[start:end].clone() if (on_tpu and start > 0) else rollout[start:end]
                                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                                    q_out = critic_infer_model(rollout = chunk_rollout)
                                                q_chunks.append(q_out.qvalues.detach().float())
                                            roll_qvalues = torch.cat(q_chunks, dim = 0)
                                    else:
                                        with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                            roll_critic_output = critic_infer_model(rollout = rollout)
                                        roll_qvalues = roll_critic_output.qvalues.detach().float()
                            finally:
                                if callable(clear_critic_vocab):
                                    clear_critic_vocab()

                        roll_anchor_probs: torch.Tensor | None = None
                        if (not in_critic_warmup) and (kl_anchor_infer_model is not None) and (kl_anchor_agent_base is not None):
                            refresh_anchor_vocab = getattr(kl_anchor_agent_base, "refresh_action_vocab_cache", None)
                            clear_anchor_vocab = getattr(kl_anchor_agent_base, "clear_action_vocab_cache", None)
                            try:
                                if callable(refresh_anchor_vocab):
                                    with torch.no_grad(), autocast_context(runtime.device, amp_dtype = amp_dtype):
                                        refresh_anchor_vocab()
                                with torch.no_grad():
                                    a_chunks: list[torch.Tensor] = []
                                    for start in range(0, collect_batch_size, micro_batch_size):
                                        end = min(start + micro_batch_size, collect_batch_size)
                                        if use_tpu_len_buckets_critic and rollout_num_steps_cpu is not None:
                                            t_chunk = _select_static_bucket_for_len(
                                                int(rollout_num_steps_cpu[end - 1].item()),
                                                seq_buckets,
                                                rollout_T,
                                            )
                                            chunk_r = (
                                                slice_rollout_to_len(rollout[start:end], target_t = t_chunk, horizon = rollout_T)
                                                if t_chunk < rollout_T
                                                else (rollout[start:end].clone() if (on_tpu and start > 0) else rollout[start:end])
                                            )
                                        else:
                                            t_chunk = rollout_T
                                            chunk_r = rollout[start:end].clone() if (on_tpu and start > 0) else rollout[start:end]
                                        with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                            ap_out = kl_anchor_infer_model(rollout = chunk_r).avail_probs.detach().float()
                                        if t_chunk < rollout_T:
                                            ap_out = torch.nn.functional.pad(ap_out, (0, 0, 0, rollout_T - t_chunk))
                                        a_chunks.append(ap_out)
                                    roll_anchor_probs = torch.cat(a_chunks, dim = 0)
                            finally:
                                if callable(clear_anchor_vocab):
                                    clear_anchor_vocab()

                        # Add pure self-play rollouts to replay buffer (avoid mixing frozen opponent seats into replay).
                        if not use_pool_iter:
                            replay_source = (
                                runtime.last_rollout_cpu
                                if (runtime.last_rollout_cpu is not None and rollout_buffer_device.type == "cpu")
                                else rollout
                            )
                            replay_buffer.add(replay_source)

                        # Prefetch first replay batch early so CPU random-gather + T-slicing overlaps the entire policy phase!
                        next_replay_future: Future | None = None
                        if prefetch_pool is not None and aux_phase_epochs > 1:
                            next_replay_future = prefetch_pool.submit(_sample_replay_host, collect_batch_size)

                        log_param_stats = runtime.param_stats_due()

                        # Policy updates (skipped during critic_warmup_iterations so Q-values calibrate first).
                        deferred_policy_metrics: list[tuple[str, dict[str, torch.Tensor]]] = []
                        if not in_critic_warmup:
                            assert roll_qvalues is not None
                            if not role_balanced_adv:
                                # Compute whole-batch (collect_batch_size) advantage mean/std once in
                                # static micro_batch_size chunks (zero extra model forwards, avoids VMEM spill).
                                with torch.no_grad():
                                    cnt_chunks: list[torch.Tensor] = []
                                    mean_chunks: list[torch.Tensor] = []
                                    m2_chunks: list[torch.Tensor] = []
                                    adv_rollout = rollout.select(
                                        "num_steps",
                                        "player_ids",
                                        "action_taken",
                                        "rewards",
                                        "avail_probs",
                                    )
                                    for c_start in range(0, collect_batch_size, micro_batch_size):
                                        c_end = min(c_start + micro_batch_size, collect_batch_size)
                                        chunk_rollout = (
                                            adv_rollout[c_start:c_end].clone()
                                            if (on_tpu and c_start > 0)
                                            else adv_rollout[c_start:c_end]
                                        )
                                        chunk_qvalues = (
                                            roll_qvalues[c_start:c_end].clone()
                                            if (on_tpu and c_start > 0)
                                            else roll_qvalues[c_start:c_end]
                                        )
                                        if rollout_seat_mask is not None:
                                            chunk_seat_mask = (
                                                rollout_seat_mask[c_start:c_end].clone()
                                                if (on_tpu and c_start > 0)
                                                else rollout_seat_mask[c_start:c_end]
                                            )
                                            c_cnt, c_mean, c_m2 = chunk_adv_moments_fn(
                                                chunk_rollout,
                                                chunk_qvalues,
                                                chunk_seat_mask,
                                            )
                                        else:
                                            c_cnt, c_mean, c_m2 = chunk_adv_moments_fn(
                                                chunk_rollout,
                                                chunk_qvalues,
                                            )
                                        cnt_chunks.append(c_cnt)
                                        mean_chunks.append(c_mean)
                                        m2_chunks.append(c_m2)
                                    cnts = torch.stack(cnt_chunks)
                                    means = torch.stack(mean_chunks)
                                    m2s = torch.stack(m2_chunks)
                                    tot_cnt = cnts.sum()
                                    tot_mean = (cnts * means).sum() / tot_cnt.clamp(min = 1.0)
                                    tot_m2 = (m2s + cnts * (means - tot_mean).pow(2)).sum()
                                    if runtime.distributed.enabled:
                                        local_stats = torch.stack([
                                            tot_cnt.to(dtype = torch.float64),
                                            tot_mean.to(dtype = torch.float64),
                                            tot_m2.to(dtype = torch.float64),
                                        ])
                                        gathered_stats = [torch.empty_like(local_stats) for _ in range(runtime.world_size)]
                                        dist.all_gather(gathered_stats, local_stats)
                                        all_stats = torch.stack(gathered_stats, dim = 0)
                                        g_cnts = all_stats[:, 0]
                                        g_means = all_stats[:, 1]
                                        g_m2s = all_stats[:, 2]
                                        g_tot_cnt = g_cnts.sum()
                                        g_tot_mean = (g_cnts * g_means).sum() / g_tot_cnt.clamp(min = 1.0)
                                        g_tot_m2 = (g_m2s + g_cnts * (g_means - g_tot_mean).pow(2)).sum()
                                        tot_cnt = g_tot_cnt.to(dtype = torch.float32)
                                        tot_mean = g_tot_mean.to(dtype = torch.float32)
                                        tot_m2 = g_tot_m2.to(dtype = torch.float32)
                                    tot_std = torch.sqrt(
                                        (tot_m2 / (tot_cnt - 1.0).clamp(min = 1.0)).clamp(min = 0.0)
                                    )
                                    batch_adv_mean_t.copy_(tot_mean)
                                    batch_adv_std_t.copy_(tot_std)

                            # Pre-slice compact uint8 rollout bucket views once (~157 MiB total) to avoid
                            # per-microbatch eager slicing, while slicing the large float32 roll_qvalues
                            # per micro-batch to save ~1.6-2.6 GiB of TPU HBM!
                            pol_rollout_views: dict[int, Any] = {rollout_T: rollout}
                            pol_sm_views: dict[int, torch.Tensor | None] = {rollout_T: rollout_seat_mask}
                            if use_tpu_len_buckets_policy and rollout_num_steps_cpu is not None:
                                for b_len in seq_buckets:
                                    if 0 < b_len < rollout_T:
                                        pol_rollout_views[b_len] = slice_rollout_to_len(
                                            rollout,
                                            target_t = b_len,
                                            horizon = rollout_T,
                                        )
                                        pol_sm_views[b_len] = (
                                            rollout_seat_mask[:, :b_len].contiguous()
                                            if rollout_seat_mask is not None
                                            else None
                                        )

                            for epoch in range(policy_epochs):
                                use_mb_bucket_pol_ep = (
                                    use_tpu_len_buckets_policy
                                    and rollout_num_steps_cpu is not None
                                    and rollout_valid_pol_cpu is not None
                                )
                                if use_mb_bucket_pol_ep:
                                    assert rollout_num_steps_cpu is not None and rollout_valid_pol_cpu is not None
                                    raw_perm = torch.randperm(collect_batch_size)
                                    # Pre-sort each mini-batch by length on CPU and transfer perm ONCE per epoch!
                                    sorted_parts = []
                                    mb_totals_pol: list[float] = []
                                    for s0 in range(0, collect_batch_size, mini_batch_size):
                                        e0 = min(s0 + mini_batch_size, collect_batch_size)
                                        sub_p = raw_perm[s0:e0]
                                        sub_p = sub_p[torch.argsort(rollout_num_steps_cpu[sub_p], stable = True)]
                                        sorted_parts.append(sub_p)
                                        mb_totals_pol.append(float(rollout_valid_pol_cpu[sub_p].sum().item()))
                                    indices_cpu = torch.cat(sorted_parts, dim = 0)
                                    indices = indices_cpu.to(runtime.device)
                                elif cuda_dynamic_slice and rollout_num_steps_cpu is not None:
                                    indices_cpu = torch.randperm(collect_batch_size)
                                    indices = indices_cpu.to(runtime.device, non_blocking = True)
                                    mb_totals_pol = []
                                else:
                                    indices_cpu = None
                                    indices = torch.randperm(collect_batch_size, device = runtime.device)
                                    mb_totals_pol = []

                                for mb_i, start in enumerate(range(0, collect_batch_size, mini_batch_size)):
                                    end = min(start + mini_batch_size, collect_batch_size)
                                    if end <= start:
                                        continue

                                    is_first = (epoch == 0 and start == 0)
                                    is_last = (epoch == policy_epochs - 1 and end >= collect_batch_size)

                                    agent_optimizer.zero_grad(set_to_none = True)
                                    num_micro = max(1, math.ceil((end - start) / micro_batch_size))
                                    inv_micro = 1.0 / float(num_micro)
                                    if use_mb_bucket_pol_ep:
                                        mb_valid_total_t.fill_(max(mb_totals_pol[mb_i], 1.0))

                                    last_pg_metrics: tuple[torch.Tensor, ...] | None = None
                                    for m_idx, m_start in enumerate(range(start, end, micro_batch_size)):
                                        m_end = min(m_start + micro_batch_size, end)
                                        is_last_micro = (m_idx == num_micro - 1)
                                        mb_idx = indices[m_start:m_end]
                                        if use_mb_bucket_pol_ep and indices_cpu is not None and rollout_num_steps_cpu is not None:
                                            t_mb = _select_static_bucket_for_len(
                                                int(rollout_num_steps_cpu[indices_cpu[m_end - 1]].item()),
                                                seq_buckets,
                                                rollout_T,
                                            )
                                            mb_rollout = pol_rollout_views[t_mb][mb_idx]
                                            mb_qvalues = roll_qvalues[mb_idx]
                                            if t_mb < rollout_T:
                                                mb_qvalues = mb_qvalues[:, :t_mb].contiguous()
                                            sm_view = pol_sm_views[t_mb]
                                            mb_seat_mask = sm_view[mb_idx] if sm_view is not None else None
                                        else:
                                            # Index directly so every minibatch tensor has storage_offset == 0 (required by TorchTPU compile).
                                            mb_rollout = rollout[mb_idx]
                                            mb_qvalues = roll_qvalues[mb_idx]
                                            mb_seat_mask = rollout_seat_mask[mb_idx] if rollout_seat_mask is not None else None
                                            if cuda_dynamic_slice and rollout_num_steps_cpu is not None and indices_cpu is not None:
                                                t_mb = select_dynamic_seq_len(
                                                    rollout_num_steps_cpu[indices_cpu[m_start:m_end]],
                                                    horizon = rollout_T,
                                                    align = dynamic_slice_align,
                                                    min_len = 16,
                                                )
                                                if t_mb < rollout_T:
                                                    mb_rollout = slice_rollout_to_len(
                                                        mb_rollout,
                                                        target_t = t_mb,
                                                        horizon = rollout_T,
                                                    )
                                                    mb_qvalues = mb_qvalues[:, :t_mb].contiguous()
                                                    if mb_seat_mask is not None:
                                                        mb_seat_mask = mb_seat_mask[:, :t_mb].contiguous()

                                        with _ddp_sync_context(agent_model, should_sync = is_last_micro):
                                            with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                                mb_agent_output = agent_model(rollout = mb_rollout)

                                            mb_avail_probs_new = mb_agent_output.avail_probs.float()
                                            mb_anchor_probs = None
                                            if roll_anchor_probs is not None:
                                                mb_anchor_probs = roll_anchor_probs[mb_idx]
                                                if mb_anchor_probs.shape[1] > mb_avail_probs_new.shape[1]:
                                                    mb_anchor_probs = mb_anchor_probs[:, :mb_avail_probs_new.shape[1]].contiguous()
                                            if use_mb_bucket_pol_ep:
                                                if mb_anchor_probs is not None:
                                                    policy_out = policy_post_fwd_fn(
                                                        mb_rollout,
                                                        mb_qvalues,
                                                        mb_avail_probs_new,
                                                        clip_coef_t,
                                                        reg_coef_t,
                                                        mb_seat_mask,
                                                        batch_adv_mean_t,
                                                        batch_adv_std_t,
                                                        mb_valid_total_t,
                                                        mb_anchor_probs,
                                                        kl_anchor_coef_t,
                                                    )
                                                else:
                                                    policy_out = policy_post_fwd_fn(
                                                        mb_rollout,
                                                        mb_qvalues,
                                                        mb_avail_probs_new,
                                                        clip_coef_t,
                                                        reg_coef_t,
                                                        mb_seat_mask,
                                                        batch_adv_mean_t,
                                                        batch_adv_std_t,
                                                        mb_valid_total_t,
                                                    )
                                            elif mb_anchor_probs is not None:
                                                policy_out = policy_post_fwd_fn(
                                                    mb_rollout,
                                                    mb_qvalues,
                                                    mb_avail_probs_new,
                                                    clip_coef_t,
                                                    reg_coef_t,
                                                    mb_seat_mask,
                                                    None if role_balanced_adv else batch_adv_mean_t,
                                                    None if role_balanced_adv else batch_adv_std_t,
                                                    None,
                                                    mb_anchor_probs,
                                                    kl_anchor_coef_t,
                                                )
                                            elif mb_seat_mask is not None:
                                                if not role_balanced_adv:
                                                    policy_out = policy_post_fwd_fn(
                                                        mb_rollout,
                                                        mb_qvalues,
                                                        mb_avail_probs_new,
                                                        clip_coef_t,
                                                        reg_coef_t,
                                                        mb_seat_mask,
                                                        batch_adv_mean_t,
                                                        batch_adv_std_t,
                                                    )
                                                else:
                                                    policy_out = policy_post_fwd_fn(
                                                        mb_rollout,
                                                        mb_qvalues,
                                                        mb_avail_probs_new,
                                                        clip_coef_t,
                                                        reg_coef_t,
                                                        mb_seat_mask,
                                                    )
                                            else:
                                                if not role_balanced_adv:
                                                    policy_out = policy_post_fwd_fn(
                                                        mb_rollout,
                                                        mb_qvalues,
                                                        mb_avail_probs_new,
                                                        clip_coef_t,
                                                        reg_coef_t,
                                                        None,
                                                        batch_adv_mean_t,
                                                        batch_adv_std_t,
                                                    )
                                                else:
                                                    policy_out = policy_post_fwd_fn(
                                                        mb_rollout,
                                                        mb_qvalues,
                                                        mb_avail_probs_new,
                                                        clip_coef_t,
                                                        reg_coef_t,
                                                    )
                                            (
                                                agent_loss_mean,
                                                pg_loss_m,
                                                kl_unif_m,
                                                kl_ref_m,
                                                clip_frac_m,
                                                adv_mean_m,
                                                adv_std_m,
                                            ) = policy_out
                                            if use_mb_bucket_pol_ep:
                                                scaled_loss = agent_loss_mean
                                            else:
                                                scaled_loss = agent_loss_mean if num_micro == 1 else (agent_loss_mean * inv_micro)
                                            scaled_loss.backward()
                                        last_pg_metrics = (
                                            pg_loss_m,
                                            kl_unif_m,
                                            kl_ref_m,
                                            clip_frac_m,
                                            adv_mean_m,
                                            adv_std_m,
                                        )

                                    if is_first and log_param_stats:
                                        nn.utils.clip_grad_norm_(agent_params, cfg.optimizer.grad_max_norm)
                                        runtime.capture_param_stats(agent_model_base, "agent_stats")
                                        agent_optimizer.step()
                                    else:
                                        agent_clip_and_step()

                                    if (is_first or is_last) and last_pg_metrics is not None:
                                        tag = "agent_initial" if is_first else "agent"
                                        pg_loss_m, kl_unif_m, kl_ref_m, clip_frac_m, adv_mean_m, adv_std_m = last_pg_metrics
                                        deferred_policy_metrics.append(
                                            (
                                                tag,
                                                {
                                                    "pg_loss": pg_loss_m,
                                                    "kl_unif": kl_unif_m,
                                                    "kl_ref": kl_ref_m,
                                                    "clip_frac": clip_frac_m,
                                                    "adv_mean": adv_mean_m,
                                                    "adv_std": adv_std_m,
                                                },
                                            )
                                        )

                            pol_rollout_views.clear()
                            pol_sm_views.clear()

                        # Free large [C, T, A, P] Q-value tensor (~1 GiB) before critic updates.
                        roll_qvalues = None

                        for tag, mdict in deferred_policy_metrics:
                            runtime.capture_metrics(
                                {f"{tag}/{k}": runtime.reduce_mean(v) for k, v in mdict.items()}
                            )

                        # Critic updates — first epoch uses fresh rollout (on-policy),
                        # remaining epochs sample uniformly from replay.
                        collect_batch = rollout.select(*replay_keys)
                        if collect_batch.device != runtime.device:
                            collect_batch = collect_batch.to(runtime.device)
                        collect_num_steps_cpu = rollout_num_steps_cpu
                        collect_valid_crit_cpu = rollout_valid_crit_cpu
                        deferred_critic_metrics: list[tuple[str, dict[str, torch.Tensor]]] = []
                        refresh_vocab = getattr(agent_model_base, "refresh_action_vocab_cache", None)
                        clear_vocab = getattr(agent_model_base, "clear_action_vocab_cache", None)
                        if callable(refresh_vocab):
                            with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                refresh_vocab()
                        try:
                            for aux_ep in range(aux_phase_epochs):
                                if aux_ep > 0 and prefetch_pool is not None and aux_ep + 1 < aux_phase_epochs:
                                    next_replay_future = prefetch_pool.submit(_sample_replay_host, collect_batch_size)
                                elif aux_ep > 0:
                                    next_replay_future = None

                                total_trajectories = int(collect_batch.batch_size[0])
                                if total_trajectories == 0:
                                    continue
                                collect_T = int(collect_batch["player_ids"].shape[1])

                                crit_batch_views: dict[int, Any] = {collect_T: collect_batch}
                                use_mb_bucket_crit_ep = False
                                if use_tpu_len_buckets_critic:
                                    if collect_num_steps_cpu is None or int(collect_num_steps_cpu.shape[0]) != total_trajectories:
                                        collect_num_steps_cpu = collect_batch["num_steps"].detach().cpu().to(dtype = torch.long)
                                    if collect_valid_crit_cpu is None or int(collect_valid_crit_cpu.shape[0]) != total_trajectories:
                                        collect_valid_crit_cpu = _compute_game_valid_counts_cpu(
                                            collect_num_steps_cpu,
                                            collect_batch["player_ids"].detach().cpu(),
                                            min_pid = -1,
                                        )
                                    use_mb_bucket_crit_ep = True
                                    for b_len in seq_buckets:
                                        if 0 < b_len < collect_T:
                                            crit_batch_views[b_len] = slice_rollout_to_len(
                                                collect_batch,
                                                target_t = b_len,
                                                horizon = collect_T,
                                            )
                                    raw_cperm = torch.randperm(total_trajectories)
                                    c_parts = []
                                    mb_totals_crit: list[float] = []
                                    for s0 in range(0, total_trajectories, mini_batch_size):
                                        e0 = min(s0 + mini_batch_size, total_trajectories)
                                        sub_p = raw_cperm[s0:e0]
                                        sub_p = sub_p[torch.argsort(collect_num_steps_cpu[sub_p], stable = True)]
                                        c_parts.append(sub_p)
                                        mb_totals_crit.append(float(collect_valid_crit_cpu[sub_p].sum().item()))
                                    perm_cpu = torch.cat(c_parts, dim = 0)
                                    perm = perm_cpu.to(runtime.device)
                                elif cuda_dynamic_slice:
                                    if collect_num_steps_cpu is None or int(collect_num_steps_cpu.shape[0]) != total_trajectories:
                                        collect_num_steps_cpu = collect_batch["num_steps"].detach().cpu().to(dtype = torch.long)
                                    perm_cpu = torch.randperm(total_trajectories)
                                    perm = perm_cpu.to(runtime.device, non_blocking = True)
                                    mb_totals_crit = []
                                else:
                                    perm_cpu = None
                                    perm = torch.randperm(total_trajectories, device = runtime.device)
                                    mb_totals_crit = []

                                for mb_i, start in enumerate(range(0, total_trajectories, mini_batch_size)):
                                    end = min(start + mini_batch_size, total_trajectories)
                                    if end <= start:
                                        continue

                                    is_first_critic = (aux_ep == 0 and start == 0)
                                    is_last_critic = (aux_ep == aux_phase_epochs - 1 and end >= collect_batch_size)

                                    critic_optimizer.zero_grad(set_to_none = True)
                                    num_micro = max(1, math.ceil((end - start) / micro_batch_size))
                                    inv_micro = 1.0 / float(num_micro)
                                    if use_mb_bucket_crit_ep:
                                        mb_valid_total_t.fill_(max(mb_totals_crit[mb_i], 1.0))

                                    last_qv_metrics: tuple[torch.Tensor, torch.Tensor] | None = None
                                    for m_idx, m_start in enumerate(range(start, end, micro_batch_size)):
                                        m_end = min(m_start + micro_batch_size, end)
                                        is_last_micro = (m_idx == num_micro - 1)
                                        mb_perm = perm[m_start:m_end]
                                        if use_mb_bucket_crit_ep and perm_cpu is not None and collect_num_steps_cpu is not None:
                                            t_mb = _select_static_bucket_for_len(
                                                int(collect_num_steps_cpu[perm_cpu[m_end - 1]].item()),
                                                seq_buckets,
                                                collect_T,
                                            )
                                            mb_rollout = crit_batch_views[t_mb][mb_perm]
                                        else:
                                            mb_rollout = collect_batch[mb_perm]
                                            t_mb = collect_T
                                            if cuda_dynamic_slice and collect_num_steps_cpu is not None and perm_cpu is not None:
                                                t_mb = select_dynamic_seq_len(
                                                    collect_num_steps_cpu[perm_cpu[m_start:m_end]],
                                                    horizon = collect_T,
                                                    align = dynamic_slice_align,
                                                    min_len = 16,
                                                )
                                                if t_mb < collect_T:
                                                    mb_rollout = slice_rollout_to_len(
                                                        mb_rollout,
                                                        target_t = t_mb,
                                                        horizon = collect_T,
                                                    )

                                        with torch.no_grad():
                                            with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                                mb_agent_output = agent_infer_model(rollout = mb_rollout)
                                            mb_avail_probs_new = mb_agent_output.avail_probs.float()
                                            if (
                                                use_pool_iter
                                                and aux_ep == 0
                                                and rollout_seat_mask is not None
                                                and rollout_behavior_probs is not None
                                            ):
                                                mb_sm = rollout_seat_mask[mb_perm]
                                                mb_bp = rollout_behavior_probs[mb_perm].float()
                                                if t_mb < collect_T:
                                                    mb_sm = mb_sm[:, :t_mb].contiguous()
                                                    mb_bp = mb_bp[:, :t_mb].contiguous()
                                                mb_avail_probs_new = torch.where(mb_sm.unsqueeze(-1), mb_avail_probs_new, mb_bp)

                                        with _ddp_sync_context(critic_model, should_sync = is_last_micro):
                                            with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                                mb_critic_out = critic_model(
                                                    rollout = mb_rollout,
                                                    avail_probs_for_value = mb_avail_probs_new,
                                                )
                                            mb_taken_qvalues = mb_critic_out.taken_qvalues.float()
                                            mb_state_value_pi = mb_critic_out.state_values.float()

                                            if use_mb_bucket_crit_ep:
                                                qv_lbd_scaled, qv_lbd_log, qv_td1_loss_mean = critic_post_fwd_fn(
                                                    mb_rollout,
                                                    mb_taken_qvalues,
                                                    mb_state_value_pi,
                                                    mb_valid_total_t,
                                                )
                                                scaled_qv = qv_lbd_scaled
                                            else:
                                                qv_lbd_loss_mean, qv_lbd_log, qv_td1_loss_mean = critic_post_fwd_fn(
                                                    mb_rollout,
                                                    mb_taken_qvalues,
                                                    mb_state_value_pi,
                                                )
                                                scaled_qv = (
                                                    qv_lbd_loss_mean
                                                    if num_micro == 1
                                                    else (qv_lbd_loss_mean * inv_micro)
                                                )
                                            scaled_qv.backward()
                                        last_qv_metrics = (qv_lbd_log, qv_td1_loss_mean)

                                    if is_first_critic and log_param_stats:
                                        nn.utils.clip_grad_norm_(critic_params, cfg.optimizer.grad_max_norm)
                                        runtime.capture_param_stats(critic_model_base, "critic_stats")
                                        critic_optimizer.step()
                                    else:
                                        critic_clip_and_step()

                                    if (is_first_critic or is_last_critic) and last_qv_metrics is not None:
                                        tag = "critic_initial" if is_first_critic else "critic"
                                        deferred_critic_metrics.append(
                                            (
                                                tag,
                                                {
                                                    "qv_lbd_loss": last_qv_metrics[0],
                                                    "qv_td1_loss": last_qv_metrics[1],
                                                },
                                            )
                                        )
                                crit_batch_views.clear()
                                # Sample replay for next epoch (transfer compact bit-packed T-bucketed batch over PCIe!).
                                if aux_ep == 0:
                                    rollout = None
                                    rollout_seat_mask = None
                                    rollout_behavior_probs = None
                                if aux_ep + 1 < aux_phase_epochs:
                                    if next_replay_future is not None:
                                        host_replay = next_replay_future.result()
                                    else:
                                        host_replay = _sample_replay_host(collect_batch_size)
                                    if isinstance(host_replay, tuple) and len(host_replay) == 4 and host_replay[0] == "tpu_packed":
                                        collect_num_steps_cpu = host_replay[2]
                                        collect_valid_crit_cpu = host_replay[3]
                                    else:
                                        collect_num_steps_cpu = (
                                            host_replay["num_steps"].detach().cpu().to(dtype = torch.long)
                                            if (cuda_dynamic_slice or use_tpu_len_buckets_critic)
                                            else None
                                        )
                                        collect_valid_crit_cpu = None
                                    collect_batch = _to_train_device(host_replay)
                        finally:
                            if callable(clear_vocab):
                                clear_vocab()

                        for tag, mdict in deferred_critic_metrics:
                            runtime.capture_metrics(
                                {f"{tag}/{k}": runtime.reduce_mean(v) for k, v in mdict.items()}
                            )

                        if not lazy_zero_beta_ema and not in_critic_warmup:
                            agent_model_merge_updater.step(iteration = iteration)

                        if (
                            opponent_pool is not None
                            and opp_pool_snap_interval > 0
                            and not in_critic_warmup
                            and (iteration % opp_pool_snap_interval == 0)
                        ):
                            snap_src = agent_model_base if lazy_zero_beta_ema else agent_model_merged
                            opponent_pool.add_snapshot(snap_src, label = f"ema_iter_{iteration}")

                        step_metrics: dict[str, Any] = {
                            "agent/learning_rate": sched.agent_lr,
                            "agent/clip_coef": sched.clip_coef,
                            "agent/reg_coef": sched.reg_coef,
                            "critic/learning_rate": critic_lr,
                            "buffer/replay_buffer_size": runtime.reduce_sum(len(replay_buffer)),
                            "train/critic_warmup": 1.0 if in_critic_warmup else 0.0,
                        }
                        if use_opp_pool:
                            step_metrics["opponent_pool/active"] = 1.0 if use_pool_iter else 0.0
                            if opp_pool_stats is not None:
                                r_wp = runtime.reduce_mean(float(opp_pool_stats["role_avg_wp"]))
                                r_adp = runtime.reduce_mean(float(opp_pool_stats["role_avg_adp"]))
                                l_wp = runtime.reduce_mean(float(opp_pool_stats["landlord_wp"]))
                                p_wp = runtime.reduce_mean(float(opp_pool_stats["peasant_wp"]))
                                step_metrics["opponent_pool/role_avg_wp"] = r_wp
                                step_metrics["opponent_pool/role_avg_adp"] = r_adp
                                step_metrics["opponent_pool/landlord_wp"] = l_wp
                                step_metrics["opponent_pool/peasant_wp"] = p_wp
                                if bool(opp_pool_stats.get("opponent_is_anchor", False)):
                                    step_metrics["opponent_pool/anchor_wp"] = r_wp
                                    step_metrics["opponent_pool/anchor_adp"] = r_adp
                                else:
                                    step_metrics["opponent_pool/rolling_wp"] = r_wp
                        runtime.capture_metrics(step_metrics)

                        rollout = None
                        roll_qvalues = None
                        collect_batch = None
                        probe_due_any = (
                            probe_interval > 0
                            and not in_critic_warmup
                            and (
                                (iteration % probe_interval == 0)
                                or (iteration == runtime.start_iteration + critic_warmup_iters)
                            )
                        )
                        if probe_due_any:
                            if runtime.is_primary:
                                if lazy_zero_beta_ema:
                                    agent_model_merge_updater.sync()
                                probe_metrics = _run_greedy_anchor_probe(int(iteration))
                                if probe_metrics:
                                    runtime.capture_metrics(probe_metrics)
                            if runtime.distributed.enabled:
                                runtime.barrier()
                        runtime.log_metrics()
                        runtime.progress_bar_step()
                        need_ckpt = runtime.checkpoint_due()
                        need_eval = runtime.evaluation_due()
                        time_budget_hit = runtime.time_budget_exceeded()
                        should_stop = bool(stop_guard.stop_requested or time_budget_hit)
                        if runtime.distributed.enabled:
                            sync_flags = runtime.broadcast_object(
                                (bool(time_budget_hit), bool(should_stop)),
                                src = 0,
                            )
                            time_budget_hit, should_stop = bool(sync_flags[0]), bool(sync_flags[1])
                        if lazy_zero_beta_ema and (need_ckpt or need_eval or should_stop):
                            agent_model_merge_updater.sync()
                        if need_ckpt:
                            runtime.save_checkpoint(state)
                            last_saved_iteration = int(iteration)
                        if need_eval:
                            runtime.evaluate(agent_policy = agent_model_merged)
                        if should_stop:
                            if runtime.is_primary and int(iteration) > last_saved_iteration:
                                if stop_guard.stop_requested:
                                    print(
                                        f"[GracefulStop] Signal {stop_guard.received_signal} received; "
                                        f"flushing checkpoint at iteration {iteration}."
                                    )
                                else:
                                    print(
                                        f"[TimeBudget] Reached time budget "
                                        f"({runtime.elapsed_train_seconds():.1f}s / {runtime.max_train_seconds:.1f}s); "
                                        f"flushing checkpoint at iteration {iteration}."
                                    )
                                runtime.save_checkpoint(state)
                                last_saved_iteration = int(iteration)
                            elif runtime.is_primary and time_budget_hit:
                                print(
                                    f"[TimeBudget] Reached time budget "
                                    f"({runtime.elapsed_train_seconds():.1f}s / {runtime.max_train_seconds:.1f}s) "
                                    f"at iteration {iteration} (checkpoint already saved)."
                                )
                            break
            finally:
                if opponent_pool is not None:
                    opponent_pool.close()
                if prefetch_pool is not None:
                    prefetch_pool.shutdown(wait = True)


def run(cfg) -> None:
    VRPOTrainer(cfg).run()


__all__ = ["VRPOTrainer", "run"]
