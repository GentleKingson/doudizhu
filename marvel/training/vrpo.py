from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import math

import torch
import torch.nn as nn

from marvel.buffer import (
    BufferConfig,
    TrajectoryBuffer,
    slice_rollout_to_bucket,
    supports_bitpacked_channels,
    trajectory_field_specs,
)
from marvel.config import TrainConfig
from marvel.device import autocast_context, is_tpu_device, resolve_device
from marvel.model import Agent, CentralCritic
from marvel.optim.common import ExponentialMovingAverageUpdater, apply_learning_rate
from marvel.runtime.checkpoints import CheckpointState
from marvel.runtime.persistence import GracefulStopGuard
from marvel.training.gae import compute_gae_from_qvalue, compute_gae_from_value_and_qpred
from marvel.training.losses import (
    compute_clipped_pg_loss,
    compute_qvalue_loss_from_pred,
)
from marvel.training.trainer import AlgorithmTrainer
from marvel.utils import get_game_attr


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
        T_horizon = int(get_game_attr(game, "max_game_horizon"))
        seq_buckets = tuple(getattr(cfg, "tpu_seq_buckets", (128,))) if on_tpu else ()
        grad_accum_steps = max(1, int(getattr(cfg, "grad_accum_steps", 1)))
        lazy_zero_beta_ema = float(cfg.agent_merging_beta) == 0.0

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

            compile_step = (
                bool(getattr(cfg, "use_compile", False))
                and bool(getattr(cfg, "compile_train_step", True))
                and on_tpu
            )
            agent_params = list(agent_model_base.parameters())
            critic_params = list(critic_model_base.parameters())

            def _agent_clip_and_step() -> None:
                nn.utils.clip_grad_norm_(agent_params, cfg.optimizer.grad_max_norm)
                agent_optimizer.step()

            def _critic_clip_and_step() -> None:
                nn.utils.clip_grad_norm_(critic_params, cfg.optimizer.grad_max_norm)
                critic_optimizer.step()

            def _policy_post_fwd(mb_rollout, mb_qvalues, mb_avail_probs_new, clip_t, reg_t):
                mb_gae = compute_gae_from_qvalue(
                    mb_rollout,
                    mb_qvalues.detach(),
                    avail_probs_new = mb_avail_probs_new.detach(),
                    discount_gamma = cfg.discount_gamma,
                    gae_lambda = cfg.ppo.gae_lambda,
                )
                pg_loss = compute_clipped_pg_loss(
                    mb_rollout,
                    clip_coef = clip_t,
                    avail_probs_new = mb_avail_probs_new,
                    player_advantage = mb_gae.player_advantage.detach(),
                )
                total_loss = pg_loss.pg_loss_mean + reg_t * pg_loss.kl_unif_mean
                return (
                    total_loss,
                    pg_loss.pg_loss_mean.detach(),
                    pg_loss.kl_unif_mean.detach(),
                    pg_loss.kl_ref_mean.detach(),
                    pg_loss.clip_frac.detach(),
                    pg_loss.adv_mean.detach(),
                    pg_loss.adv_std.detach(),
                )

            def _critic_post_fwd(mb_rollout, mb_taken_qvalues, mb_state_value_pi):
                mb_gae = compute_gae_from_value_and_qpred(
                    mb_rollout,
                    value = mb_state_value_pi.detach(),
                    qvalue_pred = mb_taken_qvalues.detach(),
                    discount_gamma = cfg.discount_gamma,
                    gae_lambda = cfg.vrpo.gae_lambda,
                )
                qvalue_loss = compute_qvalue_loss_from_pred(
                    mb_rollout,
                    mb_taken_qvalues,
                    qvalue_lbd_true = mb_gae.qvalue_lbd_true.detach(),
                    qvalue_td1_true = mb_gae.qvalue_td1_true.detach(),
                )
                return (
                    qvalue_loss.qv_lbd_loss_mean,
                    qvalue_loss.qv_td1_loss_mean.detach(),
                )

            if compile_step:
                agent_clip_and_step = torch.compile(_agent_clip_and_step, backend = "tpu", dynamic = False)
                critic_clip_and_step = torch.compile(_critic_clip_and_step, backend = "tpu", dynamic = False)
                policy_post_fwd_fn = torch.compile(_policy_post_fwd, backend = "tpu", dynamic = False)
                critic_post_fwd_fn = torch.compile(_critic_post_fwd, backend = "tpu", dynamic = False)
            else:
                agent_clip_and_step = _agent_clip_and_step
                critic_clip_and_step = _critic_clip_and_step
                policy_post_fwd_fn = _policy_post_fwd
                critic_post_fwd_fn = _critic_post_fwd

            # 0D device tensors avoid recompilations when clip/reg schedules decay after stable_iterations.
            clip_coef_t = torch.tensor(float(cfg.ppo.base_clip_coef), dtype = torch.float32, device = runtime.device)
            reg_coef_t = torch.tensor(float(cfg.ppo.base_reg_coef), dtype = torch.float32, device = runtime.device)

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
                return batch

            def _to_train_device(host_batch):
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

                        rollout = runtime.collect_trajectories(agent_model = agent_model)
                        runtime.log_rollouts(rollout = rollout)
                        collect_batch_size = int(rollout["num_steps"].shape[0])
                        mini_batch_size = max(1, math.ceil(collect_batch_size / cfg.mini_batches))
                        micro_batch_size = max(1, math.ceil(mini_batch_size / grad_accum_steps))

                        with torch.no_grad():
                            if chunked_critic and collect_batch_size > micro_batch_size:
                                q_chunks = []
                                for start in range(0, collect_batch_size, micro_batch_size):
                                    end = min(start + micro_batch_size, collect_batch_size)
                                    chunk_rollout = rollout[start:end].clone() if (on_tpu and start > 0) else rollout[start:end]
                                    with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                        q_out = critic_model(rollout = chunk_rollout)
                                    q_chunks.append(q_out.qvalues.detach().float())
                                roll_qvalues = torch.cat(q_chunks, dim = 0)
                            else:
                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                    roll_critic_output = critic_model(rollout = rollout)
                                roll_qvalues = roll_critic_output.qvalues.detach().float()

                        # Add directly from host CPU copy when available (eliminates redundant TPU->CPU D2H copy).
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

                        # Policy updates (defer metric .item() host syncs until end of phase!)
                        deferred_policy_metrics: list[tuple[str, dict[str, torch.Tensor]]] = []
                        for epoch in range(policy_epochs):
                            indices = torch.randperm(collect_batch_size, device = runtime.device)

                            for start in range(0, collect_batch_size, mini_batch_size):
                                end = min(start + mini_batch_size, collect_batch_size)
                                if end <= start:
                                    continue

                                is_first = (epoch == 0 and start == 0)
                                is_last = (epoch == policy_epochs - 1 and end >= collect_batch_size)

                                agent_optimizer.zero_grad(set_to_none = True)
                                num_micro = max(1, math.ceil((end - start) / micro_batch_size))
                                inv_micro = 1.0 / float(num_micro)
                                last_pg_metrics: tuple[torch.Tensor, ...] | None = None
                                for m_start in range(start, end, micro_batch_size):
                                    m_end = min(m_start + micro_batch_size, end)
                                    # Index directly so every minibatch tensor has storage_offset == 0 (required by TorchTPU compile).
                                    mb_idx = indices[m_start:m_end]
                                    mb_rollout = rollout[mb_idx]
                                    mb_qvalues = roll_qvalues[mb_idx]

                                    with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                        mb_agent_output = agent_model(rollout = mb_rollout)

                                    mb_avail_probs_new = mb_agent_output.avail_probs.float()
                                    (
                                        agent_loss_mean,
                                        pg_loss_m,
                                        kl_unif_m,
                                        kl_ref_m,
                                        clip_frac_m,
                                        adv_mean_m,
                                        adv_std_m,
                                    ) = policy_post_fwd_fn(
                                        mb_rollout,
                                        mb_qvalues,
                                        mb_avail_probs_new,
                                        clip_coef_t,
                                        reg_coef_t,
                                    )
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

                        for tag, mdict in deferred_policy_metrics:
                            runtime.capture_metrics(
                                {f"{tag}/{k}": runtime.reduce_mean(v) for k, v in mdict.items()}
                            )

                        # Critic updates — first epoch uses fresh rollout (on-policy),
                        # remaining epochs sample uniformly from replay.
                        collect_batch = rollout.select(*replay_keys)
                        if collect_batch.device != runtime.device:
                            collect_batch = collect_batch.to(runtime.device)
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

                                perm = torch.randperm(total_trajectories, device = runtime.device)

                                for start in range(0, total_trajectories, mini_batch_size):
                                    end = min(start + mini_batch_size, total_trajectories)
                                    if end <= start:
                                        continue

                                    is_first_critic = (aux_ep == 0 and start == 0)
                                    is_last_critic = (aux_ep == aux_phase_epochs - 1 and end >= collect_batch_size)

                                    critic_optimizer.zero_grad(set_to_none = True)
                                    num_micro = max(1, math.ceil((end - start) / micro_batch_size))
                                    inv_micro = 1.0 / float(num_micro)
                                    last_qv_metrics: tuple[torch.Tensor, torch.Tensor] | None = None
                                    for m_start in range(start, end, micro_batch_size):
                                        m_end = min(m_start + micro_batch_size, end)
                                        mb_rollout = collect_batch[perm[m_start:m_end]]

                                        with torch.no_grad():
                                            with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                                mb_agent_output = agent_model(rollout = mb_rollout)
                                            mb_avail_probs_new = mb_agent_output.avail_probs.float()

                                        with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                            mb_critic_out = critic_model(
                                                rollout = mb_rollout,
                                                avail_probs_for_value = mb_avail_probs_new,
                                            )
                                        mb_taken_qvalues = mb_critic_out.taken_qvalues.float()
                                        mb_state_value_pi = mb_critic_out.state_values.float()

                                        qv_lbd_loss_mean, qv_td1_loss_mean = critic_post_fwd_fn(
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
                                        last_qv_metrics = (qv_lbd_loss_mean.detach(), qv_td1_loss_mean)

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

                                # Sample replay for next epoch (transfer compact bit-packed T-bucketed batch over PCIe!).
                                if aux_ep + 1 < aux_phase_epochs:
                                    if next_replay_future is not None:
                                        host_replay = next_replay_future.result()
                                    else:
                                        host_replay = _sample_replay_host(collect_batch_size)
                                    collect_batch = _to_train_device(host_replay)
                        finally:
                            if callable(clear_vocab):
                                clear_vocab()

                        for tag, mdict in deferred_critic_metrics:
                            runtime.capture_metrics(
                                {f"{tag}/{k}": runtime.reduce_mean(v) for k, v in mdict.items()}
                            )

                        if not lazy_zero_beta_ema:
                            agent_model_merge_updater.step(iteration = iteration)

                        runtime.capture_metrics(
                            {
                                "agent/learning_rate": sched.agent_lr,
                                "agent/clip_coef": sched.clip_coef,
                                "agent/reg_coef": sched.reg_coef,
                                "critic/learning_rate": critic_lr,
                                "buffer/replay_buffer_size": runtime.reduce_sum(len(replay_buffer)),
                            }
                        )

                        rollout = None
                        roll_qvalues = None
                        collect_batch = None
                        runtime.log_metrics()
                        runtime.progress_bar_step()
                        need_ckpt = runtime.checkpoint_due()
                        need_eval = runtime.evaluation_due()
                        time_budget_hit = runtime.time_budget_exceeded()
                        should_stop = bool(stop_guard.stop_requested or time_budget_hit)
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
                if prefetch_pool is not None:
                    prefetch_pool.shutdown(wait = True)


def run(cfg) -> None:
    VRPOTrainer(cfg).run()


__all__ = ["VRPOTrainer", "run"]
