from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import math

import torch
import torch.nn as nn

from marvel.buffer import BufferConfig, TrajectoryBuffer, trajectory_field_specs
from marvel.config import TrainConfig
from marvel.device import autocast_context, is_tpu_device, resolve_device
from marvel.model import Agent, CentralCritic
from marvel.optim.common import ExponentialMovingAverageUpdater, apply_learning_rate
from marvel.runtime.checkpoints import CheckpointState
from marvel.runtime.persistence import GracefulStopGuard
from marvel.training.gae import compute_gae_from_qvalue
from marvel.training.losses import compute_clipped_pg_loss, compute_qvalue_loss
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
                and is_tpu_device(runtime.device)
            )
            agent_params = list(agent_model_base.parameters())
            critic_params = list(critic_model_base.parameters())
            if compile_step:
                agent_opt_step = torch.compile(agent_optimizer.step, backend = "tpu", dynamic = False)
                critic_opt_step = torch.compile(critic_optimizer.step, backend = "tpu", dynamic = False)
                agent_clip_grad = torch.compile(
                    lambda: nn.utils.clip_grad_norm_(agent_params, cfg.optimizer.grad_max_norm),
                    backend = "tpu",
                    dynamic = False,
                )
                critic_clip_grad = torch.compile(
                    lambda: nn.utils.clip_grad_norm_(critic_params, cfg.optimizer.grad_max_norm),
                    backend = "tpu",
                    dynamic = False,
                )
                gae_from_q_fn = torch.compile(compute_gae_from_qvalue, backend = "tpu", dynamic = False)
                pg_loss_fn = torch.compile(compute_clipped_pg_loss, backend = "tpu", dynamic = False)
                qv_loss_fn = torch.compile(compute_qvalue_loss, backend = "tpu", dynamic = False)
            else:
                agent_opt_step = agent_optimizer.step
                critic_opt_step = critic_optimizer.step
                agent_clip_grad = lambda: nn.utils.clip_grad_norm_(agent_params, cfg.optimizer.grad_max_norm)
                critic_clip_grad = lambda: nn.utils.clip_grad_norm_(critic_params, cfg.optimizer.grad_max_norm)
                gae_from_q_fn = compute_gae_from_qvalue
                pg_loss_fn = compute_clipped_pg_loss
                qv_loss_fn = compute_qvalue_loss

            P = int(get_game_attr(game, "num_players"))

            policy_epochs = cfg.ppo.agent_epoch
            aux_phase_epochs = cfg.vrpo.aux_epoch

            use_vocab_ids = bool(
                callable(getattr(agent_model_base, "_use_action_vocab", None))
                and agent_model_base._use_action_vocab()
                and callable(getattr(critic_model_base, "_use_action_vocab", None))
                and critic_model_base._use_action_vocab()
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

            try:
                last_saved_iteration = int(state.iteration)
                with GracefulStopGuard() as stop_guard:
                    for iteration in runtime:
                        sched = self._compute_agent_schedule(iteration)
                        critic_lr = cfg.vrpo.base_lr * sched.critic_lr_scale
                        apply_learning_rate(agent_optimizer, sched.agent_lr)
                        apply_learning_rate(critic_optimizer, critic_lr)

                        rollout = runtime.collect_trajectories(agent_model = agent_model)
                        runtime.log_rollouts(rollout = rollout)
                        collect_batch_size = int(rollout["num_steps"].shape[0])
                        mini_batch_size = max(1, math.ceil(collect_batch_size / cfg.mini_batches))

                        with torch.no_grad():
                            if chunked_critic and collect_batch_size > mini_batch_size:
                                q_chunks = []
                                for start in range(0, collect_batch_size, mini_batch_size):
                                    end = min(start + mini_batch_size, collect_batch_size)
                                    with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                        q_out = critic_model(rollout = rollout[start:end])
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

                        # Prefetch first replay batch early so CPU random-gather overlaps the entire policy phase!
                        next_replay_future: Future | None = None
                        if prefetch_pool is not None and aux_phase_epochs > 1:
                            next_replay_future = prefetch_pool.submit(
                                replay_buffer.sample,
                                collect_batch_size,
                                keys = replay_keys,
                                cast_to_long = False,
                            )

                        log_param_stats = runtime.param_stats_due()

                        # Policy updates (defer metric .item() host syncs until end of phase!)
                        deferred_policy_metrics: list[tuple[str, dict[str, torch.Tensor]]] = []
                        for epoch in range(policy_epochs):
                            indices = torch.randperm(collect_batch_size, device = runtime.device)

                            for start in range(0, collect_batch_size, mini_batch_size):
                                end = min(start + mini_batch_size, collect_batch_size)
                                mb_indices = indices[start:end]
                                if mb_indices.shape[0] == 0:
                                    continue

                                is_first = (epoch == 0 and start == 0)
                                is_last = (epoch == policy_epochs - 1 and end >= collect_batch_size)

                                mb_rollout = rollout[mb_indices]

                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                    mb_agent_output = agent_model(rollout = mb_rollout)

                                mb_avail_probs_new = mb_agent_output.avail_probs.float()
                                mb_qvalues = roll_qvalues[mb_indices]

                                with torch.no_grad():
                                    mb_gae = gae_from_q_fn(
                                        mb_rollout,
                                        mb_qvalues,
                                        avail_probs_new = mb_avail_probs_new,
                                        discount_gamma = cfg.discount_gamma,
                                        gae_lambda = cfg.ppo.gae_lambda,
                                    )

                                pg_loss = pg_loss_fn(
                                    mb_rollout,
                                    clip_coef = sched.clip_coef,
                                    avail_probs_new = mb_avail_probs_new,
                                    player_advantage = mb_gae.player_advantage,
                                )

                                agent_loss_mean = pg_loss.pg_loss_mean + sched.reg_coef * pg_loss.kl_unif_mean

                                agent_optimizer.zero_grad(set_to_none = True)
                                agent_loss_mean.backward()
                                agent_clip_grad()
                                if is_first and log_param_stats:
                                    runtime.capture_param_stats(agent_model_base, "agent_stats")
                                agent_opt_step()

                                if is_first or is_last:
                                    tag = "agent_initial" if is_first else "agent"
                                    deferred_policy_metrics.append(
                                        (
                                            tag,
                                            {
                                                "pg_loss": pg_loss.pg_loss_mean.detach(),
                                                "kl_unif": pg_loss.kl_unif_mean.detach(),
                                                "kl_ref": pg_loss.kl_ref_mean.detach(),
                                                "clip_frac": pg_loss.clip_frac.detach(),
                                                "adv_mean": pg_loss.adv_mean.detach(),
                                                "adv_std": pg_loss.adv_std.detach(),
                                            },
                                        )
                                    )

                        for tag, mdict in deferred_policy_metrics:
                            runtime.capture_metrics(
                                {f"{tag}/{k}": runtime.reduce_mean(v) for k, v in mdict.items()}
                            )

                        # Critic updates — first epoch uses fresh rollout (on-policy),
                        # remaining epochs sample uniformly from replay.
                        collect_batch = rollout.select(*replay_keys).to(runtime.device)
                        deferred_critic_metrics: list[tuple[str, dict[str, torch.Tensor]]] = []
                        refresh_vocab = getattr(agent_model_base, "refresh_action_vocab_cache", None)
                        clear_vocab = getattr(agent_model_base, "clear_action_vocab_cache", None)
                        if callable(refresh_vocab):
                            with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                refresh_vocab()
                        try:
                            for aux_ep in range(aux_phase_epochs):
                                if aux_ep > 0 and prefetch_pool is not None and aux_ep + 1 < aux_phase_epochs:
                                    next_replay_future = prefetch_pool.submit(
                                        replay_buffer.sample,
                                        collect_batch_size,
                                        keys = replay_keys,
                                        cast_to_long = False,
                                    )
                                elif aux_ep > 0:
                                    next_replay_future = None

                                total_trajectories = int(collect_batch.batch_size[0])
                                if total_trajectories == 0:
                                    continue

                                perm = torch.randperm(total_trajectories, device = runtime.device)

                                for start in range(0, total_trajectories, mini_batch_size):
                                    end = min(start + mini_batch_size, total_trajectories)
                                    batch_idx = perm[start:end]
                                    if batch_idx.numel() == 0:
                                        continue

                                    is_first_critic = (aux_ep == 0 and start == 0)
                                    is_last_critic = (aux_ep == aux_phase_epochs - 1 and end >= collect_batch_size)

                                    mb_rollout = collect_batch[batch_idx]

                                    with torch.no_grad():
                                        with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                            mb_agent_output = agent_model(rollout = mb_rollout)
                                        mb_avail_probs_new = mb_agent_output.avail_probs.float()

                                    with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                        mb_critic_out = critic_model(rollout = mb_rollout)
                                    mb_qvalues = mb_critic_out.qvalues.float()

                                    with torch.no_grad():
                                        mb_gae = gae_from_q_fn(
                                            mb_rollout,
                                            mb_qvalues,
                                            avail_probs_new = mb_avail_probs_new,
                                            discount_gamma = cfg.discount_gamma,
                                            gae_lambda = cfg.vrpo.gae_lambda,
                                        )

                                    qvalue_loss = qv_loss_fn(
                                        mb_rollout,
                                        mb_qvalues,
                                        qvalue_lbd_true = mb_gae.qvalue_lbd_true,
                                        qvalue_td1_true = mb_gae.qvalue_td1_true,
                                    )
                                    qv_lbd_loss_mean = qvalue_loss.qv_lbd_loss_mean
                                    qv_td1_loss_mean = qvalue_loss.qv_td1_loss_mean

                                    critic_optimizer.zero_grad(set_to_none = True)
                                    qv_lbd_loss_mean.backward()
                                    critic_clip_grad()
                                    if is_first_critic and log_param_stats:
                                        runtime.capture_param_stats(critic_model_base, "critic_stats")
                                    critic_opt_step()

                                    if is_first_critic or is_last_critic:
                                        tag = "critic_initial" if is_first_critic else "critic"
                                        deferred_critic_metrics.append(
                                            (
                                                tag,
                                                {
                                                    "qv_lbd_loss": qv_lbd_loss_mean.detach(),
                                                    "qv_td1_loss": qv_td1_loss_mean.detach(),
                                                },
                                            )
                                        )

                                # Sample replay for next epoch (transfer compact uint8/int16 over PCIe, cast on TPU!).
                                if aux_ep + 1 < aux_phase_epochs:
                                    if next_replay_future is not None:
                                        host_replay = next_replay_future.result()
                                        collect_batch = TrajectoryBuffer.restore_long_dtypes(
                                            host_replay.to(runtime.device)
                                        )
                                    else:
                                        host_replay = replay_buffer.sample(
                                            collect_batch_size,
                                            keys = replay_keys,
                                            cast_to_long = False,
                                        )
                                        collect_batch = TrajectoryBuffer.restore_long_dtypes(
                                            host_replay.to(runtime.device)
                                        )
                        finally:
                            if callable(clear_vocab):
                                clear_vocab()

                        for tag, mdict in deferred_critic_metrics:
                            runtime.capture_metrics(
                                {f"{tag}/{k}": runtime.reduce_mean(v) for k, v in mdict.items()}
                            )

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
                        if runtime.checkpoint_due():
                            runtime.save_checkpoint(state)
                            last_saved_iteration = int(iteration)
                        if runtime.evaluation_due():
                            runtime.evaluate(agent_policy = agent_model_merged)
                        if stop_guard.stop_requested:
                            if runtime.is_primary and int(iteration) > last_saved_iteration:
                                print(
                                    f"[GracefulStop] Signal {stop_guard.received_signal} received; "
                                    f"flushing checkpoint at iteration {iteration}."
                                )
                                runtime.save_checkpoint(state)
                                last_saved_iteration = int(iteration)
                            break
            finally:
                if prefetch_pool is not None:
                    prefetch_pool.shutdown(wait = True)


def run(cfg) -> None:
    VRPOTrainer(cfg).run()


__all__ = ["VRPOTrainer", "run"]
