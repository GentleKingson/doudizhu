from __future__ import annotations

import math
import torch
import torch.nn as nn

from marvel.device import autocast_context, is_tpu_device
from marvel.model import Agent
from marvel.optim.common import ExponentialMovingAverageUpdater, apply_learning_rate
from marvel.runtime.checkpoints import CheckpointState
from marvel.runtime.persistence import GracefulStopGuard
from marvel.training.gae import compute_gae_from_value, mix_doudizhu_win_rewards
from marvel.training.losses import compute_clipped_pg_loss, compute_value_loss
from marvel.training.trainer import AlgorithmTrainer


class IPPOTrainer(AlgorithmTrainer):
    def run(self) -> None:
        cfg = self.cfg
        runtime = self._make_runtime()
        self._set_seed(runtime)

        with runtime:
            agent_model_base = Agent(cfg, enable_value_head = True).to(runtime.device)
            agent_model_merged = Agent(cfg, enable_value_head = True).to(runtime.device)
            agent_model_merge_updater = ExponentialMovingAverageUpdater(
                model = agent_model_base,
                merged_model = agent_model_merged,
                beta = cfg.agent_merging_beta,
            )

            agent_optimizer = agent_model_base.configure_optimizer(lr = cfg.ppo.base_lr, optimizer = cfg.optimizer)

            state = CheckpointState({
                "agent_resume_state_dict": agent_model_base,
                "agent_state_dict": agent_model_merged,
                "agent_optimizer_state_dict": agent_optimizer,
                "iteration": 0,
                "total_env_steps": 0,
                "total_game_steps": 0,
            })
            runtime.resume(state)
            agent_model_merge_updater.set_reference_iteration(state.iteration)

            agent_model = runtime.prepare(agent_model_base)
            on_tpu = is_tpu_device(runtime.device)
            compile_step = (
                bool(getattr(cfg, "use_compile", False))
                and bool(getattr(cfg, "compile_train_step", True))
                and on_tpu
            )
            grad_accum_steps = max(1, int(getattr(cfg, "grad_accum_steps", 1)))
            lazy_zero_beta_ema = float(cfg.agent_merging_beta) == 0.0
            win_reward_weight = float(getattr(cfg, "doudizhu_win_reward_weight", 0.0) or 0.0)
            if not (0.0 <= win_reward_weight <= 1.0):
                raise ValueError(f"doudizhu_win_reward_weight must be in [0.0, 1.0]; got {win_reward_weight}.")
            if win_reward_weight > 0.0 and not str(cfg.game_identifier).startswith("DouDiZhu"):
                raise ValueError("doudizhu_win_reward_weight requires a DouDiZhu game.")
            role_balanced_adv = bool(getattr(cfg, "role_balanced_advantage", False))
            agent_params = list(agent_model_base.parameters())

            def _agent_clip_and_step() -> None:
                nn.utils.clip_grad_norm_(agent_params, cfg.optimizer.grad_max_norm)
                agent_optimizer.step()

            def _ippo_post_fwd(mb_rollout, mb_avail_probs_new, mb_player_value, mb_adv, mb_val_target, clip_t, reg_t):
                pg_loss = compute_clipped_pg_loss(
                    mb_rollout,
                    clip_coef = clip_t,
                    avail_probs_new = mb_avail_probs_new,
                    player_advantage = mb_adv,
                    role_balanced_advantage = role_balanced_adv,
                )
                value_loss = compute_value_loss(
                    mb_rollout,
                    player_state_value_pred = mb_player_value,
                    player_state_value_target = mb_val_target,
                )
                total_loss = (
                    pg_loss.pg_loss_mean
                    + reg_t * pg_loss.kl_unif_mean
                    + cfg.value_loss_coef * value_loss.value_loss_mean
                )
                return (
                    total_loss,
                    pg_loss.pg_loss_mean.detach(),
                    pg_loss.kl_unif_mean.detach(),
                    pg_loss.kl_ref_mean.detach(),
                    pg_loss.clip_frac.detach(),
                    value_loss.value_loss_mean.detach(),
                    pg_loss.adv_mean.detach(),
                    pg_loss.adv_std.detach(),
                )

            if compile_step:
                agent_clip_and_step = torch.compile(_agent_clip_and_step, backend = "tpu", dynamic = False)
                gae_from_v_fn = torch.compile(compute_gae_from_value, backend = "tpu", dynamic = False)
                ippo_post_fwd_fn = torch.compile(_ippo_post_fwd, backend = "tpu", dynamic = False)
            else:
                agent_clip_and_step = _agent_clip_and_step
                gae_from_v_fn = compute_gae_from_value
                ippo_post_fwd_fn = _ippo_post_fwd

            clip_coef_t = torch.tensor(float(cfg.ppo.base_clip_coef), dtype = torch.float32, device = runtime.device)
            reg_coef_t = torch.tensor(float(cfg.ppo.base_reg_coef), dtype = torch.float32, device = runtime.device)

            policy_epochs = cfg.ppo.agent_epoch
            amp_dtype = getattr(cfg, "amp_dtype", "none")
            chunked_eval = bool(getattr(cfg, "chunked_critic_eval", True))

            last_saved_iteration = int(state.iteration)
            with GracefulStopGuard() as stop_guard:
                for iteration in runtime:
                    sched = self._compute_agent_schedule(iteration)
                    apply_learning_rate(agent_optimizer, sched.agent_lr)
                    clip_coef_t.fill_(float(sched.clip_coef))
                    reg_coef_t.fill_(float(sched.reg_coef))

                    rollout = runtime.collect_trajectories(agent_model = agent_model)
                    runtime.log_rollouts(rollout = rollout)
                    collect_batch_size = int(rollout["num_steps"].shape[0])
                    mini_batch_size = max(1, math.ceil(collect_batch_size / cfg.mini_batches))
                    micro_batch_size = max(1, math.ceil(mini_batch_size / grad_accum_steps))

                    with torch.no_grad():
                        if chunked_eval and collect_batch_size > micro_batch_size:
                            sv_chunks = []
                            for start in range(0, collect_batch_size, micro_batch_size):
                                end = min(start + micro_batch_size, collect_batch_size)
                                chunk_rollout = rollout[start:end].clone() if (on_tpu and start > 0) else rollout[start:end]
                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                    sv_out = agent_model(rollout = chunk_rollout)
                                sv_chunks.append(sv_out.state_values.detach().float())
                            roll_state_values = torch.cat(sv_chunks, dim = 0)
                        else:
                            with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                roll_agent_output = agent_model(rollout = rollout)
                            roll_state_values = roll_agent_output.state_values.detach().float()
                        gae_rewards = (
                            mix_doudizhu_win_rewards(rollout["rewards"], win_reward_weight)
                            if win_reward_weight > 0.0
                            else None
                        )
                        roll_gae = gae_from_v_fn(
                            rollout,
                            roll_state_values,
                            discount_gamma = cfg.discount_gamma,
                            gae_lambda = cfg.ppo.gae_lambda,
                            rewards_override = gae_rewards,
                        )

                    log_param_stats = runtime.param_stats_due()

                    deferred_metrics: list[tuple[str, dict[str, torch.Tensor]]] = []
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
                            last_metrics: tuple[torch.Tensor, ...] | None = None
                            for m_start in range(start, end, micro_batch_size):
                                m_end = min(m_start + micro_batch_size, end)
                                mb_idx = indices[m_start:m_end]
                                mb_rollout = rollout[mb_idx]

                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                    mb_agent_output = agent_model(rollout = mb_rollout)

                                (
                                    agent_loss_mean,
                                    pg_loss_m,
                                    kl_unif_m,
                                    kl_ref_m,
                                    clip_frac_m,
                                    val_loss_m,
                                    adv_mean_m,
                                    adv_std_m,
                                ) = ippo_post_fwd_fn(
                                    mb_rollout,
                                    mb_agent_output.avail_probs.float(),
                                    mb_agent_output.player_state_value.float(),
                                    roll_gae.player_advantage[mb_idx],
                                    roll_gae.player_state_value[mb_idx],
                                    clip_coef_t,
                                    reg_coef_t,
                                )
                                scaled_loss = agent_loss_mean if num_micro == 1 else (agent_loss_mean * inv_micro)
                                scaled_loss.backward()
                                last_metrics = (
                                    pg_loss_m,
                                    kl_unif_m,
                                    kl_ref_m,
                                    clip_frac_m,
                                    val_loss_m,
                                    adv_mean_m,
                                    adv_std_m,
                                )

                            if is_first and log_param_stats:
                                nn.utils.clip_grad_norm_(agent_params, cfg.optimizer.grad_max_norm)
                                runtime.capture_param_stats(agent_model_base, "agent_stats")
                                agent_optimizer.step()
                            else:
                                agent_clip_and_step()

                            if (is_first or is_last) and last_metrics is not None:
                                tag = "agent_initial" if is_first else "agent"
                                pg_loss_m, kl_unif_m, kl_ref_m, clip_frac_m, val_loss_m, adv_mean_m, adv_std_m = last_metrics
                                deferred_metrics.append(
                                    (
                                        tag,
                                        {
                                            "pg_loss": pg_loss_m,
                                            "kl_unif": kl_unif_m,
                                            "kl_ref": kl_ref_m,
                                            "clip_frac": clip_frac_m,
                                            "value_loss": val_loss_m,
                                            "adv_mean": adv_mean_m,
                                            "adv_std": adv_std_m,
                                        },
                                    )
                                )

                    for tag, mdict in deferred_metrics:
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
                        }
                    )

                    rollout = None
                    roll_agent_output = None
                    roll_state_values = None
                    roll_gae = None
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


def run(cfg) -> None:
    IPPOTrainer(cfg).run()


__all__ = ["IPPOTrainer", "run"]
