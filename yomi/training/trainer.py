from __future__ import annotations

import torch
import torch.distributed as dist

from marvel.device import import_tpu_if_available, is_tpu_device, tpu_eager_mode_context
from marvel.optim.common import apply_learning_rate
from marvel.runtime.checkpoints import CheckpointState
from marvel.runtime.persistence import GracefulStopGuard
from marvel.training.trainer import AlgorithmTrainer

from yomi.config import TrainConfig
from yomi.model import BeliefDecoderConcat
from yomi.training.step import compute_batch_metrics, run_training_step
from yomi.training.workflow import YomiTrainingWorkflow


import_tpu_if_available()
torch.set_float32_matmul_precision("high")
if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
    torch.backends.cuda.matmul.allow_tf32 = True


class BeliefTrainer(AlgorithmTrainer):
    """Yomi supervised-belief trainer built on MARVEL runtime/trainer contracts."""

    cfg: TrainConfig

    def _default_runtime_factory(self, cfg: TrainConfig) -> YomiTrainingWorkflow:
        return YomiTrainingWorkflow(cfg, game = cfg.game)

    @staticmethod
    def _batch_scalar(batch: object, key: str) -> int:
        tensor = batch[key]  # type: ignore[index]
        if int(tensor.numel()) <= 0:
            raise RuntimeError(f"Collection metadata field {key!r} is empty.")
        return int(tensor.reshape(-1)[0].detach().cpu().item())

    def run(self) -> None:
        runtime = self._make_runtime()
        self._set_seed(runtime)

        with runtime, tpu_eager_mode_context("defer_and_fuse"):
            device = runtime.device
            if is_tpu_device(device):
                torch.set_float32_matmul_precision("medium")
            pad_token = int(runtime.game.PAD_TOKEN)

            policy_checkpoint_path = runtime.resolve_policy_checkpoint_path(self.cfg.policy_checkpoint_path)
            policy = runtime.load_frozen_policy(checkpoint_path = policy_checkpoint_path)

            model_base = BeliefDecoderConcat(game = runtime.game, model_cfg = self.cfg.model).to(device)
            optimizer = model_base.configure_optimizer(
                lr = float(self.cfg.base_lr),
                optimizer = self.cfg.optimizer,
            )
            model = runtime.prepare(model_base)
            model_params = list(model_base.parameters())
            grad_max_norm_f = float(self.cfg.optimizer.grad_max_norm)

            def _yomi_clip_and_step() -> None:
                torch.nn.utils.clip_grad_norm_(model_params, grad_max_norm_f)
                optimizer.step()

            clip_and_step_fn = (
                torch.compile(_yomi_clip_and_step, backend = "tpu", dynamic = False)
                if (bool(getattr(self.cfg, "use_compile", False)) and is_tpu_device(device))
                else _yomi_clip_and_step
            )
            cuda_mb = int(getattr(self.cfg, "cuda_micro_batch_size", 512) or 0) if device.type == "cuda" else 0
            cuda_dyn = bool(getattr(self.cfg, "cuda_dynamic_seq_slice", True)) and (device.type == "cuda")

            state = CheckpointState({
                "model_state_dict": model,
                "optimizer_state_dict": optimizer,
                "iteration": 0,
            })
            runtime.resume(state)

            action_root_collector = runtime.make_action_root_collector(
                policy = policy,
                pad_token = pad_token,
            )
            collect_warmup_steps = int(runtime.collect_warmup_steps)
            if collect_warmup_steps > 0:
                local_rollout_batch_size = int(runtime.local_rollout_batch_size)
                action_root_collector.warm_start_staggered(
                    warmup_steps = collect_warmup_steps,
                    global_env_start = int(runtime.rank) * local_rollout_batch_size,
                    global_env_count = int(self.cfg.rollout_batch_size),
                    seed = int(self.cfg.seed) + 104729 * (int(runtime.rank) + 1),
                )

            total_iterations = int(self.cfg.total_iterations)
            stable_iters = int(total_iterations * float(self.cfg.lr_stable_fraction)) if total_iterations > 0 else 0
            decay_denominator = max(total_iterations - stable_iters, 1)
            validation_interval = int(self.cfg.validation_interval)
            if validation_interval <= 0:
                raise ValueError(f"validation_interval must be positive, got {validation_interval}.")
            first_validation_iteration = (
                validation_interval if total_iterations <= 0 else min(validation_interval, total_iterations)
            )
            collect_interval = int(runtime.collect_interval)
            validation_batch = None

            last_saved_iteration = int(state.iteration)
            with GracefulStopGuard() as stop_guard:
                for iteration in runtime:
                    lr_scale = (
                        1.0
                        if (total_iterations <= 0 or iteration <= stable_iters)
                        else max(0.0, float(total_iterations - iteration) / float(decay_denominator))
                    )
                    current_lr = float(self.cfg.base_lr) * float(lr_scale)
                    apply_learning_rate(optimizer, current_lr)

                    batch = action_root_collector.collect(collect_interval = collect_interval)
                    step_metrics = run_training_step(
                        model = model,
                        optimizer = optimizer,
                        batch = batch,
                        pad_token = pad_token,
                        grad_max_norm = float(self.cfg.optimizer.grad_max_norm),
                        reward_to_go_loss_weight = float(self.cfg.reward_to_go_loss_weight),
                        amp_dtype = getattr(self.cfg, "amp_dtype", "none"),
                        clip_and_step_fn = clip_and_step_fn,
                        micro_batch_size = cuda_mb,
                        dynamic_seq_slice = cuda_dyn,
                    )

                    batch_n = int(batch.batch_size[0])
                    local_loss_weighted = float(step_metrics["loss"]) * float(batch_n)
                    local_belief_loss_weighted = float(step_metrics.get("belief_loss", step_metrics["loss"])) * float(batch_n)
                    local_accuracy_weighted = float(step_metrics["token_accuracy"]) * float(batch_n)
                    has_rtg_loss = "reward_to_go_loss" in step_metrics
                    has_rtg_mae = "reward_to_go_mae" in step_metrics
                    local_reward_loss_weighted = float(step_metrics["reward_to_go_loss"]) * float(batch_n) if has_rtg_loss else 0.0
                    local_reward_mae_weighted = float(step_metrics["reward_to_go_mae"]) * float(batch_n) if has_rtg_mae else 0.0
                    local_completed_episodes = self._batch_scalar(batch, "collection_completed_episodes")
                    local_env_steps = self._batch_scalar(batch, "collection_env_steps")
                    local_interval_chunks = self._batch_scalar(batch, "collection_interval_chunks")

                    # Fused single all_reduce for all 9 iteration telemetry scalars (replaces 9 separate NCCL round-trips).
                    stats_vec = torch.tensor(
                        [
                            float(batch_n),
                            local_loss_weighted,
                            local_belief_loss_weighted,
                            local_accuracy_weighted,
                            float(local_completed_episodes),
                            float(local_env_steps),
                            float(local_interval_chunks),
                            local_reward_loss_weighted,
                            local_reward_mae_weighted,
                        ],
                        dtype = torch.float64,
                        device = device if (runtime.distributed.enabled and dist.get_backend() == "nccl") else torch.device("cpu"),
                    )
                    if runtime.distributed.enabled:
                        dist.all_reduce(stats_vec, op = dist.ReduceOp.SUM)
                    s_list = stats_vec.cpu().tolist()
                    collected_rows = int(round(s_list[0]))
                    if collected_rows <= 0:
                        raise RuntimeError("No training sequences after cross-rank reduction.")

                    loss_value = float(s_list[1] / float(collected_rows))
                    belief_loss_value = float(s_list[2] / float(collected_rows))
                    token_accuracy = float(s_list[3] / float(collected_rows))
                    completed_episodes = int(round(s_list[4]))
                    env_steps = int(round(s_list[5]))
                    interval_chunks = int(round(s_list[6]))

                    metrics = {
                        "belief_train/loss": float(loss_value),
                        "belief_train/nll_loss": float(belief_loss_value),
                        "belief_train/token_acc": float(token_accuracy),
                        "belief_train/learning_rate": float(current_lr),
                        "belief_train/root_count": float(collected_rows),
                        "belief_train/completed_episodes": float(completed_episodes),
                        "belief_train/env_steps": float(env_steps),
                        "belief_train/interval_chunks": float(interval_chunks),
                    }
                    if has_rtg_loss:
                        metrics["belief_train/rtg_loss"] = float(s_list[7] / float(collected_rows))
                    if has_rtg_mae:
                        metrics["belief_train/rtg_mae"] = float(s_list[8] / float(collected_rows))
                    validation_due = iteration >= first_validation_iteration and (
                        iteration == first_validation_iteration or iteration % validation_interval == 0
                    )
                    if validation_due:
                        if validation_batch is None:
                            val_chunks = max(1, int(getattr(self.cfg, "validation_chunks", 1) or 1))
                            if val_chunks == 1:
                                validation_batch = action_root_collector.collect(
                                    collect_interval = collect_interval,
                                )
                            else:
                                collected_val = [
                                    action_root_collector.collect(collect_interval = collect_interval)
                                    for _ in range(val_chunks)
                                ]
                                validation_batch = action_root_collector._cat_chunks(collected_val)
                        validation_metrics = compute_batch_metrics(
                            model = model,
                            batch = validation_batch,
                            pad_token = pad_token,
                            reward_to_go_loss_weight = float(self.cfg.reward_to_go_loss_weight),
                            amp_dtype = getattr(self.cfg, "amp_dtype", "none"),
                            micro_batch_size = cuda_mb,
                            dynamic_seq_slice = cuda_dyn,
                        )
                        validation_batch_n = int(validation_batch.batch_size[0])
                        total_validation_rows = int(runtime.reduce_sum(validation_batch_n) or 0)
                        if total_validation_rows <= 0:
                            raise RuntimeError("No validation sequences after cross-rank reduction.")
                        validation_loss_weighted = float(validation_metrics["loss"]) * float(validation_batch_n)
                        validation_belief_loss_weighted = (
                            float(validation_metrics.get("belief_loss", validation_metrics["loss"]))
                            * float(validation_batch_n)
                        )
                        validation_accuracy_weighted = float(validation_metrics["token_accuracy"]) * float(validation_batch_n)
                        validation_loss_sum = float(runtime.reduce_sum(float(validation_loss_weighted)) or 0.0)
                        validation_belief_loss_sum = float(
                            runtime.reduce_sum(float(validation_belief_loss_weighted)) or 0.0
                        )
                        validation_accuracy_sum = float(runtime.reduce_sum(float(validation_accuracy_weighted)) or 0.0)
                        metrics["belief_val/loss"] = float(validation_loss_sum / float(total_validation_rows))
                        metrics["belief_val/nll_loss"] = float(validation_belief_loss_sum / float(total_validation_rows))
                        metrics["belief_val/token_acc"] = float(validation_accuracy_sum / float(total_validation_rows))
                        if "reward_to_go_loss" in validation_metrics:
                            validation_reward_loss_weighted = (
                                float(validation_metrics["reward_to_go_loss"]) * float(validation_batch_n)
                            )
                            validation_reward_loss_sum = float(
                                runtime.reduce_sum(float(validation_reward_loss_weighted)) or 0.0
                            )
                            metrics["belief_val/rtg_loss"] = float(
                                validation_reward_loss_sum / float(total_validation_rows)
                            )
                        if "reward_to_go_mae" in validation_metrics:
                            validation_reward_mae_weighted = (
                                float(validation_metrics["reward_to_go_mae"]) * float(validation_batch_n)
                            )
                            validation_reward_mae_sum = float(
                                runtime.reduce_sum(float(validation_reward_mae_weighted)) or 0.0
                            )
                            metrics["belief_val/rtg_mae"] = float(
                                validation_reward_mae_sum / float(total_validation_rows)
                            )

                    runtime.capture_metrics(metrics)
                    if runtime.param_stats_due():
                        runtime.capture_param_stats(model_base, "belief_stats")
                    runtime.log_metrics()
                    runtime.progress_bar_step()

                    need_ckpt = runtime.checkpoint_due()
                    time_budget_hit = runtime.time_budget_exceeded()
                    should_stop = bool(stop_guard.stop_requested or time_budget_hit)
                    if runtime.distributed.enabled:
                        sync_flags = runtime.broadcast_object(
                            (bool(time_budget_hit), bool(should_stop)),
                            src = 0,
                        )
                        time_budget_hit, should_stop = bool(sync_flags[0]), bool(sync_flags[1])
                    if need_ckpt:
                        runtime.save_checkpoint(state)
                        last_saved_iteration = int(iteration)
                    if should_stop:
                        if runtime.is_primary and int(iteration) > last_saved_iteration:
                            if stop_guard.stop_requested:
                                print(
                                    f"[YomiGracefulStop] Signal {stop_guard.received_signal} received; "
                                    f"flushing checkpoint at iteration {iteration}."
                                )
                            else:
                                print(
                                    f"[YomiTimeBudget] Reached time budget "
                                    f"({runtime.elapsed_train_seconds():.1f}s / {runtime.max_train_seconds:.1f}s); "
                                    f"flushing checkpoint at iteration {iteration}."
                                )
                            runtime.save_checkpoint(state)
                            last_saved_iteration = int(iteration)
                        break


__all__ = ["BeliefTrainer"]
