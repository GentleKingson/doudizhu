"""Joint Actor + Critic distillation cold-start trainer for scaling MARVEL architectures on TPU/CUDA/CPU.

Collects self-play trajectories using a frozen Teacher (and optionally Student rollouts via DAgger
once Student converges) and minimizes:
  - Policy KL divergence:  KL(pi_teacher(.|s) || pi_student(.|s)) across all legal actions
  - Critic Q-value Huber:  Huber_{delta=10}(Q_student(s, a) - Q_teacher(s, a)) across all legal actions

Checkpoints use the exact standard MARVEL schema (`agent_resume_state_dict`, `agent_state_dict`,
`critic_state_dict`, optimizer states, `iteration`, `total_env_steps`, `total_game_steps`,
`train_config`) so the distilled checkpoint can immediately feed `marvel.train --resume-from ...
--no-resume-optimizer` or `marvel/eval/arena.py`.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import math
import time
from typing import Any

import torch
import torch.nn as nn
import tyro

from marvel.buffer import select_dynamic_seq_len, slice_rollout_to_len
from marvel.config import ModelConfig, OptimizerConfig, TrainConfig
from marvel.device import (
    autocast_context,
    default_device,
    import_tpu_if_available,
    is_tpu_device,
)
from marvel.model import Agent, CentralCritic
from marvel.optim.common import ExponentialMovingAverageUpdater, apply_learning_rate
from marvel.runtime.checkpoints import CheckpointManager, CheckpointState
from marvel.runtime.persistence import GracefulStopGuard
from marvel.training.losses import _huber_loss_elementwise
from marvel.training.workflow import TrainingWorkflow
from marvel.utils import configure_torch, set_global_seed

import_tpu_if_available()
torch.set_float32_matmul_precision("high")
if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
    torch.backends.cuda.matmul.allow_tf32 = True


@dataclass
class DistillConfig(TrainConfig):
    """Configuration for joint Actor + Critic distillation cold-start."""

    project_name: str = "marvel_distill"
    algo_name: str = "distill"
    device: str = field(default_factory = default_device)

    teacher_checkpoint: str = ""
    teacher_agent_key: str = "agent_state_dict"
    teacher_critic_key: str = "critic_state_dict"

    distill_lr: float = 1.0e-3
    distill_min_lr: float = 1.0e-4
    distill_epochs: int = 2
    critic_loss_weight: float = 1.0
    huber_delta: float = 10.0

    # Rollout mix: alternate greedy (temp=0) and stochastic (temp=1.0) teacher rollouts,
    # plus optional Student DAgger rollouts after dagger_start_iteration to eliminate covariate shift.
    greedy_rollout_every: int = 3
    dagger_start_iteration: int = 0
    dagger_every: int = 4

    # Default scaled MXU-aligned Student architecture (256/384/6L/8H: 7.40M Agent, 15.37M Critic).
    model: ModelConfig = field(
        default_factory = lambda: ModelConfig(
            architecture = "v1.3",
            history_dim = 256,
            feature_dim = 384,
            decoder_layers = 6,
            decoder_heads = 8,
            state_layers = 4,
            action_layers = 2,
            fuse_layers = 2,
        )
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if float(self.distill_lr) <= 0.0:
            raise ValueError(f"distill_lr must be positive; got {self.distill_lr}.")
        if float(self.distill_min_lr) < 0.0:
            raise ValueError(f"distill_min_lr must be non-negative; got {self.distill_min_lr}.")
        if int(self.distill_epochs) <= 0:
            raise ValueError(f"distill_epochs must be positive; got {self.distill_epochs}.")
        if float(self.critic_loss_weight) < 0.0:
            raise ValueError(f"critic_loss_weight must be non-negative; got {self.critic_loss_weight}.")


def compute_policy_distill_loss(
    rollout: Any,
    *,
    student_probs: torch.Tensor,
    teacher_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked KL(teacher || student) and top-1 action agreement across valid acting steps."""
    num_steps = rollout["num_steps"]
    player_ids = rollout["player_ids"]
    avail_weights = rollout["avail_weights"]

    B, T = player_ids.shape
    time_range = torch.arange(T, device = player_ids.device).unsqueeze(0)
    player_mask = (time_range < num_steps.unsqueeze(1)) & (player_ids >= 0)
    mask_f = player_mask.to(dtype = student_probs.dtype)
    valid_count = mask_f.sum().clamp(min = 1.0)

    avail_mask = (avail_weights != 0) & player_mask.unsqueeze(-1)
    avail_f = avail_mask.to(dtype = student_probs.dtype)

    eps = 1e-9
    p_t = teacher_probs * avail_f
    p_s = student_probs * avail_f
    kl_step = (p_t * ((p_t + eps).log() - (p_s + eps).log()) * avail_f).sum(dim = -1)
    kl_mean = (kl_step * mask_f).sum() / valid_count

    neg_inf = -1.0
    t_top1 = torch.where(avail_mask, teacher_probs, torch.full_like(teacher_probs, neg_inf)).argmax(dim = -1)
    s_top1 = torch.where(avail_mask, student_probs, torch.full_like(student_probs, neg_inf)).argmax(dim = -1)
    agree = ((t_top1 == s_top1).to(dtype = student_probs.dtype) * mask_f).sum() / valid_count
    return kl_mean, agree


def compute_critic_distill_loss(
    rollout: Any,
    *,
    student_qvalues: torch.Tensor,
    teacher_qvalues: torch.Tensor,
    huber_delta: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked Huber loss and MAE between Student and Teacher [B, T, A, P] Q-values."""
    num_steps = rollout["num_steps"]
    player_ids = rollout["player_ids"]
    avail_weights = rollout["avail_weights"]

    B, T = player_ids.shape
    time_range = torch.arange(T, device = player_ids.device).unsqueeze(0)
    history_mask = (time_range < num_steps.unsqueeze(1)) & (player_ids >= -1)
    avail_mask = (avail_weights != 0) & history_mask.unsqueeze(-1)
    mask_4d = avail_mask.unsqueeze(-1).expand_as(student_qvalues).to(dtype = student_qvalues.dtype)
    valid_count = mask_4d.sum().clamp(min = 1.0)

    huber = _huber_loss_elementwise(student_qvalues, teacher_qvalues, delta = float(huber_delta))
    huber_mean = (huber * mask_4d).sum() / valid_count
    mae_mean = ((student_qvalues - teacher_qvalues).abs() * mask_4d).sum() / valid_count
    return huber_mean, mae_mean


def _ddp_sync_context(model: torch.nn.Module, *, should_sync: bool):
    if should_sync:
        return nullcontext()
    no_sync = getattr(model, "no_sync", None)
    return no_sync() if callable(no_sync) else nullcontext()


class JointDistillTrainer:
    """Joint Actor + Critic distillation trainer built on MARVEL's TrainingWorkflow."""

    def __init__(self, cfg: DistillConfig) -> None:
        self.cfg = cfg

    def _compute_lr(self, iteration: int) -> float:
        total = int(self.cfg.total_iterations)
        base = float(self.cfg.distill_lr)
        min_lr = float(self.cfg.distill_min_lr)
        if total <= 0:
            return base
        progress = min(max(float(iteration - 1) / float(max(total - 1, 1)), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (base - min_lr) * cosine

    def run(self) -> None:
        cfg = self.cfg
        if not str(cfg.teacher_checkpoint).strip():
            raise ValueError("DistillConfig.teacher_checkpoint must be provided.")

        runtime = TrainingWorkflow(cfg, game = cfg.game)
        set_global_seed(cfg.seed, offset = runtime.rank)
        amp_dtype = getattr(cfg, "amp_dtype", "none")
        on_tpu = is_tpu_device(runtime.device)
        on_cuda = runtime.device.type == "cuda"
        use_cuda_static_buckets = on_cuda and bool(getattr(cfg, "use_compile", False)) and (not bool(getattr(cfg, "compile_dynamic_shapes", False)))
        cuda_dynamic_slice = bool(getattr(cfg, "cuda_dynamic_seq_slice", True)) and on_cuda and (not use_cuda_static_buckets)
        dynamic_slice_align = 8
        grad_accum_steps = max(1, int(getattr(cfg, "grad_accum_steps", 1)))
        lazy_zero_beta_ema = float(cfg.agent_merging_beta) == 0.0

        with runtime:
            teacher_path = runtime.resolve_checkpoint_path(cfg.teacher_checkpoint, broadcast = True)
            teacher_payload = runtime.load_checkpoint_payload(teacher_path, device = runtime.device)
            teacher_cfg = Agent.resolve_checkpoint_config(teacher_payload, cfg = None)
            teacher_cfg.device = str(runtime.device)
            teacher_cfg.action_encoder_mode = cfg.action_encoder_mode
            teacher_cfg.use_sparse_encoding = cfg.use_sparse_encoding

            teacher_agent_base = Agent(teacher_cfg, enable_value_head = False).to(runtime.device)
            teacher_agent_base.load_checkpoint_payload(
                teacher_payload,
                checkpoint_state_key = cfg.teacher_agent_key,
                eval_mode = True,
                freeze_parameters = True,
            )
            teacher_critic_base = CentralCritic(teacher_cfg, output_mode = "qvalue").to(runtime.device)
            teacher_critic_base.load_checkpoint_payload(
                teacher_payload,
                checkpoint_state_key = cfg.teacher_critic_key,
                eval_mode = True,
                freeze_parameters = True,
            )
            teacher_payload = None
            if hasattr(teacher_agent_base, "refresh_action_vocab_cache"):
                with torch.inference_mode(), autocast_context(runtime.device, amp_dtype = amp_dtype):
                    teacher_agent_base.refresh_action_vocab_cache()
            if hasattr(teacher_critic_base, "refresh_action_vocab_cache"):
                with torch.inference_mode(), autocast_context(runtime.device, amp_dtype = amp_dtype):
                    teacher_critic_base.refresh_action_vocab_cache()

            teacher_agent = runtime.compile(teacher_agent_base) if cfg.use_compile else teacher_agent_base
            teacher_critic = runtime.compile(teacher_critic_base) if cfg.use_compile else teacher_critic_base

            student_agent_base = Agent(cfg, enable_value_head = False).to(runtime.device)
            student_critic_base = CentralCritic(cfg, output_mode = "qvalue").to(runtime.device)
            student_agent_merged = Agent(cfg, enable_value_head = False).to(runtime.device)
            ema_updater = ExponentialMovingAverageUpdater(
                model = student_agent_base,
                merged_model = student_agent_merged,
                beta = cfg.agent_merging_beta,
            )

            agent_optimizer = student_agent_base.configure_optimizer(lr = cfg.distill_lr, optimizer = cfg.optimizer)
            critic_optimizer = student_critic_base.configure_optimizer(lr = cfg.distill_lr, optimizer = cfg.optimizer)

            state = CheckpointState({
                "agent_resume_state_dict": student_agent_base,
                "critic_state_dict": student_critic_base,
                "agent_state_dict": student_agent_merged,
                "agent_optimizer_state_dict": agent_optimizer,
                "critic_optimizer_state_dict": critic_optimizer,
                "iteration": 0,
                "total_env_steps": 0,
                "total_game_steps": 0,
            })
            runtime.resume(state)
            ema_updater.set_reference_iteration(state.iteration)

            student_agent = runtime.prepare(student_agent_base)
            student_critic = runtime.prepare(student_critic_base)

            compile_step = (
                bool(getattr(cfg, "use_compile", False))
                and bool(getattr(cfg, "compile_train_step", True))
                and (on_tpu or on_cuda)
            )
            agent_params = list(student_agent_base.parameters())
            critic_params = list(student_critic_base.parameters())

            def _agent_clip_and_step() -> None:
                nn.utils.clip_grad_norm_(agent_params, cfg.optimizer.grad_max_norm)
                agent_optimizer.step()

            def _critic_clip_and_step() -> None:
                nn.utils.clip_grad_norm_(critic_params, cfg.optimizer.grad_max_norm)
                critic_optimizer.step()

            def _policy_loss_fn(mb_rollout, student_probs, teacher_probs):
                return compute_policy_distill_loss(
                    mb_rollout,
                    student_probs = student_probs,
                    teacher_probs = teacher_probs,
                )

            def _critic_loss_fn(mb_rollout, student_q, teacher_q):
                return compute_critic_distill_loss(
                    mb_rollout,
                    student_qvalues = student_q,
                    teacher_qvalues = teacher_q,
                    huber_delta = cfg.huber_delta,
                )

            if compile_step and on_tpu:
                agent_clip_and_step = torch.compile(_agent_clip_and_step, backend = "tpu", dynamic = False)
                critic_clip_and_step = torch.compile(_critic_clip_and_step, backend = "tpu", dynamic = False)
                policy_loss_fn = torch.compile(_policy_loss_fn, backend = "tpu", dynamic = False)
                critic_loss_fn = torch.compile(_critic_loss_fn, backend = "tpu", dynamic = False)
            elif compile_step and on_cuda:
                cuda_dyn = not use_cuda_static_buckets
                agent_clip_and_step = _agent_clip_and_step
                critic_clip_and_step = _critic_clip_and_step
                policy_loss_fn = torch.compile(_policy_loss_fn, backend = "inductor", dynamic = cuda_dyn)
                critic_loss_fn = torch.compile(_critic_loss_fn, backend = "inductor", dynamic = cuda_dyn)
            else:
                agent_clip_and_step = _agent_clip_and_step
                critic_clip_and_step = _critic_clip_and_step
                policy_loss_fn = _policy_loss_fn
                critic_loss_fn = _critic_loss_fn

            sampler = runtime._require_sampler()
            last_saved_iteration = int(state.iteration)
            with GracefulStopGuard() as stop_guard:
                for iteration in runtime:
                    lr_now = self._compute_lr(iteration)
                    apply_learning_rate(agent_optimizer, lr_now)
                    apply_learning_rate(critic_optimizer, lr_now)

                    use_dagger = (
                        int(cfg.dagger_start_iteration) > 0
                        and iteration >= int(cfg.dagger_start_iteration)
                        and int(cfg.dagger_every) > 0
                        and (iteration % int(cfg.dagger_every) == 0)
                    )
                    if use_dagger:
                        sampler._sampling_temperature = 1.0
                        rollout_actor = student_agent
                    else:
                        is_greedy_iter = (
                            int(cfg.greedy_rollout_every) > 0
                            and (iteration % int(cfg.greedy_rollout_every) == 0)
                        )
                        sampler._sampling_temperature = 0.0 if is_greedy_iter else 1.0
                        rollout_actor = teacher_agent

                    rollout = runtime.collect_trajectories(agent_model = rollout_actor)
                    runtime.log_rollouts(rollout = rollout)
                    collect_batch_size = int(rollout["num_steps"].shape[0])
                    rollout_T = int(rollout["player_ids"].shape[1])
                    rollout_num_steps_cpu = (
                        (
                            runtime.last_rollout_cpu["num_steps"]
                            if (
                                runtime.last_rollout_cpu is not None
                                and runtime.last_rollout_cpu["num_steps"].device.type == "cpu"
                            )
                            else rollout["num_steps"].detach().cpu()
                        )
                        if cuda_dynamic_slice
                        else None
                    )
                    mini_batch_size = max(1, math.ceil(collect_batch_size / cfg.mini_batches))
                    micro_batch_size = max(1, math.ceil(mini_batch_size / grad_accum_steps))

                    # Precompute frozen Teacher policy probabilities and Q-values on collected batch.
                    # RolloutSampler.collect clears the actor's action-vocab cache in its finally block,
                    # so refresh Teacher's vocab cache before computing targets.
                    if hasattr(teacher_agent_base, "refresh_action_vocab_cache"):
                        with torch.inference_mode(), autocast_context(runtime.device, amp_dtype = amp_dtype):
                            teacher_agent_base.refresh_action_vocab_cache()
                    with torch.no_grad():
                        if cuda_dynamic_slice and rollout_num_steps_cpu is not None:
                            teacher_probs_all = None
                            teacher_q_all = None
                            for start in range(0, collect_batch_size, micro_batch_size):
                                end = min(start + micro_batch_size, collect_batch_size)
                                chunk = rollout[start:end]
                                t_chunk = select_dynamic_seq_len(
                                    rollout_num_steps_cpu[start:end],
                                    horizon = rollout_T,
                                    align = dynamic_slice_align,
                                    min_len = 16,
                                )
                                if t_chunk < rollout_T:
                                    chunk = slice_rollout_to_len(chunk, target_t = t_chunk, horizon = rollout_T)
                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                    t_p = teacher_agent(rollout = chunk).avail_probs.detach().float()
                                    t_q = (
                                        teacher_critic(rollout = chunk).qvalues.detach().float()
                                        if cfg.critic_loss_weight > 0.0
                                        else None
                                    )
                                if teacher_probs_all is None:
                                    teacher_probs_all = torch.zeros(
                                        (collect_batch_size, rollout_T, t_p.shape[2]),
                                        dtype = torch.float32,
                                        device = runtime.device,
                                    )
                                teacher_probs_all[start:end, :t_chunk] = t_p
                                if t_q is not None:
                                    if teacher_q_all is None:
                                        teacher_q_all = torch.zeros(
                                            (collect_batch_size, rollout_T, t_q.shape[2], t_q.shape[3]),
                                            dtype = torch.float32,
                                            device = runtime.device,
                                        )
                                    teacher_q_all[start:end, :t_chunk] = t_q
                            assert teacher_probs_all is not None
                        else:
                            p_chunks: list[torch.Tensor] = []
                            q_chunks: list[torch.Tensor] = []
                            for start in range(0, collect_batch_size, micro_batch_size):
                                end = min(start + micro_batch_size, collect_batch_size)
                                chunk = rollout[start:end].clone() if (on_tpu and start > 0) else rollout[start:end]
                                with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                    t_p = teacher_agent(rollout = chunk).avail_probs.detach().float()
                                    if cfg.critic_loss_weight > 0.0:
                                        t_q = teacher_critic(rollout = chunk).qvalues.detach().float()
                                        q_chunks.append(t_q)
                                p_chunks.append(t_p)
                            teacher_probs_all = torch.cat(p_chunks, dim = 0)
                            teacher_q_all = torch.cat(q_chunks, dim = 0) if q_chunks else None

                    deferred_metrics: list[dict[str, torch.Tensor]] = []
                    for _epoch in range(cfg.distill_epochs):
                        if cuda_dynamic_slice and rollout_num_steps_cpu is not None:
                            indices_cpu = torch.randperm(collect_batch_size)
                            indices = indices_cpu.to(runtime.device, non_blocking = True)
                        else:
                            indices_cpu = None
                            indices = torch.randperm(collect_batch_size, device = runtime.device)
                        for start in range(0, collect_batch_size, mini_batch_size):
                            end = min(start + mini_batch_size, collect_batch_size)
                            if end <= start:
                                continue

                            agent_optimizer.zero_grad(set_to_none = True)
                            if cfg.critic_loss_weight > 0.0:
                                critic_optimizer.zero_grad(set_to_none = True)

                            num_micro = max(1, math.ceil((end - start) / micro_batch_size))
                            inv_micro = 1.0 / float(num_micro)
                            last_step_m: dict[str, torch.Tensor] | None = None
                            for m_idx, m_start in enumerate(range(start, end, micro_batch_size)):
                                m_end = min(m_start + micro_batch_size, end)
                                is_last_micro = (m_idx == num_micro - 1)
                                mb_idx = indices[m_start:m_end]
                                mb_rollout = rollout[mb_idx]
                                mb_t_probs = teacher_probs_all[mb_idx]
                                mb_t_q = teacher_q_all[mb_idx] if teacher_q_all is not None else None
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
                                        mb_t_probs = mb_t_probs[:, :t_mb].contiguous()
                                        if mb_t_q is not None:
                                            mb_t_q = mb_t_q[:, :t_mb].contiguous()

                                with _ddp_sync_context(student_agent, should_sync = is_last_micro):
                                    with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                        mb_s_probs = student_agent(rollout = mb_rollout).avail_probs.float()
                                    kl_loss, top1_agree = policy_loss_fn(mb_rollout, mb_s_probs, mb_t_probs)
                                    scaled_kl = kl_loss if num_micro == 1 else (kl_loss * inv_micro)
                                    scaled_kl.backward()

                                step_m: dict[str, torch.Tensor] = {
                                    "policy_kl": kl_loss.detach(),
                                    "top1_agree": top1_agree.detach(),
                                }
                                if cfg.critic_loss_weight > 0.0 and mb_t_q is not None:
                                    with _ddp_sync_context(student_critic, should_sync = is_last_micro):
                                        with autocast_context(runtime.device, amp_dtype = amp_dtype):
                                            mb_s_q = student_critic(rollout = mb_rollout).qvalues.float()
                                        qv_huber, qv_mae = critic_loss_fn(mb_rollout, mb_s_q, mb_t_q)
                                        scaled_qv = (
                                            (qv_huber * cfg.critic_loss_weight)
                                            if num_micro == 1
                                            else (qv_huber * (cfg.critic_loss_weight * inv_micro))
                                        )
                                        scaled_qv.backward()
                                    step_m["critic_huber"] = qv_huber.detach()
                                    step_m["critic_mae"] = qv_mae.detach()
                                last_step_m = step_m

                            agent_clip_and_step()
                            if cfg.critic_loss_weight > 0.0:
                                critic_clip_and_step()
                            if last_step_m is not None:
                                deferred_metrics.append(last_step_m)

                    if deferred_metrics:
                        final_m = deferred_metrics[-1]
                        runtime.capture_metrics(
                            {f"distill/{k}": runtime.reduce_mean(v) for k, v in final_m.items()}
                        )

                    if not lazy_zero_beta_ema:
                        ema_updater.step(iteration = iteration)

                    runtime.capture_metrics(
                        {
                            "distill/learning_rate": lr_now,
                            "distill/dagger_rollout": 1.0 if use_dagger else 0.0,
                        }
                    )

                    rollout = None
                    teacher_probs_all = None
                    teacher_q_all = None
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
                    if lazy_zero_beta_ema and (need_ckpt or should_stop):
                        ema_updater.sync()
                    if need_ckpt:
                        runtime.save_checkpoint(state)
                        last_saved_iteration = int(iteration)
                    if should_stop:
                        if runtime.is_primary and int(iteration) > last_saved_iteration:
                            runtime.save_checkpoint(state)
                            last_saved_iteration = int(iteration)
                        break


def main() -> None:
    cfg = tyro.cli(DistillConfig)
    configure_torch(cfg)
    JointDistillTrainer(cfg).run()


if __name__ == "__main__":
    main()
