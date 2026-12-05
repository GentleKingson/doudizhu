from __future__ import annotations

import itertools
import os
import time
from typing import Any, Iterator, Mapping

import torch
import torch.distributed as dist

from marvel.config import TrainConfig
from marvel.device import is_tpu_device, tpu_eager_mode_context
from marvel.eval import TrainingEvaluator
from marvel.model import BaseMarvelModule
from marvel.runtime.checkpoints import CheckpointManager, CheckpointState, load_checkpoint_into_state
from marvel.runtime.distributed import DistributedContext
from marvel.runtime.intervals import IntervalTimer
from marvel.runtime.orchestra import TrainingRuntime as RuntimeOrchestrator
from marvel.runtime.persistence import find_latest_local_checkpoint
from marvel.runtime.sampler import Sampler, SamplerConfig
from marvel.utils import compute_commit_step_counts, unwrap_distributed_module


class ResumePolicy:
    """Resume-time policy for training workflow checkpoint restore."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def resume(self, state: CheckpointState) -> None:
        runtime = self.runtime
        resume_locator = runtime.cfg.resume_from
        if not resume_locator and bool(getattr(runtime.cfg, "auto_resume", False)):
            latest = find_latest_local_checkpoint(runtime.checkpoint_dir)
            if latest is not None:
                resume_locator = str(latest)
                if runtime.is_primary:
                    print(f"[Resume] auto_resume located latest checkpoint: {resume_locator}")
        if not resume_locator:
            runtime.start_iteration = 1
            return

        checkpoint_path = runtime.resolve_checkpoint_path(resume_locator, broadcast = True)

        # Determine device from first model in state.
        target_device = torch.device("cpu")
        for obj in state.entries.values():
            if isinstance(obj, torch.nn.Module):
                base = unwrap_distributed_module(obj)
                try:
                    target_device = next(base.parameters()).device
                except StopIteration:
                    pass
                break

        # Load checkpoint payload and populate the state.
        checkpoint = runtime.load_checkpoint_payload(checkpoint_path, device = target_device)
        BaseMarvelModule.resolve_checkpoint_config(checkpoint, cfg = runtime.cfg)

        restore_optimizer = bool(getattr(runtime.cfg, "resume_optimizer", True))
        if not restore_optimizer:
            # Temporarily remove optimizer entries so they are not loaded.
            from marvel.runtime.checkpoints import _is_stateful_object
            saved_optimizers: dict[str, Any] = {}
            for key, obj in list(state.entries.items()):
                if not isinstance(obj, torch.nn.Module) and _is_stateful_object(obj):
                    saved_optimizers[key] = state.entries.pop(key)
            load_checkpoint_into_state(checkpoint, state)
            state.entries.update(saved_optimizers)
        else:
            load_checkpoint_into_state(checkpoint, state)
            opt_cfg = getattr(runtime.cfg, "optimizer", None)
            if opt_cfg is not None and bool(getattr(opt_cfg, "override_muon_cast_dtype_on_resume", False)):
                from marvel.device import parse_amp_dtype
                from marvel.optim.common import normalize_optimizer_for_device
                from marvel.runtime.checkpoints import _is_stateful_object
                muon_dtype = parse_amp_dtype(getattr(opt_cfg, "muon_cast_dtype", "fp32")) or torch.float32
                for obj in state.entries.values():
                    if not isinstance(obj, torch.nn.Module) and _is_stateful_object(obj):
                        normalize_optimizer_for_device(obj, muon_cast_dtype = muon_dtype)

        iteration = state.iteration
        if iteration <= 0:
            raise RuntimeError("Training resume requires checkpoint iteration metadata.")

        # Restore sampler counters from state.
        env_steps = int(state.get("total_env_steps", 0) or 0)
        game_steps = int(state.get("total_game_steps", 0) or 0)
        if runtime._distributed_enabled() and not runtime.is_primary:
            env_steps = 0
            game_steps = 0
        runtime.set_sampler_counters(
            total_env_steps = env_steps,
            total_game_steps = game_steps,
        )

        progress_bar = getattr(runtime.logger, "progress_bar", None)
        update = getattr(progress_bar, "update", None)
        if callable(update):
            total_iters = int(getattr(runtime.cfg, "total_iterations", 0) or 0)
            advance = min(max(iteration, 0), total_iters) if total_iters > 0 else max(iteration, 0)
            update(advance)

        runtime.start_iteration = iteration + 1


class CheckpointPolicy:
    """Save-time policy for workflow checkpoint payload assembly and cadence."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.timer = IntervalTimer(runtime.cfg.checkpoint_interval, total_steps = runtime.cfg.total_iterations)
        self.checkpoint_minutes = float(getattr(runtime.cfg, "checkpoint_minutes", 0.0) or 0.0)
        import time as _time
        self._last_save_time = _time.monotonic()

    def due(self, iteration: int) -> bool:
        """Check whether a checkpoint should be saved at this iteration."""
        if not self.runtime.is_primary:
            return False
        if self.timer.triggered(iteration):
            return True
        if self.checkpoint_minutes > 0.0:
            import time as _time
            if (_time.monotonic() - self._last_save_time) >= self.checkpoint_minutes * 60.0:
                return True
        return False

    def save(self, state: CheckpointState) -> None:
        if not self.runtime.is_primary:
            return
        import time as _time
        self.runtime.checkpoint_manager.save_from_state(state)
        self._last_save_time = _time.monotonic()


class TrainingWorkflow(RuntimeOrchestrator):
    """MARVEL-specific training workflow built on top of runtime orchestration."""

    def __init__(
        self,
        cfg: TrainConfig,
        game: object,
        distributed: DistributedContext | None = None,
        config_payload: TrainConfig | Mapping[str, Any] | None = None,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        total_steps: int | None = None,
    ) -> None:
        super().__init__(
            cfg,
            game = game,
            distributed = distributed,
            checkpoint_dir = checkpoint_dir,
            config_payload = config_payload,
            total_steps = total_steps,
        )

        self.evaluator = TrainingEvaluator(
            cfg,
            game = game,
            log_metrics = self.logger.log_metrics,
            distributed = self.distributed,
            checkpoint_dir = self.checkpoint_dir,
        )
        self.resume_policy = ResumePolicy(self)
        self.checkpoint_policy = CheckpointPolicy(self)
        self.attach_sampler(self._make_sampler())
        self._state: CheckpointState | None = None
        self.last_rollout_cpu: Any = None
        self._tpu_eager_cm: Any | None = None
        self._train_start_monotonic: float = time.monotonic()
        if is_tpu_device(self.device):
            prec = str(getattr(self.cfg, "tpu_matmul_precision", "medium") or "medium").strip().lower()
            if prec in {"medium", "high", "highest"}:
                torch.set_float32_matmul_precision(prec)

    def __enter__(self) -> "TrainingWorkflow":
        super().__enter__()
        self._train_start_monotonic = time.monotonic()
        if is_tpu_device(self.device):
            eager_mode = str(getattr(self.cfg, "tpu_eager_mode", "defer_and_fuse") or "defer_and_fuse")
            self._tpu_eager_cm = tpu_eager_mode_context(eager_mode)
            self._tpu_eager_cm.__enter__()
        return self

    @property
    def max_train_seconds(self) -> float:
        cfg_sec = getattr(self.cfg, "max_train_seconds", None)
        if cfg_sec is not None:
            return max(0.0, float(cfg_sec))
        hours = float(getattr(self.cfg, "max_train_hours", 0.0) or 0.0)
        minutes = float(getattr(self.cfg, "max_train_minutes", 0.0) or 0.0)
        return max(0.0, hours * 3600.0 + minutes * 60.0)

    def elapsed_train_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._train_start_monotonic)

    def remaining_train_seconds(self) -> float | None:
        limit = self.max_train_seconds
        if limit <= 0.0:
            return None
        return max(0.0, limit - self.elapsed_train_seconds())

    def time_budget_exceeded(self) -> bool:
        """Return True once the configured wall-clock training budget has elapsed (synchronized across ranks)."""
        limit = self.max_train_seconds
        if limit <= 0.0:
            return False
        reached = self.elapsed_train_seconds() >= limit if self.is_primary else False
        if self._distributed_enabled():
            payload = [bool(reached)]
            broadcast_kwargs: dict[str, Any] = {}
            if dist.get_backend() == "nccl" and isinstance(self.device, torch.device):
                broadcast_kwargs["device"] = self.device
            dist.broadcast_object_list(payload, src = 0, **broadcast_kwargs)
            reached = bool(payload[0])
        return bool(reached)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if self._tpu_eager_cm is not None:
                self._tpu_eager_cm.__exit__(exc_type, exc_val, exc_tb)
                self._tpu_eager_cm = None
        finally:
            super().__exit__(exc_type, exc_val, exc_tb)

    def _make_sampler(self) -> Sampler:
        if int(self.cfg.rollout_batch_size) % self.world_size != 0:
            raise ValueError(
                f"rollout_batch_size ({self.cfg.rollout_batch_size}) must be divisible by world_size ({self.world_size})."
            )
        if int(self.cfg.collect_batch_size) % self.world_size != 0:
            raise ValueError(
                f"collect_batch_size ({self.cfg.collect_batch_size}) must be divisible by world_size ({self.world_size})."
            )
        rollout_batch_size = int(self.cfg.rollout_batch_size) // self.world_size
        collect_batch_size = int(self.cfg.collect_batch_size) // self.world_size
        env_seed = self.cfg.seed + self.rank

        on_tpu = is_tpu_device(self.device)
        on_cuda = self.device.type == "cuda"
        raw_action_mode = str(getattr(self.cfg, "action_encoder_mode", "auto") or "auto").strip().lower()
        use_action_vocab: bool | None = (
            True
            if raw_action_mode == "vocab"
            else (False if raw_action_mode in {"sparse", "dense"} else None)
        )

        raw_buf_dev = str(getattr(self.cfg, "sampler_buffer_device", "auto") or "auto").strip().lower()
        if raw_buf_dev == "auto":
            if on_tpu or (on_cuda and raw_action_mode == "vocab"):
                buffer_device: torch.device | str = "cpu"
            else:
                buffer_device = self.device
        else:
            buffer_device = raw_buf_dev

        cfg_streams = getattr(self.cfg, "rollout_streams", None)
        if cfg_streams is not None:
            resolved_streams = int(cfg_streams)
        elif on_tpu or on_cuda:
            resolved_streams = int(getattr(self.cfg, "tpu_rollout_streams", 2))
        else:
            resolved_streams = 1

        use_cuda_static_buckets = on_cuda and bool(getattr(self.cfg, "use_compile", False)) and (not bool(getattr(self.cfg, "compile_dynamic_shapes", False)))
        active_seq_buckets = (
            tuple(getattr(self.cfg, "tpu_seq_buckets", (128,)))
            if (on_tpu or use_cuda_static_buckets)
            else ()
        )
        return Sampler(
            config = SamplerConfig(
                game = self.game,
                device = self.device,
                rollout_batch_size = rollout_batch_size,
                collect_batch_size = collect_batch_size,
                env_seed = env_seed,
                buffer_device = buffer_device,
                amp_dtype = getattr(self.cfg, "amp_dtype", "none"),
                rollout_amp_dtype = getattr(self.cfg, "rollout_amp_dtype", "auto"),
                seq_buckets = active_seq_buckets,
                dynamic_seq_slice = bool(getattr(self.cfg, "cuda_dynamic_seq_slice", True)) and on_cuda and (not active_seq_buckets),
                rollout_streams = resolved_streams,
                use_action_vocab = use_action_vocab,
            )
        )

    # ------------------------------------------------------------------
    # Iteration lifecycle
    # ------------------------------------------------------------------

    def iterations(self) -> Iterator[int]:
        total_iterations = int(getattr(self.cfg, "total_iterations"))
        if total_iterations <= 0 and self.max_train_seconds > 0.0:
            step_iter: Iterator[int] = itertools.count(self.start_iteration)
        else:
            step_iter = iter(range(self.start_iteration, total_iterations + 1))
        for iteration in step_iter:
            self.current_iteration = int(iteration)
            if self._state is not None:
                self._state[self._state.iteration_key] = int(iteration)
            yield int(iteration)

    def collect_trajectories(self, agent_model: torch.nn.Module) -> Any:
        sampler = self._require_sampler()
        rollout = sampler.collect(agent_model = agent_model)
        self.last_rollout_cpu = getattr(sampler, "last_collect_batch_cpu", None)
        self.sync_step_totals_from_sampler()
        # Auto-sync step totals into checkpoint state.
        if self._state is not None:
            if "total_env_steps" in self._state:
                self._state["total_env_steps"] = self.env_steps_total
            if "total_game_steps" in self._state:
                self._state["total_game_steps"] = self.game_steps_total
        return rollout

    def log_rollouts(
        self,
        rollout: Any,
    ) -> None:
        source = self.last_rollout_cpu if self.last_rollout_cpu is not None else rollout
        collect_batch_size = int(source["rewards"].shape[0])
        if int(collect_batch_size) <= 0:
            raise ValueError("rollout batch dimension must be positive when logging statistics.")

        env_steps_total = self.env_steps_total
        game_steps_total = self.game_steps_total
        game_steps_info = compute_commit_step_counts(
            source["avail_is_commit"],
            source["action_taken"],
            source["num_steps"],
        )
        hand_return0_mean = source["rewards"][:, :, 0].sum() / int(collect_batch_size)
        metrics: dict[str, float | int | None] = {
            "statistics/env_steps_total": env_steps_total,
            "statistics/game_steps_total": game_steps_total,
            "statistics/return0_mean": self.reduce_mean(hand_return0_mean),
            "statistics/env_steps_mean": self.reduce_mean(source["num_steps"].float().mean()),
            "statistics/game_steps_mean": self.reduce_mean(game_steps_info.float().mean()),
        }
        self.capture_metrics(metrics)

    def resume(self, state: CheckpointState) -> None:
        self._state = state
        self.resume_policy.resume(state)

    def checkpoint_due(self) -> bool:
        return self.checkpoint_policy.due(self._require_iteration())

    def save_checkpoint(self, state: CheckpointState) -> None:
        self.checkpoint_policy.save(state)

    def evaluation_due(self) -> bool:
        return self.evaluator.should_run(self._require_iteration())

    def evaluate(self, *, agent_policy: torch.nn.Module) -> None:
        self.evaluator.handle_step(
            self._require_iteration(),
            env_steps = int(self.env_steps_total),
            game_steps = int(self.game_steps_total),
            agent_policy = agent_policy,
        )


__all__ = [
    "CheckpointManager",
    "TrainingWorkflow",
    "ResumePolicy",
    "CheckpointPolicy",
]
