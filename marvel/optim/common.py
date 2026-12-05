from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch.optim import Optimizer

from marvel.device import is_tpu_device
from marvel.utils import unwrap_distributed_module


def normalize_optimizer_for_device(
    optimizer: Optimizer | "MultiOptimizer",
    *,
    muon_cast_dtype: torch.dtype | None = None,
) -> None:
    """Align loaded optimizer param_groups/state with the live device (CPU/CUDA/TPU portability).

    Prevents crashes when loading a TPU checkpoint (`capturable=True`, tensor `lr`) onto CPU,
    and prevents TPU recompilations when loading a CPU/CUDA checkpoint (`capturable=False`, float `lr`)
    onto TPU. When *muon_cast_dtype* is provided on TPU, overrides Muon's `cast_dtype` in-place.
    """
    sub_opts = list(optimizer.optimizers.values()) if isinstance(optimizer, MultiOptimizer) else [optimizer]
    for sub in sub_opts:
        for group in sub.param_groups:
            params = group.get("params") or []
            if not params:
                continue
            target_dev = params[0].device
            on_tpu = is_tpu_device(target_dev)
            lr_val = group.get("lr")
            lr_float = float(lr_val.detach().cpu().item()) if isinstance(lr_val, torch.Tensor) else float(lr_val)
            if on_tpu:
                if isinstance(lr_val, torch.Tensor) and lr_val.device == target_dev:
                    lr_val.fill_(lr_float)
                else:
                    group["lr"] = torch.tensor(lr_float, dtype = torch.float32, device = target_dev)
                if "capturable" in group:
                    group["capturable"] = True
                if muon_cast_dtype is not None and "cast_dtype" in group:
                    group["cast_dtype"] = muon_cast_dtype
            else:
                group["lr"] = lr_float
                if "capturable" in group:
                    group["capturable"] = False
                if target_dev.type == "cpu" and group.get("cast_dtype") == torch.bfloat16:
                    group["cast_dtype"] = torch.float32
                if target_dev.type == "cpu" and "fused" in group:
                    group["fused"] = False
            step_on_device = on_tpu or bool(group.get("fused", False)) or bool(group.get("capturable", False))
            for p in params:
                st = sub.state.get(p)
                if not isinstance(st, dict):
                    continue
                for k, v in list(st.items()):
                    if isinstance(v, torch.Tensor):
                        if k == "step":
                            want_dev = target_dev if step_on_device else torch.device("cpu")
                            if v.device != want_dev:
                                st[k] = v.to(device = want_dev)
                        elif v.device != target_dev:
                            st[k] = v.to(device = target_dev)


class MultiOptimizer:
    def __init__(self, optimizers: Mapping[str, Optimizer]) -> None:
        if not optimizers:
            raise ValueError("MultiOptimizer requires at least one optimizer.")
        self.optimizers = dict(optimizers)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for optimizer in self.optimizers.values():
            groups.extend(optimizer.param_groups)
        return groups

    def zero_grad(self, *args: Any, **kwargs: Any) -> None:
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(*args, **kwargs)

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for optimizer in self.optimizers.values():
            optimizer.step()

        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizers": {name: opt.state_dict() for name, opt in self.optimizers.items()},
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        optim_states = state_dict.get("optimizers", state_dict)
        for name, optimizer in self.optimizers.items():
            if name not in optim_states:
                raise KeyError(f"Missing optimizer state for '{name}'.")
            optimizer.load_state_dict(optim_states[name])
        normalize_optimizer_for_device(self)


class ExponentialMovingAverageUpdater:
    """Keeps an exponential moving-average model across iterations."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        merged_model: torch.nn.Module,
        beta: float,
    ) -> None:
        self.model = model
        self.merged_model = merged_model
        self.beta = float(beta)
        if not (0.0 <= self.beta < 1.0):
            raise ValueError(f"beta must satisfy 0 <= beta < 1; got {beta}.")

        self.last_iteration = 0
        self.update_count = 0
        self.total_weight = 0.0
        self.sync()

    def _weight_sum_through(self, iteration: int) -> float:
        if iteration <= 0:
            return 0.0
        if self.beta == 0.0:
            return 1.0
        return float((1.0 - self.beta**iteration) / (1.0 - self.beta))

    def set_reference_iteration(self, iteration: int) -> None:
        value = int(iteration)
        if value < 0:
            raise ValueError(f"reference iteration must be >= 0; got {iteration}.")
        self.last_iteration = value
        self.update_count = value
        self.total_weight = self._weight_sum_through(value)

    def sync(self) -> None:
        source_model = unwrap_distributed_module(self.model)
        target_model = unwrap_distributed_module(self.merged_model)
        target_model.load_state_dict(source_model.state_dict(), strict = True)

    def step(self, *, iteration: int) -> None:
        value = int(iteration)
        if value <= 0:
            raise ValueError(f"iteration must be positive; got {iteration}.")
        if value <= self.last_iteration:
            raise ValueError(
                f"iteration must increase monotonically; got {value} after {self.last_iteration}."
            )

        source_model = unwrap_distributed_module(self.model)
        target_model = unwrap_distributed_module(self.merged_model)
        source_state = source_model.state_dict()
        target_state = target_model.state_dict()

        source_keys = set(source_state.keys())
        target_keys = set(target_state.keys())
        if source_keys != target_keys:
            missing = sorted(source_keys - target_keys)
            extra = sorted(target_keys - source_keys)
            raise ValueError(
                "merged/model state_dict keys mismatch. "
                f"Missing merged keys: {missing}; Extra merged keys: {extra}."
            )

        previous_weight = float(self.total_weight)
        total_weight = self.beta * previous_weight + 1.0
        prev_scale = 0.0 if previous_weight <= 0.0 else (self.beta * previous_weight) / total_weight
        current_scale = 1.0 / total_weight

        with torch.no_grad():
            for key, source_value in source_state.items():
                current = source_value.detach()
                merged_value = target_state[key]
                if merged_value.dtype.is_floating_point:
                    merged_value.mul_(prev_scale).add_(current, alpha = current_scale)
                else:
                    merged_value.copy_(current)

        self.last_iteration = value
        self.update_count += 1
        self.total_weight = total_weight


class IterationWeightedAverageUpdater(ExponentialMovingAverageUpdater):
    """Backward-compatible alias for ExponentialMovingAverageUpdater."""


def apply_learning_rate(optimizer: Optimizer | MultiOptimizer, lr: float) -> None:
    lr_f = float(lr)
    for group in optimizer.param_groups:
        current = group.get("lr")
        if isinstance(current, torch.Tensor):
            params = group.get("params")
            if params and current.device != params[0].device:
                current = current.to(device = params[0].device)
                group["lr"] = current
            current.fill_(lr_f)
        else:
            group["lr"] = lr_f


__all__ = [
    "ExponentialMovingAverageUpdater",
    "IterationWeightedAverageUpdater",
    "MultiOptimizer",
    "apply_learning_rate",
    "normalize_optimizer_for_device",
]
