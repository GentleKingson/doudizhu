from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn as nn
from marvel.device import is_tpu_device, parse_amp_dtype
from marvel.optim.common import MultiOptimizer
from marvel.optim.muon import Muon

if TYPE_CHECKING:
    from marvel.config import OptimizerConfig


class TrainableModule(nn.Module):
    """Minimal train-time init/optimizer interface layered on top of ``nn.Module``."""

    _wd_param_names: Tuple[str, ...] | None

    @staticmethod
    def _init_module(
        module: nn.Module,
        *,
        pad_token: int | None = None,
        std: float = 1.0,
    ) -> nn.Module:
        weight = getattr(module, "weight", None)
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(weight, mean = 0.0, std = std)
            if pad_token is not None:
                with torch.no_grad():
                    weight[pad_token].zero_()
        elif weight is not None:
            if weight.ndim >= 2:
                torch.nn.init.orthogonal_(weight, gain = std)
            else:
                torch.nn.init.normal_(weight, mean = 0.0, std = std)
        if getattr(module, "bias", None) is not None:
            torch.nn.init.zeros_(module.bias)
        return module

    @staticmethod
    def _mark_no_weight_decay(module: nn.Module) -> None:
        # Mark both the module and its direct parameters: nn.Module._apply (used by .to("tpu"))
        # may wrap moved PrivateUse1 tensors in new nn.Parameter instances, dropping attributes
        # attached solely to the Parameter object while always preserving attributes on the Module.
        module._no_weight_decay = True  # type: ignore[attr-defined]
        for param in module.parameters(recurse = False):
            param._no_weight_decay = True  # type: ignore[attr-defined]

    def _group_params_for_wd(self):
        no_wd_param_ids: set[int] = set()
        for mod in self.modules():
            if getattr(mod, "_no_weight_decay", False):
                for p in mod.parameters(recurse = False):
                    no_wd_param_ids.add(id(p))

        wd_params, no_wd_params, wd_names = [], [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            lower = name.lower()
            is_marked_no_wd = getattr(param, "_no_weight_decay", False) or (id(param) in no_wd_param_ids)
            use_wd = (
                not is_marked_no_wd
                and param.dim() >= 2
                and not name.endswith("bias")
                and "norm" not in lower
                and "embed" not in lower
            )
            (wd_params if use_wd else no_wd_params).append(param)
            if use_wd:
                wd_names.append(name)
        return wd_params, no_wd_params, wd_names

    def configure_optimizer(
        self,
        *,
        lr: float,
        optimizer: OptimizerConfig,
    ) -> torch.optim.Optimizer | MultiOptimizer:
        wd_params, no_wd_params, wd_names = self._group_params_for_wd()
        self._wd_param_names = tuple(wd_names)
        sample_param = wd_params[0] if wd_params else (no_wd_params[0] if no_wd_params else None)
        use_tensor_lr = sample_param is not None and is_tpu_device(sample_param.device)
        on_cuda = sample_param is not None and sample_param.device.type == "cuda"
        use_fused = bool(getattr(optimizer, "fused_adamw", True)) and on_cuda and not use_tensor_lr
        adamw_kwargs: dict[str, object] = {}
        if use_tensor_lr:
            adamw_kwargs["capturable"] = True
        elif use_fused:
            adamw_kwargs["fused"] = True

        def _make_lr() -> float | torch.Tensor:
            if use_tensor_lr and sample_param is not None:
                return torch.tensor(float(lr), dtype = torch.float32, device = sample_param.device)
            return float(lr)

        if optimizer.use_muon and wd_params:
            muon_cast = parse_amp_dtype(getattr(optimizer, "muon_cast_dtype", "fp32")) or torch.float32
            muon = Muon(
                wd_params,
                lr = _make_lr(),
                momentum = optimizer.muon_beta1,
                weight_decay = optimizer.weight_decay,
                adamw_beta1_for_rms_match = optimizer.adam_beta1,
                cast_dtype = muon_cast,
            )
            if not no_wd_params:
                return muon
            adamw = torch.optim.AdamW(
                [{"params": no_wd_params, "weight_decay": 0.0}],
                lr = _make_lr(),
                betas = (optimizer.adam_beta1, optimizer.adam_beta2),
                **adamw_kwargs,
            )
            return MultiOptimizer({"muon": muon, "adamw": adamw})

        return torch.optim.AdamW(
            [
                {"params": wd_params, "weight_decay": optimizer.weight_decay},
                {"params": no_wd_params, "weight_decay": 0.0},
            ],
            lr = _make_lr(),
            betas = (optimizer.adam_beta1, optimizer.adam_beta2),
            **adamw_kwargs,
        )

    @property
    def weight_decay_param_names(self) -> Tuple[str, ...]:
        wd_names = getattr(self, "_wd_param_names", None)
        if wd_names is None:
            raise RuntimeError(
                "Optimizer has not been configured; call configure_optimizer() first."
            )
        return wd_names


__all__ = ["TrainableModule"]
