"""Device and accelerator helpers supporting CPU, CUDA, and native TorchTPU (`torch_tpu`)."""

from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
from typing import Any, ContextManager

import torch


@lru_cache(maxsize = 1)
def import_tpu_if_available() -> bool:
    """Attempt to import `torch_tpu` once so PyTorch registers the native `'tpu'` device."""
    try:
        import torch_tpu  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        return False
    return True


def _tpu_module() -> Any | None:
    import_tpu_if_available()
    return getattr(torch, "tpu", None)


def is_tpu_available() -> bool:
    """Return True when native TorchTPU (`torch_tpu`) is installed and a TPU device is available."""
    tpu_mod = _tpu_module()
    if tpu_mod is not None:
        is_avail = getattr(tpu_mod, "is_available", None)
        if callable(is_avail):
            try:
                return bool(is_avail())
            except Exception:
                return False
        device_count_fn = getattr(tpu_mod, "device_count", None)
        if callable(device_count_fn):
            try:
                return int(device_count_fn()) > 0
            except Exception:
                return False

    # Fallback probe via PyTorch 2.x generic accelerator API if torch_tpu registered PrivateUse1.
    if import_tpu_if_available():
        accel = getattr(torch, "accelerator", None)
        if accel is not None and callable(getattr(accel, "is_available", None)):
            try:
                if bool(accel.is_available()):
                    current = accel.current_accelerator()
                    if current is not None and str(getattr(current, "type", current)) == "tpu":
                        return True
            except Exception:
                pass
    return False


def tpu_device_count() -> int:
    """Return the number of visible native TPU devices."""
    if not is_tpu_available():
        return 0
    tpu_mod = _tpu_module()
    if tpu_mod is not None:
        count_fn = getattr(tpu_mod, "device_count", None)
        if callable(count_fn):
            try:
                return int(count_fn())
            except Exception:
                pass
    accel = getattr(torch, "accelerator", None)
    if accel is not None and callable(getattr(accel, "device_count", None)):
        try:
            return int(accel.device_count())
        except Exception:
            pass
    return 1


def is_tpu_device(device: torch.device | str | None) -> bool:
    """Return True if *device* targets the native TorchTPU backend."""
    if device is None:
        return False
    if isinstance(device, str):
        text = device.strip().lower()
        return text == "tpu" or text.startswith("tpu:")
    return getattr(device, "type", None) == "tpu"


def default_device() -> str:
    """Return the preferred default accelerator device string (`tpu` > `cuda` > `cpu`)."""
    if is_tpu_available():
        return "tpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def default_replay_buffer_device() -> str:
    """Return the default replay-buffer device.

    On TPU v6e-1 (32 GB HBM), full-scale VRPO replay buffers (~64 GB in int64) exceed HBM,
    so host CPU RAM is used by default. CUDA preserves the existing default.
    """
    if is_tpu_available():
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def default_compile_backend(device: torch.device | str | None = None) -> str:
    """Return the default `torch.compile` backend for *device*."""
    resolved = default_device() if device is None else device
    if is_tpu_device(resolved):
        return "tpu"
    return "inductor"


def resolve_device(
    device: torch.device | str | None = None,
    *,
    allow_fallback: bool = False,
) -> torch.device:
    """Normalize and validate a device specification (`auto`, `tpu`, `cuda`, `cpu`)."""
    if device is None:
        spec = default_device()
    elif isinstance(device, torch.device):
        spec = str(device)
    else:
        spec = str(device).strip() or default_device()

    lower = spec.lower()
    if lower == "auto":
        spec = default_device()
        lower = spec.lower()

    if lower == "tpu" or lower.startswith("tpu:"):
        import_tpu_if_available()
        if not is_tpu_available():
            if allow_fallback:
                return torch.device("cuda" if torch.cuda.is_available() else "cpu")
            raise RuntimeError(
                "TPU device requested but native TorchTPU (`torch_tpu`) is unavailable."
            )
        return torch.device(spec)

    if lower == "cuda" or lower.startswith("cuda:"):
        if not torch.cuda.is_available():
            if allow_fallback:
                return torch.device("tpu" if is_tpu_available() else "cpu")
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
        return torch.device(spec)

    return torch.device(spec)


def synchronize_device(device: torch.device | str | None = None) -> None:
    """Synchronize pending asynchronous work on CUDA or TPU devices."""
    if device is None:
        if is_tpu_available():
            dev_type = "tpu"
        elif torch.cuda.is_available():
            dev_type = "cuda"
        else:
            return
    elif isinstance(device, str):
        dev_type = device.split(":", 1)[0].strip().lower()
    else:
        dev_type = device.type

    if dev_type == "cuda":
        if torch.cuda.is_available():
            torch.cuda.synchronize(device if isinstance(device, torch.device) else None)
    elif dev_type == "tpu":
        tpu_mod = _tpu_module()
        sync_fn = getattr(tpu_mod, "synchronize", None) if tpu_mod is not None else None
        if callable(sync_fn):
            sync_fn()
            return
        accel = getattr(torch, "accelerator", None)
        accel_sync = getattr(accel, "synchronize", None) if accel is not None else None
        if callable(accel_sync):
            accel_sync()


def seed_device(seed: int) -> None:
    """Seed PyTorch RNG across CPU, CUDA, and native TorchTPU."""
    seed_int = int(seed)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    if is_tpu_available():
        tpu_mod = _tpu_module()
        if tpu_mod is not None:
            for fn_name in ("manual_seed_all", "manual_seed"):
                fn = getattr(tpu_mod, fn_name, None)
                if callable(fn):
                    fn(seed_int)
                    break


def parse_amp_dtype(amp_dtype: str | torch.dtype | None) -> torch.dtype | None:
    """Parse an AMP dtype name (`none`, `fp32`, `bf16`, `bfloat16`, `fp16`, `float16`)."""
    if amp_dtype is None:
        return None
    if isinstance(amp_dtype, torch.dtype):
        return None if amp_dtype == torch.float32 else amp_dtype
    text = str(amp_dtype).strip().lower()
    if text in {"", "none", "off", "false", "fp32", "float32"}:
        return None
    if text in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if text in {"fp16", "float16"}:
        return torch.float16
    raise ValueError(
        f"Unsupported amp_dtype '{amp_dtype}'. Expected one of: none, fp32, bf16, bfloat16, fp16, float16."
    )


def autocast_context(
    device: torch.device | str,
    *,
    amp_dtype: str | torch.dtype | None = None,
) -> ContextManager[Any]:
    """Return an autocast context manager for *device* and *amp_dtype*, or a no-op context."""
    dtype = parse_amp_dtype(amp_dtype)
    if dtype is None:
        return nullcontext()
    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":", 1)[0].strip().lower()
    if dev_type not in {"tpu", "cuda", "cpu"}:
        return nullcontext()
    return torch.amp.autocast(device_type = dev_type, dtype = dtype, enabled = True)


def move_state_to_cpu(obj: Any) -> Any:
    """Recursively detach and move all tensors in a nested checkpoint payload to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device = torch.device("cpu"))
    if isinstance(obj, dict):
        return {k: move_state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_state_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_state_to_cpu(v) for v in obj)
    return obj


def move_state_to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move all tensors in a nested checkpoint payload to *device*."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device = device)
    if isinstance(obj, dict):
        return {k: move_state_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_state_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_state_to_device(v, device) for v in obj)
    return obj


__all__ = [
    "autocast_context",
    "default_compile_backend",
    "default_device",
    "default_replay_buffer_device",
    "import_tpu_if_available",
    "is_tpu_available",
    "is_tpu_device",
    "move_state_to_cpu",
    "move_state_to_device",
    "parse_amp_dtype",
    "resolve_device",
    "seed_device",
    "synchronize_device",
    "tpu_device_count",
]
