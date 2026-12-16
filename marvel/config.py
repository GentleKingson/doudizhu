from __future__ import annotations

try:
    from functools import cached_property
except ImportError:  # Python 3.7
    class cached_property:  # type: ignore[no-redef]
        def __init__(self, func):
            self.func = func
            self.__doc__ = getattr(func, "__doc__")
            self.attrname = getattr(func, "__name__", "cached_property")

        def __get__(self, obj, objtype = None):
            if obj is None:
                return self
            value = self.func(obj)
            setattr(obj, self.attrname, value)
            return value

import time

import torch
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from marvel.device import default_device, default_replay_buffer_device
from marvel.game_identity import (
    resolve_nanopokerlib_game_identifier,
    resolve_nanopokerlib_game_module,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MISSING = object()
_SUPPORTED_MODEL_ARCHITECTURES = frozenset({"v1", "v1.1", "v1.2", "v1.3"})
_SUPPORTED_DISCARD_CHANNEL_MASK_MODES = frozenset({"none", "all", "below_2", "below_j"})
_LEGACY_MODEL_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "history_dim": ("history_embd",),
    "feature_dim": ("feature_embd",),
    "decoder_layers": ("decoder_n_layers",),
    "decoder_heads": ("decoder_n_heads",),
    "state_layers": ("n_state_layers",),
    "action_layers": ("n_action_layers",),
    "fuse_layers": ("n_fuse_layers",),
}

@dataclass
class PPOConfig:
    base_lr: float = 4.0e-4
    agent_epoch: int = 4
    gae_lambda: float = 0.95
    base_clip_coef: float = 0.02
    base_reg_coef: float = 0.1


@dataclass
class VRPOConfig:
    base_lr: float = 4.0e-4
    gae_lambda: float = 0.95
    aux_epoch: int = 4
    replay_buffer_device: str = field(default_factory = default_replay_buffer_device)
    replay_buffer_compact: bool = False


@dataclass
class ScheduleConfig:
    agent_lr_decay_power: float = 1.0
    critic_lr_decay_power: float = 0.5
    clip_coef_decay_power: float = 1.0
    reg_coef_decay_power: float = 0.5


@dataclass
class OptimizerConfig:
    use_muon: bool = True
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    muon_beta1: float = 0.95
    muon_cast_dtype: str = "fp32"
    override_muon_cast_dtype_on_resume: bool = False
    fused_adamw: bool = True
    weight_decay: float = 1e-2
    grad_max_norm: float = 1.0


@dataclass
class ModelConfig:
    architecture: str = "v1.3"
    history_dim: int = 128
    feature_dim: int = 256
    decoder_layers: int = 4
    decoder_heads: int = 4
    state_layers: int = 3
    action_layers: int = 2
    fuse_layers: int = 2
    attention_window: int = 0
    discard_channel_mask_mode: str = "none"

    def __post_init__(self) -> None:
        self.attention_window = int(self.attention_window)
        if self.attention_window < 0:
            raise ValueError(
                f"model.attention_window must be non-negative; got {self.attention_window}."
            )
        mode = str(self.discard_channel_mask_mode or "none").strip().lower()
        if mode not in _SUPPORTED_DISCARD_CHANNEL_MASK_MODES:
            raise ValueError(
                f"Unsupported model.discard_channel_mask_mode '{self.discard_channel_mask_mode}'. "
                f"Expected one of: {', '.join(sorted(_SUPPORTED_DISCARD_CHANNEL_MASK_MODES))}."
            )
        self.discard_channel_mask_mode = mode


def _canonical_key(key: object) -> str:
    return "".join(ch for ch in str(key).lower() if ch.isalnum())


def _lookup_mapping_value(
    data: Mapping[str, Any],
    *,
    field_name: str,
    aliases: tuple[str, ...] = (),
) -> Any:
    candidate_keys = {_canonical_key(field_name)}
    candidate_keys.update(_canonical_key(alias) for alias in aliases)
    for raw_key, value in data.items():
        if _canonical_key(raw_key) in candidate_keys:
            return value
    return _MISSING


def _deserialize_checkpoint_model_config(payload: Any) -> ModelConfig:
    if payload is None:
        return ModelConfig(architecture = "v1")
    if isinstance(payload, ModelConfig):
        return payload
    if not isinstance(payload, Mapping):
        raise TypeError(f"Unsupported train_config.model payload type: {type(payload)}")

    model_kwargs: dict[str, Any] = {}
    for model_field in fields(ModelConfig):
        field_value = _lookup_mapping_value(
            payload,
            field_name = model_field.name,
            aliases = _LEGACY_MODEL_FIELD_ALIASES.get(model_field.name, ()),
        )
        if field_value is not _MISSING:
            model_kwargs[model_field.name] = field_value

    architecture = str(model_kwargs.get("architecture", "v1"))
    if architecture not in _SUPPORTED_MODEL_ARCHITECTURES:
        raise ValueError(
            "Unsupported model architecture "
            f"'{architecture}'. Expected one of: v1, v1.1, v1.2, v1.3."
        )
    model_kwargs["architecture"] = architecture
    return ModelConfig(**model_kwargs)


@dataclass
class TrainConfig:
    """Hyperparameters used for training."""

    project_name: str = "marvel"
    run_name: str | None = None
    algo_name: str = "vrpo"
    game_name: str = "doudizhu"
    device: str = field(default_factory = default_device)
    logging_dir: str = ""
    debug: bool = True

    seed: int = 0
    deterministic: bool = False
    deterministic_disable_tf32: bool = False

    use_compile: bool = True
    compile_backend: str = "auto"
    compile_dynamic_shapes: bool = False
    amp_dtype: str = "none"
    rollout_amp_dtype: str = "auto"
    tpu_matmul_precision: str = "medium"
    tpu_eager_mode: str = "defer_and_fuse"
    tpu_seq_buckets: tuple[int, ...] = (128,)
    tpu_rollout_streams: int = 2
    rollout_streams: int | None = None
    cuda_dynamic_seq_slice: bool = True
    ddp_gradient_as_bucket_view: bool = True
    ddp_static_graph: bool = False
    ddp_bucket_cap_mb: int = 50
    ddp_broadcast_buffers: bool = False
    use_sparse_encoding: bool | None = None
    action_encoder_mode: str = "auto"
    sampler_buffer_device: str = "auto"
    vectorized_gae: bool = True
    chunked_critic_eval: bool = True
    compile_train_step: bool = True
    grad_accum_steps: int = 1

    resume_from: str | None = None
    resume_optimizer: bool = True
    auto_resume: bool = False

    total_iterations: int = 2000
    max_train_hours: float = 0.0
    max_train_minutes: float = 0.0
    checkpoint_interval: int = 5000
    checkpoint_minutes: float = 0.0
    max_checkpoints_to_keep: int = 0
    evaluation_interval: int = 0
    evaluation_routines: tuple[str, ...] | None = None
    param_stats_interval: int = 1

    rollout_batch_size: int = 512
    collect_batch_size: int = 2048
    replay_buffer_scale: int = 64
    mini_batches: int = 4

    lr_stable_iterations: int = 500
    reg_stable_iterations: int = 500
    discount_gamma: float = 1.0
    doudizhu_win_reward_weight: float = 0.0
    critic_warmup_iterations: int = 0
    role_balanced_advantage: bool = False
    trainable_role: str = "all"
    kl_anchor_checkpoint: str | None = None
    kl_anchor_coef: float = 0.0
    opponent_pool_prob: float = 0.0
    opponent_pool_checkpoints: tuple[str, ...] = ()
    opponent_pool_snapshot_interval: int = 0
    opponent_pool_max_snapshots: int = 8
    opponent_pool_temperature: float = 0.0
    opponent_pool_batch_size: int = 256
    probe_interval: int = 0
    probe_deals: int = 512
    probe_batch_size: int = 256
    probe_seed: int = 20261202
    agent_merging_beta: float = 0.0
    value_loss_coef: float = 0.5

    optimizer: OptimizerConfig = field(default_factory = OptimizerConfig)
    ppo: PPOConfig = field(default_factory = PPOConfig)
    vrpo: VRPOConfig = field(default_factory = VRPOConfig)
    schedule: ScheduleConfig = field(default_factory = ScheduleConfig)
    model: ModelConfig = field(default_factory = ModelConfig)

    def __post_init__(self) -> None:
        if float(self.max_train_hours) < 0.0:
            raise ValueError(f"max_train_hours must be non-negative; got {self.max_train_hours}.")
        if float(self.max_train_minutes) < 0.0:
            raise ValueError(f"max_train_minutes must be non-negative; got {self.max_train_minutes}.")
        if float(self.checkpoint_minutes) < 0.0:
            raise ValueError(f"checkpoint_minutes must be non-negative; got {self.checkpoint_minutes}.")
        if int(self.max_checkpoints_to_keep) < 0:
            raise ValueError(f"max_checkpoints_to_keep must be non-negative; got {self.max_checkpoints_to_keep}.")
        w = float(self.doudizhu_win_reward_weight)
        if not (0.0 <= w <= 1.0):
            raise ValueError(f"doudizhu_win_reward_weight must be in [0.0, 1.0]; got {self.doudizhu_win_reward_weight}.")
        if int(self.critic_warmup_iterations) < 0:
            raise ValueError(f"critic_warmup_iterations must be non-negative; got {self.critic_warmup_iterations}.")
        tr_role = str(self.trainable_role or "all").strip().lower()
        if tr_role not in {"all", "landlord", "peasant"}:
            raise ValueError(f"trainable_role must be one of 'all', 'landlord', 'peasant'; got {self.trainable_role}.")
        self.trainable_role = tr_role
        if float(self.kl_anchor_coef) < 0.0:
            raise ValueError(f"kl_anchor_coef must be non-negative; got {self.kl_anchor_coef}.")
        opp_p = float(self.opponent_pool_prob)
        if not (0.0 <= opp_p <= 1.0):
            raise ValueError(f"opponent_pool_prob must be in [0.0, 1.0]; got {self.opponent_pool_prob}.")
        if int(self.probe_interval) < 0:
            raise ValueError(f"probe_interval must be non-negative; got {self.probe_interval}.")
        if int(self.probe_deals) <= 0:
            raise ValueError(f"probe_deals must be positive; got {self.probe_deals}.")
        if int(self.probe_batch_size) <= 0:
            raise ValueError(f"probe_batch_size must be positive; got {self.probe_batch_size}.")
        if not self.run_name:
            timestamp = time.strftime('%Y-%m-%d_%H-%M-%S')
            self.run_name = f"{self.game_identifier}_{timestamp}"
        if not self.logging_dir:
            self.logging_dir = str(_REPO_ROOT / "runs" / self.run_name)

    @property
    def max_train_seconds(self) -> float:
        """Total wall-clock training budget in seconds (0.0 means unlimited)."""
        return float(self.max_train_hours) * 3600.0 + float(self.max_train_minutes) * 60.0

    @property
    def game_identifier(self) -> str:
        return resolve_nanopokerlib_game_identifier(self.game_name)

    @cached_property
    def game(self) -> Any:
        return resolve_nanopokerlib_game_module(self.game_name)


def deserialize_train_config(payload: Any) -> TrainConfig | None:
    """Load the inference-required checkpoint metadata into a TrainConfig."""
    if payload is None:
        return None
    if isinstance(payload, TrainConfig):
        return payload
    if not isinstance(payload, Mapping):
        raise TypeError(f"Unsupported train_config payload type: {type(payload)}")

    game_name = _lookup_mapping_value(payload, field_name = "game_name")
    if game_name is _MISSING:
        raise KeyError("Checkpoint train_config is missing required inference field 'game_name'.")

    model_payload = _lookup_mapping_value(payload, field_name = "model")
    optimizer_payload = _lookup_mapping_value(payload, field_name = "optimizer")
    kwargs: dict[str, Any] = {
        "game_name": str(game_name),
        "model": _deserialize_checkpoint_model_config(
            None if model_payload is _MISSING else model_payload
        ),
    }
    if optimizer_payload is not _MISSING:
        if isinstance(optimizer_payload, OptimizerConfig):
            kwargs["optimizer"] = optimizer_payload
        elif isinstance(optimizer_payload, Mapping):
            optimizer_fields = {f.name for f in fields(OptimizerConfig)}
            kwargs["optimizer"] = OptimizerConfig(
                **{k: v for k, v in optimizer_payload.items() if k in optimizer_fields}
            )
    return TrainConfig(**kwargs)
