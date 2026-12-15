from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from marvel.model.tensordict import TensorDict

from marvel.config import TrainConfig
from marvel.device import is_tpu_device
from .base import BaseMarvelModule
from .cache import KVCache
from .types import CriticOutput


class CentralCritic(BaseMarvelModule):
    checkpoint_state_key = "critic_state_dict"

    def __init__(
        self,
        cfg: TrainConfig,
        *,
        output_mode: str = "qvalue",
    ):
        super().__init__(cfg)
        mode = output_mode.lower()
        if mode not in {"qvalue", "value"}:
            raise ValueError(f"Unknown CentralCritic output_mode '{output_mode}'.")
        self.output_mode = mode
        self.value_head = self._build_output_proj(self.feature_dim, std = 0.01)
        mixer_dim = self.num_players * self.feature_dim
        if self.model_architecture_version >= (1, 2):
            self.critic_mixer = self._build_res_gated_mlp(
                mixer_dim,
                n_layers = self.model_cfg.fuse_layers,
                expansion_ratio = self.resmlp_expansion_ratio,
            )
        elif self.model_architecture_version >= (1, 1):
            mixer_blocks = self._build_residual_blocks(
                mixer_dim,
                n_layers = self.model_cfg.fuse_layers,
                module_name = "model.critic_mixer (fuse_layers)",
                repeats = 4,
            )
            self.critic_mixer = nn.Sequential(*mixer_blocks)
        else:
            self.critic_mixer = self._build_legacy_mlp(
                input_dim = mixer_dim,
                hidden_dim = mixer_dim,
                n_layers = self.model_cfg.fuse_layers,
                output_dim = mixer_dim,
            )

    def _mix_critic_state(self, f_state: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
        self._shape(
            f_state,
            (None, None, self.num_players, self.feature_dim),
            "f_state",
        )
        flat = f_state.flatten(start_dim = 2)
        mixed = self.critic_mixer(flat)
        if self.model_architecture_version <= (1, 0):
            mixed = mixed + flat
        mixed = mixed.unflatten(-1, (self.num_players, self.feature_dim))
        return self._apply_mask(mixed, time_mask)

    def _compute_qvalues(
        self,
        mixed_state: torch.Tensor,
        action_feats: torch.Tensor,
    ) -> torch.Tensor:
        B, T, P, D = self._shape(
            mixed_state,
            (None, None, self.num_players, self.feature_dim),
            "mixed_state",
        )
        self._shape(action_feats, (B, T, None, D), "action_feats")

        weight = self.value_head.weight
        self._ensure(
            weight.shape[0] == 1,
            "CentralCritic qvalue requires value_head output_dim=1.",
        )
        self._ensure(
            weight.shape[1] == D,
            f"value_head input_dim {weight.shape[1]} does not match feature_dim {D}.",
        )

        # Contract the feature dimension directly to avoid materializing [B, T, A, P, D].
        qvalues = torch.einsum(
            "btpd,btad,d->btap",
            mixed_state,
            action_feats,
            weight.squeeze(0),
        )
        bias = self.value_head.bias
        if bias is not None:
            qvalues = qvalues + bias.view(1, 1, 1, 1)
        return qvalues

    def forward(
        self,
        rollout: TensorDict,
        *,
        use_cache: bool = False,
        past_key_values: Optional[KVCache] = None,
        avail_probs_for_value: Optional[torch.Tensor] = None,
    ) -> CriticOutput:
        self._validate_rollout(rollout, require_actions = (self.output_mode == "qvalue"))
        num_steps, player_ids = rollout["num_steps"], rollout["player_ids"]
        obs_tokens, obs_channels = rollout["obs_tokens"], rollout["obs_channels"]
        avail_tokens = rollout.get("avail_tokens")
        avail_action_ids = rollout.get("avail_action_ids")
        avail_weights = rollout.get("avail_weights")

        if use_cache:
            raise ValueError("CentralCritic does not support cached decoding during rollout.")

        device = obs_tokens.device
        B, T, _, _ = self._shape(obs_tokens, (None, None, self.num_players, None), "obs_tokens")

        time_mask = self._build_time_mask(num_steps, T, device = device)
        flat_time_mask = time_mask.repeat_interleave(self.num_players, dim = 0)
        flat_player_ids = (
            torch.arange(self.num_players, device = device)
            .expand(B, self.num_players)
            .reshape(-1, 1)
            .expand(-1, T)
        )

        flat_obs_tokens = self._flatten_players(obs_tokens, name = "obs_tokens")
        flat_obs_channels = self._flatten_players(obs_channels, name = "obs_channels")

        decoded, _ = self._encode_history(
            flat_obs_tokens,
            flat_player_ids,
            flat_time_mask,
            use_cache = False,
            past_key_values = past_key_values,
        )
        fused_state_flat = self._encode_state_features(decoded, flat_obs_channels, flat_time_mask)
        fused_state = self._unflatten_players(
            fused_state_flat,
            batch_size = B,
            name = "fused_state",
        )

        if self.output_mode == "value":
            mixed_state = self._mix_critic_state(fused_state, time_mask)
            state_values = self.value_head(mixed_state).squeeze(-1)  # [B, T, P]
            state_values = self._apply_mask(state_values, time_mask.unsqueeze(-1))
            acting_players = player_ids.clamp(min = 0)
            player_mask = (player_ids >= 0) & time_mask
            player_oh = F.one_hot(acting_players.to(dtype = torch.long), num_classes = self.num_players)
            player_state_value = (state_values * player_oh.to(dtype = state_values.dtype)).sum(dim = 2)
            player_state_value = player_state_value * player_mask.to(player_state_value.dtype)
            return CriticOutput(
                state_values = state_values,
                player_state_value = player_state_value,
                past_key_values = past_key_values,
            )

        elif self.output_mode == "qvalue":
            if avail_weights is None or (avail_tokens is None and avail_action_ids is None):
                raise RuntimeError("qvalue critic mode requires avail_tokens (or avail_action_ids) and avail_weights tensors.")
            mixed_state = self._mix_critic_state(fused_state, time_mask)  # [B, T, P, D]
            if avail_probs_for_value is not None and self._use_action_vocab():
                if "action_taken" not in rollout.keys():
                    raise KeyError("avail_probs_for_value mode requires rollout['action_taken'].")
                avail_mask = (avail_weights != 0) & time_mask.unsqueeze(-1)
                vocab_encoded = self._get_action_vocab_encoded()  # [V, D]
                if avail_action_ids is not None:
                    action_ids = avail_action_ids.to(dtype = torch.long)
                else:
                    assert avail_tokens is not None
                    action_ids = self._lookup_action_ids(avail_tokens)  # [B, T, A]
                A = int(action_ids.shape[-1])
                weight = self.value_head.weight.squeeze(0).to(dtype = mixed_state.dtype)
                proj_state = mixed_state * weight  # [B, T, P, D]
                bias = self.value_head.bias

                # Taken-action Q(s, a_taken) WITH gradient (35x less backward HBM and 3.2x faster fwd+bwd on TPU!).
                taken_idx = rollout["action_taken"].to(dtype = torch.long).clamp(min = 0, max = A - 1)
                taken_vid = torch.gather(action_ids, dim = -1, index = taken_idx.unsqueeze(-1)).squeeze(-1)
                taken_avail_mask = torch.gather(avail_mask, dim = -1, index = taken_idx.unsqueeze(-1)).squeeze(-1)
                taken_feat = F.embedding(taken_vid, vocab_encoded)  # [B, T, D]
                taken_qvalues = torch.matmul(
                    proj_state,
                    taken_feat.to(dtype = proj_state.dtype).unsqueeze(-1),
                ).squeeze(-1)  # [B, T, P]
                if bias is not None:
                    taken_qvalues = taken_qvalues + bias.to(dtype = taken_qvalues.dtype).view(1, 1, 1)
                taken_qvalues = self._apply_mask(taken_qvalues, taken_avail_mask.unsqueeze(-1))

                # On-policy expected V_pi(s) = E_{a ~ pi}[Q(s, a)] computed with detached inputs
                # (exact algebraic equivalence to sum_a pi(a) Q(s, a), zero backward activations!).
                vocab_ng = vocab_encoded.detach()
                proj_ng = proj_state.detach()
                probs_ng = (
                    avail_probs_for_value.detach().to(dtype = proj_ng.dtype)
                    * avail_mask.to(dtype = proj_ng.dtype)
                )  # [B, T, A]
                if is_tpu_device(device):
                    # TPU MXU matmul [B, T, P, V] + gather A actions avoids materializing the
                    # large [B, T, A, D] embedding tensor (4.1x-5.6x faster and zero VMEM spill on v5e-1).
                    all_q_ng = torch.matmul(
                        proj_ng,
                        vocab_ng.to(dtype = proj_ng.dtype).transpose(0, 1),
                    )  # [B, T, P, V]
                    gather_idx = action_ids.unsqueeze(-2).expand(B, T, self.num_players, A)
                    q_a_ng = torch.gather(all_q_ng, dim = -1, index = gather_idx)  # [B, T, P, A]
                    state_value_pi = torch.matmul(
                        q_a_ng,
                        probs_ng.unsqueeze(-1),
                    ).squeeze(-1)  # [B, T, P]
                else:
                    action_feats_ng = F.embedding(action_ids, vocab_ng)  # [B, T, A, D]
                    expected_feat = torch.matmul(
                        probs_ng.unsqueeze(-2),
                        action_feats_ng.to(dtype = proj_ng.dtype),
                    ).squeeze(-2)  # [B, T, D]
                    state_value_pi = torch.matmul(
                        proj_ng,
                        expected_feat.unsqueeze(-1),
                    ).squeeze(-1)  # [B, T, P]
                if bias is not None:
                    prob_sum = probs_ng.sum(dim = -1, keepdim = True)
                    state_value_pi = (
                        state_value_pi
                        + bias.detach().to(dtype = state_value_pi.dtype).view(1, 1, 1) * prob_sum
                    )
                state_value_pi = self._apply_mask(state_value_pi, time_mask.unsqueeze(-1))
                return CriticOutput(
                    taken_qvalues = taken_qvalues,
                    state_values = state_value_pi,
                    past_key_values = past_key_values,
                )

            if self._use_action_vocab():
                avail_mask = (avail_weights != 0) & time_mask.unsqueeze(-1)
                vocab_encoded = self._get_action_vocab_encoded()  # [V, D]
                if avail_action_ids is not None:
                    action_ids = avail_action_ids.to(dtype = torch.long)
                else:
                    assert avail_tokens is not None
                    action_ids = self._lookup_action_ids(avail_tokens)  # [B, T, A]
                weight = self.value_head.weight.squeeze(0).to(dtype = mixed_state.dtype)
                proj_state = mixed_state * weight  # [B, T, P, D]
                if is_tpu_device(device):
                    # MXU [B, T, P, V] matmul + gather A actions avoids [B, T, A, D] gather traffic on TPU.
                    A = int(action_ids.shape[-1])
                    all_q = torch.matmul(
                        proj_state,
                        vocab_encoded.to(dtype = proj_state.dtype).transpose(0, 1),
                    )  # [B, T, P, V]
                    gather_idx = action_ids.unsqueeze(-2).expand(B, T, self.num_players, A)
                    qvalues = torch.gather(all_q, dim = -1, index = gather_idx).transpose(-1, -2)  # [B, T, A, P]
                else:
                    action_feats = F.embedding(action_ids, vocab_encoded)  # [B, T, A, D]
                    qvalues = torch.matmul(
                        action_feats.to(dtype = proj_state.dtype),
                        proj_state.transpose(-1, -2),
                    )  # [B, T, A, P]
                bias = self.value_head.bias
                if bias is not None:
                    qvalues = qvalues + bias.to(dtype = qvalues.dtype).view(1, 1, 1, 1)
            else:
                assert avail_tokens is not None
                action_feats, avail_mask = self._encode_action_features(
                    avail_tokens,
                    avail_weights,
                    time_mask,
                )
                qvalues = self._compute_qvalues(mixed_state, action_feats)  # [B, T, A, P]
            qvalues = qvalues.masked_fill(~avail_mask.unsqueeze(-1), 0.0)
            qvalues = self._apply_mask(qvalues, time_mask.unsqueeze(-1).unsqueeze(-1))
            if avail_probs_for_value is not None:
                if "action_taken" not in rollout.keys():
                    raise KeyError("avail_probs_for_value mode requires rollout['action_taken'].")
                A = int(qvalues.shape[2])
                action_taken = rollout["action_taken"].to(dtype = torch.long)
                action_oh = F.one_hot(action_taken.clamp(min = 0, max = A - 1), num_classes = A).to(
                    dtype = qvalues.dtype
                ).unsqueeze(-1)
                taken_qvalues = (qvalues * action_oh).sum(dim = 2)
                probs_ng = avail_probs_for_value.detach().to(dtype = qvalues.dtype).unsqueeze(-1)
                state_value_pi = (qvalues.detach() * probs_ng).sum(dim = 2)
                state_value_pi = self._apply_mask(state_value_pi, time_mask.unsqueeze(-1))
                return CriticOutput(
                    qvalues = qvalues,
                    taken_qvalues = taken_qvalues,
                    state_values = state_value_pi,
                    past_key_values = past_key_values,
                )
            return CriticOutput(qvalues = qvalues, past_key_values = past_key_values)

        else:
            raise ValueError(f"Unknown output_mode '{self.output_mode}'.")
