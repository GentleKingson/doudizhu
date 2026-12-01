from __future__ import annotations

from typing import Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from marvel.model.tensordict import TensorDict

from marvel.config import TrainConfig
from .base import BaseMarvelModule
from .cache import DynamicCache, KVCache
from .types import ActiveAgentOutput


class Agent(BaseMarvelModule):
    checkpoint_state_key = "agent_state_dict"

    def __init__(self, cfg: TrainConfig, *, enable_value_head: bool = False):
        super().__init__(cfg)
        self.value_head: nn.Module | None = (
            self._build_output_proj(self.feature_dim, std = 0.01) if enable_value_head else None
        )
        self.logit_head = self._build_output_proj(self.feature_dim)

    def enable_value_head(self) -> None:
        if self.value_head is None:
            self.value_head = self._build_output_proj(self.feature_dim, std = 0.01)

    def forward(
        self,
        rollout: TensorDict,
        *,
        use_cache: bool = False,
        past_key_values: Optional[KVCache] = None,
        cache_only: bool = False,
    ) -> ActiveAgentOutput | None:
        """Run the agent policy on per-environment trajectories.

        Cache contract:
        - `rollout` stays environment-shaped (`B` batch, `P` players).
        - Internally the decoder path flattens players to `BP = B * P`.
        - When `use_cache=True`, `past_key_values.batch_size` must equal `BP`.

        When *cache_only* is True the decoder is run once over the full
        sequence to populate *past_key_values* (via a temporary
        :class:`DynamicCache`), skipping the state / action / policy
        heads entirely.  Returns ``None`` in this mode.
        """
        self._validate_rollout(rollout, require_actions = not cache_only, cache_only = cache_only)
        num_steps = rollout["num_steps"]
        obs_tokens = rollout["obs_tokens"]
        device = obs_tokens.device
        B, T, P, _ = self._shape(obs_tokens, (None, None, self.num_players, None), "obs_tokens")

        time_mask = self._build_time_mask(num_steps, T, device = device)
        flat_time_mask = time_mask.repeat_interleave(P, dim = 0)
        flat_num_steps = num_steps.repeat_interleave(P)
        flat_player_ids = torch.arange(P, device = device).expand(B, P).reshape(-1, 1).expand(-1, T)
        flat_obs_tokens = self._flatten_players(obs_tokens, name = "obs_tokens")

        if use_cache:
            if past_key_values is None:
                raise ValueError("past_key_values must be provided when use_cache=True.")
            if not cache_only:
                expected_batch = B * P
                if int(past_key_values.batch_size) != int(expected_batch):
                    raise ValueError(
                        "When use_cache=True, past_key_values.batch_size must match flattened player batch "
                        f"B*P={B}*{P}={expected_batch}; got {past_key_values.batch_size}."
                    )

        if cache_only:
            if past_key_values is None:
                raise ValueError("past_key_values must be provided when cache_only=True.")
            token_embeds = self._embed_tokens(flat_obs_tokens, flat_player_ids)
            position_ids = torch.arange(T, device = device).unsqueeze(0).expand(B * P, T)
            if T == int(past_key_values.max_past_len):
                # Compile-friendly direct prefill into per-layer KVCache buffers (no DynamicCache graph break!).
                cache_position = torch.arange(T, device = device)
                self.decoder(
                    inputs_embeds = token_embeds,
                    attention_mask = flat_time_mask.long(),
                    position_ids = position_ids,
                    cache_position = cache_position,
                    use_cache = True,
                    past_key_values = past_key_values,
                    return_dict = True,
                )
                past_key_values.set_lengths(flat_num_steps)
            else:
                temp_cache = DynamicCache()
                self.decoder(
                    inputs_embeds = token_embeds,
                    attention_mask = flat_time_mask.long(),
                    position_ids = position_ids,
                    use_cache = True,
                    past_key_values = temp_cache,
                    return_dict = True,
                )
                past_key_values.populate(temp_cache, flat_num_steps)
            return None

        player_ids = rollout["player_ids"]
        obs_channels = rollout["obs_channels"]
        avail_weights = rollout["avail_weights"]
        avail_tokens = rollout["avail_tokens"] if "avail_tokens" in rollout.keys() else None
        avail_action_ids = rollout["avail_action_ids"] if "avail_action_ids" in rollout.keys() else None
        if avail_action_ids is not None:
            B, T, A = self._shape(avail_action_ids, (B, T, None), "avail_action_ids")
        else:
            assert avail_tokens is not None
            B, T, A, _ = self._shape(avail_tokens, (B, T, None, None), "avail_tokens")

        decoded, _ = self._encode_history(
            flat_obs_tokens,
            flat_player_ids,
            flat_time_mask,
            use_cache = use_cache,
            past_key_values = past_key_values,
        )

        # Select only the acting player at each (b, t) before running state_mlp, action_mlp,
        # logit_head, and value_head — mathematically identical (non-acting players were zeroed
        # out) while eliminating 2/3 of downstream FLOPs and HBM activations for 3-player DouDiZhu.
        # Use vectorized one-hot multiply-sum instead of torch.gather(dim=2): 375x faster on TPU XLA!
        acting_players = player_ids.clamp(min = 0)
        mask = player_ids >= 0
        player_mask = mask & time_mask

        decoded_btph = self._unflatten_players(decoded, batch_size = B, name = "decoded")
        player_oh = F.one_hot(acting_players.to(dtype = torch.long), num_classes = P).unsqueeze(-1)
        acting_decoded = (decoded_btph * player_oh.to(dtype = decoded_btph.dtype)).sum(dim = 2)  # [B, T, H]
        ch_dtype = decoded_btph.dtype
        acting_obs_channels = (
            obs_channels.to(dtype = ch_dtype) * player_oh.to(dtype = ch_dtype)
        ).sum(dim = 2)  # [B, T, C]

        player_state = self._encode_state_features(acting_decoded, acting_obs_channels, player_mask)

        avail_weights_masked = avail_weights * time_mask.unsqueeze(-1).to(dtype = avail_weights.dtype)
        if self._use_action_vocab():
            avail_mask = (avail_weights_masked != 0) & player_mask.unsqueeze(-1)
            vocab_encoded = self._get_action_vocab_encoded()  # [V, D]
            if avail_action_ids is not None:
                action_ids = avail_action_ids.to(dtype = torch.long)
            else:
                assert avail_tokens is not None
                action_ids = self._lookup_action_ids(avail_tokens)  # [B, T, A]
            # Vectorized 1D row embedding gather + batched dot product (2.2x faster than [V] matmul+gather on TPU).
            action_feats = F.embedding(action_ids, vocab_encoded)  # [B, T, A, D]
            weight = self.logit_head.weight.squeeze(0).to(dtype = player_state.dtype)
            proj_state = player_state * weight  # [B, T, D]
            avail_logits = torch.matmul(
                action_feats.to(dtype = proj_state.dtype),
                proj_state.unsqueeze(-1),
            ).squeeze(-1)  # [B, T, A]
            if self.logit_head.bias is not None:
                avail_logits = avail_logits + self.logit_head.bias.to(dtype = avail_logits.dtype)
        else:
            assert avail_tokens is not None
            action_feats, avail_mask = self._encode_action_features(
                avail_tokens,
                avail_weights_masked,
                player_mask,
            )
            fused_action_state = player_state.unsqueeze(-2) * action_feats
            avail_logits = self.logit_head(fused_action_state).squeeze(-1)

        mask_value = torch.finfo(avail_logits.dtype).min
        avail_logits = avail_logits.masked_fill(~avail_mask, mask_value)
        log_prior = avail_weights_masked.clamp(min = 1e-9).log().to(dtype = avail_logits.dtype)
        avail_logits = avail_logits + avail_mask.to(dtype = avail_logits.dtype) * log_prior

        agent_probs = torch.softmax(avail_logits.float(), dim = -1)
        agent_probs = self._apply_mask(agent_probs, avail_mask).to(dtype = avail_logits.dtype)

        sum_weights = avail_weights.sum(dim = -1, keepdim = True)
        env_uniform = torch.full_like(avail_weights, 1.0 / avail_weights.size(-1))
        env_probs = torch.where(sum_weights > 0, avail_weights / sum_weights.clamp(min = 1e-9), env_uniform)
        avail_probs = torch.where(mask.unsqueeze(-1), agent_probs, env_probs.to(dtype = agent_probs.dtype))

        state_values = None
        player_state_value = None
        if self.value_head is not None:
            player_state_value = self.value_head(player_state).squeeze(-1)
            player_state_value = player_state_value * player_mask.to(dtype = player_state_value.dtype)
            state_values = (
                player_oh.squeeze(-1).to(dtype = player_state_value.dtype)
                * player_state_value.unsqueeze(-1)
            )

        return ActiveAgentOutput(
            avail_probs = avail_probs,
            mask = mask,
            past_key_values = past_key_values,
            state_values = state_values,
            player_state_value = player_state_value,
        )
