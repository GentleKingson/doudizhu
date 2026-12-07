from __future__ import annotations

from typing import Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from marvel.model.tensordict import TensorDict

from marvel.config import TrainConfig
from marvel.device import is_tpu_device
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

    @staticmethod
    def _score_actions_vocab_embed(
        proj_state: torch.Tensor,
        vocab_encoded: torch.Tensor,
        action_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Gather [B, T, A, D] embeddings then dot with proj_state [B, T, D] -> [B, T, A]."""
        action_feats = F.embedding(action_ids, vocab_encoded)
        return torch.matmul(
            action_feats.to(dtype = proj_state.dtype),
            proj_state.unsqueeze(-1),
        ).squeeze(-1)

    @staticmethod
    def _score_actions_vocab_matmul(
        proj_state: torch.Tensor,
        vocab_encoded: torch.Tensor,
        action_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score all V vocab actions via MXU matmul [B, T, V] then gather A legal actions."""
        all_logits = torch.matmul(
            proj_state,
            vocab_encoded.to(dtype = proj_state.dtype).transpose(0, 1),
        )
        return torch.gather(all_logits, dim = -1, index = action_ids)

    def forward(
        self,
        rollout: TensorDict | None = None,
        *,
        use_cache: bool = False,
        past_key_values: Optional[KVCache] = None,
        cache_only: bool = False,
        kv_reset_mask: Optional[torch.Tensor] = None,
        packed_step: Optional[torch.Tensor] = None,
        packed_num_actions: int = 0,
        packed_obs_tokens: int = 0,
        packed_channel_dim: int = 0,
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

        When *packed_step* is provided (1-buffer uint8 step packet `[B, packet_bytes]`
        produced by C++ `EnvBatch.step_packed(..., build_tpu_packet=True)`), inputs and
        `kv_reset_mask` are unpacked inside the compiled device graph for single-transfer
        T=1 rollout decode.
        """
        if packed_step is not None:
            B_pkt = int(packed_step.shape[0])
            P_pkt = self.num_players
            A_pkt = int(packed_num_actions)
            L_pkt = int(packed_obs_tokens)
            C_pkt = int(packed_channel_dim)
            off_aids = A_pkt * 4
            off_pid = off_aids + A_pkt * 2
            off_reset = off_pid + 1
            off_otok = off_reset + 1
            off_och = off_otok + P_pkt * L_pkt

            num_steps = torch.ones((B_pkt,), dtype = torch.long, device = packed_step.device)
            avail_weights = (
                packed_step[:, :off_aids].contiguous().view(torch.float32).reshape(B_pkt, 1, A_pkt)
            )
            aid_u8 = packed_step[:, off_aids:off_pid].reshape(B_pkt, 1, A_pkt, 2).to(dtype = torch.int32)
            avail_action_ids: torch.Tensor | None = aid_u8[..., 0] + (aid_u8[..., 1] << 8)
            avail_tokens: torch.Tensor | None = None
            player_ids = packed_step[:, off_pid:off_reset].to(dtype = torch.int32) - 128
            kv_reset_mask = packed_step[:, off_reset] != 0
            obs_tokens = packed_step[:, off_otok:off_och].reshape(B_pkt, 1, P_pkt, L_pkt)
            obs_channels = packed_step[:, off_och : off_och + P_pkt * C_pkt].reshape(B_pkt, 1, P_pkt, C_pkt)
        else:
            assert rollout is not None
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
            if 1 < T <= int(past_key_values.max_past_len):
                # Compile-friendly direct prefix prefill into per-layer KVCache buffers (no DynamicCache!).
                # Pure causal attention is exact because flat_time_mask is strictly left-aligned and
                # subsequent cached steps only attend to positions < seq_lens.
                cache_position = torch.arange(T, device = device)
                if self.attention_window > 0:
                    prefill_mask = self._build_local_causal_mask(
                        T,
                        self.attention_window,
                        dtype = self._attn_mask_dtype(token_embeds),
                        device = device,
                    )
                    prefill_pure_causal = False
                else:
                    prefill_mask = None
                    prefill_pure_causal = True
                self.decoder(
                    inputs_embeds = token_embeds,
                    attention_mask = prefill_mask,
                    position_ids = position_ids,
                    cache_position = cache_position,
                    use_cache = True,
                    past_key_values = past_key_values,
                    pure_causal = prefill_pure_causal,
                    return_dict = True,
                )
                past_key_values.set_lengths(flat_num_steps)
            else:
                temp_cache = DynamicCache()
                if self.attention_window > 0 and T > 1:
                    prefill_mask = self._build_local_causal_mask(
                        T,
                        self.attention_window,
                        dtype = self._attn_mask_dtype(token_embeds),
                        device = device,
                    )
                else:
                    prefill_mask = flat_time_mask.long()
                self.decoder(
                    inputs_embeds = token_embeds,
                    attention_mask = prefill_mask,
                    position_ids = position_ids,
                    use_cache = True,
                    past_key_values = temp_cache,
                    return_dict = True,
                )
                past_key_values.populate(temp_cache, flat_num_steps)
            return None

        if use_cache and kv_reset_mask is not None:
            assert past_key_values is not None
            flat_reset = (
                kv_reset_mask.repeat_interleave(P)
                if kv_reset_mask.shape[0] == B and P > 1
                else kv_reset_mask
            )
            past_key_values.reset(flat_reset)

        if packed_step is None:
            assert rollout is not None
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
        if self._is_packed_obs_channels(obs_channels):
            # Select acting player on the 8x smaller uint8 bit-packed tensor BEFORE unpacking (3x less unpack work).
            acting_obs_channels = (
                obs_channels.to(dtype = torch.int32) * player_oh.to(dtype = torch.int32)
            ).sum(dim = 2).to(dtype = torch.uint8)  # [B, T, C // 8]
        else:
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
            weight = self.logit_head.weight.squeeze(0).to(dtype = player_state.dtype)
            proj_state = player_state * weight  # [B, T, D]
            if T > 1 and is_tpu_device(device):
                # Training / full-sequence TPU path: MXU [B, T, V] matmul + gather A actions
                # (1.64x faster fwd+bwd and 8.3x less activation HBM than [B, T, A, D] F.embedding).
                avail_logits = self._score_actions_vocab_matmul(proj_state, vocab_encoded, action_ids)
            else:
                # T=1 rollout decode (or CPU/CUDA): gather A rows directly.
                avail_logits = self._score_actions_vocab_embed(proj_state, vocab_encoded, action_ids)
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
        agent_probs = self._apply_mask(agent_probs, avail_mask)

        avail_weights_f = avail_weights.float()
        sum_weights = avail_weights_f.sum(dim = -1, keepdim = True)
        env_uniform = torch.full_like(avail_weights_f, 1.0 / avail_weights_f.size(-1))
        env_probs = torch.where(sum_weights > 0, avail_weights_f / sum_weights.clamp(min = 1e-9), env_uniform)
        avail_probs = torch.where(mask.unsqueeze(-1), agent_probs, env_probs)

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
