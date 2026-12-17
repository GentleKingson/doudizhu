"""Internal Yomi checkpoint loading and belief sampling helpers.

Includes a static-KVCache + ``torch.compile`` fast path on TPU that eliminates
dynamic-shape recompilations during autoregressive belief decoding (50x+ speedup)
while preserving exact mathematical parity with the ``DynamicCache`` reference path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from marvel.device import autocast_context, is_tpu_device, resolve_device
from marvel.model.cache import KVCache
from marvel.runtime.checkpoints import CheckpointState, CheckpointStore, load_checkpoint_into_state
from yomi.config import ModelConfig, deserialize_train_config
from yomi.model import BeliefDecoderConcat


_YOMI_INF_B_BUCKETS = (1, 4, 8, 16, 32)
_YOMI_TOTAL_BUCKETS = (16, 32, 64, 128, 256, 512)
_YOMI_T_BUCKETS = (48, 96, 177)


def _next_bucket(val: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if val <= b:
            return b
    return val


class _StaticPrefillRunner(nn.Module):
    """Compileable fixed-shape prefill wrapper returning per-layer K/V tensors."""

    def __init__(self, model: BeliefDecoderConcat) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        obs_prefix_tokens: torch.Tensor,
        obs_prefix_mask: torch.Tensor,
        state_channels: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        past_kv, _ = self.model.prefill_belief_prefix(
            obs_prefix_tokens = obs_prefix_tokens,
            obs_prefix_mask = obs_prefix_mask,
            state_channels = state_channels,
            num_samples = 1,
        )
        return list(past_kv.key_cache), list(past_kv.value_cache)


class _StaticDecodeStepRunner(nn.Module):
    """Compileable fixed-shape single-row belief decode wrapper over static ``KVCache``."""

    def __init__(self, model: BeliefDecoderConcat) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        belief_input_token_step: torch.Tensor,  # [B_tot, E]
        candidate_tokens_step: torch.Tensor,    # [B_tot, A, E]
        candidate_valid_step: torch.Tensor,     # [B_tot, A]
        prefix_attn_mask: torch.Tensor,         # [B_tot, max_ctx]
        prefix_len_t: torch.Tensor,             # [1, 1]
        arange_ctx: torch.Tensor,               # [1, max_ctx]
        ones_mask: torch.Tensor,                # [B_tot, 1]
        kv: KVCache,
    ) -> torch.Tensor:
        batch_size = int(belief_input_token_step.shape[0])
        step_row = self.model._encode_belief_input_rows(belief_input_token_step.unsqueeze(1))
        seg_belief = torch.full((batch_size, 1), 2, dtype = torch.long, device = step_row.device)
        step_row = step_row + self.model.segment_embed(seg_belief)

        pos_ids = kv.next_position_ids(ones_mask)  # [B_tot, 1]
        cache_pos = pos_ids[0]                     # [1] (all rows share static bucket T_bucket + 1 + r)
        step_attn_mask = torch.where(
            (arange_ctx >= prefix_len_t) & (arange_ctx <= pos_ids),
            torch.ones_like(prefix_attn_mask),
            prefix_attn_mask,
        )
        kv.set_step_mask(ones_mask)
        out = self.model.decoder(
            inputs_embeds = step_row,
            attention_mask = step_attn_mask,
            position_ids = pos_ids,
            cache_position = cache_pos,
            past_key_values = kv,
            use_cache = True,
            return_dict = True,
        )
        kv.advance(ones_mask)
        logits = self.model.score_candidates(
            belief_hidden = out.last_hidden_state,
            candidate_tokens = candidate_tokens_step.unsqueeze(1),
            candidate_valid = candidate_valid_step.unsqueeze(1),
        ).squeeze(1)
        return logits


@dataclass(frozen = True)
class CurrentBeliefSample:
    history_str: str


class YomiBeliefModel:
    """Load a trained Yomi checkpoint and sample belief-conditioned determinized histories."""

    def __init__(
        self,
        *,
        model: BeliefDecoderConcat,
        game: Any,
        device: torch.device,
        train_config: Any | None = None,
        checkpoint_path: Path | None = None,
        use_static_cache: bool | None = None,
        amp_dtype: str | None = None,
    ) -> None:
        self._model = model
        self.game = game
        self._device = torch.device(device)
        self.train_config = train_config
        self.checkpoint_path = checkpoint_path
        self._on_tpu = is_tpu_device(self._device)
        self._use_static_cache = self._on_tpu if use_static_cache is None else bool(use_static_cache)
        # Validated by audit_yomi2.py: bf16 matches fp32 (0.2565 vs 0.2565 NLL, 100.0% top-1 agreement)
        self._amp_dtype = ("bf16" if self._on_tpu else "none") if amp_dtype is None else str(amp_dtype)

        self._max_ctx_len = int(game.MAX_GAME_HORIZON) + 1 + int(game.MAX_BELIEF_ROWS) + 8
        self._static_prefill_mod = _StaticPrefillRunner(model)
        self._static_decode_mod = _StaticDecodeStepRunner(model)
        self._compiled_prefill: Any = (
            torch.compile(self._static_prefill_mod, backend = "tpu", dynamic = False)
            if (self._on_tpu and self._use_static_cache)
            else self._static_prefill_mod
        )
        self._compiled_decode: Any = (
            torch.compile(self._static_decode_mod, backend = "tpu", dynamic = False)
            if (self._on_tpu and self._use_static_cache)
            else self._static_decode_mod
        )
        self._kv_by_bucket: dict[int, tuple[KVCache, torch.Tensor, torch.Tensor]] = {}

    def _get_static_kv(self, total_bucket: int) -> tuple[KVCache, torch.Tensor, torch.Tensor]:
        entry = self._kv_by_bucket.get(total_bucket)
        if entry is None:
            tr_cfg = self._model.decoder.config
            kv_heads = int(getattr(tr_cfg, "num_key_value_heads", None) or tr_cfg.num_attention_heads)
            head_dim = int(getattr(tr_cfg, "head_dim", None) or (tr_cfg.hidden_size // tr_cfg.num_attention_heads))
            cache_dtype = torch.bfloat16 if (self._on_tpu and self._amp_dtype == "bf16") else torch.float32
            kv = KVCache(
                n_layers = int(tr_cfg.num_hidden_layers),
                batch_size = int(total_bucket),
                max_ctx_len = int(self._max_ctx_len),
                num_heads = kv_heads,
                head_dim = head_dim,
                value_heads = kv_heads,
                value_head_dim = head_dim,
                dtype = cache_dtype,
                device = self._device,
                sliding_window = False,
            )
            ones_mask = torch.ones((total_bucket, 1), dtype = torch.long, device = self._device)
            arange_ctx = torch.arange(self._max_ctx_len, dtype = torch.long, device = self._device).view(1, -1)
            entry = (kv, ones_mask, arange_ctx)
            self._kv_by_bucket[total_bucket] = entry
        return entry

    @classmethod
    def load_from_checkpoint(
        cls,
        *,
        checkpoint: str | Path,
        device: str | torch.device = "cuda",
        game: Any | None = None,
        use_static_cache: bool | None = None,
        amp_dtype: str | None = None,
    ) -> "YomiBeliefModel":
        device_obj = resolve_device(device, allow_fallback = True)

        resolved_checkpoint = CheckpointStore.resolve_checkpoint_file_path(checkpoint)
        if not resolved_checkpoint.exists():
            raise FileNotFoundError(f"Yomi checkpoint not found: {resolved_checkpoint}")

        payload = CheckpointStore.load_checkpoint_payload_file(resolved_checkpoint, device = device_obj)
        train_config = deserialize_train_config(payload.get("train_config") or payload.get("yomi_config"))
        resolved_game = game if game is not None else getattr(train_config, "game", None)
        if resolved_game is None:
            raise ValueError("Yomi belief checkpoint is missing train_config game metadata; pass game explicitly.")

        if train_config is None:
            raise ValueError("Yomi belief checkpoint is missing train_config model metadata.")
        resolved_model_cfg = ModelConfig(**vars(train_config.model))

        model = BeliefDecoderConcat(game = resolved_game, model_cfg = resolved_model_cfg).to(device_obj)
        state = CheckpointState({
            "model_state_dict": model,
            "iteration": 0,
        })
        load_checkpoint_into_state(payload, state)
        if state.iteration <= 0:
            raise RuntimeError("Yomi belief checkpoint is missing required iteration metadata.")
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return cls(
            model = model,
            game = resolved_game,
            device = device_obj,
            train_config = train_config,
            checkpoint_path = resolved_checkpoint,
            use_static_cache = use_static_cache,
            amp_dtype = amp_dtype,
        )

    def _sample_determinized_histories_static(
        self,
        *,
        state_strings: list[str],
        obs_prefix_tokens_np: np.ndarray,
        obs_prefix_mask_np: np.ndarray,
        state_channels_np: np.ndarray,
        sample_count: int,
        temperature: float,
        seed: int,
    ) -> list[list[CurrentBeliefSample]]:
        batch_size = len(state_strings)
        total = batch_size * sample_count
        max_total = _YOMI_TOTAL_BUCKETS[-1]
        if total > max_total:
            # Recursively chunk into <= max_total batches
            max_infs = max(1, max_total // max(1, sample_count))
            out_chunked: list[list[CurrentBeliefSample]] = []
            for s0 in range(0, batch_size, max_infs):
                s1 = min(s0 + max_infs, batch_size)
                out_chunked.extend(
                    self._sample_determinized_histories_static(
                        state_strings = state_strings[s0:s1],
                        obs_prefix_tokens_np = obs_prefix_tokens_np[s0:s1],
                        obs_prefix_mask_np = obs_prefix_mask_np[s0:s1],
                        state_channels_np = state_channels_np[s0:s1],
                        sample_count = sample_count,
                        temperature = temperature,
                        seed = int(seed) + s0 * 9973,
                    )
                )
            return out_chunked

        _, time_dim, obs_width = obs_prefix_tokens_np.shape
        num_channels = int(state_channels_np.shape[-1])
        pad_tok = int(self.game.PAD_TOKEN)
        max_cand = int(self.game.MAX_BELIEF_CANDIDATES)
        max_btok = int(self.game.MAX_BELIEF_TOKENS)
        max_rows = int(self.game.MAX_BELIEF_ROWS)

        b_inf_bucket = _next_bucket(batch_size, _YOMI_INF_B_BUCKETS)
        t_bucket = _next_bucket(time_dim, _YOMI_T_BUCKETS)
        total_bucket = _next_bucket(total, _YOMI_TOTAL_BUCKETS)

        # Pad prefix inputs to static (b_inf_bucket, t_bucket)
        obs_pad_np = np.full((b_inf_bucket, t_bucket, obs_width), pad_tok, dtype = np.int64)
        obs_pad_np[:batch_size, :time_dim, :] = obs_prefix_tokens_np
        mask_pad_np = np.zeros((b_inf_bucket, t_bucket), dtype = np.int64)
        mask_pad_np[:batch_size, :time_dim] = obs_prefix_mask_np
        mask_pad_np[batch_size:, 0] = 1
        ch_pad_np = np.zeros((b_inf_bucket, num_channels), dtype = np.float32)
        ch_pad_np[:batch_size, :] = state_channels_np.astype(np.float32)

        obs_t = torch.from_numpy(obs_pad_np).to(self._device)
        mask_t = torch.from_numpy(mask_pad_np).to(self._device)
        ch_t = torch.from_numpy(ch_pad_np).to(self._device)

        kv, ones_mask, arange_ctx = self._get_static_kv(total_bucket)
        prefix_len = t_bucket + 1
        prefix_len_t = torch.full((1, 1), prefix_len, dtype = torch.long, device = self._device)

        # Build static [total_bucket, max_ctx_len] prefix attention mask (never mutated!)
        full_mask_np = np.zeros((total_bucket, self._max_ctx_len), dtype = np.int64)
        for b_i in range(batch_size):
            r0 = b_i * sample_count
            r1 = r0 + sample_count
            full_mask_np[r0:r1, :time_dim] = obs_prefix_mask_np[b_i : b_i + 1, :]
            full_mask_np[r0:r1, t_bucket] = 1  # state row sits at index t_bucket
        if total < total_bucket:
            full_mask_np[total:, 0] = 1
            full_mask_np[total:, t_bucket] = 1
        prefix_attn_mask = torch.from_numpy(full_mask_np).to(self._device)

        expanded_infoset_strs = [
            str(state_strings[batch_idx])
            for batch_idx in range(batch_size)
            for _ in range(sample_count)
        ]
        belief_input_np = np.full((total_bucket, max_btok), pad_tok, dtype = np.int64)
        belief_prefixes = [""] * total
        finished = [False] * total

        generator = torch.Generator(device = "cpu")
        generator.manual_seed(int(seed))

        with torch.inference_mode(), autocast_context(self._device, amp_dtype = self._amp_dtype):
            pref_keys, pref_vals = self._compiled_prefill(obs_t, mask_t, ch_t)
            # Static-shape scatter into KVCache (depends only on bucket sizes, never dynamic batch_size)
            rep_total = min(b_inf_bucket * sample_count, total_bucket)
            n_src = rep_total // sample_count
            for layer_idx in range(kv.n_layers):
                k_src = pref_keys[layer_idx][:n_src].repeat_interleave(sample_count, dim = 0)
                v_src = pref_vals[layer_idx][:n_src].repeat_interleave(sample_count, dim = 0)
                kv.key_cache[layer_idx][:rep_total, :, :prefix_len, :].copy_(k_src.to(dtype = kv.dtype))
                kv.value_cache[layer_idx][:rep_total, :, :prefix_len, :].copy_(v_src.to(dtype = kv.dtype))
            kv._seq_lens.fill_(prefix_len)
            kv._position_ids.fill_(prefix_len)

            for row_idx in range(max_rows):
                active_indices: list[int] = []
                for sample_idx, is_done in enumerate(finished):
                    if bool(is_done):
                        continue
                    prefix_text = str(belief_prefixes[sample_idx]).strip()
                    if prefix_text:
                        if int(prefix_text.count("|")) + 1 >= max_rows:
                            finished[sample_idx] = True
                            continue
                    active_indices.append(int(sample_idx))
                if not active_indices:
                    break

                # Deduplicate identical (infoset, prefix) pairs before calling C++ expand_belief_prefix_strs!
                uniq_key_map: dict[tuple[str, str], int] = {}
                uniq_infs: list[str] = []
                uniq_prefs: list[str] = []
                active_to_uniq: list[int] = []
                for sample_idx in active_indices:
                    key = (str(expanded_infoset_strs[sample_idx]), str(belief_prefixes[sample_idx]))
                    u = uniq_key_map.get(key)
                    if u is None:
                        u = len(uniq_infs)
                        uniq_key_map[key] = u
                        uniq_infs.append(key[0])
                        uniq_prefs.append(key[1])
                    active_to_uniq.append(u)
                decoded = self.game.expand_belief_prefix_strs(uniq_infs, uniq_prefs)
                row_tokens_uniq_np = np.asarray(decoded["candidate_tokens"], dtype = np.int64)
                row_valid_uniq_np = np.asarray(decoded["candidate_valid"], dtype = np.int64)
                belief_str_rows_uniq = [[str(item) for item in row] for row in decoded["candidate_belief_strs"]]

                row_tokens_np = np.full((total_bucket, max_cand, max_btok), pad_tok, dtype = np.int64)
                row_valid_np = np.zeros((total_bucket, max_cand), dtype = np.int64)
                belief_str_rows = [[""] * max_cand for _ in range(total)]
                any_valid = False
                for local_idx, sample_idx in enumerate(active_indices):
                    u = active_to_uniq[local_idx]
                    row_tokens_np[sample_idx] = row_tokens_uniq_np[u]
                    row_valid_np[sample_idx] = row_valid_uniq_np[u]
                    belief_str_rows[sample_idx] = belief_str_rows_uniq[u]
                    if bool(np.any(row_valid_uniq_np[u] > 0)):
                        any_valid = True
                if not any_valid:
                    break

                logits_raw = self._compiled_decode(
                    torch.from_numpy(belief_input_np).to(self._device),
                    torch.from_numpy(row_tokens_np).to(self._device),
                    torch.from_numpy(row_valid_np).to(self._device),
                    prefix_attn_mask,
                    prefix_len_t,
                    arange_ctx,
                    ones_mask,
                    kv,
                )
                logits_cpu = logits_raw.float().detach().cpu()[:total]
                valid_cpu = torch.from_numpy(row_valid_np[:total] > 0)
                active_cpu = valid_cpu.any(dim = -1)

                if float(temperature) <= 0.0:
                    masked_cpu = logits_cpu.masked_fill(~valid_cpu, torch.finfo(logits_cpu.dtype).min)
                    chosen_cpu = torch.where(active_cpu, masked_cpu.argmax(dim = -1), torch.zeros(total, dtype = torch.long))
                else:
                    masked_cpu = logits_cpu.masked_fill(~valid_cpu, torch.finfo(logits_cpu.dtype).min)
                    probs_cpu = torch.zeros_like(masked_cpu)
                    if bool(active_cpu.any().item()):
                        probs_cpu[active_cpu] = torch.softmax(masked_cpu[active_cpu] / float(temperature), dim = -1)
                    probs_cpu[~active_cpu, 0] = 1.0
                    chosen_cpu = torch.multinomial(probs_cpu, 1, generator = generator).squeeze(-1)

                chosen_np = chosen_cpu.numpy()
                active_np = active_cpu.numpy().astype(bool)
                belief_input_np.fill(pad_tok)
                for sample_idx in range(total):
                    if not bool(active_np[sample_idx]):
                        finished[sample_idx] = True
                        continue
                    pick_i = int(chosen_np[sample_idx])
                    belief_input_np[sample_idx] = row_tokens_np[sample_idx, pick_i]
                    next_prefix = str(belief_str_rows[sample_idx][pick_i]).strip()
                    if not next_prefix:
                        raise RuntimeError("expand_belief_prefix_strs returned an empty belief_str for a valid sampled candidate.")
                    belief_prefixes[sample_idx] = next_prefix

        # Deduplicate identical (infoset_str, belief_str) pairs before C++ determinization
        # (saves ~60% in endgame where particles frequently coincide).
        det_cache: dict[tuple[str, str], str] = {}
        uniq_infs: list[str] = []
        uniq_beliefs: list[str] = []
        pair_keys: list[tuple[str, str]] = []
        for batch_idx, infoset_str in enumerate(state_strings):
            for sample_idx in range(sample_count):
                flat_idx = int(batch_idx * sample_count + sample_idx)
                belief_str = str(belief_prefixes[flat_idx]).strip()
                key = (infoset_str, belief_str)
                pair_keys.append(key)
                if key not in det_cache:
                    det_cache[key] = ""
                    uniq_infs.append(infoset_str)
                    uniq_beliefs.append(belief_str)

        det_batch_fn = getattr(self.game, "determinize_history_strs", None)
        if callable(det_batch_fn) and uniq_infs:
            det_list = [str(x) for x in det_batch_fn(uniq_infs, uniq_beliefs)]
            for inf_s, b_s, h_s in zip(uniq_infs, uniq_beliefs, det_list, strict = False):
                det_cache[(inf_s, b_s)] = h_s
        else:
            for inf_s, b_s in zip(uniq_infs, uniq_beliefs, strict = False):
                det_cache[(inf_s, b_s)] = str(self.game.determinize_history_str(inf_s, b_s))

        out: list[list[CurrentBeliefSample]] = []
        for batch_idx in range(len(state_strings)):
            row_samples: list[CurrentBeliefSample] = []
            base_off = batch_idx * sample_count
            for sample_idx in range(sample_count):
                row_samples.append(CurrentBeliefSample(history_str = det_cache[pair_keys[base_off + sample_idx]]))
            out.append(row_samples)
        return out

    def sample_determinized_histories(
        self,
        *,
        infoset_strs: Sequence[str],
        num_samples: int,
        temperature: float,
        seed: int,
    ) -> list[list[CurrentBeliefSample]]:
        state_strings = [str(infoset).strip() for infoset in infoset_strs]
        if any(not state for state in state_strings):
            raise ValueError("infoset_strs must not contain empty items.")
        if not state_strings:
            return []
        if int(num_samples) <= 0:
            raise ValueError("num_samples must be positive.")
        if not np.isfinite(float(temperature)) or float(temperature) < 0.0:
            raise ValueError("temperature must be finite and non-negative.")

        batch = self.game.parse_infoset_strs(list(state_strings), [""] * len(state_strings))
        obs_tokens_np = np.asarray(batch.observations.tokens, dtype = np.int64)
        obs_channels_np = np.asarray(batch.observations.channels, dtype = np.int64)
        num_steps_np = np.asarray(batch.num_steps, dtype = np.int64)
        player_ids_hist_np = np.asarray(batch.player_ids, dtype = np.int64)

        batch_size, time_dim, _, obs_width = obs_tokens_np.shape
        num_channels = int(obs_channels_np.shape[-1])
        obs_prefix_tokens_np = np.full(
            (batch_size, time_dim, obs_width),
            fill_value = int(self.game.PAD_TOKEN),
            dtype = np.int64,
        )
        obs_prefix_mask_np = np.zeros((batch_size, time_dim), dtype = np.int64)
        state_channels_np = np.zeros((batch_size, num_channels), dtype = np.int64)

        for batch_idx in range(batch_size):
            step_count = int(num_steps_np[batch_idx])
            if step_count <= 0:
                raise RuntimeError("parse_infoset_strs returned a non-positive num_steps entry for Yomi belief input.")
            player_id = int(player_ids_hist_np[batch_idx, step_count - 1])
            if player_id < 0 or player_id >= int(self.game.NUM_PLAYERS):
                raise RuntimeError(
                    "parse_infoset_strs returned a non-active final player_id for Yomi belief input: "
                    f"{player_id}. Expected [0, {int(self.game.NUM_PLAYERS)})."
                )
            obs_prefix_tokens_np[batch_idx] = obs_tokens_np[batch_idx, :, player_id, :]
            obs_prefix_mask_np[batch_idx, :step_count] = 1
            state_channels_np[batch_idx] = obs_channels_np[batch_idx, step_count - 1, player_id, :]

        if self._use_static_cache:
            return self._sample_determinized_histories_static(
                state_strings = state_strings,
                obs_prefix_tokens_np = obs_prefix_tokens_np,
                obs_prefix_mask_np = obs_prefix_mask_np,
                state_channels_np = state_channels_np,
                sample_count = int(num_samples),
                temperature = float(temperature),
                seed = int(seed),
            )

        obs_prefix_tokens_base = torch.as_tensor(obs_prefix_tokens_np, dtype = torch.long, device = self._device)
        obs_prefix_mask_base = torch.as_tensor(obs_prefix_mask_np, dtype = torch.long, device = self._device)
        state_channels_base = torch.as_tensor(state_channels_np, dtype = torch.float32, device = self._device)

        sample_count = int(num_samples)
        batch_size = len(state_strings)
        total = batch_size * sample_count
        expanded_infoset_strs = [
            str(state_strings[batch_idx])
            for batch_idx in range(batch_size)
            for _ in range(sample_count)
        ]
        belief_input_step = torch.full(
            (total, int(self.game.MAX_BELIEF_TOKENS)),
            fill_value = int(self.game.PAD_TOKEN),
            dtype = torch.long,
            device = self._device,
        )
        belief_prefixes = [""] * total
        finished = [False] * total

        use_cpu_sampler = self._device.type in {"mps", "tpu"}
        generator = torch.Generator(device = "cpu" if use_cpu_sampler else self._device)
        generator.manual_seed(int(seed))

        with torch.inference_mode(), autocast_context(self._device, amp_dtype = self._amp_dtype):
            past_kv, attn_mask = self._model.prefill_belief_prefix(
                obs_prefix_tokens = obs_prefix_tokens_base,
                obs_prefix_mask = obs_prefix_mask_base,
                state_channels = state_channels_base,
                num_samples = sample_count,
            )
            for row_idx in range(int(self.game.MAX_BELIEF_ROWS)):
                active_indices: list[int] = []
                for sample_idx, is_done in enumerate(finished):
                    if bool(is_done):
                        continue
                    prefix_text = str(belief_prefixes[sample_idx]).strip()
                    if prefix_text:
                        prefix_rows = int(prefix_text.count("|")) + 1
                        if prefix_rows >= int(self.game.MAX_BELIEF_ROWS):
                            finished[sample_idx] = True
                            continue
                    active_indices.append(int(sample_idx))
                if not active_indices:
                    break

                active_infoset_strs = [str(expanded_infoset_strs[sample_idx]) for sample_idx in active_indices]
                active_prefixes = [str(belief_prefixes[sample_idx]) for sample_idx in active_indices]
                decoded = self.game.expand_belief_prefix_strs(active_infoset_strs, active_prefixes)
                row_tokens_active_np = np.asarray(decoded["candidate_tokens"], dtype = np.int64)
                row_valid_active_np = np.asarray(decoded["candidate_valid"], dtype = np.int64)
                belief_str_rows_active = [[str(item) for item in row] for row in decoded["candidate_belief_strs"]]
                expected_row_tokens_shape = (
                    len(active_indices),
                    int(self.game.MAX_BELIEF_CANDIDATES),
                    int(self.game.MAX_BELIEF_TOKENS),
                )
                expected_row_valid_shape = (
                    len(active_indices),
                    int(self.game.MAX_BELIEF_CANDIDATES),
                )
                if row_tokens_active_np.shape != expected_row_tokens_shape:
                    raise RuntimeError(
                        "expand_belief_prefix_strs candidate_tokens shape mismatch during Yomi sampling: "
                        f"{tuple(row_tokens_active_np.shape)} vs {expected_row_tokens_shape}."
                    )
                if row_valid_active_np.shape != expected_row_valid_shape:
                    raise RuntimeError(
                        "expand_belief_prefix_strs candidate_valid shape mismatch during Yomi sampling: "
                        f"{tuple(row_valid_active_np.shape)} vs {expected_row_valid_shape}."
                    )
                if len(belief_str_rows_active) != len(active_indices):
                    raise RuntimeError(
                        "expand_belief_prefix_strs candidate_belief_strs batch mismatch during Yomi sampling: "
                        f"{len(belief_str_rows_active)} vs {len(active_indices)}."
                    )
                for row in belief_str_rows_active:
                    if len(row) != int(self.game.MAX_BELIEF_CANDIDATES):
                        raise RuntimeError(
                            "expand_belief_prefix_strs candidate_belief_strs candidate width mismatch during Yomi sampling."
                        )

                row_tokens_np = np.full(
                    (
                        total,
                        int(self.game.MAX_BELIEF_CANDIDATES),
                        int(self.game.MAX_BELIEF_TOKENS),
                    ),
                    fill_value = int(self.game.PAD_TOKEN),
                    dtype = np.int64,
                )
                row_valid_np = np.zeros(
                    (total, int(self.game.MAX_BELIEF_CANDIDATES)),
                    dtype = np.int64,
                )
                belief_str_rows = [
                    [""] * int(self.game.MAX_BELIEF_CANDIDATES)
                    for _ in range(total)
                ]
                for local_idx, sample_idx in enumerate(active_indices):
                    row_tokens_np[int(sample_idx)] = row_tokens_active_np[int(local_idx)]
                    row_valid_np[int(sample_idx)] = row_valid_active_np[int(local_idx)]
                    belief_str_rows[int(sample_idx)] = list(belief_str_rows_active[int(local_idx)])

                cand_tokens_step = torch.as_tensor(row_tokens_np, dtype = torch.long, device = self._device)
                cand_valid_step = torch.as_tensor(row_valid_np, dtype = torch.long, device = self._device)
                active = cand_valid_step.any(dim = -1)
                if not bool(active.any().item()):
                    break

                logits_raw, past_kv, attn_mask = self._model.decode_belief_step(
                    belief_input_token_step = belief_input_step,
                    candidate_tokens_step = cand_tokens_step,
                    candidate_valid_step = cand_valid_step,
                    past_key_values = past_kv,
                    attention_mask = attn_mask,
                )
                logits = logits_raw.float()
                valid_mask = cand_valid_step.to(dtype = torch.bool)
                if float(temperature) <= 0.0:
                    masked_logits = logits.masked_fill(~valid_mask, torch.finfo(logits.dtype).min)
                    chosen = torch.where(
                        active,
                        masked_logits.argmax(dim = -1),
                        torch.zeros(total, dtype = torch.long, device = self._device),
                    )
                else:
                    if use_cpu_sampler:
                        logits_cpu = logits.detach().cpu()
                        valid_cpu = valid_mask.detach().cpu()
                        active_cpu = active.detach().cpu()
                        masked_cpu = logits_cpu.masked_fill(~valid_cpu, torch.finfo(logits_cpu.dtype).min)
                        probs_cpu = torch.zeros_like(masked_cpu)
                        if bool(active_cpu.any().item()):
                            probs_cpu[active_cpu] = torch.softmax(masked_cpu[active_cpu] / float(temperature), dim = -1)
                        probs_cpu[~active_cpu, 0] = 1.0
                        chosen = torch.multinomial(probs_cpu, 1, generator = generator).squeeze(-1).to(self._device)
                    else:
                        masked_logits = logits.masked_fill(~valid_mask, torch.finfo(logits.dtype).min)
                        probs = torch.zeros_like(masked_logits)
                        if bool(active.any().item()):
                            probs_active = torch.softmax(masked_logits[active] / float(temperature), dim = -1)
                            probs[active] = probs_active
                        probs[~active, 0] = 1.0
                        chosen = torch.multinomial(probs, 1, generator = generator).squeeze(-1)

                row_indices = torch.arange(total, device = self._device)
                picked_tokens = cand_tokens_step[row_indices, chosen]
                belief_input_step = torch.where(
                    active.unsqueeze(-1),
                    picked_tokens,
                    torch.full_like(picked_tokens, fill_value = int(self.game.PAD_TOKEN)),
                )
                chosen_np = chosen.detach().cpu().numpy()
                active_np = active.detach().cpu().numpy().astype(bool)
                for sample_idx in range(total):
                    if not bool(active_np[sample_idx]):
                        finished[sample_idx] = True
                        continue
                    next_prefix = str(belief_str_rows[sample_idx][int(chosen_np[sample_idx])]).strip()
                    if not next_prefix:
                        raise RuntimeError("expand_belief_prefix_strs returned an empty belief_str for a valid sampled candidate.")
                    belief_prefixes[sample_idx] = next_prefix

        # Deduplicate identical (infoset_str, belief_str) pairs before C++ determinization
        # (saves ~60% in endgame where particles frequently coincide).
        det_cache: dict[tuple[str, str], str] = {}
        uniq_infs: list[str] = []
        uniq_beliefs: list[str] = []
        pair_keys: list[tuple[str, str]] = []
        for batch_idx, infoset_str in enumerate(state_strings):
            for sample_idx in range(sample_count):
                flat_idx = int(batch_idx * sample_count + sample_idx)
                belief_str = str(belief_prefixes[flat_idx]).strip()
                key = (infoset_str, belief_str)
                pair_keys.append(key)
                if key not in det_cache:
                    det_cache[key] = ""
                    uniq_infs.append(infoset_str)
                    uniq_beliefs.append(belief_str)

        det_batch_fn = getattr(self.game, "determinize_history_strs", None)
        if callable(det_batch_fn) and uniq_infs:
            det_list = [str(x) for x in det_batch_fn(uniq_infs, uniq_beliefs)]
            for inf_s, b_s, h_s in zip(uniq_infs, uniq_beliefs, det_list, strict = False):
                det_cache[(inf_s, b_s)] = h_s
        else:
            for inf_s, b_s in zip(uniq_infs, uniq_beliefs, strict = False):
                det_cache[(inf_s, b_s)] = str(self.game.determinize_history_str(inf_s, b_s))

        out: list[list[CurrentBeliefSample]] = []
        for batch_idx in range(len(state_strings)):
            row_samples: list[CurrentBeliefSample] = []
            base_off = batch_idx * sample_count
            for sample_idx in range(sample_count):
                row_samples.append(CurrentBeliefSample(history_str = det_cache[pair_keys[base_off + sample_idx]]))
            out.append(row_samples)
        return out


__all__ = [
    "CurrentBeliefSample",
    "YomiBeliefModel",
]
