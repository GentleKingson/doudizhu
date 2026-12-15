"""Game-agnostic search rollout session adapter over MARVEL Sampler.

Supports:
  - Exact 3-player trajectory prefill (via ``game.parse_history_strs``)
  - Unified DouDiZhu utility shaping ``u(r; w)`` via ``win_reward_weight``
  - Optional ``rollout_horizon`` truncation with ``CentralCritic`` leaf bootstrap
  - TPU static-bucket compiled KV-cache prefill + T=1 decode for fast batched CRN rollouts
  - CRN aligned per-particle RNG when ``rollout_temp > 0``
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from kagami.search._sampler_bootstrap import (
    build_sampler,
    prefill_sampler_rollout_buffer_from_history_strs,
    validate_prefilled_rollout_timeline,
)
from kagami.search.utility import shape_doudizhu_player_utility
from marvel.device import autocast_context, is_tpu_device, parse_amp_dtype
from marvel.model import KVCache
from marvel.model.action_vocab import ActionVocabSpec, build_doudizhu_action_vocab, lookup_action_vocab_ids_np
from marvel.model.tensordict import TensorDict
from marvel.runtime.rollout_conversion import history_batch_to_rollout
from marvel.runtime.sampler import Sampler


_ROLLOUT_TPU_B_BUCKETS = (32, 64, 128, 256)
_ROLLOUT_TPU_T_BUCKETS = (48, 96, 177)


def _next_bucket(val: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if val <= b:
            return b
    return val


class _BatchedTpuRolloutRunner:
    """Persistent static-bucket compiled TPU rollout executor for SearchRolloutSession."""

    def __init__(
        self,
        *,
        game: Any,
        agent_model: Any,
        device: torch.device,
        amp_dtype: str | torch.dtype | None = None,
    ) -> None:
        self._game = game
        self._agent = agent_model
        self._device = device
        self._amp_dtype = amp_dtype
        self._resolved_amp_dtype = parse_amp_dtype(amp_dtype)
        self._num_players = int(game.NUM_PLAYERS)
        self._num_tokens = int(game.NUM_TOKENS)
        self._max_horizon = int(game.MAX_GAME_HORIZON)
        self._pad_token = int(game.PAD_TOKEN)
        self._agent.eval()
        self._vocab_spec: ActionVocabSpec | None = (
            build_doudizhu_action_vocab(game)
            if getattr(self._agent, "_action_encoder_mode", None) == "vocab"
            else None
        )
        if hasattr(self._agent, "refresh_action_vocab_cache"):
            with torch.inference_mode(), autocast_context(self._device, amp_dtype = self._amp_dtype):
                self._agent.refresh_action_vocab_cache()
        self._compiled_agent = torch.compile(self._agent, backend = "tpu", dynamic = False)
        self._kv_cache_by_bucket: dict[int, KVCache] = {}
        self._ones_by_bucket: dict[int, torch.Tensor] = {}
        self._reset_all_by_bucket: dict[int, torch.Tensor] = {}

    def _get_kv_and_ones(self, bucket_b: int) -> tuple[KVCache, torch.Tensor]:
        kv = self._kv_cache_by_bucket.get(bucket_b)
        if kv is None:
            decoder_cfg = self._agent.decoder.config
            kv_heads = (
                decoder_cfg.num_key_value_heads
                if decoder_cfg.num_key_value_heads is not None
                else decoder_cfg.num_attention_heads
            )
            head_dim = decoder_cfg.hidden_size // decoder_cfg.num_attention_heads
            cache_dtype = (
                self._resolved_amp_dtype
                if self._resolved_amp_dtype is not None
                else next(self._agent.parameters()).dtype
            )
            kv = KVCache(
                self._agent.decoder_n_layers,
                bucket_b * self._num_players,
                max_ctx_len = self._max_horizon,
                num_heads = kv_heads,
                head_dim = head_dim,
                value_heads = kv_heads,
                value_head_dim = head_dim,
                dtype = cache_dtype,
                device = self._device,
                sliding_window = False,
            )
            self._kv_cache_by_bucket[bucket_b] = kv
            self._ones_by_bucket[bucket_b] = torch.ones((bucket_b,), dtype = torch.long, device = self._device)
            self._reset_all_by_bucket[bucket_b] = torch.ones(
                (bucket_b * self._num_players,), dtype = torch.bool, device = self._device
            )
        return kv, self._ones_by_bucket[bucket_b]

    def run_chunk(
        self,
        *,
        state_histories: list[str],
        pending: str | Sequence[str],
        root_action_indices: np.ndarray,
        root_player_id: int | Sequence[int],
        rollout_temp: float,
        seed: int,
        max_steps: int,
        particle_ids: Sequence[int] | None = None,
        track_histories: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Run up to ``max_steps`` compiled TPU rollout steps.

        Returns ``(raw_root_rewards [N], is_terminal [N], final_histories [N])``.
        """
        n = len(state_histories)
        pend_list = [str(pending)] * n if isinstance(pending, str) else [str(p) for p in pending]
        root_pids_arr = (
            np.full((n,), int(root_player_id), dtype = np.int64)
            if isinstance(root_player_id, (int, np.integer))
            else np.asarray(root_player_id, dtype = np.int64)
        )
        bucket_b = _next_bucket(n, _ROLLOUT_TPU_B_BUCKETS)
        kv, ones_b = self._get_kv_and_ones(bucket_b)
        kv.reset(self._reset_all_by_bucket[bucket_b])

        envs, env_step = self._game.reconstruct_envs(
            state_histories,
            pending_actions = pend_list,
            seed = int(seed),
        )
        cur_histories = list(state_histories) if track_histories else []

        # Shared-history deduplication for prefill: when evaluating K actions on U unique particles,
        # parse & prefill ONLY the U unique histories once, then gather-copy KV slots into bucket_b!
        uniq_key_to_idx: dict[tuple[str, str], int] = {}
        uniq_histories: list[str] = []
        uniq_pends: list[str] = []
        row_to_uniq: list[int] = []
        for h_s, p_s in zip(state_histories, pend_list, strict = False):
            key = (h_s, p_s)
            u_idx = uniq_key_to_idx.get(key)
            if u_idx is None:
                u_idx = len(uniq_histories)
                uniq_key_to_idx[key] = u_idx
                uniq_histories.append(h_s)
                uniq_pends.append(p_s)
            row_to_uniq.append(u_idx)

        u_count = len(uniq_histories)
        u_bucket = _next_bucket(u_count, _ROLLOUT_TPU_B_BUCKETS)
        use_shared_prefill = u_count < n and u_bucket < bucket_b
        pref_histories = uniq_histories if use_shared_prefill else state_histories
        pref_pends = uniq_pends if use_shared_prefill else pend_list
        pref_n = u_count if use_shared_prefill else n
        pref_bucket = u_bucket if use_shared_prefill else bucket_b

        parse_history_strs = getattr(self._game, "parse_history_strs", None)
        has_pend = any(bool(p) for p in pref_pends)
        if callable(parse_history_strs):
            h_batch = parse_history_strs(pref_histories, pref_pends) if has_pend else parse_history_strs(pref_histories)
            roll_prefix, num_steps_np, _, _, _ = history_batch_to_rollout(
                history_batch = h_batch,
                device = torch.device("cpu"),
                pad_token_id = self._pad_token,
                prefix_mode = "from_action_taken",
            )
        else:
            infoset_rows = [str(x) for x in self._game.infoset_str_from_history_strs(pref_histories)]
            h_batch = self._game.parse_infoset_strs(infoset_rows, pref_pends)
            roll_prefix, num_steps_np, _, _, _ = history_batch_to_rollout(
                history_batch = h_batch,
                device = torch.device("cpu"),
                pad_token_id = self._pad_token,
                prefix_mode = "ignore",
            )

        prefix_lens_np = np.asarray(num_steps_np, dtype = np.int64) - 1
        max_pref = int(prefix_lens_np.max()) if pref_n > 0 else 0
        if max_pref > 0:
            bucket_t = _next_bucket(max_pref, _ROLLOUT_TPU_T_BUCKETS)
            obs_src = roll_prefix["obs_tokens"]  # [pref_n, T_src, P, L]
            t_copy = min(max_pref, int(obs_src.shape[1]))
            obs_pad = torch.full(
                (pref_bucket, bucket_t, self._num_players, int(obs_src.shape[3])),
                fill_value = self._pad_token,
                dtype = torch.long,
            )
            obs_pad[:pref_n, :t_copy] = obs_src[:, :t_copy].to(dtype = torch.long)
            ns_pad = torch.zeros((pref_bucket,), dtype = torch.long)
            ns_pad[:pref_n] = torch.as_tensor(prefix_lens_np, dtype = torch.long)
            prefill_td = TensorDict(
                {
                    "num_steps": ns_pad.to(self._device),
                    "obs_tokens": obs_pad.to(self._device),
                },
                batch_size = [pref_bucket],
                device = self._device,
            )
            if use_shared_prefill:
                src_kv, _ = self._get_kv_and_ones(pref_bucket)
                src_kv.reset(self._reset_all_by_bucket[pref_bucket])
                with torch.inference_mode(), autocast_context(self._device, amp_dtype = self._amp_dtype):
                    self._compiled_agent(
                        rollout = prefill_td,
                        use_cache = True,
                        past_key_values = src_kv,
                        cache_only = True,
                    )
                # Expand [u_idx * P + p] -> full static [bucket_b * P] (padded slots copy 0)
                # so XLA compiles a single static-shape gather per (pref_bucket, bucket_b) pair!
                p_num = self._num_players
                gather_ids = [u_idx * p_num + p for u_idx in row_to_uniq for p in range(p_num)]
                pad_slots = (bucket_b * p_num) - len(gather_ids)
                if pad_slots > 0:
                    gather_ids.extend([0] * pad_slots)
                kv.copy_from_indexed(src_kv, torch.tensor(gather_ids, dtype = torch.long, device = self._device))
            else:
                with torch.inference_mode(), autocast_context(self._device, amp_dtype = self._amp_dtype):
                    self._compiled_agent(
                        rollout = prefill_td,
                        use_cache = True,
                        past_key_values = kv,
                        cache_only = True,
                    )

        # Prepare per-particle CRN RNGs when sampling with temperature > 0
        if float(rollout_temp) > 0.0:
            p_ids = list(range(n)) if particle_ids is None else [int(x) for x in particle_ids]
            row_rngs = [np.random.default_rng(int(seed) + 1000003 * pid_i + 17) for pid_i in p_ids]
        else:
            row_rngs = []

        raw_rewards = np.zeros(n, dtype = np.float64)
        is_term = np.asarray(env_step.is_terminal, dtype = bool).copy()
        step_rew = np.asarray(env_step.rewards, dtype = np.float64)
        if np.any(is_term):
            raw_rewards[is_term] = step_rew[is_term, root_pids_arr[is_term]]

        # Pre-allocate host padding buffers
        avail_a = int(np.asarray(env_step.available_actions.tokens).shape[1])
        avail_l = int(np.asarray(env_step.available_actions.tokens).shape[2])
        obs_l = int(np.asarray(env_step.observations.tokens).shape[2])
        ch_c = int(np.asarray(env_step.observations.channels).shape[2])

        loop_idx = 0
        with torch.inference_mode(), autocast_context(self._device, amp_dtype = self._amp_dtype):
            while not bool(np.all(is_term)) and loop_idx < int(max_steps):
                loop_idx += 1
                pids_np = np.asarray(env_step.player_ids, dtype = np.int64)
                obs_tok_np = np.asarray(env_step.observations.tokens, dtype = np.int64)
                obs_ch_np = np.asarray(env_step.observations.channels, dtype = np.int64)
                aw_np = np.asarray(env_step.available_actions.weights, dtype = np.float32)
                at_np = np.asarray(env_step.available_actions.tokens, dtype = np.int64)

                # Pad to bucket_b
                obs_tok_pad = np.full((bucket_b, 1, self._num_players, obs_l), self._pad_token, dtype = np.int64)
                obs_tok_pad[:n, 0] = obs_tok_np

                if loop_idx == 1:
                    # Step 1 always executes the forced root action: update KV-cache only and skip
                    # action encoder, logit head, and host D2H sync!
                    step_td = TensorDict(
                        {
                            "num_steps": ones_b,
                            "obs_tokens": torch.from_numpy(obs_tok_pad).to(self._device),
                        },
                        batch_size = [bucket_b],
                        device = self._device,
                    )
                    self._compiled_agent(
                        rollout = step_td,
                        use_cache = True,
                        past_key_values = kv,
                        cache_only = True,
                    )
                    chosen = np.asarray(root_action_indices, dtype = np.int64).copy()
                else:
                    pids_pad = np.full((bucket_b, 1), -1, dtype = np.int64)
                    pids_pad[:n, 0] = pids_np
                    obs_ch_pad = np.zeros((bucket_b, 1, self._num_players, ch_c), dtype = np.int64)
                    obs_ch_pad[:n, 0] = obs_ch_np
                    aw_pad = np.zeros((bucket_b, 1, avail_a), dtype = np.float32)
                    aw_pad[:n, 0] = aw_np
                    aw_pad[n:, 0, 0] = 1.0
                    at_pad = np.full((bucket_b, 1, avail_a, avail_l), self._pad_token, dtype = np.int64)
                    at_pad[:n, 0] = at_np

                    step_dict: dict[str, Any] = {
                        "num_steps": ones_b,
                        "player_ids": torch.from_numpy(pids_pad).to(self._device),
                        "obs_tokens": torch.from_numpy(obs_tok_pad).to(self._device),
                        "obs_channels": torch.from_numpy(obs_ch_pad).to(self._device),
                        "avail_weights": torch.from_numpy(aw_pad).to(self._device),
                    }
                    if self._vocab_spec is not None:
                        ids_np = lookup_action_vocab_ids_np(at_pad[:, 0], self._vocab_spec, self._num_tokens)
                        step_dict["avail_action_ids"] = torch.from_numpy(ids_np).unsqueeze(1).to(self._device)
                    else:
                        step_dict["avail_tokens"] = torch.from_numpy(at_pad).to(self._device)

                    step_td = TensorDict(
                        step_dict,
                        batch_size = [bucket_b],
                        device = self._device,
                    )
                    out = self._compiled_agent(
                        rollout = step_td,
                        use_cache = True,
                        past_key_values = kv,
                    )
                    probs_np = out.avail_probs[:, 0].float().detach().cpu().numpy()[:n]
                    legal_mask = aw_np > 0.0
                    if float(rollout_temp) <= 0.0:
                        masked_p = np.where(legal_mask, probs_np, -1.0)
                        chosen = np.argmax(masked_p, axis = 1).astype(np.int64)
                    else:
                        log_p = np.log(np.clip(probs_np, 1e-9, 1.0))
                        log_w = np.log(np.clip(aw_np, 1e-9, 1.0))
                        scaled = (log_p - log_w) / float(rollout_temp) + log_w
                        scaled = np.where(legal_mask, scaled, -1e30)
                        scaled = scaled - np.max(scaled, axis = 1, keepdims = True)
                        exp_s = np.where(legal_mask, np.exp(scaled), 0.0)
                        denom = np.clip(exp_s.sum(axis = 1, keepdims = True), 1e-12, None)
                        dist = exp_s / denom
                        chosen = np.zeros(n, dtype = np.int64)
                        for i in range(n):
                            if is_term[i] or pids_np[i] < 0:
                                chosen[i] = 0
                            else:
                                chosen[i] = int(row_rngs[i].choice(avail_a, p = dist[i]))
                    chance_mask = pids_np < 0
                    if np.any(chance_mask):
                        chosen[chance_mask] = 0

                chosen_toks = at_np[np.arange(n), chosen]
                env_step = envs.step(self._game.actions_from_np(chosen_toks))
                step_done = np.asarray(env_step.is_terminal, dtype = bool)
                out_rew = np.asarray(env_step.rewards, dtype = np.float64)
                newly_done = np.logical_and(~is_term, step_done)
                if np.any(newly_done):
                    raw_rewards[newly_done] = out_rew[newly_done, root_pids_arr[newly_done]]
                is_term = np.logical_or(is_term, step_done)
                if track_histories:
                    next_h = envs.advance_history_strs(cur_histories)
                    for i in range(n):
                        if step_done[i]:
                            next_h[i] = ""
                    cur_histories = next_h

        return raw_rewards, is_term, cur_histories


class SearchRolloutSession:
    """Prepare/validate one search rollout context and delegate stepping to MARVEL Sampler."""

    def __init__(
        self,
        *,
        game: Any,
        policy_model: Any,
        root_player_id: int,
        rollout_temp: float,
        max_horizon: int,
        win_reward_weight: float = 0.0,
        rollout_horizon: int | None = None,
        critic_model: Any | None = None,
        use_tpu_compiled_rollout: bool | None = None,
    ) -> None:
        self._game = game
        self._policy_model = policy_model
        self._root_player_id = int(root_player_id)
        self._rollout_temp = float(rollout_temp)
        self._max_horizon = int(max_horizon)
        self._win_reward_weight = float(win_reward_weight)
        self._rollout_horizon = None if rollout_horizon is None else int(rollout_horizon)
        self._critic_model = critic_model
        if self._max_horizon <= 0:
            raise RuntimeError(f"max_horizon must be positive, got {self._max_horizon}.")
        if self._rollout_horizon is not None and self._rollout_horizon <= 0:
            raise ValueError(f"rollout_horizon must be positive when set, got {self._rollout_horizon}.")

        pol_dev = getattr(policy_model, "_device", None)
        on_tpu = pol_dev is not None and is_tpu_device(torch.device(pol_dev))
        self._use_tpu_compiled = on_tpu if use_tpu_compiled_rollout is None else bool(use_tpu_compiled_rollout)
        self._tpu_runner: _BatchedTpuRolloutRunner | None = None

    def _get_tpu_runner(self) -> _BatchedTpuRolloutRunner:
        if self._tpu_runner is None:
            agent_model = getattr(self._policy_model, "_agent")
            dev = torch.device(getattr(self._policy_model, "_device"))
            self._tpu_runner = _BatchedTpuRolloutRunner(
                game = self._game,
                agent_model = agent_model,
                device = dev,
                amp_dtype = getattr(self._policy_model, "_amp_dtype", None),
            )
        return self._tpu_runner

    def _shape_rewards(self, raw_rewards: np.ndarray) -> np.ndarray:
        if self._win_reward_weight <= 0.0:
            return raw_rewards
        return shape_doudizhu_player_utility(
            raw_rewards,
            player_id = self._root_player_id,
            win_reward_weight = self._win_reward_weight,
        )

    def _bootstrap_truncated_with_critic(
        self,
        *,
        active_histories: list[str],
        seed: int,
    ) -> np.ndarray:
        """Estimate root-player state value V_pi(s) via CentralCritic for truncated trajectories."""
        from kagami.search.critic_value_estimator import CriticActionValueEstimator

        if self._critic_model is None:
            return np.zeros(len(active_histories), dtype = np.float64)
        dev = torch.device(getattr(self._policy_model, "_device"))
        critic_helper = CriticActionValueEstimator(
            game = self._game,
            belief_model = object(),
            critic_model = self._critic_model,
            device = dev,
            belief_temp = 1.0,
            belief_sample_count = 1,
            use_compile = False,
        )
        # Filter out any non-active/empty histories cleanly
        valid_indices = [i for i, h in enumerate(active_histories) if h]
        vals = np.zeros(len(active_histories), dtype = np.float64)
        if not valid_indices:
            return vals
        valid_h = [active_histories[i] for i in valid_indices]
        infosets = [str(x) for x in self._game.infoset_str_from_history_strs(valid_h)]
        pol_evals = self._policy_model.evaluate_batch(
            infoset_strs = infosets,
            pending_actions = [""] * len(infosets),
        )
        q_last, aw_last, _ = critic_helper.evaluate_histories_last_step_qvalues(
            history_rows = valid_h,
            pending_actions = [""] * len(valid_h),
            seed = int(seed),
        )
        for local_i, orig_i in enumerate(valid_indices):
            legal = np.flatnonzero(aw_last[local_i] > 0.0)
            logits = pol_evals[local_i].logits.detach().float().cpu().numpy()
            if legal.size == logits.size and legal.size > 0:
                probs = np.exp(logits - np.max(logits))
                probs = probs / max(float(probs.sum()), 1e-12)
                q_root = q_last[local_i, legal, self._root_player_id]
                vals[orig_i] = float(np.sum(probs * q_root))
            elif legal.size > 0:
                vals[orig_i] = float(np.mean(q_last[local_i, legal, self._root_player_id]))
        return vals

    def rollout_selected_action_rows(
        self,
        *,
        root_history_strs: Sequence[str],
        pending_action: str,
        action_token_rows: np.ndarray,
        seed: int,
        particle_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Rollout a batch of determinized-root trajectories taking a specified first action."""
        state_histories = [str(item) for item in root_history_strs]
        if not state_histories:
            raise RuntimeError("Update-equivalent rollout requires at least one determinized state.")

        selected_action_rows = np.asarray(action_token_rows, dtype = np.int64)
        if int(selected_action_rows.ndim) != 2:
            raise RuntimeError(
                "action_token_rows must have shape [B, MAX_ACTION_TOKENS] when rolling out pending histories: "
                f"{tuple(selected_action_rows.shape)}."
            )
        if int(selected_action_rows.shape[0]) != len(state_histories):
            raise RuntimeError(
                "action_token_rows batch size must match root_history_strs during pending rollout: "
                f"len(histories)={len(state_histories)} rows={int(selected_action_rows.shape[0])}."
            )
        if not callable(getattr(self._game, "reconstruct_envs", None)):
            raise RuntimeError("Update-equivalent search requires game.reconstruct_envs(...).")

        agent_model = getattr(self._policy_model, "_agent")
        if agent_model is None:
            raise RuntimeError("Env-native rollout requires a bound MARVEL agent model.")
        if getattr(self._policy_model, "_device", None) is None:
            raise RuntimeError("Env-native rollout requires policy_model._device.")

        pending = str(pending_action)
        max_steps = self._max_horizon if self._rollout_horizon is None else min(self._max_horizon, self._rollout_horizon)

        if self._use_tpu_compiled:
            envs_probe, root_step_probe = self._game.reconstruct_envs(
                state_histories,
                pending_actions = [pending] * len(state_histories),
                seed = int(seed),
            )
            del envs_probe
            root_action_indices = self.select_legal_action_indices(
                envs_step = root_step_probe,
                action_token_rows = selected_action_rows,
            )
            runner = self._get_tpu_runner()
            max_chunk = _ROLLOUT_TPU_B_BUCKETS[-1]
            all_vals: list[np.ndarray] = []
            for start in range(0, len(state_histories), max_chunk):
                end = min(start + max_chunk, len(state_histories))
                chunk_pids = None if particle_ids is None else particle_ids[start:end]
                raw_r, is_t, final_h = runner.run_chunk(
                    state_histories = state_histories[start:end],
                    pending = pending,
                    root_action_indices = root_action_indices[start:end],
                    root_player_id = self._root_player_id,
                    rollout_temp = self._rollout_temp,
                    seed = int(seed),
                    max_steps = max_steps,
                    particle_ids = chunk_pids,
                    track_histories = (self._rollout_horizon is not None),
                )
                shaped = self._shape_rewards(raw_r)
                if not bool(np.all(is_t)):
                    if self._rollout_horizon is None:
                        raise RuntimeError("Update-equivalent rollout exceeded MAX_GAME_HORIZON before reaching terminal.")
                    non_term = np.flatnonzero(~is_t)
                    boot = self._bootstrap_truncated_with_critic(
                        active_histories = [final_h[int(i)] for i in non_term],
                        seed = int(seed) + 7919,
                    )
                    shaped[non_term] = boot
                all_vals.append(shaped)
            return np.concatenate(all_vals, axis = 0) if len(all_vals) > 1 else all_vals[0]

        envs, root_step = self._game.reconstruct_envs(
            state_histories,
            pending_actions = [pending] * len(state_histories),
            seed = int(seed),
        )
        root_action_indices = self.select_legal_action_indices(
            envs_step = root_step,
            action_token_rows = selected_action_rows,
        )

        sampler = build_sampler(
            game = self._game,
            policy_model = self._policy_model,
            rollout_temp = float(self._rollout_temp),
            envs = envs,
            envs_step = root_step,
            collect_batch_size = 0,
        )
        prefill_sampler_rollout_buffer_from_history_strs(
            game = self._game,
            sampler = sampler,
            history_strs = state_histories,
            pending_action = pending,
        )
        validate_prefilled_rollout_timeline(
            sampler = sampler,
            next_step = root_step,
            max_horizon = self._max_horizon,
        )
        raw_rewards = self.run_sampler_rollout(
            sampler = sampler,
            agent_model = agent_model,
            forced_first_action_indices = torch.as_tensor(
                root_action_indices, dtype = torch.long,
                device = torch.device(getattr(self._policy_model, "_device")),
            ),
            max_steps = max_steps,
            initial_histories = state_histories if self._rollout_horizon is not None else None,
            seed = int(seed),
        )
        return raw_rewards

    def rollout_multi_root_rows(
        self,
        *,
        root_history_strs: Sequence[str],
        pending_actions: Sequence[str],
        root_player_ids: Sequence[int],
        action_token_rows: np.ndarray,
        seed: int,
        particle_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Cross-game batched rollout across heterogeneous ``(history, pending, root_player_id)`` rows."""
        state_histories = [str(item) for item in root_history_strs]
        pend_list = [str(p) for p in pending_actions]
        pids_arr = np.asarray(root_player_ids, dtype = np.int64)
        selected_action_rows = np.asarray(action_token_rows, dtype = np.int64)
        n = len(state_histories)
        if n == 0:
            return np.zeros((0,), dtype = np.float64)
        max_steps = self._max_horizon if self._rollout_horizon is None else min(self._max_horizon, self._rollout_horizon)

        if self._use_tpu_compiled:
            envs_probe, root_step_probe = self._game.reconstruct_envs(
                state_histories,
                pending_actions = pend_list,
                seed = int(seed),
            )
            del envs_probe
            root_action_indices = self.select_legal_action_indices(
                envs_step = root_step_probe,
                action_token_rows = selected_action_rows,
            )
            runner = self._get_tpu_runner()
            max_chunk = _ROLLOUT_TPU_B_BUCKETS[-1]
            all_vals: list[np.ndarray] = []
            w = float(self._win_reward_weight)
            for start in range(0, n, max_chunk):
                end = min(start + max_chunk, n)
                chunk_pids = None if particle_ids is None else particle_ids[start:end]
                chunk_rpids = pids_arr[start:end]
                raw_r, is_t, final_h = runner.run_chunk(
                    state_histories = state_histories[start:end],
                    pending = pend_list[start:end],
                    root_action_indices = root_action_indices[start:end],
                    root_player_id = chunk_rpids,
                    rollout_temp = self._rollout_temp,
                    seed = int(seed),
                    max_steps = max_steps,
                    particle_ids = chunk_pids,
                    track_histories = (self._rollout_horizon is not None),
                )
                if w <= 0.0:
                    shaped = raw_r
                else:
                    scales = np.where(chunk_rpids == 0, 2.0, 1.0)
                    shaped = (1.0 - w) * raw_r + w * (np.sign(raw_r) * scales)
                if not bool(np.all(is_t)):
                    if self._rollout_horizon is None:
                        raise RuntimeError("Batched rollout exceeded MAX_GAME_HORIZON before reaching terminal.")
                    non_term = np.flatnonzero(~is_t)
                    for loc_i in non_term:
                        old_rpid = self._root_player_id
                        self._root_player_id = int(chunk_rpids[int(loc_i)])
                        try:
                            shaped[int(loc_i)] = self._bootstrap_truncated_with_critic(
                                active_histories = [final_h[int(loc_i)]],
                                seed = int(seed) + 7919,
                            )[0]
                        finally:
                            self._root_player_id = old_rpid
                all_vals.append(shaped)
            return np.concatenate(all_vals, axis = 0) if len(all_vals) > 1 else all_vals[0]

        # CPU/CUDA fallback: group by (pending, root_player_id)
        out = np.zeros((n,), dtype = np.float64)
        groups: dict[tuple[str, int], list[int]] = {}
        for i in range(n):
            groups.setdefault((pend_list[i], int(pids_arr[i])), []).append(i)
        for (p_str, rpid), idxs in groups.items():
            sub_sess = SearchRolloutSession(
                game = self._game,
                policy_model = self._policy_model,
                root_player_id = rpid,
                rollout_temp = self._rollout_temp,
                max_horizon = self._max_horizon,
                win_reward_weight = self._win_reward_weight,
                rollout_horizon = self._rollout_horizon,
                critic_model = self._critic_model,
                use_tpu_compiled_rollout = False,
            )
            sub_r = sub_sess.rollout_selected_action_rows(
                root_history_strs = [state_histories[i] for i in idxs],
                pending_action = p_str,
                action_token_rows = selected_action_rows[idxs],
                seed = int(seed),
            )
            for loc_i, orig_i in enumerate(idxs):
                out[orig_i] = sub_r[loc_i]
        return out

    def select_legal_action_indices(
        self,
        *,
        envs_step: Any,
        action_token_rows: np.ndarray,
    ) -> np.ndarray:
        """Return per-env indices into ``envs_step.available_actions`` matching ``action_token_rows``."""
        legal_tokens = np.asarray(envs_step.available_actions.tokens, dtype = np.int64)
        legal_weights = np.asarray(envs_step.available_actions.weights, dtype = np.float64)
        if int(legal_tokens.ndim) != 3:
            raise RuntimeError(
                "reconstruct_envs returned invalid available_actions.tokens shape for root-action selection: "
                f"{tuple(legal_tokens.shape)}."
            )
        if legal_weights.shape[:2] != legal_tokens.shape[:2]:
            raise RuntimeError(
                "reconstruct_envs returned misaligned legal-action tensors for root-action selection: "
                f"tokens={tuple(legal_tokens.shape)} weights={tuple(legal_weights.shape)}."
            )

        batch_size = int(legal_tokens.shape[0])
        requested = np.asarray(action_token_rows, dtype = np.int64)
        if int(requested.ndim) != 2:
            raise RuntimeError(
                "action_token_rows must have shape [B, MAX_ACTION_TOKENS] for policy-action selection: "
                f"{tuple(requested.shape)}."
            )
        if int(requested.shape[0]) != batch_size or int(requested.shape[1]) != int(legal_tokens.shape[2]):
            raise RuntimeError(
                "action_token_rows shape mismatch for policy-action selection: "
                f"expected={(batch_size, int(legal_tokens.shape[2]))}, got={tuple(requested.shape)}."
            )

        pad_token = int(self._game.PAD_TOKEN)
        indices = np.full((batch_size,), fill_value = -1, dtype = np.int64)
        for row_idx in range(batch_size):
            wanted = tuple(int(tok) for tok in requested[row_idx].tolist() if int(tok) != pad_token)
            if not wanted:
                raise RuntimeError(
                    "Root-action selection requires non-empty token rows: "
                    f"row={row_idx}."
                )
            row_lookup: dict[tuple[int, ...], int] = {}
            for action_idx in range(int(legal_tokens.shape[1])):
                if float(legal_weights[row_idx, action_idx]) <= 0.0:
                    continue
                token_tuple = tuple(int(tok) for tok in legal_tokens[row_idx, action_idx].tolist() if int(tok) != pad_token)
                row_lookup[token_tuple] = int(action_idx)
            action_idx = row_lookup.get(wanted, -1)
            if action_idx < 0:
                raise RuntimeError(
                    "Selected action token row is not legal at reconstructed decision state: "
                    f"row={row_idx} tokens={wanted!r}."
                )
            indices[row_idx] = int(action_idx)
        return indices

    def select_legal_action_token_rows(
        self,
        *,
        envs_step: Any,
        action_token_rows: np.ndarray,
    ) -> np.ndarray:
        legal_tokens = np.asarray(envs_step.available_actions.tokens, dtype = np.int64)
        indices = self.select_legal_action_indices(envs_step = envs_step, action_token_rows = action_token_rows)
        return legal_tokens[np.arange(legal_tokens.shape[0]), indices]

    def prefill_sampler_rollout_buffer(
        self,
        *,
        sampler: Sampler,
        history_strs: Sequence[str],
        pending_action: str,
    ) -> None:
        prefill_sampler_rollout_buffer_from_history_strs(
            game = self._game,
            sampler = sampler,
            history_strs = history_strs,
            pending_action = pending_action,
        )

    def build_sampler(self, *, envs: Any, envs_step: Any) -> Sampler:
        return build_sampler(
            game = self._game,
            policy_model = self._policy_model,
            rollout_temp = float(self._rollout_temp),
            envs = envs,
            envs_step = envs_step,
            collect_batch_size = 0,
        )

    def validate_prefilled_rollout_timeline(self, *, sampler: Sampler, next_step: Any) -> None:
        validate_prefilled_rollout_timeline(
            sampler = sampler,
            next_step = next_step,
            max_horizon = self._max_horizon,
        )

    def run_sampler_rollout(
        self,
        *,
        sampler: Sampler,
        agent_model: Any,
        forced_first_action_indices: torch.Tensor | None = None,
        max_steps: int | None = None,
        initial_histories: list[str] | None = None,
        seed: int = 0,
    ) -> np.ndarray:
        """Run the Sampler to terminal (or ``max_steps``) and return per-env root-player utilities."""
        limit = self._max_horizon if max_steps is None else int(max_steps)
        rewards = np.zeros(int(sampler.parsed_envs_step.batch_size[0]), dtype = np.float64)
        terminal = (
            sampler.parsed_envs_step.outcome["is_terminal"]
            .detach()
            .to(dtype = torch.bool, device = torch.device("cpu"))
            .numpy()
        )
        step_rewards = (
            sampler.parsed_envs_step.outcome["rewards"]
            .detach()
            .to(dtype = torch.float64, device = torch.device("cpu"))
            .numpy()
        )
        rewards[terminal] = step_rewards[terminal, self._root_player_id]
        is_terminal = terminal.copy()
        cur_histories = list(initial_histories) if initial_histories is not None else None
        rollout_loops = 0

        with torch.inference_mode():
            sampler.prepare_agent_cache(agent_model = agent_model)
            while not bool(np.all(is_terminal)):
                rollout_loops += 1
                if rollout_loops > limit:
                    if self._rollout_horizon is not None:
                        break
                    raise RuntimeError("Update-equivalent rollout exceeded MAX_GAME_HORIZON before reaching terminal.")
                first_iteration = rollout_loops == 1
                if first_iteration and forced_first_action_indices is not None:
                    step_done = sampler.rollout_step(
                        agent_model = agent_model,
                        forced_action_indices = forced_first_action_indices,
                    )
                else:
                    step_done = sampler.rollout_step(agent_model = agent_model)
                step_done_np = np.asarray(step_done.detach().to(device = torch.device("cpu")).numpy(), dtype = bool)
                if cur_histories is not None and hasattr(sampler.envs, "advance_history_strs"):
                    next_h = sampler.envs.advance_history_strs(cur_histories)
                    for i, done_i in enumerate(step_done_np):
                        if done_i:
                            next_h[i] = ""
                    cur_histories = next_h
                outcome_rewards = (
                    sampler.parsed_envs_step.outcome["rewards"]
                    .detach()
                    .to(dtype = torch.float64, device = torch.device("cpu"))
                    .numpy()
                )
                newly_done = np.logical_and(np.logical_not(is_terminal), step_done_np)
                rewards[newly_done] = outcome_rewards[newly_done, self._root_player_id]
                is_terminal = np.logical_or(is_terminal, step_done_np)

        shaped = self._shape_rewards(rewards)
        if not bool(np.all(is_terminal)) and self._rollout_horizon is not None and cur_histories is not None:
            non_term = np.flatnonzero(~is_terminal)
            boot = self._bootstrap_truncated_with_critic(
                active_histories = [cur_histories[int(i)] for i in non_term],
                seed = int(seed) + 7919,
            )
            shaped[non_term] = boot
        return shaped


__all__ = ["SearchRolloutSession"]
