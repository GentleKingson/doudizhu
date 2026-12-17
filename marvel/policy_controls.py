"""Shared DouDiZhu inference policy controls (P0 + P2).

Provides a single source of truth shared by both batched evaluation
(``marvel.eval.arena``) and single-infoset / search inference
(``kagami.connectors.marvel``, ``scripts.eval_kagami_vs_marvel``):

1. **1-ply One-Move-Win Guard** (hard invariant): when any legal commit action
   directly empties the acting player's hand, non-winning actions are strictly
   masked out before any persona bias or sampling is applied.
2. **Safe AI Persona Bias** (``balanced`` / ``aggressive`` / ``conservative``):
   - Pure policy tiers apply bounded logit deltas to bombs and PASS only on
     actions already within a safe probability ratio of top-1, preventing
     catastrophic blunders.
   - Search tiers map personas directly to ``win_reward_weight`` (0.0 / 0.5 / 0.85).
3. **Bounded-Regret Safe Sampling**: samples only from top-``k`` legal actions
   satisfying ``p >= min_prob_ratio * p_max`` using an explicit ``np.random.Generator``
   for 100% seed reproducibility, with a one-click ``as_deterministic()`` switch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


SUPPORTED_SAMPLING_MODES = frozenset({"greedy", "bounded_regret"})
SUPPORTED_PERSONAS = frozenset({"balanced", "aggressive", "conservative"})

_DEFAULT_PERSONA_BOMB_DELTAS: dict[str, float] = {
    "balanced": 0.0,
    "aggressive": 0.35,
    "conservative": -0.35,
}
_DEFAULT_PERSONA_PASS_DELTAS: dict[str, float] = {
    "balanced": 0.0,
    "aggressive": -0.20,
    "conservative": 0.20,
}
_SEARCH_PERSONA_WIN_WEIGHTS: dict[str, float] = {
    "aggressive": 0.0,
    "balanced": 0.5,
    "conservative": 0.85,
}


def resolve_search_persona_win_weight(persona: str) -> float:
    """Map an AI persona name to Kagami search ``win_reward_weight``."""
    key = str(persona or "balanced").strip().lower()
    if key not in _SEARCH_PERSONA_WIN_WEIGHTS:
        raise ValueError(
            f"Unsupported persona '{persona}'. Expected one of: {sorted(SUPPORTED_PERSONAS)}."
        )
    return float(_SEARCH_PERSONA_WIN_WEIGHTS[key])


@dataclass(frozen = True)
class PolicyControlConfig:
    """Declarative inference-time policy control settings (serializable to manifest)."""

    force_one_move_win: bool = True
    sampling_mode: str = "greedy"
    min_prob_ratio: float = 0.75
    top_k: int = 3
    action_temp: float = 1.0
    persona: str = "balanced"
    persona_bomb_logit_delta: float | None = None
    persona_pass_logit_delta: float | None = None
    persona_max_prob_drop_ratio: float = 0.50
    endgame_greedy_self_cards: int = 0
    no_random_bomb_in_sampling: bool = False
    teammate_finish_pass_bias: float = 0.0
    landlord_min_prob_ratio: float | None = None
    peasant_min_prob_ratio: float | None = None
    landlord_action_temp: float | None = None
    peasant_action_temp: float | None = None

    def __post_init__(self) -> None:
        sm = str(self.sampling_mode).strip().lower()
        if sm not in SUPPORTED_SAMPLING_MODES:
            raise ValueError(
                f"Unsupported sampling_mode '{self.sampling_mode}'. "
                f"Expected one of: {sorted(SUPPORTED_SAMPLING_MODES)}."
            )
        object.__setattr__(self, "sampling_mode", sm)

        p = str(self.persona).strip().lower()
        if p not in SUPPORTED_PERSONAS:
            raise ValueError(
                f"Unsupported persona '{self.persona}'. "
                f"Expected one of: {sorted(SUPPORTED_PERSONAS)}."
            )
        object.__setattr__(self, "persona", p)

        ratio = float(self.min_prob_ratio)
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"min_prob_ratio must be in (0.0, 1.0]; got {ratio}.")
        object.__setattr__(self, "min_prob_ratio", ratio)

        k = int(self.top_k)
        if k <= 0:
            raise ValueError(f"top_k must be >= 1; got {k}.")
        object.__setattr__(self, "top_k", k)

        temp = float(self.action_temp)
        if temp <= 0.0:
            raise ValueError(f"action_temp must be > 0.0; got {temp}.")
        object.__setattr__(self, "action_temp", temp)

        drop_ratio = float(self.persona_max_prob_drop_ratio)
        if not (0.0 < drop_ratio <= 1.0):
            raise ValueError(f"persona_max_prob_drop_ratio must be in (0.0, 1.0]; got {drop_ratio}.")
        object.__setattr__(self, "persona_max_prob_drop_ratio", drop_ratio)

        eg_cards = int(self.endgame_greedy_self_cards)
        if eg_cards < 0:
            raise ValueError(f"endgame_greedy_self_cards must be >= 0; got {eg_cards}.")
        object.__setattr__(self, "endgame_greedy_self_cards", eg_cards)

        object.__setattr__(self, "no_random_bomb_in_sampling", bool(self.no_random_bomb_in_sampling))

        tm_bias = float(self.teammate_finish_pass_bias)
        if tm_bias < 0.0:
            raise ValueError(f"teammate_finish_pass_bias must be >= 0.0; got {tm_bias}.")
        object.__setattr__(self, "teammate_finish_pass_bias", tm_bias)

        for r_attr in ("landlord_min_prob_ratio", "peasant_min_prob_ratio"):
            rv = getattr(self, r_attr)
            if rv is not None:
                rf = float(rv)
                if not (0.0 < rf <= 1.0):
                    raise ValueError(f"{r_attr} must be in (0.0, 1.0]; got {rf}.")
                object.__setattr__(self, r_attr, rf)
        for t_attr in ("landlord_action_temp", "peasant_action_temp"):
            tv = getattr(self, t_attr)
            if tv is not None:
                tf = float(tv)
                if tf <= 0.0:
                    raise ValueError(f"{t_attr} must be > 0.0; got {tf}.")
                object.__setattr__(self, t_attr, tf)

    def effective_bomb_logit_delta(self) -> float:
        if self.persona_bomb_logit_delta is not None:
            return float(self.persona_bomb_logit_delta)
        return float(_DEFAULT_PERSONA_BOMB_DELTAS[self.persona])

    def effective_pass_logit_delta(self) -> float:
        if self.persona_pass_logit_delta is not None:
            return float(self.persona_pass_logit_delta)
        return float(_DEFAULT_PERSONA_PASS_DELTAS[self.persona])

    def as_deterministic(self) -> "PolicyControlConfig":
        """Return a copy forced to deterministic greedy selection (keeping guard & persona)."""
        data = asdict(self)
        data["sampling_mode"] = "greedy"
        return PolicyControlConfig(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "PolicyControlConfig":
        if not raw:
            return cls()
        allowed = {
            "force_one_move_win",
            "sampling_mode",
            "min_prob_ratio",
            "top_k",
            "action_temp",
            "persona",
            "persona_bomb_logit_delta",
            "persona_pass_logit_delta",
            "persona_max_prob_drop_ratio",
            "endgame_greedy_self_cards",
            "no_random_bomb_in_sampling",
            "teammate_finish_pass_bias",
            "landlord_min_prob_ratio",
            "peasant_min_prob_ratio",
            "landlord_action_temp",
            "peasant_action_temp",
        }
        filtered = {k: v for k, v in raw.items() if k in allowed}
        return cls(**filtered)


class DouDiZhuActionAnalyzer:
    """Vectorized DouDiZhu action semantics analyzer (commit cards, bomb, PASS, hand count)."""

    def __init__(self, game: Any) -> None:
        tok = game.token
        ac = tok.ActionClass
        self.c_solo = int(tok.encode_action_class(ac.DISCARD_SOLO))
        self.c_pair = int(tok.encode_action_class(ac.DISCARD_PAIR))
        self.c_trio = int(tok.encode_action_class(ac.DISCARD_TRIO))
        self.c_quad = int(tok.encode_action_class(ac.DISCARD_QUAD))
        self.c_straight = int(tok.encode_action_class(ac.DISCARD_STRAIGHT))
        self.c_sisters = int(tok.encode_action_class(ac.DISCARD_PAIR_SISTERS))
        self.c_trio_chain = int(tok.encode_action_class(ac.DISCARD_TRIO_CHAIN))
        self.c_rocket = int(tok.encode_action_class(ac.DISCARD_ROCKET))
        self.t_pass = int(tok.encode_pass())
        self.t_no_kicker = int(tok.encode_no_kicker())

        num_tokens = int(game.NUM_TOKENS)
        self.num_tokens = num_tokens
        self.seq_from_lut = np.zeros(num_tokens, dtype = np.int32)
        self.seq_to_lut = np.zeros(num_tokens, dtype = np.int32)
        for tid in range(num_tokens):
            try:
                self.seq_from_lut[tid] = int(tok.decode_seq_from(tid))
            except Exception:
                self.seq_from_lut[tid] = 0
            try:
                self.seq_to_lut[tid] = int(tok.decode_seq_to(tid))
            except Exception:
                self.seq_to_lut[tid] = 0

    def commit_cards_played(self, avail_tokens: np.ndarray, avail_is_commit: np.ndarray) -> np.ndarray:
        """Return int32 ``[..., A]`` cards committed by each action (0 for non-commit/PASS)."""
        toks = np.asarray(avail_tokens, dtype = np.int64)
        comm = np.asarray(avail_is_commit) != 0
        c = toks[..., 1]
        t2 = np.clip(toks[..., 2], 0, self.num_tokens - 1)
        t3 = np.clip(toks[..., 3], 0, self.num_tokens - 1)
        run_len = np.maximum(self.seq_to_lut[t3] - self.seq_from_lut[t2] + 1, 0)

        cards = np.zeros(c.shape, dtype = np.int32)
        cards = np.where(c == self.c_solo, 1, cards)
        cards = np.where((c == self.c_pair) | (c == self.c_rocket), 2, cards)
        cards = np.where((c == self.c_trio) & (toks[..., 3] == self.t_no_kicker), 3, cards)
        cards = np.where((c == self.c_quad) & (toks[..., 3] == self.t_no_kicker), 4, cards)
        cards = np.where(c == self.c_straight, run_len, cards)
        cards = np.where(c == self.c_sisters, 2 * run_len, cards)
        cards = np.where(c == self.c_trio_chain, 3 * run_len, cards)
        return np.where(comm, cards, 0).astype(np.int32, copy = False)

    def is_bomb_action(self, avail_tokens: np.ndarray, avail_is_commit: np.ndarray) -> np.ndarray:
        """Return bool ``[..., A]`` for true bombs (rocket or 4-of-a-kind with NoKicker)."""
        toks = np.asarray(avail_tokens, dtype = np.int64)
        comm = np.asarray(avail_is_commit) != 0
        c = toks[..., 1]
        is_rocket = c == self.c_rocket
        is_quad_bomb = (c == self.c_quad) & (toks[..., 3] == self.t_no_kicker)
        return comm & (is_rocket | is_quad_bomb)

    def is_pass_action(self, avail_tokens: np.ndarray) -> np.ndarray:
        """Return bool ``[..., A]`` for PASS actions."""
        toks = np.asarray(avail_tokens, dtype = np.int64)
        return toks[..., 1] == self.t_pass

    @staticmethod
    def _unpack_obs_channels(obs_channels: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs_channels)
        if obs.shape[-1] == 36 and obs.dtype == np.uint8:
            return np.unpackbits(obs, axis = -1, bitorder = "little")
        return obs

    @classmethod
    def self_hand_card_counts(cls, obs_channels: np.ndarray, player_ids: np.ndarray) -> np.ndarray:
        """Return int32 ``[B]`` remaining hand card count for each acting player (0 for chance)."""
        pids = np.asarray(player_ids, dtype = np.int64)
        batch_size = int(pids.shape[0])
        unpacked = cls._unpack_obs_channels(obs_channels)[..., :54]
        num_p = int(unpacked.shape[1])
        safe_pids = np.clip(pids, 0, max(num_p - 1, 0))
        rows = np.arange(batch_size)
        counts = unpacked[rows, safe_pids].sum(axis = -1, dtype = np.int32)
        return np.where(pids >= 0, counts, 0).astype(np.int32, copy = False)

    @classmethod
    def all_players_remaining_cards(cls, obs_channels: np.ndarray, player_ids: np.ndarray) -> np.ndarray:
        """Return int32 ``[B, 3]`` remaining cards for (Landlord, Peasant1, Peasant2) from discard channels."""
        pids = np.asarray(player_ids, dtype = np.int64)
        batch_size = int(pids.shape[0])
        unpacked = cls._unpack_obs_channels(obs_channels)
        if unpacked.shape[-1] < 270:
            return np.full((batch_size, 3), 17, dtype = np.int32)
        num_p = int(unpacked.shape[1])
        safe_pids = np.clip(pids, 0, max(num_p - 1, 0))
        rows = np.arange(batch_size)
        # Acting player's view has full public discard history at channels 108..269 (54 per player).
        act_ch = unpacked[rows, safe_pids]  # [B, C]
        d0 = act_ch[:, 108:162].sum(axis = -1, dtype = np.int32)
        d1 = act_ch[:, 162:216].sum(axis = -1, dtype = np.int32)
        d2 = act_ch[:, 216:270].sum(axis = -1, dtype = np.int32)
        rem = np.stack([20 - d0, 17 - d1, 17 - d2], axis = -1)
        return np.maximum(rem, 0).astype(np.int32, copy = False)

    def one_move_win_mask(
        self,
        avail_tokens: np.ndarray,
        avail_is_commit: np.ndarray,
        avail_weights: np.ndarray,
        obs_channels: np.ndarray,
        player_ids: np.ndarray,
    ) -> np.ndarray:
        """Return bool ``[B, A]`` mask of legal commit actions that immediately empty the hand."""
        legal = np.asarray(avail_weights) > 0
        self_cnt = self.self_hand_card_counts(obs_channels, player_ids)
        cards = self.commit_cards_played(avail_tokens, avail_is_commit)
        return legal & (cards > 0) & (cards == self_cnt[:, None])


def adjust_action_probs_batch(
    *,
    probs: np.ndarray,
    avail_weights: np.ndarray,
    avail_tokens: np.ndarray,
    avail_is_commit: np.ndarray,
    obs_channels: np.ndarray,
    player_ids: np.ndarray,
    analyzer: DouDiZhuActionAnalyzer,
    config: PolicyControlConfig,
) -> np.ndarray:
    """Apply (1) 1-ply one-move-win guard and (2) safe persona bias to action probabilities.

    Returns float64 probabilities of shape ``[B, A]`` normalized over legal actions.
    """
    p_raw = np.asarray(probs, dtype = np.float64)
    weights = np.asarray(avail_weights, dtype = np.float64)
    legal = weights > 0.0

    # Zero illegal slots and re-normalize safely.
    p = np.where(legal, np.maximum(p_raw, 0.0), 0.0)
    row_sums = p.sum(axis = 1, keepdims = True)
    legal_counts = legal.sum(axis = 1, keepdims = True)
    uniform_legal = np.where(legal, 1.0 / np.maximum(legal_counts, 1), 0.0)
    p = np.where(row_sums > 1e-12, p / np.maximum(row_sums, 1e-12), uniform_legal)

    # Step 1: 1-ply One-Move-Win hard guard (highest priority — overrides persona & sampling).
    has_win = np.zeros(p.shape[0], dtype = bool)
    if config.force_one_move_win:
        win_mask = analyzer.one_move_win_mask(
            avail_tokens, avail_is_commit, weights, obs_channels, player_ids
        )
        has_win = win_mask.any(axis = 1)
        if np.any(has_win):
            win_p = np.where(win_mask, p, 0.0)
            win_sums = win_p.sum(axis = 1, keepdims = True)
            win_cnts = win_mask.sum(axis = 1, keepdims = True)
            win_unif = np.where(win_mask, 1.0 / np.maximum(win_cnts, 1), 0.0)
            win_norm = np.where(win_sums > 1e-12, win_p / np.maximum(win_sums, 1e-12), win_unif)
            p = np.where(has_win[:, None], win_norm, p)

    # Step 2: Safe persona bias + optional teammate-finish PASS bias on non-winning rows only.
    bomb_delta = config.effective_bomb_logit_delta()
    pass_delta = config.effective_pass_logit_delta()
    tm_pass_bias = float(config.teammate_finish_pass_bias)
    if bomb_delta != 0.0 or pass_delta != 0.0 or tm_pass_bias > 0.0:
        pids_arr = np.asarray(player_ids, dtype = np.int64)
        apply_rows = (~has_win) & (pids_arr >= 0)
        if np.any(apply_rows):
            is_bomb = analyzer.is_bomb_action(avail_tokens, avail_is_commit)
            is_pass = analyzer.is_pass_action(avail_tokens)
            p_max = np.max(np.where(legal, p, -1.0), axis = 1, keepdims = True)
            safe_band = legal & (p >= (config.persona_max_prob_drop_ratio * np.maximum(p_max, 0.0)))

            delta = np.zeros_like(p)
            if bomb_delta != 0.0:
                delta = np.where(safe_band & is_bomb, delta + bomb_delta, delta)
            if pass_delta != 0.0:
                delta = np.where(safe_band & is_pass, delta + pass_delta, delta)
            if tm_pass_bias > 0.0:
                rem_all = analyzer.all_players_remaining_cards(obs_channels, pids_arr)
                # For peasant 1 (pid==1), teammate is pid==2; for peasant 2 (pid==2), teammate is pid==1.
                tm_rem = np.where(pids_arr == 1, rem_all[:, 2], np.where(pids_arr == 2, rem_all[:, 1], 99))
                tm_near_win = (pids_arr > 0) & (tm_rem > 0) & (tm_rem <= 2)
                if np.any(tm_near_win):
                    delta = np.where(tm_near_win[:, None] & safe_band & is_pass, delta + tm_pass_bias, delta)

            # Apply in log-prob space only on rows where delta is actually non-zero.
            row_changed = apply_rows & np.any(delta != 0.0, axis = 1)
            if np.any(row_changed):
                log_p = np.log(np.clip(p, 1e-12, 1.0)) + delta
                log_p = np.where(legal, log_p, -1e30)
                log_p = log_p - np.max(log_p, axis = 1, keepdims = True)
                exp_p = np.where(legal, np.exp(log_p), 0.0)
                exp_sum = np.maximum(exp_p.sum(axis = 1, keepdims = True), 1e-12)
                p_biased = exp_p / exp_sum
                p = np.where(row_changed[:, None], p_biased, p)

    return p


def select_actions_batch(
    *,
    probs: np.ndarray,
    avail_weights: np.ndarray,
    avail_tokens: np.ndarray,
    avail_is_commit: np.ndarray,
    obs_channels: np.ndarray,
    player_ids: np.ndarray,
    analyzer: DouDiZhuActionAnalyzer,
    config: PolicyControlConfig,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Select integer action indices ``[B]`` with OMW guard, persona bias, and safe sampling."""
    weights = np.asarray(avail_weights, dtype = np.float64)
    legal = weights > 0.0
    adj_probs = adjust_action_probs_batch(
        probs = probs,
        avail_weights = weights,
        avail_tokens = avail_tokens,
        avail_is_commit = avail_is_commit,
        obs_channels = obs_channels,
        player_ids = player_ids,
        analyzer = analyzer,
        config = config,
    )

    masked_probs = np.where(legal, adj_probs, -1.0)
    greedy_idx = np.argmax(masked_probs, axis = 1).astype(np.int64)

    if config.sampling_mode == "greedy":
        return greedy_idx

    # Determine which rows have a 1-ply win override (always deterministic greedy on winning moves!).
    if config.force_one_move_win:
        win_mask = analyzer.one_move_win_mask(
            avail_tokens, avail_is_commit, weights, obs_channels, player_ids
        )
        has_win = win_mask.any(axis = 1)
    else:
        has_win = np.zeros(adj_probs.shape[0], dtype = bool)

    if rng is None:
        rng = np.random.default_rng()

    pids = np.asarray(player_ids, dtype = np.int64)
    chosen = greedy_idx.copy()
    batch_size = int(adj_probs.shape[0])
    temp = float(config.action_temp)
    min_ratio = float(config.min_prob_ratio)
    top_k = int(config.top_k)
    eg_greedy_cards = int(config.endgame_greedy_self_cards)
    self_cnts = (
        analyzer.self_hand_card_counts(obs_channels, pids)
        if eg_greedy_cards > 0
        else None
    )
    is_bomb_all = (
        analyzer.is_bomb_action(avail_tokens, avail_is_commit)
        if config.no_random_bomb_in_sampling
        else None
    )

    for i in range(batch_size):
        if pids[i] < 0 or has_win[i]:
            continue
        if self_cnts is not None and 0 < int(self_cnts[i]) <= eg_greedy_cards:
            continue
        row_legal = np.flatnonzero(legal[i])
        if row_legal.size <= 1:
            continue
        row_p = adj_probs[i, row_legal]
        p_max = float(np.max(row_p))
        if p_max <= 0.0:
            continue

        row_min_ratio = min_ratio
        row_temp = temp
        if int(pids[i]) == 0:
            if config.landlord_min_prob_ratio is not None:
                row_min_ratio = float(config.landlord_min_prob_ratio)
            if config.landlord_action_temp is not None:
                row_temp = float(config.landlord_action_temp)
        else:
            if config.peasant_min_prob_ratio is not None:
                row_min_ratio = float(config.peasant_min_prob_ratio)
            if config.peasant_action_temp is not None:
                row_temp = float(config.peasant_action_temp)

        in_window = row_p >= (row_min_ratio * p_max)
        if is_bomb_all is not None and not bool(is_bomb_all[i, greedy_idx[i]]):
            # Exclude non-greedy bombs from random sampling so low tiers never randomly fire wild bombs.
            in_window = in_window & (~is_bomb_all[i, row_legal])
        cand_pos = np.flatnonzero(in_window)
        if cand_pos.size <= 1:
            continue

        # Keep at most top_k highest-probability candidates inside the safety window.
        if cand_pos.size > top_k:
            order = np.argsort(-row_p[cand_pos], kind = "stable")[:top_k]
            cand_pos = cand_pos[order]

        cand_probs = row_p[cand_pos]
        if row_temp != 1.0:
            log_c = np.log(np.clip(cand_probs, 1e-12, 1.0)) / row_temp
            log_c = log_c - float(np.max(log_c))
            w_c = np.exp(log_c)
        else:
            w_c = cand_probs.copy()
        w_sum = float(w_c.sum())
        if w_sum <= 0.0:
            continue
        dist = w_c / w_sum
        pick = int(rng.choice(cand_pos.size, p = dist))
        chosen[i] = int(row_legal[cand_pos[pick]])

    return chosen


__all__ = [
    "DouDiZhuActionAnalyzer",
    "PolicyControlConfig",
    "SUPPORTED_PERSONAS",
    "SUPPORTED_SAMPLING_MODES",
    "adjust_action_probs_batch",
    "resolve_search_persona_win_weight",
    "select_actions_batch",
]
