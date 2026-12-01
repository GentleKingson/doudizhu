"""Exact static-shape action-tuple vocabulary for DouDiZhu variants.

In DouDiZhu (full, small, tiny), every legal action emitted by ``nanopokerlib`` is a
5-token sequence drawn from a small finite universe (<= 1,081 tuples for full DouDiZhu).
Because ``action_tokens_embed`` + ``action_mlp`` depends solely on those 5 tokens,
evaluating ``action_mlp`` once over the static vocabulary table ``[V, 5]`` and indexing
(or contracting bilinearly with ``logit_head`` / ``value_head``) produces mathematically
identical outputs and gradients while eliminating dynamic-shape ``.nonzero()`` graph breaks
and cutting action-encoder FLOPs and HBM by orders of magnitude on TPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch


@dataclass(frozen = True)
class ActionVocabSpec:
    """Compact static lookup structure mapping 5-token action tuples to vocabulary IDs."""

    vocab_tokens: torch.Tensor  # [V_padded, 5] int64
    num_valid: int
    slot_luts: tuple[torch.Tensor, ...]  # 5 x [num_tokens] int64
    strides: tuple[int, ...]  # 5 ints
    flat_table: torch.Tensor  # [prod(slot_sizes)] int32 (maps flat key -> vocab_id, or -1 if unknown)


def is_doudizhu_game(game: Any) -> bool:
    """Return True if *game* exposes the DouDiZhu token submodule and action-encoding schema."""
    ident = str(getattr(game, "GAME_IDENTIFIER", "") or "")
    if not ident.lower().startswith("doudizhu"):
        return False
    tok = getattr(game, "token", None)
    required_tok = (
        "encode_player",
        "encode_action_class",
        "encode_rank",
        "encode_seq_from",
        "encode_seq_to",
        "encode_no_kicker",
        "encode_solo_kicker_count",
        "encode_pair_kicker_count",
        "encode_pass",
        "ActionClass",
    )
    return tok is not None and all(hasattr(tok, attr) for attr in required_tok)


def build_doudizhu_action_vocab(game: Any, *, pad_multiple: int = 64) -> ActionVocabSpec | None:
    """Construct the exact universe of 5-token action tuples for a DouDiZhu game module."""
    if not is_doudizhu_game(game):
        return None

    tok = game.token
    ac = tok.ActionClass
    num_players = int(game.NUM_PLAYERS)
    num_ranks = int(game.NUM_RANKS)
    normal_ranks = num_ranks - 2  # excludes black & red jokers
    num_seq_from = int(game.NUM_SEQ_FROM)
    num_seq_to = int(game.NUM_SEQ_TO)
    max_solo_kickers = int(game.MAX_SOLO_KICKERS)
    max_pair_kickers = int(game.MAX_PAIR_KICKERS)
    max_action_tokens = int(game.MAX_ACTION_TOKENS)
    num_tokens = int(game.NUM_TOKENS)
    pad_token = int(game.PAD_TOKEN)

    if max_action_tokens != 5:
        return None

    tuples_set: set[tuple[int, int, int, int, int]] = set()

    def add(seq: list[int]) -> None:
        if len(seq) > 5:
            raise ValueError(f"Action sequence exceeds MAX_ACTION_TOKENS=5: {seq}")
        padded = tuple(seq + [pad_token] * (5 - len(seq)))
        tuples_set.add(padded)  # type: ignore[arg-type]

    # PAD / chance-step dummy action
    add([])

    c_solo = int(tok.encode_action_class(ac.DISCARD_SOLO))
    c_pair = int(tok.encode_action_class(ac.DISCARD_PAIR))
    c_trio = int(tok.encode_action_class(ac.DISCARD_TRIO))
    c_quad = int(tok.encode_action_class(ac.DISCARD_QUAD))
    c_straight = int(tok.encode_action_class(ac.DISCARD_STRAIGHT))
    c_sisters = int(tok.encode_action_class(ac.DISCARD_PAIR_SISTERS))
    c_trio_chain = int(tok.encode_action_class(ac.DISCARD_TRIO_CHAIN))
    c_rocket = int(tok.encode_action_class(ac.DISCARD_ROCKET))
    t_pass = int(tok.encode_pass())
    t_no_kicker = int(tok.encode_no_kicker())

    for p in range(num_players):
        pt = int(tok.encode_player(p))
        add([pt, t_pass])
        add([pt, c_rocket])

        # Singles (all ranks including jokers)
        for r in range(num_ranks):
            add([pt, c_solo, int(tok.encode_rank(r))])

        # Pairs, Triples, Quads (normal ranks, plus safe coverage for all ranks if tiny/variant)
        for r in range(num_ranks):
            rt = int(tok.encode_rank(r))
            add([pt, c_pair, rt])

            # Trio + kicker choice stage
            add([pt, c_trio, rt])
            add([pt, c_trio, rt, t_no_kicker])
            if max_solo_kickers >= 1:
                add([pt, c_trio, rt, int(tok.encode_solo_kicker_count(1))])
            if max_pair_kickers >= 1:
                add([pt, c_trio, rt, int(tok.encode_pair_kicker_count(1))])

            # Quad + kicker choice stage
            add([pt, c_quad, rt])
            add([pt, c_quad, rt, t_no_kicker])
            if max_solo_kickers >= 2:
                add([pt, c_quad, rt, int(tok.encode_solo_kicker_count(2))])
            if max_pair_kickers >= 2:
                add([pt, c_quad, rt, int(tok.encode_pair_kicker_count(2))])

        # Straights, Pair Sisters, Trio Chains
        for start in range(num_seq_from):
            sf = int(tok.encode_seq_from(start))
            add([pt, c_straight, sf])
            add([pt, c_sisters, sf])
            add([pt, c_trio_chain, sf])
            for end in range(start + 1, num_seq_to):
                st = int(tok.encode_seq_to(end))
                run_len = end - start + 1
                if run_len >= 5:
                    add([pt, c_straight, sf, st])
                if run_len >= 3:
                    add([pt, c_sisters, sf, st])
                if 2 <= run_len <= max_solo_kickers:
                    add([pt, c_trio_chain, sf, st])
                    add([pt, c_trio_chain, sf, st, int(tok.encode_solo_kicker_count(run_len))])
                    if run_len <= max_pair_kickers:
                        add([pt, c_trio_chain, sf, st, int(tok.encode_pair_kicker_count(run_len))])

    # Ensure index 0 is always the all-PAD tuple for deterministic padding behavior.
    pad_tuple = (pad_token, pad_token, pad_token, pad_token, pad_token)
    tuples_set.discard(pad_tuple)
    ordered = [pad_tuple] + sorted(tuples_set)
    num_valid = len(ordered)

    # Pad vocabulary size to a TPU-friendly multiple (e.g. 64 or 128) with dummy PAD tuples.
    v_padded = ((num_valid + pad_multiple - 1) // pad_multiple) * pad_multiple
    padded_rows = ordered + [pad_tuple] * (v_padded - num_valid)
    vocab_tokens = torch.tensor(padded_rows, dtype = torch.long)

    # Build compact per-slot LUTs (mapping token_id -> compact slot index, 0 reserved for unknown/OOV).
    slot_luts_list: list[torch.Tensor] = []
    slot_sizes: list[int] = []
    for slot_idx in range(5):
        used_tokens = sorted({row[slot_idx] for row in ordered})
        # Reserve slot value 0 for OOV so any unexpected token maps cleanly to flat key 0 -> -1.
        lut = torch.zeros(num_tokens, dtype = torch.long)
        for compact_idx, token_val in enumerate(used_tokens, start = 1):
            lut[int(token_val)] = compact_idx
        slot_luts_list.append(lut)
        slot_sizes.append(len(used_tokens) + 1)

    strides_list = [1] * 5
    for i in range(3, -1, -1):
        strides_list[i] = strides_list[i + 1] * slot_sizes[i + 1]
    total_table = strides_list[0] * slot_sizes[0]

    flat_table = torch.full((total_table,), -1, dtype = torch.int32)
    for vocab_id, row in enumerate(ordered):
        key = 0
        for slot_idx in range(5):
            compact = int(slot_luts_list[slot_idx][row[slot_idx]].item())
            key += compact * strides_list[slot_idx]
        flat_table[key] = vocab_id

    return ActionVocabSpec(
        vocab_tokens = vocab_tokens,
        num_valid = num_valid,
        slot_luts = tuple(slot_luts_list),
        strides = tuple(strides_list),
        flat_table = flat_table,
    )


def lookup_action_vocab_ids(
    avail_tokens: torch.Tensor,
    *,
    slot_luts: tuple[torch.Tensor, ...],
    strides: tuple[int, ...],
    flat_table: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Map ``[..., 5]`` action tokens to ``[...]`` vocabulary indices in O(1) static ops."""
    clamped = avail_tokens.clamp(min = 0, max = num_tokens - 1)
    key = (
        slot_luts[0][clamped[..., 0]] * strides[0]
        + slot_luts[1][clamped[..., 1]] * strides[1]
        + slot_luts[2][clamped[..., 2]] * strides[2]
        + slot_luts[3][clamped[..., 3]] * strides[3]
        + slot_luts[4][clamped[..., 4]] * strides[4]
    )
    return flat_table[key].to(dtype = torch.long)


@dataclass(frozen = True)
class _NumpyVocabLookup:
    slot_luts: tuple[np.ndarray, ...]
    strides: tuple[int, ...]
    flat_table: np.ndarray
    num_tokens: int


_NUMPY_LOOKUP_CACHE: dict[int, _NumpyVocabLookup] = {}


def lookup_action_vocab_ids_np(
    avail_tokens_np: np.ndarray,
    spec: ActionVocabSpec,
    num_tokens: int,
) -> np.ndarray:
    """Fast CPU NumPy lookup mapping ``[..., 5]`` action tokens -> ``[...]`` int16 vocab IDs (>=0)."""
    cache_key = id(spec)
    np_lut = _NUMPY_LOOKUP_CACHE.get(cache_key)
    if np_lut is None:
        np_lut = _NumpyVocabLookup(
            slot_luts = tuple(t.detach().cpu().numpy().astype(np.int64, copy = True) for t in spec.slot_luts),
            strides = tuple(int(s) for s in spec.strides),
            flat_table = spec.flat_table.detach().cpu().numpy().astype(np.int16, copy = True),
            num_tokens = int(num_tokens),
        )
        _NUMPY_LOOKUP_CACHE[cache_key] = np_lut

    clamped = np.clip(avail_tokens_np, 0, np_lut.num_tokens - 1)
    key = (
        np_lut.slot_luts[0][clamped[..., 0]] * np_lut.strides[0]
        + np_lut.slot_luts[1][clamped[..., 1]] * np_lut.strides[1]
        + np_lut.slot_luts[2][clamped[..., 2]] * np_lut.strides[2]
        + np_lut.slot_luts[3][clamped[..., 3]] * np_lut.strides[3]
        + np_lut.slot_luts[4][clamped[..., 4]] * np_lut.strides[4]
    )
    ids = np_lut.flat_table[key]
    return np.maximum(ids, np.int16(0))


__all__ = [
    "ActionVocabSpec",
    "build_doudizhu_action_vocab",
    "is_doudizhu_game",
    "lookup_action_vocab_ids",
    "lookup_action_vocab_ids_np",
]
