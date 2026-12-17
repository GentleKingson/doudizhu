#!/usr/bin/env python3
"""Export DouDiZhu V3 PyTorch checkpoints to standalone GGUF files (FP32 and Q8_0).

Precomputes and embeds:
  - Agent & Critic: exact static action vocabulary (`action_vocab.scored [V, D]`,
    pre-scaled by `logit_head.weight` / `value_head.weight`, plus O(1) 5-token LUTs).
  - Yomi 2.3: exact Y14 46-entry candidate table (`yomi.cand_vocab_proj [46, H]`,
    pre-scaled by `candidate_logit_head.weight`), dropping training-only RTG head.

Usage:
  .venv/bin/python cpp_inference/tools/export_gguf.py --quant fp32 --out-dir runs/release_7tier_v3/gguf_fp32
  .venv/bin/python cpp_inference/tools/export_gguf.py --quant q8_0 --out-dir runs/release_7tier_v3/gguf_q8_0
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import gguf
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import nanopokerlib as npl
from marvel.model import Agent, CentralCritic
from marvel.model.action_vocab import build_doudizhu_action_vocab
from marvel.runtime.checkpoints import CheckpointManager
from yomi.config import deserialize_train_config as deserialize_yomi_cfg
from yomi.model import BeliefDecoderConcat


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _should_quantize_q8_0(name: str, arr: np.ndarray) -> bool:
    if arr.ndim != 2:
        return False
    # Never quantize embeddings, norms, biases, or precomputed output lookup tables.
    lower = name.lower()
    if any(tok in lower for tok in ("embed", "norm", "bias", "action_vocab", "cand_vocab", "head")):
        return False
    # Q8_0 requires innermost dimension (in_features = shape[-1]) divisible by 32.
    return int(arr.shape[-1]) % 32 == 0


def _add_tensor(writer: gguf.GGUFWriter, name: str, tensor: torch.Tensor | np.ndarray, quant: str) -> tuple[str, int]:
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().contiguous().numpy()
    else:
        arr = np.ascontiguousarray(tensor)
    if arr.dtype in (np.int32, np.int64):
        arr_i32 = arr.astype(np.int32, copy = False)
        writer.add_tensor(name, arr_i32, raw_dtype = gguf.GGMLQuantizationType.I32)
        return "I32", int(arr_i32.nbytes)

    arr_f32 = arr.astype(np.float32, copy = False)
    if quant == "q8_0" and _should_quantize_q8_0(name, arr_f32):
        qdata = gguf.quants.quantize(arr_f32, gguf.GGMLQuantizationType.Q8_0)
        writer.add_tensor(name, qdata, raw_dtype = gguf.GGMLQuantizationType.Q8_0)
        return "Q8_0", int(qdata.nbytes)

    writer.add_tensor(name, arr_f32, raw_dtype = gguf.GGMLQuantizationType.F32)
    return "F32", int(arr_f32.nbytes)


def _write_action_vocab_tables(
    writer: gguf.GGUFWriter,
    scored_vocab: torch.Tensor,
    game: Any,
) -> None:
    spec = build_doudizhu_action_vocab(game, pad_multiple = 1)
    assert spec is not None
    v_valid = int(spec.num_valid)
    writer.add_uint32("ddz.action_vocab.num_valid", v_valid)
    writer.add_uint32("ddz.action_vocab.num_tokens", int(game.NUM_TOKENS))
    writer.add_uint32("ddz.action_vocab.flat_table_len", int(spec.flat_table.numel()))
    writer.add_array("ddz.action_vocab.strides", [int(s) for s in spec.strides])
    # Pack 5 slot LUTs into [5, num_tokens] int32
    luts = torch.stack([t.to(dtype = torch.int32) for t in spec.slot_luts], dim = 0)
    _add_tensor(writer, "action_vocab.slot_luts", luts, "fp32")
    _add_tensor(writer, "action_vocab.flat_table", spec.flat_table.to(dtype = torch.int32), "fp32")
    _add_tensor(writer, "action_vocab.scored", scored_vocab[:v_valid].float(), "fp32")


def export_agent_gguf(
    src_ckpt: Path,
    dst_gguf: Path,
    *,
    quant: str,
    tier_id: str,
    policy_controls: dict[str, Any] | None = None,
) -> dict[str, Any]:
    game = npl.doudizhu
    agent = CheckpointManager.load_model_from_checkpoint(
        src_ckpt,
        model_cls = Agent,
        device = "cpu",
        eval_mode = True,
        freeze_parameters = True,
    )
    agent.eval()

    writer = gguf.GGUFWriter(str(dst_gguf), arch = "ddz_marvel_agent")
    writer.add_string("ddz.model_kind", "agent")
    writer.add_string("ddz.tier_id", tier_id)
    writer.add_string("ddz.quant_mode", quant)
    writer.add_string("ddz.architecture", str(agent.model_cfg.architecture))
    writer.add_uint32("ddz.num_players", int(agent.num_players))
    writer.add_uint32("ddz.num_tokens", int(agent.num_tokens))
    writer.add_uint32("ddz.pad_token_id", int(agent.pad_token_id))
    writer.add_uint32("ddz.num_channels", int(agent.num_channels))
    writer.add_uint32("ddz.max_game_horizon", int(agent.max_game_horizon))
    writer.add_uint32("ddz.max_obs_tokens", int(game.MAX_OBSERVATION_TOKENS))
    writer.add_uint32("ddz.history_dim", int(agent.history_dim))
    writer.add_uint32("ddz.feature_dim", int(agent.feature_dim))
    writer.add_uint32("ddz.decoder_layers", int(agent.decoder_n_layers))
    writer.add_uint32("ddz.decoder_heads", int(agent.decoder_n_heads))
    writer.add_uint32("ddz.state_layers", int(agent.state_layers))
    writer.add_uint32("ddz.attention_window", int(agent.attention_window))
    writer.add_string("ddz.discard_channel_mask_mode", str(agent.discard_channel_mask_mode))
    writer.add_float32("ddz.rms_norm_eps", 1e-6)
    writer.add_float32("ddz.rope_theta", 10000.0)
    writer.add_bool("ddz.use_gated_attention", True)
    if policy_controls is not None:
        writer.add_bool("ddz.ctrl.force_one_move_win", bool(policy_controls.get("force_one_move_win", True)))
        writer.add_string("ddz.ctrl.sampling_mode", str(policy_controls.get("sampling_mode", "greedy")))
        writer.add_float32("ddz.ctrl.min_prob_ratio", float(policy_controls.get("min_prob_ratio", 0.75)))
        writer.add_uint32("ddz.ctrl.top_k", int(policy_controls.get("top_k", 3)))
        writer.add_float32("ddz.ctrl.action_temp", float(policy_controls.get("action_temp", 1.0)))
        writer.add_uint32("ddz.ctrl.endgame_greedy_self_cards", int(policy_controls.get("endgame_greedy_self_cards", 0)))
        writer.add_bool("ddz.ctrl.no_random_bomb_in_sampling", bool(policy_controls.get("no_random_bomb_in_sampling", False)))
        writer.add_float32("ddz.ctrl.teammate_finish_pass_bias", float(policy_controls.get("teammate_finish_pass_bias", 0.0)))
        writer.add_string("ddz.ctrl.persona", str(policy_controls.get("persona", "balanced")))
        writer.add_float32("ddz.ctrl.persona_max_prob_drop_ratio", float(policy_controls.get("persona_max_prob_drop_ratio", 0.5)))
        for opt_k in ("landlord_min_prob_ratio", "peasant_min_prob_ratio", "landlord_action_temp", "peasant_action_temp"):
            val = policy_controls.get(opt_k)
            if val is not None:
                writer.add_float32(f"ddz.ctrl.{opt_k}", float(val))

    # Precompute action_vocab.scored = action_mlp(sum(embed(vocab_tokens))) * logit_head.weight
    spec = build_doudizhu_action_vocab(game, pad_multiple = 1)
    assert spec is not None
    with torch.inference_mode():
        act_emb = agent.action_tokens_embed(spec.vocab_tokens.to(dtype = torch.long)).sum(dim = -2)
        act_feats = agent.action_mlp(act_emb)  # [V, D]
        w_head = agent.logit_head.weight.squeeze(0).float()  # [D]
        scored_vocab = act_feats.float() * w_head.unsqueeze(0)  # [V, D]

    _write_action_vocab_tables(writer, scored_vocab, game)

    # Save runtime tensors (skipping action_tokens_embed / action_mlp since precomputed in action_vocab.scored)
    sd = agent.state_dict()
    q_counts: dict[str, int] = {}
    for k, v in sd.items():
        if k.startswith("action_tokens_embed.") or k.startswith("action_mlp."):
            continue
        if k == "logit_head.weight":
            # Already fused into action_vocab.scored! Still store bias cleanly.
            continue
        dt, _ = _add_tensor(writer, k, v, quant)
        q_counts[dt] = q_counts.get(dt, 0) + 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    return {
        "filename": dst_gguf.name,
        "size_bytes": dst_gguf.stat().st_size,
        "sha256": _sha256_file(dst_gguf),
        "quant_counts": q_counts,
    }


def export_critic_gguf(src_ckpt: Path, dst_gguf: Path, *, quant: str) -> dict[str, Any]:
    game = npl.doudizhu
    critic = CheckpointManager.load_model_from_checkpoint(
        src_ckpt,
        model_cls = CentralCritic,
        device = "cpu",
        model_kwargs = {"output_mode": "qvalue"},
        eval_mode = True,
        freeze_parameters = True,
    )
    critic.eval()

    writer = gguf.GGUFWriter(str(dst_gguf), arch = "ddz_marvel_critic")
    writer.add_string("ddz.model_kind", "critic")
    writer.add_string("ddz.quant_mode", quant)
    writer.add_string("ddz.architecture", str(critic.model_cfg.architecture))
    writer.add_uint32("ddz.num_players", int(critic.num_players))
    writer.add_uint32("ddz.num_tokens", int(critic.num_tokens))
    writer.add_uint32("ddz.pad_token_id", int(critic.pad_token_id))
    writer.add_uint32("ddz.num_channels", int(critic.num_channels))
    writer.add_uint32("ddz.max_game_horizon", int(critic.max_game_horizon))
    writer.add_uint32("ddz.max_obs_tokens", int(game.MAX_OBSERVATION_TOKENS))
    writer.add_uint32("ddz.history_dim", int(critic.history_dim))
    writer.add_uint32("ddz.feature_dim", int(critic.feature_dim))
    writer.add_uint32("ddz.decoder_layers", int(critic.decoder_n_layers))
    writer.add_uint32("ddz.decoder_heads", int(critic.decoder_n_heads))
    writer.add_uint32("ddz.state_layers", int(critic.state_layers))
    writer.add_uint32("ddz.fuse_layers", int(critic.model_cfg.fuse_layers))
    writer.add_uint32("ddz.attention_window", int(critic.attention_window))
    writer.add_string("ddz.discard_channel_mask_mode", str(critic.discard_channel_mask_mode))
    writer.add_float32("ddz.rms_norm_eps", 1e-6)
    writer.add_float32("ddz.rope_theta", 10000.0)
    writer.add_bool("ddz.use_gated_attention", True)

    spec = build_doudizhu_action_vocab(game, pad_multiple = 1)
    assert spec is not None
    with torch.inference_mode():
        act_emb = critic.action_tokens_embed(spec.vocab_tokens.to(dtype = torch.long)).sum(dim = -2)
        act_feats = critic.action_mlp(act_emb)
        w_head = critic.value_head.weight.squeeze(0).float()
        scored_vocab = act_feats.float() * w_head.unsqueeze(0)

    _write_action_vocab_tables(writer, scored_vocab, game)

    sd = critic.state_dict()
    q_counts: dict[str, int] = {}
    for k, v in sd.items():
        if k.startswith("action_tokens_embed.") or k.startswith("action_mlp."):
            continue
        if k == "value_head.weight":
            continue
        dt, _ = _add_tensor(writer, k, v, quant)
        q_counts[dt] = q_counts.get(dt, 0) + 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    return {
        "filename": dst_gguf.name,
        "size_bytes": dst_gguf.stat().st_size,
        "sha256": _sha256_file(dst_gguf),
        "quant_counts": q_counts,
    }


def export_yomi_gguf(src_ckpt: Path, dst_gguf: Path, *, quant: str) -> dict[str, Any]:
    game = npl.doudizhu
    raw = torch.load(str(src_ckpt), map_location = "cpu", weights_only = False)
    y_cfg = deserialize_yomi_cfg(raw["train_config"])
    model = BeliefDecoderConcat(game = game, model_cfg = y_cfg.model).eval()
    model.load_state_dict(raw["model_state_dict"], strict = True)

    writer = gguf.GGUFWriter(str(dst_gguf), arch = "ddz_yomi_belief")
    writer.add_string("ddz.model_kind", "yomi")
    writer.add_string("ddz.quant_mode", quant)
    writer.add_string("ddz.architecture", str(y_cfg.model.architecture))
    writer.add_uint32("ddz.num_tokens", int(model.num_tokens))
    writer.add_uint32("ddz.pad_token_id", int(model.pad_token_id))
    writer.add_uint32("ddz.num_channels", int(model.num_channels))
    writer.add_uint32("ddz.max_obs_tokens", int(model.max_obs_tokens))
    writer.add_uint32("ddz.max_belief_rows", int(model.max_belief_rows))
    writer.add_uint32("ddz.max_belief_tokens", int(model.max_belief_tokens))
    writer.add_uint32("ddz.max_belief_candidates", int(model.max_belief_candidates))
    writer.add_uint32("ddz.history_dim", int(y_cfg.model.history_dim))
    writer.add_uint32("ddz.decoder_layers", int(y_cfg.model.decoder_layers))
    writer.add_uint32("ddz.decoder_heads", int(y_cfg.model.decoder_heads))
    writer.add_uint32("ddz.max_game_horizon", int(game.MAX_GAME_HORIZON))
    writer.add_float32("ddz.rms_norm_eps", 1e-6)
    writer.add_float32("ddz.rope_theta", 10000.0)
    writer.add_bool("ddz.use_gated_attention", True)

    # Precompute Y14 exact 46-entry candidate table:
    # row 0 = [0,0,0] (PAD, zeroed); rows 1..45 = (p in {2,3,4}, r in {13..27}, 90).
    assert model._use_doudizhu_cand_vocab
    with torch.inference_mode():
        cand_toks = model._cand_vocab_tokens.to(dtype = torch.long)  # [46, 3]
        cand_emb = model.belief_out_embed(cand_toks).sum(dim = -2)  # [46, H]
        cand_hidden = model.belief_out_mlp(cand_emb) * model._cand_vocab_valid_mask  # [46, H]
        w_head = model.candidate_logit_head.weight.squeeze(0).float()  # [H]
        cand_vocab_proj = cand_hidden.float() * w_head.unsqueeze(0)  # [46, H]

    writer.add_uint32("ddz.yomi.cand_vocab_size", int(cand_vocab_proj.shape[0]))
    _add_tensor(writer, "yomi.cand_vocab_proj", cand_vocab_proj, "fp32")

    sd = model.state_dict()
    q_counts: dict[str, int] = {}
    for k, v in sd.items():
        # Skip precomputed candidate encoder and training-only RTG head
        if k.startswith("belief_out_embed.") or k.startswith("belief_out_mlp."):
            continue
        if k.startswith("reward_to_go") or k == "candidate_logit_head.weight":
            continue
        dt, _ = _add_tensor(writer, k, v, quant)
        q_counts[dt] = q_counts.get(dt, 0) + 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    return {
        "filename": dst_gguf.name,
        "size_bytes": dst_gguf.stat().st_size,
        "sha256": _sha256_file(dst_gguf),
        "quant_counts": q_counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description = "Export DouDiZhu V3 release to standalone GGUF files.")
    parser.add_argument("--v3-export-dir", type = Path, default = _REPO_ROOT / "runs/release_7tier_v3/export")
    parser.add_argument("--out-dir", type = Path, required = True)
    parser.add_argument("--quant", type = str, choices = ("fp32", "q8_0"), default = "q8_0")
    args = parser.parse_args()

    src_dir = args.v3_export_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents = True, exist_ok = True)

    v3_manifest = json.loads((src_dir / "tiers_manifest.json").read_text(encoding = "utf-8"))
    tiers = v3_manifest["tiers"]

    agent_specs = [
        ("novice.pt", "novice.gguf", "L0", tiers["L0"]["inference"]["policy_controls"]),
        ("beginner.pt", "beginner.gguf", "L1", tiers["L1"]["inference"]["policy_controls"]),
        ("casual.pt", "casual.gguf", "L2", tiers["L2"]["inference"]["policy_controls"]),
        ("intermediate.pt", "intermediate.gguf", "L3", tiers["L3"]["inference"]["policy_controls"]),
        ("expert.pt", "expert.gguf", "L4", tiers["L4"]["inference"]["policy_controls"]),
        ("policy_landlord.pt", "policy_landlord.gguf", "L5_LL", tiers["L5"]["inference"]["policy_controls"]),
        ("policy_peasant.pt", "policy_peasant.gguf", "L5_PE", tiers["L5"]["inference"]["policy_controls"]),
    ]

    files_meta: dict[str, Any] = {}
    print(f"[GGUF Export] quant={args.quant} -> {out_dir}", flush = True)
    for src_name, dst_name, tid, pctrl in agent_specs:
        meta = export_agent_gguf(
            src_dir / src_name,
            out_dir / dst_name,
            quant = args.quant,
            tier_id = tid,
            policy_controls = pctrl,
        )
        files_meta[dst_name] = meta
        print(
            f"  -> {dst_name:24s}: {meta['size_bytes'] / (1024 * 1024):6.2f} MiB | "
            f"tensors={meta['quant_counts']} | sha256={meta['sha256'][:12]}...",
            flush = True,
        )

    c_meta = export_critic_gguf(src_dir / "policy.pt", out_dir / "critic.gguf", quant = args.quant)
    files_meta["critic.gguf"] = c_meta
    print(
        f"  -> {'critic.gguf':24s}: {c_meta['size_bytes'] / (1024 * 1024):6.2f} MiB | "
        f"tensors={c_meta['quant_counts']} | sha256={c_meta['sha256'][:12]}...",
        flush = True,
    )

    y_meta = export_yomi_gguf(src_dir / "yomi.pt", out_dir / "yomi.gguf", quant = args.quant)
    files_meta["yomi.gguf"] = y_meta
    print(
        f"  -> {'yomi.gguf':24s}: {y_meta['size_bytes'] / (1024 * 1024):6.2f} MiB | "
        f"tensors={y_meta['quant_counts']} | sha256={y_meta['sha256'][:12]}...",
        flush = True,
    )

    manifest_gguf = {
        "schema_version": "gguf-1.0",
        "quant_mode": args.quant,
        "source_release": v3_manifest.get("release_id", "release_7tier_v3"),
        "personas": {
            k: v for k, v in v3_manifest["personas"].items() if k != "empirical_benchmarks"
        },
        "files": files_meta,
        "tiers": {
            "L0": {"mode": "pure_policy", "model": "novice.gguf", "policy_controls": tiers["L0"]["inference"]["policy_controls"]},
            "L1": {"mode": "pure_policy", "model": "beginner.gguf", "policy_controls": tiers["L1"]["inference"]["policy_controls"]},
            "L2": {"mode": "pure_policy", "model": "casual.gguf", "policy_controls": tiers["L2"]["inference"]["policy_controls"]},
            "L3": {"mode": "pure_policy", "model": "intermediate.gguf", "policy_controls": tiers["L3"]["inference"]["policy_controls"]},
            "L4": {"mode": "pure_policy", "model": "expert.gguf", "policy_controls": tiers["L4"]["inference"]["policy_controls"]},
            "L5": {
                "mode": "pure_policy_dual",
                "model_landlord": "policy_landlord.gguf",
                "model_peasant": "policy_peasant.gguf",
                "policy_controls": tiers["L5"]["inference"]["policy_controls"],
            },
            "L6": {
                "mode": "kagami_hybrid",
                "model_landlord": "policy_landlord.gguf",
                "model_peasant": "policy_peasant.gguf",
                "model_critic": "critic.gguf",
                "model_belief": "yomi.gguf",
                "inference": tiers["L6"]["inference"],
                "policy_controls": tiers["L6"]["inference"]["policy_controls"],
            },
        },
    }
    manifest_path = out_dir / "tiers_manifest_gguf.json"
    manifest_path.write_text(json.dumps(manifest_gguf, indent = 2, ensure_ascii = False) + "\n", encoding = "utf-8")
    print(f"[OK] Wrote {manifest_path}", flush = True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
