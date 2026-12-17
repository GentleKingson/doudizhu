#!/usr/bin/env python3
"""Continuous weight-interpolation calibration for smooth equal-Elo difficulty tiers.

Given two same-architecture checkpoints (A = weaker, B = stronger), searches
alpha in [0, 1] for theta(alpha) = (1 - alpha) * theta_A + alpha * theta_B
against an anchor opponent (e.g. BASE_26411) until the paired duplicate win rate
(or equivalent Elo relative to anchor_elo) hits the requested target within tolerance.

Updating weights in-place on a single compiled MarvelCheckpointPolicy avoids XLA
recompilation on TPU, taking only a few seconds per binary-search probe.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

import nanopokerlib as npl
from marvel.device import import_tpu_if_available, is_tpu_device, resolve_device
from marvel.eval.arena import (
    MarvelCheckpointPolicy,
    evaluate_head_to_head,
    format_head_to_head,
)
from marvel.policy_controls import PolicyControlConfig


def wp_to_elo_delta(wp: float) -> float:
    p = min(max(float(wp), 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(p / (1.0 - p))


def elo_delta_to_wp(delta: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-float(delta) / 400.0))


def _extract_agent_state(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    if "agent_state_dict" in payload and isinstance(payload["agent_state_dict"], dict):
        sd = payload["agent_state_dict"]
    elif "model_state_dict" in payload and isinstance(payload["model_state_dict"], dict):
        sd = payload["model_state_dict"]
    else:
        sd = payload
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if isinstance(v, torch.Tensor):
            nk = k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k
            out[nk] = v.detach().cpu()
    return out


def interpolate_state_dicts(
    sd_a: dict[str, torch.Tensor],
    sd_b: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    if set(sd_a.keys()) != set(sd_b.keys()):
        missing_a = sorted(set(sd_b.keys()) - set(sd_a.keys()))
        missing_b = sorted(set(sd_a.keys()) - set(sd_b.keys()))
        raise ValueError(
            f"State dict key mismatch between ckpt_a and ckpt_b: "
            f"missing_in_a={missing_a[:5]}, missing_in_b={missing_b[:5]}"
        )
    a = float(alpha)
    out: dict[str, torch.Tensor] = {}
    for k in sd_a:
        ta = sd_a[k]
        tb = sd_b[k]
        if ta.shape != tb.shape:
            raise ValueError(f"Shape mismatch for {k}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
        if ta.is_floating_point():
            out[k] = ((1.0 - a) * ta.float() + a * tb.float()).to(dtype = ta.dtype)
        else:
            out[k] = tb.clone() if a >= 0.5 else ta.clone()
    return out


def _load_weights_into_policy(policy: MarvelCheckpointPolicy, sd: dict[str, torch.Tensor]) -> None:
    target = getattr(policy, "_agent", None) or getattr(policy, "agent", None)
    if target is None:
        raise RuntimeError("Could not locate underlying agent module on MarvelCheckpointPolicy.")
    raw = getattr(target, "_orig_mod", target)
    with torch.no_grad():
        raw.load_state_dict(sd, strict = True)
        if hasattr(raw, "refresh_action_vocab_cache"):
            raw.refresh_action_vocab_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description = "Binary-search weight interpolation to hit exact target Elo/WP.")
    parser.add_argument("--ckpt-a", type = Path, required = True, help = "Lower-strength checkpoint (alpha=0).")
    parser.add_argument("--ckpt-b", type = Path, required = True, help = "Higher-strength checkpoint (alpha=1).")
    parser.add_argument("--anchor-checkpoint", type = Path, required = True, help = "Anchor opponent (e.g. ckpt_26411.pt).")
    parser.add_argument("--anchor-elo", type = float, default = 1500.0)
    parser.add_argument("--target-elo", type = float, default = None)
    parser.add_argument("--target-wp", type = float, default = None)
    parser.add_argument("--tol-elo", type = float, default = 3.0)
    parser.add_argument("--alpha-low", type = float, default = 0.0)
    parser.add_argument("--alpha-high", type = float, default = 1.0)
    parser.add_argument("--max-iters", type = int, default = 6)
    parser.add_argument("--probe-deals", type = int, default = 512)
    parser.add_argument("--confirm-deals", type = int, default = 1024)
    parser.add_argument("--batch-size", type = int, default = 256)
    parser.add_argument("--seed", type = int, default = 20265555)
    parser.add_argument("--confirm-seed", type = int, default = 20268888)
    parser.add_argument("--device", type = str, default = "tpu")
    parser.add_argument("--sampling-mode", type = str, default = "greedy")
    parser.add_argument("--action-temp", type = float, default = 1.0)
    parser.add_argument("--min-prob-ratio", type = float, default = 0.25)
    parser.add_argument("--top-k", type = int, default = 3)
    parser.add_argument("--landlord-action-temp", type = float, default = None)
    parser.add_argument("--peasant-action-temp", type = float, default = None)
    parser.add_argument("--landlord-min-prob-ratio", type = float, default = None)
    parser.add_argument("--peasant-min-prob-ratio", type = float, default = None)
    parser.add_argument("--endgame-greedy-self-cards", type = int, default = 0)
    parser.add_argument("--no-random-bomb-in-sampling", action = "store_true", default = False)
    parser.add_argument("--teammate-finish-pass-bias", type = float, default = 0.0)
    parser.add_argument("--output-checkpoint", type = Path, required = True)
    parser.add_argument("--output-json", type = Path, required = True)
    parser.add_argument("--name", type = str, default = "INTERP")
    args = parser.parse_args()

    if args.target_elo is None and args.target_wp is None:
        raise ValueError("Must specify either --target-elo or --target-wp.")
    target_wp = float(args.target_wp) if args.target_wp is not None else elo_delta_to_wp(float(args.target_elo) - float(args.anchor_elo))
    target_elo = float(args.target_elo) if args.target_elo is not None else float(args.anchor_elo) + wp_to_elo_delta(target_wp)

    if str(args.device).lower() != "cpu":
        import_tpu_if_available()
    dev = resolve_device(args.device, allow_fallback = False)
    use_compile = is_tpu_device(dev)

    payload_a = torch.load(args.ckpt_a, map_location = "cpu", weights_only = False)
    payload_b = torch.load(args.ckpt_b, map_location = "cpu", weights_only = False)
    sd_a = _extract_agent_state(payload_a)
    sd_b = _extract_agent_state(payload_b)

    policy_controls = PolicyControlConfig(
        sampling_mode = str(args.sampling_mode),
        action_temp = float(args.action_temp),
        min_prob_ratio = float(args.min_prob_ratio),
        top_k = int(args.top_k),
        landlord_action_temp = args.landlord_action_temp,
        peasant_action_temp = args.peasant_action_temp,
        landlord_min_prob_ratio = args.landlord_min_prob_ratio,
        peasant_min_prob_ratio = args.peasant_min_prob_ratio,
        endgame_greedy_self_cards = int(args.endgame_greedy_self_cards),
        no_random_bomb_in_sampling = bool(args.no_random_bomb_in_sampling),
        teammate_finish_pass_bias = float(args.teammate_finish_pass_bias),
    )

    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        cand_pol = MarvelCheckpointPolicy(
            name = args.name,
            checkpoint = args.ckpt_b,
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = use_compile,
            tpu_matmul_precision = "high",
            policy_controls = policy_controls,
        )
        anchor_pol = MarvelCheckpointPolicy(
            name = "ANCHOR",
            checkpoint = args.anchor_checkpoint,
            device = dev,
            action_temp = 0.0,
            amp_dtype = "none",
            use_compile = use_compile,
            tpu_matmul_precision = "high",
        )

        history: list[dict[str, Any]] = []

        def _eval_alpha(alpha: float, deals: int, seed: int) -> tuple[float, float, Any]:
            sd = interpolate_state_dicts(sd_a, sd_b, alpha)
            _load_weights_into_policy(cand_pol, sd)
            res = evaluate_head_to_head(
                left_policy = cand_pol,
                right_policy = anchor_pol,
                num_deals = deals,
                batch_size = int(args.batch_size),
                seed = seed,
            )
            wp = float(res.role_avg_win_rate.mean)
            elo = float(args.anchor_elo) + wp_to_elo_delta(wp)
            rec = {
                "alpha": float(alpha),
                "deals": int(deals),
                "seed": int(seed),
                "role_avg_wp": wp,
                "ll_wp": float(res.as_landlord_win_rate.mean),
                "pe_wp": float(res.as_peasants_win_rate.mean),
                "elo_est": elo,
                "elo_err": elo - target_elo,
            }
            history.append(rec)
            print(
                f"[Calib {args.name}] alpha={alpha:.4f} deals={deals} "
                f"wp={wp:.4f} (LL={rec['ll_wp']:.4f}, PE={rec['pe_wp']:.4f}) "
                f"elo={elo:.1f} (target={target_elo:.1f}, err={rec['elo_err']:+.1f})",
                flush = True,
            )
            return wp, elo, res

        lo = float(args.alpha_low)
        hi = float(args.alpha_high)
        wp_lo, elo_lo, _ = _eval_alpha(lo, int(args.probe_deals), int(args.seed))
        wp_hi, elo_hi, _ = _eval_alpha(hi, int(args.probe_deals), int(args.seed))

        best_alpha = lo if abs(elo_lo - target_elo) <= abs(elo_hi - target_elo) else hi
        best_err = min(abs(elo_lo - target_elo), abs(elo_hi - target_elo))

        if target_elo <= min(elo_lo, elo_hi):
            best_alpha = lo if elo_lo <= elo_hi else hi
        elif target_elo >= max(elo_lo, elo_hi):
            best_alpha = hi if elo_hi >= elo_lo else lo
        else:
            increasing = elo_hi >= elo_lo
            for _ in range(int(args.max_iters)):
                if best_err <= float(args.tol_elo):
                    break
                mid = 0.5 * (lo + hi)
                _, elo_mid, _ = _eval_alpha(mid, int(args.probe_deals), int(args.seed))
                err = abs(elo_mid - target_elo)
                if err < best_err:
                    best_err = err
                    best_alpha = mid
                if (elo_mid < target_elo) == increasing:
                    lo = mid
                else:
                    hi = mid

        # Final confirm on unseen confirm_seed
        final_wp, final_elo, final_res = _eval_alpha(best_alpha, int(args.confirm_deals), int(args.confirm_seed))
        print(format_head_to_head(final_res), flush = True)

        # Save interpolated checkpoint preserving config metadata from ckpt_b
        final_sd = interpolate_state_dicts(sd_a, sd_b, best_alpha)
        save_payload: dict[str, Any] = {}
        if isinstance(payload_b, dict):
            for k in (
                "train_config",
                "config",
                "model_config",
                "game",
                "metadata",
                "policy_control",
                "iteration",
                "total_env_steps",
                "total_game_steps",
            ):
                if k in payload_b:
                    save_payload[k] = payload_b[k]
        save_payload["agent_state_dict"] = final_sd
        save_payload["interpolation"] = {
            "ckpt_a": str(args.ckpt_a),
            "ckpt_b": str(args.ckpt_b),
            "alpha": float(best_alpha),
            "target_elo": float(target_elo),
            "confirm_elo": float(final_elo),
            "confirm_wp": float(final_wp),
            "policy_controls": asdict(policy_controls),
        }
        args.output_checkpoint.parent.mkdir(parents = True, exist_ok = True)
        torch.save(save_payload, args.output_checkpoint)

        args.output_json.parent.mkdir(parents = True, exist_ok = True)
        report = {
            "name": args.name,
            "ckpt_a": str(args.ckpt_a),
            "ckpt_b": str(args.ckpt_b),
            "anchor_checkpoint": str(args.anchor_checkpoint),
            "anchor_elo": float(args.anchor_elo),
            "target_elo": float(target_elo),
            "target_wp": float(target_wp),
            "best_alpha": float(best_alpha),
            "confirm": asdict(final_res),
            "confirm_elo": float(final_elo),
            "policy_controls": asdict(policy_controls),
            "history": history,
        }
        args.output_json.write_text(json.dumps(report, indent = 2), encoding = "utf-8")
        print(f"Saved calibrated checkpoint to {args.output_checkpoint} (alpha={best_alpha:.4f}, elo={final_elo:.1f})", flush = True)
    finally:
        torch.set_float32_matmul_precision(prev_prec)


if __name__ == "__main__":
    main()
