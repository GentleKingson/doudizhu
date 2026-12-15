#!/usr/bin/env python3
"""CLI for paired duplicate-deal DouDiZhu playing-strength evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marvel.device import import_tpu_if_available
from marvel.eval.arena import (
    ArenaPolicy,
    GreedyNonPassHeuristicPolicy,
    MarvelCheckpointPolicy,
    UniformLegalPolicy,
    evaluate_asymmetric_table,
    evaluate_head_to_head,
    format_head_to_head,
)
from marvel.policy_controls import PolicyControlConfig, SUPPORTED_PERSONAS, SUPPORTED_SAMPLING_MODES


def _build_policy(
    spec: str,
    *,
    device: str,
    action_temp: float,
    amp_dtype: str,
    policy_controls: PolicyControlConfig | None = None,
) -> ArenaPolicy:
    if spec == "random" or spec == "uniform":
        return UniformLegalPolicy("uniform_random")
    if spec == "heuristic":
        return GreedyNonPassHeuristicPolicy("heuristic_nonpass")
    if spec.startswith("marvel="):
        body = spec[len("marvel=") :]
        name = Path(body).parent.parent.name + "/" + Path(body).stem if Path(body).parent.name == "checkpoints" else Path(body).stem
        return MarvelCheckpointPolicy(
            name = f"marvel({name})",
            checkpoint = body,
            device = device,
            action_temp = action_temp,
            amp_dtype = amp_dtype,
            policy_controls = policy_controls,
        )
    if Path(spec).exists():
        path = Path(spec)
        name = path.parent.parent.name + "/" + path.stem if path.parent.name == "checkpoints" else path.stem
        return MarvelCheckpointPolicy(
            name = f"marvel({name})",
            checkpoint = path,
            device = device,
            action_temp = action_temp,
            amp_dtype = amp_dtype,
            policy_controls = policy_controls,
        )
    raise ValueError(
        f"Unsupported agent spec '{spec}'. Use 'random', 'heuristic', 'marvel=<ckpt.pt>', or a checkpoint path."
    )


def main() -> None:
    import_tpu_if_available()
    parser = argparse.ArgumentParser(description = "Evaluate DouDiZhu agents via paired duplicate deals.")
    parser.add_argument("left", type = str, help = "Left agent spec (checkpoint path, marvel=..., random, heuristic).")
    parser.add_argument("right", type = str, help = "Right agent spec (checkpoint path, marvel=..., random, heuristic).")
    parser.add_argument("--game-name", type = str, default = "doudizhu")
    parser.add_argument("--num-deals", type = int, default = 512, help = "Number of paired deals (2x total games).")
    parser.add_argument("--batch-size", type = int, default = 128)
    parser.add_argument("--seed", type = int, default = 2026)
    parser.add_argument("--device", type = str, default = "auto")
    parser.add_argument("--action-temp", type = float, default = 0.0)
    parser.add_argument("--amp-dtype", type = str, default = "none")
    parser.add_argument("--force-one-move-win", action = "store_true", default = False)
    parser.add_argument("--sampling-mode", type = str, default = "greedy", choices = sorted(SUPPORTED_SAMPLING_MODES))
    parser.add_argument("--min-prob-ratio", type = float, default = 0.75)
    parser.add_argument("--top-k", type = int, default = 3)
    parser.add_argument("--sample-temp", type = float, default = 1.0)
    parser.add_argument("--persona", type = str, default = "balanced", choices = sorted(SUPPORTED_PERSONAS))
    parser.add_argument("--apply-controls-to-right", action = "store_true", default = False)
    parser.add_argument(
        "--asymmetric-peasant2",
        type = str,
        default = None,
        help = "Optional 3rd seat spec: runs asymmetric table (left=Landlord, right=Peasant1, this=Peasant2).",
    )
    parser.add_argument("--output-json", type = Path, default = None)
    args = parser.parse_args()

    use_controls = (
        args.force_one_move_win
        or args.sampling_mode != "greedy"
        or args.persona != "balanced"
    )
    ctrl_cfg = (
        PolicyControlConfig(
            force_one_move_win = args.force_one_move_win,
            sampling_mode = args.sampling_mode,
            min_prob_ratio = args.min_prob_ratio,
            top_k = args.top_k,
            action_temp = args.sample_temp,
            persona = args.persona,
        )
        if use_controls
        else None
    )

    left = _build_policy(
        args.left,
        device = args.device,
        action_temp = args.action_temp,
        amp_dtype = args.amp_dtype,
        policy_controls = ctrl_cfg,
    )
    right = _build_policy(
        args.right,
        device = args.device,
        action_temp = args.action_temp,
        amp_dtype = args.amp_dtype,
        policy_controls = ctrl_cfg if args.apply_controls_to_right else None,
    )

    if args.asymmetric_peasant2 is not None:
        p2 = _build_policy(
            args.asymmetric_peasant2,
            device = args.device,
            action_temp = args.action_temp,
            amp_dtype = args.amp_dtype,
            policy_controls = ctrl_cfg if args.apply_controls_to_right else None,
        )
        asym_res = evaluate_asymmetric_table(
            landlord_policy = left,
            peasant1_policy = right,
            peasant2_policy = p2,
            game_name = args.game_name,
            num_deals = args.num_deals,
            batch_size = args.batch_size,
            seed = args.seed,
        )
        print(json.dumps(asym_res, indent = 2))
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents = True, exist_ok = True)
            args.output_json.write_text(json.dumps(asym_res, indent = 2) + "\n", encoding = "utf-8")
            print(f"Saved asymmetric evaluation JSON to {args.output_json}")
        return

    res = evaluate_head_to_head(
        left_policy = left,
        right_policy = right,
        game_name = args.game_name,
        num_deals = args.num_deals,
        batch_size = args.batch_size,
        seed = args.seed,
    )
    print(format_head_to_head(res))
    if res.telemetry is not None:
        print(
            f"  Telemetry         : OMW={res.telemetry['left_one_move_win_rate']:.4f} "
            f"({res.telemetry['left_omw_nontrivial_hits']}/{res.telemetry['left_omw_nontrivial_opps']}) | "
            f"Bombs={res.telemetry['bomb_game_rate']:.4f} ({res.telemetry['mean_bombs_per_game']:.3f}/g) | "
            f"Pass={res.telemetry['left_pass_rate']:.4f}"
        )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents = True, exist_ok = True)
        args.output_json.write_text(json.dumps(res.to_dict(), indent = 2) + "\n", encoding = "utf-8")
        print(f"Saved evaluation JSON to {args.output_json}")


if __name__ == "__main__":
    main()
