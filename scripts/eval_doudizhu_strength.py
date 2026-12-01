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
    evaluate_head_to_head,
    format_head_to_head,
)


def _build_policy(spec: str, *, device: str, action_temp: float, amp_dtype: str) -> ArenaPolicy:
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
    parser.add_argument("--output-json", type = Path, default = None)
    args = parser.parse_args()

    left = _build_policy(args.left, device = args.device, action_temp = args.action_temp, amp_dtype = args.amp_dtype)
    right = _build_policy(args.right, device = args.device, action_temp = args.action_temp, amp_dtype = args.amp_dtype)
    res = evaluate_head_to_head(
        left_policy = left,
        right_policy = right,
        game_name = args.game_name,
        num_deals = args.num_deals,
        batch_size = args.batch_size,
        seed = args.seed,
    )
    print(format_head_to_head(res))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents = True, exist_ok = True)
        args.output_json.write_text(json.dumps(res.to_dict(), indent = 2) + "\n", encoding = "utf-8")
        print(f"Saved evaluation JSON to {args.output_json}")


if __name__ == "__main__":
    main()
