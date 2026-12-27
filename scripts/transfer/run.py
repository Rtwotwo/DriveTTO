"""Run the DriveTTO-S adapter on a stream from an installed NAVSIM environment."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
from navsim.agents.drivetto_s import PLANNERS, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        help="Trusted local module:function returning planner, scorer, observations",
    )
    parser.add_argument("--planner", required=True, choices=PLANNERS)
    parser.add_argument("--split", required=True, choices=("navtest", "navhard"))
    parser.add_argument("--output", required=True, type=Path, help="New .npz file")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("Choose a new .npz file")
    module, sep, func = args.source.partition(":")
    if not sep or not module or not func:
        parser.error("--source must use module:function")
    adapter = getattr(import_module(module), func)
    planner, scorer, observations = adapter(split=args.split, planner_name=args.planner)
    if scorer.split != args.split:
        raise ValueError("Scorer split does not match requested split")
    tokens, native, optimized = [], [], []
    seen = set()
    for token, planner_input, scorer_input in observations:
        if token in seen:
            raise ValueError("Duplicate input token")
        anchor, poses, _ = plan(
            token=token,
            planner_name=args.planner,
            planner=planner,
            planner_input=planner_input,
            scorer=scorer,
            scorer_input=scorer_input,
        )
        seen.add(token)
        tokens.append(token)
        native.append(anchor)
        optimized.append(poses)
    if not tokens:
        raise ValueError("No observations received")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(
            f,
            tokens=np.asarray(tokens, dtype=str),
            native=np.stack(native),
            drivetto_s=np.stack(optimized),
            split=args.split,
            planner=args.planner,
        )
    print(f"Saved {len(tokens)} paired predictions to {args.output}")


if __name__ == "__main__":
    main()
