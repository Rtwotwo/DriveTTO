"""Predict fixed-horizon trajectories for one paper configuration."""

import argparse
import os
import pickle
import random
from pathlib import Path

from .data import CONFIG, navtest_records, navtest_input, navhard_records, navhard_input

PROFILES = ("navtest_pdms", "navtest_epdms", "navhard_epdms")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--data", type=Path, default=os.environ.get("OPENSCENE_DATA_ROOT"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate assets and instantiate the agent without loading weights",
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, help="Diagnostic subset only")
    subset.add_argument("--token", help="Single scene for debugging")
    parser.add_argument(
        "--shards", type=int, help="Round-robin partitions processed serially on the visible GPU"
    )
    parser.add_argument("--batch-size", type=int, help="Navhard only, default 32")
    parser.add_argument(
        "--policy",
        choices=(
            "maximin_control",
            "baseline",
            "cf_native",
            "dr_native",
            "geometry_one",
            "controls16",
            "feasible_arms",
            "robust_final",
            "full_control3",
        ),
        default="maximin_control",
        help="Navtest PDMS only",
    )
    parser.add_argument(
        "--seed", type=int, choices=(0, 1, 2), help="Navtest PDMS confirmation seed"
    )
    args = parser.parse_args()
    if args.profile != "navtest_pdms" and (
        args.seed is not None or args.policy != "maximin_control"
    ):
        parser.error("--seed and --policy apply to navtest_pdms only")
    if args.profile != "navhard_epdms" and args.batch_size is not None:
        parser.error("Navtest operates on individual scenes")
    if any(n is not None and n < 1 for n in (args.limit, args.shards, args.batch_size)):
        parser.error("Sizes must be positive")
    if args.data is None:
        parser.error("Set OPENSCENE_DATA_ROOT or pass --data")
    if not args.check and not args.output:
        parser.error("--output is required for inference")
    if args.output and args.output.exists() and not args.check:
        parser.error("Output exists. Choose a new filename.")
    return args


def load_agent(profile, seed=None):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(CONFIG / "common/agent" / f"drivetto_{profile}.yaml")
    if profile == "navtest_pdms":
        cfg.endpoint.seed += seed or 0
    agent = instantiate(cfg)
    if profile == "navtest_pdms":
        agent.search_seed = seed or 0
    return agent


def validate_assets(args):
    hard = args.profile == "navhard_epdms"
    files = [
        "DRIVETTO_CHAINFLOW_CKPT",
        "DRIVETTO_BACKBONE",
        "DRIVETTO_DRIVOR_V1" if args.profile == "navtest_pdms" else "DRIVETTO_DRIVOR_V2",
    ]
    missing = [k for k in files if not Path(os.getenv(k, "")).is_file()]
    vlm = "DRIVETTO_VLM" if hard else "DRIVETTO_VLM_CACHE"
    if not os.getenv(vlm) or not Path(os.environ[vlm]).is_dir():
        missing.append(vlm)
    dirs = ["navsim_logs/test", "sensor_blobs/test"]
    if hard:
        dirs.extend(["navhard_two_stage/synthetic_scene_pickles", "navhard_two_stage/sensor_blobs"])
    missing.extend(name for name in dirs if not (args.data / name).is_dir())
    if missing:
        raise SystemExit(
            "Missing assets (" + ", ".join(missing) + "). See docs/DATA_PREPARATION.md."
        )


def predictions(agent, inputs, args):
    if args.profile == "navhard_epdms":
        return [row[0]["fixed_xy"] for row in agent.compute_batch(inputs, cached=None)]
    if args.profile == "navtest_pdms":
        return [agent.predict_all(ai, policies=(args.policy,))[0][args.policy] for ai in inputs]
    return [agent.compute_trajectory(ai).poses for ai in inputs]


def main():
    args = parse_args()
    validate_assets(args)
    agent = load_agent(args.profile, args.seed)
    sensor = agent.get_sensor_config()
    if args.check:
        print(agent.name(), "configuration and asset paths OK. Weights were not loaded.")
        return

    import numpy as np
    import torch
    from tqdm import tqdm
    from navsim.common.dataclasses import Trajectory

    if not torch.cuda.is_available():
        raise SystemExit("DriveTTO inference requires a CUDA device.")
    hard = args.profile == "navhard_epdms"
    records = (navhard_records if hard else navtest_records)(args.data)
    load = navhard_input if hard else navtest_input
    if args.token:
        records = [rec for rec in records if rec["token"] == args.token]
        if not records:
            raise SystemExit("Token not in split")
    if args.limit:
        records = records[: args.limit]
    batch = args.batch_size or (32 if hard else 1)
    partitions = args.shards or 8
    agent.initialize()
    # Replay the process-local RNG state of the eight original workers. The
    # Navhard anchor samples from the global CUDA generator within each batch.
    state = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state(),
    )
    output = {"first": {}, "second": {}}
    with torch.inference_mode(), tqdm(total=len(records), desc=agent.name()) as progress:
        for rank in range(partitions):
            random.setstate(state[0])
            np.random.set_state(state[1])
            torch.set_rng_state(state[2])
            torch.cuda.set_rng_state(state[3])
            shard = records[rank::partitions]
            for start in range(0, len(shard), batch):
                rows = shard[start : start + batch]
                inputs = [load(row, args.data, sensor) for row in rows]
                poses = predictions(agent, inputs, args)
                if len(poses) != len(rows):
                    raise RuntimeError("Incomplete batch")
                for row, plan in zip(rows, poses):
                    plan = np.asarray(plan, dtype=np.float32)
                    if plan.shape != (8, 3) or not np.isfinite(plan).all():
                        raise ValueError("Invalid trajectory for " + row["token"])
                    output[row["stage"]][row["token"]] = Trajectory(poses=plan)
                progress.update(len(rows))
    if sum(map(len, output.values())) != len(records):
        raise RuntimeError("Duplicate prediction token")
    payload = (
        {f"{key}_stage_predictions": [value] for key, value in output.items()}
        if hard
        else {"predictions": [output["first"]]}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        pickle.dump(payload, f, protocol=4)
    print("Saved", len(records), "trajectories to", args.output.name)


if __name__ == "__main__":
    main()
