"""Run DriveTTO-S with DrivoR's frozen NAV1 proposal bank and scorer."""

import argparse
import os
from pathlib import Path
import pickle


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=os.environ.get("OPENSCENE_DATA_ROOT"))
    parser.add_argument("--output", type=Path, required=True, help="New NAVSIM prediction pickle")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, help="Process only the first N Navtest records")
    subset.add_argument("--token", action="append", help="Navtest token, repeat for several scenes")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.exists():
        parser.error("Output exists. Choose a new filename.")
    if args.data is None or not all(
        (args.data / name).is_dir() for name in ("navsim_logs/test", "sensor_blobs/test")
    ):
        parser.error("Set OPENSCENE_DATA_ROOT or --data to the NAVSIM data directory")
    for key in ("DRIVETTO_DRIVOR_V1", "DRIVETTO_BACKBONE"):
        if not Path(os.environ.get(key, "")).is_file():
            parser.error(f"Set {key} to the corresponding checkpoint file")
    return args


def main():
    args = parse_args()
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from tqdm import tqdm
    from drivetto.data import navtest_input, navtest_records
    from navsim.common.dataclasses import SensorConfig, Trajectory
    from navsim.agents.drivetto_navtest_pdms import scorers
    from navsim.agents.drivetto_s import plan

    if not torch.cuda.is_available():
        raise SystemExit("DrivoR inference requires a CUDA device.")
    config = OmegaConf.load(Path(scorers.__file__).parent / "configs" / "drivor.yaml")
    for backbone in (config.image_backbone, config.lidar_backbone):
        backbone.model_weights = os.environ["DRIVETTO_BACKBONE"]
    names = (
        "cam_f0",
        "cam_l0",
        "cam_l1",
        "cam_l2",
        "cam_r0",
        "cam_r1",
        "cam_r2",
        "cam_b0",
        "lidar_pc",
    )
    sensor = SensorConfig(**{name: list(config[name]) for name in names})
    scorer = scorers.FrozenDrivoR(config, os.environ["DRIVETTO_DRIVOR_V1"])
    records = navtest_records(args.data)
    if args.token:
        requested = set(args.token)
        records = [row for row in records if row["token"] in requested]
        if len(records) != len(requested):
            raise SystemExit("One or more requested tokens are outside Navtest.")
    records = records[: args.limit]
    predictions = {}
    with torch.inference_mode():
        for row in tqdm(records, desc="DriveTTO-S / DrivoR"):
            observation = navtest_input(row, args.data, sensor)
            _, poses, _ = plan(
                token=row["token"],
                planner_name="DrivoR",
                planner=None,
                planner_input=observation,
                scorer=scorer,
                scorer_input=observation,
            )
            poses = np.asarray(poses, dtype=np.float32)
            if poses.shape != (8, 3) or not np.isfinite(poses).all():
                raise ValueError("Invalid DriveTTO-S prediction")
            predictions[row["token"]] = Trajectory(poses=poses)
    if not predictions or len(predictions) != len(records):
        raise RuntimeError("Empty or duplicate Navtest predictions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        pickle.dump({"predictions": [predictions]}, stream, protocol=4)
    print("Saved", len(records), "trajectories to", args.output.name)


if __name__ == "__main__":
    main()
