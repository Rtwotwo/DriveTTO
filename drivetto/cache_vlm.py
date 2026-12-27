"""Generate Navtest InternVL features from observed camera frames and ego history."""

import argparse
import gzip
import os
import pickle
from pathlib import Path

from .data import navtest_records, navtest_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="For a small diagnostic cache")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.rank < args.shards or (args.limit is not None and args.limit < 1):
        parser.error("Expected 0 <= rank < shards and a positive limit")
    import numpy as np
    import torch
    from tqdm import tqdm
    from navsim.common.dataclasses import SensorConfig
    from navsim.agents.drivetto_navtest_pdms.models.vlm.online_vlm_encoder import (
        build_vlm_pixel_values,
        OnlineVLMEncoder,
    )

    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    cache = Path(os.environ["DRIVETTO_VLM_CACHE"]).resolve()
    sensor = SensorConfig(
        cam_f0=[3],
        cam_l0=[],
        cam_l1=[],
        cam_l2=[],
        cam_r0=[],
        cam_r1=[],
        cam_r2=[],
        cam_b0=[],
        lidar_pc=[],
    )
    rows = navtest_records(root)[: args.limit][args.rank :: args.shards]
    model = OnlineVLMEncoder(os.environ["DRIVETTO_VLM"], device="cuda:0")
    with torch.inference_mode():
        for row in tqdm(rows):
            path = cache / row["log_name"] / row["token"] / "internvl_feature.gz"
            if cache not in path.resolve().parents:
                raise ValueError("Invalid scene path")
            if path.is_file():
                continue
            ai = navtest_input(row, root, sensor)
            pixels = build_vlm_pixel_values(ai.cameras[-1].cam_f0.image)
            history = torch.tensor(
                np.stack([s.ego_pose for s in ai.ego_statuses]), dtype=torch.float32
            )
            command = torch.tensor(ai.ego_statuses[-1].driving_command, dtype=torch.float32)
            hidden = model.encode(pixels, history, command).cpu()
            if hidden.ndim != 2 or hidden.shape[1] != 1536 or not torch.isfinite(hidden).all():
                raise ValueError("Invalid InternVL features")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with gzip.open(tmp, "wb", compresslevel=3) as f:
                pickle.dump({"last_hidden_state": hidden.numpy()}, f, protocol=4)
            tmp.replace(path)


if __name__ == "__main__":
    main()
