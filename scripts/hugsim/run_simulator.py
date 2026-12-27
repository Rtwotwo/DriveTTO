"""Run one HUGSIM episode using a ready DriveTTO planner, in the simulator environment."""

import argparse
import json
import os
from pathlib import Path
import random
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hugsim-root", type=Path, required=True, help="Trusted HUGSIM checkout")
    parser.add_argument("--output", type=Path, required=True, help="Planner's episode directory")
    for group in ("scenario", "base", "camera", "kinematic"):
        parser.add_argument(f"--{group}", type=Path, required=True, help=f"HUGSIM {group} YAML")
    args = parser.parse_args()

    root = args.hugsim_root.resolve()
    out = args.output.resolve()
    if not (root / "closed_loop.py").is_file():
        parser.error("Expected closed_loop.py in the HUGSIM checkout.")
    status_file = out / "adapter_status.json"
    if not status_file.is_file() or json.loads(status_file.read_text())["state"] != "ready":
        parser.error("Start the adapter first and wait for its ready state.")
    for name in ("obs_pipe", "plan_pipe"):
        pipe = out / name
        if pipe.is_symlink() or not pipe.is_fifo():
            parser.error(f"Expected a local FIFO named {name}.")
    if (out / "eval.json").exists():
        parser.error("Choose a fresh episode directory.")

    from omegaconf import OmegaConf

    configs = {
        key: OmegaConf.load(getattr(args, key))
        for key in ("scenario", "base", "camera", "kinematic")
    }
    cfg = OmegaConf.create(configs)
    if abs(float(cfg.kinematic.dt) - 0.25) > 1e-8:
        parser.error("The HUGSIM observation interval must be 0.25 s.")

    # HUGSIM resolves scene and map paths from its own working directory.
    os.chdir(root)
    sys.path.insert(0, str(root))
    from closed_loop import create_gym_env
    import numpy as np
    import torch

    random.seed(2)
    np.random.seed(2)
    torch.manual_seed(2)
    torch.cuda.manual_seed_all(2)
    scene = (Path(cfg.base.model_base) / cfg.scenario.scene_name).resolve()
    cfg.update(OmegaConf.load(scene / "cfg.yaml"))
    cfg.model_path = str(scene)
    cfg.base.output_dir = str(out.parent)
    create_gym_env(cfg, str(out))

    if not (out / "eval.json").is_file():
        raise RuntimeError("HUGSIM did not emit eval.json.")
    if json.loads(status_file.read_text())["state"] != "complete":
        raise RuntimeError("Check adapter_status.json and the planner process.")
    print("Episode complete. Results are in eval.json.")


if __name__ == "__main__":
    main()
