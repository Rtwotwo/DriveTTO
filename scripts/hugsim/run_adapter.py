"""Serve one DriveTTO episode over HUGSIM's local observation and plan pipes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "navsim/planning/script/config/common/agent/drivetto_hugsim.yaml"
ASSETS = Path(__file__).with_name("assets.json")
VARIABLES = {
    "chainflow_checkpoint": "DRIVETTO_HUGSIM_CHAINFLOW_CKPT",
    "drivor_checkpoint": "DRIVETTO_HUGSIM_DRIVOR_V1",
    "backbone_checkpoint": "DRIVETTO_BACKBONE",
    "vlm_checkpoint": "DRIVETTO_VLM",
}


def load_manifest():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assets = json.loads(ASSETS.read_text(encoding="utf-8"))
    if set(assets) != set(VARIABLES):
        raise ValueError("The weight manifest does not match the HUGSIM configuration.")
    for key, env in VARIABLES.items():
        if config[key] != "$" + "{oc.env:" + env + "}":
            raise ValueError(f"Expected {key} to use {env}.")
    if config["_target_"] != "navsim.agents.drivetto_hugsim.hugsim_adapter.OnlineDriveTTO":
        raise ValueError("Unexpected HUGSIM model class.")
    if config["seed"] != 0 or config["endpoint"]["seed"] != 2:
        raise ValueError("Model and endpoint seeds differ from the published configuration.")
    return assets


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_assets(assets, allow_alternative_weights=False):
    observed = {}
    missing = [var for var in VARIABLES.values() if not os.environ.get(var)]
    if missing:
        raise ValueError("Set the following paths first: " + ", ".join(missing))
    for key, env in VARIABLES.items():
        path = Path(os.environ[env])
        expected = assets[key]
        files = expected if isinstance(expected, dict) else {"": expected}
        actual = {}
        for name, checksum in files.items():
            file = path / name
            if not file.is_file():
                raise ValueError(f"Missing asset at {env}" + (f"/{name}" if name else ""))
            actual[name] = digest(file)
            if actual[name] != checksum:
                if allow_alternative_weights and key in {
                    "chainflow_checkpoint",
                    "drivor_checkpoint",
                }:
                    print(
                        f"Using alternate planner weights for {env}. Results are not comparable.",
                        file=sys.stderr,
                    )
                else:
                    raise ValueError(f"SHA-256 mismatch for {env}" + (f"/{name}" if name else ""))
        observed[key] = actual if isinstance(expected, dict) else actual[""]
        if observed[key] == expected:
            print(f"Verified {env}", flush=True)
    return observed


def prepare_output(directory):
    if directory.is_symlink():
        raise ValueError("Use a private local episode directory.")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    for item in directory.iterdir():
        if item.name not in {"obs_pipe", "plan_pipe"} or not stat.S_ISFIFO(item.lstat().st_mode):
            raise ValueError("Use a fresh directory containing at most the two simulator FIFOs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check-config-only",
        action="store_true",
        help="Validate the adapter configuration without loading the models.",
    )
    mode.add_argument(
        "--check-assets-only",
        action="store_true",
        help="Verify local model files against the SHA-256 manifest.",
    )
    mode.add_argument(
        "--output", type=Path, help="Fresh private directory for one simulator episode."
    )
    parser.add_argument(
        "--allow-alternative-weights",
        action="store_true",
        help="Allow trusted alternative ChainFlow or DrivoR weights for exploratory runs.",
    )
    args = parser.parse_args()
    if args.check_config_only and args.allow_alternative_weights:
        parser.error("--check-config-only does not load any checkpoints.")
    try:
        assets = load_manifest()
        if args.check_config_only:
            print("HUGSIM configuration and asset manifest are consistent.")
            return
        observed = verify_assets(assets, args.allow_alternative_weights)
        if args.check_assets_only:
            return
        prepare_output(args.output)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    for name in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ.setdefault(name, "1")
    sys.path.insert(0, str(ROOT))
    from navsim.agents.drivetto_hugsim.hugsim_adapter import main as serve

    serve(
        argparse.Namespace(
            output=args.output,
            config=CONFIG,
            asset_hashes=observed,
            matching_assets=observed == assets,
        )
    )


if __name__ == "__main__":
    main()
