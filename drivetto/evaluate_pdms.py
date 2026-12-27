"""Score saved Navtest trajectories with the NAVSIM v1 simulator and metric cache."""

import argparse
import csv
from dataclasses import asdict
import math
import os
from pathlib import Path
import pickle
from .data import CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--metric-cache", type=Path, default=os.getenv("DRIVETTO_NAVTEST_V1_CACHE"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-subset", action="store_true", help="Mark partial coverage as diagnostic"
    )
    args = parser.parse_args()
    if args.metric_cache is None or args.output.exists():
        parser.error("Specify a metric cache and a new output filename")
    from hydra.utils import instantiate
    import numpy as np
    from omegaconf import OmegaConf
    from tqdm import tqdm
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.evaluate.pdm_score import pdm_score

    cfg = OmegaConf.load(CONFIG / "pdm_scoring.yaml")
    sim, scorer = instantiate(cfg.simulator), instantiate(cfg.scorer)
    cache = MetricCacheLoader(args.metric_cache)
    expected = set(
        OmegaConf.load(CONFIG / "common/train_test_split/scene_filter/navtest.yaml").tokens
    )
    with args.submission.open("rb") as f:
        outputs = pickle.load(f)["predictions"]
    if len(outputs) != 1 or not outputs[0]:
        raise ValueError("Expected one nonempty set of predictions")
    plans = outputs[0]
    if (
        len(expected) != 12146
        or not set(plans) <= expected
        or (not args.allow_subset and set(plans) != expected)
    ):
        raise ValueError("Invalid Navtest coverage. Use --allow-subset only for diagnostics.")
    scope = "full" if set(plans) == expected else "diagnostic"
    rows = []
    for token in tqdm(sorted(plans)):
        t = plans[token]
        if (
            t.poses.shape != (8, 3)
            or not np.isfinite(t.poses).all()
            or t.trajectory_sampling.interval_length != 0.5
        ):
            raise ValueError("Invalid trajectory for " + token)
        result = pdm_score(cache.get_from_token(token), t, sim.proposal_sampling, sim, scorer)
        metrics = {k: float(v) for k, v in asdict(result).items()}
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError("Invalid score for " + token)
        rows.append(dict(token=token, **metrics))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(scope, len(rows), "scenes, PDMS", 100 * math.fsum(r["score"] for r in rows) / len(rows))


if __name__ == "__main__":
    main()
