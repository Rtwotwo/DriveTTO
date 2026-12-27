"""Compute the Navtest recovery and regression statistics in Table 9.

    python scripts/analysis/recovery.py --native native.csv --seeds full0.csv full1.csv full2.csv

Each CSV contains one token and score per scene (PDMS on [0, 1]). Use the
same native run for all three seeds. Rows may be in any order. A token named
"average" is ignored. R/A/Z are counts per seed averaged over runs. Drops
are counted once per scene after averaging its three scores.
"""

import argparse
import csv
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path


def read_scores(stream):
    rows = csv.DictReader(stream)
    if not {"token", "score"}.issubset(rows.fieldnames or ()):
        raise ValueError("Expected CSV columns token and score")
    scores = {}
    for row in rows:
        token = (row["token"] or "").strip()
        if token.lower() == "average":
            continue
        if not token or token in scores:
            raise ValueError(f"Empty or repeated token at row {rows.line_num}")
        if (row.get("valid") or "").strip().lower() in {"false", "0"}:
            raise ValueError(f"Invalid prediction at row {rows.line_num}")
        try:
            score = Decimal(row["score"] or "")
        except InvalidOperation as exc:
            raise ValueError(f"Invalid PDMS at row {rows.line_num}") from exc
        if not score.is_finite() or not 0 <= score <= 1:
            raise ValueError(f"Expected PDMS in [0, 1] at row {rows.line_num}")
        scores[token] = score
    if not scores:
        raise ValueError("Empty scene set")
    return scores


def summarize(native, seeds):
    if len(seeds) != 3 or any(run.keys() != native.keys() for run in seeds):
        raise ValueError("All three seed files must cover exactly the native tokens")
    zeros = {t for t, score in native.items() if score == 0}
    low = {t for t, score in native.items() if score <= Decimal("0.80")}
    n = len(native)
    per_seed = []
    for i, run in enumerate(seeds):
        failed = {t for t, score in run.items() if score == 0}
        per_seed.append(
            {
                "seed": i,
                "pdms": float(100 * sum(run.values()) / n),
                "R": len(zeros - failed),
                "A": len(failed - zeros),
                "Z": len(failed),
                "native_zeros_reaching_80": sum(run[t] >= Decimal("0.80") for t in zeros),
                "native_zeros_reaching_95": sum(run[t] >= Decimal("0.95") for t in zeros),
            }
        )

    totals = {t: sum(run[t] for run in seeds) for t in native}
    counts = {key: sum(row[key] for row in per_seed) / 3 for key in ("R", "A", "Z")}
    # Compare sums exactly, so a loss of precisely 20 points is excluded.
    losses = [100 * (3 * native[t] - totals[t]) for t in native]
    drops = {str(k): sum(value > 3 * k for value in losses) for k in (1, 5, 20)}
    return {
        "scenes": n,
        "native_pdms": float(100 * sum(native.values()) / n),
        "native_zeros": len(zeros),
        "native_zero_rate_pct": 100 * len(zeros) / n,
        "pdms": float(100 * sum(totals.values()) / (3 * n)),
        **counts,
        "recovery_pct": 100 * counts["R"] / len(zeros) if zeros else None,
        "final_zero_rate_pct": 100 * counts["Z"] / n,
        "low_scenes": len(low),
        "low_native_pdms": float(100 * sum(native[t] for t in low) / len(low)) if low else None,
        "low_pdms": float(100 * sum(totals[t] for t in low) / (3 * len(low))) if low else None,
        "drops_gt_points": drops,
        "drops_gt_20_pct": 100 * drops["20"] / n,
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, nargs=3, required=True, metavar=("S0", "S1", "S2"))
    args = parser.parse_args()
    if len({p.resolve() for p in args.seeds}) != 3:
        parser.error("Supply three separate seed files")
    scores = []
    for path in (args.native, *args.seeds):
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                scores.append(read_scores(stream))
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(f"{path.name} - {exc}")
    try:
        result = summarize(scores[0], scores[1:])
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
