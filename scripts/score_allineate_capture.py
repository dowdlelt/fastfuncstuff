"""Compare complete, paired bench_allineate_capture JSONL runs against known motion."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser


def score(rows, costs, tolerance=3.0):
    """Report signed auto minus best explicit error. Negative means auto won."""
    if not costs or "auto" in costs or len(set(costs)) != len(costs):
        raise ValueError("Supply distinct explicit costs")
    groups = defaultdict(dict)
    settings = set()
    for row in rows:
        settings.add((row["device"], row["n_rot"]))
        key = tuple(row[k] for k in ("input", "case", "contrast", "seed"))
        cost = row["cost"]
        if cost in groups[key]:
            raise ValueError(f"Duplicate {cost} for {key}")
        for field in ("after_mm", "seconds"):
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"Invalid {field} for {key}, {cost}")
        groups[key][cost] = row
    if len(settings) != 1:
        raise ValueError("Expected one device and rotation density per report")
    arms = ["auto", *costs]
    pairs = []
    judge = any("ngf" in row for fits in groups.values() for row in fits.values())
    for key, fits in groups.items():
        if set(fits) != set(arms):
            raise ValueError(f"Unmatched costs for {key}: {set(fits) ^ set(arms)}")
        extra = {}
        if judge:
            if not all(math.isfinite(row.get("ngf", math.nan)) for row in fits.values()):
                raise ValueError(f"Incomplete NGF scores for {key}")
            # Select without access to the known pose. Auto wins exact ties.
            chosen = min(arms, key=lambda arm: fits[arm]["ngf"])
            extra = dict(ngf_choice=chosen, ngf_mm=fits[chosen]["after_mm"])
        best = min(costs, key=lambda c: fits[c]["after_mm"])
        reference = fits[best]["after_mm"]
        auto = fits["auto"]["after_mm"]
        pairs.append(
            dict(
                input=key[0],
                case=key[1],
                contrast=key[2],
                seed=key[3],
                auto_mm=auto,
                best_cost=best,
                best_mm=reference,
                gap_mm=auto - reference,
                **extra,
            )
        )
    summary = {}
    for arm in arms:
        errors = [fits[arm]["after_mm"] for fits in groups.values()]
        summary[arm] = dict(
            median_mm=median(errors),
            p95_mm=float(np.percentile(errors, 95)),
            worst_mm=max(errors),
            misses=sum(e > tolerance for e in errors),
            seconds=sum(fits[arm]["seconds"] for fits in groups.values()),
        )
    device, n_rot = settings.pop()
    return dict(
        device=device,
        n_rot=n_rot,
        tolerance_mm=tolerance,
        summary=summary,
        avoidable_misses=sum(p["best_mm"] <= tolerance < p["auto_mm"] for p in pairs),
        pairs=sorted(pairs, key=lambda p: -p["gap_mm"]),
    )


if __name__ == "__main__":
    parser = FfsArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("-cost", nargs="+", default=["lpa", "lpc", "lpa+ZZ", "lpc+ZZ"])
    args = parser.parse_args()
    with args.results.open() as stream:
        print(json.dumps(score(map(json.loads, stream), args.cost), indent=2))
