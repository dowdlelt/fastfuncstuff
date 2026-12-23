"""Tables and the verdict by the rules in README.md. argv: folder of .tsv files."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import ARMS, CANDIDATES

folder = Path(sys.argv[1])


def gather(pattern):
    files = sorted(folder.glob(pattern))
    parts = [pd.read_csv(f, sep="\t") for f in files if f.stat().st_size > 1]
    return pd.concat(parts) if parts else None


def ratios(d, column):
    """log(arm / wsinc5) per dataset: runs of one dataset averaged first."""
    w = d.pivot_table(index=["ds", "run"], columns="arm", values=column)
    w = w[(w > 0).all(axis=1)]
    return np.log(w.div(w["wsinc5"], axis=0)).groupby("ds").mean()


def interval(x, rng):
    boot = rng.choice(x, (10000, len(x))).mean(1)
    return np.exp([x.mean(), *np.percentile(boot, [2.5, 97.5])])


speed, blur, sim, real = (gather(p) for p in ("speed*.tsv", "blur*.tsv", "sim_*.tsv", "real_*.tsv"))
slower, sim_ok = {}, {}
if speed is not None:
    t = speed.groupby(["shape", "arm"], sort=False)[["filter_s", "resample_s", "total_s"]].median()
    print("\n## Seconds per volume (median)\n", (t * 1000).round(1).to_string(), "(ms)")
    v = t.total_s.unstack("arm")
    gain = np.exp(np.log(v[["wsinc5"]].to_numpy() / v[list(CANDIDATES)]).mean())
    print("\nspeed-up over wsinc5, same loop:", gain.round(2).to_dict())
    slower = gain.to_dict()
if blur is not None:
    g = blur.groupby("arm", sort=False).variance
    print(
        "\n## White noise\n", pd.DataFrame({"kept": g.mean(), "swing": g.std() / g.mean()}).round(3)
    )
if sim is not None:
    for m in ("rms", "tstd"):
        w = sim.pivot_table(index=["parent", "scanner"], columns="arm", values=m)
        r = np.exp(np.log(w.div(w["wsinc5"], axis=0)).groupby("scanner").mean())
        print(
            f"\n## Simulated motion, {m} relative to wsinc5\n", r[list(ARMS)].round(3).to_string()
        )
        if m == "rms":
            sim_ok = (r < 1).all().to_dict()
if real is not None:
    rng = np.random.default_rng(0)
    print(f"\n## Real runs: {real.run.nunique()} runs, {real.ds.nunique()} datasets")
    verdict = second = pd.DataFrame()
    for level in ("matched", "native"):
        d = real[real.level == level]
        for col in ("locked_mean", "locked_median", "noise"):
            r = ratios(d, col)
            tab = pd.DataFrame({a: interval(r[a].to_numpy(), rng) for a in ARMS}).T
            tab.columns = ["ratio", "low", "high"]
            tab["worse in"] = [f"{int((r[a] > 0).sum())}/{len(r)}" for a in ARMS]
            print(f"\n{level}, {col}, ratio to wsinc5\n", tab.round(4).to_string())
            if (level, col) == ("matched", "locked_median"):
                verdict = tab
            if (level, col) == ("matched", "locked_mean"):
                second = tab
    f = real[real.level == "native"].pivot_table(index="run", columns="arm", values="fwhm_native")
    print("\nnative smoothness / wsinc5:", f.div(f.wsinc5, axis=0).mean().round(3).to_dict())
    print("\n## Verdict")
    seen = verdict.loc["fourier", "low"] > 1
    print("control: Fourier is worse than wsinc5:", bool(seen))
    for a in CANDIDATES[1:]:
        q = verdict.loc[a]
        fast = slower.get(a, np.nan)
        if q.ratio <= 1 and q.high <= 1.01 and sim_ok.get(a) and fast >= 1:
            say = "may replace wsinc5"
        elif fast >= 1.5 and q.high <= 1.02 and second.loc[a, "high"] <= 1.02:
            say = "worth offering"
        else:
            say = "drop"
        print(f"{a:9s} {say:20s} real {q.ratio:.4f} [{q.low:.4f}, {q.high:.4f}]  "
              f"simulated better everywhere: {sim_ok.get(a)}  speed {fast:.2f}x")  # fmt: skip
