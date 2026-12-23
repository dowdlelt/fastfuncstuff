"""Seconds per volume, filter and resampling apart. argv: out.tsv. Run on an idle machine."""

import sys
import time

import numpy as np
import pandas as pd
import torch
from common import CANDIDATES, grid

from fastfuncstuff.processing import prefiltered_interp as P
from fastfuncstuff.processing.interp import wsinc5_resample_3d

rows = []
for shape, reps in (((34, 64, 64), 25), ((70, 128, 128), 9), ((176, 256, 256), 3)):
    vol = torch.randn(shape)
    a = np.deg2rad(2.0)
    m = np.array([[np.cos(a), -np.sin(a), 0, 1.3], [np.sin(a), np.cos(a), 0, -0.7], [0, 0, 1, 0.4]])
    x, y, z = (torch.as_tensor(c, dtype=torch.float32) for c in m @ grid(shape))
    for rep in range(reps + 1):  # the first pass compiles
        for arm in (*CANDIDATES, "toolbox wsinc5"):
            t0 = time.perf_counter()
            if arm == "toolbox wsinc5":
                wsinc5_resample_3d(vol, x, y, z)
                t1 = t0
            else:
                c = P.prefilter(vol, arm)
                t1 = time.perf_counter()
                P.resample(c, x, y, z, arm)
            t2 = time.perf_counter()
            if rep:
                rows.append((str(shape), arm, t1 - t0, t2 - t1))
d = pd.DataFrame(rows, columns=["shape", "arm", "filter_s", "resample_s"])
d["total_s"] = d.filter_s + d.resample_s
d.to_csv(sys.argv[1], sep="\t", index=False)
print(d.groupby(["shape", "arm"], sort=False).median().to_string())
