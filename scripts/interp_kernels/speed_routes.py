"""Milliseconds a volume through the toolbox's own resampler, filter included.
argv: out.tsv. Run on an idle machine; FFS_NUM_THREADS=1 for one core."""

import sys
import time

import numpy as np
import pandas as pd
import torch

from fastfuncstuff.processing.interp import _KERNELS, _separable_resample_3d
from fastfuncstuff.processing.numba_kernels import prefilter_cpu
from fastfuncstuff.processing.prefiltered_interp import PREFILTERED

rows = []
for shape, reps in (((34, 64, 64), 40), ((70, 128, 128), 20), ((176, 256, 256), 8)):
    vol = torch.randn(shape)
    a = np.deg2rad(2.0)
    kk, jj, ii = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) for n in shape), indexing="ij"
    )
    x = float(np.cos(a)) * ii - float(np.sin(a)) * jj + 1.3
    y, z = float(np.sin(a)) * ii + float(np.cos(a)) * jj - 0.7, kk + 0.4
    for rep in range(reps + 1):  # the first pass compiles
        for name in _KERNELS:  # interleaved, so a slow spell hits every kernel
            t0 = time.perf_counter()
            _separable_resample_3d(vol, x, y, z, name)
            t1 = time.perf_counter()
            if name in PREFILTERED:
                prefilter_cpu(vol.numpy(), name)
            t2 = time.perf_counter()
            if rep:
                rows.append((str(shape), name, 1e3 * (t1 - t0), 1e3 * (t2 - t1)))
d = pd.DataFrame(rows, columns=["shape", "kernel", "total_ms", "of_which_filter_ms"])
d.to_csv(sys.argv[1], sep="\t", index=False)
m = d.groupby(["shape", "kernel"], sort=False).median()
m["times_faster_than_wsinc5"] = m.total_ms.groupby("shape").transform(lambda s: s.iloc[0] / s)
print(m.round(2).to_string())
