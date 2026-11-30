"""ffs_group -clustsim on MPS gave tables 50% off 3dttest++ (CUDA matches to 3%).
Run on a Mac:  python scripts/check_mps_clustsim.py mps   (each stage against the CPU).
Stages: residual null t-maps, t->z, then the ClustSim table from the same null."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from fastfuncstuff.benchmark.checks.clustsim import SIDED_MAP
from fastfuncstuff.stats.clustsim import (
    attach_clustsim_tables,
    parse_clustsim_1d,
    parse_clustsim_niml,
)
from fastfuncstuff.stats.group_ttest import OlsNull, PermutationFields

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "mps")
rng = np.random.default_rng(0)
shape, n = (48, 56, 48), 16
yy, xx, zz = np.mgrid[:48, :56, :48]
mask = ((yy - 24) ** 2 / 20**2 + (xx - 28) ** 2 / 24**2 + (zz - 24) ** 2 / 20**2) < 1
maps = np.stack([gaussian_filter(rng.standard_normal(shape), 2.5)[mask] for _ in range(n)]).astype(
    np.float32
)
x = np.ones((n, 1))
c = np.ones(1)


def null(d):
    return OlsNull(torch.as_tensor(maps, device=d), x, c, n_iter=2000, seed=0)


nc, nd = null(torch.device("cpu")), null(dev)
tc, td = nc.t_maps(0, 64).cpu(), nd.t_maps(0, 64).cpu()
zc, zd = nc(0, 64).cpu(), nd(0, 64).cpu()
print(f"t   max|diff| {float((tc - td).abs().max()):.3g}  (|t| max {float(tc.abs().max()):.2f})")
print(f"z   max|diff| {float((zc - zd).abs().max()):.3g}")
print(f"z   std cpu {float(zc.std()):.3f}  {dev} {float(zd.std()):.3f}   (null z should be ~1)")

tabs = {}
for d in (torch.device("cpu"), dev):
    with tempfile.TemporaryDirectory() as tmp:
        r = attach_clustsim_tables(
            mask,
            (2.0, 2.0, 2.0),
            None,
            prefix=Path(tmp) / "cs",
            n_iter=2000,
            device=d,
            seed=0,
            verbose=False,
            summary=False,
            simulator=PermutationFields(null(d), mask),
        )

        def rd(k, v):
            t = Path(v).read_text()
            return (
                parse_clustsim_niml(t)
                if str(v).endswith(".niml")
                else parse_clustsim_1d(t, k[0], SIDED_MAP[k[1]])
            )

        tabs[d.type] = {k: rd(k, v) for k, v in r.items()}
for k in tabs["cpu"]:
    a, b = tabs["cpu"][k], tabs[dev.type].get(k)
    try:
        sa, sb = np.asarray(a.sizes, float), np.asarray(b.sizes, float)
        ok = (sa > 0) & np.isfinite(sa) & np.isfinite(sb)
        print(
            f"table {k}: median rel diff {np.median(np.abs(sb[ok] - sa[ok]) / sa[ok]):.3f}  "
            f"p=.001,a=.05: cpu {a.min_size(0.001, 0.05)} {dev.type} {b.min_size(0.001, 0.05)}"
        )
    except Exception as e:
        print("table", k, type(a), e)
