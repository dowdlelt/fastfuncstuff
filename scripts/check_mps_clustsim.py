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

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "real" else "mps")
# "real": the bench group unit's size (96x114x96 grid, ~235k mask voxels, 10000 iterations),
# where batched null maps pass 2**24 elements -- the small default stays under it.
REAL = "real" in sys.argv[1:]
rng = np.random.default_rng(0)
shape, n = ((96, 114, 96) if REAL else (48, 56, 48)), 16
rad = (36, 44, 36) if REAL else (20, 24, 20)
NITER, NB = (10000, 256) if REAL else (2000, 64)
yy, xx, zz = np.mgrid[: shape[0], : shape[1], : shape[2]]
mask = sum((g - s / 2) ** 2 / r**2 for g, s, r in zip((yy, xx, zz), shape, rad, strict=True)) < 1
print(f"grid {shape}, {int(mask.sum())} mask voxels, {NITER} iterations")
maps = np.stack([gaussian_filter(rng.standard_normal(shape), 2.5)[mask] for _ in range(n)]).astype(
    np.float32
)
x = np.ones((n, 1))
c = np.ones(1)


def null(d):
    return OlsNull(torch.as_tensor(maps, device=d), x, c, n_iter=NITER, seed=0)


nc, nd = null(torch.device("cpu")), null(dev)
tc, td = nc.t_maps(0, NB).cpu(), nd.t_maps(0, NB).cpu()
zc, zd = nc(0, NB).cpu(), nd(0, NB).cpu()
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
            n_iter=NITER,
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

if REAL:
    # The tables are clustered on the CPU either way; only the null maps come from the
    # device, in batches sized from free memory (up to 4096 maps, ~1e9 elements here).
    from fastfuncstuff.stats.clustsim import _plan_batch

    print(
        f"batch the planner picks on {dev.type}: {_plan_batch(PermutationFields(nd, mask), NITER)}"
    )
    zc_all = nc(0, 4096)
    for nb in (512, 1024, 2048, 4096):
        zd = nd(0, nb).cpu()
        diff = (zc_all[:nb] - zd).abs().amax(1)
        bad = torch.nonzero(diff > 1e-3).flatten()
        first = int(bad[0]) if len(bad) else None
        print(
            f"batch {nb:5d} ({nb * zd.shape[1] / 2**24:5.1f} x 2**24 elements): "
            f"max|diff| {float(diff.max()):.3g}, rows off {len(bad)}, first {first}"
        )
        del zd
