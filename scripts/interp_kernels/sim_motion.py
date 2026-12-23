"""Error left when the TRUE motion is undone by each kernel. argv: parent.nii.gz out.tsv.

One fine image, moved by scipy's cubic B-spline on a 3x finer grid and then sampled three
ways (voxel average, k-space truncation in-plane, Gaussian). A ranking counts only if all
three agree: a kernel can win one by resembling its sampler. rms is over the brain, in % of
its mean; tstd is the median voxel's standard deviation over volumes, the false signal that
motion leaves in a time series."""

import sys

import numpy as np
import pandas as pd
import torch
from common import ARMS, grid, pull
from scipy import ndimage as ndi

from fastfuncstuff.synth.acquire import acquire
from fastfuncstuff.synth.geometry import Grid, random_rigid
from fastfuncstuff.synth.parents import load_parent
from fastfuncstuff.synth.score import truth_matrix

S, VOX, NV = 3, 2.4, 24
par = load_parent(sys.argv[1])
g = par.grid.resized(np.array([VOX] * 3))
nz, ny, nx = (n - n % 2 for n in g.shape)
g = Grid(g.affine, (nz, ny, nx))
off = np.eye(4)
off[:3, :3] /= S
off[:3, 3] = -(S - 1) / (2 * S)
to_fine = np.linalg.inv(par.grid.affine)
coef = ndi.spline_filter(par.image.numpy().astype(np.float32), order=3, output=np.float32)


def fine(t):
    m = to_fine @ np.linalg.inv(t) @ g.affine @ off  # coarse image of the head moved by t
    r, s = m[:3, :3][::-1, ::-1], m[:3, 3][::-1]
    return ndi.affine_transform(
        coef, r, s, output_shape=(nz * S, ny * S, nx * S), order=3, prefilter=False,
        output=np.float32,
    )  # fmt: skip


def box(a, ax):
    s = list(a.shape)
    s[ax : ax + 1] = [s[ax] // S, S]
    return a.reshape(s).mean(ax + 1)


def kcrop(a, ax, n):
    a = np.roll(a, -(S - 1) // 2, ax)
    f = np.fft.fftshift(np.fft.fft(a, axis=ax), ax)
    sl, c = [slice(None)] * 3, a.shape[ax] // 2
    sl[ax] = slice(c - n // 2, c + n // 2)
    return np.fft.ifft(np.fft.ifftshift(f[tuple(sl)], ax), axis=ax) * (n / a.shape[ax])


SCANNERS = {
    "box": lambda f: box(box(box(f, 0), 1), 2),
    "kspace": lambda f: np.abs(kcrop(kcrop(box(f, 0), 1, ny), 2, nx)),
    "gauss": lambda f: ndi.gaussian_filter(f, S / 2.355)[S // 2 :: S, S // 2 :: S, S // 2 :: S],
}
rng = np.random.default_rng(3)
poses = [np.eye(4)] + [
    random_rigid(rng, rng.uniform(0.05, 1.2), rng.uniform(0.1, 1.5), par.centre) for _ in range(NV)
]
mask = (acquire(par.mask.float(), par.grid, g, device=torch.device("cpu")) > 0.5).numpy()
mask = ndi.binary_erosion(mask, iterations=1)
edge = np.zeros_like(mask)
edge[3:-3, 3:-3, 3:-3] = True
keep = torch.as_tensor(np.flatnonzero(mask & edge))
pts = grid(g.shape)[:, keep.numpy()]
shots = {k: [] for k in SCANNERS}
for t in poses:
    f = fine(t)
    for k, fn in SCANNERS.items():
        shots[k].append(np.ascontiguousarray(fn(f), dtype=np.float32))
# Where a base voxel sits in the moved volume; checked, not assumed.
mats = [truth_matrix(g, g, t) for t in poses]
base = torch.as_tensor(shots["gauss"][0]).reshape(-1)[keep]
last = torch.as_tensor(shots["gauss"][-1])
fwd, bwd = (
    (pull(last, m, "wsinc5", pts) - base).std() for m in (mats[-1], np.linalg.inv(mats[-1]))
)
if bwd < fwd:
    mats = [np.linalg.inv(m) for m in mats]
assert min(fwd, bwd) < 0.5 * max(fwd, bwd), "truth and pull matrices do not line up"
rows = []
for scanner, vols in shots.items():
    base = torch.as_tensor(vols[0]).reshape(-1)[keep]
    level = float(base.mean())
    for arm in ARMS:
        r = torch.stack(
            [
                pull(torch.as_tensor(v), m, arm, pts, keep) - base
                for v, m in zip(vols, mats, strict=True)
            ][1:]
        )
        rows.append((par.name, scanner, arm, 100 * float(r.square().mean().sqrt()) / level,
                     100 * float(r.std(0).median()) / level))  # fmt: skip
d = pd.DataFrame(rows, columns=["parent", "scanner", "arm", "rms", "tstd"])
d.to_csv(sys.argv[2], sep="\t", index=False)
print(d.pivot(index="arm", columns="scanner", values="rms").loc[list(ARMS)].round(3).to_string())
