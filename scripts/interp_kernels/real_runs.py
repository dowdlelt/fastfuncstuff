"""Motion-locked variance left in real runs by each kernel. argv: out.tsv run.nii[.gz] ...

Motion is estimated once per run (ffs_moco's default) and every kernel applies the SAME
matrices, so only the resampling differs. Each result is blurred within the brain to one
common smoothness, that of the smoothest arm (linear aside, which is far smoother). Then,
per voxel in % signal: how much variance do 24 motion regressors explain beyond drift, less
what 24 random regressors would."""

import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from common import ARMS, grid, pull
from numpy.polynomial.legendre import legvander
from scipy import ndimage as ndi

from fastfuncstuff.cli.moco import _build_config, parse_args
from fastfuncstuff.processing.ffs_moco import moco
from fastfuncstuff.stats.blur_to import volume_blur_to_fwhm, volume_fwhm

SKIP, NT, BUDGET = 4, 200, 1.5e8
CPU = torch.device("cpu")


def brain(mean):
    """Bright, connected, filled; then one voxel in, so that no arm is judged on air."""
    m = mean > 0.35 * np.percentile(mean, 98)
    lab, n = ndi.label(ndi.binary_opening(m, iterations=1))
    m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1) if n else m
    return ndi.binary_fill_holes(m)


def residual(q, y):
    return y - (y @ q) @ q.T


def one(path):
    t0 = time.time()
    img = nib.load(path)
    nx, ny, nz, nt = img.shape
    n = int(min(NT, nt - SKIP, max(80, BUDGET / (nx * ny * nz))))
    data = np.asarray(img.dataobj[..., SKIP : SKIP + n], dtype=np.float32).transpose(3, 2, 1, 0)
    data = torch.from_numpy(np.ascontiguousarray(np.nan_to_num(data)))
    vox = [float(v) for v in img.header.get_zooms()[:3]]
    hdr = {"affine": img.affine, "header": img.header, "voxel_sizes": vox}
    cfg = _build_config(
        parse_args(["-input", "x.nii", "-prefix", "y.nii", "-verb", "0"]), CPU, 0, True, 0
    )
    res = moco(data, cfg, header_info=hdr)
    mats = res.matrices_vox.double().numpy()
    mask = brain(data.mean(0).numpy())
    # Every volume must have real data around every judged voxel, whatever the kernel.
    pts = grid(data.shape[1:])
    hi = np.array([nx, ny, nz])[:, None] - 6
    ok = np.ones(pts.shape[1], bool)
    for m in mats:
        p = (m @ pts)[:3]
        ok &= ((p >= 5) & (p <= hi)).all(0)
    mask &= ok.reshape(mask.shape)
    if mask.sum() < 3000:
        mask0 = mask.sum()
        print("SKIPPED", Path(path).name, "judged voxels", mask0, flush=True)
        return []
    keep = np.flatnonzero(mask)
    drift = legvander(np.linspace(-1, 1, n), 3)
    qd = np.linalg.qr(drift)[0]
    p6 = np.asarray(res.params, np.float64)
    d6 = np.diff(p6, axis=0, prepend=p6[:1])
    motion = residual(qd, np.concatenate([p6, d6, p6**2, d6**2], 1).T).T
    motion /= np.linalg.norm(motion, axis=0) + 1e-12
    u, s, _ = np.linalg.svd(motion, full_matrices=False)
    qm = u[:, s > 1e-6 * s[0]]
    # The right way round, the corrected volumes agree with their mean better than raw ones.
    far = int(np.argmax(np.abs(p6 - p6[0]).max(1)))
    base = data[0].reshape(-1).numpy()[keep]

    def miss(m):
        return np.std(pull(data[far], m, "heptic", pts[:, keep]).numpy() - base)

    if miss(mats[far]) >= miss(np.linalg.inv(mats[far])):
        raise RuntimeError("the matrices are not being applied the way ffs_moco does")
    dof = n - qd.shape[1] - qm.shape[1]
    series, rough = {}, {}
    whole = np.prod(mask.shape)

    def spread(y):  # the smoothness helpers want rows for the whole grid
        full = np.zeros((whole, y.shape[1]), np.float32)
        full[keep] = y
        return full

    # One scale per voxel, the same for every arm. An arm's own mean can pass through zero
    # beside a dark edge (negative lobes): round 1 lost its mean to one such run.
    level = None
    for arm in sorted(ARMS, key=lambda a: a != "linear"):
        y = np.stack(
            [
                pull(data[t], mats[t], arm, pts[:, keep], torch.as_tensor(keep)).numpy()
                for t in range(n)
            ],
            1,
        ).astype(np.float32)
        if level is None:
            level = y.mean(1, keepdims=True)
            level = np.maximum(level, 0.05 * level.mean())
        y = residual(qd, 100 * y / level).astype(np.float32)
        series[arm] = y
        rough[arm] = spread(residual(qm, y)[:, :: max(1, n // 60)])
    native = {a: volume_fwhm(rough[a], mask, vox) for a in ARMS}
    target = 1.02 * max(v for a, v in native.items() if a != "linear")
    out = []
    for arm in ARMS:
        blur, kernel, got = volume_blur_to_fwhm(rough[arm], mask, vox, target, CPU, tol=0.002)
        for level, y in (("native", series[arm]), ("matched", series[arm])):
            if level == "matched" and blur is not None:
                y = blur(spread(y))[keep]
            y = residual(qd, y)
            total = (y**2).sum(1)
            locked = ((y @ qm) ** 2).sum(1)
            left = (total - locked) / dof
            excess = (locked - qm.shape[1] * left) / (n - qd.shape[1])
            out.append(dict(
                run=Path(path).name, ds=next(p for p in Path(path).parts if p.startswith("ds")),
                arm=arm, level=level, locked_mean=excess.mean(), locked_median=np.median(excess),
                noise=left.mean(), noise_median=np.median(left), fwhm_native=native[arm],
                fwhm=got if level == "matched" else native[arm], target=target, kernel=kernel,
                vox=np.prod(vox) ** (1 / 3), nt=n, nvox=len(keep),
                fd=float(np.abs(d6).sum(1).mean()), sec=time.time() - t0,
            ))  # fmt: skip
    print(Path(path).name, n, "vols", len(keep), "voxels", round(time.time() - t0), "s", flush=True)
    return out


if __name__ == "__main__":
    rows = []
    for f in sys.argv[2:]:
        try:
            rows += one(f)
        except Exception as e:  # one bad file must not cost the others; it is reported
            print("FAILED", Path(f).name, type(e).__name__, e, flush=True)
        pd.DataFrame(rows).to_csv(sys.argv[1], sep="\t", index=False)
