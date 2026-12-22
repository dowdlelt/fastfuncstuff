"""A motion series with known poses: one still image acquired along a head's path.

The interpolation trap: a series made with a sampler like the tool's flatters that tool.
So the head is moved once, by a cubic B-spline onto a grid ``FINE`` times finer (no ffs
kernel), and the coarse volume is then read out in one of three independent ways
(``READOUTS``). A ranking of kernels counts only if it holds for all of them: Fourier
estimation beats heptic 4x on ``kspace`` series and barely at all on the other two.

The head is one still image, so the ground truth is a series that never changes: whatever
change is left after correction is false.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage as ndi

from .geometry import Grid, rigid
from .parents import Parent
from .transforms import EpiDistortion, epi_intensity

FINE = 3
# (rotation deg, shift mm) scale of independent random poses
RANDOM_PATHS = {"tiny": (0.05, 0.08), "small": (0.6, 0.8), "large": (4.0, 5.0)}


def _block_mean(a: np.ndarray, ax: int) -> np.ndarray:
    s = list(a.shape)
    s[ax : ax + 1] = [s[ax] // FINE, FINE]
    return a.reshape(s).mean(ax + 1)


def _kspace_crop(a: np.ndarray, ax: int) -> np.ndarray:
    """Keep the centre 1/FINE of the axis's DFT. The roll puts each coarse voxel's centre
    sample first, so all readouts share one voxel-centre convention."""
    n = a.shape[ax] // FINE
    f = np.fft.fftshift(np.fft.fft(np.roll(a, -((FINE - 1) // 2), ax), axis=ax), ax)
    c = a.shape[ax] // 2
    lo = c - n // 2
    f = np.take(f, np.arange(lo, lo + n), axis=ax)
    return np.fft.ifft(np.fft.ifftshift(f, ax), axis=ax) / FINE


def _read_box(f: np.ndarray) -> np.ndarray:
    return _block_mean(_block_mean(_block_mean(f, 0), 1), 2)


def _read_kspace(f: np.ndarray) -> np.ndarray:
    return np.abs(_kspace_crop(_kspace_crop(_block_mean(f, 0), 1), 2))


def _read_gauss(f: np.ndarray) -> np.ndarray:
    h = FINE // 2
    # In-plane always; along k a one-slice stack has no neighbours to blur with, so the
    # slice profile is the box.
    g = ndi.gaussian_filter1d(ndi.gaussian_filter1d(f, FINE / 2.355, 1), FINE / 2.355, 2)
    return _block_mean(g, 0)[:, h::FINE, h::FINE]


READOUTS = {"box": _read_box, "kspace": _read_kspace, "gauss": _read_gauss}


def load_path(spec: str, nvol: int, rng: np.random.Generator) -> np.ndarray:
    """(nvol, 6) roll pitch yaw (deg) dS dL dP (mm), volume 0 at rest.

    ``random:small`` draws independent poses; anything else is a 3dvolreg/ffs_moco -1Dfile,
    from which the ``nvol`` volumes around the largest jerk are taken. Only the path's
    shape is borrowed, so who estimated it does not matter."""
    if spec.startswith("random:"):
        kind = spec.partition(":")[2]
        if kind not in RANDOM_PATHS:
            raise ValueError(f"trace random:{kind}: one of {', '.join(RANDOM_PATHS)}")
        r, s = RANDOM_PATHS[kind]
        q = np.concatenate(
            [rng.standard_normal((nvol, 3)) * r, rng.standard_normal((nvol, 3)) * s], 1
        )
        q[0] = 0
        return q / np.sqrt(3)
    m = np.loadtxt(spec, ndmin=2)
    if m.shape[1] != 6 or len(m) < 2:
        raise ValueError(f"{spec}: want 6 motion columns and at least 2 volumes, got {m.shape}")
    d = np.abs(np.diff(m, axis=0))
    jerk = d[:, 3:].sum(1) + np.radians(d[:, :3]).sum(1) * 50
    a = int(np.clip(int(jerk.argmax()) - nvol // 2, 0, max(0, len(m) - nvol)))
    m = m[a : a + nvol]
    return m - m[0]


def pose(q: np.ndarray, centre: np.ndarray) -> np.ndarray:
    return rigid([q[1], q[0], q[2]], [q[4], q[5], q[3]], centre)


def slice_offsets(nz: int, multiband: int = 2) -> np.ndarray:
    """When each slice is read, in TRs from the middle of its volume: odd-even interleave."""
    n = -(-nz // multiband)
    order = np.r_[np.arange(0, n, 2), np.arange(1, n, 2)]
    t = np.empty(n)
    t[order] = (np.arange(n) + 0.5) / n - 0.5
    return np.tile(t, multiband)[:nz]


@dataclass
class Series:
    data: torch.Tensor  # (nt, nz, ny, nx)
    grid: Grid
    poses: list[np.ndarray]  # world map per volume: the slice-averaged pose
    left_mm: np.ndarray
    """Per volume, how far slices sat from the volume's average pose (mean over slices, at
    the brain's radius): what no rigid correction can undo."""


def _turned(epi: EpiDistortion, m: np.ndarray, q: np.ndarray, turn: float) -> EpiDistortion:
    """The head's field at pose ``m``. The bumps move with the head; ``turn`` also scales
    them by pitch, and the two ears oppositely by roll."""
    roll, pitch = q[0], q[1]
    f = 1 + turn * np.array([pitch, pitch + roll, pitch - roll])[: len(epi.a)]
    return EpiDistortion(m, epi.c, epi.s, epi.a * f, epi.pe)


def acquire_series(
    parent: Parent,
    voxel_mm,
    path: np.ndarray,
    readout: str,
    slicewise: bool,
    epi: EpiDistortion | None = None,
    dropout: float = 0.0,
    turn: float = 0.0,
) -> Series:
    g = parent.grid.resized(voxel_mm)
    nz, ny, nx = (n - n % 2 for n in g.shape)
    g = Grid(g.affine, (nz, ny, nx))
    to_coarse = np.eye(4)
    to_coarse[:3, :3] /= FINE
    to_coarse[:3, 3] = -(FINE - 1) / (2 * FINE)
    fine = Grid(g.affine @ to_coarse, (nz * FINE, ny * FINE, nx * FINE))
    inv_p = np.linalg.inv(parent.grid.affine)
    coef = ndi.spline_filter(parent.image.numpy(), order=3, output=np.float32)
    read = READOUTS[readout]
    centre, nt = parent.centre, len(path)
    tau = slice_offsets(nz)
    cpu = torch.device("cpu")

    def world(grid: Grid, k0: int, k1: int) -> torch.Tensor:
        a = torch.as_tensor(grid.affine, dtype=torch.float32)
        return grid.ijk(k0, k1, cpu) @ a[:3, :3].T + a[:3, 3]

    def sample(q: np.ndarray, k0: int, k1: int) -> np.ndarray:
        """Slices k0:k1 with the head at ``q``."""
        t = pose(q, centre)
        if epi is None:
            m = inv_p @ t @ fine.affine
            r = m[:3, :3][::-1, ::-1]
            o = m[:3, 3][::-1] + r[:, 0] * k0 * FINE
            f = ndi.affine_transform(coef, r, o, output_shape=((k1 - k0) * FINE, *fine.shape[1:]),
                                     order=3, prefilter=False, output=np.float32)  # fmt: skip
            return read(f)
        e = _turned(epi, t, q, turn)
        at = e.forward(world(fine, k0 * FINE, k1 * FINE)).numpy() @ inv_p[:3, :3].T + inv_p[:3, 3]
        f = ndi.map_coordinates(coef, np.moveaxis(at[..., ::-1], -1, 0), order=3, prefilter=False,
                                output=np.float32)  # fmt: skip
        return read(f) * epi_intensity(e, world(g, k0, k1), g, dropout).numpy()

    def slice_poses(v: int) -> np.ndarray:
        if not slicewise or v == 0 or nt < 2:  # volume 0 is the base: held still
            return np.repeat(path[v][None], nz, 0)
        x = np.clip(v + tau, 0, nt - 1)
        i = np.minimum(x.astype(int), nt - 2)
        return path[i] + (x - i)[:, None] * (path[i + 1] - path[i])

    def one(v: int) -> np.ndarray:
        q = slice_poses(v)
        if np.ptp(q, axis=0).max() == 0:
            return sample(q[0], 0, nz).astype(np.float32)
        return np.concatenate([sample(q[k], k, k + 1) for k in range(nz)]).astype(np.float32)

    with ThreadPoolExecutor(4) as ex:
        data = np.stack(list(ex.map(one, range(nt))))
    # A 7 cm shell stands in for the brain when turning a pose difference into mm.
    shell = np.vstack([np.eye(3), -np.eye(3)]) * 70.0 + centre
    means, left = [], []
    for v in range(nt):
        q = slice_poses(v)
        mean = pose(q.mean(0), centre)
        means.append(mean)
        d = [
            ((pose(s, centre) - mean)[:3, :3] @ shell.T).T + (pose(s, centre) - mean)[:3, 3]
            for s in q
        ]
        left.append(np.linalg.norm(np.stack(d), axis=-1).mean())
    return Series(torch.from_numpy(data), g, means, np.array(left))
