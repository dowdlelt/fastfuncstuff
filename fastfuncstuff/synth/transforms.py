"""Known spatial transforms, as world maps with inverses.

Convention throughout: a transform T maps a point of the *source's scanner world* to the
*parent's world*, where the tissue is. A source acquired through T shows, at voxel u,
the parent at T(A_s u); the tissue at parent point p therefore sits at source voxel
A_s^-1 T^-1(p). Every transform evaluates on torch tensors of shape (..., 3) on any
device and dtype: the generator samples in float32 on the compute device, the truth is
evaluated in float64 on the CPU.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor


class Affine:
    """A 4x4 world map (rigid or affine)."""

    def __init__(self, matrix: np.ndarray):
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self._inv = np.linalg.inv(self.matrix)

    @staticmethod
    def _apply(m: np.ndarray, p: Tensor) -> Tensor:
        mt = torch.as_tensor(m, dtype=torch.float64).to(p.dtype).to(p.device)
        return p @ mt[:3, :3].T + mt[:3, 3]

    def forward(self, p: Tensor) -> Tensor:
        return self._apply(self.matrix, p)

    def inverse(self, p: Tensor) -> Tensor:
        return self._apply(self._inv, p)


class Sinusoid:
    """Three sequential volume-preserving shears, each a sine of one coordinate added to
    another, in a frame rotated by ``orient`` about ``centre``; inverted exactly by undoing
    them in reverse order. ``amplitude_mm`` is each shear's peak, not the vector norm."""

    def __init__(self, amplitude_mm: float, wavelength_mm: float, centre_mm, phases=(0.0, 0.7, 1.3),
                 orient: np.ndarray | None = None):  # fmt: skip
        self.a = float(amplitude_mm)
        self.k = 2 * math.pi / float(wavelength_mm)
        self.phases = tuple(float(x) for x in phases)
        self.centre = np.asarray(centre_mm, dtype=np.float64)
        self.orient = np.eye(3) if orient is None else np.asarray(orient, dtype=np.float64)

    def _frame(self, p: Tensor) -> tuple[Tensor, Tensor]:
        r = torch.as_tensor(self.orient, dtype=torch.float64).to(p.dtype).to(p.device)
        c = torch.as_tensor(self.centre, dtype=torch.float64).to(p.dtype).to(p.device)
        return (p - c) @ r, r

    def _unframe(self, q: Tensor, r: Tensor) -> Tensor:
        c = torch.as_tensor(self.centre, dtype=torch.float64).to(q.dtype).to(q.device)
        return q @ r.T + c

    def forward(self, p: Tensor) -> Tensor:
        q, r = self._frame(p)
        x, y, z = q.unbind(-1)
        a, k, (f0, f1, f2) = self.a, self.k, self.phases
        x = x + a * torch.sin(k * y + f0)
        y = y + a * torch.sin(k * z + f1)
        z = z + a * torch.sin(k * x + f2)
        return self._unframe(torch.stack((x, y, z), -1), r)

    def inverse(self, p: Tensor) -> Tensor:
        q, r = self._frame(p)
        x, y, z = q.unbind(-1)
        a, k, (f0, f1, f2) = self.a, self.k, self.phases
        z = z - a * torch.sin(k * x + f2)
        y = y - a * torch.sin(k * z + f1)
        x = x - a * torch.sin(k * y + f0)
        return self._unframe(torch.stack((x, y, z), -1), r)


class VelocityField:
    """exp of a smooth random stationary velocity field: a diffeomorphism with no single
    wavelength, so a regulariser tuned to one scale gets no free pass.

    Built in float64 on an axis-aligned control grid over ``box`` (world mm), tapered to
    zero over ``margin`` at the box edge so the map is the identity outside it. The forward
    map is the scaling-and-squaring displacement, trilinearly interpolated: that
    interpolated field IS the truth. The inverse starts from exp(-v) and is refined by a
    fixed-point solve of q + d(q) = p on the queried points, so it inverts the stated
    forward map to float64 precision rather than to the integrator's accuracy."""

    def __init__(self, rms_mm: float, corr_mm: float, box_lo, box_hi, seed: int,
                 spacing_mm: float | None = None, steps: int = 7):  # fmt: skip
        from scipy.ndimage import gaussian_filter

        self.rms_mm, self.corr_mm, self.seed = float(rms_mm), float(corr_mm), int(seed)
        h = float(spacing_mm) if spacing_mm else min(max(corr_mm / 4, 1.0), 4.0)
        margin = 1.5 * corr_mm
        lo = np.asarray(box_lo, dtype=np.float64) - margin
        hi = np.asarray(box_hi, dtype=np.float64) + margin
        n = np.ceil((hi - lo) / h).astype(int) + 1  # (x, y, z)
        self.lo, self.h, self.n = lo, h, n
        rng = np.random.default_rng(seed)
        v = rng.standard_normal((3, n[2], n[1], n[0]))
        sig = corr_mm / h
        v = np.stack([gaussian_filter(c, sig, mode="constant") for c in v])
        taper = np.ones((n[2], n[1], n[0]))
        edge = max(1, int(round(margin / h)))
        for ax, size in zip((2, 1, 0), n, strict=True):  # x is the last tensor axis
            ramp = np.ones(size)
            w = 0.5 - 0.5 * np.cos(np.pi * np.arange(edge) / edge)
            ramp[:edge], ramp[size - edge :] = w, w[::-1]
            shape = [1, 1, 1]
            shape[ax] = size
            taper = taper * ramp.reshape(shape)
        v = v * taper
        core = taper > 0.999
        self._v = torch.from_numpy(v)[None]  # (1, 3, D, H, W), world x y z components
        scale = 1.0
        for _ in range(3):  # the displacement's RMS is not linear in v's scale: re-measure
            d = self._exp(self._v * scale, steps)
            got = float(d[0].pow(2).sum(0)[torch.from_numpy(core)].mean().sqrt())
            if got == 0.0:
                break
            scale *= rms_mm / got
        self._fwd = self._exp(self._v * scale, steps)
        self._inv0 = self._exp(-self._v * scale, steps)
        self._cache: dict = {}

    def _norm(self, p: Tensor) -> Tensor:
        lo = torch.as_tensor(self.lo, dtype=torch.float64).to(p.dtype).to(p.device)
        span = torch.as_tensor(self.h * (self.n - 1), dtype=torch.float64).to(p.dtype).to(p.device)
        return (p - lo) / span * 2 - 1

    def _sample(self, field: Tensor, p: Tensor) -> Tensor:
        shp = p.shape
        g = self._norm(p.reshape(1, -1, 1, 1, 3))
        out = torch.nn.functional.grid_sample(
            field, g, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return out.reshape(3, -1).T.reshape(shp)

    def _grid_points(self) -> Tensor:
        n = self.n
        axes = [torch.arange(n[a], dtype=torch.float64) * self.h + self.lo[a] for a in (2, 1, 0)]
        zz, yy, xx = torch.meshgrid(*axes, indexing="ij")
        return torch.stack((xx, yy, zz), -1)

    def _exp(self, v: Tensor, steps: int) -> Tensor:
        pts = self._grid_points()
        d = v / 2**steps
        for _ in range(steps):
            moved = pts + d[0].permute(1, 2, 3, 0)
            d = d + self._sample(d, moved).permute(3, 0, 1, 2)[None]
        return d

    def _on(self, which: str, p: Tensor) -> Tensor:
        key = (which, p.device, p.dtype)
        if key not in self._cache:
            src = self._fwd if which == "fwd" else self._inv0
            self._cache[key] = src.to(p.dtype).to(p.device)
        return self._cache[key]

    def forward(self, p: Tensor) -> Tensor:
        return p + self._sample(self._on("fwd", p), p)

    def inverse(self, p: Tensor, iters: int = 30) -> Tensor:
        fwd = self._on("fwd", p)
        q = p + self._sample(self._on("inv", p), p)
        for _ in range(iters):
            q = p - self._sample(fwd, q)
        return q


class EpiDistortion:
    """An EPI's susceptibility distortion on top of a rigid head move.

    The off-resonance field is a property of the head: a sum of Gaussian bumps placed in the
    parent's world (the sinuses and ear canals), so it moves with the head. The EPI reads,
    at scanner point w, the tissue displaced along the phase-encode direction ``pe`` (a
    scanner-fixed unit vector, the source grid's j axis) by the field there:
    T(w) = M (w + d(M w) pe). The rigid truth stays M: what a rigid fit should recover
    is the undistorted pose, and the distortion is what it has to survive."""

    def __init__(self, rigid: np.ndarray, centres_mm, sigmas_mm, amps_mm, pe):
        self.rigid = Affine(rigid)
        self.c = np.asarray(centres_mm, dtype=np.float64).reshape(-1, 3)
        self.s = np.asarray(sigmas_mm, dtype=np.float64).reshape(-1)
        self.a = np.asarray(amps_mm, dtype=np.float64).reshape(-1)
        self.pe = np.asarray(pe, dtype=np.float64) / np.linalg.norm(pe)

    def field(self, p: Tensor) -> Tensor:
        """Displacement along pe, mm, at parent-world points p."""
        out = torch.zeros(p.shape[:-1], dtype=p.dtype, device=p.device)
        for c, s, a in zip(self.c, self.s, self.a, strict=True):
            ct = torch.as_tensor(c, dtype=p.dtype, device=p.device)
            out = out + float(a) * torch.exp(-((p - ct) ** 2).sum(-1) / (2 * float(s) ** 2))
        return out

    def inverse(self, p: Tensor, iters: int = 60) -> Tensor:
        """Solves w + d(M w) pe = M^-1 p. Converges while the field's slope along pe stays
        under 1; past that the EPI itself folds and no inverse exists."""
        target = self.rigid.inverse(p)
        w = target
        for _ in range(iters):
            w = target - self.field(self.rigid.forward(w))[..., None] * self._pe(p)
        return w

    def _pe(self, p: Tensor) -> Tensor:
        return torch.as_tensor(self.pe, dtype=p.dtype, device=p.device)

    def forward(self, w: Tensor) -> Tensor:
        d = self.field(self.rigid.forward(w))
        return self.rigid.forward(w + d[..., None] * self._pe(w))

    def derivative(self, w: Tensor, direction, h: float = 0.5) -> Tensor:
        """d(displacement)/ds along a scanner direction, at scanner points w (unitless)."""
        u = torch.as_tensor(
            np.asarray(direction, np.float64) / np.linalg.norm(direction),
            dtype=w.dtype,
            device=w.device,
        )
        f = lambda x: self.field(self.rigid.forward(x))  # noqa: E731
        return (f(w + h * u) - f(w - h * u)) / (2 * h)


class Chain:
    """Several maps in a row, the first one nearest the scanner: forward applies them in
    order (source world -> parent world), inverse undoes them from the last."""

    def __init__(self, *parts):
        self.parts = parts

    def forward(self, p: Tensor) -> Tensor:
        for t in self.parts:
            p = t.forward(p)
        return p

    def inverse(self, p: Tensor) -> Tensor:
        for t in reversed(self.parts):
            p = t.inverse(p)
        return p


def epi_intensity(xf: EpiDistortion, w: Tensor, grid, dropout: float = 0.0) -> Tensor:
    """What the distortion does to brightness at scanner points ``w`` of ``grid``: pile-up
    and stretch (the phase-encode Jacobian), and through-slice dephasing."""
    jac = (1 + xf.derivative(w, grid.affine[:3, 1])).clamp(0.1, 4.0)
    if dropout > 0:
        thick = float(np.linalg.norm(grid.affine[:3, 2]))
        g = xf.derivative(w, grid.affine[:3, 2])
        jac = jac * torch.exp(-((dropout * thick * g) ** 2))
    return jac
