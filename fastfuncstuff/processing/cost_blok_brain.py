"""3dQwarp's local Pearson score: every blok of the brain, while one patch moves.

:mod:`cost_blok`'s patch score averages over the bloks inside the patch, so a patch of the
finest level weighs as much against the warp penalty as the whole brain does. 3dQwarp
divides by the weight of all bloks (``thd_incorrelate.c``, ``correlate_INCORR_BLOK_set``),
and a patch counts for its share. This is that score for one phase of patches, with its
slope and curvature for ``QwarpConfig.gn_target="cost"``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from fastfuncstuff.utils import accum_dtype

from .cost_blok import _csr_bin_sums, _segment_sum

_CMAX = 0.99  # thd_incorrelate.c's own; 3dAllineate's local Pearson allows 0.9999


class BrainLocalPearson:
    """Local Pearson over all bloks for (B, V) patches of one image pair.

    A blok across a patch's edge is part patch, part surroundings; the surroundings' sums
    are fixed here. ``afni_slip``: 3dQwarp forgets their sum of base values (``sx`` is not
    among the running sums it copies), so such bloks are scored wrongly, and its warps
    with them.

    ``sign`` is +1 for lpa (more correlation is better) and -1 for lpc.
    """

    def __init__(
        self,
        base: Tensor,
        warped_source: Tensor,
        weight: Tensor,
        blok_index: Tensor,
        nblok: int,
        gather: Tensor,
        sign: float,
        afni_slip: bool,
    ):
        device, acc = base.device, accum_dtype(base.device)
        self.sign, self.shape = sign, gather.shape
        blok, w = blok_index.reshape(-1), weight.reshape(-1)
        x, y = base.reshape(-1), warped_source.reshape(-1)

        used = ((blok >= 0) & (w > 0)).nonzero()[:, 0]
        ub, uw, ux, uy = blok[used], w[used], x[used], y[used]
        whole = torch.stack(
            [torch.bincount(ub, weights=v.to(acc), minlength=nblok)
             for v in (uw, uw * ux, uw * uy, uw * ux * ux, uw * uy * uy, uw * ux * uy)]
        )  # fmt: skip
        self.total_weight = whole[0].sum()

        flat = gather.reshape(-1)
        pos = ((blok[flat] >= 0) & (w[flat] > 0)).nonzero()[:, 0]
        row = pos // gather.shape[1]
        ids, which = torch.unique(row * nblok + blok[flat[pos]], return_inverse=True)
        order = torch.argsort(which, stable=True)
        self.pos, self.bin = pos[order], which[order]
        self.bin_row = ids // nblok
        self.lengths = torch.bincount(self.bin, minlength=ids.numel())
        self.ptr = None
        if device.type == "cpu":
            self.ptr = np.concatenate([[0], np.cumsum(self.lengths.numpy())]).astype(np.int64)
        at = flat[self.pos]
        self.x, self.w = x[at], w[at]
        inside = self._sums(self.w, self.w * self.x, self.w * self.x * self.x)
        start = self._sums(*self._moving(y[at]))
        rest = whole[:, ids % nblok]
        # A blok the patch holds whole leaves rounding behind, not surroundings.
        across = (rest[0] - inside[0]) > 1e-9 * rest[0]
        self.sw = torch.where(across, rest[0], inside[0])
        self.sx = inside[1] if afni_slip else torch.where(across, rest[1], inside[1])
        self.sxx = torch.where(across, rest[3], inside[2])
        self.out = [
            torch.where(across, rest[k] - s, 0.0) for k, s in zip((2, 4, 5), start, strict=True)
        ]

    def _moving(self, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        wy = self.w * y
        return wy, wy * y, wy * self.x

    def _sums(self, *values: Tensor) -> list[Tensor]:
        """Per-blok float64 sums of voxel values already in blok order."""
        if self.ptr is not None:
            arrays = tuple(np.ascontiguousarray(v.double().numpy()) for v in values)
            return [
                torch.from_numpy(s) for s in _csr_bin_sums(arrays, self.lengths.numpy(), self.ptr)
            ]
        acc = accum_dtype(values[0].device)
        if values[0].device.type == "cuda":
            return [_segment_sum(v.to(acc), self.lengths) for v in values]
        zero = torch.zeros(self.lengths.numel(), dtype=acc, device=values[0].device)
        return [zero.index_add(0, self.bin, v.to(acc)) for v in values]

    def _fit(self, y: Tensor) -> tuple[Tensor, ...]:
        sy, syy, sxy = (o + s for o, s in zip(self.out, self._sums(*self._moving(y)), strict=True))
        inv = self.sw.clamp_min(1e-30).reciprocal()
        xbar, ybar = self.sx * inv, sy * inv
        vxx, vyy = self.sxx - self.sx * xbar, syy - sy * ybar
        ok = (vxx > 0) & (vyy > 0)
        sd = (vxx.clamp_min(1e-30) * vyy.clamp_min(1e-30)).sqrt()
        r = torch.where(ok, (sxy - self.sx * ybar) / sd, 0.0)
        return r, xbar, ybar, sd, vyy.clamp_min(1e-30), ok

    def cost(self, warped: Tensor) -> Tensor:
        """(B,) scores to minimise, up to the constant of the bloks no patch touches."""
        r = self._fit(warped.reshape(-1)[self.pos])[0].clamp(-_CMAX, _CMAX)
        z = torch.log((1.0 + r) / (1.0 - r))
        share = self.sw * z * z.abs() / self.total_weight
        out = torch.zeros(self.shape[0], dtype=share.dtype, device=share.device)
        counts = torch.bincount(self.bin_row, minlength=self.shape[0])
        summed = _segment_sum(share, counts) if share.device.type == "cuda" else out.index_add(
            0, self.bin_row, share
        )  # fmt: skip
        return -self.sign * summed

    def newton_rows(self, warped: Tensor) -> tuple[Tensor, Tensor]:
        """(B, V) row weights and residuals: the slope of ``-cost`` in a voxel's value is
        their product, and to Gauss-Newton order its curvature is the weight."""
        y = warped.reshape(-1)[self.pos]
        r, xbar, ybar, sd, vyy, ok = self._fit(y)
        live = ok & (r.abs() < _CMAX)
        z = torch.log((1.0 + r.clamp(-_CMAX, _CMAX)) / (1.0 - r.clamp(-_CMAX, _CMAX)))
        gain = self.sw / self.total_weight * 4.0 / (1.0 - r * r).clamp_min(1e-6) * live
        a = gain * z.abs() / sd
        c = gain * z.abs() * r / vyy
        # floors: where a blok says nothing yet, it still resists a step
        curv = gain * z.abs().clamp_min(0.2) * r.abs().clamp_min(0.1) / vyy
        a, c, curv, xbar, ybar = (t.to(y.dtype)[self.bin] for t in (a, c, curv, xbar, ybar))
        weight, res = (
            torch.zeros(warped.numel(), dtype=y.dtype, device=y.device) for _ in range(2)
        )
        weight[self.pos] = self.w * curv
        slope = self.sign * (a * (self.x - xbar) - c * (y - ybar))
        res[self.pos] = torch.where(curv > 0, slope / curv.clamp_min(1e-30), 0.0)
        return weight.view(self.shape), res.view(self.shape)
