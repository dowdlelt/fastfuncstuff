"""Connective-field pooling for every centre at once, by heat diffusion on the mesh.

A CF pools its source under a Gaussian of geodesic distance. Done for every centre
at once, that is the source smoothed along the cortex: the row of a centre in the
data smoothed to width sigma *is* its pooled series. Nothing (n_source, n_source) is
ever formed, so the source can be a whole hemisphere (181k fsnative vertices) where
a geodesic matrix would be 130 GB.

The grid's widths are reached in increments, since Gaussians compose (variances
add): each level smooths the previous one by sqrt(s_j^2 - s_{j-1}^2). The heat
kernel's rows sum to one, as the truncated geodesic weights of
:mod:`connective_field` do; the kernels differ in their tails, where the heat
kernel follows the mesh's area rather than a hard 3-sigma cut.

Smoothing acts on each time point alone, so the levels of a source are computed
once (:meth:`HeatPooling.bind`) and every later use -- each fold's grid, its gains,
its held-out prediction, pRF inheritance -- selects columns from them. Pooling is
therefore of the raw (nuisance-projected) source, standardised after: the model's
own ``y = beta sum_v w(v) x_v``.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

from fastfuncstuff.memory import get_available_memory

_FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


class HeatPooling:
    """Gaussian pooling of source rows over a mesh, at an increasing grid of widths.

    ``source_vertices`` are the mesh vertices the source rows sit at, in row order;
    diffusion stays inside them, with no flux across the region's edge (a V1 source
    pools only V1). ``vertices`` should be the midthickness the data were sampled
    on: its millimetres are the sigmas' and the exclusion radius'.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        source_vertices: np.ndarray,
        sigmas,
        *,
        device: torch.device,
        n_steps: int = 16,
        tol: float = 1e-4,  # 2.2x faster than 1e-6 at 1.6e-3 relative error (384k mesh)
    ):
        from fastfuncstuff.surface.mesh import vertex_areas
        from fastfuncstuff.surface.smooth import cotan_laplacian

        vertices = np.asarray(vertices, np.float64)
        faces = np.asarray(faces, np.int64)
        self.rows = np.asarray(source_vertices, np.int64)
        self.sigmas = np.asarray(sigmas, np.float64)
        if np.any(np.diff(self.sigmas) <= 0) or self.sigmas[0] <= 0:
            raise ValueError("heat pooling needs positive, increasing sigmas")
        mask = np.zeros(vertices.shape[0], bool)
        mask[self.rows] = True
        # One operator for every width (it was a full-mesh build per width).
        self._operator = (
            cotan_laplacian(vertices, faces, mask)[self.rows][:, self.rows],
            vertex_areas(vertices, faces)[self.rows],
        )
        self.device = device
        self.n_steps, self.tol = int(n_steps), float(tol)
        self.positions = vertices[self.rows]
        self._smoothers = None
        self._bound: tuple | None = None
        self._levels: list[torch.Tensor] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Stands in for the (n_source, n_source) distance matrix in shape checks."""
        return (len(self.rows), len(self.rows))

    def _steps(self):
        if self._smoothers is None:
            from fastfuncstuff.surface.smooth import HeatSmoother

            dev = self.device if self.device.type != "cpu" else None  # direct solve on the CPU
            prev, steps = 0.0, []
            for s in self.sigmas:
                inc = float(np.sqrt(s * s - prev * prev))
                steps.append(HeatSmoother(None, None, _FWHM_PER_SIGMA * inc, device=dev,
                                          operator=self._operator, n_steps=self.n_steps,
                                          tol=self.tol))  # fmt: skip
                prev = s
            self._smoothers = steps
        return self._smoothers

    def _diffuse(self, x: torch.Tensor) -> Iterator[torch.Tensor]:
        u = x.to(self.device, torch.float32)
        for sm in self._steps():
            if self.device.type == "cpu":
                u = torch.from_numpy(np.ascontiguousarray(sm(u.numpy()), np.float32))
            else:
                u = sm(u)
            yield u

    @staticmethod
    def _key(x: torch.Tensor) -> tuple:
        return (x.data_ptr(), tuple(x.shape), str(x.device))

    def bind(self, source: torch.Tensor) -> None:
        """Smooth ``source`` (n_source, T) to every width once, and keep the levels.

        On the device while they fit in half its free memory, else in host RAM; a
        whole hemisphere's 20 levels are ~17 GB and live on the host, streamed to the
        device one level at a time. Time points are diffused a block at a time (the
        conjugate-gradient solve holds ~8 copies of what it smooths), which bounds the
        device memory whatever the source's size.
        """
        if self._bound == self._key(source):
            return
        n_s, n_t = source.shape
        n_lv = len(self.sigmas)
        avail = get_available_memory(self.device)
        keep_dev = 4 * n_s * n_t * n_lv < 0.5 * avail
        home = self.device if keep_dev else torch.device("cpu")
        self._levels = None  # free a previous source's levels first
        levels = [torch.empty((n_s, n_t), dtype=torch.float32, device=home) for _ in range(n_lv)]
        left = get_available_memory(self.device)
        block = int(max(1, min(n_t, 0.4 * left // (10 * 4 * max(n_s, 1)))))
        for c0 in range(0, n_t, block):
            cols = slice(c0, min(n_t, c0 + block))
            for lv, u in zip(levels, self._diffuse(source[:, cols]), strict=True):
                lv[:, cols] = u.to(home)
        self._levels = levels
        self._bound = self._key(source)

    def level(self, j: int, columns: np.ndarray | None = None) -> torch.Tensor:
        """Level ``j`` of the bound source on the device, optionally a column subset."""
        assert self._levels is not None, "bind a source first"
        u = self._levels[j]
        if columns is not None:
            u = u[:, torch.as_tensor(columns, device=u.device)]
        return u.to(self.device)

    def levels(self, x: torch.Tensor, columns=None) -> Iterator[tuple[int, torch.Tensor]]:
        """``(j, x pooled at sigma_j)``: from the bound levels when ``x`` is the bound
        source, else diffused afresh (``columns`` then selects from ``x`` first)."""
        if self._bound == self._key(x):
            for j in range(len(self.sigmas)):
                yield j, self.level(j, columns)
            return
        if columns is not None:
            x = x[:, torch.as_tensor(columns, device=x.device)]
        yield from enumerate(self._diffuse(x))

    def pooled(self, x: torch.Tensor, centre: np.ndarray, sigma: np.ndarray, columns=None):
        """``(n_targets, k)``: ``x`` pooled at each target's centre and width.

        Widths between grid points interpolate linearly in log sigma between the two
        smoothed levels; outside the grid they clamp. Targets with ``centre < 0`` get 0.
        """
        centre = np.asarray(centre, np.int64)
        ok = centre >= 0
        ls = np.log(self.sigmas)
        lt = np.log(np.clip(np.where(ok, sigma, self.sigmas[0]), self.sigmas[0], self.sigmas[-1]))
        if len(ls) > 1:
            hi = np.clip(np.searchsorted(ls, lt), 1, len(ls) - 1)
        else:
            hi = np.zeros_like(centre)
        lo = np.maximum(hi - 1, 0)
        a = np.where(hi > lo, (lt - ls[lo]) / np.where(hi > lo, ls[hi] - ls[lo], 1.0), 0.0)
        k = x.shape[1] if columns is None else len(columns)
        out = torch.zeros((len(centre), k), dtype=torch.float32, device=self.device)
        c = torch.as_tensor(np.where(ok, centre, 0), device=self.device)
        for j, sm in self.levels(x, columns):
            for sel_np, w in ((ok & (lo == j), 1.0 - a), (ok & (hi == j) & (hi != lo), a)):
                if sel_np.any():
                    sel = torch.as_tensor(np.flatnonzero(sel_np), device=self.device)
                    wt = torch.as_tensor(w[sel_np], dtype=torch.float32, device=self.device)
                    out[sel] += wt[:, None] * sm[c[sel]]
        return out
