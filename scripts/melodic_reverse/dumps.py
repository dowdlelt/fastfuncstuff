"""Read MELODIC ``--debug`` dimensionality dumps and recover what its criteria used.

Clean room: everything here runs FSL MELODIC and reads its outputs; no FSL source.
See ``../fmri_wiki/concepts/MELODIC recipe from outputs.md`` for the findings.

A dump directory holds ``pcaD``, ``AdjEV``, ``PercEV`` and ``tmpPPCA`` (MELODIC writes them
into its ``.ica`` folder with ``-v --debug``). ``tmpPPCA`` has one row per candidate order
k = 1..R and 7 columns, each rescaled to [0, 1]:

    0  Laplace (what MELODIC maximises; equal to column 2)
    1  AdjEV[:R] rescaled
    2  Laplace          3  BIC          4-6  other --dimest criteria (5 is irregular)

What is exact (1e-9): the criteria are built on the adjusted spectrum before its [0, 1]
rescale, cut to its first R values with dimension d = R; column 3 is Minka's BIC on it,
which pins MELODIC's sample size N. When N <= p MELODIC does not adjust at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from fastfuncstuff.decomposition.model_order import mp_expected_eigenvalues


@dataclass
class Dump:
    path: Path
    pcad: np.ndarray  # descending
    adjev: np.ndarray  # MELODIC's AdjEV, [0, 1]
    ppca: np.ndarray  # tmpPPCA, R x 7

    @property
    def p(self) -> int:  # spectrum length T - 2
        return self.adjev.size

    @property
    def n_time(self) -> int:
        return self.p + 2

    @property
    def R(self) -> int:  # search limit = rows of tmpPPCA
        return self.ppca.shape[0]

    @property
    def k_melodic(self) -> int:
        return int(np.argmax(self.ppca[:, 0])) + 1


def load(path: str | Path) -> Dump | None:
    d = Path(path)
    try:
        ppca = np.loadtxt(d / "tmpPPCA")
        adj = np.loadtxt(d / "AdjEV").ravel()
        pc = np.sort(np.loadtxt(d / "pcaD").ravel())[::-1]
    except (OSError, ValueError):
        return None
    if ppca.ndim < 2 or ppca.shape[0] < 4:
        return None
    return Dump(d, pc, adj, ppca)


def loglik_curve(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PPCA log-likelihood per unit N, ``-1/2 [sum_{j<=k} log s_j + (d-k) log v_k]``, k=1..d-1."""
    d = s.size
    ks = np.arange(1, d)
    suffix = np.concatenate([np.cumsum(s[::-1])[::-1], [0.0]])
    v = suffix[ks] / (d - ks)
    return ks, -(np.cumsum(np.log(s))[ks - 1] + (d - ks) * np.log(v)) / 2


def spectrum(dump: Dump, n: float, c: float | None = None) -> np.ndarray:
    """The spectrum MELODIC's criteria see at sample size ``n`` (cut to R, unrescaled).

    AdjEV is the adjusted spectrum rescaled to [0, 1]; ``AdjEV + c`` undoes the rescale up to
    scale (c = min / span). ``c=None`` takes c from ffs's own reconstruction, ~1% off
    because MELODIC's MP quantiles differ from ffs's by ~1e-4; :func:`bic_error` fits it.
    """
    pc = dump.pcad[: dump.p]
    if n <= dump.p:
        return pc[: dump.R].copy()
    if c is None:
        c = offset_guess(dump, n)
    return (dump.adjev + c)[: dump.R]


def offset_guess(dump: Dump, n: float) -> float:
    q = mp_expected_eigenvalues(dump.p, int(round(n)), offset=0.0)
    a = np.sort(dump.pcad[: dump.p] / np.maximum(q, 1e-12))[::-1]
    return float(a[-1] / max(a[0] - a[-1], 1e-300))


def _bic_resid(dump: Dump, n: float, s: np.ndarray) -> float:
    ks, ll = loglik_curve(s)
    d = s.size
    f = n * ll - (d * ks - ks * (ks + 1) / 2 + ks) / 2 * np.log(n)
    y = dump.ppca[:-1, 3]
    x = np.c_[f, np.ones_like(f)]
    w, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(np.abs(y - x @ w).max())


def bic_error(dump: Dump, n: float, fit_offset: bool = True) -> float:
    """Max |residual| of tmpPPCA column 3 against Minka's BIC at sample size n (affine fit;
    the AdjEV offset is fitted within 25% of ffs's guess unless ``fit_offset`` is False)."""
    if not np.all(np.isfinite(dump.ppca[:-1, 3])):
        return np.nan
    if n <= dump.p or not fit_offset:
        return _bic_resid(dump, n, spectrum(dump, n))
    c0 = offset_guess(dump, n)
    r = minimize_scalar(
        lambda lc: _bic_resid(dump, n, spectrum(dump, n, np.exp(lc))),
        bounds=(np.log(c0 / 1.25), np.log(c0 * 1.25)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(r.fun)


def recover_n(dump: Dump, lo: float = 20.0, hi: float = 1e7) -> tuple[float, float]:
    """MELODIC's sample size from its BIC column: (N, residual). Residual ~1e-9 when it holds."""
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), 240))
    err = np.array([bic_error(dump, g, fit_offset=False) for g in grid])  # coarse: fast
    if not np.isfinite(err).any():
        return np.nan, np.nan
    i = int(np.nanargmin(err))
    r = minimize_scalar(
        lambda ln: bic_error(dump, np.exp(ln)),
        bounds=(np.log(grid[max(i - 1, 0)]), np.log(grid[min(i + 1, grid.size - 1)])),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(np.exp(r.x)), float(r.fun)


def find_dumps(root: str | Path) -> list[Path]:
    """Every directory under ``root`` holding a tmpPPCA."""
    return sorted(p.parent for p in Path(root).rglob("tmpPPCA", recurse_symlinks=True))
