"""Moving-average PCA dimensionality estimation (Li, Adali & Calhoun 2007).

A torch port of the ``mapca`` package (the GIFT ``icatb_estimate_dimension`` method that
tedana's default ``-tedpca aic`` runs). The fMRI samples are spatially correlated, so the
information criteria are evaluated on an i.i.d. subsample: the spatial correlation
length is estimated from the entropy rate of a few near-Gaussian principal component
maps, the volume is decimated by that stride, and the decimated data's eigenvalues --
corrected for finite-sample spread with the Marchenko-Pastur law -- feed AIC/KIC/MDL.

Two things make this fast without changing the numbers:

* Every SVD here is of a ``(V, T)`` matrix with ``V >> T``, so it goes through the
  ``(T, T)`` Gram matrix and a float64 ``eigh``.
* The entropy rate's full 3-D autocorrelation is ``|FFT|^2`` of a zero-padded volume
  rather than a direct ``fftconvolve`` with the flipped volume.

The criterion curves, the subsample depth and the chosen order match ``mapca`` exactly on
the data tested (tests/test_mapca.py); the PCA basis itself is sign-free downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.signal.windows import parzen
from torch import Tensor

from fastfuncstuff import memory
from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.utils import linalg_device

_EPS64 = float(np.finfo(float).eps)


@dataclass
class MapcaResult:
    """Model order from every criterion plus the full-data PCA it was chosen from."""

    n_components: int
    criterion: str
    n_aic: int
    n_kic: int
    n_mdl: int
    n_varex_90: int
    n_varex_95: int
    aic: np.ndarray
    kic: np.ndarray
    mdl: np.ndarray
    subsample_depth: int
    subsample_depth_estimates: np.ndarray
    effective_samples: int
    explained_variance: np.ndarray  # (T,) descending, column-centred PCA of the z-scored data
    explained_variance_ratio: np.ndarray
    components: Tensor = field(repr=False)  # (T, T) float64 time courses, descending, on CPU

    @property
    def cumulative_varex(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio)


def zscore_rows(x: Tensor) -> Tensor:
    """Per-row z-score with ddof=0; a constant row becomes zero (sklearn StandardScaler)."""
    mu = x.mean(dim=1, keepdim=True)
    xc = x - mu
    sd = xc.square().mean(dim=1, keepdim=True).sqrt()
    return xc / torch.where(sd > 0, sd, torch.ones_like(sd))


def _gram_eigh(x: Tensor, center_columns: bool = False) -> tuple[Tensor, Tensor]:
    """Eigen-decomposition of ``x^T x`` (``x`` is ``(V, T)``), descending, float64 on CPU.

    The eigenvalues are the squared singular values of ``x`` (of its column-centred
    copy with ``center_columns``); the eigenvectors are its right singular vectors.
    """
    g = x.T @ x
    if center_columns:
        m = x.mean(dim=0, keepdim=True)
        g = g - x.shape[0] * (m.T @ m)
    evals, evecs = plinalg.eigh(0.5 * (g + g.T))
    # The Gram squares the condition number: an exact null direction (every z-scored
    # row is orthogonal to a constant time course) comes back as ~eps * lambda_max
    # (1.8e-15) instead of the ~1e-30 a direct SVD gives, and mapca's "<= eps means
    # zero" test then keeps it, moving the criterion curves. Anything under the usual
    # rank tolerance is numerically zero.
    tol = g.shape[0] * torch.finfo(g.dtype).eps * evals[-1].clamp_min(0.0)
    evals = torch.where(evals > tol, evals, torch.zeros_like(evals))
    return evals.flip(0), evecs.flip(1)


def _parzen_padded(n: int) -> np.ndarray:
    """mapca's per-axis lag window: a Parzen window of half-width ceil(n/10) at lag 0."""
    m = int(np.ceil(n / 10))
    w = np.zeros(2 * n - 1)
    w[n - m - 1 : n + m] = parzen(2 * m + 1)
    return w


def _lag_layout(n: int, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
    """Overlap count and Parzen taper per lag, lag ``l`` at index ``l mod (2n-1)``."""
    lags = np.abs(np.concatenate([np.arange(0, n), np.arange(-(n - 1), 0)]))
    count = torch.as_tensor(n - lags, dtype=dtype, device=device)
    taper = torch.as_tensor(np.fft.ifftshift(_parzen_padded(n)), dtype=dtype, device=device)
    return count, taper


def _rfft3(x: Tensor, s: list[int] | None = None) -> Tensor:
    """``rfftn`` over the last three axes; on the CPU through scipy's threaded pocketfft.

    torch's CPU FFT on a non-MKL build (macOS arm64) is single-threaded: a batch of
    eight 96x180x180 transforms took 83 ms there against 24 ms in scipy with workers.
    """
    if x.device.type == "cpu":
        import scipy.fft as sfft

        out = sfft.rfftn(x.numpy(), s=s, axes=(-3, -2, -1), workers=torch.get_num_threads())
        return torch.from_numpy(out)
    return torch.fft.rfftn(x, s=s, dim=(-3, -2, -1))


def _irfft3(x: Tensor, s: list[int]) -> Tensor:
    if x.device.type == "cpu":
        import scipy.fft as sfft

        out = sfft.irfftn(x.numpy(), s=s, axes=(-3, -2, -1), workers=torch.get_num_threads())
        return torch.from_numpy(out)
    return torch.fft.irfftn(x, s=s, dim=(-3, -2, -1))


def entropy_rates(vols: Tensor) -> np.ndarray:
    """Entropy rate of each 3-D field in ``vols`` ``(B, a, b, c)`` (mapca ``ent_rate_sp``).

    mapca's recipe: the full linear autocorrelation (``2n-1`` lags per axis), normalised
    by the overlap count at each lag, tapered by a separable Parzen window, transformed
    back into a power spectrum ``P``; the rate is ``0.5 log(2 pi e) + sum(log P) /
    (2 sum P)`` over the ``(2n-1)^3`` frequencies. Computed exactly, but cheaper:

    * the autocorrelation is ``|FFT|^2`` at an FFT-friendly padded size (any size
      ``>= 2n-1`` gives the same linear lags), not at ``2n-1``, which is often a product
      of awkward primes;
    * with lag 0 at index 0 the tapered autocorrelation is real and even, so its
      spectrum is real and Hermitian-symmetric: ``rfftn`` gives every distinct
      frequency, and those off the last axis's zero bin count twice (``2n-1`` is odd,
      so there is no Nyquist bin);
    * every volume in the batch shares one transform.
    """
    from scipy.fft import next_fast_len

    if vols.ndim != 4 or min(vols.shape[1:]) == 1:
        raise ValueError("entropy_rates needs (B, a, b, c) volumes with every axis > 1")
    dims = vols.shape[1:]
    sd = vols.flatten(1).std(dim=1, unbiased=False)
    if bool((sd == 0).any()):
        raise ValueError("entropy_rates: constant volume")
    x = vols / sd.view(-1, 1, 1, 1)
    full = [2 * n - 1 for n in dims]
    pad = [next_fast_len(f, real=True) for f in full]
    spec = _rfft3(x, s=pad)
    corr = _irfft3(spec.real.square() + spec.imag.square(), s=pad)
    for ax, (n, p) in enumerate(zip(dims, pad, strict=True)):
        idx = torch.as_tensor(
            np.concatenate([np.arange(0, n), np.arange(p - n + 1, p)]), device=x.device
        )
        corr = corr.index_select(ax + 1, idx)
    for ax, n in enumerate(dims):
        count, taper = _lag_layout(n, x.dtype, x.device)
        shape = [1, 1, 1, 1]
        shape[ax + 1] = -1
        corr = corr * (taper / count).view(shape)
    power = _rfft3(corr.contiguous()).abs().clamp_min(1e-4)
    w = torch.full((power.shape[-1],), 2.0, dtype=x.dtype, device=x.device)
    w[0] = 1.0
    log_sum = (power.log() * w).sum(dim=(1, 2, 3))
    p_sum = (power * w).sum(dim=(1, 2, 3))
    return (0.5 * np.log(2 * np.pi * np.e) + log_sum / 2 / p_sum).cpu().numpy()


def entropy_rate(vol: Tensor) -> float:
    """Entropy rate of one 3-D field; see :func:`entropy_rates`."""
    return float(entropy_rates(vol.unsqueeze(0))[0])


def iid_subsample_depths(vols: Tensor, ent_ref: float = 1.41) -> np.ndarray:
    """Per volume, the smallest decimation ``j`` (stride ``j+1``) that looks i.i.d.

    All volumes are decimated together, one batched entropy rate per stride, until
    every one has crossed ``ent_ref``.
    """
    out = np.full(vols.shape[0], -1, dtype=np.int64)
    for j in range(min(vols.shape[1:]) - 1):
        todo = np.flatnonzero(out < 0)
        if todo.size == 0:
            break
        sub = vols[torch.as_tensor(todo, device=vols.device)][:, :: j + 1, :: j + 1, :: j + 1]
        if min(sub.shape[1:]) == 1:
            break
        rates = entropy_rates(sub)
        out[todo[rates > ent_ref]] = j
    if (out < 0).any():
        raise ValueError("Ill conditioned data, can not estimate independent samples.")
    return out


def iid_subsample_depth(vol: Tensor, ent_ref: float = 1.41) -> int:
    """Smallest decimation (``j``, stride ``j+1``) at which the field looks i.i.d."""
    return int(iid_subsample_depths(vol.unsqueeze(0), ent_ref)[0])


def eigenspectrum_adjust(lam: np.ndarray, n: float, p: int) -> np.ndarray:
    """Divide eigenvalues by the Marchenko-Pastur expected spectrum (mapca ``_eigensp_adj``)."""
    r = p / n
    bp = (1 + np.sqrt(r)) ** 2
    bm = (1 - np.sqrt(r)) ** 2
    step = (bp - bm) / (5 * p - 1)
    vv = np.arange(bm, bp + step, step)
    gv = 1 / (2 * np.pi * r * vv) * np.sqrt(np.abs((vv - bm) * (bp - vv)))
    gvd = np.concatenate([[0.0], np.cumsum(gv)[:-1]])
    gvd /= gvd.max()
    i_norm = np.arange(1, p + 1) / p
    lam_emp = vv[np.abs(i_norm[:, None] - gvd[None, :]).argmin(axis=1)]
    return lam / lam_emp[::-1]


def information_criteria(eigenvalues: np.ndarray, n: float) -> tuple[np.ndarray, ...]:
    """AIC, KIC and MDL curves for k = 1..p-1 (mapca's moving-average likelihood)."""
    lam = np.asarray(eigenvalues, dtype=np.float64)
    p = lam.size
    k = np.arange(1, p)
    # Suffix means of lam and log(lam): geometric / arithmetic mean of lam[k:].
    tail_sum = np.cumsum(lam[::-1])[::-1]
    tail_log = np.cumsum(np.log(lam)[::-1])[::-1]
    cnt = p - k
    lh = tail_log[k] / cnt - np.log(tail_sum[k] / cnt)
    mlh = 0.5 * n * cnt * lh
    df = 1 + 0.5 * k * (2 * p - k + 1)
    return -2 * mlh + 2 * df, -2 * mlh + 3 * df, -mlh + 0.5 * df * np.log(n)


def _first_rise(curve: np.ndarray) -> int:
    rise = np.flatnonzero(np.diff(curve) > 0)
    return int(rise[0] + 1) if rise.size else int(curve.size)


def _kurtosis_cols(x: Tensor) -> np.ndarray:
    """Fisher kurtosis per column with the biased moments (scipy default)."""
    xc = x - x.mean(dim=0, keepdim=True)
    m2 = xc.square().mean(dim=0)
    m4 = xc.square().square().mean(dim=0)
    return (m4 / m2.square() - 3.0).cpu().numpy()


def _scatter(values: Tensor, mask: Tensor) -> Tensor:
    out = torch.zeros(mask.shape, dtype=values.dtype, device=values.device)
    out[mask] = values
    return out


def mapca(
    data: Tensor,
    mask: Tensor,
    criterion: str = "aic",
    subsample_depth: int | None = None,
) -> MapcaResult:
    """Estimate PCA model order of masked data with moving-average criteria.

    Args:
        data: ``(V, T)`` samples inside ``mask`` (any order consistent with ``mask``'s
            boolean indexing), on the compute device.
        mask: ``(nz, ny, nx)`` boolean; ``mask.sum() == V``.
        criterion: ``"aic"``, ``"kic"`` or ``"mdl"`` -- which one sets ``n_components``.
        subsample_depth: force the i.i.d. stride instead of estimating it.

    Returns:
        :class:`MapcaResult`.
    """
    if criterion not in ("aic", "kic", "mdl"):
        raise ValueError(f"criterion must be aic, kic or mdl, not {criterion!r}")
    n_samples, n_t = data.shape
    mask = mask.to(dtype=torch.bool)
    if int(mask.sum()) != n_samples:
        raise ValueError("mask does not select the rows of data")

    # float64 throughout: the z-scored rows are orthogonal to a constant time course, so
    # the spectrum has an exact zero that mapca drops as <= eps. In float32 it survives
    # as ~1e-6 noise whose log drags every criterion curve (KIC moved 40 -> 41 on a
    # 4-echo run). Metal has no float64, so there this runs on the CPU.
    dev64 = linalg_device(data.device)
    x = zscore_rows(data.to(dev64).to(torch.float64))
    mask = mask.to(dev64)
    evals, evecs = _gram_eigh(x)
    # mapca's _icatb_svd: squared singular values / (V - 1)
    eig = (evals / (n_samples - 1)).cpu().numpy()

    proj = x @ evecs  # (V, T) PC maps, descending
    kurt = np.clip(_kurtosis_cols(proj), 0, None)
    kurt[eig > eig.mean()] = 1000
    idx = np.flatnonzero((kurt < 0.3) & (kurt > 0) & (eig > _EPS64))
    dfs = int(np.sum(eig > _EPS64))
    if idx.size >= 12:
        mid = int(np.round(idx.size / 2))
        idx = np.concatenate([idx[:4], idx[mid - 1 : mid + 3], idx[-4:]])
    else:
        n_tp = min(12, dfs)
        idx = np.arange(dfs - n_tp, dfs)
    idx = np.unique(idx)

    # mapca walks the components in order and stops at the first i > 6 where more than
    # six of the first i depths equal their rounded median. That rule cannot fire before
    # i = 7, which needs depth 7 computed. Batch those eight within the FFT budget.
    batch = memory.mapca_fft_batch(mask.shape, dev64)

    def depths_for(maps: Tensor, cols: np.ndarray) -> np.ndarray:
        values = np.empty(len(cols), dtype=np.int64)
        for start in range(0, len(cols), batch):
            sl = slice(start, start + batch)
            vols = torch.stack([_scatter(maps[:, c], mask) for c in cols[sl]])
            values[sl] = iid_subsample_depths(vols) + 1
            del vols
        return values

    first = min(8, idx.size)
    depths = list(depths_for(proj, idx[:first]))
    i = first - 1
    while True:
        if i > 6:
            tmp = np.asarray(depths[:i], dtype=float)
            if np.sum(tmp == np.round(np.median(tmp))) > 6:
                depths = depths[:i]
                break
        i += 1
        if i >= idx.size:
            break
        depths.append(int(depths_for(proj, idx[i : i + 1])[0]))
    depths_arr = np.asarray(depths, dtype=float)
    depth = int(np.round(np.median(depths_arr)))
    cap = int(np.floor((n_samples / n_t) ** (1 / 3)))
    depth = min(depth, cap)
    if subsample_depth is not None:
        if int(subsample_depth) < 1 or n_samples / subsample_depth**3 < 100:
            raise ValueError("subsample_depth must be >= 1 and keep >100 samples")
        depth = int(subsample_depth)
    n_eff = float(np.round(n_samples / depth**3))

    if depth != 1:
        row = torch.full(mask.shape, -1, dtype=torch.int64, device=x.device)
        row[mask] = torch.arange(n_samples, device=x.device)
        keep = row[::depth, ::depth, ::depth]
        sub = zscore_rows(x[keep[keep >= 0]])
        sub_evals, _ = _gram_eigh(sub)
        eig = (sub_evals / (sub.shape[0] - 1)).cpu().numpy()

    eig = eigenspectrum_adjust(eig, n_eff, eig.size)
    small = eig <= _EPS64
    if small.any():
        eig[small] = eig[eig >= _EPS64].min()
    aic, kic, mdl = information_criteria(eig, n_eff)
    n_aic, n_kic, n_mdl = _first_rise(aic), _first_rise(kic), _first_rise(mdl)

    # The PCA the components are taken from: sklearn PCA on the z-scored data, which
    # centres each time point across voxels.
    pca_evals, pca_evecs = _gram_eigh(x, center_columns=True)
    del x, proj
    ev = (pca_evals / (n_samples - 1)).cpu().numpy()
    ratio = ev / ev.sum()
    cum = np.cumsum(ratio)
    chosen = {"aic": n_aic, "kic": n_kic, "mdl": n_mdl}[criterion]
    return MapcaResult(
        n_components=chosen,
        criterion=criterion,
        n_aic=n_aic,
        n_kic=n_kic,
        n_mdl=n_mdl,
        n_varex_90=int(np.flatnonzero(cum >= 0.9)[0] + 1),
        n_varex_95=int(np.flatnonzero(cum >= 0.95)[0] + 1),
        aic=aic,
        kic=kic,
        mdl=mdl,
        subsample_depth=depth,
        subsample_depth_estimates=depths_arr,
        effective_samples=int(n_eff),
        explained_variance=ev,
        explained_variance_ratio=ratio,
        components=pca_evecs.cpu(),
    )
