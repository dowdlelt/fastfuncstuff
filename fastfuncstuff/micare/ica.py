"""ICA back ends for :mod:`fastfuncstuff.micare`.

All take the MA-PCA-reduced data ``(V, T)`` and return a z-scored ``(T, C)`` mixing
matrix, so the metrics and the decision tree never see which one ran.

* ``fastica``  -- tedana ``f_ica``: scikit-learn FastICA, reproduced start for start.
* ``robustica`` -- tedana ``r_ica``: robustica's DBSCAN consensus over many FastICA runs.
* ``melodic``  -- ffs's MELODIC-style FastICA (row-centred whitening, pow3), as
  ``ffs_ica`` runs it.
* ``infomax``  -- ffs's extended InfoMax (GIFT/EEGLAB ``runica``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.decomposition.ica import fastica_multi_restart
from fastfuncstuff.utils import linalg_device, widest_float_dtype

ICA_METHODS = ("fastica", "robustica", "melodic", "infomax")


@dataclass
class IcaFit:
    mixing: np.ndarray  # (T, C) z-scored, before metric sign flips
    seed: int
    n_iter: int  # for robustica, the most any run took
    converged: bool
    method: str = "fastica"
    #: robustica: runs that hit max_iter, mean index quality, per-run cluster labels
    n_nonconverged: int = 0
    index_quality: float | None = None
    labels: np.ndarray | None = None
    clustering: str | None = None


def _zscore_cols(m: np.ndarray) -> np.ndarray:
    return (m - m.mean(axis=0)) / m.std(axis=0)


def _sklearn_whiten(x: Tensor, n: int) -> tuple[Tensor, np.ndarray]:
    """scikit-learn's FastICA whitening of ``x`` (V samples x T features).

    Centre each feature over samples, take the left singular vectors of the (T, V)
    transpose with the sign convention ``u *= sign(u[0])``, and scale so the whitened
    rows have unit variance. Returns ``(X1 (n, V), K (n, T))``.

    ``X1`` comes back in float64 wherever the device has it. FastICA's trajectory is
    stable in float32 but its stopping test (``max |diag(W1 W^T)| - 1 < tol``) is not:
    a run whose float64 criterion dips under 1e-4 at iteration 83 can miss it in
    float32 and keep rotating within a near-degenerate pair until 112, landing on
    components that correlate 0.83 with scikit-learn's. robustica's 30 runs hit this
    on a bench run (2 of 30 on the CPU); float64 put every run on scikit-learn's.
    Metal has no float64, so there a run can still stop elsewhere.
    """
    x = x.to(widest_float_dtype(x.device))
    v = x.shape[0]
    xc = x - x.mean(dim=0, keepdim=True)
    g = plinalg.stable_mm(xc.T, xc)
    g64 = g.to(linalg_device(g.device)).to(torch.float64)
    evals, u = plinalg.eigh(0.5 * (g64 + g64.T))
    evals, u = evals.flip(0)[:n].clamp_min(1e-300), u.flip(1)[:, :n]
    u = u * torch.sign(u[0:1, :])
    k = (u / evals.sqrt()).T  # (n, T)
    x1 = (k.to(device=x.device, dtype=x.dtype) @ xc.T) * float(np.sqrt(v))
    return x1, k.cpu().numpy()


def _batch_from_seeds(
    x1: Tensor, n: int, seeds, fun: str, max_iter: int, tol: float, verbose: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FastICA from scikit-learn's start for each seed: ``RandomState(s).normal((n, n))``."""
    w0 = np.stack([np.random.RandomState(int(s)).normal(size=(n, n)) for s in seeds])
    # Chunked over runs by free memory: the (R, k, V) projection is the working set,
    # ~7 GB at 500 runs x 47 components x 78k voxels.
    w, n_iter, conv = fastica_multi_restart(
        x1,
        len(w0),
        n,
        fun=fun,
        max_iter=max_iter,
        tol=tol,
        verbose=verbose,
        w_init=torch.from_numpy(w0),
    )
    return w.cpu().to(torch.float64).numpy(), n_iter.cpu().numpy(), conv.cpu().numpy()


def sklearn_fastica(
    data: Tensor,
    n_components: int,
    seed: int = 42,
    max_iter: int = 500,
    max_restart: int = 10,
    tol: float = 1e-4,
    fun: str = "logcosh",
    verbose: bool = False,
) -> IcaFit:
    """tedana ``f_ica``: sklearn FastICA (parallel, logcosh), reseeding on non-convergence.

    The starting matrices are numpy ``RandomState(seed).normal`` draws, exactly as
    scikit-learn makes them, so seed 42 here starts where tedana's seed 42 starts. The
    first seed runs alone; if it fails, every remaining seed runs as one batch and the
    first to converge (in seed order) is taken -- the answer tedana's sequential loop
    would reach, in one pass.
    """
    x1, k = _sklearn_whiten(data, n_components)
    w, n_iter, conv = _batch_from_seeds(x1, n_components, [seed], fun, max_iter, tol, verbose)
    chosen, it, ok = 0, int(n_iter[0]), bool(conv[0])
    if not ok and max_restart > 0:
        seeds = list(range(seed + 1, seed + 1 + max_restart))
        w, n_iter, conv = _batch_from_seeds(x1, n_components, seeds, fun, max_iter, tol, verbose)
        chosen = int(np.argmax(conv)) if conv.any() else len(seeds) - 1
        seed, it, ok = seeds[chosen], int(n_iter[chosen]), bool(conv[chosen])
    mixing = np.linalg.pinv(w[chosen] @ k)  # (T, n); the unit-variance rescale cancels
    return IcaFit(mixing=_zscore_cols(mixing), seed=seed, n_iter=it, converged=ok)


def _cluster_iq(y: np.ndarray, labels: np.ndarray) -> dict[int, float]:
    """robustica ``compute_iq`` on unit rows ``y``: mean cosine inside a cluster minus
    the mean cosine from it to everything else.

    Block means of ``y y^T`` are bilinear, so they come from member sums -- ``O(N C)``
    instead of the ``N x N`` similarity matrix (4.4 GB at 500 runs of 47).
    """
    total = y.sum(axis=0)
    out = {}
    for lab in np.unique(labels):
        inn = labels == lab
        n_in = int(inn.sum())
        s_in = y[inn].sum(axis=0)
        n_out = len(labels) - n_in
        avg_in = float(s_in @ s_in) / n_in**2
        avg_out = float(s_in @ (total - s_in)) / (n_in * n_out) if n_out else np.nan
        out[int(lab)] = avg_in - avg_out
    return out


def robustica(
    data: Tensor,
    n_components: int,
    seed: int = 42,
    n_runs: int = 30,
    max_iter: int = 500,
    tol: float = 1e-4,
    fun: str = "logcosh",
    verbose: bool = False,
) -> IcaFit:
    """tedana ``r_ica``: robustica consensus of ``n_runs`` FastICA decompositions.

    robustica runs scikit-learn FastICA from ``RandomState(seed).randint(0, 100 R, R)``,
    aligns every run's source signs to run 0, clusters the ``R x C`` sources with DBSCAN
    (euclidean, ``eps`` 0.5, ``min_samples`` R/2; AgglomerativeClustering into C
    clusters if DBSCAN finds fewer than two labels), orients each cluster on its first
    member's dominant tail and averages the member mixing columns. Clusters labelled
    -1 (outliers) are dropped, so fewer than C components can come back.

    Every run shares one whitening: a source is ``w K X^T`` where ``K X^T = V_n^T`` has
    orthonormal rows, so distances and correlations between the V-long sources are
    those between the unit unmixing rows ``w``. The clustering therefore runs on the
    ``(R C, C)`` stacked unmixing matrices -- the same answer robustica reaches on the
    ``(R C, V)`` sources. Only the C orientation checks need actual voxel values.
    """
    from sklearn.cluster import DBSCAN, AgglomerativeClustering

    n = n_components
    x1, k = _sklearn_whiten(data, n)
    seeds = np.random.RandomState(seed).randint(0, n_runs * 100, size=n_runs)
    w, n_iter, conv = _batch_from_seeds(x1, n, seeds, fun, max_iter, tol, verbose)

    rows = w.reshape(n_runs * n, n)
    rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    # robustica _infer_components_signs: each component of run r takes the sign of its
    # strongest correlation with run 0's components.
    signs = np.ones(n_runs * n)
    w0 = rows[:n]
    for r in range(1, n_runs):
        corr = w0 @ rows[r * n : (r + 1) * n].T  # (run-0 comp, run-r comp)
        best = np.abs(corr).argmax(axis=0)
        signs[r * n : (r + 1) * n] = np.sign(corr[best, np.arange(n)])
    y = rows * signs[:, None]

    labels = DBSCAN(eps=0.5, min_samples=int(n_runs * 0.5)).fit(y).labels_
    method = "DBSCAN"
    if np.unique(labels).size < 2:
        # robustica's evaluate_clustering (silhouette) raises below two labels; tedana
        # then reruns the identical decompositions with agglomerative clustering.
        labels = AgglomerativeClustering(n_clusters=n).fit(y).labels_
        method = "AgglomerativeClustering"

    # Per-run mixing (sklearn mixing_ = pinv(W K)), signed like the sources.
    # sklearn's mixing_ = pinv(W K) = pinv(K) W^-1: K has full row rank, W is square.
    a_all = np.concatenate(list(np.linalg.pinv(k) @ np.linalg.inv(w)), axis=1) * signs
    x1n = x1 / float(np.sqrt(x1.shape[1]))  # sklearn's unscaled sources: S = w (K X^T)
    orientation = np.ones(n_runs * n)
    centroids = []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        first = torch.from_numpy(y[idx[0]]).to(device=x1.device, dtype=x1.dtype)
        s0 = first @ x1n
        flip = bool(s0.min().abs() > s0.max())
        ori = np.where(y[idx] @ y[idx[0]] > 0, 1.0, -1.0)
        ori[0] = 1.0
        if flip:
            ori = -ori
        orientation[idx] = ori
        if lab >= 0:
            centroids.append((a_all[:, idx] * ori).mean(axis=1))
    if not centroids:
        raise ValueError("robustica: every source was an outlier; no components left")
    mixing = _zscore_cols(np.stack(centroids, axis=1))

    # The index quality can differ from robustica's in the 5th digit: outliers sharing a
    # run with the outlier "cluster"'s first member are exactly orthogonal to it, so
    # robustica's pearsonr(...) > 0 orients them by rounding noise. It is QC only; the
    # outliers never reach the mixing matrix.
    iq = _cluster_iq(y * orientation[:, None], labels)
    index_quality = float(np.mean([v for lab, v in iq.items() if lab >= 0]))
    n_bad = int((~conv.astype(bool)).sum())
    return IcaFit(
        mixing=mixing,
        seed=seed,
        n_iter=int(n_iter.max()),
        converged=n_bad == 0,
        method="robustica",
        n_nonconverged=n_bad,
        index_quality=index_quality,
        labels=labels,
        clustering=method,
    )


def ffs_ica(
    data: Tensor,
    n_components: int,
    method: str,
    seed: int = 42,
    max_iter: int = 500,
    tol: float | None = None,
    fun: str = "pow3",
) -> IcaFit:
    """``ffs_ica``'s own estimators on the reduced data: ``melodic`` FastICA or ``infomax``.

    Both whiten MELODIC-style (temporal demean, row-centred covariance) to
    ``n_components``, which on MA-PCA-reduced data is its full rank.
    """
    from fastfuncstuff.decomposition.ica import FastICA, InfoMaxICA

    x = data.T.contiguous()  # (T, V): spatial ICA
    ica: FastICA | InfoMaxICA
    if method == "melodic":
        ica = FastICA(
            n_components=n_components,
            pca_components=n_components,
            max_iter=max_iter,
            tol=5e-5 if tol is None else tol,
            fun=fun,
            random_state=seed,
            device=data.device,
            verbose=False,
        )
    elif method == "infomax":
        ica = InfoMaxICA(
            n_components=n_components,
            pca_components=n_components,
            max_iter=max_iter,
            random_state=seed,
            device=data.device,
            verbose=False,
            **({} if tol is None else {"tol": tol}),
        )
    else:
        raise ValueError(f"unknown ffs ICA method {method!r}")
    ica.fit(x)
    assert ica.mixing_ is not None and ica.n_iter_ is not None
    mixing = ica.mixing_.cpu().to(torch.float64).numpy()
    return IcaFit(
        mixing=_zscore_cols(mixing),
        seed=seed,
        n_iter=int(ica.n_iter_),
        converged=int(ica.n_iter_) < max_iter,
        method=method,
    )
