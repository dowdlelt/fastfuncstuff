"""Connective-field models: each target vertex as a Gaussian pool of source-region activity.

Haak et al. 2013 (NeuroImage 66:376-384). A target time series is modelled as

    y(t) = beta * sum_v w(v) x_v(t),   w(v) = exp(-d(v, c)^2 / 2 sigma^2)

over the source vertices v, with d the geodesic distance along the source cortex.
The centre c and size sigma (mm of cortex) are found by grid search, scored by the
correlation of y with the pooled source. The centre inherits whatever the source
carries -- a V1 pRF position above all -- so topography transfers to the target
from data with no mapping stimulus at all.

The search is one GEMM per (centre chunk, target chunk): every candidate's pooled
source ``W @ S`` for all sizes at once, then its correlation with every target.
Only the best candidate per (target, size) is kept, so the full candidate x target
matrix never exists. Keeping the best per size, not just overall, gives the profile
over sigma that the sub-grid refinement interpolates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from tqdm.auto import tqdm

from fastfuncstuff.memory import bytes_per_centre_connective_field, get_available_memory

#: Pairs further apart than this many sigmas get zero weight: e^-4.5 = 1.1%.
TRUNCATE_SIGMAS = 3.0


def default_sigmas(lo: float = 0.5, hi: float = 20.0, n: int = 20) -> np.ndarray:
    """Log-spaced CF sizes in mm. The lower end is about one vertex of a FreeSurfer mesh."""
    return np.geomspace(lo, hi, n)


@dataclass
class ConnectiveFieldFit:
    """Best centre and size per target, and the correlation they reach."""

    centre: np.ndarray  # (n_targets,) row of the source the CF is centred on
    sigma: np.ndarray  # (n_targets,) mm, refined between grid sizes
    r: np.ndarray  # (n_targets,) correlation at the best grid candidate
    profile: np.ndarray  # (n_targets, n_sigmas) best r over centres at each size
    profile_centre: np.ndarray  # (n_targets, n_sigmas) the centre reaching it


def _standardise(x: torch.Tensor) -> torch.Tensor:
    """Rows to zero mean and unit norm, so a dot product is a correlation."""
    x = x - x.mean(dim=1, keepdim=True)
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return x / torch.where(norm > 0, norm, torch.ones_like(norm))


def _weights(d: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """``(n_sigmas, *d.shape)`` truncated Gaussian weights of geodesic distances ``d``."""
    s = sigmas.view(-1, *([1] * d.ndim))
    w = torch.exp(-(d.unsqueeze(0) ** 2) / (2 * s * s))
    return torch.where(d.unsqueeze(0) <= TRUNCATE_SIGMAS * s, w, torch.zeros_like(w))


def _refine_sigma(profile: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Peak of a parabola through the best grid size and its neighbours, in log sigma.

    The profile is r maximised over centres at each size, so this is a
    profile-likelihood refinement: no extra pass over the data. A peak on the grid's
    edge stays there -- extrapolating past the searched range is a guess.
    """
    k = profile.argmax(1)
    out = sigmas[k].astype(np.float64)
    inner = (k > 0) & (k < len(sigmas) - 1)
    if len(sigmas) < 3 or not inner.any():
        return out
    rows = np.flatnonzero(inner)
    ki = k[rows]
    ls = np.log(sigmas)
    x0, x1, x2 = ls[ki - 1], ls[ki], ls[ki + 1]
    y0, y1, y2 = profile[rows, ki - 1], profile[rows, ki], profile[rows, ki + 1]
    # Vertex of the parabola through three points with unequal spacing.
    num = (x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)
    den = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
    ok = np.abs(den) > 1e-12
    vertex = np.where(ok, x1 - 0.5 * num / np.where(ok, den, 1.0), x1)
    out[rows] = np.exp(np.clip(vertex, x0, x2))
    return out


def fit_connective_fields(
    source: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    distances: np.ndarray,
    sigmas: Sequence[float] | np.ndarray,
    *,
    source_group: np.ndarray | None = None,
    target_group: np.ndarray | None = None,
    centres: np.ndarray | None = None,
    device: torch.device | None = None,
    verbose: bool = True,
) -> ConnectiveFieldFit:
    """Grid-search a connective field for every target row.

    ``source`` (n_source, T) and ``target`` (n_targets, T) are time series with
    nuisance already removed; rows are standardised here. ``distances`` is the
    (n_source, n_source) geodesic matrix, ``inf`` where unreachable. A centre is only
    scored against targets of the same group (hemisphere) when groups are given:
    V2 in one hemisphere pools its own V1, not the other one's. ``centres`` limits
    the candidate centres to those source rows (default: all).
    """
    device = device or torch.device("cpu")
    sig = np.asarray(sigmas, np.float64)
    n_sig = len(sig)
    sig_t = torch.as_tensor(sig, dtype=torch.float32, device=device)
    s_all = _standardise(torch.as_tensor(source, dtype=torch.float32).to(device))
    y_all = _standardise(torch.as_tensor(target, dtype=torch.float32).to(device))
    n_s, n_time = s_all.shape
    n_t = y_all.shape[0]
    if distances.shape != (n_s, n_s):
        raise ValueError(f"distances are {distances.shape}, the source has {n_s} rows")
    sg = np.zeros(n_s, np.int64) if source_group is None else np.asarray(source_group)
    tg = np.zeros(n_t, np.int64) if target_group is None else np.asarray(target_group)
    cand = np.arange(n_s) if centres is None else np.asarray(centres, np.int64)

    profile = torch.full((n_t, n_sig), -torch.inf, device=device)
    profile_centre = torch.zeros((n_t, n_sig), dtype=torch.int64, device=device)
    avail = get_available_memory(device)
    groups = [g for g in np.unique(tg) if (sg[cand] == g).any()]
    total = sum(int((sg[cand] == g).sum()) for g in groups)
    bar = tqdm(
        total=total, desc="CF grid", unit="centre", leave=True, disable=not verbose or total < 512
    )
    for g in groups:
        s_rows = np.flatnonzero(sg == g)
        c_rows = cand[sg[cand] == g]
        t_rows = torch.as_tensor(np.flatnonzero(tg == g), device=device)
        s_g = s_all[torch.as_tensor(s_rows, device=device)]
        y_g = y_all[t_rows]
        n_tg = len(t_rows)
        t_chunk = min(n_tg, 65536)
        per_centre = bytes_per_centre_connective_field(len(s_rows), n_time, n_sig, t_chunk)
        c_chunk = int(max(1, min(len(c_rows), avail // max(per_centre, 1))))
        # Distances between this group's centres and its source rows only: the
        # other hemisphere's columns are all inf and would only widen the GEMM.
        d_g = distances[np.ix_(c_rows, s_rows)]
        for c0 in range(0, len(c_rows), c_chunk):
            d = torch.as_tensor(d_g[c0 : c0 + c_chunk], device=device)
            nc = d.shape[0]
            w = _weights(d, sig_t).reshape(n_sig * nc, len(s_rows))
            pooled = _standardise(w @ s_g)  # (n_sig * nc, T)
            del w
            ids = torch.as_tensor(c_rows[c0 : c0 + nc], device=device)
            for t0 in range(0, n_tg, t_chunk):
                r = (pooled @ y_g[t0 : t0 + t_chunk].T).view(n_sig, nc, -1)
                best, at = r.max(dim=1)  # (n_sig, tc)
                rows = t_rows[t0 : t0 + t_chunk]
                cur = profile[rows]
                better = best.T > cur
                profile[rows] = torch.where(better, best.T, cur)
                profile_centre[rows] = torch.where(better, ids[at].T, profile_centre[rows])
            bar.update(nc)
    bar.close()

    prof = profile.cpu().numpy()
    prof_c = profile_centre.cpu().numpy()
    covered = np.isfinite(prof).any(1)
    k = prof.argmax(1)
    rows = np.arange(n_t)
    sigma = np.where(covered, _refine_sigma(np.where(covered[:, None], prof, 0.0), sig), np.nan)
    return ConnectiveFieldFit(
        centre=np.where(covered, prof_c[rows, k], -1),
        sigma=sigma,
        r=np.where(covered, prof[rows, k], np.nan),
        profile=prof,
        profile_centre=prof_c,
    )


def pooled_source(
    source: torch.Tensor | np.ndarray,
    distances: np.ndarray,
    centre: np.ndarray,
    sigma: np.ndarray,
    *,
    device: torch.device | None = None,
    chunk: int = 4096,
) -> torch.Tensor:
    """``(n_targets, T)`` each target's source pooled by its CF, weights summing to one.

    In source units, so a fitted beta is a gain. Targets without a fit (centre < 0)
    get zeros.
    """
    device = device or torch.device("cpu")
    s = torch.as_tensor(source, dtype=torch.float32).to(device)
    n_t = len(centre)
    out = torch.zeros((n_t, s.shape[1]), dtype=torch.float32, device=device)
    for t0 in range(0, n_t, chunk):
        c = np.asarray(centre[t0 : t0 + chunk])
        ok = c >= 0
        if not ok.any():
            continue
        d = torch.as_tensor(distances[np.where(ok, c, 0)], device=device)
        sg = torch.as_tensor(np.where(ok, sigma[t0 : t0 + chunk], 1.0), dtype=torch.float32)
        w = _cf_weights(d, sg.to(device))
        w = w * torch.as_tensor(ok, device=device)[:, None]
        out[t0 : t0 + len(c)] = w @ s
    return out


def _cf_weights(d: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-row Gaussian weights normalised to sum to one (one sigma per row)."""
    s = sigma[:, None]
    w = torch.exp(-(d**2) / (2 * s * s))
    w = torch.where(d <= TRUNCATE_SIGMAS * s, w, torch.zeros_like(w))
    total = w.sum(1, keepdim=True)
    return w / torch.where(total > 0, total, torch.ones_like(total))


def inherit_source_maps(
    maps: np.ndarray,
    distances: np.ndarray,
    centre: np.ndarray,
    sigma: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """``(n_targets, k)`` source maps averaged under each target's CF.

    ``maps`` is (n_source, k), e.g. pRF x and y. ``weights`` (n_source,) down-weights
    unreliable source vertices -- the pRF variance explained -- so a CF straddling a
    noisy vertex does not inherit its position. Averaging under the Gaussian rather
    than reading the centre alone is what makes the inherited map smooth where the
    source map is noisy.
    """
    maps = np.asarray(maps, np.float64)
    maps = maps[:, None] if maps.ndim == 1 else maps
    out = np.full((len(centre), maps.shape[1]), np.nan)
    ok = centre >= 0
    if not ok.any():
        return out
    d = torch.as_tensor(distances[centre[ok]], dtype=torch.float64)
    w = _cf_weights(d, torch.as_tensor(sigma[ok], dtype=torch.float64)).numpy()
    if weights is not None:
        w = w * np.clip(np.asarray(weights, np.float64), 0, None)[None]
    total = w.sum(1, keepdims=True)
    valid = total[:, 0] > 0
    wn = w / np.where(total > 0, total, 1.0)
    found = np.where(valid[:, None], wn @ np.nan_to_num(maps), np.nan)
    out[ok] = found
    return out


def inherited_prf_size(
    x: np.ndarray,
    y: np.ndarray,
    prf_sigma: np.ndarray,
    distances: np.ndarray,
    centre: np.ndarray,
    sigma: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """The visual-field spread of a target's CF: its source pRFs pooled as a mixture.

    A weighted mixture of isotropic Gaussians (source pRFs at (x, y) with size
    sigma_prf) has per-axis variance sum w sigma_prf^2 + sum w (x - x_bar)^2. This
    returns the square root of the mean of the two axes' variances -- the pRF size
    the target would have if it pooled exactly its CF, to set beside a pRF fit of
    the target itself.
    """
    cols = np.c_[x, y, x**2, y**2, prf_sigma**2]
    m = inherit_source_maps(cols, distances, centre, sigma, weights)
    var_x = m[:, 2] - m[:, 0] ** 2
    var_y = m[:, 3] - m[:, 1] ** 2
    return np.sqrt(np.clip(m[:, 4] + 0.5 * (var_x + var_y), 0, None))
