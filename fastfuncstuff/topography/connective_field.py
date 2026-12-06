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
    return _unit_rows_(x)


def _unit_rows_(x: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return x.div_(torch.where(norm > 0, norm, torch.ones_like(norm)))


def _standardised_copy(x, columns, device: torch.device) -> torch.Tensor:
    """One standardised float32 copy of ``x[:, columns]`` on ``device``, never more.

    A whole-cortex target set is ~2 GB on the device; slicing, moving and
    standardising out of place would hold three or four of it at once.
    """
    x = torch.as_tensor(x, dtype=torch.float32)
    if columns is not None:
        x = x[:, torch.as_tensor(columns, device=x.device)]  # a copy
        x = x.to(device)
    else:
        moved = x.to(device)
        x = moved.clone() if moved.data_ptr() == x.data_ptr() else moved
    x.sub_(x.mean(dim=1, keepdim=True))
    return _unit_rows_(x)


def _rows(t: torch.Tensor, rows: np.ndarray) -> torch.Tensor:
    """``t[rows]``, as a view when the rows are one contiguous run (no copy)."""
    if len(rows) and rows[-1] - rows[0] + 1 == len(rows):
        return t[int(rows[0]) : int(rows[-1]) + 1]
    return t[torch.as_tensor(rows, device=t.device)]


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
    if len(sigmas) >= 3:
        # A neighbour with no admissible centre (-inf, all excluded) has no parabola.
        kk = np.clip(k, 1, len(sigmas) - 2)
        rr = np.arange(len(k))
        inner &= np.isfinite(profile[rr, kk - 1]) & np.isfinite(profile[rr, kk + 1])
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
    columns: np.ndarray | None = None,
    device: torch.device | None = None,
    verbose: bool = True,
    target_positions: np.ndarray | None = None,
    exclude_radius: float = 0.0,
) -> ConnectiveFieldFit:
    """Grid-search a connective field for every target row.

    ``source`` (n_source, T) and ``target`` (n_targets, T) are time series with
    nuisance already removed; rows are standardised here. ``distances`` is the
    (n_source, n_source) geodesic matrix, ``inf`` where unreachable. A centre is only
    scored against targets of the same group (hemisphere) when groups are given:
    V2 in one hemisphere pools its own V1, not the other one's. ``centres`` limits
    the candidate centres to those source rows (default: all); ``columns`` limits
    the fit to those timepoints (a cross-validation fold's training runs).

    ``distances`` may instead be a :class:`HeatPooling`, which pools every centre
    at once by diffusion and never forms the distance matrix (whole-hemisphere
    sources). Only then can ``exclude_radius`` (mm) bar a target from centres
    nearer than ``exclude_radius + 3 sigma`` to it, measured straight through
    ``target_positions`` -- through the volume, as the data were sampled, so the
    two banks of a sulcus that share voxels exclude each other too. A target
    group of -1 (subcortex) is scored against every group's centres.
    """
    device = device or torch.device("cpu")
    from fastfuncstuff.topography.heat_pooling import HeatPooling

    if isinstance(distances, HeatPooling):
        return _fit_heat(distances, source, target, np.asarray(sigmas, np.float64),
                         source_group=source_group, target_group=target_group, centres=centres,
                         columns=columns, device=device, verbose=verbose,
                         target_positions=target_positions,
                         exclude_radius=exclude_radius)  # fmt: skip
    if exclude_radius > 0:
        raise ValueError("exclude_radius needs heat pooling")
    sig = np.asarray(sigmas, np.float64)
    n_sig = len(sig)
    sig_t = torch.as_tensor(sig, dtype=torch.float32, device=device)
    s_all = _standardised_copy(source, columns, device)
    y_all = _standardised_copy(target, columns, device)
    n_s, n_time = s_all.shape
    n_t = y_all.shape[0]
    if distances.shape != (n_s, n_s):
        raise ValueError(f"distances are {distances.shape}, the source has {n_s} rows")
    sg = np.zeros(n_s, np.int64) if source_group is None else np.asarray(source_group)
    tg = np.zeros(n_t, np.int64) if target_group is None else np.asarray(target_group)
    cand = np.arange(n_s) if centres is None else np.asarray(centres, np.int64)

    profile = torch.full((n_t, n_sig), -torch.inf, device=device)
    profile_centre = torch.zeros((n_t, n_sig), dtype=torch.int64, device=device)
    groups = [g for g in np.unique(tg) if (sg[cand] == g).any()]
    total = sum(int((sg[cand] == g).sum()) for g in groups)
    bar = tqdm(
        total=total, desc="CF grid", unit="centre", leave=True, disable=not verbose or total < 512
    )
    for g in groups:
        s_rows = np.flatnonzero(sg == g)
        c_rows = cand[sg[cand] == g]
        t_np = np.flatnonzero(tg == g)
        t_rows = torch.as_tensor(t_np, device=device)
        s_g = _rows(s_all, s_rows)
        y_g = _rows(y_all, t_np)
        n_tg = len(t_np)
        t_chunk = min(n_tg, 65536)
        avail = get_available_memory(device)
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
    return _finish(profile, profile_centre, sig)


def _finish(profile: torch.Tensor, profile_centre: torch.Tensor, sig: np.ndarray):
    """Best size per target from the per-size profile, refined between grid points."""
    n_t = profile.shape[0]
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


def _fit_heat(pool, source, target, sig, *, source_group, target_group, centres, columns,
              device, verbose, target_positions, exclude_radius):  # fmt: skip
    """The grid search of :func:`fit_connective_fields` over heat-pooled centres.

    One level per size: the source smoothed to sigma_j, standardised, and every
    target block correlated with every admissible centre in one GEMM, keeping the
    best centre. The (targets x centres) scores are only ever one block deep.
    """
    src = torch.as_tensor(source, dtype=torch.float32)
    pool.bind(src)
    y_all = _standardised_copy(target, columns, device)
    n_s = src.shape[0]
    n_t, n_sig = y_all.shape[0], len(sig)
    if pool.shape[0] != n_s:
        raise ValueError(f"heat pooling has {pool.shape[0]} source rows, the source {n_s}")
    sg = np.zeros(n_s, np.int64) if source_group is None else np.asarray(source_group)
    tg = np.zeros(n_t, np.int64) if target_group is None else np.asarray(target_group)
    cand = np.arange(n_s) if centres is None else np.asarray(centres, np.int64)
    excl = exclude_radius > 0
    if excl and target_positions is None:
        raise ValueError("exclude_radius needs target_positions")
    tpos = torch.as_tensor(target_positions, dtype=torch.float32, device=device) if excl else None
    cpos_all = torch.as_tensor(pool.positions, dtype=torch.float32, device=device)
    plan = []
    for g in np.unique(sg[cand]):
        c_rows = cand[sg[cand] == g]
        t_rows = np.flatnonzero((tg == g) | (tg < 0))
        if len(t_rows):
            plan.append(
                (torch.as_tensor(c_rows, device=device), torch.as_tensor(t_rows, device=device))
            )
    profile = torch.full((n_t, n_sig), -torch.inf, device=device)
    profile_centre = torch.zeros((n_t, n_sig), dtype=torch.int64, device=device)
    total = n_sig * sum(len(t) for _, t in plan)
    bar = tqdm(total=total, desc="CF heat grid", unit="target", leave=True,
               disable=not verbose or total < 4096)  # fmt: skip
    for j, level in pool.levels(src, columns):
        p = _standardise(level)
        del level
        radius = exclude_radius + TRUNCATE_SIGMAS * float(sig[j])
        for c_rows, t_rows in plan:
            pc = p[c_rows]
            cpos = cpos_all[c_rows]
            nc = len(c_rows)
            # scores, distances and the mask: ~12 bytes per (target, centre)
            avail = get_available_memory(device)
            tc = int(max(64, min(len(t_rows), avail // (2 * 12 * max(nc, 1)))))
            for t0 in range(0, len(t_rows), tc):
                rows = t_rows[t0 : t0 + tc]
                r = y_all[rows] @ pc.T
                if excl:
                    assert tpos is not None
                    r.masked_fill_(torch.cdist(tpos[rows], cpos) < radius, -torch.inf)
                best, at = r.max(dim=1)
                del r
                cur = profile[rows, j]
                better = best > cur
                profile[rows, j] = torch.where(better, best, cur)
                profile_centre[rows, j] = torch.where(better, c_rows[at], profile_centre[rows, j])
                bar.update(len(rows))
            del pc
        del p
    bar.close()
    return _finish(profile, profile_centre, sig)


def pooled_source(
    source: torch.Tensor | np.ndarray,
    distances: np.ndarray,
    centre: np.ndarray,
    sigma: np.ndarray,
    *,
    device: torch.device | None = None,
    chunk: int = 4096,
    columns: np.ndarray | None = None,
) -> torch.Tensor:
    """``(n_targets, T)`` each target's source pooled by its CF, weights summing to one.

    In source units, so a fitted beta is a gain. Targets without a fit (centre < 0)
    get zeros. ``columns`` selects timepoints (heat pooling reads them from its
    bound levels rather than smoothing a copy).
    """
    device = device or torch.device("cpu")
    from fastfuncstuff.topography.heat_pooling import HeatPooling

    if isinstance(distances, HeatPooling):
        src = torch.as_tensor(source, dtype=torch.float32)
        return distances.pooled(src, centre, sigma, columns=columns)
    s = torch.as_tensor(source, dtype=torch.float32)
    if columns is not None:
        s = s[:, torch.as_tensor(columns, device=s.device)]
    s = s.to(device)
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
    from fastfuncstuff.topography.heat_pooling import HeatPooling

    if isinstance(distances, HeatPooling):
        # Weighted mean under the kernel: pool w * map and w, then divide.
        w = (
            np.ones(len(maps))
            if weights is None
            else np.clip(np.asarray(weights, np.float64), 0, None)
        )
        stack = np.c_[w[:, None] * np.nan_to_num(maps), w]
        pooled = distances.pooled(torch.as_tensor(stack, dtype=torch.float32), centre[ok],
                                  sigma[ok]).cpu().double().numpy()  # fmt: skip
        den = pooled[:, -1:]
        out[ok] = np.where(den > 0, pooled[:, :-1] / np.where(den > 0, den, 1.0), np.nan)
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


@dataclass
class HeldOut:
    """Out-of-sample quality of the CF model, over every held-out fold."""

    r2: np.ndarray  # (n_targets,) 1 - SS_res / SS_tot of the pooled source, gain from training
    r: np.ndarray  # (n_targets,) correlation of the held-out prediction with the data


def run_folds(run_starts: Sequence[int], n_time: int, scheme: str) -> list[np.ndarray]:
    """Held-out timepoint indices per fold: ``loro`` (one run each) or ``halves`` (odd/even runs)."""
    ends = [*run_starts[1:], n_time]
    runs = [np.arange(a, b) for a, b in zip(run_starts, ends, strict=True)]
    if len(runs) < 2 or scheme == "none":
        return []
    if scheme == "loro":
        return runs
    if scheme == "halves":
        return [np.concatenate(runs[0::2]), np.concatenate(runs[1::2])]
    raise ValueError(f"unknown cross-validation scheme {scheme!r}")


def _target_chunk(n_time: int, device: torch.device) -> int:
    """Targets per streamed block: pooled source, data, prediction and products (float32)."""
    return int(max(256, get_available_memory(device) // (4 * 6 * max(n_time, 1))))


def fit_gains(
    source: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    distances: np.ndarray,
    centre: np.ndarray,
    sigma: np.ndarray,
    *,
    columns: np.ndarray | None = None,
    device: torch.device | None = None,
) -> np.ndarray:
    """Least-squares gain of each target on its pooled source, streamed over targets."""
    device = device or torch.device("cpu")
    src = torch.as_tensor(source, dtype=torch.float32)
    tgt = torch.as_tensor(target, dtype=torch.float32)
    n_t = tgt.shape[0]
    out = np.full(n_t, np.nan)
    step = _target_chunk(src.shape[1] if columns is None else len(columns), device)
    for t0 in range(0, n_t, step):
        t1 = min(n_t, t0 + step)
        p = pooled_source(src, distances, centre[t0:t1], sigma[t0:t1], device=device,
                          columns=columns)  # fmt: skip
        y = tgt[t0:t1]
        if columns is not None:
            y = y[:, torch.as_tensor(columns, device=y.device)]
        y = y.to(device)
        pp = (p * p).sum(1)
        g = (p * y).sum(1) / pp.clamp_min(torch.finfo(p.dtype).tiny)
        out[t0:t1] = torch.where(pp > 0, g, torch.nan).cpu().numpy()
    return out


def cross_validate_connective_fields(
    source: torch.Tensor,
    target: torch.Tensor,
    distances: np.ndarray,
    sigmas: Sequence[float] | np.ndarray,
    folds: list[np.ndarray],
    *,
    device: torch.device | None = None,
    verbose: bool = True,
    **fit_kwargs,
) -> HeldOut:
    """Refit on all runs but one fold, predict the fold, pool the errors.

    Fold-local throughout: the grid search, the size refinement and the gain all
    see only the training runs. Nuisance must already have been removed run by run,
    which is fold-safe because each run's projection uses only that run. The
    held-out pass streams targets in blocks, so a whole-cortex target set never
    needs more than the one standardised copy the grid search holds.
    """
    device = device or torch.device("cpu")
    n_t, n_time = target.shape
    acc = {k: np.zeros(n_t) for k in ("res", "tot", "xy", "xx", "yy")}
    for k, test in enumerate(folds):
        train = np.setdiff1d(np.arange(n_time), test)
        fit = fit_connective_fields(
            source, target, distances, sigmas, columns=train, device=device, verbose=False,
            **fit_kwargs,
        )  # fmt: skip
        gain = fit_gains(
            source, target, distances, fit.centre, fit.sigma, columns=train, device=device
        )
        step = _target_chunk(len(test), device)
        for t0 in range(0, n_t, step):
            t1 = min(n_t, t0 + step)
            g = torch.as_tensor(np.nan_to_num(gain[t0:t1]), dtype=torch.float32, device=device)
            pred = g[:, None] * pooled_source(
                source, distances, fit.centre[t0:t1], fit.sigma[t0:t1], device=device,
                columns=test,
            )  # fmt: skip
            y = target[t0:t1][:, torch.as_tensor(test, device=target.device)].to(device)
            for key, val in (
                ("res", ((y - pred) ** 2).sum(1)),
                ("tot", (y * y).sum(1)),
                ("xy", (pred * y).sum(1)),
                ("xx", (pred * pred).sum(1)),
                ("yy", (y * y).sum(1)),
            ):
                acc[key][t0:t1] += val.cpu().double().numpy()
        if verbose:
            print(f"  CV fold {k + 1}/{len(folds)} done")
    # Data are mean-free within each run after the nuisance projection, so these
    # uncentred sums are the centred ones.
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1 - acc["res"] / acc["tot"]
        r = acc["xy"] / np.sqrt(acc["xx"] * acc["yy"])
    bad = acc["tot"] <= 0
    r2[bad] = np.nan
    r[bad] = np.nan
    return HeldOut(r2=r2, r=r)


@dataclass
class FactorComparison:
    """One factor's levels: a CF per level, and tests between every pair of levels.

    Pair arrays are ``(n_pairs, n_targets)`` in the order of ``pairs`` (level values,
    ``a < b``); each difference is level b minus level a. The ``any_*`` p-values test
    whether the levels differ at all (``None`` with two levels, where the pair is it).
    """

    name: str
    levels: list[int]
    fits: list[ConnectiveFieldFit]
    pairs: list[tuple[int, int]]
    log_sigma_ratio: np.ndarray  # log(sigma_b / sigma_a)
    centre_shift: np.ndarray  # mm between the two centres, straight line
    r_change: np.ndarray  # r_b - r_a
    p_sigma: np.ndarray  # two-sided
    p_shift: np.ndarray
    p_r: np.ndarray  # two-sided
    p_any_sigma: np.ndarray | None
    p_any_shift: np.ndarray | None
    p_any_r: np.ndarray | None
    test: str  # "permutation", "exact" (every relabelling) or "runs" (run replicates)
    n_null: int  # relabellings in the null; 0 for "runs"
    min_p: float  # the smallest p the test can give


def condition_blocks(
    labels: np.ndarray, run_starts: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blocks of per-timepoint labels: maximal stretches of one label within a run.

    ``labels`` is (T,) or (T, n_factors); a block ends wherever any factor changes.
    Returns ``(block_of, block_label, block_position)``: each timepoint's block (-1
    where every factor is 0, excluded), each block's labels -- (n_blocks,) or
    (n_blocks, n_factors) as given -- and its position within its run (the k-th
    block of the run, counting left-out stretches too).
    """
    labels = np.asarray(labels, np.int64)
    lab2 = labels.reshape(len(labels), -1)
    edges = np.zeros(len(lab2), bool)
    edges[0] = True
    edges[1:] = (lab2[1:] != lab2[:-1]).any(1)
    edges[np.asarray(run_starts, np.int64)] = True
    block = np.cumsum(edges) - 1
    first = np.flatnonzero(edges)
    lab = lab2[first]
    run_of = np.searchsorted(np.asarray(run_starts, np.int64), first, side="right") - 1
    position = np.arange(len(first)) - np.searchsorted(run_of, run_of, side="left")
    keep = (lab != 0).any(1)
    renum = np.full(len(lab), -1, np.int64)
    renum[keep] = np.arange(int(keep.sum()))
    lab = lab[keep] if labels.ndim > 1 else lab[keep, 0]
    return renum[block], lab, position[keep]


def _multiset_permutations(items: np.ndarray):
    """Every distinct ordering of ``items`` (repeated values give one ordering each)."""
    values, counts = np.unique(items, return_counts=True)
    out = np.empty(len(items), items.dtype)

    def rec(i):
        if i == len(items):
            yield out.copy()
            return
        for k in range(len(values)):
            if counts[k]:
                counts[k] -= 1
                out[i] = values[k]
                yield from rec(i + 1)
                counts[k] += 1

    yield from rec(0)


def _n_relabellings(labels: np.ndarray, strata: np.ndarray) -> int:
    from math import factorial

    n = 1
    for s in np.unique(strata):
        _, counts = np.unique(labels[strata == s], return_counts=True)
        m = factorial(int(counts.sum()))
        for c in counts:
            m //= factorial(int(c))
        n *= m
    return n


def _relabellings(labels, strata, n_perm, rng):
    """``(exact, iterator)``: every distinct relabelling within strata when there are
    no more than ``n_perm`` of them (the observed one included), else ``n_perm``
    random ones."""
    from itertools import product

    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    if _n_relabellings(labels, strata) <= n_perm:

        def every():
            for combo in product(*(list(_multiset_permutations(labels[g])) for g in groups)):
                out = labels.copy()
                for g, lab in zip(groups, combo, strict=True):
                    out[g] = lab
                yield out

        return True, every()

    def random():
        for _ in range(n_perm):
            out = labels.copy()
            for g in groups:
                out[g] = labels[rng.permutation(g)]
            yield out

    return False, random()


def _spread(values: np.ndarray) -> np.ndarray:
    """Per-target spread of (K, n_targets) values, or of (K, n_targets, 3) points:
    the mean distance of each level's value to their mean."""
    if values.ndim == 2:
        values = values[..., None]
    return np.linalg.norm(values - values.mean(0), axis=-1).mean(0)


def compare_conditions(
    source: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    distances,
    sigmas: Sequence[float] | np.ndarray,
    labels: np.ndarray,
    run_starts: Sequence[int],
    source_positions: np.ndarray,
    *,
    names: Sequence[str] | None = None,
    n_perm: int = 200,
    seed: int = 0,
    exchange: str = "blocks",
    test: str = "permutation",
    device: torch.device | None = None,
    verbose: bool = True,
    **fit_kwargs,
) -> list[FactorComparison]:
    """Does a target's CF differ between the levels of a condition, within one dataset?

    ``labels`` is (T,) for one factor or (T, n_factors), one column per factor
    (stimulus category, the question asked, ...): positive integers name the levels,
    0 leaves a timepoint out of that factor. Each level's CF is fitted on its own
    timepoints, pooled over the other factors' levels, and every pair of levels is
    compared from those fits.

    ``test="permutation"``: the null shuffles a factor's labels between blocks (the
    stretches of one joint label within a run) and refits, so it keeps the blocks'
    own autocorrelation and lengths. A block only trades with blocks at the same
    levels of every other factor, so their composition stays fixed and cannot
    masquerade as this factor's effect. ``exchange="position"`` further restricts
    trades to blocks at the same position within their runs: exact when every run
    shows the same stimulus sequence, where a free shuffle also mixes stimulus
    content and turns conservative (ds003787 bars, stimulus-balanced pseudo-
    conditions: 2.4% at p <= 0.05). When the strata allow no more than ``n_perm``
    distinct relabellings, all of them are used (an exact test, observed included,
    p = #(null >= observed) / n); otherwise p = ``(1 + #exceed) / (1 + n_perm)``.
    Each relabelling costs one grid fit per level, served from heat pooling's cached
    levels.

    ``test="runs"``: run replicates, for designs where a level fills whole runs and
    so leaves too few blocks to permute (three runs against three: 20 relabellings,
    10 distinct |differences|, p >= 0.1). Each run's CF is fitted per level, and the
    runs are the samples: Welch's t on log sigma and on Fisher-z r, Hotelling's T^2
    on the centres in their tangent plane, and one-way ANOVAs across levels. Single-
    run fits are noisier than pooled ones, which these tests account for; the maps'
    effect sizes come from the pooled fits.
    """
    device = device or torch.device("cpu")
    labels = np.asarray(labels, np.int64)
    lab2 = labels.reshape(len(labels), -1)
    n_fac = lab2.shape[1]
    names = list(names) if names is not None else (["cond"] if n_fac == 1 else
                                                   [f"f{i + 1}" for i in range(n_fac)])  # fmt: skip
    if len(names) != n_fac:
        raise ValueError(f"{len(names)} names for {n_fac} factors")
    if exchange not in ("blocks", "position"):
        raise ValueError(f"exchange must be 'blocks' or 'position', got {exchange!r}")
    if test not in ("permutation", "runs"):
        raise ValueError(f"test must be 'permutation' or 'runs', got {test!r}")
    if (lab2 < 0).any():
        raise ValueError("condition labels must be >= 0 (0 = left out)")
    pos = np.asarray(source_positions, np.float64)
    block_of, block_lab, block_pos = condition_blocks(lab2, run_starts)
    starts = np.asarray(run_starts, np.int64)
    run_of_t = np.searchsorted(starts, np.arange(len(lab2)), side="right") - 1

    def fit_on(mask):
        return fit_connective_fields(source, target, distances, sigmas, device=device,
                                     verbose=False, columns=np.flatnonzero(mask),
                                     **fit_kwargs)  # fmt: skip

    def centres_xyz(fits):
        out = np.full((len(fits), len(fits[0].r), pos.shape[1]), np.nan)
        for i, f in enumerate(fits):
            ok = f.centre >= 0
            out[i, ok] = pos[f.centre[ok]]
        return out

    results = []
    for fi, name in enumerate(names):
        levels = sorted(int(v) for v in np.unique(lab2[:, fi]) if v != 0)
        if len(levels) < 2:
            raise ValueError(f"factor {name!r} needs two or more levels, got {levels}")
        pairs = [(a, b) for i, a in enumerate(levels) for b in levels[i + 1 :]]
        # This factor's blocks: those where it is not 0. They trade only within the
        # other factors' levels (and position, if asked).
        use = block_lab[:, fi] != 0
        flab = block_lab[use, fi]
        others = np.delete(block_lab[use], fi, axis=1)
        if exchange == "position":
            others = np.c_[others, block_pos[use]]
        strata = np.unique(others, axis=0, return_inverse=True)[1].ravel() if others.size else \
            np.zeros(len(flab), np.int64)  # fmt: skip
        bmap = np.full(max(len(block_lab), 1), -1, np.int64)
        bmap[np.flatnonzero(use)] = np.arange(int(use.sum()))
        t_block = np.where(block_of >= 0, bmap[np.maximum(block_of, 0)], -1)

        def per_level(blabel, t_block=t_block, levels=levels):
            per_t = np.where(t_block >= 0, blabel[np.maximum(t_block, 0)], 0)
            return [fit_on(per_t == lv) for lv in levels]

        def stats(fits, pairs=pairs, levels=levels):
            ix = {lv: i for i, lv in enumerate(levels)}
            ls = np.log(np.stack([f.sigma for f in fits]))
            rr = np.stack([f.r for f in fits])
            xyz = centres_xyz(fits)
            ia = [ix[a] for a, _ in pairs]
            ib = [ix[b] for _, b in pairs]
            pair = (ls[ib] - ls[ia], np.linalg.norm(xyz[ib] - xyz[ia], axis=-1), rr[ib] - rr[ia])
            return pair, (_spread(ls), _spread(xyz), _spread(rr))

        obs = per_level(flab)
        (d_sig, d_shift, d_r), (a_sig, a_shift, a_r) = stats(obs)
        bad = ~np.isfinite(d_shift)
        if test == "runs":
            p_pair, p_any = _run_replicate_tests(
                fit_on, lab2[:, fi], run_of_t, levels, pairs, centres_xyz, _grid_variance(pos)
            )
            kind, n_null, min_p = "runs", 0, 0.0
        else:
            for lv in levels:
                if int((flab == lv).sum()) < 2:
                    raise ValueError(f"factor {name!r} level {lv} needs at least two blocks "
                                     "to permute (or use the run-replicate test)")  # fmt: skip
            if all(len(set(flab[strata == s])) < 2 for s in np.unique(strata)):
                raise ValueError(f"factor {name!r}: no stratum holds two levels; nothing "
                                 "to exchange")  # fmt: skip
            exact, perms = _relabellings(flab, strata, n_perm, np.random.default_rng(seed + fi))
            exceed = np.zeros((3,) + d_r.shape)
            exceed_any = np.zeros((3,) + a_r.shape)
            n_null = 0
            total = _n_relabellings(flab, strata) if exact else n_perm
            for lab_null in tqdm(perms, total=total, desc=f"CF {name} null", leave=True,
                                 disable=not verbose or total < 2):  # fmt: skip
                (n_sig, n_shift, n_r), (m_sig, m_shift, m_r) = stats(per_level(lab_null))
                with np.errstate(invalid="ignore"):
                    exceed[0] += np.abs(n_sig) >= np.abs(d_sig)
                    exceed[1] += n_shift >= d_shift
                    exceed[2] += np.abs(n_r) >= np.abs(d_r)
                    exceed_any[0] += m_sig >= a_sig
                    exceed_any[1] += m_shift >= a_shift
                    exceed_any[2] += m_r >= a_r
                n_null += 1
            if exact:  # the observed labelling is one of the relabellings
                p_pair, p_any = exceed / n_null, exceed_any / n_null
                kind, min_p = "exact", 1.0 / n_null
            else:
                p_pair, p_any = (1 + exceed) / (1 + n_null), (1 + exceed_any) / (1 + n_null)
                kind, min_p = "permutation", 1.0 / (1 + n_null)
        p_pair = np.asarray(p_pair, np.float64)
        p_pair[:, bad] = np.nan
        two = len(levels) == 2
        results.append(FactorComparison(
            name=name, levels=levels, fits=obs, pairs=pairs,
            log_sigma_ratio=d_sig, centre_shift=d_shift, r_change=d_r,
            p_sigma=p_pair[0], p_shift=p_pair[1], p_r=p_pair[2],
            p_any_sigma=None if two else p_any[0], p_any_shift=None if two else p_any[1],
            p_any_r=None if two else p_any[2], test=kind, n_null=n_null, min_p=min_p,
        ))  # fmt: skip
    return results


def _run_replicate_tests(fit_on, flab_t, run_of_t, levels, pairs, centres_xyz, floor):
    """Per-run fits per level, then runs as samples: Welch t, Hotelling T^2, ANOVA."""
    from scipy import stats as st

    reps = {}
    for lv in levels:
        runs = [r for r in np.unique(run_of_t) if ((run_of_t == r) & (flab_t == lv)).any()]
        if len(runs) < 2:
            raise ValueError(f"level {lv} is in {len(runs)} run(s); the run-replicate "
                             "test needs two or more")  # fmt: skip
        fits = [fit_on((run_of_t == r) & (flab_t == lv)) for r in runs]
        reps[lv] = (np.log(np.stack([f.sigma for f in fits])),
                    np.arctanh(np.clip(np.stack([f.r for f in fits]), -0.999999, 0.999999)),
                    centres_xyz(fits))  # fmt: skip
    n_t = reps[levels[0]][0].shape[1]
    p = np.full((3, len(pairs), n_t), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, (a, b) in enumerate(pairs):
            for m in (0, 1):
                p[2 * m, k] = st.ttest_ind(reps[a][m], reps[b][m], axis=0, equal_var=False).pvalue
            p[1, k] = _hotelling_tangent(reps[a][2], reps[b][2], floor)
        p_any = np.full((3, n_t), np.nan)
        if len(levels) > 2:
            for m in (0, 1):
                p_any[2 * m] = st.f_oneway(*(reps[lv][m] for lv in levels), axis=0).pvalue
    return p, p_any


def _grid_variance(pos: np.ndarray) -> float:
    """Variance of rounding to the source mesh, h^2 / 12 for vertex spacing h."""
    from scipy.spatial import KDTree

    if len(pos) < 2:
        return 1.0
    dist = KDTree(pos).query(pos, k=2)[0][:, 1]
    return float(np.median(dist) ** 2 / 12.0)


def _hotelling_tangent(xa: np.ndarray, xb: np.ndarray, floor: float) -> np.ndarray:
    """Two-sample Hotelling T^2 p per target, for (n, n_targets, 3) centre positions.

    The centres lie on a surface, so their pooled covariance is near-singular across
    it; the test runs in the plane of its two largest axes (p = 2). Centres are mesh
    vertices, so each axis' variance is at least ``floor``, the rounding's own: runs
    that agree on a vertex still cannot place a centre finer than the mesh.
    """
    from scipy import stats as st

    na, nb = len(xa), len(xb)
    df = na + nb - 2
    k = min(2, xa.shape[2])
    if df < k:
        return np.full(xa.shape[1], np.nan)
    ma, mb = xa.mean(0), xb.mean(0)
    ca, cb = xa - ma, xb - mb
    cov = (np.einsum("ntp,ntq->tpq", ca, ca) + np.einsum("ntp,ntq->tpq", cb, cb)) / df
    ok = np.isfinite(cov).all((1, 2))
    out = np.full(xa.shape[1], np.nan)
    lam, vec = np.linalg.eigh(cov[ok])
    lam2 = np.maximum(lam[:, -k:], floor)
    proj = np.einsum("tpk,tp->tk", vec[:, :, -k:], (mb - ma)[ok])
    t2 = na * nb / (na + nb) * (proj**2 / lam2).sum(1)
    out[ok] = st.f.sf((df - k + 1) / (k * df) * t2, k, df - k + 1)
    return out
