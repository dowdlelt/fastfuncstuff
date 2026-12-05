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
                                  sigma[ok]).double().cpu().numpy()  # fmt: skip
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
                acc[key][t0:t1] += val.double().cpu().numpy()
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
class ConditionComparison:
    """Two conditions' CFs per target, and permutation p-values for their difference."""

    fits: tuple[ConnectiveFieldFit, ConnectiveFieldFit]
    log_sigma_ratio: np.ndarray  # (n_targets,) log(sigma_b / sigma_a)
    centre_shift: np.ndarray  # (n_targets,) mm between the two centres, straight line
    r_change: np.ndarray  # (n_targets,) r_b - r_a
    p_sigma: np.ndarray  # (n_targets,) two-sided, from the block-label permutations
    p_shift: np.ndarray  # (n_targets,) one-sided (a shift is never negative)
    p_r: np.ndarray  # (n_targets,) two-sided
    n_perm: int


def condition_blocks(
    labels: np.ndarray, run_starts: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blocks of a per-timepoint label vector: maximal same-label stretches within a run.

    Returns ``(block_of, block_label, block_position)``: each timepoint's block (-1
    where the label is 0, excluded), each block's label, and its position within
    its run (the k-th block of the run, counting left-out stretches too).
    """
    labels = np.asarray(labels, np.int64)
    edges = np.zeros(len(labels), bool)
    edges[0] = True
    edges[1:] = labels[1:] != labels[:-1]
    edges[np.asarray(run_starts, np.int64)] = True
    block = np.cumsum(edges) - 1
    first = np.flatnonzero(edges)
    lab = labels[first]
    run_of = np.searchsorted(np.asarray(run_starts, np.int64), first, side="right") - 1
    position = np.arange(len(first)) - np.searchsorted(run_of, run_of, side="left")
    keep = lab != 0
    renum = np.full(len(lab), -1, np.int64)
    renum[keep] = np.arange(int(keep.sum()))
    return renum[block], lab[keep], position[keep]


def compare_conditions(
    source: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    distances,
    sigmas: Sequence[float] | np.ndarray,
    labels: np.ndarray,
    run_starts: Sequence[int],
    source_positions: np.ndarray,
    *,
    n_perm: int = 200,
    seed: int = 0,
    exchange: str = "blocks",
    device: torch.device | None = None,
    verbose: bool = True,
    **fit_kwargs,
) -> ConditionComparison:
    """Does a target's CF differ between two conditions of one dataset?

    Each condition's CF is fitted on its own timepoints (``labels`` 1 and 2; 0 is
    left out). The null shuffles the condition labels between blocks -- the
    stretches of one label within a run -- and refits, so it keeps the blocks' own
    autocorrelation and lengths; a block design's exchangeable unit.
    ``exchange="position"`` shuffles only among blocks at the same position within
    their runs: exact when every run shows the same stimulus sequence, where a free
    shuffle also mixes stimulus content and turns conservative (ds003787 bars,
    stimulus-balanced pseudo-conditions: 2.4% at p <= 0.05). Every
    permutation is two more grid fits, which heat pooling serves from the source's
    cached levels. Per-target p-values: ``(1 + #exceed) / (1 + n_perm)``.
    """
    device = device or torch.device("cpu")
    labels = np.asarray(labels, np.int64)
    present = sorted(set(np.unique(labels)) - {0})
    if present != [1, 2]:
        raise ValueError(f"condition labels must be 1 and 2 (0 = left out), got {present}")
    if exchange not in ("blocks", "position"):
        raise ValueError(f"exchange must be 'blocks' or 'position', got {exchange!r}")
    block_of, block_label, block_pos = condition_blocks(labels, run_starts)
    strata = block_pos if exchange == "position" else np.zeros_like(block_pos)
    if exchange == "position" and all(
        len(set(block_label[strata == s])) < 2 for s in np.unique(strata)
    ):
        raise ValueError("no block position holds both conditions: nothing to exchange")
    if min(int((block_label == 1).sum()), int((block_label == 2).sum())) < 2:
        raise ValueError("each condition needs at least two blocks to permute")
    pos = np.asarray(source_positions, np.float64)

    def fit_pair(blabel: np.ndarray):
        per_t = np.where(block_of >= 0, blabel[np.maximum(block_of, 0)], 0)
        return tuple(
            fit_connective_fields(source, target, distances, sigmas, device=device,
                                  verbose=False, columns=np.flatnonzero(per_t == c),
                                  **fit_kwargs)
            for c in (1, 2)
        )  # fmt: skip

    def stats(a: ConnectiveFieldFit, b: ConnectiveFieldFit):
        ok = (a.centre >= 0) & (b.centre >= 0)
        shift = np.full(len(a.r), np.nan)
        shift[ok] = np.linalg.norm(pos[a.centre[ok]] - pos[b.centre[ok]], axis=1)
        return np.log(b.sigma / a.sigma), shift, b.r - a.r

    obs = fit_pair(block_label)
    d_sig, d_shift, d_r = stats(*obs)
    exceed = np.zeros((3, len(d_r)))
    rng = np.random.default_rng(seed)
    for _ in tqdm(range(n_perm), desc="CF condition null", leave=True,
                  disable=not verbose or n_perm < 2):  # fmt: skip
        shuffled = block_label.copy()
        for s in np.unique(strata):
            idx = np.flatnonzero(strata == s)
            shuffled[idx] = block_label[rng.permutation(idx)]
        n_sig, n_shift, n_r = stats(*fit_pair(shuffled))
        with np.errstate(invalid="ignore"):
            exceed[0] += np.abs(n_sig) >= np.abs(d_sig)
            exceed[1] += n_shift >= d_shift
            exceed[2] += np.abs(n_r) >= np.abs(d_r)
    p = (1.0 + exceed) / (1.0 + n_perm)
    bad = ~np.isfinite(d_shift)
    p[:, bad] = np.nan
    return ConditionComparison(obs, d_sig, d_shift, d_r, p[0], p[1], p[2], n_perm)
