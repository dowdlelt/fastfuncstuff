"""EXPERIMENTAL noise guards for the locomoco flow solve (``ffs_locomoco -noise_guard``).

A per-volume Lucas-Kanade field at a small window mostly fits thermal noise on ordinary
single-echo EPI: it lowers the variance of the columns it was fitted to and RAISES it in
neighbouring columns it never saw (7 runs, 2026-12-24; wiki "Noise guards for motion
fields"). Three ways to keep the noise out, and one way to see it:

``brake``
    Step the pooling window from wide to narrow. Each finer correction is scaled, per voxel,
    by how far two independent halves of the image columns agree on it over the run.
``groups``
    Correlate every volume with every other, using only the change a shift could cause; warp
    each group's mean image; repeat in shrinking overlapping patches on what is left, then
    in single volumes, keeping a patch warp only where the two column halves agree.
``blend``
    The soft version: each volume is a mix of the few patterns both column halves share.
:func:`holdout_score`
    Fit on some columns, score on others. Works for any estimator.

The two halves are interleaved strips along the axis nothing is encoded on, one column apart.
Both see the same shift; their thermal noise is close to independent. What neither half can
tell apart is a shift from any other signal both of them carry, such as a task response.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .. import policy_linalg as plinalg
from ..glm.core import construct_polynomial_matrix
from .locomoco import (
    LocomocoResult,
    _blur2d,
    _blur3d_b,
    _brain_mask_from,
    _build_soft_mask,
    _frame_batches,
    _frame_chunk,
    _frames_from,
    _frames_to,
    _grad_axis_3d,
    _inv_perm,
    _refine_loop,
    _refine_reduce,
    _select_ref_vol,
    _shift1d_windowed_sinc,
    _shift3d_axes,
    _warp2d,
    _zeros_like_view,
    axis_params,
    optical_flow_lk_2d,
)

GUARD_MODES = ("brake", "groups", "blend")
# 2-D pooling over sigma 16 averages as many voxels as 3-D pooling over sigma ~4, so the
# 3-D ladder starts lower. The 3-D default is a guess; the 2-D one is what was measured.
BRAKE_WINDOWS_2D = (16.0, 12.0, 8.0, 6.0, 4.0, 3.0, 2.0)
BRAKE_WINDOWS_3D = (8.0, 6.0, 4.0, 3.0, 2.0)
SHARE_WINDOW = 4.0
# Strip pattern along the split axis: two columns for one half, a gap, two for the other, a
# gap. The gap is there because moco's resampling correlates neighbouring columns.
_STRIP = 6
# The trust maps are pooled over this many voxels before the ratio is taken.
_TRUST_SIGMA = 2.0


@dataclass
class GuardOptions:
    """Settings for one guard. ``windows=None`` picks the mode's default ladder."""

    mode: str
    windows: Sequence[float] | None = None
    groups: int = 8
    patch_groups: int = 4
    patches: Sequence[int] = (64, 32)
    polort: int = 3

    def __post_init__(self):
        if self.mode not in GUARD_MODES:
            raise ValueError(f"noise guard must be one of {GUARD_MODES}, got {self.mode!r}")
        if self.windows is not None and (not self.windows or min(self.windows) <= 0):
            raise ValueError(f"guard windows must be positive, got {self.windows}")
        if self.groups < 2 or self.patch_groups < 2:
            raise ValueError("a guard needs at least 2 groups")


def split_axis_for(axes: Sequence[int], slice_axis: int | None) -> int:
    """The axis whose columns are split: never an encode axis, nor the slice axis."""
    free = [a for a in (0, 1, 2) if a not in axes and a != slice_axis]
    if not free:
        raise ValueError(f"no un-encoded in-plane axis left to split (axes {list(axes)})")
    return free[0]


def column_halves(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Two disjoint 0/1 strip weights of length ``n``, never adjacent to each other."""
    if n < 2 * _STRIP:
        raise ValueError(f"the noise guard needs at least {2 * _STRIP} columns to split, got {n}")
    c = torch.arange(n, device=device) % _STRIP
    return (c <= 1).float(), ((c == 3) | (c == 4)).float()


def _along(v: torch.Tensor, axis: int) -> torch.Tensor:
    """A length-n vector shaped to broadcast along ``axis`` of ``(X, Y, Z)``."""
    shape = [1, 1, 1]
    shape[axis] = -1
    return v.view(shape)


def _pool(x: torch.Tensor, sigma: float, slice_axis: int | None) -> torch.Tensor:
    """The LK pooling window on ``(B,X,Y,Z)``: 3-D, or in-plane when slices are separate."""
    if slice_axis is None:
        return _blur3d_b(x, sigma)
    y = x.movedim(slice_axis + 1, 1)
    out = _blur2d(y.reshape(-1, y.shape[2], y.shape[3]), sigma)
    return out.reshape(y.shape).movedim(1, slice_axis + 1)


def _lk_solver(
    grads: list[torch.Tensor], weight: torch.Tensor, sigma: float, slice_axis: int | None
) -> Callable[[torch.Tensor], list[torch.Tensor]]:
    """``residual (B,X,Y,Z) -> one update per axis`` for a fixed reference and weight.

    The gradient comes from the reference, so the normal matrix is the same for every frame
    and is built once.
    """

    def pool(v):
        return _pool(v, sigma, slice_axis)

    eps = 1e-3 * sum(float((g * g * weight).sum()) for g in grads)
    eps = eps / max(float(weight.sum()) * len(grads), 1e-9) + 1e-12
    wg = [weight * g for g in grads]
    if len(grads) == 1:
        inv = 1.0 / (pool((wg[0] * grads[0])[None]) + eps)
        return lambda r: [-pool(wg[0] * r) * inv]
    a11 = pool((wg[0] * grads[0])[None]) + eps
    a22 = pool((wg[1] * grads[1])[None]) + eps
    a12 = pool((wg[0] * grads[1])[None])
    det = a11 * a22
    det = det * (1.0 - a12 * a12 / det).clamp(1e-2, 1.0)  # same floor as the plain 2-axis solve

    def solve(r):
        b1, b2 = -pool(wg[0] * r), -pool(wg[1] * r)
        return [(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det]

    return solve


def split_half_trust(saa: torch.Tensor, sbb: torch.Tensor, sab: torch.Tensor) -> torch.Tensor:
    """Share of a two-half average that is common to both halves, in ``[0, 1]``.

    ``sum(a*b) / sum(((a+b)/2)^2)``: with the same signal S in both and independent noise N in
    each, its expectation is about ``S / (S + N/2)``, the factor that makes the average the
    least-error estimate of the signal.
    """
    avg = (saa + sbb + 2.0 * sab) / 4.0
    return torch.where(avg > 0, sab / avg.clamp_min(1e-20), torch.zeros_like(avg)).clamp(0.0, 1.0)


def _drift_basis(nt: int, polort: int, device: torch.device) -> torch.Tensor:
    poly = construct_polynomial_matrix(nt, max(0, min(polort, nt // 10)), device=device)
    return plinalg.qr(poly.float())[0]


def braked_flow(
    vol4d: torch.Tensor,
    ref: torch.Tensor,
    axes: Sequence[int],
    opts: GuardOptions,
    *,
    slice_axis: int | None,
    split_axis: int | None = None,
    weight: torch.Tensor | None = None,
    max_shift: Sequence[float] | float = 3.0,
    warp_interp: str = "lanczos",
    warp_radius: int = 3,
    device: torch.device,
    verbose: bool = False,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Wide-to-narrow LK with a per-voxel brake. Host ``(X,Y,Z,T)`` in, one field per axis out.

    Also returns the trust maps ``(X,Y,Z,n_windows)`` of the first axis: how much of each
    window's correction was let through. Slow drift (a few polynomials) and everything faster
    get their own trust: drift is averaged over the whole run, so it is far better determined
    and would otherwise vouch for the noisy fast part.
    """
    axes = list(axes)
    nx, ny, nz, nt = vol4d.shape
    windows = tuple(opts.windows or (BRAKE_WINDOWS_3D if slice_axis is None else BRAKE_WINDOWS_2D))
    if any(b > a for a, b in zip(windows, windows[1:], strict=False)):
        raise ValueError(f"brake windows must go from wide to narrow, got {windows}")
    split = split_axis_for(axes, slice_axis) if split_axis is None else split_axis
    bound = [max_shift] * len(axes) if isinstance(max_shift, (int, float)) else list(max_shift)
    halves = [_along(h, split) for h in column_halves(vol4d.shape[split], device)]
    ref = ref.to(device).float()
    wt = torch.ones_like(ref) if weight is None else weight.to(device).float()
    q = _drift_basis(nt, opts.polort, device)
    fields = [torch.zeros(nx, ny, nz, nt) for _ in axes]
    update = [torch.zeros(nx, ny, nz, nt) for _ in axes]
    trust_maps = []
    batches = _frame_batches(nt, _frame_chunk(nx * ny * nz, len(axes), 1, device))
    # No blurred warm-up pass for reach: shifts of 2.8 voxels come back without one, and it
    # cost score on 3 of 4 real runs.
    grads = [_grad_axis_3d(ref[None], ax)[0] for ax in axes]
    bar = tqdm(total=len(windows) * nt, desc="locomoco brake", unit="frame", disable=not verbose)
    for sigma in windows:
        solve_all = _lk_solver(grads, wt, sigma, slice_axis)
        solve_half = [_lk_solver(grads, wt * h, sigma, slice_axis) for h in halves]
        sums = [[torch.zeros_like(ref) for _ in range(3)] for _ in axes]  # aa, bb, ab
        coef = [
            [torch.zeros(q.shape[1], nx, ny, nz, device=device) for _ in range(3)] for _ in axes
        ]
        for t0, t1 in batches:
            moved = _shift3d_axes(
                _frames_to(vol4d, t0, t1, device),
                [_frames_to(f, t0, t1, device) for f in fields],
                axes,
                mode=warp_interp,
                radius=warp_radius,
            )
            res = moved - ref
            full, a, b = solve_all(res), solve_half[0](res), solve_half[1](res)
            qt = q[t0:t1]
            for k in range(len(axes)):
                for s, x in zip(sums[k], (a[k] * a[k], b[k] * b[k], a[k] * b[k]), strict=True):
                    s += x.sum(0)
                for c, x in zip(coef[k], (a[k], b[k], full[k]), strict=True):
                    c += torch.einsum("tp,txyz->pxyz", qt, x)
                _frames_from(update[k], t0, t1, full[k])
            bar.update(t1 - t0)
        for k in range(len(axes)):
            ca, cb, cf = coef[k]
            slow = [(ca * ca).sum(0), (cb * cb).sum(0), (ca * cb).sum(0)]
            fast = [s - z for s, z in zip(sums[k], slow, strict=True)]
            trust_slow, trust_fast = (
                split_half_trust(*(_pool(z[None], _TRUST_SIGMA, slice_axis)[0] for z in band))
                for band in (slow, fast)
            )
            if k == 0:
                trust_maps.append(trust_fast.cpu())
            for t0, t1 in batches:
                drift = torch.einsum("tp,pxyz->txyz", q[t0:t1], cf)
                d = _frames_to(fields[k], t0, t1, device)
                d = d + trust_fast * _frames_to(update[k], t0, t1, device)
                d = (d + (trust_slow - trust_fast) * drift).clamp(-bound[k], bound[k])
                _frames_from(fields[k], t0, t1, d)
    bar.close()
    trust = torch.stack(trust_maps, dim=-1)
    if verbose:
        core = wt.cpu() > 0.5
        txt = ", ".join(
            f"{w:g}: {float(trust[..., i][core].mean()):.2f}" for i, w in enumerate(windows)
        )
        print(f"   brake: mean trust per window  {txt}")
    return fields, trust


# ── sharing a warp between volumes (2-D multi-slice, one encode axis) ─────────


def ward_labels(gram: torch.Tensor, k: int) -> torch.Tensor:
    """Group volumes into ``k`` by a Ward tree on their correlation, from the ``(T,T)`` Gram."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    g = gram.cpu().double().numpy()
    sd = np.sqrt(np.maximum(np.diag(g), 1e-300))
    d = np.sqrt(np.maximum(2.0 - 2.0 * g / np.outer(sd, sd), 0.0))
    d = (d + d.T) / 2.0
    np.fill_diagonal(d, 0.0)
    tree = linkage(squareform(d, checks=False), "ward")
    return torch.from_numpy(fcluster(tree, min(k, len(g)), "maxclust").astype(np.int64) - 1)


def shared_patterns(
    cross: torch.Tensor, power: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Time patterns two independent halves share: ``(U (T,K), weight (K,))`` or None.

    ``cross`` is the symmetrised ``M1 @ M2.T`` and ``power`` the Gram of their average. Noise
    has no expected cross-product, so chance eigenvalues of ``cross`` scatter evenly about
    zero and the most negative one shows how large a chance pattern gets. Only patterns above
    that are kept, each weighted by the share of its power the halves agree on. In pure noise
    the largest value still tops the most negative one about half the time, so the weight
    fades in from zero at that floor rather than jumping to full.
    """
    e, u = plinalg.eigh(cross.cpu().double())
    floor = (-e[0]).clamp_min(1e-12 * float(e.abs().max()) + 1e-300)
    keep = e > floor
    if not bool(keep.any()):
        return None
    u, e = u[:, keep], e[keep]
    p = ((power.cpu().double() @ u) * u).sum(0)
    weight = e / p.clamp_min(1e-20) * (1.0 - (floor / e) ** 2)
    return u.float(), weight.clamp(0.0, 1.0).float()


def _starts(n: int, size: int) -> list[int]:
    """Starts of 50 %-overlapping patches covering ``n``."""
    last = max(n - size, 0)
    return sorted({*range(0, last + 1, max(1, size // 2)), last})


def _agreement(a: torch.Tensor, b: torch.Tensor, n_pix: int, window: float) -> torch.Tensor:
    """Per-row scale for a patch warp seen by two halves; 0 unless they clearly agree.

    The bar is two standard errors of a correlation over the patch's independent samples
    (``4 pi window^2`` voxels each), so a small patch has to agree almost perfectly.
    """
    ab = (a * b).sum(1)
    r = ab / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-20)
    need = min(0.95, 2.0 / math.sqrt(n_pix / (4.0 * math.pi * window * window)))
    return split_half_trust((a * a).sum(1), (b * b).sum(1), ab) * (r > need)


def shared_flow(
    vol4d: torch.Tensor,
    ref: torch.Tensor,
    pe_axis: int,
    opts: GuardOptions,
    *,
    slice_axis: int,
    weight: torch.Tensor | None = None,
    max_shift: float = 3.0,
    n_levels: int = 3,
    n_iters: int = 8,
    warp_interp: str = "lanczos",
    warp_radius: int = 3,
    device: torch.device,
    verbose: bool = False,
) -> torch.Tensor:
    """``groups`` / ``blend``: one PE field ``(X,Y,Z,T)`` whose warps are shared between volumes."""
    if opts.mode not in ("groups", "blend"):
        raise ValueError(f"shared_flow does groups or blend, not {opts.mode!r}")
    window = float((opts.windows or (SHARE_WINDOW,))[0])
    split = split_axis_for([pe_axis], slice_axis)
    perm = (slice_axis, split, pe_axis)
    vol = vol4d.permute(*perm, 3)  # (S, C, P, T), a view
    ns, nc, npe, nt = vol.shape
    refs = ref.to(device).float().permute(*perm)
    wts = torch.ones_like(refs) if weight is None else weight.to(device).float().permute(*perm)
    # The LK solver adds a fixed 1e-3 to its denominator, which freezes it on images stored
    # with tiny values (ds006206: brain at 0.004). Work in ordinary scanner units.
    lit = refs[wts > 0.5]
    gain = 1000.0 / max(float(lit.abs().mean()) if lit.numel() else 0.0, 1e-20)
    refs = gain * refs
    grads = torch.zeros_like(refs)
    grads[..., 1:-1] = 0.5 * (refs[..., 2:] - refs[..., :-2])
    halves = [h[:, None] for h in column_halves(nc, device)]
    q = _drift_basis(nt, opts.polort, device)
    # The window has already smoothed these maps, so a coarse grid of them says as much.
    every = max(1, int(window // 2))

    def frames(s):
        return gain * vol[s].to(device).float().permute(2, 0, 1).contiguous()

    def shift(img, d):
        if warp_interp == "lanczos":
            return _shift1d_windowed_sinc(img, d, 1, radius=warp_radius)
        return _warp2d(img, d, torch.zeros_like(d), warp_interp, warp_radius)

    def seen(res, s):
        """Shift-like change (image change x PE gradient, pooled) in each column half."""
        return [_blur2d(wts[s] * grads[s] * h * res, window) for h in halves]

    def detrend(m):
        return m - q @ (q.T @ m)

    # Slab step: one T x T comparison of the volumes over every slice.
    cross = torch.zeros(nt, nt, device=device)
    power = torch.zeros(nt, nt, device=device)
    for s in range(ns):
        keep = wts[s][::every, ::every] > 0.5
        if not bool(keep.any()):
            continue
        res = frames(s)
        m1, m2 = (detrend(m[:, ::every, ::every][:, keep]) for m in seen(res - refs[s], s))
        c = m1 @ m2.T
        cross += (c + c.T) / 2.0
        avg = (m1 + m2) / 2.0
        power += avg @ avg.T
    labels, patterns = None, None
    if opts.mode == "groups":
        labels = ward_labels(power, opts.groups)
    else:
        patterns = shared_patterns(cross, power)
    if verbose:
        if labels is not None:
            sizes = sorted(torch.bincount(labels).tolist(), reverse=True)
            print(f"   groups: {len(sizes)} over the whole slab, sizes {sizes}")
        else:
            print(f"   blend: {0 if patterns is None else patterns[0].shape[1]} shared patterns")

    def solve(fixed, moving):
        return optical_flow_lk_2d(
            fixed[None].expand(moving.shape[0], -1, -1),
            moving,
            n_levels=n_levels,
            n_iters=n_iters,
            window_sigma=window,
            pe_only_axis=0,
            warp_interp=warp_interp,
            warp_radius=warp_radius,
            max_shift=max_shift,
        )[0]

    def mix(patt, d):
        """Rebuild ``(T, V)`` warps from the shared patterns, keeping their slow drift."""
        drift = q @ (q.T @ d)
        if patt is None:
            return drift
        u, w = patt[0].to(device), patt[1].to(device)
        return drift + (u * w) @ (u.T @ (d - drift))

    out = torch.zeros(ns, nc, npe, nt)
    kept = dict.fromkeys(opts.patches, 0)
    tried = dict.fromkeys(opts.patches, 0)
    for s in tqdm(range(ns), desc=f"locomoco {opts.mode}", unit="slice", disable=not verbose):
        core = wts[s] > 0.5
        if not bool(core.any()):
            continue
        img = frames(s)
        if labels is not None:
            lab = labels.to(device)
            onehot = F.one_hot(lab).float()
            means = torch.einsum("tk,tcp->kcp", onehot / onehot.sum(0), img)
            d = solve(refs[s], means)[lab]
        else:
            d = mix(patterns, solve(refs[s], img).reshape(nt, -1)).reshape(img.shape)
        grid = torch.zeros_like(core)
        grid[::every, ::every] = True
        full_solve = _lk_solver([grads[s][None]], wts[s][None], window, 0)
        stages = [(p, opts.mode) for p in opts.patches]
        if opts.mode == "groups" and opts.patches:
            stages.append((opts.patches[-1], "single"))
        for size, how in stages:
            res = shift(img, d) - refs[s]
            left = full_solve(res[:, None])[0][:, 0]
            m1, m2 = seen(res, s)
            num, den = torch.zeros_like(d), torch.zeros_like(core, dtype=d.dtype)
            sc, sp = min(size, nc), min(size, npe)
            hann = torch.outer(
                torch.hann_window(sc + 2, periodic=False, device=device)[1:-1],
                torch.hann_window(sp + 2, periodic=False, device=device)[1:-1],
            )
            for c0 in _starts(nc, sc):
                for p0 in _starts(npe, sp):
                    box = (slice(c0, c0 + sc), slice(p0, p0 + sp))
                    inside = core[box]
                    if float(inside.float().mean()) < 0.3:
                        continue
                    pick = inside & grid[box]
                    a, b = (detrend(m[(slice(None), *box)][:, pick]) for m in (m1, m2))
                    here = left[(slice(None), *box)].reshape(nt, -1)
                    avg = (a + b) / 2.0
                    den[box] += hann
                    new = None
                    if how == "blend":
                        c = a @ b.T
                        patt = shared_patterns((c + c.T) / 2.0, avg @ avg.T)
                        if patt is not None:
                            new = mix(patt, here) - q @ (q.T @ here)
                    elif how == "single":
                        scale = _agreement(a, b, int(inside.sum()), window)
                        if bool((scale > 0).any()):
                            new = scale[:, None] * here
                    else:
                        lab_p = ward_labels(avg @ avg.T, opts.patch_groups).to(device)
                        g = F.one_hot(lab_p).float()
                        g = (g / g.sum(0)).T
                        scale = _agreement(g @ a, g @ b, int(inside.sum()), window)
                        if bool((scale > 0).any()):
                            new = (scale[:, None] * (g @ here))[lab_p]
                    if how != "single":
                        tried[size] += 1
                        kept[size] += new is not None
                    if new is not None:
                        num[(slice(None), *box)] += new.reshape(nt, sc, sp) * hann
            d = (d + num / den.clamp_min(1e-6)).clamp(-max_shift, max_shift)
        out[s] = d.permute(1, 2, 0).cpu()
    if verbose and opts.patches:
        txt = ", ".join(f"{p} vox: {kept[p]}/{tried[p]}" for p in opts.patches)
        print(f"   patches where the two halves agreed   {txt}")
    inv = [perm.index(a) for a in range(3)]
    return out.permute(*inv, 3).contiguous()


# ── the whole run: reference, gate, refine ────────────────────────────────────


def estimate_guarded_flow(
    data: np.ndarray,
    pe_axis: int,
    slice_axis: int,
    opts: GuardOptions,
    *,
    ref_mode: str,
    is_3dacq: bool,
    pe_axis2: int | None,
    max_shift: float | Sequence[float],
    n_levels: int,
    n_iters: int,
    warp_interp: str,
    warp_radius: int,
    refine_rounds: int,
    converge: float,
    converge_rel: float,
    first_n: int | None,
    automask: bool,
    automask_dilate: int,
    automask_sigma: float,
    coverage_erode: int | None,
    device: torch.device,
    verbose: bool,
) -> LocomocoResult:
    """The plain estimator's outer loop (reference, brain gate, refine) around a guarded solve."""
    if opts.mode != "brake" and is_3dacq:
        raise ValueError(
            f"-noise_guard {opts.mode} compares slices in-plane and is only wired for 2-D "
            "multi-slice runs; use -noise_guard brake for 3-D EPI."
        )
    nx, ny, nz, nt = data.shape
    axes = [pe_axis] if pe_axis2 is None else [pe_axis, pe_axis2]
    shown = next(a for a in (0, 1, 2) if a not in axes) if len(axes) == 2 else slice_axis
    a0, a1 = sorted(a for a in (0, 1, 2) if a != shown)
    bound = [float(b) for b in axis_params(max_shift, len(axes), "-max_shift")]
    if verbose:
        print(
            f"🧪 locomoco noise guard '{opts.mode}' (EXPERIMENTAL): {nt} frames, encode "
            f"{'axes' if len(axes) > 1 else 'axis'} {', '.join(map(str, axes))}, "
            f"{'one 3-D solve' if is_3dacq else 'slice by slice'}, ref={ref_mode}"
        )
        if nt < 60:
            print(
                f"   ⚠  {nt} volumes is few for judging noise over time; "
                "the shortest run tested had 138."
            )
    vol4d = torch.from_numpy(np.ascontiguousarray(data)).float()
    gate = None
    if automask:
        soft = _build_soft_mask(
            data,
            shown,
            a0,
            a1,
            automask_dilate,
            automask_sigma,
            device,
            coverage_erode=coverage_erode,
            in_plane=not is_3dacq,
        )
        gate = soft.to(device).permute(_inv_perm([shown, a0, a1])).contiguous()
    trust_box: dict[str, torch.Tensor | None] = {"trust": None}

    def _estimate(ref):
        if opts.mode == "brake":
            fields, trust_box["trust"] = braked_flow(
                vol4d,
                ref,
                axes,
                opts,
                slice_axis=None if is_3dacq else slice_axis,
                split_axis=split_axis_for(axes, shown if len(axes) == 1 else None),
                weight=gate,
                max_shift=bound,
                warp_interp=warp_interp,
                warp_radius=warp_radius,
                device=device,
                verbose=verbose,
            )
        else:
            fields = [
                shared_flow(
                    vol4d,
                    ref,
                    pe_axis,
                    opts,
                    slice_axis=slice_axis,
                    weight=gate,
                    max_shift=bound[0],
                    n_levels=n_levels,
                    n_iters=n_iters,
                    warp_interp=warp_interp,
                    warp_radius=warp_radius,
                    device=device,
                    verbose=verbose,
                )
            ]
        corrected = torch.empty(nx, ny, nz, nt)
        for t0, t1 in _frame_batches(nt, _frame_chunk(nx * ny * nz, len(axes), 1, device)):
            ds = [_frames_to(f, t0, t1, device) for f in fields]
            if gate is not None:
                ds = [d * gate for d in ds]
                for f, d in zip(fields, ds, strict=True):
                    _frames_from(f, t0, t1, d)
            moved = _shift3d_axes(
                _frames_to(vol4d, t0, t1, device), ds, axes, mode=warp_interp, radius=warp_radius
            )
            _frames_from(corrected, t0, t1, moved)
        return fields, corrected

    fields, corrected = _estimate(_select_ref_vol(vol4d, ref_mode, first_n))
    if refine_rounds > 0:
        brain = _brain_mask_from(corrected.abs().mean(dim=3))
        held = [fields, corrected]
        del fields, corrected
        fields, corrected = _refine_loop(
            _estimate,
            held,
            reduce_ref=lambda c: _refine_reduce(c, ref_mode, 3, first_n),
            brain_rms=lambda d, p: (
                sum(float((a[brain] - b[brain]).pow(2).mean()) for a, b in zip(d, p, strict=True))
                ** 0.5
            ),
            refine_rounds=refine_rounds,
            converge=converge,
            converge_rel=converge_rel,
            max_shift=max(bound),
            verbose=verbose,
        )
    perm = [3, shown, a0, a1]
    canon = dict(zip(axes, (f.permute(perm).contiguous() for f in fields), strict=True))
    zero = _zeros_like_view(canon[pe_axis])
    if verbose:
        core = torch.ones(nx, ny, nz, dtype=torch.bool) if gate is None else gate.cpu() > 0.5
        for ax, f in zip(axes, fields, strict=True):
            size = f[core].abs()
            print(
                f"🌀 locomoco: axis {ax}, |disp| median {float(size.median()):.3f} vox, "
                f"max {float(size.max()):.3f} vox (in-brain)"
            )
    return LocomocoResult(
        u_canon=canon.get(a1, zero),
        v_canon=canon.get(a0, zero),
        corrected_canon=zero,
        perm=perm,
        pe_flow_is_u=pe_axis == a1,
        pe_axis=pe_axis,
        slice_axis=shown,
        orig_shape=(nx, ny, nz, nt),
        a0=a0,
        a1=a1,
        dual=len(axes) == 2,
        pe_axis2=pe_axis2,
        corrected_nifti=corrected,
        guard_trust=trust_box["trust"],
    )


# ── the score that shows the problem ──────────────────────────────────────────


def holdout_score(
    data: np.ndarray,
    estimate: Callable[[np.ndarray], list[tuple[int, torch.Tensor]]],
    split_axis: int,
    *,
    polort: int = 3,
    step: int = 4,
) -> dict[str, float]:
    """Variance change a warp makes in the columns it was fitted to, and in unseen ones.

    ``estimate`` gets every ``step``-th column as if it were a whole run and returns its
    ``(axis, field)`` pairs. Each field is scored on its own columns and on the columns
    ``step/2`` away. The score is first order (``dI + g d``), so resampling, which smooths
    noise and would flatter any warp, never enters. The fit pools as many columns as a normal
    run but over a strip ``step`` times wider. Percent; negative = less variance = better.
    A task response reaches both sets of columns, so this does not show task contamination.
    """
    x = np.moveaxis(np.asarray(data, dtype=np.float32), split_axis, 0)
    n = (x.shape[0] - step // 2 - 1) // step + 1
    if n < 2 * _STRIP:
        raise ValueError(
            f"-holdout needs at least {2 * _STRIP * step} columns along axis {split_axis}, "
            f"got {x.shape[0]}"
        )
    mean = data.mean(axis=3)
    lit = mean[mean > mean.mean()]
    mask = np.moveaxis(mean > 0.25 * np.percentile(lit, 90), split_axis, 0)
    fit_cols = np.arange(n) * step
    unseen_cols = fit_cols + step // 2
    fields = estimate(np.ascontiguousarray(np.moveaxis(x[fit_cols], 0, split_axis)))
    nt = data.shape[3]
    q = _drift_basis(nt, polort, torch.device("cpu"))
    both = mask[fit_cols] & mask[unseen_cols]
    out = {}
    for name, cols in (("fitted", fit_cols), ("unseen", unseen_cols)):
        change = torch.from_numpy(x[cols][both])  # (V, T)
        change = change - (change @ q) @ q.T
        left = change.clone()
        for ax, f in fields:
            g = np.moveaxis(np.gradient(mean, axis=ax), split_axis, 0)[cols][both]
            d = f.movedim(split_axis, 0)[torch.from_numpy(both)]
            d = d - (d @ q) @ q.T
            left = left + torch.from_numpy(g.astype(np.float32))[:, None] * d
        base = float((change.double() ** 2).sum())
        out[name] = 100.0 * (float((left.double() ** 2).sum()) / max(base, 1e-20) - 1.0)
    return out
