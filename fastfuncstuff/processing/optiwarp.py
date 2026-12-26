"""Optical-flow nonlinear registration (3D->3D) on the GPU.

A third nonlinear-registration backend alongside :mod:`fastfuncstuff.processing.warp`
(AFNI 3dQwarp patches) and :mod:`fastfuncstuff.processing.formwarp` (ANTs SyN). Where
those two *optimize* a similarity cost — qwarp over polynomial patch bases, SyN by
autograd on a dense field — this one *solves* for the displacement directly from the
optical-flow brightness-constancy equation, the same machinery ``ffs_locomoco`` uses for
residual EPI motion, promoted from a 1-D/2-D per-slice estimator to a full 3-D field.

The brightness-constancy assumption is that a voxel keeps its intensity as it moves:

    W(p + delta) = F(p)   =>   delta . grad(W) + (W - F) = 0                        (*)

which is one equation per voxel in three unknowns (the aperture problem). The
force models differ in how they close or extend that system:

  ``demons``   Thirion's demons: take the minimum-norm solution of (*) along the
               gradient, with the Cachier/Vercauteren regularized denominator
               ``|grad|^2 + (W-F)^2 / K^2`` so that flat regions (tiny gradient) and
               large intensity mismatches produce a *small* step rather than an
               explosion. Cheap, and the workhorse default.
  ``lk``       Lucas-Kanade: assume delta is constant over a small neighbourhood and
               least-squares solve the resulting 3x3 structure-tensor system per voxel.
               Closes the aperture problem with spatial support instead of a prior, so
               it recovers displacement components tangential to an edge that demons
               cannot see. The 3-D analogue of ``locomoco.optical_flow_lk_3d``.
  ``hs``       Horn-Schunck: close (*) globally with a smoothness prior, solved by
               Jacobi iterations. The smoothest, slowest-moving option.
  ``gradient`` Experimental multi-channel LK: add gradient-constancy equations to
               brightness constancy, supplying local boundary-shape information.

Because the raw flow field is only as rigid as its regularizer ("loosey goosey" at
small scales), two things keep it honest:

  * ``step_mode="diffeo"`` (default) treats each update as a stationary velocity field
    and exponentiates it by scaling-and-squaring before composing, so every increment
    is a diffeomorphism and the running field cannot fold. ``"additive"`` is the
    classic (faster, unguarded) demons update.
  * ``final_qwarp=True`` hands the converged flow field to the 3dQwarp engine as an
    initial warp for a fine-scale, pure image-match polish. Optical flow is good at
    finding the deformation; patch optimization is good at nailing the last half-voxel.

Brightness constancy is a modality assumption, and ``match`` is how far it is relaxed.
``localnorm`` (the default) locally z-scores both images, which removes bias fields,
shading and any spatially varying gain — enough for same-contrast pairs across sessions
or scanners. It does *not* survive a contrast inversion: the local z-score of an
inverted image is the negated map, so the force points backwards. For genuinely
cross-contrast pairs (T1 vs T2, EPI vs anat) use ``gradmag``, which registers locally
normalized gradient magnitude: edges land in the same place with the same sign in every
modality.

Displacement convention matches the rest of the project (see ``processing/interp.py``):
output voxel ``(i,j,k)`` samples its source at ``(i+xd, j+yd, k+zd)`` in **voxel units**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import field as dc_field
from math import isfinite
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from fastfuncstuff.memory import plan_nonlinear_memory

if TYPE_CHECKING:
    from fastfuncstuff.viz.warp_movie import WarpMovieRecorder

    from .warp import QwarpConfig

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover - tqdm is a hard dep in practice
    _tqdm = None

from .cost import (
    _fused_on_cpu,
    _lpa_from_moments,
    _lpc_from_moments,
    _separable_smooth_3d,
    _smoothed_weighted_fixed_moments_3d,
    _smoothed_weighted_moments_3d_from_fixed,
)
from .formwarp import (
    FOLD_GUARD_FLOOR,
    NO_X_DISP,
    NO_Y_DISP,
    NO_Z_DISP,
    Field,
    LevelStats,
    _apply_axis_flags,
    _apply_void_guard,
    _convergence_value,
    _fold_damping_mask,
    _fold_damping_mask_and_region,
    _grad3,
    _grow_region,
    _jacobian_refreshed_in,
    _resize_field,
    _resize_volume,
    _shrunk_shape,
    _smooth_field,
    _void_guard_field,
    _warp_diff,
    image_metric,
    invert_displacement_field,
    jacobian_determinant,
)
from .interp import warp_image
from .mask import cross_fill_no_data
from .nwarpforge import NonlinearWarp, compose_warp_then_warp, make_voxel_grid_plan

_EPS = 1e-6

FORCES = ("demons", "lk", "hs", "gradient")
MATCH_MODES = ("none", "meanstd", "localnorm", "gradmag")
STEP_MODES = ("diffeo", "additive")

# Re-exported so CLIs can build warp_flags without importing formwarp too.
__all__ = [
    "FORCES",
    "MATCH_MODES",
    "NO_X_DISP",
    "NO_Y_DISP",
    "NO_Z_DISP",
    "STEP_MODES",
    "OptiwarpConfig",
    "OptiwarpResult",
    "jacobian_determinant",
    "optiwarp",
]


@dataclass
class OptiwarpConfig:
    """Configuration for the optical-flow engine."""

    force: str = "demons"
    """Flow model: 'demons' (normalized gradient force), 'lk' (windowed Lucas-Kanade
    structure-tensor solve), 'hs' (Horn-Schunck global smoothness), or experimental
    'gradient' (LK with brightness and gradient constancy)."""

    symmetric_force: bool = True
    """Use the symmetric demons force ``(grad W + grad F)/2`` instead of ``grad W``
    alone. Halves the direction bias between the two images; costs one extra gradient.
    Applies to 'demons' and 'hs'."""

    match: str = "localnorm"
    """Intensity preprocessing before the flow solve (see :func:`prep_intensity`):
    'none' (raw), 'meanstd' (global z-score), 'localnorm' (local z-score over
    ``match_sigma`` — removes bias fields and gain, the cross-session default), or
    'gradmag' (locally normalized gradient magnitude — the only mode that survives a
    contrast inversion, so the cross-modal choice).
    Estimation-only: the final warped image comes from the raw source."""

    match_sigma: float = 6.0
    """Gaussian sigma (voxels) of the neighbourhood for match='localnorm'/'gradmag'."""

    demons_noise: float = 1.0
    """Thirion/Cachier normalization K: the intensity difference (in units of the
    prepped images, so ~1 sigma after localnorm) at which the force is damped. Smaller
    = more conservative steps where the images disagree strongly."""

    lk_radius: int = 2
    """Half-width (voxels) of the Lucas-Kanade neighbourhood; window is (2r+1)^3."""

    lk_reg: float = 1e-2
    """Tikhonov ridge added to the LK structure tensor's diagonal, relative to its
    mean trace. Guards the aperture-problem-degenerate directions."""

    gradient_weight: float = 2.0
    """Relative squared-residual weight for the three gradient channels in
    force='gradient'. Uses lk_radius/lk_reg; 0 keeps only brightness constancy.
    See the wiki's Gradient constancy flow note for the local translation model."""

    hs_alpha: float = 1.0
    """Horn-Schunck smoothness weight. Larger = smoother, slower-moving flow."""

    hs_iters: int = 20
    """Jacobi iterations per Horn-Schunck flow solve."""

    step_mode: str = "diffeo"
    """'diffeo' exponentiates each update (scaling-and-squaring) and composes, keeping
    the running field foldless; 'additive' adds the update directly (classic demons)."""

    max_step: float = 1.0
    """Cap (voxels) on the largest per-iteration displacement, applied after fluid
    smoothing. The step-size control; smaller is safer."""

    update_sigma: float = 1.0
    """Fluid regularization: Gaussian sigma (voxels) smoothing each update field.
    Demons' ``sigma_fluid``. 0 = off."""

    total_sigma: float = 1.0
    """Elastic/diffusion regularization: Gaussian sigma (voxels) smoothing the
    accumulated field. Demons' ``sigma_diffusion``. 0 = off (relies on the fluid term
    alone, which is what makes flow fields loose)."""

    fold_guard: float = 0.5
    """Per-round shrink (0..1) applied by the **local** anti-folding damping; 0 disables it.

    Folding is a local event — traced on a T1 pair at ``total_sigma=0`` it starts as
    *one* voxel at iteration 2 and grows from there — but ``total_sigma`` is a global
    knob, so the only way to stop it used to be blurring the whole field. That is why
    the similarity score and the regularity gate pull in opposite directions on every
    regularization knob: the sole fold control was also the fit control.

    This instead tests the *prospective* Jacobian before accepting an update and
    scales the update down only in the neighbourhood that would fold, leaving the rest
    of the field to take its full step. In the common case (nothing would fold) it
    costs one determinant per iteration and changes nothing."""

    jac_floor: float = FOLD_GUARD_FLOOR
    """Prospective ``det(J)`` below which :attr:`fold_guard` damps an update. Above 0
    rather than at it, because a voxel arriving exactly at zero is one interpolation
    error away from inverted; this keeps a margin. Deliberately looser than the QC
    threshold in :mod:`warpqc` — the guard's job is to prevent inversion during the
    solve, not to enforce the report's standard mid-flight."""

    fold_damp_rounds: int = 6
    """Maximum local-damping retries per iteration. If none produces a legal
    candidate, retain the incoming field rather than accept a folding update."""

    fold_aware_best: bool = True
    """Require an iterate to be fold-free before it can become the best-so-far.

    Without this the best-iterate snapshot is decided by the image metric alone — and
    since folding *improves* the image metric, the mechanism that exists to make
    "run to exhaustion" safe systematically selects the folded iterate. Measured: a
    run whose iteration 0 was clean returned a field with min det(J) = -0.39."""

    shrink_factors: tuple[int, ...] = (4, 2, 1)
    """Per-level isotropic downsample factor, coarse-to-fine."""

    smoothing_sigmas: tuple[float, ...] = (2.0, 1.0, 0.0)
    """Per-level Gaussian pre-smoothing sigma in voxels."""

    iterations: tuple[int, ...] = (300, 210, 120)
    """Per-level iteration **ceiling** — a bound, not a target.

    Deliberately set about 3x higher than the level actually needs, because this is
    not a quality knob to be tuned: too few iterations is always wrong, and too many
    is free. Early stopping ends a level once its cost has flattened, and best-iterate
    restore means even exhaustion cannot return a worse warp than the minimum seen. So
    the only thing a low ceiling can do is cut a level off while it is still improving.

    That was not hypothetical. At the previous default of (100, 70, 40) the finest
    level ran to its cap of 40 and stopped; given room it ran 47 and kept improving —
    the shipped default was starving it, invisibly, because a level that hits its cap
    looks exactly like one that finished. Raising the ceiling cost 15% of the runtime
    on that pair and nothing at all on the flow engine, which stopped at [12, 14, 37]
    either way.

    If :attr:`~formwarp.LevelStats.starved` ever comes back true, this is too low.
    """

    metric: str = "cc"
    """Monitoring metric used for convergence and best-state selection: 'cc', 'lpa',
    'lpc', 'pearson', 'mse'. It does *not* drive the update (the flow equation does) —
    it is the referee that decides which iterate to keep."""

    cc_radius: int = 4
    """Neighborhood half-width (voxels) for metric='cc'."""

    lpa_sigma: float = 4.0
    """Neighborhood size (voxels) for metric='lpa'/'lpc'."""

    lpa_kernel: str = "gauss"
    """Neighborhood kernel for metric='lpa'/'lpc': 'gauss' or 'box'."""

    convergence_window: int = 10
    """Trailing-window size for early stopping. <=0 disables it (run all iterations);
    the best-metric field is returned either way, so exhaustion never over-warps."""

    convergence_threshold: float = 1e-6
    """Per-iteration cost improvement relative to the initial level cost;
    larger stops sooner. The normalization stays fixed throughout a level."""

    invert_iters: int = 8
    """Fixed-point iterations for displacement-field inversion (the -save_inverse warp
    and, in diffeo mode, nothing else — the forward field is built by composition)."""

    void_guard: float = 1.0
    """Strength (0..1) of the no-data-boundary guard: how much of the void-normal
    component of each update is removed near a coverage boundary. 0 disables it.
    Only has an effect when the caller supplies coverage masks."""

    warp_flags: int = 0
    """Bit flags: 1=no-x-disp, 2=no-y-disp, 4=no-z-disp (matches qwarp/formwarp)."""

    final_qwarp: bool = False
    """After the flow levels converge, refine with the 3dQwarp engine, initialized
    from the flow field. Fine-scale pure image match on top of the flow's global fit."""

    qwarp_config: QwarpConfig | None = None
    """A :class:`~fastfuncstuff.processing.warp.QwarpConfig` for the ``final_qwarp``
    pass. Built with matching warp_flags/verb defaults if None."""

    final_interp: str = "wsinc5"
    """Interpolation kernel for the final warped output. Estimation always uses linear."""

    verb: int = 1
    """Verbosity (0=quiet, 1=normal, 2=detailed)."""


# ---------------------------------------------------------------------------
# Small primitives
# ---------------------------------------------------------------------------


def prep_intensity(vol: Tensor, mode: str, sigma: float, mask: Tensor | None = None) -> Tensor:
    """Intensity preprocessing that makes brightness constancy approximately true.

    - ``none``: pass through. Correct only when the two images are the same modality
      on the same intensity scale.
    - ``meanstd``: remove a global mean and scale.
    - ``localnorm``: remove a *local* mean and scale. Kills bias fields, shading and
      any spatially varying gain, which is what makes same-contrast pairs from
      different sessions or scanners registrable. It does **not** fix a contrast
      *inversion*: local z-scoring an inverted image gives the negated map, and the
      flow force then points the wrong way everywhere.
    - ``gradmag``: locally normalized gradient magnitude. Edges sit in the same place
      with the same sign in every modality, so this is the mode that survives genuine
      cross-contrast (T1 vs T2, EPI vs anat) — at the cost of throwing away everything
      except boundaries, which makes it blinder inside homogeneous tissue.
    """
    if mode == "none":
        return vol
    if mode == "gradmag":
        gx, gy, gz = _grad3(_separable_smooth_3d(vol, 1.0, kernel_type="gauss"))
        mag = (gx * gx + gy * gy + gz * gz).clamp(min=_EPS).sqrt()
        return prep_intensity(mag, "localnorm", sigma, mask)
    if mode == "meanstd":
        if mask is not None:
            m = mask > 0
            mu = vol[m].mean() if m.any() else vol.mean()
            sd = vol[m].std() if m.any() else vol.std()
        else:
            mu, sd = vol.mean(), vol.std()
        return (vol - mu) / sd.clamp(min=_EPS)
    if mode == "localnorm":
        # Weighted local statistics. An unweighted local mean/variance at the edge of
        # the mask is computed partly from whatever the mask exists to exclude -- a
        # no-data void, or air beside the brain -- so the normalization is wrong
        # exactly where the deformation is largest, and the flow force it feeds is
        # wrong with it. With no mask this is the plain local z-score as before.
        if mask is not None:
            w = mask.float()
            wn = _separable_smooth_3d(w, sigma, kernel_type="gauss").clamp(min=_EPS)
            mu = _separable_smooth_3d(w * vol, sigma, kernel_type="gauss") / wn
            var = _separable_smooth_3d(w * vol * vol, sigma, kernel_type="gauss") / wn - mu * mu
        else:
            mu = _separable_smooth_3d(vol, sigma, kernel_type="gauss")
            var = _separable_smooth_3d(vol * vol, sigma, kernel_type="gauss") - mu * mu
        return (vol - mu) / var.clamp(min=_EPS).sqrt()
    raise ValueError(f"unknown match mode {mode!r}; choose from {MATCH_MODES}")


def _compose(a: Field, b: Field, grid_plan=None) -> Field:
    """Compose displacement fields: apply ``a`` first, then ``b``."""
    hdr: dict = {}
    c = compose_warp_then_warp(NonlinearWarp(*a, hdr), NonlinearWarp(*b, hdr), grid_plan=grid_plan)
    return c.xd, c.yd, c.zd


def _exp_field(
    v: Field, max_norm: float = 0.5, max_squarings: int = 8, grid_plan=None, n: int | None = None
) -> Field:
    """Exponentiate a stationary velocity field by scaling-and-squaring.

    ``exp(v)`` is the displacement field of the flow that ``v`` generates in unit time.
    Scale ``v`` down until its largest magnitude is below ``max_norm`` (where the
    field is trivially a diffeomorphism), then square by self-composition. This is what
    makes the diffeomorphic-demons update foldless by construction. ``n`` fixes the number
    of squarings, for a piece of a larger field.
    """
    if n is None:
        n = _squarings(_max_norm(v), max_norm, max_squarings)
    if n == 0:
        return v
    scale = 0.5**n
    f: Field = (v[0] * scale, v[1] * scale, v[2] * scale)
    for _ in range(n):
        f = _compose(f, f, grid_plan=grid_plan)
    return f


def _max_norm(v: Field) -> float:
    # max-then-sqrt, not sqrt-then-max: sqrt is monotone, so this is the same
    # scalar without a full 3-D sqrt over the velocity field. Kept as a tensor
    # op rather than math.sqrt so the sqrt still happens in the field's dtype —
    # widening to float64 first would shift it by ~1e-7 relative, which is
    # enough to flip the squaring-count comparison right at its boundary.
    if _fused_on_cpu(*v):
        from .volume_cpu import largest_norm_cpu

        return largest_norm_cpu(*v)
    return (v[0] ** 2 + v[1] ** 2 + v[2] ** 2).max().sqrt().item()


# A step capped at ``max_step`` = 1 halves to exactly ``max_norm``, so without slack the last
# digit of its norm chose one squaring or two, and the CPU and Metal fits parted there.
_SQUARING_SLACK = 1e-3


def _squarings(mag: float, max_norm: float = 0.5, max_squarings: int = 8) -> int:
    n = 0
    max_norm *= 1.0 + _SQUARING_SLACK
    while mag > max_norm and n < max_squarings:
        mag *= 0.5
        n += 1
    return n


def _step_with_fold_guard(
    update: Field, fwd: Field, cfg: OptiwarpConfig, grid_plan=None
) -> tuple[Field, Tensor, int]:
    """Apply one update to the running field without letting it fold locally.

    Returns ``(new_fwd, jacobian, n_damped)``. The composition that the guard has to
    perform anyway *is* the step, so a clean iteration pays one extra determinant and
    nothing else — the candidate is reused rather than recomputed. A damped retry changes
    the update inside a small box, so only what that can reach is recomputed.
    """
    if cfg.step_mode not in STEP_MODES:
        raise ValueError(f"unknown step_mode {cfg.step_mode!r}; choose from {STEP_MODES}")
    diffeo = cfg.step_mode == "diffeo"

    def _raw(u: Field, at: Field, plan, n: int) -> Field:
        """The step before the elastic smoothing."""
        if diffeo:
            return _compose(_exp_field(u, grid_plan=plan, n=n), at, grid_plan=plan)
        return (at[0] + u[0], at[1] + u[1], at[2] + u[2])

    def _apply(u: Field) -> tuple[Field, Field, Tensor, int]:
        n = _squarings(_max_norm(u)) if diffeo else 0
        raw = _raw(u, fwd, grid_plan, n)
        cand = _smooth_field(raw[0], raw[1], raw[2], cfg.total_sigma)
        return raw, cand, jacobian_determinant(*cand), n

    ux, uy, uz = update
    raw, cand, jac, n = _apply((ux, uy, uz))
    if cfg.fold_guard <= 0:
        return cand, jac, 0

    shape = jac.shape
    smooth_reach = max(1, int(3.0 * cfg.total_sigma + 0.5)) if cfg.total_sigma > 0 else 0

    def _reapply(u: Field, box) -> tuple[Field, Field, Tensor, int]:
        """:func:`_apply` when ``u`` changed inside ``box`` only since the last call."""
        size = _max_norm(u) if diffeo else 0.0
        n_new = _squarings(size)
        # A sample travels at most the step's size in all, plus one voxel of interpolation per
        # composition: how far the change spreads, and the margin a crop needs to be exact.
        reach = math.ceil(size) + n_new + 2 if diffeo else 0
        changed = _grow_region(box, reach, shape)
        read = _grow_region(changed, reach, shape)
        smoothed = _grow_region(changed, smooth_reach, shape)
        smooth_read = _grow_region(smoothed, smooth_reach, shape)
        if n_new != n or 2 * _box_voxels(smooth_read) > jac.numel():
            return _apply(u)
        part = _raw(tuple(c[read] for c in u), tuple(c[read] for c in fwd), None, n)  # type: ignore[arg-type]
        new_raw: Field = (raw[0].clone(), raw[1].clone(), raw[2].clone())
        for c, q in zip(new_raw, part, strict=True):
            c[changed] = q[_inside(changed, read)]
        part = _smooth_field(*(c[smooth_read] for c in new_raw), cfg.total_sigma)
        new_cand: Field = (cand[0].clone(), cand[1].clone(), cand[2].clone())
        for c, q in zip(new_cand, part, strict=True):
            c[smoothed] = q[_inside(smoothed, smooth_read)]
        new_jac = _jacobian_refreshed_in(new_cand, jac, _grow_region(smoothed, 1, shape))
        return new_raw, new_cand, new_jac, n

    best_cand, best_jac = cand, jac
    damped = 0
    for _ in range(cfg.fold_damp_rounds):
        if float(best_jac.min()) >= cfg.jac_floor:
            break
        # A local backtracking line search, not a veto. Each round halves the step in
        # the offending neighbourhood (strength 0.5) rather than cancelling it, so the
        # region keeps moving — just less far. Freezing it outright was measurably
        # worse: the level found its best legal iterate at 3 and then spent 56 more
        # fighting the clamp, ending at a worse cost than an unguarded fold.
        mask, box = _fold_damping_mask_and_region(best_jac, cfg.jac_floor, cfg.fold_guard)
        keep = 1.0 - mask
        ux, uy, uz = ux * keep, uy * keep, uz * keep
        step = (ux, uy, uz)
        raw, cand, jac, n = _apply(step) if box is None else _reapply(step, box)
        damped += 1
        # Keep whichever candidate is furthest from folding, so a round that
        # somehow made things worse cannot be what the level walks away with.
        if float(jac.min()) > float(best_jac.min()):
            best_cand, best_jac = cand, jac
    if float(best_jac.min()) < cfg.jac_floor:
        return fwd, jacobian_determinant(*fwd), damped
    return best_cand, best_jac, damped


Box = tuple[slice, slice, slice]


def _box_voxels(box: Box) -> int:
    return math.prod(b.stop - b.start for b in box)


def _inside(box: Box, outer: Box) -> Box:
    """``box`` in the coordinates of a crop taken at ``outer``."""
    z, y, x = (slice(b.start - o.start, b.stop - o.start) for b, o in zip(box, outer, strict=True))
    return z, y, x


def _resize_flow_field(fwd: Field, target: tuple[int, int, int], cfg: OptiwarpConfig) -> Field:
    """Transfer a flow to a new grid, checking topology on that grid."""
    resized = _resize_field(*fwd, target)
    if cfg.fold_guard <= 0:
        return resized

    def _legal(j: Tensor) -> bool:
        return bool(torch.isfinite(j).all()) and float(j.min()) >= cfg.jac_floor

    # Positive determinants at coarse nodes do not guarantee positivity between them,
    # and a level's best field sits right at the floor. What goes negative on the
    # finer grid is local detail, so repair it locally: blend toward a smoothed copy
    # only around the offending voxels. Two things this is deliberately not:
    #  - Halving the whole field. That was the only repair, and one voxel at -0.08
    #    threw away half of a level's warp everywhere (seen as a jump back toward the
    #    start in the -movie at every level boundary).
    #  - Shrinking displacement locally, as the step guard does. Steps are ~1 voxel,
    #    but an accumulated field is several, and the damping mask's edge times that
    #    magnitude is itself a new fold. Smoothing changes the field by its local
    #    detail only, so the blend edge stays small.
    jac = jacobian_determinant(*resized)
    if _legal(jac):
        return resized
    for rnd in range(8):
        blend = _fold_damping_mask(jac, cfg.jac_floor, 1.0)
        smooth = _smooth_field(resized[0], resized[1], resized[2], 1.0)
        resized = tuple(c + blend * (s - c) for c, s in zip(resized, smooth, strict=True))  # type: ignore[assignment]
        jac = jacobian_determinant(*resized)
        if _legal(jac):
            if cfg.verb >= 1:
                print(
                    f"optiwarp: smoothed transferred displacement locally ({rnd + 1} rounds) for topology"
                )
            return resized

    # Last resort: backtrack the whole displacement toward identity.
    for attempt in range(17):
        jac = jacobian_determinant(*resized)
        if bool(torch.isfinite(jac).all()) and float(jac.min()) >= cfg.jac_floor:
            if attempt and cfg.verb >= 1:
                print(
                    f"optiwarp: reduced transferred displacement by {0.5**attempt:g} for topology"
                )
            return resized
        resized = tuple(c * 0.5 for c in resized)
    raise ValueError("Could not transfer a finite, legal flow field to the next grid")


# ---------------------------------------------------------------------------
# Flow models: three ways to close the brightness-constancy equation
# ---------------------------------------------------------------------------


def _flow_demons(
    warped: Tensor, fixed: Tensor, grad: tuple[Tensor, Tensor, Tensor], noise: float
) -> Field:
    """Thirion demons force with the Cachier/Vercauteren regularized denominator.

    The minimum-norm solution of ``delta . g + diff = 0`` is ``-diff * g / |g|^2``, which
    blows up in flat regions. Adding ``diff^2 / K^2`` to the denominator bounds the step
    at ``K/2`` voxels and smoothly kills the force where gradient information is absent.
    """
    if _fused_on_cpu(warped, fixed, *grad):
        from .volume_cpu import demons_cpu

        return demons_cpu(warped, fixed, grad, noise, _EPS)
    gx, gy, gz = grad
    diff = warped - fixed
    denom = gx * gx + gy * gy + gz * gz + (diff * diff) / (noise * noise)
    scale = -diff / denom.clamp(min=_EPS)
    return scale * gx, scale * gy, scale * gz


def _flow_lk(
    warped: Tensor,
    fixed: Tensor,
    grad: tuple[Tensor, Tensor, Tensor],
    radius: int,
    reg: float,
    weight: Tensor | None = None,
    *,
    gradient_weight: float = 0.0,
    fixed_grad: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Field:
    """Lucas-Kanade: per-voxel 3x3 least squares over a box neighbourhood.

    Assumes the displacement is constant across a ``(2r+1)^3`` window, giving the normal
    equations ``A delta = b`` with ``A = sum(g g^T)`` and ``b = -sum(g * diff)`` over the
    window (both computed as box sums, i.e. separable smoothing). Solved in closed form
    by cofactor inversion — a batched ``linalg.solve`` over every voxel would allocate a
    (N,3,3) system and is pure overhead for a fixed 3x3.

    ``weight`` makes it *weighted* least squares. Masking the resulting update is not
    the same thing and is not enough: a window straddling the mask edge still builds
    its structure tensor from voxels the mask excludes, so the solve is driven by a
    no-data boundary or by air. Folding the weight into the box sums means each window
    is fit only to the data it is allowed to see.

    With ``gradient_weight > 0``, add the three gradient residuals and their
    Hessian rows to these same normal equations. This is a local translation
    approximation, not a full variational solver; see Gradient constancy flow
    in the companion wiki and Brox et al. (2004) for the data-term motivation.
    """
    diff = warped - fixed

    hessian = tuple(_grad3(g) for g in grad) if gradient_weight > 0 else ()
    reference_grad = (
        fixed_grad if fixed_grad is not None else (_grad3(fixed) if gradient_weight > 0 else grad)
    )

    if (
        warped.device.type == "cpu"
        and warped.dtype == torch.float32
        and not torch.compiler.is_compiling()
    ):
        from .flow_cpu import flow_lk_cpu

        channels = [(diff, grad, 1.0)]
        for c, row in enumerate(hessian):
            channels.append((grad[c] - reference_grad[c], row, gradient_weight))
        return flow_lk_cpu(channels, weight, radius, reg)

    def raw_moment(i: int, j: int) -> Tensor:
        value = grad[i] * grad[j]
        for row in hessian:
            value = value + gradient_weight * row[i] * row[j]
        return value * weight if weight is not None else value

    def raw_rhs(i: int) -> Tensor:
        value = grad[i] * diff
        for channel, row in enumerate(hessian):
            value = value + gradient_weight * row[i] * (grad[channel] - reference_grad[channel])
        return -(value * weight) if weight is not None else -value

    # Batch all 9 moment/RHS channels into one separable box smooth instead of 9 calls.
    from .cost import _conv1d_along_axis, _make_kernel_1d

    stack9 = torch.stack(
        (
            raw_moment(0, 0),
            raw_moment(1, 1),
            raw_moment(2, 2),
            raw_moment(0, 1),
            raw_moment(0, 2),
            raw_moment(1, 2),
            raw_rhs(0),
            raw_rhs(1),
            raw_rhs(2),
        ),
        dim=0,
    )[None]
    hessian = ()
    k1d = _make_kernel_1d("box", float(radius), warped.device).to(dtype=warped.dtype)
    for axis in (2, 3, 4):
        if stack9.shape[axis] > 1:
            stack9 = _conv1d_along_axis(stack9, k1d, axis, 9)
    a11, a22, a33, a12, a13, a23, b1, b2, b3 = stack9[0].unbind(0)

    # Ridge scaled to the typical structure-tensor magnitude, so `reg` is unitless.
    tiny = torch.finfo(warped.dtype).tiny
    lam = reg * ((a11 + a22 + a33).mean() / 3.0).clamp(min=tiny)
    a11 = a11 + lam
    a22 = a22 + lam
    a33 = a33 + lam

    # Cofactors cube the matrix scale in the determinant. Normalize the system
    # first so a low-contrast neighbourhood is not mistaken for a singular one.
    scale = (a11 + a22 + a33).clamp(min=tiny)
    a11, a22, a33 = a11 / scale, a22 / scale, a33 / scale
    a12, a13, a23 = a12 / scale, a13 / scale, a23 / scale
    b1, b2, b3 = b1 / scale, b2 / scale, b3 / scale

    c11 = a22 * a33 - a23 * a23
    c12 = a13 * a23 - a12 * a33
    c13 = a12 * a23 - a13 * a22
    c22 = a11 * a33 - a13 * a13
    c23 = a12 * a13 - a11 * a23
    c33 = a11 * a22 - a12 * a12
    det = a11 * c11 + a12 * c12 + a13 * c13
    inv_det = 1.0 / det.clamp(min=tiny)

    dx = (c11 * b1 + c12 * b2 + c13 * b3) * inv_det
    dy = (c12 * b1 + c22 * b2 + c23 * b3) * inv_det
    dz = (c13 * b1 + c23 * b2 + c33 * b3) * inv_det
    return dx, dy, dz


def _fused_relax(vol: Tensor):
    """``flow_triton.relax_x`` where the fused CUDA kernels run (see ``fused_blur``), else None."""
    from fastfuncstuff.stats.smooth3d import fused_blur

    if vol.shape[-1] < 2 or torch.compiler.is_compiling() or fused_blur(vol) is None:
        return None
    from .flow_triton import relax_x

    return relax_x


def _flow_hs(
    warped: Tensor,
    fixed: Tensor,
    grad: tuple[Tensor, Tensor, Tensor],
    alpha: float,
    n_iter: int,
) -> Field:
    """Horn-Schunck: close the flow equation with a global smoothness prior.

    Jacobi iteration of the Euler-Lagrange equations: each voxel's flow relaxes toward
    its neighbourhood average, corrected along the gradient by the residual brightness
    error. The neighbourhood average uses a small Gaussian rather than the classic
    weighted 6/12-neighbour stencil (separable, and the difference is a constant factor
    absorbed into ``alpha``).
    """
    gx, gy, gz = grad
    if warped.device.type == "cpu" and not torch.compiler.is_compiling():
        from .cost import _make_kernel_1d
        from .hs_cpu import flow_hs_cpu

        k1d = _make_kernel_1d("gauss", 1.0, warped.device).to(dtype=warped.dtype)
        return flow_hs_cpu(warped, fixed, gx, gy, gz, alpha, n_iter, k1d)
    diff = warped - fixed
    inv_denom = 1.0 / (alpha * alpha + gx * gx + gy * gy + gz * gz).clamp(min=_EPS)
    from .cost import _conv1d_along_axis, _make_kernel_1d

    k1d = _make_kernel_1d("gauss", 1.0, warped.device).to(dtype=warped.dtype)
    if (
        warped.device.type == "mps"
        and warped.dtype == torch.float32
        and not torch.compiler.is_compiling()
    ):
        from fastfuncstuff.metal_kernels import horn_schunck_metal

        return horn_schunck_metal(grad, diff, inv_denom, k1d, n_iter)
    g3 = torch.stack((gx, gy, gz), dim=0)[None]
    # The first step starts from no flow, whose neighbourhood average is zero.
    d3 = -g3 * (diff * inv_denom)[None, None] if n_iter > 0 else torch.zeros_like(g3)
    relax = _fused_relax(warped)
    for _ in range(n_iter - 1):
        a3 = d3
        for axis in (2, 3) if relax else (2, 3, 4):
            if a3.shape[axis] > 1:
                a3 = _conv1d_along_axis(a3, k1d, axis, 3)
        if relax:
            d3 = relax(a3, grad, diff, inv_denom, k1d)
            continue
        resid = ((g3 * a3).sum(dim=1, keepdim=True) + diff[None, None]) * inv_denom[None, None]
        d3 = a3 - g3 * resid
    return d3[0, 0], d3[0, 1], d3[0, 2]


def _flow_update(
    warped: Tensor,
    fixed: Tensor,
    fixed_grad: tuple[Tensor, Tensor, Tensor],
    cfg: OptiwarpConfig,
    weight: Tensor | None = None,
) -> Field:
    """One optical-flow displacement increment for the current warped image."""
    grad = _grad3(warped)
    if cfg.symmetric_force and cfg.force in ("demons", "hs"):
        for g, gf in zip(grad, fixed_grad, strict=True):
            g.add_(gf).mul_(0.5)
    if cfg.force == "demons":
        return _flow_demons(warped, fixed, grad, cfg.demons_noise)
    if cfg.force == "lk":
        return _flow_lk(warped, fixed, grad, cfg.lk_radius, cfg.lk_reg, weight)
    if cfg.force == "gradient":
        update = _flow_lk(
            warped,
            fixed,
            grad,
            cfg.lk_radius,
            cfg.lk_reg,
            weight,
            gradient_weight=cfg.gradient_weight,
            fixed_grad=fixed_grad,
        )
        # A poorly constrained neighbourhood must not throttle every other voxel.
        norm = torch.sqrt(update[0] ** 2 + update[1] ** 2 + update[2] ** 2)
        scale = (norm / cfg.max_step).clamp(min=1.0)
        return update[0] / scale, update[1] / scale, update[2] / scale
    if cfg.force == "hs":
        return _flow_hs(warped, fixed, grad, cfg.hs_alpha, cfg.hs_iters)
    raise ValueError(f"unknown force {cfg.force!r}; choose from {FORCES}")


# ---------------------------------------------------------------------------
# One pyramid level
# ---------------------------------------------------------------------------


def _mean_square_correlation(moments: tuple[Tensor, ...], weight: Tensor) -> float:
    if _fused_on_cpu(*moments, weight):
        from .volume_cpu import local_square_cpu

        return local_square_cpu(moments, weight, _EPS)
    wn = moments[0].clamp(min=_EPS)
    am = moments[1] / wn
    bm = moments[2] / wn
    cov = moments[5] / wn - am * bm
    va = (moments[3] / wn - am * am).clamp(min=_EPS)
    vb = (moments[4] / wn - bm * bm).clamp(min=_EPS)
    cc = cov * cov / (va * vb)
    return float((weight * cc).sum() / weight.sum().clamp(min=_EPS))


def _optiflow_level(
    fixed: Tensor,
    moving: Tensor,
    weight: Tensor,
    fwd: Field,
    n_iter: int,
    cfg: OptiwarpConfig,
    level_tag: str = "",
    guard: tuple[Tensor, ...] | None = None,
    recorder: WarpMovieRecorder | None = None,
) -> tuple[Field, float, LevelStats]:
    """Run up to ``n_iter`` optical-flow updates at one resolution.

    Returns the **best-metric** field seen, not the last. Like greedy SyN, demons-style
    flow overshoots: the metric falls, then wanders once the update is chasing noise.
    Snapshotting the best iterate makes "run to exhaustion" safe.

    "Best" means best *among legal iterates* when ``fold_aware_best`` is set. Judging
    it on the image metric alone is what made the snapshot prefer a folded field: the
    fold is why the metric improved.
    """
    flags = cfg.warp_flags
    window = cfg.convergence_window
    fixed_grad = _grad3(fixed)
    nz, ny, nx = fixed.shape
    voxel_grid = torch.meshgrid(
        torch.arange(nz, dtype=fixed.dtype, device=fixed.device),
        torch.arange(ny, dtype=fixed.dtype, device=fixed.device),
        torch.arange(nx, dtype=fixed.dtype, device=fixed.device),
        indexing="ij",
    )
    grid_plan = make_voxel_grid_plan((nz, ny, nx), fixed.device)

    # Two running bests: lowest-cost *legal*, and lowest-cost of any kind. The second
    # is a fallback for a level that inherits an already-folded field from the level
    # above, where nothing it can produce is legal and returning nothing helps no one.
    best_cost, best_iter = float("inf"), 0
    best = fwd  # nothing below writes into a field, so the best ones need no copy
    any_cost, any_iter = float("inf"), 0
    any_best = fwd
    costs: list[float] = []
    jac = jacobian_determinant(*fwd)
    n_damped = 0

    fixed_moments = None
    if cfg.metric in ("lpa", "lpc"):
        fixed_moments = _smoothed_weighted_fixed_moments_3d(
            fixed, weight, cfg.lpa_sigma, cfg.lpa_kernel
        )
    elif cfg.metric == "cc":
        fixed_moments = _smoothed_weighted_fixed_moments_3d(
            fixed, weight, float(cfg.cc_radius), "box"
        )

    bar = None
    if _tqdm is not None and cfg.verb >= 1 and n_iter >= 5:
        bar = _tqdm(total=n_iter, desc=f"optiflow {level_tag}", leave=True)

    with torch.no_grad():
        for _ in range(n_iter):
            # Past the edge repeats the edge. Dropping to 0 half a voxel out was a cliff, and
            # rounding decided which side an outward-pushed edge voxel fell.
            warped = _warp_diff(moving, fwd[0], fwd[1], fwd[2], voxel_grid=voxel_grid)

            if fixed_moments is not None:
                if cfg.metric == "cc":
                    moments = _smoothed_weighted_moments_3d_from_fixed(
                        warped,
                        fixed,
                        weight,
                        float(cfg.cc_radius),
                        "box",
                        fixed_moments,
                    )
                    cost_val = -_mean_square_correlation(moments, weight)
                else:
                    moments = _smoothed_weighted_moments_3d_from_fixed(
                        warped,
                        fixed,
                        weight,
                        cfg.lpa_sigma,
                        cfg.lpa_kernel,
                        fixed_moments,
                    )
                    correlation = (
                        _lpa_from_moments(moments, weight)
                        if cfg.metric == "lpa"
                        else _lpc_from_moments(moments, weight)
                    )
                    cost_val = float(-correlation)
            else:
                cost_val = float(
                    image_metric(
                        warped,
                        fixed,
                        weight,
                        metric=cfg.metric,
                        cc_radius=cfg.cc_radius,
                        lpa_sigma=cfg.lpa_sigma,
                        lpa_kernel=cfg.lpa_kernel,
                    )
                )
            costs.append(cost_val)
            if recorder is not None and recorder.tick():
                recorder.capture_displacement(
                    fwd, label=f"{level_tag}  it {len(costs) - 1}  cost {cost_val:.5f}"
                )
            # The legality of `fwd` was established when it was built, at the end of
            # the previous iteration, so no determinant is recomputed here.
            legal = not cfg.fold_aware_best or float(jac.min()) >= cfg.jac_floor
            if cost_val < any_cost:
                any_cost, any_iter = cost_val, len(costs) - 1
                any_best = fwd
            if cost_val < best_cost and legal:
                best_cost, best_iter = cost_val, len(costs) - 1
                best = fwd

            if bar is not None:
                bar.update(1)
                bar.set_postfix(cost=f"{cost_val:.5f}", best=f"{best_cost:.5f}")

            if window > 0 and len(costs) >= window:
                if (
                    _convergence_value(costs, window, relative_to_initial=True)
                    < cfg.convergence_threshold
                ):
                    break

            ux, uy, uz = _flow_update(warped, fixed, fixed_grad, cfg, weight)

            # Drive the flow only from voxels the metric cares about; an unmasked
            # background gradient otherwise pulls the field outward at the edges.
            for c in (ux, uy, uz):
                c.mul_(weight)

            # Fluid regularization, then step-size control.
            ux, uy, uz = _smooth_field(ux, uy, uz, cfg.update_sigma)
            # Drop whatever of the update points into a no-data region, leaving both
            # tangential directions free. After the smoothing, so the fluid step cannot
            # reintroduce a normal component from a neighbour.
            if guard is not None:
                ux, uy, uz = _apply_void_guard(ux, uy, uz, guard, cfg.void_guard)
            if flags:
                ux, uy, uz = _apply_axis_flags(ux, uy, uz, flags)
            mag = _max_norm((ux, uy, uz))
            if mag > _EPS and mag > cfg.max_step:
                s = cfg.max_step / mag
                for c in (ux, uy, uz):
                    c.mul_(s)

            # Compose "update first, then the running field": the new warped image is
            # W(p + u(p)), the compositive demons update. The elastic smoothing and
            # the local anti-fold damping happen inside, because the guard needs the
            # composed-and-smoothed field to judge and there is no reason to build it
            # twice.
            fwd, jac, damped = _step_with_fold_guard((ux, uy, uz), fwd, cfg, grid_plan=grid_plan)
            n_damped += 1 if damped else 0
            if flags:
                fwd = _apply_axis_flags(fwd[0], fwd[1], fwd[2], flags)
                jac = jacobian_determinant(*fwd)

    if bar is not None:
        bar.close()

    fold_fallback = best_cost == float("inf") and any_cost < float("inf")
    if fold_fallback:
        best, best_cost, best_iter = any_best, any_cost, any_iter

    stats = LevelStats(
        iters_run=len(costs),
        best_iter=best_iter,
        n_iter_cap=n_iter,
        early_stopped=len(costs) < n_iter,
        damped_iters=n_damped,
        best_cost=best_cost,
        fold_fallback=fold_fallback,
    )
    if cfg.verb >= 1:
        print(f"  {level_tag}: {stats.describe()}")
    return best, best_cost, stats


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


@dataclass
class OptiwarpResult:
    """Outputs of :func:`optiwarp`. All fields are (nz, ny, nx) in voxel units."""

    warped: Tensor
    """Moving image resampled into fixed space."""

    fwd: Field
    """moving->fixed total warp (use this to resample moving into fixed space)."""

    inv: Field
    """fixed->moving warp, by numerical inversion of ``fwd``."""

    jacobian: Tensor
    """Per-voxel determinant of ``I + grad(fwd)``; <=0 means a folded voxel."""

    cost: float = float("nan")
    """Best monitoring-metric value reached (lower = better)."""

    min_jacobian: float = float("nan")
    """Minimum of ``jacobian`` — the headline foldedness diagnostic."""

    levels: list[LevelStats] = dc_field(default_factory=list)
    """Per-level convergence telemetry: how many iterations ran, which one was kept,
    and whether the level was starved or over-ran. See :class:`formwarp.LevelStats`."""


def optiwarp(
    fixed: Tensor,
    moving: Tensor,
    weight: Tensor | None = None,
    mask: Tensor | None = None,
    fixed_cover: Tensor | None = None,
    moving_cover: Tensor | None = None,
    config: OptiwarpConfig | None = None,
    device: torch.device | None = None,
    recorder: WarpMovieRecorder | None = None,
) -> OptiwarpResult:
    """Register ``moving`` to ``fixed`` by multiresolution 3-D optical flow.

    Assumes the two images already agree in the affine sense (run ``ffs_allineate``
    first); this solves for the residual nonlinear deformation only.

    Args:
        fixed: (nz, ny, nx) fixed/target image (the ``-base``).
        moving: (nz, ny, nx) moving image to deform (the ``-source``).
        weight: Optional (nz, ny, nx) weight image. Weights both the monitoring metric
            and the flow force. Defaults to ones (or ``mask`` if given).
        mask: Optional (nz, ny, nx) mask; used as a binary weight when ``weight`` is None.
        fixed_cover: Optional (nz, ny, nx) mask of where ``fixed`` holds real data.
        moving_cover: Optional (nz, ny, nx) mask of where ``moving`` holds real data.
            Both are excluded from the metric and the flow force, *and* cross-filled
            so the void presents no edge -- which matters more here than for SyN,
            since ``-match gradmag`` is built out of edges.
        config: :class:`OptiwarpConfig`. Uses defaults if None.
        device: Torch device. Inferred from ``fixed`` if None.
        recorder: Optional :class:`~fastfuncstuff.viz.warp_movie.WarpMovieRecorder`
            on the full grid. Captures the source through the running field during
            each level, plus each level's returned (best) field as a pinned frame.

    Returns:
        :class:`OptiwarpResult` with the moving->fixed warp, its inverse, the warped
        image and the Jacobian map.
    """
    cfg = config if config is not None else OptiwarpConfig()
    if cfg.gradient_weight < 0 or not isfinite(cfg.gradient_weight):
        raise ValueError("gradient_weight must be finite and nonnegative")
    if cfg.max_step <= 0 or not isfinite(cfg.max_step):
        raise ValueError("max_step must be positive")
    if device is None:
        device = fixed.device
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    fixed = fixed.float().to(device)
    moving = moving.float().to(device)
    full_shape: tuple[int, int, int] = tuple(fixed.shape)  # type: ignore[assignment]
    memory_engine = "optiwarp_gradient" if cfg.force == "gradient" else "optiwarp"
    predicted, available = plan_nonlinear_memory(full_shape, device, memory_engine)
    if predicted > available and cfg.verb >= 1:
        print(
            f"WARNING: estimated optical-flow peak {predicted / 2**30:.1f} GiB exceeds "
            f"the {available / 2**30:.1f} GiB safe memory budget; use stronger shrink factors."
        )

    if weight is not None:
        weight = weight.float().to(device)
    if mask is not None:
        mask = mask.float().to(device)

    # Exclude each image's no-data region and cross-fill it from the other, so the
    # void presents no edge for the flow to chase. Metric/force only -- ``moving`` is
    # untouched, so the warped output keeps honest zeros. See mask.cross_fill_no_data.
    f_metric, m_metric, cover = cross_fill_no_data(fixed, moving, fixed_cover, moving_cover)
    if cover is not None:
        if weight is not None:
            weight = weight * cover.float()
        else:
            mask = cover.float() if mask is None else mask * cover.float()

    n_levels = len(cfg.shrink_factors)
    if not (len(cfg.smoothing_sigmas) == len(cfg.iterations) == n_levels):
        raise ValueError("shrink_factors, smoothing_sigmas and iterations must have equal length")

    fwd: Field = (
        torch.zeros(full_shape, device=device),
        torch.zeros(full_shape, device=device),
        torch.zeros(full_shape, device=device),
    )
    best_cost = float("nan")
    level_stats: list[LevelStats] = []

    for lev in range(n_levels):
        factor = cfg.shrink_factors[lev]
        sigma = cfg.smoothing_sigmas[lev]
        n_iter = cfg.iterations[lev]
        target = _shrunk_shape(full_shape, factor)

        f_lvl = _resize_volume(
            _separable_smooth_3d(f_metric, sigma) if sigma > 0 else f_metric, target
        )
        m_lvl = _resize_volume(
            _separable_smooth_3d(m_metric, sigma) if sigma > 0 else m_metric, target
        )

        if weight is not None:
            w_lvl = _resize_volume(weight, target).clamp(min=0.0)
        elif mask is not None:
            w_lvl = (_resize_volume(mask, target) > 0.5).float()
        else:
            w_lvl = torch.ones(target, device=device)

        # Intensity prep is per-level: the local-norm neighbourhood must scale with the
        # grid, and prepping the full-res image once would blur differently per level.
        m_bin = (w_lvl > 0.5) if (weight is not None or mask is not None) else None
        f_prep = prep_intensity(f_lvl, cfg.match, cfg.match_sigma, m_bin)
        m_prep = prep_intensity(m_lvl, cfg.match, cfg.match_sigma, m_bin)

        fwd = _resize_flow_field(fwd, target, cfg)

        if cfg.verb >= 1:
            print(
                f"optiwarp: level {lev + 1}/{n_levels} shrink={factor} "
                f"smooth={sigma:g}vox grid={target[2]}x{target[1]}x{target[0]} "
                f"iters={n_iter} force={cfg.force} match={cfg.match}"
            )

        # Rebuilt per level: the normal is grid-relative, so it must be measured on
        # the grid the updates live on.
        guard = None
        if cover is not None and cfg.void_guard > 0.0:
            guard = _void_guard_field(_resize_volume(cover.float(), target))

        fwd, best_cost, stats = _optiflow_level(
            f_prep,
            m_prep,
            w_lvl,
            fwd,
            n_iter,
            cfg,
            level_tag=f"L{lev + 1}/{n_levels} shrink {factor}",
            guard=guard,
            recorder=recorder,
        )
        level_stats.append(stats)
        if recorder is not None:
            # The level returns its best iterate, not its last; pin that so the movie
            # shows the jump back rather than implying the wander was kept.
            recorder.capture_displacement(
                fwd,
                label=f"L{lev + 1}/{n_levels} shrink {factor}  best @ it {stats.best_iter}"
                f"  cost {best_cost:.5f}",
                pinned=True,
            )

    fwd = _resize_flow_field(fwd, full_shape, cfg)

    if cfg.final_qwarp:
        fwd = _run_final_qwarp(fixed, moving, weight, mask, fwd, cfg, device)

    inv = invert_displacement_field(*fwd, cfg.invert_iters)
    jac = jacobian_determinant(*fwd)
    min_jac = float(jac.min())
    if cfg.verb >= 1:
        n_fold = int((jac <= 0).sum())
        print(
            f"optiwarp: min Jacobian {min_jac:.4f}"
            + (f", {n_fold} folded voxels" if n_fold else ", no folding")
        )

    warped = warp_image(moving, fwd[0], fwd[1], fwd[2], mode=cfg.final_interp)
    return OptiwarpResult(
        warped=warped,
        fwd=fwd,
        inv=inv,
        jacobian=jac,
        cost=best_cost,
        min_jacobian=min_jac,
        levels=level_stats,
    )


def _run_final_qwarp(
    fixed: Tensor,
    moving: Tensor,
    weight: Tensor | None,
    mask: Tensor | None,
    fwd: Field,
    cfg: OptiwarpConfig,
    device: torch.device,
) -> Field:
    """Polish the flow field with the 3dQwarp engine, initialized from it.

    Optical flow finds the deformation; patch optimization against the actual image
    cost nails the residual fraction of a voxel that the smoothness prior smeared out.
    Run with ``pad=False`` so the returned warp stays on the base grid and composes
    with everything else this module produces.

    ``reject_worse_levels`` defaults **on** here, unlike a standalone qwarp run. Coming
    in from a converged flow field the fit is already good, so the finest patch levels
    have little left to win and can lose: measured on a phantom, the polish walked the
    global cost from -0.999 back to -0.969 across the last two levels. Rejecting a level
    that degrades the fit is what makes the hand-off a strict improvement.
    """
    from .warp import QwarpConfig, qwarp

    qcfg = cfg.qwarp_config
    if qcfg is None:
        qcfg = QwarpConfig(
            warp_flags=cfg.warp_flags,
            verb=cfg.verb,
            final_interp=cfg.final_interp,
            reject_worse_levels=True,
        )
    if cfg.verb >= 1:
        print(f"optiwarp: handing off to the qwarp engine (minpatch={qcfg.minpatch})")

    _, qxd, qyd, qzd = qwarp(
        fixed,
        moving,
        weight=weight,
        mask=(mask.byte() if mask is not None else None),
        initial_warp=fwd,
        config=qcfg,
        device=device,
        pad=False,
    )
    return qxd, qyd, qzd
