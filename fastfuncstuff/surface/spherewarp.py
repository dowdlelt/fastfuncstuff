"""Spherical registration: a smooth, invertible warp of one sphere onto another.

The problem MSM solves (Robinson 2014, 2018), in the toolbox's continuous, GPU-first
style. See the wiki note [[Spherical registration (spherewarp)]] for the design and
what was measured.

* **Grids.** A template grid (regular icosphere, default level 6) in the template's
  frame and a moving grid (default level 7) in the moving sphere's starting frame
  (``sphere.reg`` to refine FreeSurfer, or ``sphere`` from scratch). Native data are
  resampled onto the moving grid once; everything afterwards is icosphere sampling,
  which :mod:`surface.icosphere` does exactly and differentiably.
* **The warp** ``phi`` maps template points to moving points: the warped moving data
  at template point ``X`` are ``M(phi(X))``. Each resolution level adds a stationary
  velocity field ``v`` on a coarse control icosphere, integrated by scaling and
  squaring on the sphere, ``phi <- phi o exp(v)``. ``exp(-v)`` is the exact inverse,
  which is what turns the result into a new registered sphere for the native
  vertices: ``phi^-1(x_n)``.
* **Cost.** Weighted squared differences of z-scored channels (divided by the
  template's variance when it has one, as ``mris_register`` does), plus MSM's
  hyperelastic strain energy on the template grid's triangles,
  ``W = mu/2 (R^k + R^-k - 2) + kappa/2 (J^k + J^-k - 2)`` with ``k = 2``, where for
  a 2-D deformation gradient ``R + 1/R = |F|^2 / J`` makes it closed-form. Strain is
  measured against where the registration started, on the sphere or on the
  subject's midthickness, and a barrier keeps every triangle's orientation.
* **Optimiser.** Adam on the control-point velocities, coarse to fine: each level
  smooths the data less, refines the control grid and weakens the strain weight.

Fields on a grid are ``(V, 3)`` unit vectors; interpolating one at moving points
interpolates its displacement and renormalises, which keeps near-identity maps
accurate to second order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.utils import cpu_if_mps, deterministic_scatter

from .icosphere import Icosphere, icosphere, mean_spacing_mm

__all__ = [
    "DEFAULT_LEVELS",
    "FOLDING_CHANNELS",
    "Level",
    "MovingData",
    "NativeHemi",
    "SphereWarpResult",
    "TemplateData",
    "apply_to_points",
    "load_subject",
    "native_registered_sphere",
    "read_vertex_values",
    "register",
    "register_group",
    "strain_energy",
    "template_from_atlas",
    "template_from_group",
    "triangle_distortion",
    "unbias",
    "warped_channels",
]

#: Strain moduli from Robinson 2018 (kappa : mu = 4 : 1, k = 2), tuned there for HCP.
KAPPA = 1.6
MU = 0.4


@dataclass
class Level:
    """One resolution level of the coarse-to-fine schedule."""

    control: int  # control icosphere level (2 = 162 points, 5 = 10242)
    fwhm: float  # data smoothing on a radius-100 sphere, mm
    iters: int = 150
    strain: float = 1.0  # weight of the strain energy against the data term
    #: Per-channel weight multipliers by name (missing names keep 1).
    weights: dict[str, float] = field(default_factory=dict)


#: Folding schedule: the inflated-surface curvature carries the coarse levels and
#: curv only joins when the control grid is fine enough to follow it, the order
#: ``mris_register`` uses its three atlas fields in.
DEFAULT_LEVELS = (
    Level(control=2, fwhm=24.0, iters=150, strain=1.0, weights={"curv": 0.0}),
    Level(control=3, fwhm=12.0, iters=150, strain=0.5, weights={"curv": 0.25}),
    Level(control=4, fwhm=6.0, iters=150, strain=0.25, weights={"inflated.H": 0.5}),
    Level(control=5, fwhm=3.0, iters=150, strain=0.15, weights={"inflated.H": 0.25}),
)


@dataclass
class TemplateData:
    """What to match, on the template grid (icosphere ``grid_level``, template frame)."""

    names: list[str]
    mean: np.ndarray  # (V, C)
    variance: np.ndarray | None = None  # (V, C) or None = equal weight everywhere
    mask: np.ndarray | None = None  # (V,) bool; None = everywhere
    grid_level: int = 6


@dataclass
class MovingData:
    """The subject's channels on the moving grid (icosphere ``grid_level``, start frame)."""

    names: list[str]
    data: np.ndarray  # (V, C)
    mask: np.ndarray | None = None  # (V,) bool, e.g. cortex (medial wall out)
    anat: np.ndarray | None = None  # (V, 3) midthickness mm, for anatomical strain
    grid_level: int = 7


@dataclass
class SphereWarpResult:
    """The warp as two fields on the template grid's vertices.

    ``forward[i]``: where template point ``X_i`` lands on the moving sphere.
    ``inverse[i]``: where moving-frame point ``X_i`` lands on the template.
    """

    grid_level: int
    forward: np.ndarray  # (V, 3) unit
    inverse: np.ndarray  # (V, 3) unit
    start: np.ndarray  # (V, 3) the forward map registration started from
    history: list[dict] = field(default_factory=list)
    rotation: np.ndarray | None = None  # (3, 3) initial rotation, when searched


# -- field algebra ------------------------------------------------------------------
def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-30)


def _sample_field(ico: Icosphere, fld, points, level: int):
    """``fld`` (a near-identity map on ``level``'s vertices) evaluated at ``points``."""
    v, _ = ico.tensors(points.device, points.dtype)
    disp = fld - v[: ico.n_vertices(level)]
    return _unit(points + ico.sample(disp, points, level))


def _compose(ico: Icosphere, a, b, level: int):
    """``a o b`` for two maps given at the grid vertices: ``a(b(X))``."""
    return _sample_field(ico, a, b, level)


def _exp(ico: Icosphere, vel, level: int, steps: int = 4):
    """``exp(vel)`` by scaling and squaring; ``vel`` tangent at the grid vertices."""
    v, _ = ico.tensors(vel.device, vel.dtype)
    x = v[: ico.n_vertices(level)]
    # First-order first step, normalize(x + v / 2^N): the exact great-circle step
    # cos(t) x + sin(t) v/|v| has zero gradient at v = 0, so nothing would ever move.
    phi = _unit(x + vel / (2**steps))
    for _ in range(steps):
        phi = _compose(ico, phi, phi, level)
    return phi


def _tangent(vel, x):
    return vel - (vel * x).sum(-1, keepdim=True) * x


# -- distortion ---------------------------------------------------------------------
def _frame2d(tri):
    """Edge vectors of each triangle in its own plane: (F, 2, 2), columns e1, e2."""
    import torch

    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    u = _unit(e1)
    n = _unit(torch.cross(e1, e2, dim=-1))
    w = torch.cross(n, u, dim=-1)
    return torch.stack(
        [
            torch.stack([(e1 * u).sum(-1), (e2 * u).sum(-1)], -1),
            torch.stack([(e1 * w).sum(-1), (e2 * w).sum(-1)], -1),
        ],
        -2,
    )


def triangle_distortion(ref_tri, def_tri):
    """``(J, R)`` per triangle: areal ratio and shape ratio (lambda1 / lambda2 >= 1).

    ``ref_tri``/``def_tri`` (F, 3 corners, 3 xyz). The deformation gradient is taken
    between each triangle's own planes, so it serves spheres and folded anatomy alike.
    """
    import torch

    a = _frame2d(ref_tri)
    b = _frame2d(def_tri)
    f = b @ plinalg.inv(a)
    j = plinalg.det(f).abs().clamp_min(1e-12)
    fro2 = (f * f).sum((-1, -2))
    s = (fro2 / j).clamp_min(2.0)  # R + 1/R
    r = 0.5 * (s + torch.sqrt((s * s - 4.0).clamp_min(0.0)))
    return j, r


def strain_energy(j, fro2_over_j, kappa: float = KAPPA, mu: float = MU):
    """MSM strain density at k = 2: ``R^2 + R^-2 = (R + 1/R)^2 - 2``."""
    return 0.5 * mu * (fro2_over_j**2 - 4.0) + 0.5 * kappa * (j * j + 1.0 / (j * j) - 2.0)


def _at_rest(tri, outward):
    """What :func:`_strain_terms` needs of the reference triangles, which never change.

    ``(m, over)``: the inverse of each triangle's Gram matrix as the factors of
    ``|e1|^2, e1.e2, |e2|^2``, and one over its doubled area, signed by ``outward``.
    """
    import torch

    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    c = torch.cross(e1, e2, dim=-1)
    c2 = (c * c).sum(-1)
    m = torch.stack([(e2 * e2).sum(-1), -2 * (e1 * e2).sum(-1), (e1 * e1).sum(-1)], 1)
    return m / c2[:, None], torch.sign((c * outward).sum(-1)) / c2.sqrt()


def _strain_terms(rest, def_tri, ref_area, outward_def):
    """Mean strain energy and fold penalty of a deformed triangle set.

    With F the deformation gradient, |F|^2 is the trace of the deformed Gram matrix times
    the inverse of the reference one and |det F| the ratio of areas, so no frame in each
    triangle's plane is needed.
    """
    import torch

    m, over = rest
    e1, e2 = def_tri[:, 1] - def_tri[:, 0], def_tri[:, 2] - def_tri[:, 0]
    cd = torch.cross(e1, e2, dim=-1)
    # Signed areal ratio: orientation judged against each configuration's outward direction.
    j_signed = cd.norm(dim=-1) * over * torch.sign((cd.detach() * outward_def.detach()).sum(-1))
    j = j_signed.clamp_min(0.05)
    fro2 = (torch.stack([(e1 * e1).sum(-1), (e1 * e2).sum(-1), (e2 * e2).sum(-1)], 1) * m).sum(1)
    w = strain_energy(j, (fro2 / j).clamp_min(2.0))
    wsum = ref_area.sum()
    energy = (w * ref_area).sum() / wsum
    fold = ((0.1 - j_signed).clamp_min(0.0) ** 2 * ref_area).sum() / wsum
    return energy, fold, (j_signed <= 0).sum()  # a tensor: no GPU sync per iteration


# -- preparation --------------------------------------------------------------------
_OPERATORS: dict = {}


def _smooth(level: int, data: np.ndarray, fwhm: float, mask: np.ndarray | None, device=None):
    """Heat-kernel smoothing of grid data on a radius-100 icosphere, inside ``mask``.

    The cotan Laplacian and mass are built once per (grid, mask) and shared by every
    level; on a torch device each step is a batched CG solve, which took the ico7
    moving grid's four smoothings from 73 s (CPU factorisations) to about a second.
    """
    from .smooth import HeatSmoother, cotan_laplacian, vertex_areas

    if fwhm <= 0:
        return np.asarray(data, np.float64).copy()
    if device is not None:
        device = cpu_if_mps(device, "sparse_csr_mm")
    ico = icosphere(level)
    v = ico.vertices[: ico.n_vertices(level)] * 100.0
    f = ico.faces[level]
    keep = np.ones(len(v), bool) if mask is None else np.asarray(mask, bool)
    key = (level, hash(keep.tobytes()))
    if key not in _OPERATORS:
        idx = np.flatnonzero(keep)
        lap = cotan_laplacian(v, f, keep)[idx][:, idx]
        _OPERATORS[key] = (lap, vertex_areas(v, f)[idx])
    sm = HeatSmoother(v, f, fwhm, mask=keep, operator=_OPERATORS[key], device=device)
    out = np.asarray(data, np.float64).copy()
    idx = np.flatnonzero(keep)
    if device is not None:
        import torch

        res = sm(torch.as_tensor(np.asarray(data, np.float32)[idx], device=device))
        out[idx] = res.cpu().numpy()
    else:
        out[idx] = sm(np.asarray(data)[idx])
    return out


def _zscore(x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x[mask].mean(axis=0)
    sd = x[mask].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (x - mu) / sd, sd


def _prepare_level(template, moving, level: Level, cache: dict, device=None):
    """Smoothed, z-scored channels and per-vertex weights for one level."""
    key = level.fwhm
    if key in cache:
        return cache[key]
    tmask = (
        np.ones(len(template.mean), bool) if template.mask is None else template.mask.astype(bool)
    )
    mmask = np.ones(len(moving.data), bool) if moving.mask is None else moving.mask.astype(bool)
    t = _smooth(template.grid_level, template.mean, level.fwhm, None, device)
    # The moving data are smoothed inside the cortex only: no medial-wall bleed.
    m = _smooth(moving.grid_level, moving.data, level.fwhm, mmask, device)
    t, tsd = _zscore(np.asarray(t, np.float64), tmask)
    m, _ = _zscore(np.asarray(m, np.float64), mmask)
    if template.variance is not None:
        var = _smooth(template.grid_level, template.variance, level.fwhm, None, device)
        var = np.asarray(var, np.float64) / (tsd**2)
        prec = 1.0 / np.maximum(var, 1e-6)
        # Precision weights keep their pattern but not their extremes: the atlas's
        # variance spans 3000x, which would hand a few vertices the whole cost.
        prec = prec / prec[tmask].mean(axis=0)
        prec = np.clip(prec, 0.1, 10.0)
    else:
        prec = np.ones_like(t)
    out = (t.astype(np.float32), m.astype(np.float32), prec.astype(np.float32))
    cache[key] = out
    return out


def _channel_weights(names: list[str], level: Level, base: dict[str, float]) -> np.ndarray:
    w = np.array([base.get(n, 1.0) * level.weights.get(n, 1.0) for n in names], np.float32)
    if w.sum() <= 0:
        raise ValueError(f"every channel has zero weight at control level {level.control}")
    return w / w.sum()


# -- registration ------------------------------------------------------------------
def register(template: TemplateData, moving: MovingData, *args, device=None, **kwargs):
    """:func:`_register`, with the same sums in every run.

    The fit makes much of little: from the rounding of sums added up in another order, two
    runs on the CPU ended 0.3 mm apart in a tenth of cortex.
    """
    import torch

    device = torch.device("cpu") if device is None else device
    with deterministic_scatter():
        return _register(template, moving, *args, device=device, **kwargs)


def _register(
    template: TemplateData,
    moving: MovingData,
    levels=DEFAULT_LEVELS,
    *,
    channel_weights: dict[str, float] | None = None,
    strain_space: str = "sphere",
    kappa: float = KAPPA,
    mu: float = MU,
    fold_weight: float = 100.0,
    rotation_search: bool = False,
    start: np.ndarray | None = None,
    start_inverse: np.ndarray | None = None,
    strain_reference: np.ndarray | None = None,
    lr_scale: float = 0.05,
    squarings: int = 4,
    device=None,
    verbose: bool = True,
) -> SphereWarpResult:
    """Warp ``moving`` onto ``template``; see the module docstring for the model.

    ``rotation_search``: first find the rigid rotation that best matches the data
    (for a moving sphere that is not already near the template frame, e.g. FreeSurfer's
    unregistered ``?h.sphere``). ``start``: a forward map (V, 3) to begin from instead,
    with ``start_inverse`` its inverse when known (else found by fixed point).
    ``strain_reference``: the forward map distortion is measured against (default the
    start), so rounds of a groupwise fit keep counting from the original sphere.
    ``strain_space``: ``sphere`` measures distortion on the sphere; ``anat`` on the
    subject's midthickness (``moving.anat``), so the cortex, not its inflation, is
    what the regulariser protects.
    ``squarings``: how often each step's warp is composed with itself, half of the cost.
    """
    import torch
    from tqdm import tqdm

    if template.names != moving.names:
        raise ValueError(f"channel mismatch: template {template.names} vs moving {moving.names}")
    if strain_space == "anat" and moving.anat is None:
        raise ValueError("strain_space='anat' needs moving.anat (midthickness positions)")
    device = torch.device("cpu") if device is None else device
    gl, ml = template.grid_level, moving.grid_level
    tico, mico = icosphere(gl), icosphere(ml)
    gv, gfs = tico.tensors(device)
    x = gv[: tico.n_vertices(gl)]
    faces = gfs[gl]
    base = channel_weights or {}
    cache: dict = {}
    tmask = torch.as_tensor(
        np.ones(len(x), bool) if template.mask is None else template.mask, device=device
    ).float()
    mmask_np = np.ones(len(moving.data), np.float32) if moving.mask is None else moving.mask
    mmask = torch.as_tensor(np.asarray(mmask_np, np.float32), device=device)[:, None]
    anat = None if moving.anat is None else torch.as_tensor(moving.anat, dtype=torch.float32,
                                                             device=device)  # fmt: skip

    history: list[dict] = []
    rotation = None
    if start is not None:
        phi = _unit(torch.as_tensor(start, dtype=torch.float32, device=device))
    else:
        phi = x.clone()
    if rotation_search:
        rotation = _search_rotation(template, moving, levels[0], cache, tico, mico, x, tmask,
                                    mmask, device, verbose)  # fmt: skip
        phi = _unit(phi @ torch.as_tensor(rotation, dtype=torch.float32, device=device).T)
    if start_inverse is not None:
        phi_inv = _unit(torch.as_tensor(start_inverse, dtype=torch.float32, device=device))
    else:
        phi_inv = _invert_rotation_start(phi, x, tico, gl, rotation, start is not None)
    start_map = phi.clone()
    ref_map = start_map
    if strain_reference is not None:
        ref_map = _unit(torch.as_tensor(strain_reference, dtype=torch.float32, device=device))

    ref_tri = ref_map[faces]
    ref_area = 0.5 * torch.cross(ref_tri[:, 1] - ref_tri[:, 0], ref_tri[:, 2] - ref_tri[:, 0],
                                 dim=-1).norm(dim=-1)  # fmt: skip
    rest = _at_rest(ref_tri, ref_tri.mean(1))
    if strain_space == "anat":
        ref_pts = mico.sample(anat, ref_map, ml)
        ref_tri_a = ref_pts[faces]
        ref_area = 0.5 * torch.cross(ref_tri_a[:, 1] - ref_tri_a[:, 0],
                                     ref_tri_a[:, 2] - ref_tri_a[:, 0], dim=-1).norm(dim=-1)  # fmt: skip
        rest_a = _at_rest(ref_tri_a, ref_tri.mean(1))  # sphere orientation judges anatomy flips

    for li, level in enumerate(levels):
        t_np, m_np, p_np = _prepare_level(template, moving, level, cache, device)
        t = torch.as_tensor(t_np, device=device)
        m = torch.as_tensor(m_np, device=device)
        prec = torch.as_tensor(p_np, device=device)
        cw = torch.as_tensor(_channel_weights(template.names, level, base), device=device)
        up_idx, up_w = tico.upsample_weights(level.control, gl, device=device)
        n_ctrl = tico.n_vertices(level.control)
        vel_c = torch.zeros(n_ctrl, 3, device=device, requires_grad=True)
        spacing = mean_spacing_mm(level.control) / 100.0
        opt = torch.optim.Adam([vel_c], lr=lr_scale * spacing)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, level.iters, eta_min=0.1 * lr_scale * spacing
        )

        def evaluate(
            vel_c,
            want_terms=False,
            up_idx=up_idx,
            up_w=up_w,
            phi=phi,
            m=m,
            t=t,
            prec=prec,
            cw=cw,
            level=level,
        ):
            vel = _tangent((vel_c[up_idx] * up_w[..., None]).sum(1), x)
            e = _exp(tico, vel, gl, squarings)
            y = _compose(tico, phi, e, gl)
            md = mico.sample(torch.cat([m, mmask], 1), y, ml)
            w = tmask * md[:, -1]
            resid = (md[:, :-1] - t) ** 2 * prec
            data = ((resid * cw).sum(1) * w).sum() / w.sum().clamp_min(1e-6)
            if strain_space == "anat":
                pts = mico.sample(anat, y, ml)
                energy, fold, nflip = _strain_terms(rest_a, pts[faces], ref_area, y[faces].mean(1))  # fmt: skip
                _, fold_s, nflip = _strain_terms(rest, y[faces], ref_area, y[faces].mean(1))  # fmt: skip
                fold = fold + fold_s
            else:
                tri = y[faces]
                energy, fold, nflip = _strain_terms(rest, tri, ref_area, tri.detach().mean(1))  # fmt: skip
            # Strain energies are ~1e-3 at useful distortions; scale to the data term.
            loss = data + level.strain * 10.0 * energy * (kappa + mu) / 2.0 + fold_weight * fold
            if want_terms:
                return loss, data, energy, nflip, e, y
            return loss

        with torch.no_grad():
            _, d0, _, _, _, _ = evaluate(vel_c, True)
        bar = tqdm(range(level.iters), desc=f"spherewarp ico{level.control} fwhm {level.fwhm:g}",
                   leave=True, disable=not verbose)  # fmt: skip
        best = float("inf")
        it = 0
        for it in bar:
            opt.zero_grad()
            loss = evaluate(vel_c)
            loss.backward()
            opt.step()
            sched.step()
            # Plateau check every 25 iterations (one host sync each): stop a level once
            # it gains less than 0.05% of its loss over the last 25 steps.
            if it % 25 == 24:
                cur = loss.item()
                if verbose:
                    bar.set_postfix(loss=f"{cur:.4f}")
                if best - cur < 5e-4 * abs(cur):
                    break
                best = cur
        with torch.no_grad():
            loss, d1, energy, nflip, e, y = evaluate(vel_c, True)
            vel = _tangent((vel_c[up_idx] * up_w[..., None]).sum(1), x)
            e_inv = _exp(tico, -vel, gl, squarings)
            phi = y
            phi_inv = _compose(tico, e_inv, phi_inv, gl)
            step_mm = float(torch.arccos((e * x).sum(-1).clamp(-1, 1)).max()) * 100.0
        history.append(dict(level=li, control=level.control, fwhm=level.fwhm,
                            data_before=float(d0), data_after=float(d1),
                            strain=float(energy), flipped=int(nflip), iterations=it + 1, max_step_mm=step_mm))  # fmt: skip
        if verbose:
            print(f"  level {li}: data {float(d0):.4f} -> {float(d1):.4f}, strain "
                  f"{float(energy):.2e}, flipped {nflip}, max step {step_mm:.1f} mm")  # fmt: skip

    return SphereWarpResult(
        grid_level=gl,
        forward=phi.detach().cpu().numpy(),
        inverse=phi_inv.detach().cpu().numpy(),
        start=start_map.cpu().numpy(),
        history=history,
        rotation=rotation,
    )


def _invert_rotation_start(phi, x, ico, level, rotation, has_start):
    """Inverse of the starting map: exact for a rotation, iterative for a given start."""
    if not has_start:
        if rotation is None:
            return x.clone()
        import torch

        r = torch.as_tensor(rotation, dtype=x.dtype, device=x.device)
        return _unit(x @ r)  # x @ R == (R^T x^T)^T
    # A supplied start map: fixed-point inverse, y <- y + (x - phi(y)).
    y = x.clone()
    for _ in range(30):
        y = _unit(y + (x - _sample_field(ico, phi, y, level)))
    return y


def _rotation_matrix(axis_angle):
    import torch

    theta = axis_angle.norm().clamp_min(1e-12)
    k = axis_angle / theta
    kx = torch.zeros(3, 3, dtype=axis_angle.dtype, device=axis_angle.device)
    kx[0, 1], kx[0, 2], kx[1, 0] = -k[2], k[1], k[2]
    kx[1, 2], kx[2, 0], kx[2, 1] = -k[0], -k[1], k[0]
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
    return eye + torch.sin(theta) * kx + (1 - torch.cos(theta)) * (kx @ kx)


def _search_rotation(template, moving, level, cache, tico, mico, x, tmask, mmask, device, verbose):
    """Best rigid rotation of the moving sphere: a coarse grid, then gradient polish."""
    import torch

    coarse = Level(control=level.control, fwhm=max(level.fwhm, 30.0), weights=level.weights)
    t_np, m_np, p_np = _prepare_level(template, moving, coarse, cache, device)
    t = torch.as_tensor(t_np, device=device)
    m = torch.as_tensor(np.concatenate([m_np, mmask.cpu().numpy()], 1), device=device)
    prec = torch.as_tensor(p_np, device=device)
    cw = torch.as_tensor(_channel_weights(template.names, coarse, {}), device=device)
    ml = moving.grid_level

    def cost(aa):
        r = _rotation_matrix(aa)
        md = mico.sample(m, _unit(x @ r.T), ml)
        w = tmask * md[:, -1]
        return (((md[:, :-1] - t) ** 2 * prec * cw).sum(1) * w).sum() / w.sum().clamp_min(1e-6)

    deg = math.pi / 180.0
    grid = np.arange(-30, 31, 10) * deg
    best, best_c = None, np.inf
    with torch.no_grad():
        for a in grid:
            for b in grid:
                for c in grid:
                    aa = torch.tensor([a, b, c], dtype=torch.float32, device=device) + 1e-9
                    val = float(cost(aa))
                    if val < best_c:
                        best, best_c = aa, val
    assert best is not None
    aa = best.clone().requires_grad_(True)
    opt = torch.optim.Adam([aa], lr=1.0 * deg)
    for _ in range(100):
        opt.zero_grad()
        val = cost(aa)
        val.backward()
        opt.step()
    if verbose:
        print(f"  rotation search: grid best {best_c:.4f} -> {float(cost(aa)):.4f} "
              f"({float(aa.norm()) / deg:.1f} deg)")  # fmt: skip
    return _rotation_matrix(aa.detach()).cpu().numpy()


def apply_to_points(result: SphereWarpResult, points: np.ndarray, which: str = "inverse"):
    """Map unit ``points`` (N, 3) through the result's ``inverse`` or ``forward`` field."""
    import torch

    ico = icosphere(result.grid_level)
    fld = torch.as_tensor(getattr(result, which), dtype=torch.float64)
    p = torch.as_tensor(np.asarray(points, np.float64))
    p = p / p.norm(dim=1, keepdim=True)
    return _sample_field(ico, fld, p, result.grid_level).numpy()


# -- inputs and outputs ------------------------------------------------------------
#: Folding channels, in the order of FreeSurfer's atlas fields.
FOLDING_CHANNELS = ("inflated.H", "sulc", "curv")


@dataclass
class NativeHemi:
    """A subject hemisphere's own mesh: what the result is written back onto."""

    faces: np.ndarray  # (F, 3)
    sphere: np.ndarray  # (V, 3) start-frame sphere in its file's coordinates
    centre: np.ndarray  # (3,)
    radius: float
    sphere_path: str
    curv: np.ndarray | None = None  # folding, for figure underlays
    inflated: np.ndarray | None = None  # (V, 3), for figures


def read_vertex_values(path: str, n_vertices: int | None = None) -> np.ndarray:
    """One per-vertex map: FreeSurfer curv format, .mgh/.mgz, or GIfTI (first map)."""
    import nibabel as nib
    import nibabel.freesurfer as nfs

    p = str(path)
    if p.endswith((".mgh", ".mgz")):
        img = nib.load(p)
        assert isinstance(img, nib.MGHImage)
        a = np.asarray(img.get_fdata(), np.float32).reshape(-1)
    elif p.endswith(".gii"):
        gii = nib.load(p)
        assert isinstance(gii, nib.gifti.GiftiImage)
        a = np.asarray(gii.darrays[0].data, np.float32).reshape(-1)
    else:
        a = np.asarray(nfs.read_morph_data(p), np.float32)
    if n_vertices is not None and len(a) != n_vertices:
        raise ValueError(f"{p}: {len(a)} values for a {n_vertices}-vertex mesh")
    return a


def load_subject(
    subject_dir: str,
    hemi: str,
    channels=FOLDING_CHANNELS,
    extra: dict[str, str] | None = None,
    sphere: str = "sphere.reg",
    grid_level: int = 7,
) -> tuple[MovingData, NativeHemi]:
    """A FreeSurfer hemisphere's channels resampled onto the moving icosphere.

    ``channels`` name files in ``surf/`` (``lh.sulc`` ...); ``extra`` maps further
    channel names to per-vertex files on the same mesh (a T1w/T2w map, a localizer
    t-map). The medial wall (outside ``label/?h.cortex.label``) is masked.
    """
    import os

    import nibabel.freesurfer as nfs

    from .remesh import sphere_lookup

    surf = os.path.join(subject_dir, "surf")
    sv, sf = nfs.read_geometry(os.path.join(surf, f"{hemi}.{sphere}"))
    sv = np.asarray(sv, np.float64)
    sf = np.asarray(sf, np.int64)
    n = len(sv)
    cols = [read_vertex_values(os.path.join(surf, f"{hemi}.{c}"), n) for c in channels]
    names = list(channels)
    for name, path in (extra or {}).items():
        cols.append(read_vertex_values(path, n))
        names.append(name)
    data = np.stack(cols, 1)
    wv, _ = nfs.read_geometry(os.path.join(surf, f"{hemi}.white"))
    pv, _ = nfs.read_geometry(os.path.join(surf, f"{hemi}.pial"))
    mid = 0.5 * (np.asarray(wv) + np.asarray(pv))
    label = os.path.join(subject_dir, "label", f"{hemi}.cortex.label")
    cortex = np.zeros(n, bool)
    if os.path.exists(label):
        cortex[nfs.read_label(label)] = True
    else:
        cortex[:] = True
    centre = np.zeros(3)  # FreeSurfer spheres are centred on the tkregister origin
    radius = float(np.linalg.norm(sv - centre, axis=1).mean())
    ico = icosphere(grid_level)
    look = sphere_lookup(sv, sf, ico.vertices[: ico.n_vertices(grid_level)])
    moving = MovingData(
        names=names,
        data=look.interpolate(data).astype(np.float32),
        mask=look.nearest(cortex).astype(bool),
        anat=look.interpolate(mid).astype(np.float32),
        grid_level=grid_level,
    )
    infl = os.path.join(surf, f"{hemi}.inflated")
    native = NativeHemi(
        faces=sf,
        sphere=sv,
        centre=centre,
        radius=radius,
        sphere_path=os.path.join(surf, f"{hemi}.{sphere}"),
        curv=read_vertex_values(os.path.join(surf, f"{hemi}.curv"), n)
        if os.path.exists(os.path.join(surf, f"{hemi}.curv"))
        else None,
        inflated=np.asarray(nfs.read_geometry(infl)[0], np.float64)
        if os.path.exists(infl)
        else None,
    )
    return moving, native


def template_from_atlas(path: str, grid_level: int = 6) -> TemplateData:
    """FreeSurfer's folding atlas (the ``mris_register`` target) on the template grid."""
    from fastfuncstuff.io.freesurfer import read_folding_atlas

    atlas = read_folding_atlas(path)
    ico = icosphere(grid_level)
    mean, var = atlas.sample(ico.vertices[: ico.n_vertices(grid_level)])
    return TemplateData(names=list(atlas.names), mean=mean, variance=var, grid_level=grid_level)


def native_registered_sphere(result: SphereWarpResult, native: NativeHemi) -> np.ndarray:
    """The native vertices on the template sphere, in the start sphere's units (V, 3)."""
    d = (native.sphere - native.centre) / np.linalg.norm(native.sphere - native.centre, axis=1,
                                                         keepdims=True)  # fmt: skip
    return native.centre + apply_to_points(result, d, "inverse") * native.radius


# -- groupwise ---------------------------------------------------------------------
def warped_channels(forward: np.ndarray, moving: MovingData, device=None):
    """``(data, mask)`` of ``moving`` pulled onto the template grid through ``forward``."""
    import torch

    device = torch.device("cpu") if device is None else device
    mico = icosphere(moving.grid_level)
    mask = np.ones(len(moving.data), np.float32) if moving.mask is None else moving.mask
    vals = torch.as_tensor(np.concatenate([moving.data, np.asarray(mask, np.float32)[:, None]], 1),
                           device=device)  # fmt: skip
    pts = torch.as_tensor(forward, dtype=torch.float32, device=device)
    out = mico.sample(vals, _unit(pts), moving.grid_level).cpu().numpy()
    return out[:, :-1], out[:, -1]


def template_from_group(movings: list[MovingData], forwards: list[np.ndarray], grid_level: int,
                        device=None) -> TemplateData:  # fmt: skip
    """Mean and across-subject variance of the warped subjects: a study's own atlas.

    Each subject is z-scored inside its cortex first, so one subject's deeper sulci
    do not dominate. A vertex is in the template mask when most subjects have cortex
    there; the variance becomes the precision weighting, as in FreeSurfer's atlas.
    """
    stack, masks = [], []
    for mv, fw in zip(movings, forwards, strict=True):
        d, m = warped_channels(fw, mv, device)
        keep = m > 0.5
        mu, sd = d[keep].mean(0), d[keep].std(0)
        stack.append((d - mu) / np.where(sd > 0, sd, 1.0))
        masks.append(m)
    w = np.stack(masks)[..., None]  # (S, V, 1)
    x = np.stack(stack)  # (S, V, C)
    wsum = np.maximum(w.sum(0), 1e-6)
    mean = (w * x).sum(0) / wsum
    var = (w * (x - mean) ** 2).sum(0) / wsum
    floor = np.percentile(var, 5, axis=0)
    return TemplateData(names=list(movings[0].names), mean=mean.astype(np.float32),
                        variance=np.maximum(var, floor).astype(np.float32),
                        mask=np.stack(masks).mean(0) >= 0.5, grid_level=grid_level)  # fmt: skip


def unbias(forwards: list[np.ndarray], inverses: list[np.ndarray], grid_level: int):
    """Remove the group's mean displacement, so the template stays in the start frame.

    Registering everyone to their own average lets the average drift; composing each
    map with the inverse of the mean displacement keeps the mean map at the identity
    (to first order), the usual unbiased-template step.
    """
    import torch

    ico = icosphere(grid_level)
    x = torch.as_tensor(ico.vertices[: ico.n_vertices(grid_level)], dtype=torch.float64)
    fw = [torch.as_tensor(f, dtype=torch.float64) for f in forwards]
    u = _tangent(torch.stack([f - x for f in fw]).mean(0), x)
    rho = _unit(x - u)  # ~ exp(-u)
    rho_inv = _unit(x + u)
    new_f = [_compose(ico, f, rho, grid_level).numpy() for f in fw]
    new_i = [_compose(ico, rho_inv, torch.as_tensor(i, dtype=torch.float64), grid_level).numpy()
             for i in inverses]  # fmt: skip
    return new_f, new_i, float(torch.arccos((rho * x).sum(1).clamp(-1, 1)).max()) * 100.0


def register_group(
    movings: list[MovingData],
    levels=DEFAULT_LEVELS,
    *,
    rounds: int = 3,
    grid_level: int = 6,
    device=None,
    verbose: bool = True,
    **kwargs,
) -> tuple[list[SphereWarpResult], TemplateData, list[dict]]:
    """Align a study to itself: template = the warped group's mean, refined ``rounds`` times.

    Round 0 averages the subjects where they start (``sphere.reg``: FreeSurfer's
    fsaverage alignment), so the study template begins in fsaverage's frame and,
    unbiased each round, stays there. Each round registers every subject to the
    current template from where it started (strain counts from the original sphere).
    """
    import torch

    device = torch.device("cpu") if device is None else device
    ico = icosphere(grid_level)
    x = ico.vertices[: ico.n_vertices(grid_level)].astype(np.float32)
    forwards = [x.copy() for _ in movings]
    inverses = [x.copy() for _ in movings]
    template = template_from_group(movings, forwards, grid_level, device)
    log: list[dict] = []
    results: list[SphereWarpResult] = []
    for rnd in range(rounds):
        results = []
        for si, mv in enumerate(movings):
            if verbose:
                print(f"round {rnd + 1}/{rounds}, subject {si + 1}/{len(movings)}")
            res = register(template, mv, levels, start=None, strain_reference=None,
                           device=device, verbose=verbose, **kwargs)  # fmt: skip
            results.append(res)
        forwards, inverses, drift = unbias([r.forward for r in results],
                                           [r.inverse for r in results], grid_level)  # fmt: skip
        for r, f, i in zip(results, forwards, inverses, strict=True):
            r.forward, r.inverse = f, i
        template = template_from_group(movings, forwards, grid_level, device)
        sharp = float(np.mean([_mean_corr(movings[k], forwards[k], template, device)
                               for k in range(len(movings))]))  # fmt: skip
        log.append(dict(round=rnd + 1, unbias_mm=drift, mean_r_to_template=sharp))
        if verbose:
            print(f"round {rnd + 1}: drift removed {drift:.2f} mm, mean r to template {sharp:.3f}")
    return results, template, log


def _mean_corr(mv: MovingData, forward: np.ndarray, template: TemplateData, device) -> float:
    d, m = warped_channels(forward, mv, device)
    keep = (m > 0.5) & (template.mask if template.mask is not None else True)
    return float(np.mean([np.corrcoef(d[keep, c], template.mean[keep, c])[0, 1]
                          for c in range(d.shape[1])]))  # fmt: skip
