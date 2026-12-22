"""Tests for the optical-flow nonlinear registration engine (ffs_optiwarp)."""

from __future__ import annotations

import math

import pytest
import torch

from fastfuncstuff.processing.interp import warp_image_linear
from fastfuncstuff.processing.optiwarp import (
    NO_X_DISP,
    NO_Z_DISP,
    OptiwarpConfig,
    _convergence_value,
    _exp_field,
    _flow_lk,
    _grad3,
    _resize_flow_field,
    _squarings,
    _step_with_fold_guard,
    jacobian_determinant,
    optiwarp,
    prep_intensity,
)


@pytest.mark.parametrize("intensity_scale", [1e-3, 1.0, 100.0])
def test_lk_matches_weighted_least_squares(intensity_scale):
    from fastfuncstuff.processing.cost import _separable_smooth_3d

    rng = torch.Generator().manual_seed(42)
    grad = tuple(torch.randn(9, 9, 9, generator=rng) * intensity_scale for _ in range(3))
    weight = torch.rand(9, 9, 9, generator=rng)
    diff = -0.2 * grad[0] + 0.1 * grad[1]

    def box(v):
        return _separable_smooth_3d(v * weight, 2.0, kernel_type="box")

    matrix = torch.stack([box(a * b) for a in grad for b in grad], -1).reshape(9, 9, 9, 3, 3)
    lam = 0.01 * matrix.diagonal(dim1=-2, dim2=-1).mean()
    matrix = matrix + lam * torch.eye(3)
    rhs = torch.stack([-box(g * diff) for g in grad], -1)
    expected = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
    actual = torch.stack(_flow_lk(diff, torch.zeros_like(diff), grad, 2, 0.01, weight), -1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_flow_convergence_distinguishes_small_monotonic_improvements():
    fast = [-0.5 - i * 1e-3 for i in range(10)]
    slow = [-0.5 - i * 1e-9 for i in range(10)]
    assert _convergence_value(fast, 10, relative_to_initial=True) > 1e-6
    assert _convergence_value(slow, 10, relative_to_initial=True) < 1e-6
    assert _convergence_value(
        [v * 100 for v in fast], 10, relative_to_initial=True
    ) == pytest.approx(_convergence_value(fast, 10, relative_to_initial=True))


def test_lk_flat_image_has_zero_flow():
    flat = torch.zeros(9, 9, 9)
    result = _flow_lk(flat, flat, (flat, flat, flat), 2, 0.01)
    assert all(torch.isfinite(v).all() and torch.count_nonzero(v) == 0 for v in result)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_gradient_flow_matches_four_channel_normal_equations(device):
    from fastfuncstuff.processing.cost import _separable_smooth_3d

    rng = torch.Generator().manual_seed(12)
    warped = torch.randn(9, 9, 9, generator=rng).to(device)
    fixed = torch.randn(9, 9, 9, generator=rng).to(device)
    weight = torch.rand(9, 9, 9, generator=rng).to(device)
    grad, fixed_grad = _grad3(warped), _grad3(fixed)
    rows = [grad] + [_grad3(g) for g in grad]
    residuals = [warped - fixed] + [a - b for a, b in zip(grad, fixed_grad, strict=True)]

    def box(v):
        return _separable_smooth_3d(v * weight, 2.0, kernel_type="box")

    matrix = torch.zeros(9, 9, 9, 3, 3, device=device)
    rhs = torch.zeros(9, 9, 9, 3, device=device)
    for row, residual, factor in zip(rows, residuals, [1, 2, 2, 2], strict=True):
        for i in range(3):
            rhs[..., i] -= factor * box(row[i] * residual)
            for j in range(3):
                matrix[..., i, j] += factor * box(row[i] * row[j])
    ridge = 0.01 * matrix.diagonal(dim1=-2, dim2=-1).mean()
    matrix += ridge * torch.eye(3, device=device)
    expected = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
    actual = torch.stack(
        _flow_lk(
            warped,
            fixed,
            grad,
            2,
            0.01,
            weight,
            gradient_weight=2.0,
            fixed_grad=fixed_grad,
        ),
        -1,
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_gradient_backend_cli_and_tuner_parameters():
    from fastfuncstuff.cli.optiwarp import _build_config, parse_args
    from fastfuncstuff.processing.tunespec import BACKEND_FIXED_ARGS, BACKENDS

    cfg = _build_config(parse_args(["-force", "gradient", "-gradient-weight", "3.5"]))
    assert cfg.force == "gradient" and cfg.gradient_weight == 3.5
    assert BACKEND_FIXED_ARGS["optiwarp_gradient"] == ["-force", "gradient"]
    assert any(p.name == "optiwarp.gradient_weight" for p in BACKENDS["optiwarp_gradient"].params)


def test_flow_rejects_fold_when_damping_budget_is_exhausted():
    _, _, x = torch.meshgrid(*[torch.arange(9).float()] * 3, indexing="ij")
    zero = torch.zeros_like(x)
    cfg = OptiwarpConfig(step_mode="additive", total_sigma=0, fold_damp_rounds=0, verb=0)
    result, jac, _ = _step_with_fold_guard((-2 * x, zero, zero), (zero, zero, zero), cfg)
    assert float(jac.min()) >= cfg.jac_floor
    assert all(torch.count_nonzero(v) == 0 for v in result)


def test_flow_grid_transfer_checks_fine_grid_topology():
    from fastfuncstuff.processing.formwarp import _resize_field

    rng = torch.Generator().manual_seed(8)
    coarse = tuple(torch.randn(5, 5, 5, generator=rng) * 0.25 for _ in range(3))
    cfg = OptiwarpConfig(verb=0)
    assert float(jacobian_determinant(*coarse).min()) >= cfg.jac_floor
    assert float(jacobian_determinant(*_resize_field(*coarse, (17, 17, 17))).min()) < 0
    result = _resize_flow_field(coarse, (17, 17, 17), cfg)
    assert float(jacobian_determinant(*result).min()) >= cfg.jac_floor


def test_flow_grid_transfer_repairs_folds_locally_without_shrinking_the_warp():
    """A few near-fold voxels must not cost the whole field its displacement.

    The transfer used to halve the entire field until legal: at a level boundary one
    voxel at det(J)=-0.08 discarded half of the level's warp everywhere.
    """
    from fastfuncstuff.processing.formwarp import _resize_field

    n, fine = 13, (49, 49, 49)
    rng = torch.Generator().manual_seed(8)
    # A large, smooth, legal warp (a 1.5-voxel translation), plus a corner patch of
    # the random detail known to fold between coarse nodes once upsampled 4x.
    detail = torch.zeros(3, n, n, n)
    detail[:, :5, :5, :5] = torch.stack(
        [torch.randn(5, 5, 5, generator=rng) * 0.25 for _ in range(3)]
    )
    coarse = (1.5 + detail[0], detail[1], detail[2])
    cfg = OptiwarpConfig(verb=0, jac_floor=0.0)
    assert float(jacobian_determinant(*_resize_field(*coarse, fine)).min()) < 0

    result = _resize_flow_field(coarse, fine, cfg)
    assert float(jacobian_determinant(*result).min()) >= cfg.jac_floor
    # Far from the patch, the translation (4x on the finer grid) survives intact.
    far = result[0][32:, 32:, 32:]
    torch.testing.assert_close(far, torch.full_like(far, 6.0), atol=1e-4, rtol=0)


def _blobs(shape=(32, 40, 40), seed=0) -> torch.Tensor:
    """A textured phantom: enough structure at small scales for flow to lock onto."""
    from fastfuncstuff.processing.cost import _separable_smooth_3d

    g = torch.Generator().manual_seed(seed)
    vol = _separable_smooth_3d(torch.randn(shape, generator=g), 1.5)
    vol = (vol - vol.mean()) / vol.std()
    # A soft ellipsoid envelope so the phantom has a brain-like support.
    kk, jj, ii = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape], indexing="ij")
    env = torch.exp(-1.5 * (kk**2 + jj**2 + ii**2))
    return (vol + 1.5) * env


def _smooth_field(shape, amp, seed=1):
    """A smooth analytic displacement field with peak magnitude bounded by ~``amp``.

    Deliberately not band-limited noise: a smoothed random field has a max/RMS ratio
    around 7, so scaling one to a plausible RMS leaves peaks of 15+ voxels — a tear,
    not the subtle warp this tool targets. Products of sines are bounded by
    construction and vanish at the boundary, where the field has no support anyway.
    """
    nz, ny, nx = shape
    kk, jj, ii = torch.meshgrid(
        torch.linspace(0, math.pi, nz),
        torch.linspace(0, math.pi, ny),
        torch.linspace(0, math.pi, nx),
        indexing="ij",
    )
    phase = 0.7 * seed
    env = torch.sin(kk) * torch.sin(jj) * torch.sin(ii)
    xd = amp * env * torch.cos(2 * jj + phase)
    yd = amp * env * torch.cos(2 * ii + 1.1 + phase)
    zd = amp * env * torch.cos(2 * kk + 2.2 + phase)
    return xd, yd, zd


def test_grad3_matches_analytic_ramp():
    """Gradient components map to the (x, y, z) = (last, middle, first) axis order."""
    nz, ny, nx = 6, 7, 8
    kk, jj, ii = torch.meshgrid(
        torch.arange(nz).float(), torch.arange(ny).float(), torch.arange(nx).float(), indexing="ij"
    )
    gx, gy, gz = _grad3(3.0 * ii + 5.0 * jj - 2.0 * kk)
    inner = (slice(1, -1),) * 3
    assert torch.allclose(gx[inner], torch.full_like(gx[inner], 3.0))
    assert torch.allclose(gy[inner], torch.full_like(gy[inner], 5.0))
    assert torch.allclose(gz[inner], torch.full_like(gz[inner], -2.0))


@pytest.mark.parametrize("cap", [0.5, 1.0, 2.0, 4.0])
def test_squaring_count_ignores_rounding_at_the_step_cap(cap):
    """A capped step's norm is the cap give or take a digit; 1.0000001 took two squarings to
    1.0's one, and the CPU and Metal warps of a brain pair ended up to 10 voxels apart."""
    counts = {_squarings(cap * (1 + e)) for e in (-3e-7, 0.0, 3e-7)}
    assert counts == {int(math.log2(cap / 0.5))}


def test_exp_field_of_constant_velocity_is_that_displacement():
    """exp() of a constant velocity field is a pure translation of the same size."""
    shape = (12, 12, 12)
    v = (torch.full(shape, 1.7), torch.zeros(shape), torch.zeros(shape))
    ex, ey, ez = _exp_field(v)
    inner = (slice(2, -2),) * 3
    assert torch.allclose(ex[inner], torch.full_like(ex[inner], 1.7), atol=1e-4)
    assert ey.abs().max() < 1e-5
    assert ez.abs().max() < 1e-5


def test_jacobian_determinant_of_identity_is_one():
    zeros = torch.zeros(8, 8, 8)
    jac = jacobian_determinant(zeros, zeros, zeros)
    assert torch.allclose(jac, torch.ones_like(jac))


def test_jacobian_determinant_detects_expansion():
    """A field that stretches space has determinant != 1 in the stretched direction."""
    nz, ny, nx = 10, 10, 10
    _, _, ii = torch.meshgrid(
        torch.arange(nz).float(), torch.arange(ny).float(), torch.arange(nx).float(), indexing="ij"
    )
    # xd = 0.2*i means the sampled source coordinate advances 1.2 per output voxel:
    # a compression of the source, det = 1.2.
    jac = jacobian_determinant(0.2 * ii, torch.zeros_like(ii), torch.zeros_like(ii))
    inner = (slice(1, -1),) * 3
    assert torch.allclose(jac[inner], torch.full_like(jac[inner], 1.2), atol=1e-5)


def test_prep_localnorm_removes_a_bias_field():
    """Local z-scoring must undo a smooth multiplicative gain, which is its whole job."""
    vol = _blobs()
    kk, jj, ii = torch.meshgrid(*[torch.linspace(0, 1, n) for n in vol.shape], indexing="ij")
    bias = 1.0 + 1.5 * (ii + jj + kk) / 3.0
    core = (slice(8, -8),) * 3
    a = prep_intensity(vol, "localnorm", 6.0)[core].reshape(-1)
    b = prep_intensity(vol * bias + 20.0, "localnorm", 6.0)[core].reshape(-1)
    assert torch.corrcoef(torch.stack([a, b]))[0, 1] > 0.98


def test_prep_localnorm_inverts_under_contrast_inversion():
    """localnorm cannot fix a contrast flip — it negates. gradmag is the mode that can.

    Bug of record this pins down: an inverted-contrast pair prepped with localnorm has
    the flow force pointing backwards everywhere, so the default match mode is *not*
    the cross-modal answer even though it is the cross-session one.
    """
    vol = _blobs()
    inverted = -2.0 * vol + 100.0
    core = (slice(8, -8),) * 3

    def corr(mode):
        a = prep_intensity(vol, mode, 6.0)[core].reshape(-1)
        b = prep_intensity(inverted, mode, 6.0)[core].reshape(-1)
        return torch.corrcoef(torch.stack([a, b]))[0, 1]

    assert corr("localnorm") < -0.95  # negated map: the force would run in reverse
    assert corr("gradmag") > 0.99  # edge magnitude is sign-free


@pytest.mark.parametrize(
    "force,device",
    [(force, "cpu") for force in ("demons", "lk", "hs", "gradient")]
    + [pytest.param("gradient", "cuda", marks=pytest.mark.gpu)],
)
def test_recovers_a_known_smooth_warp(force, device):
    """The headline check: warp a phantom by a known field, then recover it.

    Each flow model must both (a) improve the image match a lot and (b) get the
    displacement field itself close to truth — matching the image while inventing the
    wrong deformation is the failure mode a correlation-only test would miss.
    """
    fixed = _blobs().to(device)
    truth = tuple(v.to(device) for v in _smooth_field(fixed.shape, amp=2.5))
    moving_from_fixed = warp_image_linear(fixed, *truth)

    # `fixed` warped by `truth` is the moving image seen through the warp we want to
    # recover: registering that image back to `fixed` should return ~truth.
    cfg = OptiwarpConfig(
        force=force,
        match="none",
        shrink_factors=(4, 2, 1),
        smoothing_sigmas=(2.0, 1.0, 0.0),
        iterations=(60, 60, 60),
        metric="pearson",
        verb=0,
    )
    res = optiwarp(moving_from_fixed, fixed, config=cfg)

    core = (slice(6, -6),) * 3
    before = torch.corrcoef(
        torch.stack([moving_from_fixed[core].reshape(-1), fixed[core].reshape(-1)])
    )[0, 1]
    after = torch.corrcoef(
        torch.stack([res.warped[core].reshape(-1), moving_from_fixed[core].reshape(-1)])
    )[0, 1]
    assert after > before
    assert after > 0.95

    # Field accuracy: residual displacement error well under the truth's amplitude.
    err = torch.sqrt(sum((res.fwd[i][core] - truth[i][core]) ** 2 for i in range(3))).mean()
    truth_mag = torch.sqrt(sum(truth[i][core] ** 2 for i in range(3))).mean()
    assert err < 0.4 * truth_mag, f"{force}: mean field error {err:.3f} vs truth {truth_mag:.3f}"
    assert res.min_jacobian >= cfg.jac_floor


def test_diffeo_step_keeps_the_field_foldless():
    """The diffeomorphic step exists to stop optical flow from tearing the image."""
    fixed = _blobs()
    truth = _smooth_field(fixed.shape, amp=3.0, seed=7)
    moving = warp_image_linear(fixed, *truth)

    cfg = OptiwarpConfig(
        step_mode="diffeo",
        match="none",
        total_sigma=0.5,
        shrink_factors=(2, 1),
        smoothing_sigmas=(1.0, 0.0),
        iterations=(50, 50),
        metric="pearson",
        verb=0,
    )
    res = optiwarp(moving, fixed, config=cfg)
    assert res.min_jacobian > 0.0
    assert math.isfinite(res.cost)


def test_axis_flags_zero_the_constrained_components():
    """-noXdis/-noZdis must hold exactly, so PE-only distortion fits stay 1-D."""
    fixed = _blobs()
    truth = _smooth_field(fixed.shape, amp=2.0, seed=3)
    moving = warp_image_linear(fixed, *truth)

    cfg = OptiwarpConfig(
        match="none",
        warp_flags=NO_X_DISP | NO_Z_DISP,
        shrink_factors=(2, 1),
        smoothing_sigmas=(1.0, 0.0),
        iterations=(30, 30),
        metric="pearson",
        verb=0,
    )
    res = optiwarp(moving, fixed, config=cfg)
    assert res.fwd[0].abs().max() == 0.0
    assert res.fwd[2].abs().max() == 0.0
    assert res.fwd[1].abs().max() > 0.1


def test_inverse_field_undoes_the_forward():
    """-save_inverse must actually invert, not just negate."""
    fixed = _blobs()
    truth = _smooth_field(fixed.shape, amp=2.0, seed=11)
    moving = warp_image_linear(fixed, *truth)

    cfg = OptiwarpConfig(
        match="none",
        shrink_factors=(2, 1),
        smoothing_sigmas=(1.0, 0.0),
        iterations=(40, 40),
        metric="pearson",
        verb=0,
    )
    res = optiwarp(moving, fixed, config=cfg)

    # Composing forward with inverse should land back near the identity.
    from fastfuncstuff.processing.optiwarp import _compose

    cx, cy, cz = _compose(res.fwd, res.inv)
    core = (slice(6, -6),) * 3
    resid = torch.sqrt(cx[core] ** 2 + cy[core] ** 2 + cz[core] ** 2).mean()
    assert resid < 0.25


def test_cross_contrast_pair_registers_with_gradmag():
    """End-to-end cross-modal case: opposite contrast, recovered via match='gradmag'."""
    fixed = _blobs()
    truth = _smooth_field(fixed.shape, amp=1.5, seed=5)
    warped_fixed = warp_image_linear(fixed, *truth)
    inverted = -2.0 * warped_fixed + 5.0  # same anatomy, opposite contrast

    cfg = OptiwarpConfig(
        match="gradmag",
        shrink_factors=(4, 2, 1),
        smoothing_sigmas=(2.0, 1.0, 0.0),
        iterations=(60, 60, 60),
        metric="pearson",
        verb=0,
    )
    res = optiwarp(inverted, fixed, config=cfg)

    core = (slice(6, -6),) * 3
    err = torch.sqrt(sum((res.fwd[i][core] - truth[i][core]) ** 2 for i in range(3))).mean()
    truth_mag = torch.sqrt(sum(truth[i][core] ** 2 for i in range(3))).mean()
    assert err < 0.5 * truth_mag, f"field error {err:.3f} vs truth {truth_mag:.3f}"


def test_data_coverage_stops_flow_into_a_clipped_wedge():
    """A clipped source must not have tissue dragged into its empty region.

    Matters more for optical flow than for SyN: ``-match gradmag`` registers gradient
    magnitude, and the tissue/nothing cliff at a clipped FoV is the strongest gradient
    in the volume. Masking the *update* is not enough on its own either -- the local
    statistics behind ``prep_intensity`` and the Lucas-Kanade structure tensor are box
    sums, so a window near the boundary is built partly from the void unless the weight
    is folded into those sums too.
    """
    from fastfuncstuff.processing.mask import data_coverage_mask

    shape = (20, 32, 28)
    fixed = _blobs(shape, seed=0)
    moving = warp_image_linear(fixed, *_smooth_field(shape, 1.5, seed=3))
    cut = 14  # the source lost everything below y < cut
    moving = moving.clone()
    moving[:, :cut, :] = 0.0
    cover = data_coverage_mask(moving, erode=1)

    cfg = OptiwarpConfig(
        shrink_factors=(2, 1), smoothing_sigmas=(1.0, 0.0), iterations=(30, 30), verb=0
    )
    free = optiwarp(fixed, moving, config=cfg)
    held = optiwarp(fixed, moving, moving_cover=cover, config=cfg)

    def stretch(res) -> float:
        return res.fwd[1][:, : cut + 4, :].abs().max().item()

    assert stretch(held) < 0.5 * stretch(free)
    # The fill is metric/force only -- the warped output keeps honest zeros. (Loose
    # ratio, not an absolute: this phantom's background is already near zero, so the
    # headroom between "dragged in" and "empty" is small in absolute terms.)
    assert held.warped[:, : cut - 2, :].abs().max() < 0.3 * free.warped[:, : cut - 2, :].max()
    # And the region that does have data is registered at least as well.
    resid = lambda w: ((fixed - w)[:, cut + 2 :, :] ** 2).mean().item()  # noqa: E731
    assert resid(held.warped) <= resid(free.warped)


@pytest.mark.parametrize("step_mode", ["diffeo", "additive"])
@pytest.mark.parametrize("corner", [False, True])
def test_local_fold_retry_equals_the_whole_volume_one(step_mode, corner, monkeypatch):
    """Recomputing only what a damped patch can reach must give the field that recomputing
    everything gives, against a face of the volume too."""
    import fastfuncstuff.processing.formwarp as fw
    import fastfuncstuff.processing.optiwarp as ow

    g = torch.Generator().manual_seed(0)
    shape = (90, 84, 88)
    fwd = ow._smooth_field(*(4 * torch.randn(shape, generator=g) for _ in range(3)), 3.0)
    u = [
        0.4 * c for c in ow._smooth_field(*(torch.randn(shape, generator=g) for _ in range(3)), 2.0)
    ]
    at = 2 if corner else 40
    u[1] += 2.5  # the fastest motion is elsewhere, so damping leaves the squarings alone
    u[0][at : at + 3, at : at + 3, at : at + 2] += 1.4  # folds here and nowhere else
    u[0][at : at + 3, at : at + 3, at + 2 : at + 4] -= 1.4
    cfg = OptiwarpConfig(step_mode=step_mode, total_sigma=0.4, jac_floor=0.3)
    whole = ow._step_with_fold_guard(tuple(u), fwd, cfg)
    monkeypatch.setattr(fw, "_SPARSE_GUARD_MIN_VOXELS", 0)
    crops = []
    refreshed = ow._jacobian_refreshed_in
    monkeypatch.setattr(
        ow, "_jacobian_refreshed_in", lambda *a: crops.append(a[2]) or refreshed(*a)
    )
    local = ow._step_with_fold_guard(tuple(u), fwd, cfg)
    assert crops and whole[2] == local[2] > 0
    for a, b in zip((*whole[0], whole[1]), (*local[0], local[1]), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=2e-5)


@pytest.mark.parametrize("force", ["demons", "hs"])
def test_rounding_at_the_image_edge_does_not_steer_the_fit(force):
    """Half a voxel past the last slice a sample switched from the edge value to 0, so the
    last digit of a displacement decided it, and CPU and CUDA warps parted by mm."""
    from fastfuncstuff.processing.optiwarp import _optiflow_level

    g = torch.Generator().manual_seed(0)
    fixed, moving = (1 + torch.rand(16, 16, 16, generator=g) for _ in range(2))
    cfg = OptiwarpConfig(force=force, convergence_window=0, fold_aware_best=False, verb=0)
    zero = torch.zeros_like(fixed)
    ends = [
        _optiflow_level(fixed, moving, zero + 1, (zero, zero, zero + d), 3, cfg)[0]
        for d in (0.5 - 1e-6, 0.5 + 1e-6)
    ]
    assert max(float((a - b).abs().max()) for a, b in zip(*ends, strict=True)) < 1e-3
