"""Tests for ffs_locomoco optical-flow residual motion correction.

Synthetic: a smooth phantom given a KNOWN per-frame global shift along the PE
axis. The tool must (a) recover ~ -shift as the pull displacement, (b) drop the
frame-to-reference error after correction, and (c) emit a 5-D PE-axis warp that
round-trips through the ffs_nwarp per-frame loader.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fastfuncstuff.processing import locomoco as _lm
from fastfuncstuff.processing.locomoco import (
    _run_3dacq_plain,
    estimate_residual_flow,
    make_raw_reference_result,
    optical_flow_lk_2d,
    phase_correlation_flow_2d,
    resolve_pe_axis,
)


def test_raw_reference_builder_matches_estimator_geometry():
    """`-backend qwarp` skip-flow builder must reproduce the estimator's geometry EXACTLY.

    The saved warp's orientation depends on perm/a0/a1/pe_flow_is_u/slice_axis, so the
    zero-motion builder that replaces the flow pass has to match the estimator it stands
    in for -- the 3-D-acq derivation (`_run_3dacq_plain`) and the 2-D slicewise one
    (`estimate_residual_flow`). A mismatch would silently rotate/relabel the output."""
    data = np.random.rand(20, 22, 12, 4).astype(np.float32)
    geom = ("perm", "a0", "a1", "pe_flow_is_u", "pe_axis", "slice_axis", "orig_shape")

    # 3-D acquisition (PE == slice is allowed; disp_slice fallback engages).
    b3 = make_raw_reference_result(data, pe_axis=2, slice_axis=2, is_3dacq=True, verbose=False)
    r3 = _run_3dacq_plain(
        data,
        pe_axis=2,
        display_slice=2,
        ref_mode="mean",
        backend="flow",
        smooth_sigma=0,
        n_levels=1,
        n_iters=1,
        window_sigma=2.0,
        max_shift=1.0,
        trial_step=0.5,
        refine_rounds=0,
        converge=0,
        converge_rel=0,
        first_n=None,
        automask=False,
        automask_dilate=4,
        automask_sigma=3.0,
        noshift_margin=0,
        reg_sigma=0,
        peak_mode="first_peak",
        search_min_steps=5,
        save_corr_curve=None,
        warp_interp="bilinear",
        warp_radius=3,
        hpf_sigma=0,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert all(getattr(b3, f) == getattr(r3, f) for f in geom)
    # corrected series IS the raw data (its median becomes the qwarp reference).
    assert np.allclose(b3.corrected_series().numpy(), data)

    # 2-D slicewise (PE in-plane, slice distinct): builder uses slice_axis directly.
    b2 = make_raw_reference_result(data, pe_axis=1, slice_axis=2, is_3dacq=False, verbose=False)
    r2 = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        backend="flow",
        n_levels=1,
        n_iters=1,
        is_3dacq=False,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert all(getattr(b2, f) == getattr(r2, f) for f in geom)


def test_gaussian_kernel_cache_hits_and_matches_fresh():
    """The blur kernel is cached per (sigma, device, dtype); the searchlight calls it
    tens of thousands of times, so a miss on every call was measurable. Verify a repeat
    call returns the *same* tensor (cache hit) and equals a freshly computed kernel."""
    _lm._KERNEL_CACHE.clear()
    dev, dt = torch.device("cpu"), torch.float32
    k1 = _lm._gaussian_kernel1d(2.0, dev, dt)
    k2 = _lm._gaussian_kernel1d(2.0, dev, dt)
    assert k1 is k2  # cache hit, not recomputed
    assert len(_lm._KERNEL_CACHE) == 1

    # Correctness: matches a reference Gaussian, is normalized, and distinct sigmas/dtypes
    # get their own entries rather than colliding.
    radius = int(np.ceil(3.0 * 2.0))
    x = np.arange(-radius, radius + 1)
    ref = np.exp(-0.5 * (x / 2.0) ** 2)
    ref = ref / ref.sum()
    assert np.allclose(k1.numpy(), ref, atol=1e-6)
    assert k1.sum().item() == pytest.approx(1.0, abs=1e-6)

    _lm._gaussian_kernel1d(3.0, dev, dt)
    _lm._gaussian_kernel1d(2.0, dev, torch.float64)
    assert len(_lm._KERNEL_CACHE) == 3


def _phantom(nx=48, ny=48, nz=5):
    X, Y, Z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    base = np.sin(X / 5.0) * np.cos(Y / 4.0) + 0.5 * np.sin((X + Y) / 3.0) + Z * 0.02
    return (base - base.min() + 1.0).astype(np.float32)


def _shift_along_y(base, shift):
    """Shift a (nx,ny,nz) volume by `shift` voxels along y (axis 1), per z-slice."""
    nx, ny, nz = base.shape
    out = np.zeros_like(base)
    ys, xs = torch.meshgrid(
        torch.arange(nx, dtype=torch.float32),
        torch.arange(ny, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack([2 * (xs + shift) / (ny - 1) - 1, 2 * ys / (nx - 1) - 1], -1)[None]
    for z in range(nz):
        sl = torch.from_numpy(base[:, :, z])[None, None]
        out[:, :, z] = F.grid_sample(sl, grid, align_corners=True, padding_mode="border")[0, 0]
    return out


@pytest.fixture
def known_shift_series():
    base = _phantom()
    shifts = np.array([0.0, 0.5, 1.0, 1.5, -1.0, -0.5, 0.8, -1.3, 0.3, 2.0], np.float32)
    T = len(shifts)
    data = np.zeros((*base.shape, T), np.float32)
    for t, sh in enumerate(shifts):
        data[..., t] = _shift_along_y(base, float(sh))
    return data, shifts


def test_validation_rejects_bad_geometry_and_knobs(known_shift_series):
    """The shared input validator catches impossible geometry / knobs up front."""
    data, _ = known_shift_series
    dev = torch.device("cpu")
    with pytest.raises(ValueError, match="must differ"):  # 2-D: PE == slice
        estimate_residual_flow(data, pe_axis=2, slice_axis=2, device=dev, verbose=False)
    with pytest.raises(ValueError, match="must be 0, 1 or 2"):
        estimate_residual_flow(data, pe_axis=3, slice_axis=2, device=dev, verbose=False)
    with pytest.raises(ValueError, match="max_shift"):
        estimate_residual_flow(
            data, pe_axis=1, slice_axis=2, max_shift=0, device=dev, verbose=False
        )
    with pytest.raises(ValueError, match="xcorr_step"):
        estimate_residual_flow(
            data, pe_axis=1, slice_axis=2, trial_step=0, device=dev, verbose=False
        )


def test_2d_xcorr_emits_confidence_and_curve(known_shift_series):
    """The 2-D single-echo xcorr path carries the same searchlight diagnostics as the
    3-D and multi-echo paths: a (nx,ny,nz,T) confidence map and, for a chosen frame,
    a (nx,ny,nz,nd) correlation landscape whose 4th axis is the trial offsets."""
    data, shifts = known_shift_series
    r = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        backend="xcorr",
        max_shift=3,
        trial_step=0.5,
        save_corr_curve=2,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert r.confidence is not None and r.confidence.shape == data.shape
    assert float(r.confidence.min()) >= 0.0
    nd = r.corr_offsets.numel()
    assert r.corr_curve.shape == (*data.shape[:3], nd)
    assert torch.allclose(r.corr_offsets, torch.arange(-3.0, 3.0 + 1e-6, 0.5))
    # flow backend produces neither (no per-voxel search).
    rf = estimate_residual_flow(
        data, pe_axis=1, slice_axis=2, backend="flow", device=torch.device("cpu"), verbose=False
    )
    assert rf.confidence is None and rf.corr_curve is None


def test_optical_flow_recovers_uniform_translation():
    base = _phantom(40, 40, 1)[:, :, 0]
    fixed = torch.from_numpy(base)[None]
    moving = torch.from_numpy(_shift_along_y(base[:, :, None], 1.5)[:, :, 0])[None]
    u, v = optical_flow_lk_2d(fixed, moving, n_levels=3, n_iters=8)
    # moving is `fixed` shifted +1.5 along W(=y); the pull flow to align is ~ -1.5 in u.
    interior = u[0, 5:-5, 5:-5]
    assert abs(float(interior.median()) + 1.5) < 0.15
    assert float(v[0, 5:-5, 5:-5].abs().median()) < 0.15  # no spurious H-flow


def test_recovers_per_frame_pe_shift(known_shift_series):
    data, shifts = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        device=torch.device("cpu"),
        verbose=False,
    )
    pe = res.pe_displacement().numpy()  # (nx,ny,nz,T)
    est = np.median(pe.reshape(-1, pe.shape[-1]), axis=0)
    # Pull displacement recovers -shift (to resample moving back onto the reference).
    assert np.corrcoef(est, -shifts)[0, 1] > 0.99
    assert np.abs(est + shifts).max() < 0.3


@pytest.mark.slow  # 15s
def test_single_echo_lanczos_correction_2d_slicewise(known_shift_series):
    """Single-echo, single-PE (2-D slicewise) correction is a 1-D shift along one axis, so
    lanczos routes through the windowed-sinc gather (not grid_sample). It must recover the
    same PE shift as bilinear (the estimate is interpolator-independent) and produce a
    genuinely different — sharper — corrected series."""
    data, shifts = known_shift_series
    common = dict(
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        device=torch.device("cpu"),
        verbose=False,
    )
    r_lin = estimate_residual_flow(data, warp_interp="bilinear", **common)
    r_lan = estimate_residual_flow(data, warp_interp="lanczos", warp_radius=5, **common)
    # Estimate matches (recovers -shift either way).
    for res in (r_lin, r_lan):
        est = np.median(res.pe_displacement().numpy().reshape(-1, len(shifts)), axis=0)
        assert np.corrcoef(est, -shifts)[0, 1] > 0.99
    # The corrected outputs differ (lanczos actually resampled differently, not a no-op).
    c_lin = r_lin.corrected_series().numpy()
    c_lan = r_lan.corrected_series().numpy()
    assert not np.allclose(c_lin, c_lan, atol=1e-4)


@pytest.mark.slow  # 18s
def test_lanczos_generalizes_to_slice_stack_rank3():
    """The resampler is rank-generic (batch dim 0): a (B,H,W) slice stack shifts along its
    W axis exactly like the 4-D path, so the 2-D correction can reuse it."""
    from fastfuncstuff.processing.locomoco import _shift1d_windowed_sinc

    stack = torch.rand(3, 20, 20)  # (B, H, W)
    # Shift along W (spatial axis 1 → tensor dim 2); DC stays flat, integer shift = roll.
    flat = torch.full((2, 8, 8), 4.0)
    assert torch.allclose(_shift1d_windowed_sinc(flat, 0.4, axis=1, radius=4), flat, atol=1e-4)
    n = stack.shape[2]
    rolled = _shift1d_windowed_sinc(stack, 1.0, axis=1, radius=3)
    ref = stack.index_select(2, torch.arange(1, n + 1).clamp(max=n - 1))
    assert torch.allclose(rolled, ref, atol=1e-5)


@pytest.mark.parametrize("backend", ["phase", "xcorr"])
def test_alt_backends_recover_pe_shift(known_shift_series, backend):
    # The phase-correlation and cross-correlation searchlights must recover the same
    # per-frame PE shift as optical flow, to sub-voxel accuracy.
    data, shifts = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        backend=backend,
        device=torch.device("cpu"),
        verbose=False,
    )
    pe = res.pe_displacement().numpy()
    est = np.median(pe.reshape(-1, pe.shape[-1]), axis=0)
    assert np.corrcoef(est, -shifts)[0, 1] > 0.99
    assert np.abs(est + shifts).max() < 0.3


def test_phase_flow_total_displacement_bounded_by_max_shift():
    """Many warping iterations must not let the accumulated phase field random-walk
    past max_shift: a shift LARGER than max_shift (and noisy content) is clamped to
    the total bound, not n_iters·max_shift. Guards the refine-overshoot blow-up."""
    rng = np.random.default_rng(0)
    base = _phantom(nx=40, ny=40, nz=1)[:, :, 0]
    fixed = torch.from_numpy(base)[None]  # (1, H, W)
    # A large true shift (6 vox) along W plus noise — the estimator would chase it.
    moving = torch.from_numpy(_shift_along_y(base[:, :, None], 6.0)[:, :, 0])[None]
    moving = moving + torch.from_numpy(rng.normal(scale=0.05, size=moving.shape).astype("float32"))

    max_shift = 3.0
    u, v = phase_correlation_flow_2d(
        fixed, moving, pe_is_u=True, patch=16, stride=8, max_shift=max_shift, n_iters=16
    )
    # Accumulated field is bounded by max_shift everywhere (pre-clamp it could reach
    # ~16·3 = 48 vox in ill-conditioned patches).
    assert float(u.abs().max()) <= max_shift + 1e-4
    assert float(v.abs().max()) <= max_shift + 1e-4


def test_phase_flow_batch_chunking_matches_across_batch_sizes():
    """The frame-batch chunking in the phase FFT is exact: a stack of frames gives
    the same per-frame field as estimating each frame alone."""
    base = _phantom(nx=36, ny=36, nz=1)[:, :, 0]
    frames = [
        torch.from_numpy(_shift_along_y(base[:, :, None], s)[:, :, 0])[None]
        for s in (0.7, -1.1, 1.4)
    ]
    fixed1 = torch.from_numpy(base)[None]
    # Batched (3 frames at once) vs one at a time — chunking must not change results.
    batched_u, _ = phase_correlation_flow_2d(
        fixed1.expand(3, *fixed1.shape[1:]).contiguous(),
        torch.cat(frames, 0),
        pe_is_u=True,
        patch=12,
        stride=6,
        max_shift=3.0,
        n_iters=4,
    )
    for i, mv in enumerate(frames):
        solo_u, _ = phase_correlation_flow_2d(
            fixed1, mv, pe_is_u=True, patch=12, stride=6, max_shift=3.0, n_iters=4
        )
        assert torch.allclose(batched_u[i], solo_u[0], atol=1e-5)


def test_phase_patch_tiling_matches_im2col_ordering():
    """The strided-view tiling must reproduce F.unfold's patch order exactly.

    `_phase_slope_dense` reads bins out of per-patch FFTs, so the tiling's element
    order is load-bearing: transposing the two unfold axes, or the two within-patch
    axes, still yields a plausible-looking field while FFT'ing across the wrong
    direction. Tensor.unfold replaced F.unfold there for speed; this pins the
    contract that made the swap legal.
    """
    n, h, w, p, stride = 3, 40, 36, 16, 8
    pad = p // 2
    x = torch.randn(n, 1, h + 2 * pad, w + 2 * pad)
    lh = (h + 2 * pad - p) // stride + 1
    lw = (w + 2 * pad - p) // stride + 1

    im2col = F.unfold(x, kernel_size=p, stride=stride).transpose(1, 2).reshape(n * lh * lw, p, p)
    views = x[:, 0].unfold(1, p, stride).unfold(2, p, stride).reshape(n * lh * lw, p, p)

    assert torch.equal(views, im2col)


def test_phase_slope_convolution_form_matches_patch_form():
    """The two `_phase_slope_dense` implementations must agree on structured data.

    Above a patch-buffer size threshold the kernel reads bins 1..kmax as strided
    convolutions instead of materializing patches and FFT'ing them. The forms are
    the same DFT bins, so they agree to float rounding wherever the cross-power
    magnitude determines a phase -- which is what this checks, on a smooth phantom
    rather than noise (random images have undetermined phase, and there the two
    round to opposite sides of a wrap and clamp to opposite ends of max_shift).
    """
    base = torch.from_numpy(_phantom(nx=56, ny=52, nz=1)[:, :, 0])[None]
    moved = torch.roll(base, shifts=1, dims=2)
    big = 400  # over the threshold -> convolution form
    small = 4  # under it -> patch form
    for pe_is_u in (True, False):
        conv = _lm._phase_slope_dense(
            base.expand(big, -1, -1).contiguous(),
            moved.expand(big, -1, -1).contiguous(),
            pe_is_u=pe_is_u,
            patch=16,
            stride=8,
            max_shift=3.0,
        )
        direct = _lm._phase_slope_dense(
            base.expand(small, -1, -1).contiguous(),
            moved.expand(small, -1, -1).contiguous(),
            pe_is_u=pe_is_u,
            patch=16,
            stride=8,
            max_shift=3.0,
        )
        torch.testing.assert_close(conv[:small], direct, atol=1e-4, rtol=1e-4)


def test_phase_slope_recovers_known_shift_both_pe_axes():
    """The dense phase-slope kernel returns the pull displacement for a known shift."""
    base = torch.from_numpy(_phantom(nx=48, ny=48, nz=1)[:, :, 0])[None]
    for pe_is_u, pe_dim in ((True, 2), (False, 1)):
        for roll in (1, -1):
            moved = torch.roll(base, shifts=roll, dims=pe_dim)
            field = _lm._phase_slope_dense(
                base, moved, pe_is_u=pe_is_u, patch=16, stride=8, max_shift=3.0
            )
            # Patch-local phase slope reads a whole-image shift low (the patch is not
            # circular), so check the sign and that it is a substantial fraction.
            got = float(field[:, 12:-12, 12:-12].mean())
            assert got * roll > 0, f"pull sign flipped for roll={roll}, pe_is_u={pe_is_u}"
            assert 0.3 < abs(got) < 1.2, f"pull magnitude {got} off for roll={roll}"


def test_xcorr_search_matches_translation():
    # Direct check of the cross-correlation searchlight primitive: a +1.2 shift along
    # W(u) must come back as a -1.2 pull, with no spurious H(v) component.
    from fastfuncstuff.processing.locomoco import xcorr_search_flow_2d

    base = _phantom(40, 40, 1)[:, :, 0]
    fixed = torch.from_numpy(base)[None]
    moving = torch.from_numpy(_shift_along_y(base[:, :, None], 1.2)[:, :, 0])[None]
    u, v = xcorr_search_flow_2d(fixed, moving, pe_is_u=True, max_shift=3.0)
    assert abs(float(u[0, 6:-6, 6:-6].median()) + 1.2) < 0.15
    assert float(v.abs().max()) == 0.0  # PE-only: orthogonal component is exactly zero


def _shift_xy(base, sx, sy):
    """Shift a (nx,ny,nz) volume by sx along x(axis0=H) and sy along y(axis1=W)."""
    nx, ny, nz = base.shape
    out = np.zeros_like(base)
    hh, ww = torch.meshgrid(
        torch.arange(nx, dtype=torch.float32),
        torch.arange(ny, dtype=torch.float32),
        indexing="ij",
    )
    gx = 2 * (ww + sy) / (ny - 1) - 1
    gy = 2 * (hh + sx) / (nx - 1) - 1
    grid = torch.stack([gx, gy], -1)[None]
    for z in range(nz):
        sl = torch.from_numpy(base[:, :, z])[None, None]
        out[:, :, z] = F.grid_sample(sl, grid, align_corners=True, padding_mode="border")[0, 0]
    return out


@pytest.mark.parametrize("backend", ["flow", "phase", "xcorr"])
def test_dual_pe_recovers_both_axes(backend):
    # Two in-plane PE axes (x and y), slice along z. Each frame is shifted by a known
    # amount on BOTH axes; dual mode must recover both pull components (-shift each).
    base = _phantom(44, 44, 4)
    sx = np.array([0.0, 0.8, -0.6, 1.1, -0.9, 0.5], np.float32)  # along x (v / axis 0)
    sy = np.array([0.0, -0.5, 1.0, -0.8, 0.6, -1.1], np.float32)  # along y (u / axis 1)
    data = np.stack([_shift_xy(base, float(a), float(b)) for a, b in zip(sx, sy, strict=True)], -1)
    res = estimate_residual_flow(
        data,
        pe_axis=0,
        slice_axis=2,
        backend=backend,
        dual=True,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert res.dual
    comps = dict(res.warp_components())  # {axis: (nx,ny,nz,T)}
    assert set(comps) == {0, 1}  # both in-plane axes carried
    core = (slice(8, -8), slice(8, -8), slice(None))
    est_u = np.median(comps[1][core].reshape(-1, len(sy)), axis=0)  # y = W = u
    est_v = np.median(comps[0][core].reshape(-1, len(sx)), axis=0)  # x = H = v
    assert np.corrcoef(est_u, -sy)[0, 1] > 0.95
    assert np.corrcoef(est_v, -sx)[0, 1] > 0.95
    assert np.abs(est_u + sy).max() < 0.4 and np.abs(est_v + sx).max() < 0.4


def test_apply_pe_jacobian_matches_a_linear_ramp_on_one_and_two_axes():
    """J = 1 + a for a single-axis ramp; the 2x2 determinant for two (shear terms too)."""
    from types import SimpleNamespace

    from fastfuncstuff.processing.locomoco import apply_pe_jacobian

    n, nt = 24, 2
    x = torch.arange(n, dtype=torch.float32)
    ramp_y = (0.2 * x)[None, :, None, None].expand(n, n, 4, nt).contiguous()  # d/dy = 0.2
    ramp_x = (-0.3 * x)[:, None, None, None].expand(n, n, 4, nt).contiguous()  # d/dx = -0.3
    core = (slice(2, -2), slice(2, -2))

    one = SimpleNamespace(pe_displacements=lambda: [("pe", 1, ramp_y)])
    j1 = apply_pe_jacobian(one, torch.ones(n, n, 4, nt))
    assert torch.allclose(j1[core], torch.tensor(1.2))

    # Diagonal terms -0.3 (x) and 0.2 (y); cross terms d_x/dy = 0.1, d_y/dx = 0.05.
    d_x = ramp_x + (0.1 * x)[None, :, None, None]
    d_y = ramp_y + (0.05 * x)[:, None, None, None]
    two = SimpleNamespace(pe_displacements=lambda: [("pe1", 0, d_x), ("pe2", 1, d_y)])
    j2 = apply_pe_jacobian(two, torch.ones(n, n, 4, nt))
    assert torch.allclose(j2[core], torch.tensor((1 - 0.3) * (1 + 0.2) - 0.1 * 0.05))


def test_local_field_recovers_spatial_variation():
    # A SMOOTH spatially-varying PE field (stretch where df/dy>0, squish where <0),
    # not a global shift: the estimate must track the field's spatial variation.
    rng = np.random.default_rng(0)
    nx, ny, nz = 40, 60, 3
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    base = (np.sin(xx / 4.0) * np.cos(yy / 5.0) + 0.6 * rng.standard_normal((nx, ny))).astype(
        np.float32
    )
    base = np.repeat(base[:, :, None], nz, axis=2)
    yline = np.arange(ny, dtype=np.float32)

    def distort(vol, f):  # moving(y) = base(y + f(y)), f varies along y (PE=axis1)
        out = np.empty_like(vol)
        hh, ww = torch.meshgrid(
            torch.arange(nx, dtype=torch.float32),
            torch.arange(ny, dtype=torch.float32),
            indexing="ij",
        )
        gx = 2 * (ww + torch.from_numpy(f)[None, :]) / (ny - 1) - 1
        gy = 2 * hh / (nx - 1) - 1
        grid = torch.stack([gx, gy], -1)[None]
        for z in range(nz):
            sl = torch.from_numpy(vol[:, :, z])[None, None]
            out[:, :, z] = F.grid_sample(sl, grid, align_corners=True, padding_mode="border")[0, 0]
        return out

    amps = [0.0, 1.0, -0.8, 1.3]
    fields = [(a * np.sin(2 * np.pi * 1.5 * yline / ny)).astype(np.float32) for a in amps]
    data = np.stack([distort(base, f) for f in fields], -1)
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        device=torch.device("cpu"),
        verbose=False,
    )
    est = res.pe_displacement().numpy()  # ~ -f(y)
    interior = (slice(8, -8), slice(8, -8), slice(None))
    for t in range(1, len(amps)):
        true = np.broadcast_to(-fields[t][None, :, None], (nx, ny, nz))
        # The recovered field tracks the true spatial variation (correlated, not flat).
        assert np.corrcoef(est[..., t][interior].ravel(), true[interior].ravel())[0, 1] > 0.9


def test_unknown_backend_raises(known_shift_series):
    data, _ = known_shift_series
    with pytest.raises(ValueError, match="Unknown backend"):
        estimate_residual_flow(
            data, pe_axis=1, slice_axis=2, backend="bogus", device=torch.device("cpu")
        )


def test_correction_reduces_frame_to_ref_error(known_shift_series):
    data, _ = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        device=torch.device("cpu"),
        verbose=False,
    )
    corr = res.corrected_series().numpy()
    ref = data[..., 0]
    T = data.shape[-1]
    before = np.mean([np.abs(data[..., t] - ref).mean() for t in range(T)])
    after = np.mean([np.abs(corr[..., t] - ref).mean() for t in range(T)])
    assert after < 0.3 * before  # most residual motion removed


def test_warp_is_5d_pe_axis_and_roundtrips(tmp_path, known_shift_series):
    from fastfuncstuff.processing.medic import save_medic_warp
    from fastfuncstuff.processing.nwarpforge import (
        _is_time_varying_warp,
        load_time_varying_warp,
    )

    data, _ = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        device=torch.device("cpu"),
        verbose=False,
    )
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    stem = str(tmp_path / "sub")
    path = save_medic_warp(res.pe_displacement(), 1, affine, stem, as_5d=True)

    import nibabel as nib

    warp = np.asarray(nib.load(path).get_fdata(dtype=np.float32))
    assert warp.ndim == 5 and warp.shape[-1] == 3
    assert warp.shape[3] == data.shape[-1]
    # Only the PE (y) component is populated; x and z stay zero.
    assert np.abs(warp[..., 0]).max() < 1e-6
    assert np.abs(warp[..., 2]).max() < 1e-6
    assert np.abs(warp[..., 1]).max() > 0.1
    assert _is_time_varying_warp(path)
    tv = load_time_varying_warp(path, device=torch.device("cpu"))
    assert tv.n_time == data.shape[-1]


def test_pe_only_mode_runs_and_matches(known_shift_series):
    data, shifts = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        pe_only=True,
        device=torch.device("cpu"),
        verbose=False,
    )
    pe = res.pe_displacement().numpy()
    est = np.median(pe.reshape(-1, pe.shape[-1]), axis=0)
    assert np.corrcoef(est, -shifts)[0, 1] > 0.99


def test_pe_axis_equals_slice_axis_raises():
    data = np.zeros((8, 8, 8, 3), np.float32)
    with pytest.raises(ValueError, match="lie inside the slice plane"):
        estimate_residual_flow(data, pe_axis=2, slice_axis=2, device=torch.device("cpu"))


def test_resolve_pe_axis():
    assert resolve_pe_axis("AP") == 1
    assert resolve_pe_axis("PA") == 1
    assert resolve_pe_axis("LR") == 0
    assert resolve_pe_axis("z") == 2
    with pytest.raises(ValueError, match="Unknown -pe_dir"):
        resolve_pe_axis("QQ")


def test_resolve_pe_axis_ijk_case_and_dash():
    # i/j/k voxel-axis convention alongside x/y/z
    assert resolve_pe_axis("i") == 0
    assert resolve_pe_axis("j") == 1
    assert resolve_pe_axis("k") == 2
    # a leading dash (habit of typing -j) and mixed case resolve the same
    assert resolve_pe_axis("-j") == 1
    assert resolve_pe_axis("ap") == 1
    assert resolve_pe_axis("Z") == 2


def test_normalize_axis_argv_undashes_only_after_axis_opts():
    from fastfuncstuff.processing.locomoco import normalize_axis_argv

    opts = {"-pe_dir", "-pe"}
    # -i as the -input alias is untouched; -j after -pe_dir is un-dashed
    assert normalize_axis_argv(["-i", "m.nii", "-pe_dir", "-j"], opts) == [
        "-i",
        "m.nii",
        "-pe_dir",
        "j",
    ]
    # dual PE: nargs="+" run keeps consuming dashed axis letters
    assert normalize_axis_argv(["-pe_dir", "-i", "-k", "-prefix", "o"], opts) == [
        "-pe_dir",
        "i",
        "k",
        "-prefix",
        "o",
    ]


def test_split_prefix_strips_extensions():
    from fastfuncstuff.cli.locomoco import _split_prefix

    assert _split_prefix("sub") == ("sub", ".nii.gz")
    assert _split_prefix("sub.nii.gz") == ("sub", ".nii.gz")
    assert _split_prefix("sub.nii.zst") == ("sub", ".nii.zst")
    assert _split_prefix("sub.nii") == ("sub", ".nii")
    # Periods in the stem are preserved; only the imaging extension is stripped.
    assert _split_prefix("a/b.blur.2mm") == ("a/b.blur.2mm", ".nii.gz")


def test_strip_imaging_extension_handles_zst():
    from fastfuncstuff.glm.outputs import _strip_imaging_extension

    assert _strip_imaging_extension("errts.sub-01.nii.zst") == "errts.sub-01"
    assert _strip_imaging_extension("errts.sub-01.nii.gz") == "errts.sub-01"


def test_signed_flow_map(known_shift_series):
    data, shifts = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        device=torch.device("cpu"),
        verbose=False,
    )
    flow = res.pe_displacement().numpy()  # signed, (nx,ny,nz,T)
    assert flow.shape == data.shape
    est = np.median(flow.reshape(-1, flow.shape[-1]), axis=0)
    # Signed: recovers -shift (pull), so sign flips with motion direction.
    assert np.corrcoef(est, -shifts)[0, 1] > 0.99
    assert (est < 0).any() and (est > 0).any()


@pytest.mark.parametrize("ref_mode", ["first_mean", "first_median"])
def test_progressive_reference_recovers_shift(known_shift_series, ref_mode):
    data, shifts = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode=ref_mode,
        n_iters=6,
        device=torch.device("cpu"),
        verbose=False,
    )
    flow = res.pe_displacement().numpy()
    est = np.median(flow.reshape(-1, flow.shape[-1]), axis=0)
    # Frame 0 is the seed (zero warp); the rest register to the running template,
    # which stays ~frame 0 (all corrected frames are aligned back to it), so the
    # recovered pull flow tracks -shift like the static "first" reference.
    assert abs(est[0]) < 0.1
    assert np.corrcoef(est[1:], -shifts[1:])[0, 1] > 0.95


def test_automask_gates_flow_outside_brain():
    # A compact bright blob (the "brain") in a field of pure noise. Optical flow
    # invents large displacements in the noise; the automask must feather those to
    # ~0 outside the blob while preserving the recovered shift inside it.
    rng = np.random.default_rng(0)
    nx, ny, nz, T = 40, 40, 4, 6
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    blob = np.exp(-(((xx - 20) / 6.0) ** 2 + ((yy - 20) / 6.0) ** 2)).astype(np.float32)
    brain = (blob[:, :, None] * (5.0 + np.sin(xx / 3.0)[:, :, None])).astype(np.float32)
    shifts = np.array([0.0, 1.0, -1.0, 1.5, -0.8, 0.6], np.float32)
    data = np.zeros((nx, ny, nz, T), np.float32)
    for t, sh in enumerate(shifts):
        shifted = _shift_along_y(np.repeat(brain, nz, axis=2), float(sh))
        noise = 0.3 * rng.standard_normal((nx, ny, nz)).astype(np.float32)
        data[..., t] = shifted + noise

    common = dict(pe_axis=1, slice_axis=2, ref_mode="first", n_iters=6, verbose=False)
    res = estimate_residual_flow(
        data, automask=True, automask_dilate=3, automask_sigma=2.0, **common
    )
    flow = res.pe_displacement().numpy()  # (nx,ny,nz,T)
    inside = flow[17:23, 17:23]  # within the blob
    outside = flow[:5, :5]  # far corner, pure noise
    # The mask crushes the noisy corner flow but leaves the in-brain shift intact.
    assert np.abs(outside).max() < 0.1
    assert np.abs(inside).max() > 0.3


def _wedged_series(rng, nx=40, ny=40, nz=4, T=6):
    """Bright blob + a per-frame zero wedge at the +y edge, as rigid moco leaves behind.

    The wedge depth varies frame to frame, so the time-MEAN is nonzero across the whole
    band: an automask built from the mean includes it, and the flow then has to explain
    a voxel that is bright in one frame and exactly zero in the next.
    """
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    # Deliberately centred so the blob is still BRIGHT where the wedge cuts: the cliff
    # has to be inside the brain mask, or the automask alone would already have handled it.
    blob = np.exp(-(((xx - 20) / 9.0) ** 2 + ((yy - 32) / 12.0) ** 2)).astype(np.float32)
    brain = (blob[:, :, None] * (5.0 + np.sin(xx / 3.0)[:, :, None])).astype(np.float32)
    shifts = np.array([0.0, 1.0, -1.0, 1.5, -0.8, 0.6], np.float32)[:T]
    depths = [0, 3, 1, 4, 2, 3][:T]  # zero-fill depth at the +y edge, per frame
    data = np.zeros((nx, ny, nz, T), np.float32)
    for t, sh in enumerate(shifts):
        vol = _shift_along_y(np.repeat(brain, nz, axis=2), float(sh))
        vol = vol + 0.2 * rng.standard_normal((nx, ny, nz)).astype(np.float32)
        if depths[t]:
            vol[:, ny - depths[t] :, :] = 0.0
        data[..., t] = vol
    return data


def test_coverage_gate_kills_flow_at_a_per_frame_zero_wedge():
    """The dropout band must not drive a displacement — the brain-mask alone won't do it.

    Bug of record: on a 288-frame 9.4T run the ungated wedge produced a whole-volume max
    displacement of 3621 voxels while in-brain motion was 0.10, and the corrupted field
    fed the refine loop's reference until it diverged.
    """
    data = _wedged_series(np.random.default_rng(0))
    ny = data.shape[1]
    common = dict(
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        automask=True,
        automask_dilate=3,
        automask_sigma=2.0,
        verbose=False,
    )
    band = slice(ny - 4, ny)  # the voxels that lose data in at least one frame

    off = estimate_residual_flow(data, coverage_erode=None, **common)
    on = estimate_residual_flow(data, coverage_erode=1, **common)
    f_off = off.pe_displacement().numpy()
    f_on = on.pe_displacement().numpy()

    # The wedge is what drives the runaway, and coverage is what stops it.
    assert np.abs(f_off[:, band]).max() > 2.0
    assert np.abs(f_on[:, band]).max() < 0.15
    # ...without giving up the real in-brain estimate a few voxels away.
    assert np.abs(f_on[15:25, 15:25]).max() > 0.3


def test_coverage_gate_is_a_noop_on_a_full_fov_series():
    """No wedge, no erosion: a fully covered series must not lose its brain-edge flow."""
    rng = np.random.default_rng(1)
    data = _wedged_series(rng)
    data[data == 0] = 0.01  # same series, but every voxel is acquired in every frame
    common = dict(
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        automask=True,
        automask_dilate=3,
        automask_sigma=2.0,
        verbose=False,
    )
    f_off = estimate_residual_flow(data, coverage_erode=None, **common).pe_displacement()
    f_on = estimate_residual_flow(data, coverage_erode=1, **common).pe_displacement()
    assert torch.allclose(f_off, f_on)


def test_lk_flow_is_bounded_by_max_shift_in_a_textureless_region():
    """LK's denominator collapses to `reg` without structure — the field must still be bounded.

    Bug of record: the ramp-in slices at the end of a slab have signal but no trackable
    structure, and the unbounded accumulation reached 3621 voxels on a 130-voxel axis,
    which then diverged the refine loop. The phase backend has always clamped here.
    """
    # Faint structure (tiny Ip, so blur(Ip²) << reg) against a large intensity mismatch
    # (big It). The step is then ~Ip·It/reg, which is enormous and never pulled back.
    h = w = 24
    yy, _ = torch.meshgrid(
        torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij"
    )
    faint = 0.01 * torch.sin(yy / 3.0)
    fixed = faint[None].repeat(2, 1, 1)
    moving = (faint + 0.5)[None].repeat(2, 1, 1)
    kw = dict(n_levels=2, n_iters=8, window_sigma=2.0, pe_only_axis=1)

    _, v_free = optical_flow_lk_2d(fixed, moving, **kw)
    _, v_cap = optical_flow_lk_2d(fixed, moving, max_shift=3.0, **kw)

    assert float(v_free.abs().max()) > 10.0
    assert float(v_cap.abs().max()) <= 3.0 + 1e-5


def test_lk_max_shift_does_not_disturb_a_recoverable_shift():
    """The clamp must be inert when the true displacement is inside the bound."""
    rng = np.random.default_rng(3)
    base = rng.random((1, 40, 40)).astype(np.float32)
    base = torch.from_numpy(base)
    base = _lm._blur2d(base, 1.5)
    moved = torch.roll(base, shifts=2, dims=1)  # 2 voxels along H, inside max_shift=3
    kw = dict(n_levels=3, n_iters=12, window_sigma=2.0, pe_only_axis=1)
    _, v_free = optical_flow_lk_2d(base, moved, **kw)
    _, v_cap = optical_flow_lk_2d(base, moved, max_shift=3.0, **kw)
    core = (slice(None), slice(10, 30), slice(10, 30))
    assert torch.allclose(v_free[core], v_cap[core], atol=1e-4)
    assert abs(float(v_cap[core].median()) - 2.0) < 0.5


def test_temporal_coverage_intersects_frames_not_the_min():
    """A voxel zeroed in ONE frame is uncovered, even when its temporal min is negative."""
    data = np.ones((6, 6, 6, 4), np.float32)
    data[2, 2, 2, 1] = 0.0  # dropped in exactly one frame
    data[4, 4, 4, :] = -1.0  # signed throughout; min < 0 but always acquired
    data[1, 1, 1, 2] = np.nan  # NaN counts as no-data
    cov = _lm._temporal_coverage(data, erode=0, device=torch.device("cpu"))
    assert not bool(cov[2, 2, 2])  # (z,y,x) layout; symmetric index here
    assert bool(cov[4, 4, 4])
    assert not bool(cov[1, 1, 1])


def test_spinner_not_a_tty_emits_one_line():
    import io

    from fastfuncstuff.cli_utils import spinner

    buf = io.StringIO()  # StringIO.isatty() is False -> no animation, one final line
    ran = []
    with spinner("loading", stream=buf, interval=0.001):
        ran.append(True)
    assert ran == [True]
    out = buf.getvalue()
    assert "\r" not in out  # no carriage-return spam in logs
    assert out.startswith("loading ... done (") and out.endswith("s)\n")

    buf = io.StringIO()
    with spinner("loading", stream=buf, leave=False):
        pass
    assert buf.getvalue() == ""

    buf = io.StringIO()
    with spinner("loading", stream=buf, enabled=False):
        pass
    assert buf.getvalue() == ""


def test_flow_movie_shape(known_shift_series):
    data, _ = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=3,
        device=torch.device("cpu"),
        verbose=False,
    )
    movie = res.flow_movie()
    assert movie.ndim == 4 and movie.shape[0] == data.shape[-1] and movie.shape[-1] == 3
    assert movie.dtype == np.uint8


# ── rotation-aware (idea 2) ───────────────────────────────────────────────────
from fastfuncstuff.processing.locomoco import (  # noqa: E402
    _fuse_tridiag,
    compute_reproject_weights,
    estimate_residual_flow_rotaware,
    pe_tilt_degrees,
)


def _rotz(theta_deg):
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return M


def test_reproject_weights_identity_reduces_to_pe():
    """Identity motion → all energy on the PE axis, zero leak, zero tilt."""
    aff = np.diag([3.0, 3.0, 3.0, 1.0])
    M = torch.eye(4).repeat(4, 1, 1)  # (T,4,4) identity
    for pe in (0, 1, 2):
        w = compute_reproject_weights(M, aff, pe_axis=pe)
        assert w.shape == (4, 3)
        assert abs(float(w[0, pe]) - 1.0) < 1e-5
        for a in (0, 1, 2):
            if a != pe:
                assert abs(float(w[0, a])) < 1e-5
        assert float(pe_tilt_degrees(M, aff, pe).max()) < 1e-3


def test_reproject_weights_known_rotation():
    """10° roll about z, isotropic voxels, PE=AP(y): PE→cosθ, leak onto x→sinθ, z→0."""
    aff = np.diag([3.0, 3.0, 3.0, 1.0])
    theta = 10.0
    M = torch.from_numpy(_rotz(theta)).repeat(3, 1, 1)
    w = compute_reproject_weights(M, aff, pe_axis=1)
    assert abs(float(w[0, 1]) - np.cos(np.radians(theta))) < 1e-4  # PE component
    assert abs(abs(float(w[0, 0])) - np.sin(np.radians(theta))) < 1e-4  # LR leak
    assert abs(float(w[0, 2])) < 1e-5  # no IS leak (roll is about z)
    assert abs(float(pe_tilt_degrees(M, aff, 1)[0]) - theta) < 1e-3


def test_reproject_leak_axis_depends_on_pe_dir():
    """A rotation about z leaks off PE differently for PE=x vs PE=y; PE=z is inert."""
    aff = np.diag([3.0, 3.0, 3.0, 1.0])
    M = torch.from_numpy(_rotz(12.0)).repeat(2, 1, 1)
    # PE=z is the rotation axis → no tilt, no leak.
    assert float(pe_tilt_degrees(M, aff, 2).max()) < 1e-3
    # PE=x and PE=y both tilt by 12°, leaking onto the other in-plane axis.
    assert abs(float(pe_tilt_degrees(M, aff, 0)[0]) - 12.0) < 1e-3
    assert abs(float(pe_tilt_degrees(M, aff, 1)[0]) - 12.0) < 1e-3


def test_fuse_tridiag_recovers_known_sequence():
    """Anchor + exact differentials of a known p(t) recover p(t) up to fit weights."""
    T = 20
    true_p = np.cumsum(np.random.RandomState(0).randn(T)) * 0.1
    fd = np.zeros((T, 1))
    fd[1:, 0] = np.diff(true_p)
    anchor = true_p[:, None].astype(np.float32)
    out = _fuse_tridiag(
        torch.from_numpy(fd).float(), torch.from_numpy(anchor).float(), w_anchor=1.0
    )
    assert np.corrcoef(out.numpy().ravel(), true_p)[0, 1] > 0.999


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_fuse_tridiag_mps_matches_cpu_float64():
    g = torch.Generator().manual_seed(8)
    fd = torch.randn(40, 8, 9, 7, generator=g) * 0.05
    anchor = torch.randn(fd.shape, generator=g) * 0.1
    expected = _fuse_tridiag(fd, anchor, w_anchor=0.25)
    got = _fuse_tridiag(fd.to("mps"), anchor.to("mps"), w_anchor=0.25).cpu()
    torch.testing.assert_close(got, expected, rtol=2e-5, atol=2e-6)


def test_rotaware_reduces_to_plain_at_zero_motion(known_shift_series):
    """With identity moco (raw==moco, no rotation) the rotation-aware warp must put all
    energy on the PE axis (leak ≈ 0) and its PE component must track the plain path."""
    data, _ = known_shift_series  # (nx,ny,nz,T), known PE shifts along axis 1
    T = data.shape[-1]
    M = torch.eye(4).repeat(T, 1, 1)
    aff = np.diag([3.0, 3.0, 3.0, 1.0])
    res = estimate_residual_flow_rotaware(
        data,
        data,
        M,
        M,
        aff,
        pe_axis=1,
        slice_axis=2,
        ref_mode="mean",
        fuse="off",
        automask=False,
        device=torch.device("cpu"),
        verbose=False,
    )
    comps = dict((a, d) for a, d in res.warp_components())
    pe = comps[1].abs()
    leak = comps[0].abs().max() + comps[2].abs().max()
    assert float(pe.max()) > float(leak) * 5  # PE axis dominates
    assert float(leak) < 0.05  # near-zero off-axis at zero rotation
    # PE component agrees in sign/scale with the plain estimator.
    plain = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="mean",
        device=torch.device("cpu"),
        verbose=False,
    )
    corr = np.corrcoef(comps[1].numpy().ravel(), plain.pe_displacement().numpy().ravel())[0, 1]
    assert corr > 0.9


def test_max_reference_accepted_by_both_paths(known_shift_series):
    """'max' is a valid reference for the plain path and the rotation-aware default."""
    data, _ = known_shift_series
    T = data.shape[-1]
    plain = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="max",
        device=torch.device("cpu"),
        verbose=False,
    )
    assert np.isfinite(plain.pe_displacement().numpy()).all()
    M = torch.eye(4).repeat(T, 1, 1)
    aff = np.diag([3.0, 3.0, 3.0, 1.0])
    import inspect

    # Rotation-aware default reference is temporal max.
    assert (
        inspect.signature(estimate_residual_flow_rotaware).parameters["ref_mode"].default == "max"
    )
    res = estimate_residual_flow_rotaware(
        data,
        data,
        M,
        M,
        aff,
        pe_axis=1,
        slice_axis=2,  # ref_mode defaults to max
        fuse="off",
        automask=False,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert np.isfinite(res.corrected_series().numpy()).all()


# ── 3D-acquired EPI (idea 3: -is_3dacq) ───────────────────────────────────────
from fastfuncstuff.processing.locomoco import (  # noqa: E402
    _build_flow3d_fn,
    _shift3d_axis,
    optical_flow_lk_3d,
    xcorr_search_flow_3d,
)


def _phantom3d(nx=40, ny=40, nz=16):
    X, Y, Z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    # Strong in-plane (x,y) structure, weak through-z structure — so the sagittal cut
    # (which pools over z) is worse-conditioned than the axial cut (pools over x).
    base = np.sin(X / 4.0) * np.cos(Y / 5.0) + 0.4 * np.sin((X + Y) / 3.0) + 0.03 * Z
    return (base - base.min() + 1.0).astype(np.float32)


def _yshift3d(vol, s):
    """Shift a (nx,ny,nz) volume by s voxels along y (axis 1) via the module warp."""
    return _shift3d_axis(torch.from_numpy(vol)[None], float(s), 1)[0].numpy()


def test_fourier_shift_removes_fractional_correlation_bias():
    """Linear-interpolation resampling low-passes the image at fractional shifts, which
    inflates the local correlation there and pulls the search peak off the true shift. The
    sinc-exact Fourier trial-shift (default) does not blur, so the peak sits at the truth.

    Aligned noisy images (true shift 0): the averaged corr curve must peak at 0 under
    Fourier, and be biased to a fractional offset under the linear shift."""
    rng = np.random.default_rng(0)
    Z = 48
    z = np.arange(Z, dtype=np.float32)
    smooth = (np.sin(z / 3.0) + 0.5 * np.sin(z / 1.7))[None, None, None].repeat(12, 1).repeat(12, 2)
    offs = np.arange(-3, 3.001, 0.5, dtype=np.float32)

    def mean_curve(fourier):
        acc = np.zeros(len(offs))
        for _ in range(12):
            fx = torch.from_numpy((smooth + 0.6 * rng.standard_normal((1, 12, 12, Z))).astype("f4"))
            mv = torch.from_numpy((smooth + 0.6 * rng.standard_normal((1, 12, 12, Z))).astype("f4"))
            curve: list[torch.Tensor] = []
            xcorr_search_flow_3d(
                fx,
                mv,
                pe_axis=2,
                max_shift=3,
                trial_step=0.5,
                reg_sigma=0.0,
                fourier_shift=fourier,
                curve_out=curve,
            )
            acc += np.array([float(c[0, :, :, 12:36].mean()) for c in curve])
        return acc / 12

    fou = mean_curve(True)
    lin = mean_curve(False)
    c0 = len(offs) // 2  # index of offset 0
    assert offs[int(fou.argmax())] == 0.0  # Fourier peaks at the true shift
    assert fou[c0] >= fou.max() - 1e-6
    # Linear inflates fractional offsets → its peak is pulled off zero.
    assert offs[int(lin.argmax())] != 0.0


def test_first_peak_recovers_shift_and_stays_near_zero_when_aligned():
    """The first-peak finder (default) recovers a real shift, but is no-shift-biased where
    there is none and never rails to the search boundary — unlike a raw argmax."""
    vol = _phantom3d()
    fx = torch.from_numpy(vol)[None]
    # (a) a clear shift is recovered (pull field ~ +0.8 to align a -0.8-shifted moving).
    moved = torch.from_numpy(_yshift3d(vol, -0.8))[None]
    fld, _ = xcorr_search_flow_3d(fx, moved, pe_axis=1, max_shift=3, reg_sigma=0.0)
    assert abs(float(fld[0, 8:-8, 8:-8, 4:-4].median()) - 0.8) < 0.2
    # (b) aligned pair (no shift) → field stays near zero and bounded by max_shift.
    rng = np.random.default_rng(1)
    noisy = torch.from_numpy((vol + 0.05 * rng.standard_normal(vol.shape)).astype("f4"))[None]
    fz, _ = xcorr_search_flow_3d(fx, noisy, pe_axis=1, max_shift=3, reg_sigma=0.0)
    assert abs(float(fz[0, 8:-8, 8:-8, 4:-4].median())) < 0.15  # no-shift biased
    assert float(fz.abs().max()) <= 3.0 + 1e-4  # never past the boundary


def test_optical_flow_lk_3d_recovers_uniform_shift():
    vol = _phantom3d()
    moved = _yshift3d(vol, 1.3)  # content shifted +1.3 along y
    fx = torch.from_numpy(vol)[None]
    mv = torch.from_numpy(moved)[None]
    disp = optical_flow_lk_3d(fx, mv, pe_axis=1, n_iters=6)[0]  # pull: moving(x+disp)=fixed
    core = disp[6:-6, 6:-6, 3:-3]
    assert abs(float(core.mean()) - (-1.3)) < 0.15


def test_xcorr_3d_recovers_uniform_shift():
    vol = _phantom3d()
    moved = _yshift3d(vol, -0.8)
    field, _conf = xcorr_search_flow_3d(
        torch.from_numpy(vol)[None], torch.from_numpy(moved)[None], pe_axis=1, max_shift=3
    )
    disp = field[0]
    core = disp[6:-6, 6:-6, 3:-3]
    assert abs(float(core.mean()) - 0.8) < 0.15


def test_xcorr_3d_returns_nonneg_confidence_matching_shape():
    """The searchlight returns a (field, conf) pair; conf is non-negative, finite, matches
    the field shape, and is positive over the well-textured region where the shift is
    determined (the map the -reg_sigma smoother trusts as its weight)."""
    vol = _phantom3d()
    moved = _yshift3d(vol, -0.8)
    field, conf = xcorr_search_flow_3d(
        torch.from_numpy(vol)[None], torch.from_numpy(moved)[None], pe_axis=1, max_shift=3
    )
    assert conf.shape == field.shape
    assert float(conf.min()) >= 0.0
    assert torch.isfinite(conf).all()
    assert float(conf[0, 8:-8, 8:-8, 4:-4].mean()) > 0.0


def test_xcorr_3d_curve_out_captures_full_landscape():
    """curve_out collects the per-voxel correlation at every trial offset; the discrete
    argmax of that curve agrees with where the returned field points."""
    vol = _phantom3d()
    moved = _yshift3d(vol, -0.8)  # pull shift is +0.8
    curve: list[torch.Tensor] = []
    field, _conf = xcorr_search_flow_3d(
        torch.from_numpy(vol)[None],
        torch.from_numpy(moved)[None],
        pe_axis=1,
        max_shift=3,
        trial_step=0.5,
        reg_sigma=0.0,
        curve_out=curve,
    )
    offsets = torch.arange(-3.0, 3.0 + 1e-6, 0.5)
    assert len(curve) == len(offsets)
    assert all(c.shape == field.shape for c in curve)
    stack = torch.stack(curve, 0)[:, 0]  # (nd, X, Y, Z)
    argmax_off = offsets[stack.argmax(0)]  # per-voxel discrete peak offset
    core = argmax_off[6:-6, 6:-6, 3:-3]
    assert abs(float(core.mean()) - 0.8) < 0.4  # nearest grid to the true +0.8 shift


def test_xcorr_reg_sigma_suppresses_dropout_rail():
    """Confidence-weighted smoothing (reg_sigma>0) fills a signal-void patch — where the
    search rails at ±max_shift — from its confident neighbours, instead of leaving the
    rail. This is the robustness the user asked for: 'voxels resemble their neighbours'."""
    rng = np.random.default_rng(0)
    vol = _phantom3d()
    moved = _yshift3d(vol, -0.8)
    # Punch a signal-void cube into the moving volume: the searchlight there has nothing
    # to lock onto and rails to the search boundary.
    void = (slice(16, 24), slice(16, 24), slice(6, 10))
    moved = moved.copy()
    moved[void] = 0.01 * rng.standard_normal(moved[void].shape).astype(np.float32)
    fx = torch.from_numpy(vol)[None]
    mv = torch.from_numpy(moved)[None]
    raw, _ = xcorr_search_flow_3d(fx, mv, pe_axis=1, max_shift=3, reg_sigma=0.0)
    reg, _ = xcorr_search_flow_3d(fx, mv, pe_axis=1, max_shift=3, reg_sigma=1.5)
    # In the void, the un-regularised field rails far from the true 0.8; regularisation
    # pulls it back toward the surrounding consensus.
    err_raw = (raw[0][void] - 0.8).abs().mean()
    err_reg = (reg[0][void] - 0.8).abs().mean()
    assert float(err_reg) < float(err_raw)
    # The field is clamped to the searched range — never extrapolates past max_shift.
    assert float(raw[0].abs().max()) <= 3.0 + 1e-4
    assert float(reg[0].abs().max()) <= 3.0 + 1e-4


def test_noshift_hard_guard_zeros_low_prominence():
    """The opt-in hard guard (noshift_margin>0) zeros a voxel whose peak barely beats the
    zero-shift correlation. With a large margin the whole (small-shift) field collapses to
    ~0; the default (margin 0) leaves it intact — proving the guard is off by default."""
    vol = _phantom3d()
    moved = _yshift3d(vol, -0.5)
    fx = torch.from_numpy(vol)[None]
    mv = torch.from_numpy(moved)[None]
    default_field, _ = xcorr_search_flow_3d(fx, mv, pe_axis=1, max_shift=3, reg_sigma=0.0)
    guarded_field, _ = xcorr_search_flow_3d(
        fx, mv, pe_axis=1, max_shift=3, reg_sigma=0.0, noshift_margin=0.9
    )
    assert float(default_field[0][6:-6, 6:-6, 3:-3].mean().abs()) > 0.3  # recovers the shift
    assert float(guarded_field.abs().mean()) < float(default_field.abs().mean())


def test_3d_solve_beats_averaging_the_two_cuts():
    """The core -is_3dacq claim: one 3-D solve recovers the field better than either
    valid perpendicular 2-D cut OR their flat average, on a noisy anisotropic volume."""
    rng = np.random.RandomState(0)
    vol = _phantom3d()
    shifts = np.array([0.0, 0.6, 1.1, -0.5, -1.0, 0.8, 0.3, -0.7], dtype=np.float32)
    series = np.stack([_yshift3d(vol, s) for s in shifts], -1)
    series = series + rng.randn(*series.shape).astype(np.float32) * 0.10  # noise
    truth = -shifts  # uniform pull displacement per frame

    def err(res):
        d = res.pe_displacement().numpy()  # (nx,ny,nz,T)
        core = d[6:-6, 6:-6, 3:-3, :]
        return float(np.abs(core - truth[None, None, None, :]).mean())

    common = dict(
        pe_axis=1, backend="flow", ref_mode="mean", device=torch.device("cpu"), verbose=False
    )
    res3d = estimate_residual_flow(series, slice_axis=2, is_3dacq=True, **common)
    axial = estimate_residual_flow(series, slice_axis=2, **common)  # 2-D cut, pools x
    sagittal = estimate_residual_flow(series, slice_axis=0, **common)  # 2-D cut, pools z
    e3d, ea, es = err(res3d), err(axial), err(sagittal)
    davg = 0.5 * (axial.pe_displacement().numpy() + sagittal.pe_displacement().numpy())
    core = davg[6:-6, 6:-6, 3:-3, :]
    e_avg = float(np.abs(core - truth[None, None, None, :]).mean())
    # 3-D is no worse than the better cut and strictly better than the flat average.
    assert e3d <= min(ea, es) * 1.15
    assert e3d < e_avg


def test_phase_backend_has_no_3d_path():
    with pytest.raises(ValueError, match="phase backend has no 3-D"):
        _build_flow3d_fn(
            "phase", 1, n_levels=3, n_iters=4, window_sigma=2.0, max_shift=3, trial_step=0.5
        )


def test_3d_rotaware_runs_and_reduces(known_shift_series):
    """Rotation-aware + 3D acquisition: identity motion → PE-axis-dominant, finite."""
    data, _ = known_shift_series
    T = data.shape[-1]
    M = torch.eye(4).repeat(T, 1, 1)
    aff = np.diag([3.0, 3.0, 3.0, 1.0])
    res = estimate_residual_flow_rotaware(
        data,
        data,
        M,
        M,
        aff,
        pe_axis=1,
        slice_axis=2,
        is_3dacq=True,
        fuse="off",
        automask=False,
        device=torch.device("cpu"),
        verbose=False,
    )
    comps = dict((a, d) for a, d in res.warp_components())
    assert np.isfinite(comps[1].numpy()).all()
    assert (
        float(comps[1].abs().max())
        > (float(comps[0].abs().max()) + float(comps[2].abs().max())) * 5
    )


def test_warp_time_pcs(known_shift_series):
    """Warp temporal PCs: (T, k) unit-variance regressors; empty warp → None."""
    from fastfuncstuff.processing.locomoco import warp_time_pcs

    data, _ = known_shift_series
    T = data.shape[-1]
    res = estimate_residual_flow(
        data, pe_axis=1, slice_axis=2, ref_mode="mean", device=torch.device("cpu"), verbose=False
    )
    scores, var = warp_time_pcs(res.warp_components(), n_pcs=3)
    assert scores.shape == (T, 3)
    assert abs(float(scores.std(dim=0).mean()) - 1.0) < 0.1  # normalised to unit variance
    assert var.shape == (3,) and 0.0 <= float(var.sum()) <= 1.0001
    empty, _ = warp_time_pcs([(1, torch.zeros(4, 4, 2, T))], n_pcs=3)
    assert empty is None


def test_refine_reduce_honors_ref_mode():
    """Refine reference aggregate respects -ref (max→max, median→median); first/index→mean."""
    from fastfuncstuff.processing.locomoco import _refine_reduce

    x = torch.rand(4, 4, 2, 6)  # (nx,ny,nz,T)
    assert torch.allclose(_refine_reduce(x, "max", 3), x.max(dim=3).values)
    assert torch.allclose(_refine_reduce(x, "median", 3), x.median(dim=3).values)
    assert torch.allclose(_refine_reduce(x, "mean", 3), x.mean(dim=3))
    assert torch.allclose(_refine_reduce(x, "first", 3), x.mean(dim=3))  # single-frame → mean
    assert torch.allclose(_refine_reduce(x, "2", 3), x.mean(dim=3))  # index → mean


def test_converge_stops_refine_early(known_shift_series, capsys):
    """A huge -converge threshold halts the refine loop after the first pass."""
    data, _ = known_shift_series
    estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="mean",
        refine_rounds=5,
        converge=999.0,
        device=torch.device("cpu"),
        verbose=True,
    )
    out = capsys.readouterr().out
    assert out.count("refine pass") == 1 and "converged" in out


def test_no_converge_runs_all_refine_rounds(known_shift_series, capsys):
    """With -converge off, every -refine round runs and reports its step size."""
    data, _ = known_shift_series
    estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="mean",
        refine_rounds=2,
        converge=0.0,
        device=torch.device("cpu"),
        verbose=True,
    )
    assert capsys.readouterr().out.count("refine pass") == 2


def test_refine_max_ref_3d_runs(known_shift_series):
    """3-D plain path with -ref max + refine stays finite (max honoured through refine)."""
    data, _ = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="max",
        refine_rounds=1,
        is_3dacq=True,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert np.isfinite(res.pe_displacement().numpy()).all()


def test_first_n_windows_the_aggregate():
    """-first_n restricts mean/max/median to the first N frames; index unaffected."""
    from fastfuncstuff.processing.locomoco import _refine_reduce, _select_ref_vol

    x = torch.arange(2 * 2 * 1 * 8).float().reshape(2, 2, 1, 8)  # (nx,ny,nz,T), rising in T
    assert torch.allclose(_select_ref_vol(x, "mean", first_n=4), x[..., :4].mean(dim=3))
    assert torch.allclose(_select_ref_vol(x, "max", first_n=3), x[..., :3].max(dim=3).values)
    assert torch.allclose(_select_ref_vol(x, "mean", first_n=None), x.mean(dim=3))
    assert torch.allclose(_select_ref_vol(x, "mean", first_n=99), x.mean(dim=3))  # clamp to T
    # refine aggregate (canonical dim=0) windows the same way
    c = torch.arange(6 * 2 * 2).float().reshape(6, 2, 2)  # (T,H,W)
    assert torch.allclose(_refine_reduce(c, "max", 0, first_n=2), c[:2].max(dim=0).values)


def test_relative_convergence_stops_when_step_plateaus():
    """_refine_converged: relative criterion fires when a pass barely improves the step."""
    from fastfuncstuff.processing.locomoco import _refine_converged

    # step decreasing 8% then 3%; converge_rel=0.05 → continue at 8%, stop at 3%.
    assert _refine_converged(0.0580, 0.0631, converge=0.0, converge_rel=0.05) is None
    assert _refine_converged(0.0563, 0.0580, converge=0.0, converge_rel=0.05) is not None
    # absolute still works; no prev_step → relative can't fire.
    assert _refine_converged(0.01, None, converge=0.02, converge_rel=0.05) is not None
    assert _refine_converged(0.05, None, converge=0.0, converge_rel=0.05) is None


def test_converge_rel_early_stop_integration(known_shift_series, capsys):
    """A large converge_rel stops refine as soon as it has two passes to compare."""
    data, _ = known_shift_series
    estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="mean",
        refine_rounds=5,
        converge_rel=0.9,
        device=torch.device("cpu"),
        verbose=True,
    )
    out = capsys.readouterr().out
    assert (
        out.count("refine pass") == 2 and "converged" in out
    )  # stops after 2nd (first comparison)


def test_spatial_highpass_removes_smooth_keeps_edge():
    """The unsharp high-pass annihilates a smooth ramp (interior) but keeps an edge."""
    x = torch.linspace(0.0, 1.0, 32)
    ramp = x.view(1, 1, 32).expand(1, 32, 32).contiguous()
    hp = _lm._spatial_highpass(ramp, 3.0)
    # Blur of a linear function is itself in the interior, so the high-pass ~ 0 there.
    assert hp[:, :, 6:26].abs().max() < 0.02
    edge = torch.zeros(1, 32, 32)
    edge[:, :, 16:] = 1.0
    hpe = _lm._spatial_highpass(edge, 3.0)
    assert hpe[:, :, 14:18].abs().max() > 0.3  # edge energy retained
    assert torch.equal(_lm._spatial_highpass(edge, 0.0), edge)  # sigma<=0 is a no-op


def test_hpf_spatial_improves_recovery_under_smooth_contamination():
    """A smooth PE-axis intensity ramp whose amplitude drifts per frame violates
    brightness-constancy and biases the flow toward a phantom shift. Estimating on the
    spatial high-pass strips that smooth component, so recovery is closer to truth."""
    base = _phantom()
    nx, ny, nz = base.shape
    shifts = np.array([0.0, 0.6, -0.8, 1.1, -0.5], np.float32)
    yy = (np.arange(ny) / ny).astype(np.float32)[None, :, None]  # smooth ramp along PE (y)
    amps = np.array([0.0, 0.4, -0.5, 0.6, -0.3], np.float32) * float(base.mean())
    data = np.zeros((*base.shape, len(shifts)), np.float32)
    for t, sh in enumerate(shifts):
        data[..., t] = _shift_along_y(base, float(sh)) + amps[t] * yy
    common = dict(
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        device=torch.device("cpu"),
        verbose=False,
    )

    def maxerr(res):
        pe = res.pe_displacement().numpy()
        est = np.median(pe.reshape(-1, pe.shape[-1]), axis=0)
        return float(np.abs(est + shifts).max())  # pull disp recovers -shift

    e_plain = maxerr(estimate_residual_flow(data, **common))
    e_hpf = maxerr(estimate_residual_flow(data, hpf_sigma=6.0, **common))
    assert e_hpf < e_plain


def test_hpf_spatial_correction_keeps_raw_intensities(known_shift_series):
    """Estimation runs on the near-zero-mean high-passed frames, but the correction
    resamples the RAW series — so the output keeps its true intensity level, not the
    high-passed one (a regression guard against feeding hp data to _correct_pe)."""
    data, _ = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        hpf_sigma=5.0,
        device=torch.device("cpu"),
        verbose=False,
    )
    corr = res.corrected_series().numpy()
    assert corr.mean() == pytest.approx(float(data.mean()), rel=0.05)


def test_hpf_spatial_3dacq_runs_and_keeps_raw_intensities(known_shift_series):
    """The 3-D-acquisition path (single 3-D solve) honours hpf_sigma and still resamples
    the raw series — recovers the shift and preserves the intensity level."""
    data, shifts = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        is_3dacq=True,
        hpf_sigma=5.0,
        device=torch.device("cpu"),
        verbose=False,
    )
    pe = res.pe_displacement().numpy()
    est = np.median(pe.reshape(-1, pe.shape[-1]), axis=0)
    assert np.corrcoef(est, -shifts)[0, 1] > 0.95
    corr = res.corrected_series().numpy()
    assert corr.mean() == pytest.approx(float(data.mean()), rel=0.05)


def test_hpf_spatial_multiecho_runs_and_keeps_raw_intensities():
    """The multi-echo 3-D joint solve (the -me_3depi path) honours hpf_sigma end-to-end
    and each echo's corrected series keeps its raw intensity level (resample-on-raw)."""
    from fastfuncstuff.processing.locomoco import estimate_residual_flow_multiecho

    base = _phantom(nx=32, ny=32, nz=6)
    shifts = np.array([0.0, 0.7, -0.6, 1.0], np.float32)
    tes = [10.0, 25.0, 40.0]
    datas = []
    for k in range(len(tes)):
        d = np.zeros((*base.shape, len(shifts)), np.float32)
        for t, sh in enumerate(shifts):
            # later echoes shift more (alpha ~ TE) and are dimmer (smooth T2* decay)
            d[..., t] = _shift_along_y(base, float(sh) * tes[k] / tes[0]) * (tes[0] / tes[k])
        datas.append(d)
    res = estimate_residual_flow_multiecho(
        datas,
        tes,
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        refine_rounds=1,
        hpf_sigma=4.0,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert len(res.per_echo) == 3
    for j, pe_res in enumerate(res.per_echo):
        corr = pe_res.corrected_series().numpy()
        assert corr.mean() == pytest.approx(float(datas[j].mean()), rel=0.05)


def test_match_localnorm_beats_highpass_under_multiplicative_gain():
    """A per-frame MULTIPLICATIVE gain that varies in space is what the pre-steady-state
    ramp looks like (T1 saturation is tissue-dependent, so the first frames are brighter
    by a factor that is not constant across the brain). ``hpf_sigma`` only SUBTRACTS a
    blurred copy, which cannot cancel a gain riding on the structure; ``match=localnorm``
    divides a local scale out too, so it can. Guards the distinction between the two.
    """
    base = _phantom()
    nx, ny, nz = base.shape
    shifts = np.array([0.0, 0.6, -0.8, 1.1, -0.5], np.float32)
    yy = (np.arange(ny) / ny).astype(np.float32)[None, :, None]
    gains = np.array([0.0, 0.35, -0.30, 0.40, -0.25], np.float32)
    data = np.zeros((*base.shape, len(shifts)), np.float32)
    for t, sh in enumerate(shifts):
        data[..., t] = _shift_along_y(base, float(sh)) * (1.0 + gains[t] * yy)
    common = dict(
        pe_axis=1,
        slice_axis=2,
        ref_mode="first",
        n_iters=6,
        device=torch.device("cpu"),
        verbose=False,
    )

    def maxerr(res):
        pe = res.pe_displacement().numpy()
        est = np.median(pe.reshape(-1, pe.shape[-1]), axis=0)
        return float(np.abs(est + shifts).max())  # pull disp recovers -shift

    e_plain = maxerr(estimate_residual_flow(data, **common))
    e_hpf = maxerr(estimate_residual_flow(data, hpf_sigma=6.0, **common))
    e_match = maxerr(estimate_residual_flow(data, match="localnorm", match_sigma=6.0, **common))
    assert e_match < e_hpf < e_plain


def test_match_correction_keeps_raw_intensities(known_shift_series):
    """``match`` transforms the ESTIMATION frames only — local z-scoring leaves a
    near-zero-mean image, so a corrected series near that level would mean the prepped
    data leaked into ``_correct_pe`` instead of the raw series."""
    data, _ = known_shift_series
    res = estimate_residual_flow(
        data,
        pe_axis=1,
        slice_axis=2,
        match="localnorm",
        device=torch.device("cpu"),
        verbose=False,
    )
    assert res.corrected_series().mean() > 0.5 * float(data.mean())


def test_ngf_match_is_invariant_to_a_local_gain_where_localnorm_is_not():
    """The property `-match ngf` exists for: a BOLD-like gain must not survive it.

    A task response is approximately a local multiplicative gain, and
    ``grad(cS) = c*grad(S) + S*grad(c)``, so on an anatomical edge inside a responding
    region the gradient DIRECTION is untouched however large the gain is. That is
    where the contamination measured on the 0.8mm checkerboard run lived, and where a
    brightness-constancy solve reads the response as displacement.

    Invariance is exact only where ``|grad|`` clears the eta floor -- eta is scaled
    from the whole volume, so a LOCAL gain shifts the normalisation slightly in
    weak-gradient tissue. Strong edges are what LK weights anyway, so that is where
    the property is asserted.
    """
    from fastfuncstuff.processing.locomoco import _match_prep

    # Structured, not noise: NGF is about edge ORIENTATION, and white noise has no
    # stable orientation to preserve.
    vol = torch.full((1, 32, 32, 32), 40.0)
    vol[:, 6:26, 6:26, 6:26] = 160.0
    vol[:, 12:20, 10:22, 8:24] = 90.0
    g = torch.Generator().manual_seed(3)
    vol = vol + torch.randn(1, 32, 32, 32, generator=g) * 2.0

    gain = torch.ones(1, 32, 32, 32)
    gain[:, 4:28, 4:28, 4:28] = 1.25  # a wide "activation", rim far from the edges tested

    prepped = {
        m: (_match_prep(vol, m, 6.0, pe_axis=1), _match_prep(vol * gain, m, 6.0, pe_axis=1))
        for m in ("ngf", "localnorm")
    }
    # Anatomical edges well inside the gain region, away from its rim.
    edge = torch.zeros(32, 32, 32, dtype=torch.bool)
    edge[11:13, 12:20, 12:20] = True  # the inner block's face
    edge[19:21, 12:20, 12:20] = True

    drift = {}
    for m, (base, gained) in prepped.items():
        scale = base[0][edge].abs().mean().item()
        drift[m] = (gained - base)[0][edge].abs().mean().item() / max(scale, 1e-12)
    assert drift["ngf"] < 0.05, drift
    # Not a claim that localnorm is useless -- it is the default for good reasons --
    # only that it does not deliver THIS invariance, which is why ngf was added.
    assert drift["localnorm"] > 4 * drift["ngf"], drift


def test_ngf_match_says_so_when_the_encode_axis_is_unavailable():
    from fastfuncstuff.processing.locomoco import _match_prep

    vol = torch.randn(1, 12, 12, 12)
    with pytest.raises(ValueError, match="encode axis"):
        _match_prep(vol, "ngf", 6.0)
    with pytest.raises(ValueError, match="localnorm"):
        _match_prep(vol, "ngf", 6.0, skip_axis=1, pe_axis=1)


def test_warp3d_pull_honours_the_kernel_and_clamps_at_the_edge():
    """The rotation-aware correction was trilinear whatever -warp_interp said.

    On a band-limited volume a sub-voxel 3-D pull must come out closer to the analytic
    answer with the high-order kernels than with trilinear, and a pull past the edge
    must clamp (grid_sample's border padding), not zero the face.
    """
    from fastfuncstuff.processing.locomoco import _warp3d_pull

    n = 24
    g = torch.arange(n, dtype=torch.float32)
    x, y, z = torch.meshgrid(g, g, g, indexing="ij")

    def f(x, y, z):
        return torch.sin(2 * torch.pi * x / 8) * torch.cos(2 * torch.pi * y / 9) + torch.sin(
            2 * torch.pi * z / 7
        )

    vol = f(x, y, z)
    dx, dy, dz = (torch.full_like(vol, s) for s in (0.37, -0.29, 0.41))
    truth = f(x + dx, y + dy, z + dz)
    core = (slice(6, -6),) * 3
    err = {
        m: float((_warp3d_pull(vol, dx, dy, dz, mode=m) - truth)[core].abs().mean())
        for m in ("bilinear", "bicubic", "lanczos")
    }
    assert err["bicubic"] < 0.5 * err["bilinear"], err
    assert err["lanczos"] < 0.5 * err["bilinear"], err

    out = torch.full_like(vol, 2.0)
    edge = _warp3d_pull(out, torch.full_like(vol, -3.0), dy * 0, dz * 0, mode="lanczos")
    assert torch.allclose(edge, out), "a pull past the edge zeroed the face"


def test_defaults_are_one_refine_eight_iters_and_a_median_reference():
    """Measured on A01D and a 1.25 mm run: 16 iterations with 2-3 refines (-superhard)
    changed the corrected data by ~1% tSNR; the later refine passes moved the estimate
    < 0.01 vox and the median reference made no measurable difference."""
    from fastfuncstuff.cli.locomoco import _apply_preset, _parse

    def resolved(*extra):
        a = _parse(["-input", "x.nii.gz", "-pe_dir", "y", *extra])
        _apply_preset(a)
        return a

    a = resolved()
    assert (a.iters, a.refine, a.levels, a.xcorr_step, a.stride) == (8, 1, [3], [0.5], 8)
    assert a.ref is None  # resolves to median (max if rotation-aware)
    sup = resolved("-superhard")
    assert (sup.iters, sup.refine, sup.levels, sup.xcorr_step) == (16, 3, [5], [0.25])
    # an explicit flag wins over the preset, EVEN when it equals the default
    assert resolved("-superhard", "-refine", "1").refine == 1
    assert resolved("-superhard", "-iters", "12").iters == 12
    # list-valued knobs reach the preset too (comparing [3] with 3 once meant they never did)
    work = resolved("-workhard")
    assert (work.levels, work.xcorr_step, work.stride, work.iters, work.refine) == (
        [4], [0.25], 4, 8, 1,
    )  # fmt: skip


def test_qwarp_backend_follows_refine_and_the_polish_is_one_pass():
    """Under -backend qwarp -refine drives the qwarp passes (default 1: it registers to a
    cleaned-up template, so two passes); the -final_qwarp polish is always one."""
    from fastfuncstuff.cli.locomoco import _apply_preset, _parse, _qwarp_template_args

    def passes(*extra, backend=False):
        a = _parse(["-input", "x.nii.gz", "-pe_dir", "y", *extra])
        _apply_preset(a)
        return _qwarp_template_args(a, backend)[1]

    assert passes(backend=True) == 1  # initial + one refine pass
    assert passes("-refine", "0", backend=True) == 0
    assert passes("-refine", "2", backend=True) == 2
    assert passes("-final_qwarp") == 0
    assert passes("-final_qwarp", "-refine", "3") == 0  # -refine never drives the polish
    with pytest.raises(SystemExit):  # the separate flag is gone
        _parse(["-input", "x.nii.gz", "-pe_dir", "y", "-qwarp_refine", "2"])


def test_refine_loop_frees_the_first_estimate_and_rebuilds_it_on_divergence():
    """The last corrected series used to be kept through every pass, only for a rollback."""
    import weakref

    from fastfuncstuff.processing.locomoco import _refine_loop

    raw = torch.arange(12.0).reshape(3, 4)
    held = [torch.full((3, 4), 0.5), raw + 0.5]
    first = weakref.ref(held[1])

    def estimate(ref):
        assert first() is None, "the replaced series is still alive during the next pass"
        return torch.full((3, 4), 50.0), raw + 50.0  # a runaway step

    disp, corrected = _refine_loop(
        estimate,
        held,
        reduce_ref=lambda c: c.mean(dim=0),
        brain_rms=lambda d, p: float((d - p).pow(2).mean() ** 0.5),
        refine_rounds=2,
        converge=0.0,
        converge_rel=0.0,
        max_shift=3.0,
        verbose=False,
        rebuild=lambda d: raw + d,
    )
    assert held == []
    assert torch.equal(disp, torch.full((3, 4), 0.5))
    assert torch.equal(corrected, raw + 0.5)
