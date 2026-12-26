"""CPU Numba kernels (processing/numba_kernels.py) against the torch paths they replace.

Each kernel claims either bit-identity with its torch route (inversion, Jacobian, warp)
or agreement to float32 rounding (the smoothing, the fused local correlation). The torch
routes are reached by pretending to be under torch.compile, which is exactly the switch
the code uses to stay off Numba.
"""

from __future__ import annotations

import pytest
import torch

import fastfuncstuff.processing.formwarp as fw
from fastfuncstuff.processing.cost import LocalCorrelationCPU, _separable_smooth_3d
from fastfuncstuff.processing.interp import trilinear_interpolate_multi

SHAPES = [(9, 11, 10), (5, 6, 7), (2, 9, 4), (3, 1, 8)]


@pytest.fixture
def torch_route(monkeypatch):
    def force():
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    return force


def _field(shape, scale=2.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(shape, generator=g) * scale for _ in range(3))


@pytest.mark.parametrize("shape", [(30, 7, 40), (5, 6, 7), (1, 4, 9)])
@pytest.mark.parametrize("kernel", ["gauss", "box"])
def test_smoothing_and_its_adjoint_match_the_torch_path(shape, kernel, torch_route):
    """Axes shorter than the kernel (radius 12 on a 5-voxel axis) included."""
    vol = torch.randn(1, 2, *shape, generator=torch.Generator().manual_seed(1))
    vol.requires_grad_(True)
    new = _separable_smooth_3d(vol, 4.0 if kernel == "gauss" else 3, kernel)
    seed = torch.randn_like(new)
    (g_new,) = torch.autograd.grad(new, vol, seed)
    torch_route()
    old = _separable_smooth_3d(vol, 4.0 if kernel == "gauss" else 3, kernel)
    (g_old,) = torch.autograd.grad(old, vol, seed)
    torch.testing.assert_close(new, old, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(g_new, g_old, rtol=1e-5, atol=1e-6)


@pytest.mark.slow  # 11s
def test_smoothing_backward_is_the_exact_adjoint():
    vol = torch.randn(1, 2, 9, 4, 11, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: _separable_smooth_3d(x, 4.0, "gauss"), (vol,))


def _torch_inversion(xd, yd, zd, n_iter):
    nz, ny, nx = xd.shape
    kk, jj, ii = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) for n in (nz, ny, nx)), indexing="ij"
    )
    ex, ey, ez = -xd, -yd, -zd
    field = torch.stack([xd, yd, zd])
    for _ in range(n_iter):
        s = trilinear_interpolate_multi(
            field, (ii + ex).reshape(-1), (jj + ey).reshape(-1), (kk + ez).reshape(-1)
        )
        dx, dy, dz = s.T.reshape(3, nz, ny, nx).unbind(0)
        ex, ey, ez = -dx, -dy, -dz
    return ex, ey, ez


@pytest.mark.parametrize("shape", SHAPES)
def test_fused_inversion_is_bit_identical_to_the_grid_sample_sweeps(shape):
    xd, yd, zd = _field(shape)
    new = fw.invert_displacement_field(xd, yd, zd, n_iter=6)
    for a, b in zip(new, _torch_inversion(xd, yd, zd, 6), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("shape", SHAPES)
def test_fused_jacobian_and_penalty_offenders_are_bit_identical(shape, torch_route):
    from fastfuncstuff.processing.numba_kernels import jacobian_cpu
    from fastfuncstuff.processing.penalty import compute_jacobian_energy, penalty_energy

    field = _field(shape, scale=1.5)
    det_new = fw.jacobian_determinant(*field)
    owing_new = jacobian_cpu(*field, cut=1.0)[1]
    torch_route()
    assert torch.equal(det_new, fw.jacobian_determinant(*field))
    je, se = compute_jacobian_energy(*field)
    assert torch.equal(owing_new, penalty_energy(je, se) > 0)


@pytest.mark.parametrize("shape", SHAPES)
def test_fused_warp_and_its_displacement_gradient_are_bit_identical(shape, torch_route):
    src = torch.rand(shape, generator=torch.Generator().manual_seed(3))
    field = _field(shape, scale=3.0)

    def run():
        leaves = [t.clone().requires_grad_(True) for t in field]
        out = fw._warp_diff(src, *leaves)
        return out, torch.autograd.grad((out * out).sum(), leaves)

    out_new, g_new = run()
    torch_route()
    out_old, g_old = run()
    assert torch.equal(out_new, out_old)
    assert all(torch.equal(a, b) for a, b in zip(g_new, g_old, strict=True))


@pytest.mark.parametrize("mode,sigma,kernel", [("lpa", 4.0, "gauss"), ("cc", 3, "box")])
def test_fused_local_correlation_matches_autograd(mode, sigma, kernel, torch_route):
    g = torch.Generator().manual_seed(4)
    shape = (12, 9, 14)
    a = torch.rand(shape, generator=g) * 100
    b = 0.5 * a + torch.rand(shape, generator=g) * 40
    w = (torch.rand(shape, generator=g) > 0.3).float()

    la, lb = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
    new = LocalCorrelationCPU.apply(la, lb, w, None, float(sigma), kernel, mode)
    g_new = torch.autograd.grad(new, (la, lb))

    torch_route()
    la, lb = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
    old = fw.image_metric(la, lb, w, metric=mode, cc_radius=int(sigma), lpa_sigma=sigma)
    g_old = torch.autograd.grad(old, (la, lb))

    # Measured: cost within 2e-7, gradients within 2e-6 relative (float32 op order and a
    # double sum here against autograd's float32 chain).
    torch.testing.assert_close(new.detach(), old.detach(), rtol=1e-6, atol=1e-6)
    for x, y in zip(g_new, g_old, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-5 * float(y.abs().max()))


@pytest.mark.parametrize(
    "vol,patch,n_patch",
    [((20, 23, 21), (5, 6, 4), 7), ((9, 1, 8), (4, 1, 5), 3), ((12, 14, 13), (12, 14, 13), 1)],
)
def test_fused_compose_and_sample_is_bit_identical(vol, patch, n_patch, torch_route):
    """qwarp's compose-and-sample, and the gradient sample Gauss-Newton takes after it."""
    from fastfuncstuff.processing.interp import (
        batched_compose_and_interpolate,
        batched_interp_3ch_packed,
    )
    from fastfuncstuff.processing.numba_kernels import compose_and_sample_cpu

    g = torch.Generator().manual_seed(0)
    nz, ny, nx = vol
    src = torch.randn(vol, generator=g)
    warp = torch.randn(3, *vol, generator=g) * 2
    grad = torch.randn(3, *vol, generator=g)
    kk, jj, ii = (
        t.reshape(-1).float()
        for t in torch.meshgrid(*(torch.arange(n) for n in patch), indexing="ij")
    )
    origin = [
        torch.randint(0, n - p + 1, (n_patch,), generator=g).float()
        for n, p in zip(vol, patch, strict=True)
    ]
    kb, jb, ib = origin
    bi, bj, bk = ib[:, None] + ii, jb[:, None] + jj, kb[:, None] + kk
    # Displacements of a few voxels, so both clamps (the warp's and the source's) bind.
    h = [torch.randn(n_patch, ii.numel(), generator=g) * 3 for _ in range(3)]
    args = (src, *warp, *h, ii, jj, kk, ib, jb, kb, nx, ny, nz)
    kw = dict(global_warp_3ch=warp, base_i=bi, base_j=bj, base_k=bk)
    with torch.no_grad():
        new = batched_compose_and_interpolate(*args, **kw)
        fused = compose_and_sample_cpu(src, warp, *h, bi, bj, bk, grad)
        torch_route()
        old = batched_compose_and_interpolate(*args, **kw)
        pos = [
            (a + b).clamp(-0.499, n - 0.501)
            for a, b, n in zip(old[1:], (bi, bj, bk), (nx, ny, nz), strict=True)
        ]
        g_old = batched_interp_3ch_packed(grad, *pos).permute(1, 0, 2)
    for a, b, c in zip(new, fused[:4], old, strict=True):
        assert torch.equal(a, c)
        assert torch.equal(b, c)
    assert torch.equal(fused[4], g_old)


@pytest.mark.parametrize(
    "n_dir,n_patch,n_vox,n_basis,centred",
    [(3, 7, 300, 4, True), (2, 3, 500, 8, False), (3, 1, 9000, 12, True), (1, 40, 64, 4, True)],
)
def test_fused_gn_normal_equations_match_the_chunked_einsum(
    n_dir, n_patch, n_vox, n_basis, centred, torch_route
):
    """Float32 rounding against the torch route, and closer than it to float64.

    The single-patch case is split across threads (level 0's shape); zero-weight
    voxels are skipped rather than multiplied by zero.
    """
    import fastfuncstuff.processing.warp as W

    g0 = torch.Generator().manual_seed(0)
    # A strided (D, B, V) view of a (B, 3, V) buffer, as the compose kernel hands it over.
    g = torch.randn(n_patch, 3, n_vox, generator=g0).permute(1, 0, 2)[:n_dir]
    hw = torch.rand(n_dir, 1, 1, generator=g0) + 0.5
    bt = torch.randn(n_vox, n_basis, generator=g0)
    omega = torch.rand(n_patch, n_vox, generator=g0)
    omega[omega < 0.2] = 0
    scale = (torch.rand(n_patch, 1, generator=g0) + 0.5).expand(-1, n_vox)
    res = torch.randn(n_patch, n_vox, generator=g0)
    mean = torch.randn(n_patch, 1, n_dir * n_basis, generator=g0) if centred else None
    args = (g, hw, bt, scale, omega, res, mean)
    h_new, g_new = W._gn_accumulate(*args, 4096)
    torch_route()
    h_old, g_old = W._gn_accumulate(*args, 4096)
    h_ref, g_ref = W._gn_accumulate(*(a.double() if a is not None else None for a in args), 4096)

    def rel(a, ref):
        return ((a.double() - ref).abs().max() / ref.abs().max()).item()

    # float32 rounding: under 2e-7 on arm64, 2.2e-7 on x86 (different summation order).
    for new, old, ref in ((h_new, h_old, h_ref), (g_new, g_old, g_ref)):
        assert rel(new, ref) < 5e-7
        assert rel(new, ref) <= rel(old, ref)
    assert torch.equal(h_new, h_new.transpose(-1, -2))


@pytest.mark.parametrize(
    "shape,scale", [((9, 11, 10), 0.8), ((4, 5, 6, 7), 1.0), ((2, 1, 4), 0.7), ((40, 3, 3, 3), 0.3)]
)
def test_fused_hexahedron_penalty_matches_the_torch_route(shape, scale, torch_route):
    """Float32 rounding, not bits: ATen's pow is Sleef's and Numba's is libm's, so a
    voxel near the deadband or with a huge energy can differ in its last bits."""
    from fastfuncstuff.processing.penalty import (
        compute_hexahedron_energy,
        hexahedron_penalty_energy,
        penalty_energy,
    )

    g = torch.Generator().manual_seed(0)
    f = [torch.randn(shape, generator=g) * scale for _ in range(3)]
    new = hexahedron_penalty_energy(*f)
    torch_route()
    old = hexahedron_penalty_energy(*f)
    ref = penalty_energy(*compute_hexahedron_energy(*(t.double() for t in f)))
    assert new.shape == old.shape == shape
    torch.testing.assert_close(new, old, rtol=2e-5, atol=1e-6)
    # What the optimiser consumes is the sum; both routes hold it to float32 rounding.
    total = ref.sum()
    assert abs(new.double().sum() - total) / total < 2e-6
    assert abs(old.double().sum() - total) / total < 2e-6


@pytest.mark.parametrize(
    "shape,scale", [((1, 8, 9, 7), 0.7), ((3, 6, 7, 5), 1.1), ((8, 5, 5, 6), 0.9)]
)
def test_fused_hexahedron_penalty_value_and_grad_matches_autograd(shape, scale, torch_route):
    """Covers both the slice-parallel (B < 4) and batch-parallel (B >= 4) kernels."""
    from fastfuncstuff.processing.penalty import penalty_value_and_grad

    g = torch.Generator().manual_seed(7)
    f = [torch.randn(shape, generator=g) * scale for _ in range(3)]
    ext = torch.rand(shape[0], generator=g) * 2.0

    val_new, grad_new = penalty_value_and_grad(*f, pen_fac=0.05, external_sums=ext)
    torch_route()
    val_old, grad_old = penalty_value_and_grad(*f, pen_fac=0.05, external_sums=ext)

    torch.testing.assert_close(val_new, val_old, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grad_new, grad_old, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "base_clip,source_clip",
    [
        (None, None),
        ((50.0, 350.0), (20.0, 300.0)),
        ((50.0, 350.0, 100.0, 300.0), (20.0, 300.0, 60.0, 260.0)),
    ],
)
@pytest.mark.parametrize("fisher_z", [False, True])
def test_fused_incor_eval_and_grad_match_torch(base_clip, source_clip, fisher_z, torch_route):
    from fastfuncstuff.processing.cost import BatchedIncrementalCorrelation

    g = torch.Generator().manual_seed(11)
    nz, ny, nx = 16, 16, 16
    base = torch.randn(nz, ny, nx, generator=g) * 100 + 200
    src = base * 0.8 + torch.randn(nz, ny, nx, generator=g) * 40
    wt = (torch.rand(nz, ny, nx, generator=g) > 0.25).float() * torch.rand(nz, ny, nx, generator=g)
    slices = [(1, 8, 1, 8, 1, 8), (6, 13, 1, 8, 1, 8), (1, 8, 6, 13, 6, 13)]
    bp = torch.stack(
        [
            base[k0 : k1 + 1, j0 : j1 + 1, i0 : i1 + 1].reshape(-1)
            for i0, i1, j0, j1, k0, k1 in slices
        ]
    )
    sp = torch.stack(
        [
            src[k0 : k1 + 1, j0 : j1 + 1, i0 : i1 + 1].reshape(-1)
            for i0, i1, j0, j1, k0, k1 in slices
        ]
    )
    wp = torch.stack(
        [wt[k0 : k1 + 1, j0 : j1 + 1, i0 : i1 + 1].reshape(-1) for i0, i1, j0, j1, k0, k1 in slices]
    )

    ic = BatchedIncrementalCorrelation("pearclp", base_clip, source_clip, fisher_z=fisher_z)
    ic.precompute_fixed_parts(base, src, wt, slices, bp, wp, source_patches=sp)
    with torch.no_grad():
        r_eval = ic.evaluate(bp, sp, wp)
    r_vg, g_vg = ic.evaluate_with_grad(bp, sp, wp)

    torch_route()
    with torch.no_grad():
        r_old = ic.evaluate(bp, sp, wp)
    r_old_vg, g_old_vg = ic.evaluate_with_grad(bp, sp, wp)

    torch.testing.assert_close(r_eval, r_old, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(r_vg, r_old_vg, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_vg, g_old_vg, rtol=1e-5, atol=1e-6)


def test_scatter_last_wins_cpu_is_bit_identical_to_dedup():
    from fastfuncstuff.processing.numba_kernels import scatter_last_wins_cpu
    from fastfuncstuff.processing.warp import _dedup_last_wins

    g = torch.Generator().manual_seed(13)
    shape = (6, 7, 8)
    n_vox = 6 * 7 * 8
    idx = torch.randint(0, n_vox, (5, 90), generator=g)
    vals = tuple(torch.randn(5, 90, generator=g) for _ in range(4))

    ref_fields = tuple(torch.zeros(shape) for _ in range(4))
    dst, src = _dedup_last_wins(idx.reshape(-1))
    for f, v in zip(ref_fields, vals, strict=True):
        f.reshape(-1)[dst] = v.reshape(-1)[src]

    new_fields = tuple(torch.zeros(shape) for _ in range(4))
    scatter_last_wins_cpu(new_fields, idx, vals)
    for a, b in zip(new_fields, ref_fields, strict=True):
        assert torch.equal(a, b)

    # Non-contiguous target must fail loudly instead of silently mutating a copy.
    bad = tuple(torch.zeros(shape).transpose(0, 2) for _ in range(4))
    with pytest.raises(RuntimeError):
        scatter_last_wins_cpu(bad, idx, vals)


def test_fused_hexahedron_penalty_edge_cases(torch_route):
    """Negative external sums (float32-minus-float64 SAT cancellation), tiny hsum,
    scalar external_sums, nz==1, and all-deadband must never leak unscaled grads or NaNs."""
    from fastfuncstuff.processing.penalty import penalty_value_and_grad

    g = torch.Generator().manual_seed(19)
    # 1) ext + total <= 0 and tiny positive ext + total (both slice-parallel and batch-parallel)
    for b in (2, 4):
        f = [torch.randn((b, 4, 5, 5), generator=g) * 1.2 for _ in range(3)]
        val0, _ = penalty_value_and_grad(*f, pen_fac=0.05, external_sums=torch.zeros(b))
        # Exact total energy per patch is (val0 / 0.05) ** 4
        totals = (val0.double() / 0.05) ** 4
        assert (totals > 0).all()
        ext = torch.empty(b, dtype=torch.float64)
        ext[0] = -totals[0] * 1.1 - 1.0  # hsum < 0 -> value and grad must be 0
        ext[1] = -totals[1] + 1e-55  # tiny positive hsum -> must not overflow to inf/NaN
        for i in range(2, b):
            ext[i] = 0.5
        val, grad = penalty_value_and_grad(*f, pen_fac=0.05, external_sums=ext)
        assert torch.isfinite(val).all() and torch.isfinite(grad).all()
        assert float(val[0]) == 0.0
        assert float(grad[:, 0].abs().max()) == 0.0

    # 2) Scalar external_sums, nz == 1, and all-deadband match autograd
    for shape, scale in [((2, 1, 5, 5), 1.0), ((2, 4, 4, 4), 0.0)]:
        f = [torch.randn(shape, generator=g) * scale for _ in range(3)]
        ext = torch.tensor(0.25)
        val_new, grad_new = penalty_value_and_grad(*f, pen_fac=0.05, external_sums=ext)
        torch_route()
        val_old, grad_old = penalty_value_and_grad(*f, pen_fac=0.05, external_sums=ext)
        torch.testing.assert_close(val_new, val_old, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(grad_new, grad_old, rtol=1e-4, atol=1e-5)


def test_numba_section_leaves_torch_thread_count_alone():
    """Under numba's OpenMP layer (no TBB) restoring numba's pool size set OpenMP's
    thread count for torch too: a -device cpu,4 run went to every CPU on a 239-CPU pod.
    The helper must hand torch back exactly what it had."""
    import torch

    from fastfuncstuff.processing.numba_kernels import numba_threads

    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with numba_threads():
            pass
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_segment_vel2mom_and_cg_match_torch():
    """Fused CPU vel2mom stencil and in-place PCG match the PyTorch tap reference."""
    from fastfuncstuff.processing.numba_kernels import (
        segment_cg_solve_cpu,
        warp_prior_grad_cpu,
    )
    from fastfuncstuff.processing.segment import (
        _cg_solve,
        _dct_precond,
        _warp_prior_grad_taps,
        spm_vel2mom_weights,
    )

    g = torch.Generator().manual_seed(42)
    reg = (0.001, 0.01, 0.1, 0.01, 0.04)
    vox = (3.0, 2.5, 3.5)
    for shape in [(1, 1, 1), (2, 2, 2), (6, 8, 7)]:
        f = torch.randn(*shape, 3, dtype=torch.float64, generator=g)
        w = spm_vel2mom_weights(reg, vox, (shape[2], shape[1], shape[0]))
        ref = _warp_prior_grad_taps(f, reg, vox)
        got = warp_prior_grad_cpu(f, w)
        torch.testing.assert_close(got, ref, rtol=1e-13, atol=1e-13)

    # Full PCG solve including PE-axis projection and non-unit sk.
    shape = (6, 7, 8)
    sk = (3, 2, 3)
    sk_t = torch.tensor(sk, dtype=torch.float64)
    beta = torch.randn(*shape, 3, dtype=torch.float64, generator=g)
    g_data = torch.randn(*shape, 3, dtype=torch.float64, generator=g)
    w = spm_vel2mom_weights(reg, vox, (shape[2], shape[1], shape[0]))
    shift = g_data.pow(2).mean(dim=(0, 1, 2)).clamp_min(1e-6)
    pre = _dct_precond(
        reg,
        vox,
        shape,
        shift,
        sym_scale=1.0 / (sk_t * sk_t),
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    for pe_axis in (None, 1):
        b_in = beta.clone()
        gd_in = g_data.clone()
        if pe_axis is not None:
            for c in range(3):
                if c != pe_axis:
                    b_in[..., c] = 0.0
                    gd_in[..., c] = 0.0

        def apply_ref(pv, _gd=gd_in, _pe=pe_axis):
            ap = (
                _gd * (_gd * pv).sum(dim=-1, keepdim=True)
                + _warp_prior_grad_taps(pv / sk_t, reg, vox) / sk_t
            )
            if _pe is not None:
                for c in range(3):
                    if c != _pe:
                        ap[..., c] = 0.0
            return ap

        def pre_fn(r, _pe=pe_axis):
            z = pre(r)
            if _pe is not None:
                for c in range(3):
                    if c != _pe:
                        z[..., c] = 0.0
            return z

        ref_x = _cg_solve(b_in, apply_ref, 8, pre_fn)
        got_x = segment_cg_solve_cpu(b_in, gd_in, w, sk, pe_axis, 8, pre_fn)
        torch.testing.assert_close(got_x, ref_x, rtol=1e-10, atol=1e-10)


def test_segment_bspline2_grad_and_gmm_1ch_match_torch():
    """Fused CPU B-spline2 coordinate grads and 1-ch GMM E-step match eager PyTorch."""
    from fastfuncstuff.processing.numba_kernels import gmm_responsibilities_1ch_cpu
    from fastfuncstuff.processing.segment import (
        bspline2_interpolate_multi,
        gaussian_log_density,
    )

    g = torch.Generator().manual_seed(7)
    vol = torch.randn(6, 9, 10, 11, dtype=torch.float64, generator=g)
    x = torch.rand(400, dtype=torch.float64, generator=g) * 12.0 - 1.0
    y = torch.rand(400, dtype=torch.float64, generator=g) * 11.0 - 1.0
    z = torch.rand(400, dtype=torch.float64, generator=g) * 10.0 - 1.0
    w = torch.randn(400, 6, dtype=torch.float64, generator=g)

    vol_r = vol.clone().requires_grad_(True)
    x1, y1, z1 = (t.clone().requires_grad_(True) for t in (x, y, z))
    out_ref = bspline2_interpolate_multi(vol_r, x1, y1, z1)
    (out_ref * w).sum().backward()

    x2, y2, z2 = (t.clone().requires_grad_(True) for t in (x, y, z))
    out_got = bspline2_interpolate_multi(vol, x2, y2, z2)
    (out_got * w).sum().backward()

    torch.testing.assert_close(out_got, out_ref, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(x2.grad, x1.grad, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(y2.grad, y1.grad, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(z2.grad, z1.grad, rtol=1e-13, atol=1e-13)

    # 1-channel GMM E-step
    corrected = torch.randn(500, 1, dtype=torch.float32, generator=g) * 20.0 + 100.0
    prior = torch.softmax(torch.randn(500, 6, dtype=torch.float32, generator=g), dim=1)
    means = torch.linspace(40.0, 160.0, 12, dtype=torch.float64)[None, :]
    covs = torch.full((1, 1, 12), 25.0, dtype=torch.float64)
    mix = torch.full((12,), 0.5, dtype=torch.float64)
    tissue_of = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=torch.long)

    log_gauss = gaussian_log_density(corrected, means, covs, mix)
    log_dens = log_gauss + torch.log(prior[:, tissue_of].clamp_min(1e-40))
    ref_ll = torch.logsumexp(log_dens, dim=1)
    ref_resp = torch.exp(log_dens - ref_ll[:, None])
    got_resp, got_ll = gmm_responsibilities_1ch_cpu(corrected, prior, means, covs, mix, tissue_of)
    torch.testing.assert_close(got_resp, ref_resp, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got_ll, ref_ll, rtol=1e-5, atol=1e-5)


def test_formwarp_and_optiwarp_kernels_match_torch():
    """Fused CPU/separable formwarp & optiwarp kernels match PyTorch references."""
    import torch.nn.functional as F

    from fastfuncstuff.processing.cost import _conv1d_along_axis, _make_kernel_1d
    from fastfuncstuff.processing.formwarp import (
        _LOCAL_CC_EPS,
        _box_sum_3d_separable,
        _central_diff_zero_edge,
    )
    from fastfuncstuff.processing.numba_kernels import (
        box_sum_3d_cpu,
        invert_field_itk_cpu,
        local_cc_update_cpu,
    )

    g = torch.Generator().manual_seed(13)
    # 1) 3-D box sum: both normal (dim >= 2r+1) and narrow (dim < 2r+1) shapes.
    for shape, r in [((11, 13, 12), 2), ((5, 11, 4), 4)]:
        x = torch.randn(3, *shape, dtype=torch.float32, generator=g)
        k = 2 * r + 1
        ref = F.avg_pool3d(
            F.pad(x[None], (r, r, r, r, r, r)),
            kernel_size=k,
            stride=1,
        )[0] * float(k**3)
        got_sep = _box_sum_3d_separable(x[None], r)[0]
        got_cpu = box_sum_3d_cpu(x, r)
        torch.testing.assert_close(got_sep, ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_cpu, ref, rtol=1e-4, atol=1e-4)

    # 2) local_cc_update_cpu vs tensor reference
    f = torch.rand(12, 14, 13, dtype=torch.float32, generator=g) * 100.0
    m = f * 0.8 + torch.randn(12, 14, 13, dtype=torch.float32, generator=g) * 5.0
    w = (torch.rand(12, 14, 13, dtype=torch.float32, generator=g) > 0.2).float()
    r = 2
    wf, wm = w * f, w * m
    sums = _box_sum_3d_separable(torch.stack((w, wf, wm, wf * f, wm * m, wf * m))[None], r)[0]
    n, sf, sm, sff, smm, sfm = sums.unbind(0)
    n_safe = n.clamp(min=1e-6)
    mf, mm = sf / n_safe, sm / n_safe
    vff, vmm, vfm = sff - sf * mf, smm - sm * mm, sfm - sf * mm
    scale = torch.maximum(f.abs().max(), m.abs().max()).clamp(min=1e-6)
    thr = _LOCAL_CC_EPS * scale * scale
    ok = (vff > thr) & (vmm > thr) & (w > 0)
    raw_prod = vff * vmm
    prod = raw_prod.clamp(min=torch.finfo(f.dtype).tiny)
    r2 = torch.where(raw_prod.abs() > thr * scale * scale, vfm * vfm / prod, torch.ones_like(prod))
    common = 2.0 * vfm / prod
    fa, ma = f - mf, m - mm
    zero = torch.zeros_like(f)
    cm = torch.where(ok, common * (fa - vfm / vmm.clamp(min=thr) * ma), zero)
    cf = torch.where(ok, common * (ma - vfm / vff.clamp(min=thr) * fa), zero)
    gfx, gfy, gfz = _central_diff_zero_edge(f)
    gmx, gmy, gmz = _central_diff_zero_edge(m)
    valid = (w > 0) & (n > 0)
    ref_cost = -(r2 * valid).sum() / valid.sum().clamp(min=1)
    got_cost, got_uf, got_um = local_cc_update_cpu(f, m, w, r, _LOCAL_CC_EPS, n)
    torch.testing.assert_close(got_cost, ref_cost, rtol=1e-4, atol=1e-4)
    for a, b in zip(got_uf, (cf * gfx, cf * gfy, cf * gfz), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3)
    for a, b in zip(got_um, (cm * gmx, cm * gmy, cm * gmz), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3)

    # 3) invert_field_itk_cpu vs grid_sample fixed-point reference
    nz, ny, nx = 10, 11, 12
    dx = torch.randn(nz, ny, nx, generator=g) * 0.25
    dy = torch.randn(nz, ny, nx, generator=g) * 0.25
    dz = torch.randn(nz, ny, nx, generator=g) * 0.25
    ix0, iy0, iz0 = -dx.clone(), -dy.clone(), -dz.clone()
    got_inv = invert_field_itk_cpu((dx, dy, dz), (ix0, iy0, iz0), 12, 1e-3, 1e-3)
    # Reference using ATen grid_sample with zero padding
    kk, jj, ii = torch.meshgrid(
        torch.arange(nz, dtype=torch.float32),
        torch.arange(ny, dtype=torch.float32),
        torch.arange(nx, dtype=torch.float32),
        indexing="ij",
    )
    rx, ry, rz = ix0.clone(), iy0.clone(), iz0.clone()
    d_stack = torch.stack((dx, dy, dz), dim=0)[None]
    for it in range(12):
        gx = 2.0 * (ii + rx) / (nx - 1) - 1.0
        gy = 2.0 * (jj + ry) / (ny - 1) - 1.0
        gz = 2.0 * (kk + rz) / (nz - 1) - 1.0
        grid = torch.stack((gx, gy, gz), dim=-1)[None]
        s = F.grid_sample(d_stack, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[
            0
        ]
        ex, ey, ez = rx + s[0], ry + s[1], rz + s[2]
        norms = torch.sqrt(ex * ex + ey * ey + ez * ez)
        mx, mn = float(norms.max()), float(norms.mean())
        eps = 0.75 if it == 0 else 0.5
        factor = torch.where(
            norms > eps * mx, eps * mx / norms.clamp(min=1e-30), torch.ones_like(norms)
        )
        scale = eps * factor
        rx, ry, rz = rx - scale * ex, ry - scale * ey, rz - scale * ez
        for c in (rx, ry, rz):
            c[0] = 0.0
            c[-1] = 0.0
            c[:, 0] = 0.0
            c[:, -1] = 0.0
            c[..., 0] = 0.0
            c[..., -1] = 0.0
        if mx <= 1e-3 or mn <= 1e-3:
            break
    for a, b in zip(got_inv, (rx, ry, rz), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    from fastfuncstuff.processing.hs_cpu import flow_hs_cpu

    # 4) flow_hs_cpu vs packed tensor Horn-Schunck
    warped = torch.randn(10, 11, 12, generator=g)
    fixed = torch.randn(10, 11, 12, generator=g)
    gx, gy, gz = (torch.randn(10, 11, 12, generator=g) for _ in range(3))
    k1d = _make_kernel_1d("gauss", 1.0, warped.device).to(dtype=warped.dtype)
    got_hs = flow_hs_cpu(warped, fixed, gx, gy, gz, 1.5, 6, k1d)
    diff = warped - fixed
    inv_d = 1.0 / (1.5 * 1.5 + gx * gx + gy * gy + gz * gz).clamp(min=1e-6)
    d3 = torch.zeros((1, 3, *warped.shape), dtype=warped.dtype)
    g3 = torch.stack((gx, gy, gz), dim=0)[None]
    for _ in range(6):
        a3 = d3
        for axis in (2, 3, 4):
            a3 = _conv1d_along_axis(a3, k1d, axis, 3)
        resid = ((g3 * a3).sum(dim=1, keepdim=True) + diff[None, None]) * inv_d[None, None]
        d3 = a3 - g3 * resid
    for a, b in zip(got_hs, (d3[0, 0], d3[0, 1], d3[0, 2]), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
