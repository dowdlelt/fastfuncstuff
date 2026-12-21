"""CPU-only unit tests for fastfuncstuff.waves (eigenmodes, Helmholtz-Hodge, neural field PDE)."""

from __future__ import annotations

import numpy as np
import torch

from fastfuncstuff.surface.icosphere import icosphere
from fastfuncstuff.waves.eigenmodes import (
    build_cotangent_laplacian,
    compute_dispersion_relation,
    compute_geometric_eigenmodes,
    compute_mode_r2_curve,
    project_eigenmodes,
    reconstruct_from_eigenmodes,
)
from fastfuncstuff.waves.helmholtz import (
    analyze_wave_flow,
    compute_phase_velocity,
    detect_critical_points,
    face_cogradient,
    face_gradient,
    helmholtz_hodge_decompose,
)
from fastfuncstuff.waves.neural_field import fit_neural_field, simulate_neural_field
from fastfuncstuff.waves.plots import (
    plot_eigenmode_dispersion,
    plot_neural_field_fit,
    plot_wave_helmholtz_summary,
)

CPU = torch.device("cpu")


def test_spherical_laplace_beltrami_eigenvalues():
    """Discrete cotangent eigenvalues on a unit sphere match analytical l(l+1)."""
    ico = icosphere(3)  # 642 vertices
    verts, faces = ico.vertices, ico.top_faces
    lap = build_cotangent_laplacian(verts, faces, mass_type="voronoi")

    basis = compute_geometric_eigenmodes(
        verts, faces, n_modes=16, laplacian=lap, device=CPU, method="arpack"
    )
    expected = np.array(
        [0.0] + [2.0] * 3 + [6.0] * 5 + [12.0] * 7,
        dtype=np.float64,
    )
    assert basis.eigenvalues[0] < 1e-8
    # Discrete ico3 (642 vertices) FEM eigenvalues sit ~3-6% below continuous l(l+1).
    np.testing.assert_allclose(basis.eigenvalues[1:9], expected[1:9], rtol=0.05)
    np.testing.assert_allclose(basis.eigenvalues[9:], expected[9:], rtol=0.07)

    # Exact M-orthonormality: Phi^T M Phi = I
    gram = basis.eigenvectors.T @ (basis.mass[:, None] * basis.eigenvectors)
    np.testing.assert_allclose(gram, np.eye(16), atol=1e-6)


def test_dense_eigensolver_matches_arpack_and_reconstructs():
    """Dense plinalg.eigh path matches ARPACK and recovers mode-limited signals."""
    ico = icosphere(2)  # 162 vertices
    verts, faces = ico.vertices, ico.top_faces
    lap = build_cotangent_laplacian(verts, faces)

    b_dense = compute_geometric_eigenmodes(
        verts, faces, n_modes=12, laplacian=lap, device=CPU, method="dense"
    )
    b_arpack = compute_geometric_eigenmodes(
        verts, faces, n_modes=12, laplacian=lap, device=CPU, method="arpack"
    )
    np.testing.assert_allclose(b_dense.eigenvalues, b_arpack.eigenvalues, atol=1e-5, rtol=1e-5)

    # Exact projection & reconstruction of a signal living in the first 6 modes.
    rng = np.random.default_rng(42)
    true_coeffs = rng.standard_normal((6, 32)).astype(np.float32)
    ts = (b_dense.eigenvectors[:, :6] @ true_coeffs).astype(np.float32)

    proj = project_eigenmodes(ts, b_dense, device=CPU)
    np.testing.assert_allclose(proj[:6], true_coeffs, atol=1e-4)
    np.testing.assert_allclose(proj[6:], 0.0, atol=1e-4)

    recon = reconstruct_from_eigenmodes(proj, b_dense, n_modes=6, device=CPU)
    np.testing.assert_allclose(recon, ts, atol=1e-4)

    counts, r2 = compute_mode_r2_curve(ts, b_dense, device=CPU)
    assert np.all(np.diff(r2) >= -1e-6)
    assert r2[5] > 0.999
    assert counts[0] == 1 and counts[-1] == 12


def test_dispersion_relation_recovers_wave_speed():
    """2D dispersion P(k, omega) peaks along omega = c * k for a linear wave."""
    ico = icosphere(2)
    verts, faces = ico.vertices, ico.top_faces
    basis = compute_geometric_eigenmodes(verts, faces, n_modes=16, device=CPU, method="dense")

    c_true = 2.0
    dt = 0.05
    t = np.arange(128, dtype=np.float64) * dt
    # Construct multimodal signal where mode m oscillates at omega_m = c_true * k_m.
    ts = np.zeros((verts.shape[0], t.size), dtype=np.float64)
    for m in range(1, 12):
        omega_m = c_true * basis.wavenumbers[m]
        ts += basis.eigenvectors[:, m : m + 1] * np.cos(omega_m * t[None, :] + 0.3 * m)

    disp = compute_dispersion_relation(ts.astype(np.float32), basis, tr=dt, device=CPU)
    assert disp.power_kw.shape == (16, t.size // 2 + 1)
    assert abs(disp.estimated_wave_speed - c_true) / c_true < 0.12


def test_helmholtz_hodge_pure_gradient_and_rotational_fields():
    """HHD separates pure gradient (curl-free) and pure rotational (div-free) fields."""
    ico = icosphere(2)
    verts, faces = ico.vertices, ico.top_faces
    lap = build_cotangent_laplacian(verts, faces)

    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    f_scalar = z + 0.5 * x * y
    g_scalar = x - 0.4 * y * z

    v_grad = face_gradient(f_scalar, verts, faces)
    res_grad = helmholtz_hodge_decompose(v_grad, verts, faces, laplacian=lap)
    np.testing.assert_allclose(res_grad.curl_free, v_grad, atol=1e-5, rtol=1e-4)
    assert res_grad.energy_div_free[0] / res_grad.energy_total[0] < 1e-6
    assert res_grad.energy_harmonic[0] / res_grad.energy_total[0] < 1e-6

    v_rot = face_cogradient(g_scalar, verts, faces)
    res_rot = helmholtz_hodge_decompose(v_rot, verts, faces, laplacian=lap)
    np.testing.assert_allclose(res_rot.div_free, v_rot, atol=1e-5, rtol=1e-4)
    assert res_rot.energy_curl_free[0] / res_rot.energy_total[0] < 1e-6
    assert res_rot.energy_harmonic[0] / res_rot.energy_total[0] < 1e-6

    # Mixed field: orthogonal energy additivity
    v_mix = v_grad + v_rot
    res_mix = helmholtz_hodge_decompose(v_mix, verts, faces, laplacian=lap)
    np.testing.assert_allclose(res_mix.curl_free, v_grad, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(res_mix.div_free, v_rot, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(
        res_mix.energy_curl_free + res_mix.energy_div_free,
        res_mix.energy_total,
        rtol=1e-4,
    )


def test_spiral_phase_singularity_detection():
    """Azimuthal phase atan2(y, x) produces a +1/-1 vortex pair at the poles."""
    ico = icosphere(2)
    verts, faces = ico.vertices, ico.top_faces
    # Avoid exact pole vertices landing on atan2(0, 0) by nudging the axis slightly.
    theta = np.arctan2(verts[:, 1] + 1e-4, verts[:, 0] - 2e-4)
    phase = np.stack([theta, theta + 0.1], axis=1)

    _vel, _grad, winding = compute_phase_velocity(phase, verts, faces, tr=0.1)
    div_dummy = np.zeros_like(phase)
    vortices, counts, _srcs, _snks = detect_critical_points(winding, div_dummy, verts, faces)

    # Frame 0: Poincaré-Hopf requires one +1 and one -1 vortex at opposite poles.
    assert counts[0] == 2
    frame0 = [ev for ev in vortices if ev.time_index == 0]
    chiralities = sorted(ev.chirality for ev in frame0)
    assert chiralities == [-1, 1]
    for ev in frame0:
        assert abs(ev.position[2]) > 0.7  # located near north/south poles


def test_neural_field_pde_recovers_wave_speed_and_damping():
    """fit_neural_field recovers known c and gamma from a synthetic damped wave."""
    ico = icosphere(2)  # 162 vertices
    verts, faces = ico.vertices, ico.top_faces
    lap = build_cotangent_laplacian(verts, faces)

    c_true = 1.4
    gamma_true = 0.25
    dt = 0.05
    z = verts[:, 2]
    x = verts[:, 0]
    u0 = np.exp(-((z - 0.3) ** 2) / 0.25) + 0.5 * x * z
    v0 = 0.5 * np.sin(2.0 * z)

    ts = simulate_neural_field(
        verts,
        faces,
        u0=u0,
        v0=v0,
        dt=dt,
        n_steps=36,
        wave_speed=c_true,
        damping=gamma_true,
        omega0=0.0,
        laplacian=lap,
        device=CPU,
    )

    res = fit_neural_field(
        ts,
        verts,
        faces,
        dt=dt,
        laplacian=lap,
        n_iters=50,
        lr=0.05,
        rollout_steps=6,
        smooth_reg=1e-2,
        fit_omega0=False,
        device=CPU,
    )
    assert res.r2 > 0.98
    assert abs(float(np.median(res.wave_speed)) - c_true) / c_true < 0.06
    assert abs(float(np.median(res.damping)) - gamma_true) / gamma_true < 0.12
    assert res.loss_history[-1] <= res.loss_history[0] + 1e-6


def test_plots_and_cli_demo_render_outputs(tmp_path):
    """All three publication figures and ffs_z_waves -demo produce non-empty outputs."""
    from fastfuncstuff.cli.waves import main as waves_main

    prefix = tmp_path / "wave_demo"
    rc = waves_main(
        [
            "-demo",
            "-demo_level",
            "2",
            "-n_modes",
            "12",
            "-n_iters",
            "15",
            "-prefix",
            str(prefix),
            "-device",
            "cpu",
        ]
    )
    assert rc == 0

    for suffix in (
        "_eigenmodes.npz",
        "_helmholtz.npz",
        "_neural_field.npz",
        "_wave_params.shape.gii",
        "_dispersion.png",
        "_helmholtz.png",
        "_neural_field.png",
    ):
        p = tmp_path / f"wave_demo{suffix}"
        assert p.is_file(), f"missing output {p}"
        assert p.stat().st_size > 500, f"output too small: {p}"

    # Also exercise direct plot API with explicit out_path=None (returns Figure).
    ico = icosphere(2)
    verts, faces = ico.vertices, ico.top_faces
    lap = build_cotangent_laplacian(verts, faces)
    basis = compute_geometric_eigenmodes(verts, faces, n_modes=10, laplacian=lap, device=CPU)
    ts = simulate_neural_field(
        verts,
        faces,
        verts[:, 2],
        None,
        dt=0.05,
        n_steps=24,
        wave_speed=1.2,
        damping=0.1,
        laplacian=lap,
        device=CPU,
    )
    disp = compute_dispersion_relation(ts, basis, tr=0.05, device=CPU)
    counts, r2 = compute_mode_r2_curve(ts, basis, device=CPU)
    hhd, phase, _ = analyze_wave_flow(ts, verts, faces, tr=0.05, laplacian=lap, device=CPU)
    nf = fit_neural_field(ts, verts, faces, dt=0.05, laplacian=lap, n_iters=10, device=CPU)

    assert hhd.kuramoto_r is not None and np.all(
        (hhd.kuramoto_r >= 0.0) & (hhd.kuramoto_r <= 1.0 + 1e-6)
    )
    assert hhd.pgd is not None and np.all((hhd.pgd >= 0.0) & (hhd.pgd <= 1.0 + 1e-6))

    fig1 = plot_eigenmode_dispersion(basis, disp, counts, r2)
    fig2 = plot_wave_helmholtz_summary(
        verts, faces, hhd, phase, tr=0.05, eigenmode1=basis.eigenvectors[:, 1]
    )
    fig3 = plot_neural_field_fit(verts, ts, nf, tr=0.05)
    assert len(fig1.axes) >= 3
    assert len(fig2.axes) >= 4
    assert len(fig3.axes) >= 4


def test_preprocess_surface_timeseries_detrend_bandpass_and_mask():
    """Detrending + zero-phase FFT bandpass suppresses drift/out-of-band and zeroes masked vertices."""
    from fastfuncstuff.waves.preprocess import preprocess_surface_timeseries

    tr = 0.8
    n_time = 128
    t = np.arange(n_time, dtype=np.float64) * tr
    u = np.linspace(-1.0, 1.0, n_time)

    # Vertex 0: quadratic drift + 0.06 Hz in-band wave + 0.45 Hz out-of-band noise
    # Vertex 1: pure constant (zero variance)
    # Vertex 2: medial wall (masked out)
    in_band = np.sin(2.0 * np.pi * 0.06 * t)
    out_band = 2.0 * np.sin(2.0 * np.pi * 0.45 * t)
    drift = 50.0 + 4.0 * u + 3.0 * (u**2)

    raw = np.vstack([drift + in_band + out_band, np.full(n_time, 100.0), 10.0 + in_band]).astype(
        np.float32
    )
    cortex_mask = np.array([True, True, False], dtype=bool)

    clean = preprocess_surface_timeseries(
        raw, tr=tr, detrend_order=2, fmin=0.02, fmax=0.15, cortex_mask=cortex_mask, device=CPU
    )
    assert clean.shape == raw.shape
    assert np.all(np.isfinite(clean))
    # Constant and medial-wall vertices are exact zeros.
    np.testing.assert_array_equal(clean[1], 0.0)
    np.testing.assert_array_equal(clean[2], 0.0)
    # Vertex 0 recovers the 0.06 Hz in-band sinusoid accurately and removes drift & 0.45 Hz.
    corr = float(np.corrcoef(clean[0], in_band)[0, 1])
    assert corr > 0.98
    assert abs(float(np.mean(clean[0]))) < 1e-4


def test_cli_volume_to_ribbon_auto_tr_and_bandpass(tmp_path):
    """4D NIfTI + white/pial meshes runs end-to-end with auto-TR, ribbon averaging, and bandpass."""
    import nibabel as nib

    from fastfuncstuff.cli.waves import main as waves_main
    from fastfuncstuff.io.gifti import load_gifti_data, save_gifti_surface

    ico = icosphere(2)  # 162 vertices
    unit_verts, faces = ico.vertices, ico.top_faces
    center = np.array([12.0, 12.0, 12.0], dtype=np.float64)
    white_verts = center + 6.0 * unit_verts
    pial_verts = center + 9.0 * unit_verts

    white_path = tmp_path / "lh.white.surf.gii"
    pial_path = tmp_path / "lh.pial.surf.gii"
    save_gifti_surface(white_path, white_verts, faces)
    save_gifti_surface(pial_path, pial_verts, faces)

    # Synthetic 4D NIfTI with an embedded traveling wave + slow drift and TR = 0.8 s in header.
    tr_true = 0.8
    n_time = 32
    nx = ny = nz = 25
    grid_z = np.arange(nz, dtype=np.float32) - 12.0
    t = np.arange(n_time, dtype=np.float32) * tr_true
    wave_zt = (
        np.cos(2.0 * np.pi * 0.08 * t[None, :] - 0.25 * grid_z[:, None]) + 0.1 * t[None, :] + 100.0
    )
    vol = np.broadcast_to(wave_zt[None, None, :, :], (nx, ny, nz, n_time)).astype(np.float32).copy()

    img = nib.Nifti1Image(vol, np.eye(4, dtype=np.float64))
    img.header.set_xyzt_units(xyz="mm", t="sec")
    img.header.set_zooms((1.0, 1.0, 1.0, tr_true))
    bold_path = tmp_path / "bold.nii.gz"
    nib.save(img, str(bold_path))

    prefix = tmp_path / "ribbon_waves"
    rc = waves_main(
        [
            "-input",
            str(bold_path),
            "-white_mesh",
            str(white_path),
            "-pial_mesh",
            str(pial_path),
            "-depth_range",
            "0.2",
            "0.8",
            "-depth_interp",
            "linear",
            "-detrend",
            "2",
            "-fmin",
            "0.02",
            "-fmax",
            "0.2",
            "-n_modes",
            "12",
            "-n_iters",
            "10",
            "-prefix",
            str(prefix),
            "-device",
            "cpu",
        ]
    )
    assert rc == 0

    for suffix in (
        "_eigenmodes.npz",
        "_helmholtz.npz",
        "_neural_field.npz",
        "_wave_params.shape.gii",
        "_dispersion.png",
        "_helmholtz.png",
        "_neural_field.png",
    ):
        p = tmp_path / f"ribbon_waves{suffix}"
        assert p.is_file(), f"missing output {p}"
        assert p.stat().st_size > 500, f"output too small: {p}"

    eig = np.load(tmp_path / "ribbon_waves_eigenmodes.npz")
    np.testing.assert_allclose(float(eig["tr"]), tr_true, rtol=1e-5)

    hhd = np.load(tmp_path / "ribbon_waves_helmholtz.npz")
    assert np.all(np.isfinite(hhd["kuramoto_r"]))

    gii_data, gii_meta = load_gifti_data(tmp_path / "ribbon_waves_wave_params.shape.gii")
    assert gii_data.shape == (unit_verts.shape[0], 4)
    assert np.all(np.isfinite(gii_data))
    np.testing.assert_allclose(float(gii_meta["TR_seconds"]), tr_true, rtol=1e-5)


def test_sparse_laplacian_op_accuracy_and_autograd():
    """CSR and edge-list Laplacian operators match scipy L @ u and pass autograd w.r.t. u, c, gamma, omega0."""
    from fastfuncstuff.waves.neural_field import _SparseLaplacianOp, _verlet_step

    ico = icosphere(2)  # 162 vertices
    lap = build_cotangent_laplacian(ico.vertices, ico.top_faces)

    rng = np.random.default_rng(7)
    u_np = rng.standard_normal((lap.n_vertices, 5)).astype(np.float32)
    ref_lu = lap.stiffness.dot(u_np.astype(np.float64)).astype(np.float32)

    op_csr = _SparseLaplacianOp(lap, device=CPU, dtype=torch.float32, force_edge_list=False)
    op_edge = _SparseLaplacianOp(lap, device=CPU, dtype=torch.float32, force_edge_list=True)
    assert op_csr.use_csr is True
    assert op_edge.use_csr is False

    # 1. Forward accuracy and exact gradient w.r.t. u for both CSR and edge-list backends.
    w_np = rng.standard_normal((lap.n_vertices, 5)).astype(np.float32)
    w_t = torch.from_numpy(w_np)
    # Since L is symmetric, d/du <w, L u> = L w.
    ref_grad_u = lap.stiffness.T.dot(w_np.astype(np.float64)).astype(np.float32)

    for op in (op_csr, op_edge):
        u_t = torch.from_numpy(u_np.copy()).requires_grad_(True)
        lu = op(u_t)
        np.testing.assert_allclose(lu.detach().numpy(), ref_lu, atol=1e-5, rtol=1e-5)
        loss = torch.sum(w_t * lu)
        (grad_u,) = torch.autograd.grad(loss, u_t)
        np.testing.assert_allclose(grad_u.numpy(), ref_grad_u, atol=1e-5, rtol=1e-5)

    # 2. Multi-step Verlet rollout autograd w.r.t. (c, gamma, omega0): CSR == edge-list and matches float64 gradcheck.
    u_prev = torch.from_numpy(rng.standard_normal((lap.n_vertices, 3)).astype(np.float32))
    u_curr = torch.from_numpy(rng.standard_normal((lap.n_vertices, 3)).astype(np.float32))
    target = torch.from_numpy(rng.standard_normal((lap.n_vertices, 3)).astype(np.float32))
    dt = 0.04

    grads_by_mode: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for op in (op_csr, op_edge):
        c = torch.full((lap.n_vertices, 1), 1.2, dtype=torch.float32, requires_grad=True)
        gamma = torch.full((lap.n_vertices, 1), 0.2, dtype=torch.float32, requires_grad=True)
        omega0 = torch.full((lap.n_vertices, 1), 0.5, dtype=torch.float32, requires_grad=True)

        up, uc = u_prev, u_curr
        for _ in range(3):
            un = _verlet_step(up, uc, op, op.inv_mass_col, c * c, gamma, omega0 * omega0, dt)
            up, uc = uc, un
        loss = torch.mean((uc - target) ** 2)
        g_c, g_g, g_w = torch.autograd.grad(loss, (c, gamma, omega0))
        assert torch.all(torch.isfinite(g_c)) and g_c.abs().sum() > 0
        assert torch.all(torch.isfinite(g_g)) and g_g.abs().sum() > 0
        assert torch.all(torch.isfinite(g_w)) and g_w.abs().sum() > 0
        grads_by_mode.append((g_c, g_g, g_w))

    for g_csr, g_edge in zip(grads_by_mode[0], grads_by_mode[1], strict=True):
        np.testing.assert_allclose(g_csr.numpy(), g_edge.numpy(), atol=1e-5, rtol=1e-5)

    # 3. Finite-difference verification in float64 on a compact scalar parameter perturbation.
    op_f64 = _SparseLaplacianOp(lap, device=CPU, dtype=torch.float64, force_edge_list=True)
    up64 = u_prev.double()
    uc64 = u_curr.double()
    tgt64 = target.double()

    def _rollout_loss(c_s: torch.Tensor, g_s: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        c_v = c_s.expand(lap.n_vertices, 1)
        g_v = g_s.expand(lap.n_vertices, 1)
        w_v = w_s.expand(lap.n_vertices, 1)
        up, uc = up64, uc64
        for _ in range(3):
            un = _verlet_step(up, uc, op_f64, op_f64.inv_mass_col, c_v * c_v, g_v, w_v * w_v, dt)
            up, uc = uc, un
        return torch.mean((uc - tgt64) ** 2)

    assert torch.autograd.gradcheck(
        _rollout_loss,
        (
            torch.tensor(1.2, dtype=torch.float64, requires_grad=True),
            torch.tensor(0.2, dtype=torch.float64, requires_grad=True),
            torch.tensor(0.5, dtype=torch.float64, requires_grad=True),
        ),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
