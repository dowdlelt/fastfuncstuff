"""CPU unit tests for fastfuncstuff.otalign (Sinkhorn, FUGW, SpectralOT, barycenter, plots)."""

from __future__ import annotations

import numpy as np
import torch

from fastfuncstuff.cli.otalign import main as otalign_cli_main
from fastfuncstuff.otalign import (
    align_spectral_embeddings,
    align_subjects,
    compute_laplace_beltrami_eigenmodes,
    cotangent_laplacian,
    evaluate_alignment_cv,
    fugw_align,
    fugw_barycenter,
    fugw_coarse_to_fine,
    plot_alpha_pareto,
    plot_otalign_summary,
    sinkhorn_log,
    spectral_distance_embedding,
    sweep_alpha_pareto,
)
from fastfuncstuff.otalign.sinkhorn import (
    SinkhornResult,
    _gw_gradient_dense,
    _gw_gradient_lowrank,
)

CPU = torch.device("cpu")


def _make_grid_mesh(nx: int = 8, ny: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Triangulated 2-D cortical patch embedded in R^3."""
    xs, ys = np.meshgrid(np.linspace(-1.0, 1.0, nx), np.linspace(-1.0, 1.0, ny))
    verts = np.stack([xs.ravel(), ys.ravel(), np.zeros(nx * ny)], axis=1).astype(np.float32)
    faces = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            v0 = r * nx + c
            v1 = v0 + 1
            v2 = v0 + nx
            v3 = v2 + 1
            faces.append([v0, v1, v3])
            faces.append([v0, v3, v2])
    return verts, np.asarray(faces, dtype=np.int64)


def _synthetic_warped_pair(
    nx: int = 8, ny: int = 8, n_time: int = 36, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate source & target functional fields with a known 30-deg rotation + shift."""
    rng = np.random.default_rng(seed)
    verts, faces = _make_grid_mesh(nx, ny)
    latent = rng.standard_normal((6, n_time)).astype(np.float32)

    def _eval(xy: np.ndarray) -> np.ndarray:
        u, v = xy[:, 0], xy[:, 1]
        basis = np.stack(
            [
                np.sin(np.pi * u),
                np.cos(np.pi * v),
                np.sin(np.pi * (u + v) * 0.75),
                np.cos(np.pi * (u - v) * 0.75),
                np.exp(-((u - 0.35) ** 2 + (v + 0.3) ** 2) / 0.22),
                np.exp(-((u + 0.35) ** 2 + (v - 0.3) ** 2) / 0.22),
            ],
            axis=1,
        )
        return (basis @ latent).astype(np.float32)

    theta = np.deg2rad(30.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy_warp = verts[:, :2] @ rot.T + np.array([[0.2, -0.15]])

    feat_s = _eval(verts[:, :2]) + 0.12 * rng.standard_normal((verts.shape[0], n_time)).astype(
        np.float32
    )
    feat_t = _eval(xy_warp) + 0.12 * rng.standard_normal((verts.shape[0], n_time)).astype(
        np.float32
    )
    return feat_s, feat_t, verts, faces


def test_sinkhorn_balanced_and_unbalanced():
    rng = np.random.default_rng(0)
    n, m = 40, 35
    cost = torch.as_tensor(rng.uniform(0.0, 2.0, size=(n, m)), dtype=torch.float64, device=CPU)
    a = torch.as_tensor(rng.uniform(0.5, 1.5, size=n), dtype=torch.float64, device=CPU)
    b = torch.as_tensor(rng.uniform(0.5, 1.5, size=m), dtype=torch.float64, device=CPU)
    a = a / a.sum()
    b = b / b.sum()

    # Balanced Sinkhorn (including chunked path) must satisfy marginals to < 1e-4.
    res = sinkhorn_log(
        cost, a, b, eps=0.05, rho=None, max_iter=1000, tol=1e-7, chunk_size=12, return_result=True
    )
    assert isinstance(res, SinkhornResult)
    assert res.converged
    assert float((res.plan.sum(dim=1) - a).abs().max().item()) < 1e-4
    assert float((res.plan.sum(dim=0) - b).abs().max().item()) < 1e-4

    # Unbalanced Sinkhorn smoothly relaxes marginal deviation as rho decreases.
    devs = []
    for rho in (50.0, 2.0, 0.2):
        p_u = sinkhorn_log(cost, a, b, eps=0.05, rho=rho, max_iter=500, tol=1e-7)
        assert isinstance(p_u, torch.Tensor)
        dev = float((p_u.sum(dim=1) - a).abs().sum().item())
        devs.append(dev)
    assert devs[0] < devs[1] < devs[2]


def test_lowrank_gw_gradient_matches_dense():
    rng = np.random.default_rng(1)
    n, m, k = 24, 20, 5
    phi_x = torch.as_tensor(rng.standard_normal((n, k)), dtype=torch.float64, device=CPU)
    phi_y = torch.as_tensor(rng.standard_normal((m, k)), dtype=torch.float64, device=CPU)
    plan = torch.as_tensor(rng.uniform(0.0, 1.0, size=(n, m)), dtype=torch.float64, device=CPU)
    plan = plan / plan.sum()

    dx = torch.cdist(phi_x, phi_x, p=2.0).pow(2)
    dy = torch.cdist(phi_y, phi_y, p=2.0).pow(2)
    g_dense, val_dense = _gw_gradient_dense(dx, dy, plan, dx * dx, dy * dy)

    norm_x = (phi_x * phi_x).sum(dim=1)
    norm_y = (phi_y * phi_y).sum(dim=1)
    g_lr, val_lr = _gw_gradient_lowrank(phi_x, phi_y, plan, norm_x, norm_y)

    torch.testing.assert_close(g_lr, g_dense, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(val_lr, val_dense, rtol=1e-5, atol=1e-6)


def test_spectral_eigenmodes_and_sign_flip_alignment():
    verts, faces = _make_grid_mesh(7, 7)
    lap, mass = cotangent_laplacian(verts, faces)
    assert lap.shape == (49, 49)
    assert np.all(mass > 0)

    evals, evecs = compute_laplace_beltrami_eigenmodes(verts, faces, n_modes=8, device=CPU)
    assert evals.shape == (8,)
    assert evecs.shape == (49, 8)
    assert np.all(np.diff(evals) >= -1e-6)

    phi_t = spectral_distance_embedding(evals, evecs)
    # Apply random sign flips to source modes; functional-guided alignment must undo them.
    signs = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
    phi_s = phi_t * signs[None, :]

    rng = np.random.default_rng(3)
    # Functional features spanned by the spectral basis.
    feat = (phi_t @ rng.standard_normal((8, 20))).astype(np.float32)
    phi_s_aligned, r_mat = align_spectral_embeddings(
        phi_s, phi_t, feat_s=feat, feat_t=feat, allow_rotation=False, device=CPU
    )
    assert np.allclose(np.diag(r_mat), signs, atol=1e-4)
    assert np.allclose(phi_s_aligned, phi_t, atol=1e-4)

    phi_s_rot, r_rot = align_spectral_embeddings(
        phi_s, phi_t, feat_s=feat, feat_t=feat, allow_rotation=True, device=CPU
    )
    assert np.allclose(r_rot @ r_rot.T, np.eye(8), atol=1e-4)
    assert np.allclose(phi_s_rot, phi_t, atol=1e-4)


def test_fugw_recovers_warp_and_beats_anatomical_cv():
    feat_s, feat_t, verts, faces = _synthetic_warped_pair(nx=7, ny=7, n_time=36, seed=11)

    cv = evaluate_alignment_cv(
        feat_s,
        feat_t,
        geom_s=verts,
        geom_t=verts,
        coords_s=verts,
        coords_t=verts,
        alpha=0.35,
        rho=1.0,
        eps=0.05,
        max_iter=25,
        device=CPU,
    )
    assert cv.mean_anatomical_isc is not None
    assert cv.retrieval_acc_anatomical is not None
    # FUGW must substantially beat unaligned anatomical correspondence on held-out timepoints.
    assert cv.mean_aligned_isc > cv.mean_anatomical_isc + 0.15
    assert cv.retrieval_acc_aligned > cv.retrieval_acc_anatomical
    assert cv.topological_preservation > 0.7

    # Also verify mesh-based spectral auto-embedding and coarse-to-fine paths.
    res_mesh = align_subjects(
        feat_s,
        feat_t,
        vertices_s=verts,
        faces_s=faces,
        vertices_t=verts,
        faces_t=faces,
        n_spectral_modes=8,
        alpha=0.35,
        rho=1.0,
        eps=0.05,
        max_iter=15,
        device=CPU,
    )
    assert res_mesh.plan.shape == (49, 49)
    assert res_mesh.displacement_source is not None

    c2f = fugw_coarse_to_fine(
        torch.as_tensor(feat_s, device=CPU),
        torch.as_tensor(feat_t, device=CPU),
        torch.as_tensor(verts, device=CPU),
        torch.as_tensor(verts, device=CPU),
        n_landmarks=16,
        alpha=0.35,
        rho=1.0,
        eps=0.05,
        max_iter=15,
        fine_polish_iter=3,
        device=CPU,
    )
    assert c2f.plan.shape == (49, 49)
    assert np.isfinite(c2f.loss_history[-1])


def test_unbalanced_fugw_detects_2x_expanded_functional_area():
    # Construct two 1-D cortical strips of 60 vertices with 3 distinct functional areas:
    # Area A (unique signature), Area B (background), Area C (background).
    # In source, Area A occupies 10 vertices; in target, Area A is 2x expanded (20 vertices).
    rng = np.random.default_rng(19)
    n = 60
    t = 24
    coords = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]

    sig_a = rng.standard_normal(t).astype(np.float32)
    sig_b = rng.standard_normal(t).astype(np.float32)
    sig_c = rng.standard_normal(t).astype(np.float32)
    # Make signatures nearly orthogonal.
    sig_b = sig_b - (np.dot(sig_b, sig_a) / np.dot(sig_a, sig_a)) * sig_a
    sig_c = (
        sig_c
        - (np.dot(sig_c, sig_a) / np.dot(sig_a, sig_a)) * sig_a
        - (np.dot(sig_c, sig_b) / np.dot(sig_b, sig_b)) * sig_b
    )

    feat_s = np.zeros((n, t), dtype=np.float32)
    feat_s[:10] = sig_a
    feat_s[10:35] = sig_b
    feat_s[35:] = sig_c

    feat_t = np.zeros((n, t), dtype=np.float32)
    feat_t[:20] = sig_a  # 2x larger functional area in target!
    feat_t[20:40] = sig_b
    feat_t[40:] = sig_c

    res = align_subjects(
        feat_s,
        feat_t,
        geom_s=coords,
        geom_t=coords,
        coords_s=coords,
        coords_t=coords,
        alpha=0.15,
        rho=0.25,
        eps=0.05,
        max_iter=20,
        device=CPU,
    )
    # Because 10 source vertices in Area A supply 20 target vertices in Area A,
    # source vertices inside Area A gain marginal mass (ratio > 1) relative to non-A areas.
    ratio_a = float(res.source_mass_ratio[:10].mean())
    ratio_rest = float(res.source_mass_ratio[10:].mean())
    assert ratio_a > ratio_rest * 1.25


def test_barycenter_reduces_intersubject_variance():
    rng = np.random.default_rng(23)
    verts, _ = _make_grid_mesh(6, 6)
    n = verts.shape[0]
    t = 24
    latent = rng.standard_normal((4, t)).astype(np.float32)

    def _field(xy: np.ndarray) -> np.ndarray:
        u, v = xy[:, 0], xy[:, 1]
        b = np.stack(
            [
                np.sin(np.pi * u),
                np.cos(np.pi * v),
                np.sin(np.pi * (u + v)),
                np.cos(np.pi * (u - v)),
            ],
            axis=1,
        )
        return (b @ latent).astype(np.float32)

    feats = []
    geoms = []
    for angle_deg, shift in [(-20.0, (-0.1, 0.05)), (0.0, (0.0, 0.0)), (25.0, (0.12, -0.08))]:
        th = np.deg2rad(angle_deg)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        xy_w = verts[:, :2] @ rot.T + np.array([shift])
        f = _field(xy_w) + 0.08 * rng.standard_normal((n, t)).astype(np.float32)
        feats.append(f)
        geoms.append(verts.copy())

    raw_var = float(np.var(np.stack(feats, axis=0), axis=0).mean())
    bary = fugw_barycenter(
        feats,
        geometries_list=geoms,
        alpha=0.25,
        rho=1.0,
        eps=0.05,
        n_iter=3,
        fugw_max_iter=15,
        device=CPU,
    )
    aligned_var = float(np.var(np.stack(bary.aligned_subjects, axis=0), axis=0).mean())
    assert bary.barycenter_features.shape == (n, t)
    assert aligned_var < raw_var * 0.65


def test_plots_and_cli_demo(tmp_path):
    feat_s, feat_t, verts, _ = _synthetic_warped_pair(nx=6, ny=6, n_time=24, seed=5)
    cv = evaluate_alignment_cv(
        feat_s,
        feat_t,
        geom_s=verts,
        geom_t=verts,
        coords_s=verts,
        coords_t=verts,
        alpha=0.4,
        rho=1.0,
        eps=0.05,
        max_iter=15,
        device=CPU,
    )
    summary_png = tmp_path / "summary.png"
    plot_otalign_summary(cv.align_result, cv, output_path=summary_png)
    assert summary_png.exists() and summary_png.stat().st_size > 10_000

    pareto = sweep_alpha_pareto(
        feat_s,
        feat_t,
        geom_s=verts,
        geom_t=verts,
        coords_s=verts,
        coords_t=verts,
        alphas=(0.0, 0.3, 0.7, 1.0),
        rho=1.0,
        eps=0.05,
        max_iter=12,
        device=CPU,
    )
    assert any(p.is_sweet_spot for p in pareto)
    pareto_png = tmp_path / "pareto.png"
    plot_alpha_pareto(pareto, output_path=pareto_png)
    assert pareto_png.exists() and pareto_png.stat().st_size > 10_000

    # Smoke-test CLI -demo on CPU.
    demo_prefix = tmp_path / "cli_demo"
    rc = otalign_cli_main(
        ["-demo", "-prefix", str(demo_prefix), "-device", "cpu", "-max_iter", "10"]
    )
    assert rc == 0
    assert (tmp_path / "cli_demo_plan.npz").exists()
    assert (tmp_path / "cli_demo_summary.png").exists()


def test_fugw_align_pure_functional_alpha_zero():
    rng = np.random.default_rng(31)
    c = torch.as_tensor(rng.uniform(0.0, 1.0, size=(16, 16)), dtype=torch.float32, device=CPU)
    res = fugw_align(c, alpha=0.0, rho=None, eps=0.05, device=CPU)
    assert res.n_iter == 1
    assert res.plan.shape == (16, 16)
    assert float((res.plan.sum() - 1.0).abs().item()) < 1e-4


def test_ribbon_4d_nifti_cli_end_to_end(tmp_path):
    """End-to-end CPU test: white+pial meshes + 4-D BOLD NIfTIs -> projection, auto-CV, GIfTI + PNG."""
    import nibabel as nib

    from fastfuncstuff.io.gifti import load_gifti_data, save_gifti_surface
    from fastfuncstuff.otalign import load_subject_from_ribbon

    rng = np.random.default_rng(101)
    nx, ny = 7, 7
    base_verts, faces = _make_grid_mesh(nx, ny)
    # Place 12x12 mm cortical patch in scanner RAS space [4..16, 4..16], white z=6 mm, pial z=9 mm.
    xy_mm = base_verts[:, :2] * 6.0 + 10.0
    white = np.column_stack([xy_mm, np.full(nx * ny, 6.0, dtype=np.float32)]).astype(np.float32)
    pial = np.column_stack([xy_mm, np.full(nx * ny, 9.0, dtype=np.float32)]).astype(np.float32)

    src_white = tmp_path / "lh.src_white.surf.gii"
    src_pial = tmp_path / "lh.src_pial.surf.gii"
    tgt_white = tmp_path / "lh.tgt_white.surf.gii"
    tgt_pial = tmp_path / "lh.tgt_pial.surf.gii"
    save_gifti_surface(src_white, white, faces)
    save_gifti_surface(src_pial, pial, faces)
    save_gifti_surface(tgt_white, white, faces)
    save_gifti_surface(tgt_pial, pial, faces)

    # Synthetic 4-D BOLD volumes on a 22x22x16 1 mm isotropic grid with 24 frames.
    shape = (22, 22, 16)
    n_time = 24
    latent = rng.standard_normal((6, n_time)).astype(np.float32)
    gx, gy, _gz = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )

    def _vol_field(x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
        u = (x_mm - 10.0) / 6.0
        v = (y_mm - 10.0) / 6.0
        basis = np.stack(
            [
                np.sin(np.pi * u),
                np.cos(np.pi * v),
                np.sin(np.pi * (u + v) * 0.75),
                np.cos(np.pi * (u - v) * 0.75),
                np.exp(-((u - 0.35) ** 2 + (v + 0.3) ** 2) / 0.25),
                np.exp(-((u + 0.35) ** 2 + (v - 0.3) ** 2) / 0.25),
            ],
            axis=-1,
        )  # (X, Y, Z, 6)
        signal = np.tensordot(basis, latent, axes=([-1], [0])).astype(np.float32)
        # Add linear drift + small noise to verify per-run detrending and z-scoring.
        drift = np.linspace(-2.0, 2.0, n_time, dtype=np.float32)[None, None, None, :]
        return signal + drift + 0.08 * rng.standard_normal(shape + (n_time,)).astype(np.float32)

    theta = np.deg2rad(28.0)
    dx, dy = gx - 10.0, gy - 10.0
    gx_w = 10.0 + np.cos(theta) * dx - np.sin(theta) * dy + 1.2
    gy_w = 10.0 + np.sin(theta) * dx + np.cos(theta) * dy - 0.9

    affine = np.eye(4, dtype=np.float64)
    src_vol = tmp_path / "src_bold.nii.gz"
    tgt_vol = tmp_path / "tgt_bold.nii.gz"
    nib.save(nib.Nifti1Image(_vol_field(gx, gy), affine), str(src_vol))
    nib.save(nib.Nifti1Image(_vol_field(gx_w, gy_w), affine), str(tgt_vol))

    # Also verify load_subject_from_ribbon with depth_range and multi-run concatenation.
    sub_check = load_subject_from_ribbon(
        white_mesh=src_white,
        pial_mesh=src_pial,
        hemi="lh",
        vols=[src_vol, src_vol],
        depth_range=(0.25, 0.75),
        interp="linear",
    )
    assert sub_check.features.shape == (nx * ny, 2 * n_time)
    assert sub_check.run_lengths == [n_time, n_time]
    assert np.allclose(sub_check.vertices[:, 2], 7.5, atol=0.1)

    # Run ffs_otalign CLI end-to-end without explicit -cv (auto-CV triggers because T >= 20).
    out_prefix = tmp_path / "ribbon_align"
    rc = otalign_cli_main(
        [
            "-src_white_mesh",
            str(src_white),
            "-src_pial_mesh",
            str(src_pial),
            "-src_vol",
            str(src_vol),
            "-tgt_white_mesh",
            str(tgt_white),
            "-tgt_pial_mesh",
            str(tgt_pial),
            "-tgt_vol",
            str(tgt_vol),
            "-hemi",
            "lh",
            "-depth_frac",
            "0.5",
            "-depth_interp",
            "linear",
            "-alpha",
            "0.35",
            "-rho",
            "1.0",
            "-eps",
            "0.05",
            "-max_iter",
            "20",
            "-device",
            "cpu",
            "-prefix",
            str(out_prefix),
        ]
    )
    assert rc == 0

    npz_path = tmp_path / "ribbon_align_plan.npz"
    assert npz_path.exists()
    npz = np.load(npz_path)
    assert "aligned_isc" in npz and "anatomical_isc" in npz
    assert float(npz["aligned_isc"].mean()) > float(npz["anatomical_isc"].mean()) + 0.15

    aligned_gii = tmp_path / "ribbon_align_aligned.func.gii"
    mass_gii = tmp_path / "ribbon_align_log2_mass_ratio.shape.gii"
    disp_gii = tmp_path / "ribbon_align_displacement_mm.shape.gii"
    summary_png = tmp_path / "ribbon_align_summary.png"

    assert aligned_gii.exists()
    assert mass_gii.exists()
    assert disp_gii.exists()
    assert summary_png.exists() and summary_png.stat().st_size > 10_000

    aligned_data, _ = load_gifti_data(aligned_gii)
    mass_data, _ = load_gifti_data(mass_gii)
    disp_data, _ = load_gifti_data(disp_gii)
    assert aligned_data.shape == (nx * ny, n_time)
    assert mass_data.shape == (nx * ny,)
    assert disp_data.shape == (nx * ny,)
    assert np.all(np.isfinite(disp_data)) and float(disp_data.mean()) > 0.0
