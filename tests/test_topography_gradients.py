import numpy as np
import pytest
import torch

from fastfuncstuff.topography.gradients import (
    connectivity_gradients,
    diffusion_embedding,
    eta2_similarity,
    laplacian_eigenmaps,
    procrustes_align,
    sparsified_connectivity,
)

CPU = torch.device("cpu")


def _dense_reference(x, keep, k, alpha=0.5):
    """The textbook recipe on explicit matrices: top-k rows, cosine, diffusion map."""
    z = x - x.mean(1, keepdims=True)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    c = z @ z.T
    n = len(c)
    kk = int(round(keep * n))
    b = np.zeros_like(c)
    for i in range(n):
        top = np.argpartition(-c[i], kk - 1)[:kk]
        b[i, top] = np.clip(c[i, top], 0, None)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    a = b @ b.T
    d = a.sum(1)
    kern = a / np.outer(d**alpha, d**alpha)
    dk = kern.sum(1)
    sym = kern / np.sqrt(np.outer(dk, dk))
    w, v = np.linalg.eigh(sym)
    w, v = w[::-1][1 : k + 1], v[:, ::-1][:, 1 : k + 1]
    psi = v / np.sqrt(dk)[:, None]
    psi /= np.linalg.norm(psi, axis=0)
    return psi * (w / (1 - w)), w


def _ring_data(n=300, t=200, seed=0):
    """Nodes on a ring whose signals vary smoothly around it: the gradient is the ring angle."""
    rng = np.random.default_rng(seed)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    basis = rng.standard_normal((4, t))
    x = np.cos(theta)[:, None] * basis[0] + np.sin(theta)[:, None] * basis[1]
    return x + 0.3 * rng.standard_normal((n, t)), theta


def test_matrix_free_matches_dense_diffusion_map():
    x, _ = _ring_data()
    ref, w_ref = _dense_reference(x, keep=0.1, k=4)
    emb = connectivity_gradients(x, 4, keep=0.1, device=CPU, verbose=False)
    np.testing.assert_allclose(emb.eigenvalues, w_ref, rtol=1e-4)
    # Up to sign, and only for eigenvalues that are not degenerate (ring: pairs are).
    aligned = procrustes_align(emb.gradients, ref)
    np.testing.assert_allclose(aligned, ref, atol=1e-3 * np.abs(ref).max())


def test_gradients_recover_ring_angle():
    x, theta = _ring_data()
    g = connectivity_gradients(x, 2, keep=0.1, device=CPU, verbose=False).gradients
    # The first two gradients span (cos, sin) of the ring angle.
    target = np.c_[np.cos(theta), np.sin(theta)]
    coef, *_ = np.linalg.lstsq(np.c_[g, np.ones(len(g))], target, rcond=None)
    fit = np.c_[g, np.ones(len(g))] @ coef
    r2 = 1 - ((fit - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum()
    assert r2 > 0.95


def test_sparse_rows_keep_fraction_and_symmetry():
    x, _ = _ring_data(n=120)
    rows = sparsified_connectivity(x, 0.2, device=CPU, verbose=False)
    a = rows.affinity(torch.eye(120)).numpy()
    np.testing.assert_allclose(a, a.T, atol=1e-6)
    assert (rows.to_dense_b() > 0).sum(1).max() <= 24


def test_blocked_transpose_matches_dense_cosine():
    # Many small B^T buckets, assembled from many B row blocks, must be exactly B^T:
    # the affinity equals the dense cosine of the kept rows.
    x, _ = _ring_data(n=150)
    one = sparsified_connectivity(x, 0.2, device=CPU, verbose=False)
    many = sparsified_connectivity(x, 0.2, device=CPU, verbose=False, block_nnz=97)
    assert len(many.bt_blocks) > 10 and len(many.b_blocks) > 10
    b = many.to_dense_b()
    probe = torch.randn(150, 3, generator=torch.Generator().manual_seed(0))
    np.testing.assert_allclose(many.affinity(probe), b @ (b.T @ probe), atol=1e-5)
    # Block sizes change float summation order: measured 4.7e-7 relative.
    np.testing.assert_allclose(many.affinity(probe), one.affinity(probe), rtol=2e-6, atol=1e-5)


def test_eta2_against_direct_formula():
    rng = np.random.default_rng(1)
    roi, out = rng.standard_normal((12, 50)), rng.standard_normal((300, 50))
    s = eta2_similarity(roi, out, device=CPU, verbose=False).numpy()
    zr = (roi - roi.mean(1, keepdims=True)) / np.linalg.norm(
        roi - roi.mean(1, keepdims=True), axis=1, keepdims=True
    )
    zo = (out - out.mean(1, keepdims=True)) / np.linalg.norm(
        out - out.mean(1, keepdims=True), axis=1, keepdims=True
    )
    f = zr @ zo.T
    i, j = 3, 7
    a, b = f[i], f[j]
    m, grand = (a + b) / 2, np.r_[a, b].mean()
    want = 1 - (((a - m) ** 2 + (b - m) ** 2).sum() / ((a - grand) ** 2 + (b - grand) ** 2).sum())
    assert abs(s[i, j] - want) < 1e-5
    np.testing.assert_allclose(np.diag(s), 1, atol=1e-5)


def test_connectopic_map_recovers_planted_axis():
    """Region voxels along a line, each coupled to outside voxels by its position:
    the first connectopic map is that position."""
    rng = np.random.default_rng(2)
    n_r, n_o, t = 80, 400, 300
    pos = np.linspace(0, 1, n_r)
    sources = rng.standard_normal((2, t))
    roi = (
        np.outer(pos, sources[0])
        + np.outer(1 - pos, sources[1])
        + 0.5 * rng.standard_normal((n_r, t))
    )
    mix = rng.uniform(0, 1, n_o)
    out = np.outer(mix, sources[0]) + np.outer(1 - mix, sources[1]) + rng.standard_normal((n_o, t))
    sim = eta2_similarity(roi, out, device=CPU, verbose=False)
    maps, _ = laplacian_eigenmaps(sim, 2)
    assert abs(np.corrcoef(maps[:, 0], pos)[0, 1]) > 0.95


def test_diffusion_embedding_on_explicit_operator():
    # A two-cluster affinity: the first gradient separates the clusters.
    a = np.full((40, 40), 0.05)
    a[:20, :20] = a[20:, 20:] = 1.0
    at = torch.as_tensor(a, dtype=torch.float32)
    emb = diffusion_embedding(lambda v: at @ v, 40, 2, device=CPU)
    g = emb.gradients[:, 0]
    assert np.sign(g[:20]).std() == 0 and np.sign(g[20:]).std() == 0 and g[0] * g[-1] < 0


def test_matches_brainspace_margulies_recipe():
    # BrainSpace (BSD-3) on the dense matrix vs ours matrix-free: cosine kernel on the
    # top 10% per row, diffusion map alpha 0.5. Measured on 8000 ds003787 vertices:
    # |r| >= 0.9986 for the first five gradients.
    gradient = pytest.importorskip("brainspace.gradient")
    from fastfuncstuff.topography.gradients import connectivity_gradients

    rng = np.random.default_rng(0)
    n, t = 600, 200
    pos = rng.uniform(size=(n, 2))
    latent = rng.standard_normal((4, t))
    w = np.column_stack([pos, np.sin(3 * pos[:, :1]), pos[:, 1:] ** 2])
    z = w @ latent + 0.7 * rng.standard_normal((n, t))
    z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    ref = gradient.GradientMaps(n_components=3, approach="dm", kernel="cosine", random_state=0)
    ref.fit(np.corrcoef(z), sparsity=0.9)
    ours = connectivity_gradients(z.astype(np.float32), 3, keep=0.1, verbose=False).gradients
    for i in range(3):
        assert abs(np.corrcoef(ref.gradients_[:, i], np.asarray(ours)[:, i])[0, 1]) > 0.99
