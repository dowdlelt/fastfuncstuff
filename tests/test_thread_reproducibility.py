"""Results must not depend on the CPU thread count (GitHub issue #3).

A float32 torch sum or an MKL GEMM splits its work by thread count, which moves the
last bits; where such a value seeds an optimizer (allineate's cmass start) or feeds
every voxel (REML's whitening and X'Y), the bits grew into a different matrix and a
different T map at 2 vs 3 threads. Fixed by arithmetic that does not depend on the
split, not by a slower reproducibility mode.
"""

from __future__ import annotations

import hashlib
import itertools
import sys

import pytest
import torch

THREADS = (1, 2, 3, 4)


@pytest.fixture
def restore_threads():
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def test_center_of_mass_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.processing.allineate import _center_of_mass

    # (33, 80, 80) gave 5 distinct float32 torch answers over 1-6 threads before the fix.
    torch.manual_seed(1)
    vol = torch.rand(33, 80, 80) ** 3
    weight = (torch.rand(33, 80, 80) > 0.3).float()
    seen = set()
    for n in THREADS:
        torch.set_num_threads(n)
        seen.add(tuple(_center_of_mass(vol, weight).tolist()))
    assert len(seen) == 1, seen


def _digest(t: torch.Tensor) -> str:
    return hashlib.md5(t.contiguous().numpy().tobytes()).hexdigest()


def test_stable_mm_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.policy_linalg import stable_mm

    # Plain `@` varied at 31 of 600 such shapes (6-core Xeon, MKL): few output rows
    # (k regressors x V voxels, a GEMV, a whitening group of a few voxels).
    torch.manual_seed(0)
    varied = []
    for rows, k, cols in itertools.product((1, 3, 8, 12, 63, 146), (146, 300), (1, 5, 16, 500)):
        a, b = torch.randn(rows, k), torch.randn(k, cols)
        seen = set()
        for n in THREADS:
            torch.set_num_threads(n)
            seen.add(_digest(stable_mm(a, b)))
        if len(seen) > 1:
            varied.append((rows, k, cols))
    assert not varied


def test_stable_mm_same_at_any_thread_count_for_long_inner_sums(restore_threads):
    from fastfuncstuff.policy_linalg import stable_mm

    # Many output rows did not protect a product: MKL split a 1769-long inner sum for
    # 300 x 21 and 1000 x 64 float64 outputs too (deconvolve's X'Y, bench 12-04).
    torch.manual_seed(0)
    varied = []
    for rows, k, cols in ((300, 1769, 21), (1000, 1769, 64), (128, 5000, 2), (64, 1769, 200)):
        a, b = torch.randn(rows, k, dtype=torch.float64), torch.randn(k, cols, dtype=torch.float64)
        seen = set()
        for n in THREADS:
            torch.set_num_threads(n)
            seen.add(_digest(stable_mm(a, b)))
        if len(seen) > 1:
            varied.append((rows, k, cols))
    assert not varied


def test_small_linalg_same_at_any_thread_count(restore_threads):
    from fastfuncstuff import policy_linalg as plinalg

    # A (146, 5) design SVD came out of LAPACK with different bits at 1 and 2 threads.
    torch.manual_seed(0)
    x = torch.randn(146, 5, dtype=torch.float64)
    seen = set()
    for n in THREADS:
        torch.set_num_threads(n)
        seen.add(_digest(plinalg.svd(x, full_matrices=False)[0]))
    assert len(seen) == 1


def test_split_linalg_keeps_lapack_layout(restore_threads):
    from fastfuncstuff import policy_linalg as plinalg

    # LAPACK returns column-major matrices; a lane split that gathered them row-major
    # sent the next GEMM down another kernel, so REML betas moved with the thread count.
    torch.manual_seed(0)
    a = torch.randn(117, 146, 146, dtype=torch.float64)
    a = a @ a.mT + 146 * torch.eye(146, dtype=torch.float64)
    rhs = torch.randn(146, 7, dtype=torch.float64)
    seen = set()
    for n in THREADS:
        torch.set_num_threads(n)
        for out in (plinalg.cholesky_ex(a)[0], plinalg.inv(a)):
            seen.add((out.stride(), _digest(out @ rhs)))
    assert len(seen) == 2, seen  # one per op, whatever the thread count


def test_reml_same_at_any_thread_count(tmp_path, monkeypatch, restore_threads):
    import nibabel as nib
    import numpy as np

    from fastfuncstuff.cli import reml

    rng = np.random.default_rng(0)
    nt, tr = 146, 2.0
    onsets = np.arange(10, 280, 24.0)
    t = np.arange(nt) * tr
    resp = sum(np.exp(-0.5 * ((t - o - 5) / 2.0) ** 2) for o in onsets)
    data = 100 + rng.standard_normal((10, 12, 8, nt)) * 2
    for i in range(1, nt):  # AR noise, so the (a, b) grid is used
        data[..., i] += 0.4 * (data[..., i - 1] - 100)
    data[2:8, 3:9, 2:6] += 2 * resp
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), tmp_path / "bold.nii.gz")
    rows = [f"{o}\t2\t{'a' if k % 2 else 'b'}" for k, o in enumerate(onsets)]
    (tmp_path / "ev.tsv").write_text("onset\tduration\ttrial_type\n" + "\n".join(rows) + "\n")
    maps = {}
    for n in (1, 2, 3):
        out = tmp_path / f"t{n}"
        out.mkdir()
        argv = ["-input", str(tmp_path / "bold.nii.gz"), "-events", str(tmp_path / "ev.tsv"),
                "-TR", str(tr), "-device", f"cpu,{n}", "-tout", "-fout",
                "-Obuck", str(out / "ols.nii.gz"), "-Rbuck", str(out / "reml.nii.gz"),
                "-Rvar", str(out / "var.nii.gz")]  # fmt: skip
        monkeypatch.setattr(sys, "argv", ["ffs_reml", *argv, "-verb", "0"])
        reml.main()
        maps[n] = {f: np.asarray(nib.load(out / f).dataobj) for f in ("ols.nii.gz", "reml.nii.gz", "var.nii.gz")}  # fmt: skip
    for n in (2, 3):
        for f, ref in maps[1].items():
            np.testing.assert_array_equal(maps[n][f], ref, err_msg=f"{f} at {n} threads")


def test_one_thread_block_gives_the_thread_count_back():
    """_blas_one_thread read the count to restore *after* lowering it, and OpenMP's count
    is per thread: every op after the first small product ran on one thread, so ffs_reml
    took 14 s at 6 threads instead of 6 (and looked thread-invariant for that reason)."""
    from fastfuncstuff import policy_linalg as plinalg

    old = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        with plinalg._blas_one_thread():
            pass
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(old)


def test_fit_glm_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.glm.core import fit_glm

    # ds006947 deconvolve (1769 volumes, 13 TENT knots + polort 7): X'X summed its 1769
    # rows in thread-dependent order, and iresp moved 3.5% at 2-4 threads (bench 12-04).
    torch.manual_seed(0)
    data = torch.randn(300, 1769)
    design = torch.randn(1769, 13)
    seen = set()
    for n in THREADS:
        torch.set_num_threads(n)
        out = fit_glm(data, design, tr=0.556, max_poly_degree=7, device=torch.device("cpu"))
        seen.add(_digest(out.betas))
    assert len(seen) == 1, seen


def test_stable_sum_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.policy_linalg import stable_mean, stable_sum

    # A float32 field-map volume's sum of squares moved at 2 threads and its mean at 6
    # (ds006947, 12-04): ATen splits a reduction's partial sums by thread count.
    torch.manual_seed(0)
    x = torch.rand(28, 96, 96) * 3000
    seen, plain = set(), set()
    for n in (1, 2, 3, 4, 6):
        torch.set_num_threads(n)
        seen.add((float(stable_sum(x * x)), float(stable_mean(x)), _digest(stable_sum(x, dim=0))))
        plain.add(float((x * x).sum()))
    assert len(seen) == 1, seen
    assert len(plain) > 1  # the test still sees the effect it guards against


def test_stable_sum_of_a_short_last_axis_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.policy_linalg import stable_sum

    # A (z, y, x, 3) displacement field is too short in its last axis for the blocked
    # path and falls back to a one-thread sum. On macOS that fallback ran on every
    # thread (no /proc to find OpenMP's setter by), and ffs_segment's warp CG step size
    # gave 4 answers over 1-10 threads (M4 Max, 12-06).
    torch.manual_seed(0)
    x = torch.randn(52, 71, 71, 3)
    seen = set()
    for n in (1, 2, 3, 4, 6, 8):
        torch.set_num_threads(n)
        seen.add(float(stable_sum(x)))
    assert len(seen) == 1, seen


def test_one_thread_setter_found_when_torch_uses_openmp():
    from fastfuncstuff.policy_linalg import _thread_local_setters

    # Without a per-thread setter every one-thread "stable" reduction silently runs on
    # all threads; it was missing on macOS until 12-06.
    if "parallel backend: OpenMP" not in torch.__config__.parallel_info():
        pytest.skip("ATen is not on OpenMP here")
    assert _thread_local_setters()


def test_affine_point_gradient_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.processing.affine import _points_through_matrices

    # ffs_allineate's Adam polish: the matrix gradient sums every match point, and
    # autograd's (B*3, M) @ (M, 4) GEMM split that sum by thread count, so the CPU fit
    # moved 0.1% (and its resampled image 2-71%) with -device cpu,N (bench 12-04).
    g = torch.Generator().manual_seed(0)
    mats0 = torch.randn(12, 3, 4, generator=g)
    homog = torch.randn(40000, 4, generator=g)
    up = torch.randn(12, 40000, 3, generator=g)
    reference = up.double().transpose(1, 2) @ homog.double()
    seen, plain = set(), set()
    for n in (1, 2, 3, 4, 6):
        torch.set_num_threads(n)
        mats = mats0.clone().requires_grad_()
        (_points_through_matrices(mats, homog) * up).sum().backward()
        seen.add(_digest(mats.grad))
        # Check the analytical gradient as well as equality across thread counts.
        relative_error = (mats.grad.double() - reference).norm() / reference.norm()
        assert relative_error < 1e-5
        old = mats0.clone().requires_grad_()
        (torch.einsum("bij,mj->bmi", old, homog) * up).sum().backward()
        plain.add(_digest(old.grad))
    assert len(seen) == 1, seen
    # MKL splits the unguarded reduction. Accelerate can return one digest
    # even with the original einsum (M4 Max, torch 2.14).
    if torch.backends.mkl.is_available():
        assert len(plain) > 1


def test_stable_elementwise_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.policy_linalg import stable_elementwise

    # ffs_physio's slice phases: torch.atan2 of a (500, 700) array gave 6 answers over
    # 1-8 threads (SIMD chunk bodies vs scalar chunk tails, the tails moving with the
    # thread count, 12-05).
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(500, 700, generator=g), torch.randn(500, 700, generator=g)
    seen, plain = set(), set()
    for n in (1, 2, 3, 4, 6, 8):
        torch.set_num_threads(n)
        seen.add(_digest(stable_elementwise(torch.atan2, a, b)))
        plain.add(_digest(torch.atan2(a, b)))
    assert len(seen) == 1, seen
    # The effect it guards against: there in torch 2.14, gone by itself in 2.16.
    if tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 15):
        assert len(plain) > 1


def test_eigh_top_matches_eigh_and_any_thread_count(restore_threads):
    from fastfuncstuff.policy_linalg import eigh_top

    # ffs_physio's constant-modulus search: a threaded LAPACK eigh of the 1769^2
    # temporal Gram moved with the thread count; the top-k solver must not, and must
    # agree with a full eigh.
    g = torch.Generator().manual_seed(0)
    a = torch.randn(3000, 800, generator=g, dtype=torch.float64)
    gram = (a * torch.logspace(0, -2, 800, dtype=torch.float64)).T @ a
    w_ref, v_ref = torch.linalg.eigh(gram)
    w_ref, v_ref = w_ref.flip(0)[:20], v_ref.flip(1)[:, :20]
    seen = set()
    for n in (1, 2, 3, 4, 6):
        torch.set_num_threads(n)
        w, v = eigh_top(gram, 20)
        seen.add(_digest(v))
    torch.testing.assert_close(w, w_ref, rtol=1e-10, atol=0)
    assert (v * v_ref).sum(0).abs().min() > 1 - 1e-10
    assert len(seen) == 1, seen


def test_gn_normal_eqs_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.processing.numba_kernels import gn_normal_eqs_cpu

    # ffs_qwarp's Gauss-Newton tiles: with fewer patches than threads (level 0 is one
    # patch) each patch's voxels were cut into a thread-count number of pieces, so the
    # partial sums started in different places and the warp moved with -device cpu,N
    # (84% of the field, 2% of the warped labels, mac8 12-05).
    g_ = torch.Generator().manual_seed(0)
    d, b, v, nb = 3, 1, 30000, 8
    g = torch.randn(d, b, v, generator=g_)
    hw = torch.rand(d, generator=g_) + 0.5
    bt = torch.randn(v, nb, generator=g_)
    scale = torch.rand(b, v, generator=g_) + 0.5
    omega = torch.rand(b, v, generator=g_)
    res = torch.randn(b, v, generator=g_)
    seen = set()
    for n in (1, 2, 3, 4, 6):
        torch.set_num_threads(n)
        h, gr = gn_normal_eqs_cpu(g, hw, bt, scale, omega, res, None)
        seen.add((_digest(h), _digest(gr)))
    assert len(seen) == 1, seen


def test_qwarp_global_correlation_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.processing.warp import _global_correlation

    # ffs_qwarp's level-boundary cost readout summed whole volumes with plain .sum(),
    # whose partial sums ATen splits by thread count: the first call to differ between
    # 1 and 3 threads on NIREP16 (M4 Max, 12-06), before any warp was fitted.
    g = torch.Generator().manual_seed(0)
    base = torch.rand(60, 70, 60, generator=g) * 1000
    src = base * 0.8 + torch.rand(60, 70, 60, generator=g) * 300
    w = (torch.rand(60, 70, 60, generator=g) > 0.2).float()
    seen, plain = set(), set()
    for n in (1, 2, 3, 4, 6):
        torch.set_num_threads(n)
        seen.add(_global_correlation(base, src, w, None, None))
        plain.add(float((w * base * src).sum()))
    assert len(seen) == 1, seen
    assert len(plain) > 1  # the test still sees the effect it guards against


def test_qwarp_gn_normal_eqs_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.processing.warp import _gn_normal_eqs_3d

    # The patch moments (.sum(-1)) and the steepest-descent mean (an einsum whose inner
    # sum runs over every voxel of a patch) both split by thread count: after the
    # correlation sums were fixed they were what still moved ffs_qwarp's level-0 step
    # between 1 and 3 threads (NIREP16, M4 Max, 12-06).
    g_ = torch.Generator().manual_seed(0)
    b, v, d, nb = 1, 1_000_000, 3, 4
    w = torch.randn(b, v, generator=g_)
    g = torch.randn(d, b, v, generator=g_)
    hw = torch.rand(d, 1, 1, generator=g_) + 0.5
    bt = torch.randn(v, nb, generator=g_)
    omega = torch.rand(b, v, generator=g_)
    wsum = omega.sum(-1, keepdim=True)
    base_hat = torch.randn(b, v, generator=g_)
    seen = set()
    for n in (1, 2, 3, 4, 6):
        torch.set_num_threads(n)
        h, gr = _gn_normal_eqs_3d(w, g, hw, bt, omega, wsum, base_hat)
        seen.add((_digest(h), _digest(gr)))
    assert len(seen) == 1, seen


@pytest.mark.skipif(sys.platform != "darwin", reason="Accelerate's own BLAS threads")
def test_patch_warp_expansion_same_at_any_accelerate_thread_count():
    import os
    import subprocess

    from fastfuncstuff.processing.basis import build_3d_basis_cubic, evaluate_patch_warp_batched

    # Accelerate's GEMM threads are set by VECLIB_MAXIMUM_THREADS (the bench sets it per
    # thread count), not by torch: a plain (1, 4) @ (4, 8.9M) came out different at 1
    # than at 3+, which moved ffs_qwarp's level-0 field (NIREP16, M4 Max, 12-06).
    # Here VECLIB is 1 (conftest); the subprocess runs it at 4.
    code = (
        "import hashlib, torch\n"
        "from fastfuncstuff.processing.basis import build_3d_basis_cubic, evaluate_patch_warp_batched\n"
        "b = build_3d_basis_cubic(187, 244, 196, torch.device('cpu'), lite=True)\n"
        "p = torch.randn(1, 3 * b.shape[0], generator=torch.Generator().manual_seed(0)) * 0.1\n"
        "out = torch.stack(evaluate_patch_warp_batched(b, p, (10.0, 10.0, 10.0)))\n"
        "print(hashlib.md5(out.numpy().tobytes()).hexdigest())\n"
    )
    b = build_3d_basis_cubic(187, 244, 196, torch.device("cpu"), lite=True)
    p = torch.randn(1, 3 * b.shape[0], generator=torch.Generator().manual_seed(0)) * 0.1
    here = _digest(torch.stack(evaluate_patch_warp_batched(b, p, (10.0, 10.0, 10.0))))
    env = {**os.environ, "VECLIB_MAXIMUM_THREADS": "4"}
    there = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert here == there
