"""Tests for the AFNI-faithful cost functions (blok local Pearson + histogram).

These verify the cost *behaviour* (sign, monotonicity, differentiability) on
synthetic data, and — when a local 3dAllineate is available — that the values
match ``3dAllineate -allcostX`` within tolerance.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
import torch

from fastfuncstuff.processing import cost_hist as ch
from fastfuncstuff.processing.cost_blok import (
    assign_bloks,
    auto_blok_radius,
    local_pearson_value,
    local_pearson_value_batched,
    local_pearson_value_batched_prepared,
    local_pearson_value_pairs,
    lpa_cost,
    lpa_value_pairs,
    lpc_cost,
    lpc_value_pairs,
    prepare_blok_pairs,
    prepare_local_pearson_batched,
    prepare_local_pearson_pairs,
)

DEV = torch.device("cpu")


def test_histogram_clip_range_above_torch_quantile_limit():
    # Both the positive subset and the full image can exceed the limit.
    volume = torch.ones((257, 256, 256), device=DEV)
    volume[1:128].fill_(4.0)
    volume[0, 0].zero_()

    assert ch.clip_range(volume) == (1.0, 4.0)


def _structured(shape=(40, 40, 40), seed=0):
    """A smooth-ish structured volume (blobs + noise)."""
    torch.manual_seed(seed)
    nz, ny, nx = shape
    zz, yy, xx = torch.meshgrid(torch.arange(nz), torch.arange(ny), torch.arange(nx), indexing="ij")

    def blob(c, r, a):
        d2 = ((xx - c[0]) ** 2 + (yy - c[1]) ** 2 + (zz - c[2]) ** 2).float()
        return a * torch.exp(-d2 / (2 * r * r))

    v = blob((nx / 2, ny / 2, nz / 2), 8, 100) + blob((nx / 3, ny / 2, nz / 2), 5, 60)
    return v + torch.randn(shape) * 1.0


# ---------------------------------------------------------------------------
# Blok geometry
# ---------------------------------------------------------------------------


class TestBlokGeometry:
    def test_auto_radius_matches_afni_volfac(self):
        # 1 mm iso: rhdd ~6.52, tohd ~5.18 (3dAllineate's 555-voxel target).
        assert auto_blok_radius((1, 1, 1), "rhdd") == pytest.approx(6.52, abs=0.05)
        assert auto_blok_radius((1, 1, 1), "tohd") == pytest.approx(5.18, abs=0.05)

    def test_space_filling_partition(self):
        # Almost every voxel lands in exactly one blok (clean Voronoi tiling).
        bs = assign_bloks((40, 40, 40), (1, 1, 1), "tohd")
        assigned = int((bs.index >= 0).sum())
        assert assigned > 0.8 * bs.index.numel()


# ---------------------------------------------------------------------------
# Local Pearson (lpc / lpa) behaviour
# ---------------------------------------------------------------------------


class TestLocalPearsonPairs:
    """Per-patch batched local Pearson (3dQwarp's B-independent-pairs layout)."""

    def _fisher_z_quarter(self, x, y, w):
        sw = w.sum()
        xv = (w * x * x).sum() - (w * x).sum() ** 2 / sw
        yv = (w * y * y).sum() - (w * y).sum() ** 2 / sw
        xy = (w * x * y).sum() - (w * x).sum() * (w * y).sum() / sw
        r = (xy / (xv * yv).clamp(min=1e-24).sqrt()).clamp(-0.9999, 0.9999)
        z = torch.log((1 + r) / (1 - r))
        return 0.25 * z * z.abs()

    def test_single_blok_matches_fisher_z(self):
        torch.manual_seed(0)
        B, V = 4, 400
        base = torch.randn(B, V)
        warped = 0.7 * base + 0.3 * torch.randn(B, V)
        weight = torch.rand(B, V)
        prep = prepare_blok_pairs(torch.zeros(B, V, dtype=torch.long), nblok=1)
        val = local_pearson_value_pairs(base, warped, weight, prep)
        ref = torch.stack([self._fisher_z_quarter(base[b], warped[b], weight[b]) for b in range(B)])
        assert torch.allclose(val, ref, atol=1e-5)

    def test_prepared_pairs_reuse_only_fixed_moments(self):
        rng = torch.Generator().manual_seed(7)
        x = torch.randn(2, 100, generator=rng, dtype=torch.float64)
        w = torch.rand(x.shape, generator=rng, dtype=x.dtype)
        idx = torch.arange(2)[:, None].expand_as(x).clone()
        idx[:, ::3] = -1
        score = prepare_local_pearson_pairs(x, w, prepare_blok_pairs(idx, 2))
        for sign in (-1, 1):
            y = (sign * x + torch.randn(x.shape, generator=rng)).requires_grad_()
            expected = torch.stack(
                [
                    self._fisher_z_quarter(x[i, keep], y[i, keep], w[i, keep])
                    for i, keep in enumerate(idx >= 0)
                ]
            )
            actual = score(y)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), y)[0], torch.autograd.grad(expected.sum(), y)[0]
            )

    def test_mincor_gates_sparse_blok(self):
        # A blok with < 9 points contributes nothing -> value 0.
        V = 400
        base = torch.randn(1, V)
        idx = torch.zeros(1, V, dtype=torch.long)
        idx[0, 5:] = -1  # only 5 valid voxels
        prep = prepare_blok_pairs(idx, nblok=1)
        val = local_pearson_value_pairs(base, torch.randn(1, V), torch.rand(1, V), prep)
        assert float(val[0]) == 0.0

    def test_differentiable_through_warped(self):
        B, V = 3, 300
        base = torch.randn(B, V)
        warped = torch.randn(B, V, requires_grad=True)
        prep = prepare_blok_pairs(torch.zeros(B, V, dtype=torch.long), nblok=1)
        local_pearson_value_pairs(base, warped, torch.rand(B, V), prep).sum().backward()
        assert torch.isfinite(warped.grad).all() and warped.grad.abs().sum() > 0

    def test_compact_binning_bounds_memory(self):
        # Global lattice has many bloks but each patch touches one -> the compact
        # bin count is per-patch, not B * nblok_global.
        B, V, nblok = 500, 343, 9000
        idx = torch.randint(0, nblok, (B, 1)).expand(B, V).contiguous()
        prep = prepare_blok_pairs(idx, nblok)
        assert prep.n_bins <= B  # one distinct blok per patch

    def test_lpc_is_negated_lpa_abs(self):
        torch.manual_seed(1)
        B, V = 2, 400
        base = torch.randn(B, V)
        warped = torch.randn(B, V)
        weight = torch.rand(B, V)
        prep = prepare_blok_pairs(torch.zeros(B, V, dtype=torch.long), nblok=1)
        val = local_pearson_value_pairs(base, warped, weight, prep)
        assert torch.allclose(lpc_value_pairs(base, warped, weight, prep), -val)
        assert torch.allclose(lpa_value_pairs(base, warped, weight, prep), val.abs())


class TestLocalPearson:
    def test_identical_anti_independent(self):
        base = _structured()
        bs = assign_bloks(base.shape, (1, 1, 1), "tohd")
        v_same = float(local_pearson_value(base, base, None, bs))
        v_anti = float(local_pearson_value(base, -base, None, bs))
        v_indep = float(local_pearson_value(base, torch.randn_like(base), None, bs))
        assert v_same > 1.0  # strong positive local corr
        assert v_anti == pytest.approx(-v_same, rel=1e-4)  # sign-preserving
        assert abs(v_indep) < 0.1  # ~0 for independent

    def test_lpc_lpa_conventions(self):
        base = _structured()
        bs = assign_bloks(base.shape, (1, 1, 1), "tohd")
        val = local_pearson_value(base, base, None, bs)
        # ffs convention (higher == better): lpc = -value, lpa = |value|.
        assert float(lpc_cost(base, base, None, bs)) == pytest.approx(-float(val), rel=1e-5)
        assert float(lpa_cost(base, base, None, bs)) == pytest.approx(abs(float(val)), rel=1e-5)

    def test_batched_matches_serial(self):
        base = _structured()
        bs = assign_bloks(base.shape, (1, 1, 1), "tohd")
        warps = torch.stack([base, -base, torch.randn_like(base)])
        batched = local_pearson_value_batched(base, warps, None, bs)
        for i in range(3):
            serial = local_pearson_value(base, warps[i], None, bs)
            assert float(batched[i]) == pytest.approx(float(serial), rel=1e-4, abs=1e-4)

    @pytest.mark.parametrize("weighted", [False, True])
    def test_prepared_batched_matches_direct(self, weighted):
        base = _structured()
        bs = assign_bloks(base.shape, (1, 1, 1), "tohd")
        warps = torch.stack([base, -base, torch.randn_like(base)])
        weight = torch.rand_like(base) if weighted else None

        expected = local_pearson_value_batched(base, warps, weight, bs)
        prepared = prepare_local_pearson_batched(base, weight, bs)
        actual = local_pearson_value_batched_prepared(prepared, warps)

        assert torch.equal(actual, expected)

    def test_differentiable(self):
        base = _structured((24, 24, 24))
        bs = assign_bloks(base.shape, (1, 1, 1), "tohd")
        y = (base * 0.8 + 0.2 * torch.randn_like(base)).requires_grad_(True)
        lpc_cost(base, y, None, bs).backward()
        assert y.grad is not None and bool(torch.isfinite(y.grad).all())


# ---------------------------------------------------------------------------
# Histogram costs
# ---------------------------------------------------------------------------


class TestHistogramCosts:
    def test_nbin_formula(self):
        assert ch.compute_nbin(110592) == 48  # 110592 ** (1/3)
        assert ch.compute_nbin(10) == 5  # clamped low
        assert ch.compute_nbin(10**9) == 255  # clamped high

    def test_mi_higher_for_dependent(self):
        base = _structured()
        mi_dep = float(ch.mi_cost(base, base * 2 + 3))  # affine -> high MI
        mi_indep = float(ch.mi_cost(base, torch.randn_like(base)))
        assert mi_dep > mi_indep

    def test_costs_differentiable(self):
        base = _structured((24, 24, 24))
        for fn in (
            ch.mi_cost,
            ch.nmi_cost,
            ch.je_cost,
            ch.hel_cost,
            lambda b, w: ch.cr_cost(b, w, mode="u"),
        ):
            y = (base * 0.8 + 0.2 * torch.randn_like(base)).requires_grad_(True)
            c = fn(base, y)
            c.backward()
            assert y.grad is not None and bool(torch.isfinite(y.grad).all())

    def test_hellinger_rewards_dependence(self):
        # hel_cost = 1 - affinity; larger when the pair is dependent.
        base = _structured()
        hel_dep = float(ch.hel_cost(base, base * 2 + 1))
        hel_indep = float(ch.hel_cost(base, torch.randn_like(base)))
        assert hel_dep > hel_indep


# ---------------------------------------------------------------------------
# Numeric agreement with 3dAllineate -allcostX (skipped if AFNI absent)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batched_histogram_is_the_same_arithmetic_as_one_at_a_time(backend):
    """B candidates in one deposit must equal B deposits, values and gradients.

    This is the whole justification for the batched path: it exists only to save
    kernel launches (600 ms -> 34 ms for 187 candidates), so any difference in what
    it computes is a bug, not a trade-off.
    """
    g = torch.Generator().manual_seed(3)
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    m, b = 4000, 6
    base = torch.rand(m, generator=g) * 100
    warped = torch.rand(b, m, generator=g) * 80 + 10
    # A candidate that landed entirely outside the source: constant values, no
    # histogram support, and every measure must read it as "no information".
    warped[2] = 0.0
    weight = torch.rand(m, generator=g) * 2
    base, warped, weight = (x.to(backend) for x in (base, warped, weight))
    w_micho = (0.4, 0.2, 0.2, 0.4)

    for clips in ({}, {"base_clip": (0.0, 100.0), "source_clip": (0.0, 100.0)}):
        one = torch.stack(
            [
                ch.combo_terms(base, warped[t], w_micho, weight=weight, nbin=32, **clips)
                for t in range(b)
            ]
        )
        many = ch.combo_terms(base, warped, w_micho, weight=weight, nbin=32, batched=True, **clips)
        torch.testing.assert_close(many, one, atol=1e-6, rtol=1e-6)

    # The batched build also has to be differentiable the same way -- the refiner
    # takes gradients through it.
    wa = warped.clone().requires_grad_(True)
    ch.combo_terms(base, wa, w_micho, weight=weight, nbin=32, batched=True).sum().backward()
    wb = warped.clone().requires_grad_(True)
    torch.stack(
        [ch.combo_terms(base, wb[t], w_micho, weight=weight, nbin=32) for t in range(b)]
    ).sum().backward()
    assert wa.grad is not None and float(wa.grad.abs().sum()) > 0
    torch.testing.assert_close(wa.grad, wb.grad, atol=1e-6, rtol=1e-6)


def _afni_allcostx(base_path, source_path, weight_path):
    """Run 3dAllineate -allcostX -> {name: value}.

    A uniform weight + ``-nmatch 100%`` makes AFNI use every voxel with equal
    weight, matching our unweighted measures (this is the regime where the
    histogram costs agree tightly; AFNI's default autoweight/decimation would
    change the effective sample set).
    """
    out = subprocess.run(
        [
            "3dAllineate",
            "-base",
            base_path,
            "-source",
            source_path,
            "-weight",
            weight_path,
            "-nmatch",
            "100%",
            "-allcostX",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    ).stderr
    vals = {}
    for line in out.splitlines():
        parts = line.split("=")
        if len(parts) == 2 and parts[0].strip() in (
            "ls",
            "mi",
            "nmi",
            "je",
            "hel",
            "crU",
            "crA",
            "crM",
            "lpc",
            "lpa",
        ):
            try:
                vals[parts[0].strip()] = float(parts[1])
            except ValueError:
                pass
    return vals


@pytest.mark.skipif(shutil.which("3dAllineate") is None, reason="3dAllineate not installed")
def test_histogram_costs_match_afni(tmp_path):
    nib = pytest.importorskip("nibabel")
    rng = np.random.default_rng(0)
    n = 48
    zz, yy, xx = np.mgrid[0:n, 0:n, 0:n].astype(np.float32)

    def blob(c, r, a):
        return a * np.exp(-(((xx - c[0]) ** 2 + (yy - c[1]) ** 2 + (zz - c[2]) ** 2) / (2 * r * r)))

    base = (
        blob((24, 24, 24), 9, 100) + blob((16, 30, 20), 5, 60) + rng.normal(0, 1, (n, n, n))
    ).astype(np.float32)
    src = (np.sqrt(np.abs(base)) * 8 + rng.normal(0, 1, base.shape)).astype(np.float32)
    aff = np.eye(4, dtype=np.float32)
    bp = str(tmp_path / "base.nii")
    sp = str(tmp_path / "src.nii")
    wp = str(tmp_path / "ones.nii")
    nib.save(nib.Nifti1Image(base, aff), bp)
    nib.save(nib.Nifti1Image(src, aff), sp)
    nib.save(nib.Nifti1Image(np.ones_like(base), aff), wp)

    afni = _afni_allcostx(bp, sp, wp)
    if not afni:
        pytest.skip("could not parse 3dAllineate output")

    b = torch.from_numpy(np.ascontiguousarray(base.transpose(2, 1, 0)))
    s = torch.from_numpy(np.ascontiguousarray(src.transpose(2, 1, 0)))
    m = ch.hist2d_measures(b, s)

    # nmi and the correlation-ratio family are global (no blok pruning) -> tight.
    assert m.nmi == pytest.approx(afni["nmi"], abs=0.02)
    assert m.cr_yx == pytest.approx(afni["crU"], abs=0.02)
    # AFNI prints hel = -(1 - affinity); our m.hel is the affinity.
    assert m.hel == pytest.approx(1.0 + afni["hel"], abs=0.02)


class TestIncorClipate:
    """AFNI's pearclp clip (INCOR_clipate), behind QwarpConfig.incor_afni."""

    def test_replacement_lands_beyond_the_clip_and_halves_the_weight(self):
        from fastfuncstuff.processing.cost import apply_incor_clip, incor_clipate

        g = torch.Generator().manual_seed(0)
        data = torch.cat([torch.rand(20000, generator=g) * 100 + 50, torch.tensor([5000.0, 0.5])])
        cbot, ctop, dbot, dtop = incor_clipate(data)
        assert dbot < cbot < ctop < dtop
        # 5% of the range, unless half the gap to the extreme is smaller.
        assert dtop - ctop == pytest.approx(min(0.05 * (ctop - cbot), 0.5 * (5000 - ctop)))
        assert cbot - dbot == pytest.approx(min(0.05 * (ctop - cbot), 0.5 * (cbot - 0.5)))
        out, n = apply_incor_clip(data, (cbot, ctop, dbot, dtop))
        assert n is not None
        assert out[-2] == pytest.approx(dtop) and out[-1] == pytest.approx(dbot)
        assert n[-2] == 1 and n[-1] == 1
        assert torch.equal(out[n == 0], data[n == 0])

    def test_batched_incremental_matches_a_direct_weighted_pearson(self):
        from fastfuncstuff.processing.cost import (
            BatchedIncrementalCorrelation,
            apply_incor_clip,
            incor_clipate,
        )

        g = torch.Generator().manual_seed(1)
        base = torch.rand(12, 13, 14, generator=g) * 100
        src = base * 0.7 + torch.rand(12, 13, 14, generator=g) * 40
        base[3, 4, 5] = 900.0  # one spike each, so both clips bind
        src[6, 7, 8] = -50.0
        weight = torch.rand(12, 13, 14, generator=g)
        bc, sc = incor_clipate(base.reshape(-1)), incor_clipate(src.reshape(-1))
        patch = (2, 9, 3, 10, 1, 8)  # ibot, itop, jbot, jtop, kbot, ktop
        i0, i1, j0, j1, k0, k1 = patch
        sl = (slice(k0, k1 + 1), slice(j0, j1 + 1), slice(i0, i1 + 1))
        inc = BatchedIncrementalCorrelation("pearclp", bc, sc, fisher_z=True)
        inc.precompute_fixed_parts(base, src, weight, [patch])
        got = inc.evaluate(
            base[sl].reshape(1, -1), src[sl].reshape(1, -1), weight[sl].reshape(1, -1)
        )

        x, nx = apply_incor_clip(base.reshape(-1).double(), bc)
        y, ny = apply_incor_clip(src.reshape(-1).double(), sc)
        w = weight.reshape(-1).double() / (1 + nx + ny)
        xm, ym = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
        r = (w * (x - xm) * (y - ym)).sum() / torch.sqrt(
            (w * (x - xm) ** 2).sum() * (w * (y - ym) ** 2).sum()
        )
        assert float(got) == pytest.approx(float(torch.atanh(r)), rel=1e-4)


@pytest.mark.parametrize("kind", ["cube", "rhdd", "tohd"])
def test_blok_assignment_matches_exhaustive_centres_with_ties(kind):
    from fastfuncstuff.processing.cost_blok import _lattice, assign_bloks_points

    # Populate every centre equally so pruning does not conceal wrong tie breaks.
    lat = torch.tensor(_lattice(kind, 1.0)[0], dtype=torch.float64)
    axis = torch.arange(-4, 5, dtype=torch.float64)
    centres = torch.cartesian_prod(axis, axis, axis) @ lat.T
    samples = torch.arange(-1, 1.1, 0.5, dtype=torch.float64)
    points = torch.cartesian_prod(samples, samples, samples)
    # argmin keeps the first centre in lexicographic lattice order.
    expected = ((points[:, None] - centres) ** 2).sum(-1).argmin(1)
    xyz = torch.cat((points, centres.repeat_interleave(128, dim=0)))
    result = assign_bloks_points(xyz, bloktype=kind, blokrad=1.0, device=DEV)
    assert result.nblok == result.n_populated == centres.shape[0]
    torch.testing.assert_close(result.index[: len(points)], expected)


@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("clipped", [False, True])
def test_fused_affine_joint_hist_and_overlap_match_pytorch(batch, clipped):
    """Single-pass CPU sample+joint-hist and overlap-sum kernels match PyTorch."""
    import numpy as np

    from fastfuncstuff.processing.affine import sample_affine_at_points_batched
    from fastfuncstuff.processing.numba_kernels import (
        affine_overlap_sum_cpu,
        affine_sample_joint_hist_cpu,
    )

    g = torch.Generator().manual_seed(77 + batch + (10 if clipped else 0))
    src = torch.rand(18, 20, 16, generator=g) * 100.0
    m = 5000
    pts = torch.rand(m, 3, generator=g) * torch.tensor([17.0, 19.0, 15.0])
    base = torch.rand(m, generator=g) * 100.0
    weight = torch.rand(m, generator=g)
    weight[::11] = 0.0  # exercise zero-weight filtering

    mats = torch.eye(4).repeat(batch, 1, 1)
    mats[:, :3, :3] += 0.05 * torch.randn(batch, 3, 3, generator=g)
    mats[:, :3, 3] += 1.5 * torch.randn(batch, 3, generator=g)
    if batch > 1:
        mats[-1, :3, 3] = 500.0  # completely out of bounds -> constant 0 row

    base_clip = (5.0, 95.0) if clipped else None
    source_clip = (5.0, 95.0) if clipped else None

    # Reference: PyTorch trilinear sample + autograd-path (non-Numba) joint hist.
    warped = sample_affine_at_points_batched(src, mats, pts, zero_outside=True, interp="linear")
    w_req = warped.clone().requires_grad_(True)
    ref_h = ch.build_joint_hist(
        base, w_req, weight=weight, base_clip=base_clip, source_clip=source_clip, batched=True
    )
    w_micho = (0.4, 0.2, 0.2, 0.4)
    ref_combo = ch.combo_terms_from_hist(ref_h, w_micho).detach()

    # Prepared CPU Numba joint hist from warped values
    prep = ch.prepare_joint_hist_base(base, weight=weight, base_clip=base_clip)
    fast_combo = ch.combo_terms(
        base,
        warped,
        w_micho,
        weight=weight,
        base_clip=base_clip,
        source_clip=source_clip,
        batched=True,
        prepared=prep,
    )
    torch.testing.assert_close(fast_combo, ref_combo, atol=1e-5, rtol=1e-5)

    # Single-pass fused sample + joint hist (zero (B, M) buffer)
    assert prep.cpu_pack is not None
    jj_np, wx0_np, wx1_np, nww_f, xc1_norm_np, good_np = prep.cpu_pack
    pts_np = pts.numpy()[good_np] if good_np is not None else pts.numpy()
    xyc_np, yc_np, live_np = affine_sample_joint_hist_cpu(
        src, mats, np.ascontiguousarray(pts_np), jj_np, wx0_np, wx1_np, prep.nbp, nww_f, source_clip
    )
    xc_np = live_np[:, None] * xc1_norm_np[None, :]
    fused_h = ch.JointHist(
        torch.from_numpy(xyc_np).to(src.dtype),
        torch.from_numpy(xc_np).to(src.dtype),
        torch.from_numpy(yc_np).to(src.dtype),
        prep.nbp,
    )
    fused_combo = ch.combo_terms_from_hist(fused_h, w_micho)
    torch.testing.assert_close(fused_combo, ref_combo, atol=2e-4, rtol=2e-4)

    # Overlap sum kernel
    ref_ov = (warped * weight).sum(dim=-1)
    fused_ov = affine_overlap_sum_cpu(
        src, mats, np.ascontiguousarray(pts.numpy()), np.ascontiguousarray(weight.numpy())
    )
    torch.testing.assert_close(fused_ov, ref_ov, atol=1e-3, rtol=1e-4)
