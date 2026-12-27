"""Places where ``-qwarp_recipe afni`` once differed from 3dQwarp (found 2026-12-26 by
scoring 3dQwarp's own warps with our cost)."""

import math

import pytest
import torch

from fastfuncstuff.processing.basis import build_3d_basis_cubic, build_3d_basis_sincc
from fastfuncstuff.processing.cost import (
    BatchedIncrementalCorrelation,
    apply_incor_clip,
    incor_clipate,
)
from fastfuncstuff.processing.optimizer import optimize_warp_params_gauss_newton
from fastfuncstuff.processing.penalty import (
    _strain_energies,
    _strain_energy_grads,
    basis_differences,
    compute_penalty_batched,
    penalty_newton,
)
from fastfuncstuff.processing.weight import _median_filter_ball

CPU = torch.device("cpu")


def test_a_value_on_the_clip_limit_is_clipped():
    """On integer images a whole grey level sits on the limit (3dQwarp: ``<=``, ``>=``)."""
    out, n = apply_incor_clip(torch.tensor([10.0, 11.0, 50.0]), (10.0, 50.0, 8.0, 52.0))
    assert out.tolist() == [8.0, 11.0, 52.0]
    assert n is not None and n.tolist() == [1.0, 0.0, 1.0]


def test_clip_quantile_counts_the_zeros_in_the_mask():
    data = torch.cat([torch.zeros(500), torch.linspace(50, 100, 500)])
    at = 0.987 * 1000
    order = data.sort().values
    want = order[int(at)] + (at - int(at)) * (order[int(at) + 1] - order[int(at)])
    assert incor_clipate(data)[1] == pytest.approx(float(want), rel=1e-5)


def test_masked_median_ignores_what_lies_outside():
    """mri_weightize's median runs over the brain's own voxels: at the rim of a stripped
    brain the zeros outside must not pull it down."""
    g = torch.Generator().manual_seed(0)
    vol = 100 + torch.rand(12, 12, 12, generator=g)
    brain = torch.zeros_like(vol, dtype=torch.bool)
    brain[:, :, :6] = True
    out = _median_filter_ball(vol * brain, 2.25, within=brain)
    assert out[brain].min() >= 100 and not out[~brain].any()
    z, y, x = torch.meshgrid(*[torch.arange(12)] * 3, indexing="ij")
    ball = brain & ((z - 6) ** 2 + (y - 6) ** 2 + (x - 5) ** 2 <= 2.25**2)
    inside = vol[ball].sort().values
    n = inside.numel()
    want = 0.5 * (inside[(n - 1) // 2] + inside[n // 2])  # AFNI averages the middle two
    assert float(out[6, 6, 5]) == pytest.approx(float(want))


def test_sincc_is_one_at_the_centre_and_zero_at_the_edge():
    b = build_3d_basis_sincc(41, 41, 41, CPU).reshape(41, 41, 41)
    assert float(b[20, 20, 20]) == pytest.approx(1.0)
    assert float(b[20, 20].min()) < 0.02 and float(b[0].max()) < 0.02


def _correlation(fixed, seed=1, n=400):
    g = torch.Generator().manual_seed(seed)
    base = 100 * torch.rand(2, n, generator=g)
    src = 0.6 * base + 50 * torch.rand(2, n, generator=g)
    corr = BatchedIncrementalCorrelation("pearclp", fisher_z=True)
    means = (1.0, 50.0, 50.0, 3400.0, 3300.0, 3100.0)
    for name, m in zip(("sw", "swx", "swy", "swxx", "swyy", "swxy"), means, strict=True):
        setattr(corr, f"_{name}_fixed", torch.full((2,), fixed * m, dtype=torch.float64))
    return corr, base, src, torch.ones(2, n)


def test_a_fine_patch_still_moves_the_whole_volume_score():
    """A 9-voxel patch in a brain of millions is worth about 1e-6 of the correlation, which
    float32 totals rounded away: steps were then taken or refused by rounding."""
    corr, base, src, w = _correlation(fixed=3e6)
    better = src + 0.002 * (base - src)
    before, after = (corr.evaluate(base, s, w) for s in (src, better))
    gain = (after - before).double()
    _, grad, _, _ = corr.evaluate_parts(base, src, w)
    predicted = (grad.double() * (better - src).double()).sum(1)
    assert predicted.abs().max() < 1e-6
    torch.testing.assert_close(gain, predicted, rtol=0.1, atol=0.0)


def test_score_curvature_matches_finite_differences():
    corr, base, src, w = _correlation(fixed=4000.0)
    _, _, weight, curv = corr.evaluate_parts(base, src, w)
    step = torch.zeros_like(src)
    step[:, ::7] = 4.0
    f = [corr.evaluate(base, src + k * step, w) for k in (-1, 0, 1)]
    second = -(f[0] - 2 * f[1] + f[2])
    model = curv.double() * (weight.double() * step.double() ** 2).sum(1)
    assert torch.allclose(second, model, rtol=0.25)


def _squeezed(b=3, n=9):
    g = torch.Generator().manual_seed(0)
    return 0.35 * torch.randn(3, b, n, n, n, generator=g)


def test_strain_energy_gradient_matches_autograd():
    g = torch.Generator().manual_seed(0)
    f = torch.eye(3, dtype=torch.float64)[:, :, None] + 0.5 * torch.randn(
        3, 3, 500, dtype=torch.float64, generator=g
    )
    leaf = f.clone().requires_grad_(True)
    je, se = _strain_energies(*leaf.reshape(9, -1))
    want = [torch.autograd.grad(e.sum(), leaf, retain_graph=True)[0] for e in (je, se)]
    _, s, dje, dse = _strain_energy_grads(f)
    torch.testing.assert_close(dje, want[0])
    torch.testing.assert_close(dse[..., s > 0], want[1][..., s > 0])


@pytest.mark.parametrize("outside", [0.0, 500.0])
def test_penalty_curvature_points_where_the_true_one_does(outside):
    """Gauss-Newton drops one positive term, so it is smaller but shaped alike, and never
    negative -- a step on it cannot climb."""
    d, n = _squeezed(), 9
    basis = build_3d_basis_cubic(n, n, n, CPU)
    ext = torch.full((3,), outside, dtype=torch.float64)

    def penalty(p):
        moved = [
            d[i] + 4.5 * (p[:, 4 * i : 4 * i + 4] @ basis).reshape(3, n, n, n) for i in range(3)
        ]
        return compute_penalty_batched(*moved, 0.07, ext).sum()

    full = torch.autograd.functional.hessian(penalty, torch.zeros(3, 12))
    true = torch.stack([full[i, :, i] for i in range(3)])
    slope, ours = penalty_newton(
        *d, 0.07, ext, basis_differences(basis, (n, n, n)), torch.full((3,), 4.5), [0, 1, 2]
    )
    want = torch.autograd.functional.jacobian(penalty, torch.zeros(3, 12))
    torch.testing.assert_close(slope, want, rtol=1e-3, atol=1e-4)
    r = torch.corrcoef(torch.stack([true.flatten(), ours.flatten()]))[0, 1]
    assert r > 0.99
    assert torch.linalg.eigvalsh(ours).min() > -1e-4 * ours.abs().max()


def test_a_wall_ahead_does_not_eat_the_budget():
    """The penalty is a wall: its curvature is what tells the first step to stop short of
    it. With the gain rule and hard braking, eight steps get to the bottom."""

    def cost(p):
        return ((p - 1.0) ** 2).sum(1) + 1e4 * (p - 0.2).clamp(min=0).pow(4).sum(1)

    def eqs(p):
        over = (p - 0.2).clamp(min=0)
        grad = -2 * (p - 1) - 4e4 * over**3
        return torch.diag_embed(2 + 12e4 * over**2), grad

    p, c, _ = optimize_warp_params_gauss_newton(
        eqs, cost, 2, 3, 5.0, CPU, max_iter=12, stop_rule="freeze",
        lam0=0.01, lam_up=10.0, lam_down=0.2, gain_tolerance=0.01,
    )  # fmt: skip
    grid = torch.linspace(0, 1, 20001)[:, None]
    best = float(grid[cost(grid).argmin()])
    assert torch.allclose(p, torch.full_like(p, best), atol=0.01)


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dims", [[0, 1, 2], [1]])
def test_fused_penalty_step_matches_the_plain_one(device, dims):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA kernels")
    d, n = _squeezed(5).double(), 9
    d[:, 0] *= 0.1  # a patch with nothing past the deadband
    basis = build_3d_basis_cubic(n, n, n, CPU)
    ext, db = torch.full((5,), 3.0, dtype=torch.float64), basis_differences(basis, (n, n, n))
    hw = torch.tensor([4.5, 5.5, 6.5])[dims]
    plain = penalty_newton(*d, 0.07, ext, db.double(), hw.double(), dims)  # float64: no kernel
    d = d.float().to(device)
    fused = penalty_newton(*d, 0.07, ext.to(device), db.to(device), hw.to(device), dims)
    for a, b in zip(plain, fused, strict=True):
        a = a.float()
        torch.testing.assert_close(b.cpu(), a, rtol=1e-4, atol=1e-4 * float(a.abs().max()))
    assert not fused[0][0].any()
    total = compute_penalty_batched(*d, 0.07, ext.to(device))
    want = compute_penalty_batched(*d.double().cpu(), 0.07, ext)
    torch.testing.assert_close(total.cpu().double(), want, rtol=1e-5, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("clip", [None, (20.0, 90.0), (20.0, 90.0, 15.0, 95.0)])
def test_fused_score_step_matches_the_plain_one(device, clip):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA kernels")
    from fastfuncstuff.processing.warp import _gn_accumulate

    g = torch.Generator().manual_seed(1)
    b, side = 5, 14
    v = side**3
    vols = [(100 * torch.rand(30, 30, 30, generator=g)).round() for _ in range(2)]
    vols[1] = (0.6 * vols[0] + 0.5 * vols[1]).round()
    vols.append(torch.rand(30, 30, 30, generator=g) * (torch.arange(30) > 5))
    boxes = [(k, k + side - 1) * 3 for k in range(b)]
    patches = [
        torch.stack([x[lo : hi + 1, lo : hi + 1, lo : hi + 1].reshape(-1) for lo, hi, *_ in boxes])
        for x in vols
    ]
    slope3, bt = torch.randn(3, b, v, generator=g), torch.randn(v, 4, generator=g)
    hw = torch.tensor([4.0, 5.0, 6.0]).view(3, 1, 1)

    def made(dtype, dev):
        c = BatchedIncrementalCorrelation("pearclp", clip, clip, fisher_z=True)
        whole, part = ([t.to(dev, dtype) for t in x] for x in (vols, patches))
        c.precompute_fixed_parts(*whole, boxes, part[0], part[2], part[1])
        return c, part

    plain, part = made(torch.float64, CPU)
    r, grad, weight, curv = plain.evaluate_parts(*part)
    root = curv.sqrt()[:, None]
    res = torch.where(weight > 0, grad / (weight.clamp_min(1e-20) * root), 0.0)
    want = _gn_accumulate(slope3.double(), hw.double(), bt.double(), (1 / root).expand(b, v),
                          weight, res, None, v, None)  # fmt: skip
    fused, part = made(torch.float32, device)
    assert fused.fused(*part)
    torch.testing.assert_close(fused.evaluate(*part).cpu().double(), r, rtol=1e-6, atol=0)
    got = fused.newton_eqs(*part, slope3.to(device), hw.to(device), bt.to(device))
    for x, y in zip(got, (t.double() for t in want), strict=True):
        torch.testing.assert_close(x.cpu().double(), y, rtol=1e-4, atol=1e-5 * float(y.abs().max()))


def test_fir_gaussian_is_afnis():
    """fir_gaussian_load(m=3, dx=1/1.2739), NG 11: worked out by hand from edt_blur.c."""
    from fastfuncstuff.processing.cost import _make_kernel_1d

    sigma = 3 * 0.42466090
    k = _make_kernel_1d("afni", sigma, CPU).double()
    assert k.numel() == 2 * math.ceil(2.5 * sigma) + 1
    assert float(k.sum()) == pytest.approx(1.0)
    cell = [
        math.erf((i + 0.5) / sigma / 2**0.5) - math.erf((i - 0.5) / sigma / 2**0.5)
        for i in range(-4, 5)
    ]
    want = torch.tensor(cell, dtype=torch.float64)
    torch.testing.assert_close(k, want / want.sum(), rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize(
    "lev,final,ball,cfg,want",
    [
        (1, False, False, {}, [(False, "cubic_lite", False)]),
        (2, False, False, {}, [(True, "cubic_lite", False)]),
        (2, False, True, {}, [(True, "cubic_lite", True)]),  # it stays where it was put
        (7, True, False, {"use_quintic": True}, [(False, "quintic_lite", True)]),
        (3, False, False, {"quintic_only": True}, [(False, "quintic_lite", False)]),
        (3, False, True, {"workhard": (0, 4)}, [(False, "cubic_lite", False), (True, "cubic_lite", True)]),
        (3, False, False, {"superhard": (0, 4), "use_lite": False},
         [(False, "cubic", False)] * 2 + [(True, "cubic", True)] * 2),
        (5, False, False, {"workhard": (0, 4)}, [(False, "cubic_lite", False)]),
    ],
)  # fmt: skip
def test_sweeps_follow_iw3d_warpomatic(lev, final, ball, cfg, want):
    from fastfuncstuff.processing.warp import QwarpConfig, _afni_sweeps

    config = QwarpConfig(patch_sweep="afni", ball_constraint=True, **cfg)
    assert _afni_sweeps(config, lev, final, (31, 31, 31), ball)[0] == want


@pytest.mark.parametrize(
    "given,want",
    [(["-workhard:0:4"], (0, 4)), (["-workhard:4"], (0, 4)), (["-workhard"], (0, -1)),
     (["-workhard", "2", "5"], (2, 5)), ([], None)],
)  # fmt: skip
def test_workhard_takes_3dqwarps_spelling(given, want):
    from fastfuncstuff.cli.qwarp import _level_range, parse_args

    args = parse_args(["-base", "b.nii", "-source", "s.nii", *given, "-prefix", "out"])
    assert _level_range(args.workhard) == want and args.prefix == "out"


@pytest.mark.parametrize("low,noneg,want", [(0.0, "off", "pearclp"), (-1.0, "off", "pearson"), (-1.0, "all", "pearclp"), (-1.0, "leftover", "pearclp"), (-9e4, "leftover", "pearson")])  # fmt: skip
def test_negative_values_mean_plain_pearson(monkeypatch, low, noneg, want):
    """3dQwarp drops its clipped correlation when either image has a negative value, and
    says so in one line of its log; -noneg is its way out. "leftover" takes that way only
    where the negatives are a trace, so an image meant to go below zero is left alone."""
    from fastfuncstuff.processing import warp

    seen = []

    def stop(*args, config, **kwargs):
        seen.append(config)
        raise StopIteration

    monkeypatch.setattr(warp, "_compute_support_padding", lambda *a, **k: (0,) * 6)
    monkeypatch.setattr(warp, "_warpomatic", lambda *a, **k: stop(config=next(
        x for x in [*a, *k.values()] if isinstance(x, warp.QwarpConfig))))  # fmt: skip
    vol = torch.rand(24, 24, 24, generator=torch.Generator().manual_seed(0)) * 100
    vol[12, 12, 12] = low
    config = warp.QwarpConfig(verb=0, noneg=noneg, **warp.QWARP_RECIPES["afni"])
    with pytest.raises(StopIteration):
        warp.qwarp(vol, vol.clone(), config=config, device=CPU)
    assert seen[0].cost_method == want
    clip = warp._qwarp_clip(seen[0], vol, torch.ones_like(vol))
    assert (clip is None) == (want == "pearson")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_brain_local_pearson_counts_every_blok(device, sign):
    """3dQwarp divides a patch's bloks by the weight of all bloks, so the penalty keeps its
    say at fine levels; ours divided by the patch's own and the penalty hardly counted."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    from fastfuncstuff.processing.cost_blok_brain import BrainLocalPearson

    g = torch.Generator().manual_seed(0)
    n = 20
    base = 100 * torch.rand(n, n, n, generator=g)
    src = 0.5 * base + 60 * torch.rand(n, n, n, generator=g)
    weight = torch.rand(n, n, n, generator=g)
    weight[:3] = 0
    k, j, i = torch.meshgrid(*[torch.arange(n) // 5] * 3, indexing="ij")
    blok = k * 16 + j * 4 + i

    def whole(y):
        top = under = 0.0
        for q in range(64):
            m = (blok == q) & (weight > 0)
            w, a, b = (v[m].double() for v in (weight, base, y))
            sw = w.sum()
            a, b = a - (w * a).sum() / sw, b - (w * b).sum() / sw
            r = (w * a * b).sum() / ((w * a * a).sum() * (w * b * b).sum()).sqrt()
            z = torch.log((1 + r) / (1 - r))
            top, under = top + sw * z * z.abs(), under + sw
        return -sign * float(top / under)

    r = torch.arange(9)
    at = torch.stack(
        [
            (((s + r)[:, None, None] * n + (s + r)[:, None]) * n + s + r).reshape(-1)
            for s in (1, 7, 10)
        ]
    )
    score = BrainLocalPearson(
        *(t.to(device) for t in (base, src, weight, blok)), 64, at.to(device), sign, False
    )
    y = src.reshape(-1)[at]
    step = 3 * torch.randn(y.shape, generator=g)
    change = score.cost((y + step).to(device)) - score.cost(y.to(device))
    for p in range(3):
        moved = src.clone().reshape(-1)
        moved[at[p]] += step[p]
        assert float(change[p]) == pytest.approx(whole(moved.view(n, n, n)) - whole(src), abs=1e-6)
    row, res = score.newton_rows(y.to(device))
    slope = (
        score.cost((y + 0.01 * step).to(device)) - score.cost((y - 0.01 * step).to(device))
    ) / 0.02
    torch.testing.assert_close(
        -(row * res * step.to(device)).sum(1).double(), slope, rtol=0.02, atol=1e-5
    )


@pytest.mark.parametrize("from_top", [False, True])
def test_waves_keep_3dqwarps_order(from_top):
    """Every patch must run after all earlier patches it overlaps, and never beside one:
    solved in another order the coarse levels end up elsewhere at the same score."""
    from fastfuncstuff.processing.warp import _afni_phases, _afni_waves, _generate_patch_grid_afni

    grid = (1, 110, 3, 97, 2, 71, 31, 31, 25, 15, 15, 12)
    patches = _generate_patch_grid_afni(*grid, reverse=from_top)
    serial = sorted(patches, key=lambda p: (p.gi, p.gj, p.gk) if from_top else (p.gk, p.gj, p.gi))

    def meet(p, q):
        return all(
            min(getattr(p, f"{a}top"), getattr(q, f"{a}top")) > max(getattr(p, f"{a}bot"), getattr(q, f"{a}bot"))
            for a in "ijk"
        )  # fmt: skip

    waves = _afni_waves(patches, from_top)
    when = {id(p): n for n, wave in enumerate(waves) for p in wave}
    assert len(when) == len(patches) and len(waves) < len(patches) / 3
    for n, p in enumerate(serial):
        assert all(when[id(q)] < when[id(p)] for q in serial[:n] if meet(p, q))
    # two patches a side: the rough phases are the serial order itself
    few = _generate_patch_grid_afni(1, 45, 1, 45, 1, 45, 31, 31, 31, 15, 15, 15, reverse=from_top)
    want = sorted(few, key=lambda p: (p.gi, p.gj, p.gk) if from_top else (p.gk, p.gj, p.gi))
    assert [p for ph in _afni_phases(few, from_top) for p in ph] == want


def test_waves_of_a_single_slice_still_wait_for_each_other():
    from fastfuncstuff.processing.warp import _afni_waves, _generate_patch_grid_afni

    patches = _generate_patch_grid_afni(1, 90, 1, 90, 0, 0, 31, 31, 1, 15, 15, 1, reverse=False)
    waves = _afni_waves(patches, False)
    assert 1 < len(waves) < len(patches)


def test_an_initial_warp_goes_on_into_the_padding():
    """Zeros past an edge that moves are a cliff: the penalty took it for a fold (7.5 where
    the match is worth 1.2), and with a total that size it no longer held anything back."""
    from fastfuncstuff.processing.penalty import hexahedron_penalty_energy
    from fastfuncstuff.processing.warp import _crop_padding, _extend_volume_faces, _pad_volume_faces

    shift = torch.full((8, 9, 10), 3.0)
    faces = (2, 1, 0, 3, -1, 4)  # x, y, z; a negative face crops
    out = _extend_volume_faces(shift, faces)
    assert out.shape == _pad_volume_faces(shift, faces).shape == (11, 12, 13)
    zero = torch.zeros_like(out)
    assert not hexahedron_penalty_energy(out, zero, zero).any()
    assert hexahedron_penalty_energy(_pad_volume_faces(shift, faces), zero, zero).sum() > 100
    ramp = torch.arange(10.0).expand(8, 9, 10).contiguous()
    torch.testing.assert_close(
        _crop_padding(_extend_volume_faces(ramp, faces), faces, (8, 9, 10))[1:], ramp[1:]
    )


@pytest.mark.parametrize("device", [*DEVICES, "torch"])
def test_linear_slope_is_the_interpolations_own_derivative(device):
    """3dQwarp's score moves with the interpolation's slope, not with a central difference:
    on unsmoothed EPIs the difference left our fit short at every level."""
    from fastfuncstuff.processing import interp

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    dev = torch.device("cuda" if device == "cuda" else "cpu")
    slope = interp._linear_slope_torch if device == "torch" else interp.linear_slope
    gen = torch.Generator().manual_seed(3)
    vol = torch.rand((7, 8, 9), generator=gen)
    at = [torch.rand((2, 300), generator=gen) * (n - 1) for n in (9, 8, 7)]
    want = []
    for d in range(3):  # exact within a cell: the interpolation is linear along each axis
        lo, hi = ([a.clone() for a in at] for _ in range(2))
        lo[d], hi[d] = at[d].floor(), at[d].floor() + 1
        want.append(interp.batched_trilinear_interpolate(vol, *hi)
                    - interp.batched_trilinear_interpolate(vol, *lo))  # fmt: skip
    got = slope(vol.to(dev), *(a.to(dev) for a in at)).cpu()
    torch.testing.assert_close(got, torch.stack(want), atol=2e-5, rtol=0)
    # on a voxel: towards the next one; past the edge, where the value is held: flat
    on = [torch.tensor([[2.0, 8.0, 12.5]]), torch.tensor([[3.0, 1.0, 1.0]]), torch.tensor([[4.0, 1.0, 1.0]])]
    got = slope(vol.to(dev), *(a.to(dev) for a in on)).cpu()
    assert got[0, 0, 0] == pytest.approx(float(vol[4, 3, 3] - vol[4, 3, 2]), abs=1e-6)
    assert got[0, 0, 1:].abs().max() == 0
