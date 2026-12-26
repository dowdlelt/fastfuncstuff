"""synth: the truth a registration is scored against must itself be right.

Every test here pins a convention whose silent failure would score a correct tool as
wrong (or a wrong one as right): voxel order, transform direction, header-only moves,
inverse exactness, the scorer's units."""

import numpy as np
import pytest
import torch

from fastfuncstuff.synth.acquire import acquire, add_noise
from fastfuncstuff.synth.geometry import Grid, rigid, rotation_matrix
from fastfuncstuff.synth.parents import Parent
from fastfuncstuff.synth.score import (
    jacobian_det,
    linear_error_mm,
    mask_points,
    score_field,
    truth_field,
    truth_matrix,
)
from fastfuncstuff.synth.suites import build_allineate, case_seed, draw_cases
from fastfuncstuff.synth.transforms import Affine, Sinusoid, VelocityField

CPU = torch.device("cpu")


def _oblique_grid(shape=(40, 44, 48), vox=1.5) -> Grid:
    """An oblique, anisotropic-free parent grid: a convention bug that cancels on an
    identity affine does not cancel here."""
    a = np.eye(4)
    a[:3, :3] = rotation_matrix([8.0, -5.0, 12.0]) * vox
    a[:3, 3] = [-30.0, -40.0, -25.0]
    return Grid(a, shape)


def _phantom(grid: Grid, seed: int = 0) -> torch.Tensor:
    """Smooth blobs of varied brightness inside an ellipsoid: structure at several scales."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = grid.shape
    z, y, x = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in (nz, ny, nx)), indexing="ij")
    c = np.array([nx, ny, nz]) / 2
    r = (
        ((x - c[0]) / (0.38 * nx)) ** 2
        + ((y - c[1]) / (0.38 * ny)) ** 2
        + ((z - c[2]) / (0.38 * nz)) ** 2
    )
    img = np.where(r < 1, 0.4, 0.0)
    for _ in range(40):
        p = c + rng.uniform(-0.3, 0.3, 3) * np.array([nx, ny, nz])
        s = rng.uniform(1.5, 4.0)
        img += rng.uniform(0.2, 0.8) * np.exp(
            -((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s)
        )
    img *= r < 1
    return torch.from_numpy(img.astype(np.float32))


def _parent() -> Parent:
    g = _oblique_grid()
    img = _phantom(g)
    return Parent("phantom", img / img.max(), g, img > 0, "0" * 16)


def _pull(src: torch.Tensor, sg: Grid, bg: Grid, m: np.ndarray) -> torch.Tensor:
    ijk = bg.ijk(0, bg.shape[0], CPU, torch.float64)
    s = ijk @ torch.tensor(m[:3, :3]).T + torch.tensor(m[:3, 3])
    g = (s / torch.tensor(sg.nxyz - 1) * 2 - 1).float()[None]
    return torch.nn.functional.grid_sample(src[None, None], g, align_corners=True)[0, 0]


def _r(a, b, m):
    return float(np.corrcoef(a[m].numpy(), b[m].numpy())[0, 1])


def test_truth_matrix_is_the_sharpest_pull_back():
    """A moved, coarser source pulled back through the truth matches the base better than
    through the truth nudged half a voxel along any axis: direction and order are right."""
    par = _parent()
    bg, sg = par.grid.resized(1.5), par.grid.resized(2.0)
    t = rigid([4.0, -6.0, 3.0], [3.0, -2.0, 4.0], par.grid.centre)
    base = acquire(par.image, par.grid, bg, device=CPU)
    src = acquire(par.image, par.grid, sg, Affine(t), device=CPU)
    m = acquire(par.mask.float(), par.grid, bg, device=CPU) > 0.5
    mt = truth_matrix(bg, sg, t)
    best = _r(base, _pull(src, sg, bg, mt), m)
    assert best > 0.97
    for axis in range(3):
        for d in (-0.5, 0.5):
            nudged = mt.copy()
            nudged[axis, 3] += d
            assert _r(base, _pull(src, sg, bg, nudged), m) < best - 0.005


def test_header_move_keeps_the_voxel_truth_and_starts_off_by_the_move():
    """move=header: the data are aligned, so the truth is the grids' own map, and the
    header pose the tool starts from is wrong by exactly the move (a pure 6 mm shift)."""
    par = _parent()
    p = dict(move="header", rot=0.0, shift=6.0, base_dxyz="1.5", src_dxyz="2", slab=1.0,
             slab_offset=0.0, contrast="none", bias=0.0, noise=0.0, noise_kind="gaussian")  # fmt: skip
    pair = build_allineate(par, p, seed=3, device=CPU)
    np.testing.assert_allclose(pair.truth, truth_matrix(pair.base_grid, pair.source_grid, None))
    err = linear_error_mm(pair.start, pair.truth, pair.source_grid, mask_points(pair.mask))
    np.testing.assert_allclose(err, 6.0, atol=1e-5)  # a file's header is float32


def test_linear_error_is_in_source_millimetres():
    g = Grid(np.diag([2.0, 2.0, 3.0, 1.0]), (10, 10, 10))
    m = np.eye(4)
    shifted = m.copy()
    shifted[2, 3] = 1.0  # one voxel along k
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_allclose(linear_error_mm(shifted, m, g, pts), [3.0, 3.0])


def test_inverses_are_exact():
    par = _parent()
    rng = np.random.default_rng(0)
    p = torch.tensor(par.grid.world(rng.uniform(0, 1, (5000, 3)) * (par.grid.nxyz - 1)))
    s = Sinusoid(4.0, 30.0, par.grid.centre, (0.1, 0.2, 0.3), rotation_matrix([20.0, 10.0, 0.0]))
    assert (s.forward(s.inverse(p)) - p).norm(dim=1).max() < 1e-9
    lo = par.grid.world(np.zeros(3))
    hi = par.grid.world(par.grid.nxyz - 1)
    v = VelocityField(2.0, 12.0, np.minimum(lo, hi), np.maximum(lo, hi), seed=5)
    assert (v.forward(v.inverse(p)) - p).norm(dim=1).max() < 1e-9
    rms = float((v.forward(p) - p).norm(dim=1).pow(2).mean().sqrt())
    assert 1.0 < rms < 3.0  # stated over the box core; sampled here over the whole grid


def test_truth_field_of_a_shift_is_minus_the_shift_in_voxels():
    """Source acquired through T = +t: each base voxel's tissue is found at -t, so the
    pull field is -t in voxels (x first, on the (z, y, x) grid)."""
    g = Grid(np.diag([2.0, 2.0, 4.0, 1.0]), (6, 7, 8))
    t = np.eye(4)
    t[:3, 3] = [2.0, -4.0, 8.0]
    f = truth_field(Affine(t), g)
    for c, want in enumerate([-1.0, 2.0, -2.0]):
        torch.testing.assert_close(f[c], torch.full(g.shape, want))


def test_score_field_known_answers():
    g = Grid(np.diag([2.0, 2.0, 2.0, 1.0]), (12, 12, 12))
    rng = np.random.default_rng(1)
    truth = torch.from_numpy(rng.normal(0, 1, (3, 12, 12, 12)).astype(np.float32))
    mask = torch.zeros(g.shape, dtype=torch.bool)
    mask[3:9, 3:9, 3:9] = True
    exact = score_field(truth, truth, mask, g)
    assert (
        exact["epe_mean_mm"] == 0 and exact["recovered"] == 1 and exact["slope"] == pytest.approx(1)
    )
    assert score_field(torch.zeros_like(truth), truth, mask, g)["recovered"] == pytest.approx(0)
    assert score_field(0.5 * truth, truth, mask, g)["slope"] == pytest.approx(0.5)


def test_jacobian_of_a_uniform_expansion():
    n = 10
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float64),) * 3, indexing="ij")
    field = 0.1 * torch.stack((x - 4.5, y - 4.5, z - 4.5)).float()
    torch.testing.assert_close(
        jacobian_det(field), torch.full((n, n, n), 1.1**3, dtype=torch.float64)
    )


def test_acquire_box_average_is_symmetric_and_zero_outside():
    """Same grid, no move: every voxel is averaged over its box like any moved image is,
    so a constant stays constant; past the parent's field of view it is zero."""
    g = Grid(np.eye(4), (8, 8, 8))
    out = acquire(torch.ones(g.shape), g, g, device=CPU)
    torch.testing.assert_close(out[2:6, 2:6, 2:6], torch.ones(4, 4, 4))
    far = Affine(rigid([0, 0, 0], [100.0, 0, 0], [0, 0, 0]))
    assert acquire(torch.ones(g.shape), g, g, far, device=CPU).abs().max() == 0


def test_cases_and_noise_replay_from_the_recipe():
    axes = {"a": [1, 2, 3], "b": ["x", "y"]}
    assert draw_cases(axes, 3, seed=4) == draw_cases(axes, 3, seed=4)
    assert len(draw_cases(axes, None, seed=0)) == 6
    assert case_seed("s", {"a": 1, "b": "x"}, 0) == case_seed("s", {"b": "x", "a": 1}, 0)
    img = torch.zeros(4, 4, 4)
    torch.testing.assert_close(add_noise(img, 0.1, 1.0, 9), add_noise(img, 0.1, 1.0, 9))


def test_allineate_recovers_a_known_rigid_move():
    """End to end through the CLI's own config: a 6-degree, 5 mm move of an oblique
    phantom onto a coarser grid comes back to well under a voxel."""
    from fastfuncstuff.synth.suites import run_arm

    par = _parent()
    p = dict(move="data", rot=6.0, shift=5.0, base_dxyz="1.5", src_dxyz="2", slab=1.0,
             slab_offset=0.0, contrast="none", bias=0.0, noise=0.01, noise_kind="gaussian")  # fmt: skip
    pair = build_allineate(par, p, seed=11, device=CPU)
    m, _ = run_arm("allineate", "allineate", "-rigid", pair, CPU)
    assert m["start_mean_mm"] > 4
    assert m["err_p95_mm"] < 0.3


def test_equivariance_moves_only_the_header_by_the_stated_amount():
    """A moved real pair keeps its voxels, and the pose it hands the tool differs from the
    unmoved pair's by exactly the move: the baseline stays the right answer."""
    from fastfuncstuff.synth.suites import RealPair, build_equivariance

    base = _parent()
    g = base.grid.resized(2.0)
    src = acquire(base.image, base.grid, g, device=CPU)
    smask = acquire(base.mask.float(), base.grid, g, device=CPU) > 0.5
    rp = RealPair(base, Parent("src", src, g, smask, "1" * 16))
    still = build_equivariance(rp, {"rot": 0.0, "shift": 0.0, "noise": 0.0}, 1, CPU)
    moved = build_equivariance(rp, {"rot": 0.0, "shift": 7.0, "noise": 0.0}, 1, CPU)
    torch.testing.assert_close(still.source, moved.source)
    err = linear_error_mm(moved.start, still.start, g, mask_points(still.mask))
    np.testing.assert_allclose(err, 7.0, atol=1e-5)  # a file's header is float32


def test_a_label_map_beside_a_stripped_parent_is_not_its_brain_mask(tmp_path):
    """NIREP16 ships <stem>_seg as cortical labels (half the brain). Taken as the brain
    mask it confined contrast changes and warp scoring to the cortex."""
    import nibabel as nib

    from fastfuncstuff.synth.parents import load_parent

    img = np.zeros((20, 20, 20), dtype=np.float32)
    img[4:16, 4:16, 4:16] = 1.0
    labels = np.zeros_like(img)
    labels[4:16, 4:16, 4:7] = 3  # a "cortical" label on one face only
    nib.save(nib.Nifti1Image(img, np.eye(4)), tmp_path / "t1.nii.gz")
    nib.save(nib.Nifti1Image(labels, np.eye(4)), tmp_path / "t1_seg.nii.gz")
    par = load_parent(tmp_path / "t1.nii.gz")
    assert int(par.mask.sum()) == 12**3


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = a.argsort().argsort().double()
    rb = b.argsort().argsort().double()
    return float(torch.corrcoef(torch.stack((ra, rb)))[0, 1])


def test_histogram_maps_keep_or_reverse_order_as_stated():
    from fastfuncstuff.synth.acquire import recontrast

    par = _parent()
    m = par.mask
    u = par.image
    for spec in ("gamma:0.5", "equalize", "flat:0.3"):
        assert _spearman(recontrast(u, m, spec, 1.0)[m], u[m]) > 0.99, spec
    assert _spearman(recontrast(u, m, "invert", 1.0)[m], u[m]) < -0.99
    q = recontrast(u, m, "quant:5", 1.0, "measured")
    assert torch.unique(q).numel() <= 5
    shifted = recontrast(u, m, "shift:0.3", 1.0, "measured")
    assert float(shifted[~m].min()) == pytest.approx(0.3)  # zero is no longer "outside"


def test_measured_terms_act_after_the_noise():
    """clip saturates the measured signal: nothing the noise added gets above it."""
    par = _parent()
    p = dict(move="data", rot=0.0, shift=0.0, base_dxyz="1.5", src_dxyz="2", slab=1.0,
             slab_plane="axial", slab_offset=0.0, contrast="clip:0.5", bias=0.0, noise=0.2,
             noise_kind="gaussian")  # fmt: skip
    pair = build_allineate(par, p, seed=2, device=CPU)
    from fastfuncstuff.synth.acquire import robust_scale

    clean_base = acquire(par.image, par.grid, pair.base_grid, device=CPU)
    scale = robust_scale(clean_base, pair.mask)
    assert float(pair.source.max()) <= 0.5 * scale + 1e-6


def test_sections_crop_the_anatomical_plane_whatever_the_orientation():
    """A sagittally acquired grid (k along world x): the sagittal crop thins k, the axial
    crop thins whichever axis runs along world z."""
    a = np.zeros((4, 4))
    a[0, 2], a[1, 0], a[2, 1], a[3, 3] = 1.0, 1.0, 1.0, 1.0  # i->y, j->z, k->x
    g = Grid(a, (40, 50, 60))  # nz (k), ny (j), nx (i)
    assert g.section("sagittal", 0.25).shape == (10, 50, 60)
    assert g.section("axial", 0.5).shape == (40, 25, 60)
    assert g.section("coronal+axial", 0.5).shape == (40, 25, 30)


def test_truth_is_sharpest_for_a_double_oblique_slab():
    par = _parent()
    p = dict(move="data", rot=5.0, shift=3.0, base_dxyz="1.5", src_dxyz="2", oblique="20:15",
             slab=0.6, slab_plane="axial", slab_offset=0.1, contrast="none", bias=0.0, noise=0.0, noise_kind="gaussian")  # fmt: skip
    pair = build_allineate(par, p, seed=4, device=CPU)
    a = np.asarray(pair.source_header["affine"])[:3, :3]
    assert abs(a[0, 1]) + abs(a[1, 2]) + abs(a[2, 0]) > 0.1  # the header is oblique
    covered = _pull(pair.source, pair.source_grid, pair.base_grid, pair.truth) != 0
    m = pair.mask & covered
    best = _r(pair.base, _pull(pair.source, pair.source_grid, pair.base_grid, pair.truth), m)
    for axis in range(3):
        nudged = pair.truth.copy()
        nudged[axis, 3] += 0.5
        assert _r(pair.base, _pull(pair.source, pair.source_grid, pair.base_grid, nudged), m) < best


def test_cases_rerun_reproduces_a_saved_failure(tmp_path):
    """The regression set is only worth keeping if a saved row rebuilds to the same pair
    and the same answer: run a preset, rerun its rows through -cases, compare."""
    import csv

    import nibabel as nib

    from fastfuncstuff.cli.synthbench import main

    par = _parent()
    img = nib.Nifti1Image(par.image.numpy().transpose(2, 1, 0).astype(np.float32), par.grid.affine)
    nib.save(img, tmp_path / "ph.nii.gz")
    nib.save(nib.Nifti1Image(par.mask.numpy().transpose(2, 1, 0).astype(np.uint8),
                             par.grid.affine), tmp_path / "ph_brainmask.nii.gz")  # fmt: skip
    first, again = tmp_path / "first.tsv", tmp_path / "again.tsv"
    common = ["-parent", str(tmp_path / "ph.nii.gz"), "-device", "cpu", "-verb", "0"]
    arm = ["-arm", "lpc", "allineate -rigid -cost lpc -onepass"]
    assert (
        main(["-preset", "epi_t1_hard", "-n", "2", "-seed", "5", *arm, *common, "-out", str(first)])
        == 0
    )
    assert main(["-cases", str(first), *common, "-out", str(again)]) == 0

    def rows(p):
        with open(p, newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    a, b = rows(first), rows(again)
    assert len(a) == 2 and len(b) == 2
    assert all(r["contrast"].startswith("epi") for r in a)  # the preset reached the axes
    for ra, rb in zip(a, b, strict=True):
        assert {k: ra[k] for k in ("seed", "oblique", "slab", "contrast", "arm")} == {
            k: rb[k] for k in ("seed", "oblique", "slab", "contrast", "arm")
        }
        assert abs(float(ra["err_mean_mm"]) - float(rb["err_mean_mm"])) < 1e-3


def test_widen_at_bound_reaches_a_rotation_past_the_default_range():
    """A 45 degree start pins the fit at the +-30 bound; -widen_at_bound refits at +-45 and
    lands it. Inside the range the flag must change nothing (it never fires)."""
    from fastfuncstuff.synth.adapters import fit_allineate

    par = _parent()
    base = dict(move="data", shift=5.0, base_dxyz="1.5", src_dxyz="2", oblique="0:0", slab=1.0,
                slab_plane="axial", slab_offset=0.0, contrast="none", bias=0.0, noise=0.01,
                noise_kind="gaussian")  # fmt: skip

    def p95(pair, args):
        m = fit_allineate(pair.base, pair.base_header, pair.source, pair.source_header, args, CPU)
        pts = mask_points(pair.mask)
        return float(np.percentile(linear_error_mm(m, pair.truth, pair.source_grid, pts), 95))

    far = build_allineate(par, {**base, "rot": 45.0}, seed=1, device=CPU)
    assert p95(far, "-rigid -cost lpa") > 2.0
    assert p95(far, "-rigid -cost lpa -widen_at_bound") < 0.3
    near = build_allineate(par, {**base, "rot": 10.0}, seed=1, device=CPU)
    assert p95(near, "-rigid -cost lpa") == p95(near, "-rigid -cost lpa -widen_at_bound")


def _head_parent() -> Parent:
    """The phantom brain inside a bone shell and a scalp shell, with SPM-ordered classes,
    and a T1 whose scalp is bright (fat) the way a real unstripped T1's is."""
    g = _oblique_grid()
    brain_img = _phantom(g)
    nz, ny, nx = g.shape
    z, y, x = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in (nz, ny, nx)), indexing="ij")
    c = np.array([nx, ny, nz]) / 2
    r = np.sqrt(
        sum(
            ((v - cc) / (0.38 * n)) ** 2
            for v, cc, n in zip((x, y, z), c, (nx, ny, nz), strict=True)
        )
    )
    brain, bone, scalp = r < 1, (r >= 1) & (r < 1.15), (r >= 1.15) & (r < 1.3)
    cls = np.zeros((6, nz, ny, nx), np.float32)
    cls[0][brain] = 1.0  # all brain as GM: the test is about what lies outside it
    cls[3][bone], cls[4][scalp] = 1.0, 1.0
    cls[5][~(brain | bone | scalp)] = 1.0
    img = brain_img / brain_img.max() + torch.from_numpy(
        np.where(scalp, 0.9, 0.0).astype(np.float32)
    )
    return Parent("head", img, g, torch.from_numpy(brain), "1" * 16, classes=torch.from_numpy(cls))


def _shells(pair):
    """The base grid's bone and scalp shells, by pulling the head parent's classes."""
    par = _head_parent()
    pull = lambda k: acquire(par.classes[k], par.grid, pair.base_grid, device=CPU) > 0.99  # noqa: E731
    return pull(3), pull(4)


def test_an_epi_from_a_head_shows_scalp_and_hides_bone_and_fat():
    """With tissue classes the EPI-like source has the head an EPI shows outside the brain:
    scalp moderate (not the T1's bright fat), bone near dark. Without classes it would be
    the T1's own scalp, a positive edge no EPI has."""
    par = _head_parent()
    p = dict(move="data", rot=0.0, shift=0.0, base_dxyz="1.5", src_dxyz="1.5", slab=1.0,
             slab_plane="axial", slab_offset=0.0, contrast="epi", bias=0.0, noise=0.0,
             noise_kind="gaussian")  # fmt: skip
    pair = build_allineate(par, p, seed=1, device=CPU)
    bone, scalp = _shells(pair)
    # No measured terms or noise: the source is in the parent's units.
    assert float(pair.source[scalp].mean()) == pytest.approx(0.35, abs=0.02)
    assert float(pair.source[bone].mean()) == pytest.approx(0.08, abs=0.02)
    assert float(pair.base[scalp].mean()) > 0.85


def test_base_noise_and_strip_act_on_the_base_alone():
    par = _head_parent()
    p = dict(move="data", rot=0.0, shift=0.0, base_dxyz="1.5", src_dxyz="1.5", slab=1.0,
             slab_plane="axial", slab_offset=0.0, contrast="epi", bias=0.0, noise=0.2,
             noise_kind="gaussian", base_noise="0", base_strip="yes")  # fmt: skip
    pair = build_allineate(par, p, seed=1, device=CPU)
    clean = acquire(par.image, par.grid, pair.base_grid, device=CPU)
    inside = acquire(par.mask.float(), par.grid, pair.base_grid, device=CPU)
    torch.testing.assert_close(pair.base, clean * inside)
    _, scalp = _shells(pair)
    assert float(pair.base[scalp].abs().max()) == 0.0
    assert float(pair.source[scalp].std()) > 0.1  # the source kept its noise


def test_base_mask_at_brain_hands_the_tool_the_pairs_brain(monkeypatch):
    """An arm's '-base_mask @brain' reaches allineate as the pair's own mask; without a
    mask to give it is an error, not a silent unmasked fit."""
    import importlib

    from fastfuncstuff.synth import adapters

    alli = importlib.import_module("fastfuncstuff.processing.allineate")

    par = _parent()
    p = dict(move="data", rot=0.0, shift=0.0, base_dxyz="1.5", src_dxyz="2", slab=1.0,
             slab_plane="axial", slab_offset=0.0, contrast="none", bias=0.0, noise=0.0,
             noise_kind="gaussian")  # fmt: skip
    pair = build_allineate(par, p, seed=2, device=CPU)
    seen = {}

    def fake(base, source, config, **kw):
        seen["mask"] = config.base_mask
        return torch.eye(4), base

    monkeypatch.setattr(alli, "allineate", fake)
    args = "-rigid -cost lpa -base_mask @brain"
    adapters.fit_allineate(pair.base, pair.base_header, pair.source, pair.source_header, args,
                           CPU, brain=pair.mask)  # fmt: skip
    torch.testing.assert_close(seen["mask"], pair.mask.float())
    with pytest.raises(ValueError, match="@brain"):
        adapters.fit_allineate(pair.base, pair.base_header, pair.source, pair.source_header,
                               args, CPU)  # fmt: skip


def test_epi_flattening_shrinks_tissue_contrast_and_keeps_its_mean():
    """epi:f pulls the EPI tissue levels toward their brain mean (real EPI means are far
    flatter than the CSF > GM > WM levels); epi:0 must be the old contrast exactly, so
    existing recipes replay unchanged."""
    from fastfuncstuff.synth.acquire import recontrast

    u = torch.tensor([0.0, 1.0, 0.6, 0.2, 1.0, 0.6]).view(1, 1, 6)  # WM, GM, CSF-like
    m = torch.tensor([0, 1, 1, 1, 1, 1], dtype=torch.float32).view(1, 1, 6)
    plain = recontrast(u, m, "epi", 1.0)
    assert torch.equal(recontrast(u, m, "epi:0", 1.0), plain)
    flat = recontrast(u, m, "epi:0.8", 1.0)
    inside = m.bool()
    gap = lambda x: float(x[inside].max() - x[inside].min())  # noqa: E731
    assert abs(gap(flat) - 0.2 * gap(plain)) < 1e-6
    assert abs(float(flat[inside].mean() - plain[inside].mean())) < 1e-6
    assert float(flat[~inside]) == float(plain[~inside])  # outside the brain untouched


def test_epi_distortion_peaks_at_the_stated_shift_below_and_spares_the_top():
    """-distort is the largest displacement any brain voxel sees, the field sits at the
    inferior frontal and temporal regions (superior tissue is untouched), and the rigid
    truth is the undistorted pose. Old recipes (distort 0) draw nothing extra."""
    import fastfuncstuff.synth.suites as S

    g = _oblique_grid(vox=3.5)  # brain-sized (~150 mm): the bumps are 12-16 mm wide
    img = _phantom(g)
    par = Parent("phantom", img / img.max(), g, img > 0, "0" * 16)
    p = dict(move="data", rot=6.0, shift=5.0, base_dxyz="3.5", src_dxyz="3", slab=1.0,
             slab_offset=0.0, contrast="none", bias=0.0, noise=0.0, noise_kind="gaussian")  # fmt: skip
    plain = build_allineate(par, p, seed=11, device=CPU)
    bent = build_allineate(par, {**p, "distort": 4.0}, seed=11, device=CPU)
    np.testing.assert_array_equal(np.asarray(plain.truth), np.asarray(bent.truth))

    sg = bent.source_grid
    # A hollow shell: the frontal bump's centre falls in the cavity, as a sinus sits
    # outside the brain, so the bump's own peak (4 here) is not what the tissue sees.
    nz_, ny_, nx_ = g.shape
    z, y, x = np.meshgrid(*(np.arange(n) - n / 2 for n in (nz_, ny_, nx_)), indexing="ij")
    r = np.sqrt((x / (0.38 * nx_)) ** 2 + (y / (0.38 * ny_)) ** 2 + (z / (0.38 * nz_)) ** 2)
    shell = Parent("shell", par.image, g, torch.from_numpy((r > 0.9) & (r < 1)), "1" * 16)
    for parent in (par, shell):
        xf = S._epi_distortion(parent, sg, np.eye(4), {"distort": 4.0}, np.random.default_rng(0))
        kji = torch.nonzero(parent.mask).double().numpy()
        d = xf.field(torch.as_tensor(parent.grid.world(kji[:, ::-1]))).abs()
        assert abs(float(d.max()) - 4.0) < 0.02, parent.name

    nz, ny, nx = sg.shape
    k, j, i = np.meshgrid(*(np.arange(n) for n in (nz, ny, nx)), indexing="ij")
    wz = (np.stack((i, j, k, np.ones_like(i)), -1) @ sg.affine.T)[..., 2]
    lo, hi = np.percentile(wz[plain.source.numpy() > 0], [0, 100])
    diff = (bent.source - plain.source).abs().numpy()
    assert diff[wz > lo + 0.6 * (hi - lo)].max() < 0.01
    assert diff[wz < lo + 0.4 * (hi - lo)].max() > 0.05


def test_a_case_in_memory_has_the_header_of_its_saved_file(tmp_path):
    """Rounding the header by 3e-6 mm moved a thin slab's fit by 8 mm: the bench and the
    command must be given the same numbers."""
    from fastfuncstuff.processing.io import load_image, save_image

    tilt = rigid([6.1, 7.4, 9.3], [1 / 3, -2 / 3, 1 / 7], [0, 0, 0])
    grid = Grid(tilt @ np.diag([0.9, 0.9, 1.1, 1.0]), (4, 5, 6))
    for claimed in (None, rigid([1, 2, 3], [0.1, 0.2, 0.3], [0, 0, 0]) @ grid.affine):
        header = grid.header(claimed)
        save_image(torch.ones(grid.shape), tmp_path / "x.nii.gz", header_info=header)
        _, read = load_image(tmp_path / "x.nii.gz")
        np.testing.assert_array_equal(read["affine"], header["affine"])
