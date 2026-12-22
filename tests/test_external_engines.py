"""Other programs as engines: what they report must land in our convention.

Each fit is of a known movement, on an oblique grid with unequal voxels: a wrong frame,
sign or centre shows up as millimetres. Tests for a program this machine lacks are skipped.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastfuncstuff import external as ext
from fastfuncstuff.processing.affine import apply_affine_interp, dicom_matrix_to_voxel
from fastfuncstuff.processing.ffs_moco import afni_motion_to_dicom_matrix

SHAPE = (30, 44, 40)  # z y x
CPU = torch.device("cpu")


def needs(engine):
    return pytest.mark.skipif(ext.locate(engine) is None, reason=f"{engine} is not installed")


def on_blobs(engines):
    """Those that can align the synthetic head. SynthMorph looks for brain anatomy: 3.5 mm off
    on the blobs, 1.2 mm on a brain, so it has its own tests below."""
    return [e for e in engines if e != "synthmorph"]


def oblique_affine(shift=(0.0, 0.0, 0.0)):
    a, b = np.deg2rad(20), np.deg2rad(-8)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = rx @ rz @ np.diag([-3.0, 3.0, 3.5])
    m[:3, 3] = np.array([58.0, -70.0, -30.0]) + shift
    return m


@pytest.fixture(scope="module")
def head():
    """A blobby head: smooth outline, structure inside, dark outside."""
    rng = np.random.default_rng(3)
    z, y, x = np.meshgrid(*(np.linspace(-1, 1, n) for n in SHAPE), indexing="ij")
    vol = 600.0 / (
        1 + np.exp(18 * (np.sqrt((x / 0.72) ** 2 + (y / 0.8) ** 2 + (z / 0.75) ** 2) - 1))
    )
    for _ in range(40):
        c, w = rng.uniform(-0.55, 0.55, 3), rng.uniform(0.08, 0.2)
        vol += (
            rng.uniform(-260, 260)
            * np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * w**2))
            * (vol > 100)
        )
    return torch.as_tensor(np.clip(vol, 0, None), dtype=torch.float32)


def moved(vol, matrix, affine, source_affine=None):
    """The image a head at ``matrix`` (base -> source) gives, on the source grid."""
    inv = np.linalg.inv(matrix)
    sa = affine if source_affine is None else source_affine
    vox = dicom_matrix_to_voxel(torch.as_tensor(inv), sa, affine).to(torch.float32)
    return apply_affine_interp(vol, vox, "wsinc5").clamp_min(0)


def worst_mm(got, want, affine):
    """Largest disagreement over the head, mm."""
    from fastfuncstuff.io.dsetinfo import cardinal_affine

    ijk = np.array([[i, j, k, 1] for i in (8, 32) for j in (8, 36) for k in (6, 24)], float)
    xyz = np.diag([-1.0, -1, 1, 1]) @ cardinal_affine(affine) @ ijk.T
    return float(np.linalg.norm(((got - want) @ xyz)[:3], axis=0).max())


POSES = [[0, 0, 0, 0, 0, 0], [1.2, -0.8, 0.5, 0.6, -0.4, 0.9], [-1.5, 1.0, 0.7, -0.8, 1.1, -0.3]]


@pytest.mark.parametrize("external_base", [False, True])
@pytest.mark.parametrize("engine", [pytest.param(e, marks=needs(e)) for e in ext.MOTION_ENGINES])
def test_motion_comes_back_as_the_matrices_that_made_it(engine, external_base, head):
    aff = oblique_affine()
    want = [afni_motion_to_dicom_matrix(np.array(p), aff, SHAPE) for p in POSES]
    series = torch.stack([moved(head, m, aff) for m in want])
    base = head if external_base else 0
    got = ext.estimate_motion(engine, series, aff, base, threads=1, verb=0)
    assert max(worst_mm(g, w, aff) for g, w in zip(got, want, strict=True)) < 0.15


@pytest.mark.slow  # 3dAllineate 19s, niimath 23s, fireants 11s on one thread
@pytest.mark.parametrize(
    "engine", [pytest.param(e, marks=needs(e)) for e in on_blobs(ext.LINEAR_ENGINES)]
)
def test_a_rigid_fit_across_two_grids_recovers_the_pose(engine, head):
    aff, saff = oblique_affine(), oblique_affine((4.0, -3.0, 2.0))
    want = afni_motion_to_dicom_matrix(np.array([2.0, -1.5, 1.0, 1.5, -2.0, 1.0]), aff, SHAPE)
    source = moved(head, want, aff, saff)
    kw = {"cost": "ls"} if engine == "3dAllineate" else {}
    got = ext.estimate_linear(engine, head, source, aff, saff, threads=1, device=CPU, verb=0, **kw)
    assert worst_mm(got, want, aff) < 0.6  # a sixth of a voxel


@pytest.mark.slow  # ants 18s, fireants 12s, 3dQwarp 4s on one thread
@pytest.mark.parametrize(
    "engine", [pytest.param(e, marks=needs(e)) for e in on_blobs(ext.WARP_ENGINES)]
)
def test_a_warp_is_read_back_in_our_layout(engine, head, tmp_path):
    from fastfuncstuff.cli.nwarp import main as nwarp
    from fastfuncstuff.processing.io import load_image

    aff = oblique_affine()
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float32) for n in SHAPE), indexing="ij")
    bump = 1.4 * torch.exp(-((x - 20) ** 2 + (y - 24) ** 2 + (z - 15) ** 2) / (2 * 7.0**2))
    grid = torch.stack([2 * (x / (SHAPE[2] - 1)) - 1, 2 * ((y + bump) / (SHAPE[1] - 1)) - 1,
                        2 * (z / (SHAPE[0] - 1)) - 1], -1)  # fmt: skip
    source = torch.nn.functional.grid_sample(
        head[None, None], grid[None], mode="bilinear", align_corners=True)[0, 0]  # fmt: skip
    warp = tmp_path / "w_WARP.nii.gz"
    opts = (
        "-t SyN[0.2,3,0] -c [30x15,1e-5,10] -f 2x1 -s 1x0vox".split() if engine == "ants" else None
    )
    ext.estimate_warp(engine, head, source, aff, warp, opts=opts, device=CPU, verb=0)
    ext.write_plain(source, tmp_path / "s.nii", aff)
    ext.write_plain(head, tmp_path / "b.nii", aff)
    nwarp(["-nwarp", str(warp), "-source", str(tmp_path / "s.nii"), "-master",
           str(tmp_path / "b.nii"), "-prefix", str(tmp_path / "o.nii"), "-device", "cpu",
           "-verb", "0"])  # fmt: skip
    out, _ = load_image(tmp_path / "o.nii")
    inner = (slice(5, -5),) * 3
    before = (source - head)[inner].square().mean().sqrt()
    after = (out.reshape(SHAPE) - head)[inner].square().mean().sqrt()
    assert after < 0.6 * before  # 3dQwarp leaves 0.53; the SyNs far less; a sign error adds


def test_a_freesurfer_matrix_is_inverted_into_ours(tmp_path):
    """An .lta moves the source onto the base; ours reads base -> source."""
    from fastfuncstuff.io.dsetinfo import cardinal_affine

    aff, saff = oblique_affine(), oblique_affine((4.0, -3.0, 2.0))
    m = np.eye(4)
    m[:3, :3] = [[0.99, -0.1, 0.02], [0.1, 0.98, 0.05], [-0.03, -0.04, 1.02]]
    m[:3, 3] = [3.0, -7.0, 11.0]
    lta = tmp_path / "a.lta"
    rows = "\n".join(" ".join(f"{v:.12e}" for v in r) for r in m)
    lta.write_text(
        f"type      = 1 # LINEAR_RAS_TO_RAS\nnxforms   = 1\n1 4 4\n{rows}\nsrc volume info\n"
    )
    got = ext.lta_to_aff12(lta, aff, saff)
    ijk = np.array([7.0, 11.0, 5.0, 1.0])  # a source voxel, and the base point it moves to
    there = np.linalg.inv(aff) @ m @ saff @ ijk
    flip = np.diag([-1.0, -1, 1, 1])
    np.testing.assert_allclose(
        got @ flip @ cardinal_affine(aff) @ there, flip @ cardinal_affine(saff) @ ijk, atol=1e-6
    )
    lta.write_text(lta.read_text().replace("= 1 #", "= 0 #"))  # voxel to voxel
    with pytest.raises(ValueError, match="type 0"):
        ext.lta_to_aff12(lta, aff, saff)


@pytest.mark.parametrize("shape", [(5, 6, 4, 3), (5, 6, 4, 1, 3)])
def test_a_synthmorph_warp_is_read_in_either_layout(shape, tmp_path):
    """RAS shifts to DICOM ones: x and y change sign. It writes a .nii as 5-D."""
    import nibabel as nib

    d = np.random.default_rng(0).normal(size=(5, 6, 4, 3)).astype(np.float32)
    aff = oblique_affine()
    nib.save(nib.Nifti1Image(d.reshape(shape), np.eye(4)), str(tmp_path / "f.nii"))
    ext._ras_to_afni_warp(tmp_path / "f.nii", tmp_path / "w.nii", aff)
    out = nib.Nifti1Image.from_filename(str(tmp_path / "w.nii"))
    np.testing.assert_allclose(np.asarray(out.dataobj), d * [-1, -1, 1], rtol=1e-6)
    np.testing.assert_allclose(out.affine, aff, atol=1e-5)


@pytest.mark.slow  # 84s on one thread
@needs("synthmorph")
def test_synthmorph_recovers_the_pose_of_a_real_brain():
    import nibabel as nib

    from fastfuncstuff.site_config import MNI_TEMPLATE, find_afni_file

    path = find_afni_file(MNI_TEMPLATE)
    if path is None:
        pytest.skip("no MNI template here")
    t1 = np.asarray(nib.Nifti1Image.from_filename(str(path)).dataobj[..., 0], np.float32).squeeze()
    # 3 mm voxels under a tilted header whose x axis runs the other way
    brain = torch.nn.functional.interpolate(
        torch.as_tensor(t1.T.copy())[None, None], size=(64, 76, 64), mode="trilinear"
    )[0, 0].flip(2)
    tilt = oblique_affine()[:3, :3]
    aff = np.eye(4)
    aff[:3, :3] = 3.0 * tilt / np.linalg.norm(tilt, axis=0)
    aff[:3, 3] = -aff[:3, :3] @ [31.5, 37.5, 31.5]
    saff = aff.copy()
    saff[:3, 3] += [4.0, -3.0, 2.0]
    pose = np.array([2.0, -1.5, 1.0, 1.5, -2.0, 1.0])
    want = afni_motion_to_dicom_matrix(pose, aff, tuple(brain.shape))
    source = moved(brain, want, aff, saff)
    got = ext.estimate_linear("synthmorph", brain, source, aff, saff, threads=1, verb=0)
    assert worst_mm(np.eye(4), want, aff) > 7
    assert worst_mm(got, want, aff) < 2.0  # measured 1.23: its own precision, not ours


def test_a_synthmorph_warp_lands_on_a_tilted_dataset(head, tmp_path, monkeypatch):
    """The program replaced by one that reports a known shift of the images it was handed."""
    import nibabel as nib

    from fastfuncstuff.cli.nwarp import main as nwarp

    aff = oblique_affine()

    def fake(cmd, cwd, threads, verb=1):
        base = nib.Nifti1Image.from_filename(str(cmd[-1]))
        step = base.affine[:3, 1]  # one voxel along y, in the RAS mm of that image
        field = np.broadcast_to(step.astype(np.float32), (*base.shape, 3))[:, :, :, None]
        nib.save(nib.Nifti1Image(field, base.affine), str(cmd[cmd.index("-t") + 1]))
        return ""

    monkeypatch.setattr(ext, "run_program", fake)
    monkeypatch.setattr(ext, "require", lambda e: "mri_synthmorph")
    source = torch.roll(head, 1, 1)
    ext.estimate_warp("synthmorph", head, source, aff, tmp_path / "w_WARP.nii", verb=0)
    ext.write_plain(source, tmp_path / "s.nii", aff)
    nwarp(["-nwarp", str(tmp_path / "w_WARP.nii"), "-source", str(tmp_path / "s.nii"), "-master",
           str(tmp_path / "s.nii"), "-prefix", str(tmp_path / "o.nii"), "-interp", "linear",
           "-device", "cpu", "-verb", "0"])  # fmt: skip
    out = np.asarray(nib.Nifti1Image.from_filename(str(tmp_path / "o.nii")).dataobj).squeeze().T
    inner = (slice(4, -4),) * 3
    np.testing.assert_allclose(out[inner], head.numpy()[inner], atol=0.5)  # of ~600


def test_a_program_that_fails_says_why(tmp_path):
    with pytest.raises(ext.ExternalToolError, match="no such luck"):
        ext.run_program(["sh", "-c", "echo no such luck; exit 3"], tmp_path, 1, verb=0)


def test_a_missing_program_names_the_setting_to_fix(monkeypatch):
    monkeypatch.setattr(ext, "locate", lambda e: None)
    with pytest.raises(ext.ExternalToolError, match="ffs_util_config -set niimath="):
        ext.require("niimath")


@needs("3dvolreg")
def test_moco_writes_the_same_kinds_of_file_whoever_estimated(head, tmp_path):
    from fastfuncstuff.cli.moco import main as moco
    from fastfuncstuff.processing.affine import read_aff12_rows

    aff = oblique_affine()
    want = [afni_motion_to_dicom_matrix(np.array(p), aff, SHAPE) for p in POSES]
    series = torch.stack([moved(head, m, aff) for m in want])
    ext.write_plain(series, tmp_path / "in.nii", aff)
    outs = {}
    for engine in ("ffs", "3dvolreg"):
        o = tmp_path / engine
        o.mkdir()
        moco(["-input", str(tmp_path / "in.nii"), "-prefix", str(o / "mc.nii"), "-1Dfile",
              str(o / "m.1D"), "-1Dmatrix_save", str(o / "m.aff12.1D"), "-dfile", str(o / "d.1D"),
              "-save_mean", str(o / "mean.nii"), "-device", "cpu", "-verb", "0",
              "-engine", engine])  # fmt: skip
        outs[engine] = o
    a, b = (np.loadtxt(outs[e] / "m.1D") for e in outs)
    assert np.abs(a - b).max() < 0.06
    ma, mb = (read_aff12_rows(outs[e] / "m.aff12.1D") for e in outs)
    assert max(worst_mm(p, q, aff) for p, q in zip(ma, mb, strict=True)) < 0.15
    assert {p.name for p in outs["ffs"].iterdir()} == {p.name for p in outs["3dvolreg"].iterdir()}


@needs("3dvolreg")
def test_moco_refuses_estimation_options_the_engine_cannot_honour(tmp_path):
    from fastfuncstuff.cli.moco import main as moco

    with pytest.raises(SystemExit, match="-reweight"):
        moco(["-input", "x.nii", "-prefix", str(tmp_path / "o"), "-engine", "3dvolreg",
              "-reweight", "-device", "cpu"])  # fmt: skip


@needs("3dAllineate")
def test_allineate_writes_an_engines_matrix_and_resamples_with_it(head, tmp_path):
    from fastfuncstuff.cli.allineate import main as allineate
    from fastfuncstuff.processing.affine import read_aff12_rows
    from fastfuncstuff.processing.io import load_image

    aff = oblique_affine()
    want = afni_motion_to_dicom_matrix(np.array([1.0, -0.5, 0.5, 1.0, -1.0, 0.5]), aff, SHAPE)
    ext.write_plain(head, tmp_path / "b.nii", aff)
    ext.write_plain(moved(head, want, aff), tmp_path / "s.nii", aff)
    allineate(["-base", str(tmp_path / "b.nii"), "-source", str(tmp_path / "s.nii"), "-prefix",
               str(tmp_path / "o.nii"), "-1Dmatrix_save", str(tmp_path / "m.aff12.1D"),
               "-rigid", "-cost", "ls", "-engine", "3dAllineate", "-device", "cpu",
               "-engine_opts=-onepass", "-smallrange", "-verb", "0"])  # fmt: skip
    m = read_aff12_rows(tmp_path / "m.aff12.1D")[-1]
    assert worst_mm(m, want, aff) < 0.6
    out, _ = load_image(tmp_path / "o.nii")
    inner = (slice(5, -5),) * 3
    assert (out - head)[inner].square().mean().sqrt() < 0.06 * head[inner].mean()


@needs("3dAllineate")
def test_allineate_refuses_fitting_options_the_engine_cannot_honour(tmp_path):
    from fastfuncstuff.cli.allineate import main as allineate

    with pytest.raises(SystemExit, match="-optimizer"):
        allineate(["-base", "b.nii", "-source", "s.nii", "-prefix", str(tmp_path / "o"),
                   "-engine", "3dAllineate", "-optimizer", "adam", "-device", "cpu"])  # fmt: skip


@needs("3dvolreg")
def test_runs_side_by_side_give_what_one_by_one_gives(head, tmp_path, monkeypatch):
    """ffs_moco itself through -batch_jobs: same numbers, every run written."""
    import sys

    from fastfuncstuff.cli.moco import main as moco

    aff = oblique_affine()
    lines = {"solo": [], "wide": []}
    for i, p in enumerate(POSES):
        m = afni_motion_to_dicom_matrix(np.array(p) + 0.3, aff, SHAPE)
        ext.write_plain(torch.stack([head, moved(head, m, aff)]), tmp_path / f"in{i}.nii", aff)
        for how in lines:
            o = tmp_path / f"{how}{i}"
            lines[how].append(f"-input {tmp_path}/in{i}.nii -prefix {o}.nii -1Dfile {o}.1D")
    for how, jobs in (("solo", "1"), ("wide", "3x1")):
        (tmp_path / how).write_text("\n".join(lines[how]) + "\n")
        argv = ["-batch", str(tmp_path / how), "-batch_jobs", jobs, "-engine", "3dvolreg",
                "-device", "cpu,1", "-verb", "0"]  # fmt: skip
        monkeypatch.setattr(sys, "argv", ["ffs_moco", *argv])
        moco(argv)
    for i in range(3):
        a, b = (np.loadtxt(tmp_path / f"{how}{i}.1D") for how in lines)
        assert np.array_equal(a, b)
        assert (tmp_path / f"wide{i}.nii").exists()


@needs("3dQwarp")
def test_the_warp_tool_writes_the_files_autoproc_expects(head, tmp_path):
    from fastfuncstuff.cli.util_extwarp import main as extwarp

    aff = oblique_affine()
    ext.write_plain(head, tmp_path / "b.nii", aff)
    ext.write_plain(torch.roll(head, 1, 1), tmp_path / "s.nii", aff)
    args = ["-engine", "3dQwarp", "-base", str(tmp_path / "b.nii"), "-source",
            str(tmp_path / "s.nii"), "-prefix", str(tmp_path / "nl.nii.gz"), "-save_warp",
            "-warp_prefix", str(tmp_path / "w"), "-device", "cpu", "-verb", "0"]  # fmt: skip
    assert extwarp(args) == 0
    assert (tmp_path / "nl.nii.gz").exists() and (tmp_path / "w_WARP.nii.gz").exists()
    ext.write_plain(head[1:], tmp_path / "s.nii", aff)
    assert extwarp(args) == 1  # another grid: refused, not resampled by its header
