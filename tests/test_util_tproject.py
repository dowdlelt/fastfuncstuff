"""ffs_util_tproject: per-run projection, censoring modes, split output, scaling."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from fastfuncstuff.cli.util_tproject import main

TR = 2.0


def _legendre(n: int, deg: int) -> np.ndarray:
    x = np.linspace(-1, 1, n)
    return np.stack([np.polynomial.legendre.Legendre.basis(d)(x) for d in range(deg + 1)], 1)


def _project(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(V, T) residuals of y on the columns of x (T, k), by least squares."""
    beta, *_ = np.linalg.lstsq(x, y.T, rcond=None)
    return y - (x @ beta).T


def _write_runs(tmp_path, lengths, seed=0):
    rng = np.random.default_rng(seed)
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    paths, arrays = [], []
    for i, n in enumerate(lengths):
        data = 1000 + 50 * rng.standard_normal((5, 4, 3, n))
        data += 30 * np.linspace(0, 1, n)  # a drift the polort must take
        img = nib.Nifti1Image(data.astype(np.float32), affine)
        img.header.set_xyzt_units("mm", "sec")
        img.header["pixdim"][4] = TR
        path = tmp_path / f"run{i + 1}.nii.gz"
        nib.save(img, path)
        paths.append(str(path))
        arrays.append(data.reshape(-1, n).astype(np.float64))
    return paths, arrays


def _load(path) -> np.ndarray:
    img = nib.load(str(path))
    return np.asarray(img.dataobj, dtype=np.float64).reshape(-1, img.shape[-1])


def test_each_run_gets_its_own_drift_and_regressors(tmp_path):
    paths, arrays = _write_runs(tmp_path, [40, 30])
    rng = np.random.default_rng(1)
    motion = rng.standard_normal((70, 2))
    np.savetxt(tmp_path / "motion.1D", motion)
    out = tmp_path / "res.nii.gz"
    rc = main(["-input", *paths, "-polort", "2", "-ortvec", str(tmp_path / "motion.1D"), "mot",
               "-prefix", str(out), "-device", "cpu", "-quiet"])  # fmt: skip
    assert rc == 0
    got = _load(out)
    assert got.shape == (60, 70)
    for a, b, y in ((0, 40, arrays[0]), (40, 70, arrays[1])):
        x = np.concatenate([_legendre(b - a, 2), motion[a:b]], axis=1)
        np.testing.assert_allclose(got[:, a:b], _project(y, x), atol=2e-3)


def test_censor_kill_drops_trs_and_zero_keeps_the_length(tmp_path):
    paths, arrays = _write_runs(tmp_path, [40])
    keep = np.ones(40, int)
    keep[[5, 6, 20]] = 0
    np.savetxt(tmp_path / "censor.1D", keep, fmt="%d")
    base = ["-input", *paths, "-polort", "1", "-censor", str(tmp_path / "censor.1D"),
            "-device", "cpu", "-quiet"]  # fmt: skip
    assert main([*base, "-prefix", str(tmp_path / "kill.nii.gz")]) == 0
    assert main([*base, "-cenmode", "ZERO", "-prefix", str(tmp_path / "zero.nii.gz")]) == 0
    kill, zero = _load(tmp_path / "kill.nii.gz"), _load(tmp_path / "zero.nii.gz")
    kept = keep.astype(bool)
    want = _project(arrays[0][:, kept], _legendre(40, 1)[kept])  # fit on kept rows only
    np.testing.assert_allclose(kill, want, atol=2e-3)
    assert zero.shape[1] == 40
    np.testing.assert_allclose(zero[:, kept], kill, atol=1e-6)
    assert not zero[:, ~kept].any()


def test_split_writes_one_file_per_run(tmp_path):
    paths, _ = _write_runs(tmp_path, [40, 30])
    out = tmp_path / "res.nii.gz"
    assert main(["-input", *paths, "-prefix", str(out), "-split", "-device", "cpu",
                 "-quiet"]) == 0  # fmt: skip
    assert _load(tmp_path / "res.r01.nii.gz").shape[1] == 40
    assert _load(tmp_path / "res.r02.nii.gz").shape[1] == 30
    assert not out.exists()


def test_scale_gives_percent_change_residuals(tmp_path):
    paths, arrays = _write_runs(tmp_path, [40])
    out = tmp_path / "res.nii.gz"
    assert main(["-input", *paths, "-scale", "-polort", "1", "-prefix", str(out),
                 "-device", "cpu", "-quiet"]) == 0  # fmt: skip
    y = arrays[0]
    scaled = np.minimum(200.0, 100.0 * y / y.mean(1, keepdims=True))
    np.testing.assert_allclose(_load(out), _project(scaled, _legendre(40, 1)), atol=1e-4)


def test_design_matrix_as_nuisance_gives_glm_residuals(tmp_path):
    # An xmat-style file (comment header, drift + task columns) through -ortvec: the
    # output must be that GLM's OLS residuals, whatever -polort adds on top of it.
    paths, arrays = _write_runs(tmp_path, [50])
    task = np.zeros(50)
    task[10:15] = task[30:35] = 1.0
    x = np.concatenate([_legendre(50, 1), task[:, None]], axis=1)
    xmat = tmp_path / "X.xmat.1D"
    np.savetxt(xmat, x, header='ni_type = "3*float"', comments="# ")
    out = tmp_path / "res.nii.gz"
    assert main(["-input", *paths, "-ortvec", str(xmat), "design", "-polort", "1",
                 "-prefix", str(out), "-device", "cpu", "-quiet"]) == 0  # fmt: skip
    np.testing.assert_allclose(_load(out), _project(arrays[0], x), atol=2e-3)


def test_selector_trims_the_input(tmp_path):
    paths, arrays = _write_runs(tmp_path, [40])
    out = tmp_path / "res.nii.gz"
    assert main(["-input", f"{paths[0]}[0..29]", "-polort", "1", "-prefix", str(out),
                 "-device", "cpu", "-quiet"]) == 0  # fmt: skip
    np.testing.assert_allclose(_load(out), _project(arrays[0][:, :30], _legendre(30, 1)), atol=2e-3)


def test_bad_passband_is_refused(tmp_path, capsys):
    paths, _ = _write_runs(tmp_path, [40])
    rc = main(["-input", *paths, "-passband", "0.1", "0.01", "-prefix",
               str(tmp_path / "x.nii.gz"), "-device", "cpu", "-quiet"])  # fmt: skip
    assert rc == 2
    assert "passband" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["-automask"])
def test_automask_and_save_mask(tmp_path, flag):
    paths, _ = _write_runs(tmp_path, [40])
    out, mask = tmp_path / "res.nii.gz", tmp_path / "mask.nii.gz"
    assert main(["-input", *paths, flag, "-save_mask", str(mask), "-prefix", str(out),
                 "-device", "cpu", "-quiet"]) == 0  # fmt: skip
    m = np.asarray(nib.load(str(mask)).dataobj).reshape(-1) > 0
    res = _load(out)
    assert m.any()
    assert not res[~m].any()
