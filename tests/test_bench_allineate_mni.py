"""allineate_mni's parity judge: AFNI matrix files read back as the transform they hold."""

import numpy as np

from fastfuncstuff.benchmark.checks.allineate import rms_displacement
from fastfuncstuff.benchmark.checks.allineate_mni import _aff12


def test_a_matrix_file_reads_as_its_transform_and_a_shift_is_its_length(tmp_path):
    rot = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    m = np.c_[rot * 1.1, [3.0, -4.0, 5.0]]
    p = tmp_path / "a.aff12.1D"
    p.write_text(
        "# 3dAllineate matrices (DICOM-to-DICOM)\n" + " ".join(f"{v:.6f}" for v in m.ravel()) + "\n"
    )
    got = _aff12(p)
    np.testing.assert_allclose(got[:3], m, atol=1e-6)
    np.testing.assert_allclose(got[3], [0, 0, 0, 1])

    pts = np.random.default_rng(0).normal(size=(500, 3)) * 40
    shifted = got.copy()
    shifted[:3, 3] += [0.6, 0.8, 0.0]  # a 1 mm shift moves every point 1 mm
    assert abs(rms_displacement(got, shifted, pts) - 1.0) < 1e-9
    assert rms_displacement(got, got, pts) == 0.0
