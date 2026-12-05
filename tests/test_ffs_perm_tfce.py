import sys

import nibabel as nib
import numpy as np
import scipy.ndimage as nd


def test_tfce_bricks_find_the_effect(tmp_path, monkeypatch):
    from fastfuncstuff.cli import ffs_perm

    rng = np.random.default_rng(0)
    shape = (14, 14, 14)
    zz, yy, xx = np.mgrid[: shape[0], : shape[1], : shape[2]]
    blob = np.exp(-((xx - 4) ** 2 + (yy - 4) ** 2 + (zz - 7) ** 2) / (2 * 2.0**2))
    paths = []
    for i in range(12):
        v = nd.gaussian_filter(rng.standard_normal(shape), 1.0) * 3 + 1.2 * blob
        p = tmp_path / f"s{i}.nii.gz"
        nib.save(nib.Nifti1Image(v.astype(np.float32), np.eye(4)), p)
        paths.append(str(p))
    prefix = tmp_path / "perm"
    argv = ["ffs_perm", "-input_a", *paths, "-prefix", str(prefix), "-tfce", "-n_perms", "300",
            "-nn", "3", "-sided", "2-sided", "-device", "cpu", "-verb", "0"]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    ffs_perm.main()

    out = sorted(tmp_path.glob("perm*stats*.nii*"))
    assert out, list(tmp_path.iterdir())
    img = nib.load(out[0])
    data = np.asarray(img.dataobj)
    from fastfuncstuff.io.headers import read_brick_labels

    labels = read_brick_labels(img)
    tf, fwe = data[..., labels.index("tfce")], data[..., labels.index("tfce_fwe")]
    t = data[..., labels.index("t_unc")]
    assert tf[7, 4, 4] > 0
    enhanced = tf != 0
    assert np.all(np.sign(tf[enhanced]) == np.sign(t[enhanced]))
    # tfce_fwe is the FWE p as a t: the blob survives p < 0.05, far corners do not.
    from scipy import stats

    dof = len(paths) - 1
    t05 = stats.t.isf(0.025, dof)
    assert abs(fwe[7, 4, 4]) > t05
    far = blob < 1e-3
    assert np.mean(np.abs(fwe[far]) > t05) < 0.05
