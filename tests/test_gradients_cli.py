"""ffs_gradients end to end on CIFTI: a planted gradient and a planted connectopic axis."""

import nibabel as nib
import numpy as np

from fastfuncstuff.io.cifti import load_cifti


def _cifti(tmp_path, data, models, name):
    img = nib.cifti2.Cifti2Image(
        data.T.astype(np.float32),
        header=(nib.cifti2.cifti2_axes.SeriesAxis(0, 1.0, data.shape[1]), models),
    )
    path = tmp_path / name
    nib.save(img, path)
    return str(path)


def test_gradients_and_connectopic_on_cifti(tmp_path):
    from fastfuncstuff.cli.gradients import main

    rng = np.random.default_rng(0)
    ax = nib.cifti2.cifti2_axes.BrainModelAxis
    n_ctx, n_sub = 400, 60
    models = ax.from_surface(np.arange(n_ctx), n_ctx + 20, name="CortexLeft")
    mask = np.zeros((10, 6, 1), bool)
    mask[:, :, 0] = True
    models = models + ax.from_mask(mask, name="hippocampus_left", affine=np.eye(4))
    pos = np.linspace(0, 1, n_ctx)  # the planted cortical gradient
    sub_pos = np.linspace(0, 1, n_sub)
    runs = []
    for r in range(2):
        s = rng.standard_normal((2, 150))
        ctx = (
            np.outer(pos, s[0]) + np.outer(1 - pos, s[1]) + 0.4 * rng.standard_normal((n_ctx, 150))
        )
        sub = (
            np.outer(sub_pos, s[0])
            + np.outer(1 - sub_pos, s[1])
            + 0.4 * rng.standard_normal((n_sub, 150))
        )
        runs.append(_cifti(tmp_path, np.r_[ctx, sub] + 50, models, f"run{r}.dtseries.nii"))

    out = tmp_path / "g"
    assert main(["-input", *runs, "-prefix", str(out), "-n_components", "3", "-device", "cpu",
                 "-verb", "0"]) == 0  # fmt: skip
    g = load_cifti(f"{out}.dscalar.nii")
    assert list(g.map_axis.name) == ["gradient_1", "gradient_2", "gradient_3"]
    assert abs(np.corrcoef(g.data[:n_ctx, 0], pos)[0, 1]) > 0.95

    cm = tmp_path / "hipp"
    assert main(["-input", *runs, "-prefix", str(cm), "-connectopic", "hippocampus_left",
                 "-n_components", "2", "-device", "cpu", "-verb", "0"]) == 0  # fmt: skip
    c = load_cifti(f"{cm}.dscalar.nii")
    assert (c.data[:n_ctx] == 0).all()  # only the region is mapped
    assert abs(np.corrcoef(c.data[n_ctx:, 0], sub_pos)[0, 1]) > 0.95
