import nibabel as nib
import numpy as np

from fastfuncstuff.io.cifti import is_cifti, load_cifti, save_cifti_scalars, save_cifti_series


def _axes(n_lh=10, n_rh=8):
    """Left/right cortex with a 'medial wall' gap each, plus a small subcortical block."""
    ax = nib.cifti2.cifti2_axes.BrainModelAxis
    lh = ax.from_surface(np.array([0, 1, 2, 5, 6, 9]), n_lh, name="CortexLeft")
    rh = ax.from_surface(np.array([1, 3, 4, 7]), n_rh, name="CortexRight")
    mask = np.zeros((3, 3, 3), bool)
    mask[1, 1, :2] = True
    vol = ax.from_mask(mask, name="thalamus_left", affine=np.eye(4))
    return lh + rh + vol


def test_series_round_trip_and_mesh_scatter(tmp_path):
    models = _axes()
    rng = np.random.default_rng(0)
    data = rng.standard_normal((models.size, 7)).astype(np.float32)
    template = nib.cifti2.Cifti2Image(
        data.T, header=(nib.cifti2.cifti2_axes.SeriesAxis(0, 0.8, 7), models)
    )
    path = tmp_path / "x.dtseries.nii"
    nib.save(template, path)
    assert is_cifti(path)

    c = load_cifti(path)
    np.testing.assert_array_equal(c.data, data)
    assert c.tr == 0.8
    assert len(c.volume_rows()) == 2

    values, bounds, mask = c.cortex_on_meshes()
    assert [b["hemi"] for b in bounds] == ["lh", "rh"]
    assert values.shape == (18, 7) and mask.sum() == 10
    np.testing.assert_array_equal(values[5], data[3])  # lh vertex 5 is the 4th row
    np.testing.assert_array_equal(values[10 + 7], data[9])  # rh vertex 7 is the last rh row
    assert not mask[3] and (values[3] == 0).all()  # a medial-wall vertex

    back = c.rows_from_meshes(values)
    np.testing.assert_array_equal(back[:10], data[:10])

    out = tmp_path / "m.dscalar.nii"
    save_cifti_scalars(out, data[:, :2], c, names=["a", "b"])
    m = load_cifti(out)
    np.testing.assert_array_equal(m.data, data[:, :2])
    assert list(m.map_axis.name) == ["a", "b"]
    save_cifti_series(tmp_path / "s.dtseries.nii", data, c, tr=2.0)
    assert load_cifti(tmp_path / "s.dtseries.nii").tr == 2.0
