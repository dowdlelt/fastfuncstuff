"""Repeats, T2 and MP2RAGE brought to the T1."""

import nibabel as nib
import numpy as np
import pytest
import torch
from scipy import ndimage

from fastfuncstuff.surface import scans
from fastfuncstuff.surface.scans import (
    Mp2rage,
    average_t1,
    border_order,
    check_t2,
    gather,
    mp2rage_on_t1,
    one_t1,
    read_scan,
    t2_on_t1,
)

CPU = torch.device("cpu")


def _shifted(mm):
    m = np.eye(4)
    m[:3, 3] = mm
    return m


@pytest.fixture
def head():
    """Labels of a ball of white matter in cortex, 1 mm, and a T1 and T2 of it."""
    at = np.stack(np.meshgrid(*[np.arange(40.0)] * 3, indexing="ij")) - 19.5
    r = np.sqrt((at**2).sum(0))
    labels = np.where(r < 10, 2, np.where(r < 14, 3, 0)).astype(np.int32)
    t1 = np.select([labels == 2, labels == 3], [110.0, 70.0], 5.0).astype(np.float32)
    t2 = np.select([labels == 2, labels == 3], [60.0, 100.0], 5.0).astype(np.float32)
    return labels, t1, t2


def _write(tmp_path, name, data, affine):
    path = tmp_path / f"{name}.nii.gz"
    nib.save(nib.Nifti1Image(np.asarray(data, np.float32), affine), path)
    return path


def _fits(monkeypatch, *answers):
    """Let the aligner find these, one after the other."""
    todo = list(answers)
    monkeypatch.setattr(scans, "fit", lambda *a, **k: todo.pop(0))


def test_repeats_are_averaged_where_the_head_is_not_where_the_scanner_was(
    tmp_path, monkeypatch, head
):
    _, t1, _ = head
    moved = 2 * ndimage.shift(t1, (3, 0, 0), order=0, mode="nearest")  # brighter, and 3 mm on
    paths = [_write(tmp_path, "a", t1, np.eye(4)), _write(tmp_path, "b", moved, np.eye(4))]
    _fits(monkeypatch, _shifted((3, 0, 0)))
    mean, away, at = average_t1(paths, CPU)
    np.testing.assert_allclose(np.asarray(mean.dataobj)[:35], t1[:35], atol=0.5)
    assert np.isclose(away[0], 3) and at == 0


def test_a_t2_is_moved_onto_the_t1_and_a_tiny_fit_is_left_out(tmp_path, monkeypatch, head):
    labels, t1, t2 = head
    path = _write(tmp_path, "t2", t2, _shifted((0, 4, 0)))
    _fits(monkeypatch, _shifted((0, 4, 0)))
    on, off = t2_on_t1([path], t1, np.eye(4), CPU, labels > 0)
    np.testing.assert_allclose(on, t2, atol=1e-3)
    assert np.isclose(off, 4)

    path = _write(tmp_path, "there", t2, np.eye(4))
    _fits(monkeypatch, _shifted((0.05, 0, 0)))
    on, off = t2_on_t1([path], t1, np.eye(4), CPU, labels > 0)
    assert off == 0 and np.array_equal(on, t2)


def test_a_bad_fit_does_not_spoil_a_scan_that_lay_right(tmp_path, monkeypatch, head):
    labels, t1, t2 = head
    path = _write(tmp_path, "t2", t2, np.eye(4))
    _fits(monkeypatch, _shifted((9, 6, 0)))
    on, off = t2_on_t1([path], t1, np.eye(4), CPU, labels > 0)
    assert off == 0 and np.array_equal(on, t2)


def test_a_good_fit_is_kept_where_the_two_scans_do_not_correlate(tmp_path, monkeypatch, head):
    """Gray is brighter than white on a T2 and fluid brighter still, but not in every scan by as much."""
    labels, t1, t2 = head
    brain = labels > 0
    fluid = ndimage.binary_erosion(labels == 2, iterations=5)
    t1, t2 = np.where(fluid, 20, t1), np.where(fluid, 0, t2).astype(np.float32)
    # The brightness of fluid at which T1 and T2 have no correlation at all where they fit.
    x = t1[brain] - t1[brain].mean()
    t2[fluid] = -(x * t2[brain]).sum() / x[fluid[brain]].sum()
    assert abs(np.corrcoef(t1[brain], t2[brain])[0, 1]) < 1e-3
    path = _write(tmp_path, "t2", t2, _shifted((0, 4, 0)))
    _fits(monkeypatch, _shifted((0, 4, 0)))
    on, off = t2_on_t1([path], t1, np.eye(4), CPU, labels > 0)
    assert np.isclose(off, 4)
    np.testing.assert_allclose(on, np.maximum(t2, 0), atol=1e-2)


def test_a_t2_that_misses_the_brain_stops_the_run(tmp_path, monkeypatch, head):
    # recon-all went on with one: the T2 pial followed a T2 that lay elsewhere.
    labels, t1, t2 = head
    path = _write(tmp_path, "t2", t2, _shifted((9, 6, 0)))
    _fits(monkeypatch, _shifted((1, 0, 0)))
    on, _ = t2_on_t1([path], t1, np.eye(4), CPU, labels > 0)
    white, gray = labels == 2, labels == 3
    with pytest.raises(ValueError, match="does not line up"):
        check_t2(on, white, gray)
    check_t2(t2, white, gray)
    assert border_order(t2, white, gray) == 1 and border_order(t1, white, gray) == 0


def test_an_mp2rage_moves_by_its_affine_alone(tmp_path, monkeypatch, head):
    labels, t1, _ = head
    lies = _shifted((0, 0, 2))
    files = {n: _write(tmp_path, n, t1 * k, lies) for n, k in (("uni", 1), ("inv2", 3))}
    _fits(monkeypatch, lies)
    images, off = mp2rage_on_t1(Mp2rage(**files), t1, np.eye(4), CPU, labels > 0)
    assert np.isclose(off, 2) and set(images) == {"uni", "inv2"}
    np.testing.assert_allclose(images["uni"].affine, np.eye(4), atol=1e-6)
    assert np.array_equal(np.asarray(images["inv2"].dataobj), 3 * t1)


def test_repeats_take_the_voxels_of_the_sharpest(tmp_path, monkeypatch, head):
    _, t1, _ = head
    coarse = t1.reshape(20, 2, 20, 2, 20, 2).mean((1, 3, 5))
    lies = np.diag([2.0, 2, 2, 1])
    lies[:3, 3] = 0.5  # the middle of eight voxels
    paths = [_write(tmp_path, "coarse", coarse, lies), _write(tmp_path, "sharp", t1, np.eye(4))]
    _fits(monkeypatch, np.eye(4))
    mean, _, at = average_t1(paths, CPU)
    assert at == 1 and mean.shape == t1.shape
    np.testing.assert_allclose(mean.affine, np.eye(4))
    middle = (slice(18, 22),) * 3  # clear of the edge that the coarse scan blurs
    np.testing.assert_allclose(np.asarray(mean.dataobj)[middle], 110, rtol=0.03)


def test_a_uni_centred_on_zero_gives_the_t1_of_one_that_is_not(tmp_path, monkeypatch, head):
    from fastfuncstuff.processing import presurf

    labels, t1, _ = head
    monkeypatch.setattr(presurf, "inv2_without_coil", lambda inv2, *a: inv2)
    uni = np.where(labels > 0, t1 / 120, np.random.default_rng(0).uniform(0, 1, t1.shape))
    inv2 = _write(tmp_path, "inv2", np.where(labels > 0, 90, 1), np.eye(4))
    made = []
    for name, values in (("scanner", 4095 * uni), ("centred", uni - 0.5)):
        scan = Mp2rage(uni=_write(tmp_path, name, values, np.eye(4)), inv2=inv2)
        image, _ = one_t1([], scan, "template", CPU)
        made.append(np.asarray(image.dataobj))
    white, air = labels == 2, labels == 0
    for x in made:
        assert np.median(x[white]) > np.median(x[labels == 3]) > 20 * np.percentile(x[air], 99)
    np.testing.assert_allclose(made[1] / made[1].max(), made[0] / made[0].max(), atol=5e-3)


def test_what_is_no_single_scan_is_refused(tmp_path, head):
    _, t1, _ = head
    with pytest.raises(ValueError, match=r"2 volumes.*\[0\]"):
        read_scan(_write(tmp_path, "echoes", np.stack([t1, t1], -1), np.eye(4)))
    with pytest.raises(ValueError, match="empty"):
        read_scan(_write(tmp_path, "blank", 0 * t1, np.eye(4)))
    with pytest.raises(ValueError, match="give a T1"):
        one_t1([], None, None, CPU)


def test_all_scans_of_a_head_end_on_the_t1s_voxels(tmp_path, monkeypatch, head):
    _, t1, t2 = head
    tilt = _shifted((7, -3, 2))
    a = np.deg2rad(20)
    tilt[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    twice = np.diag([2.0, 2, 2, 1])
    twice[:3, 3] = 0.5
    small = t1.reshape(20, 2, 20, 2, 20, 2).mean((1, 3, 5))
    files = {
        "t1": [_write(tmp_path, "t1", t1, tilt)],
        "t2": [_write(tmp_path, "t2", t2, _shifted((0, 4, 0)) @ tilt)],
        "mp2rage": Mp2rage(inv2=_write(tmp_path, "inv2", small, tilt @ twice)),
    }
    _fits(monkeypatch, _shifted((0, 4, 0)), np.eye(4))
    out = gather(**files, device=CPU)
    np.testing.assert_allclose(out.t1.affine, tilt, atol=1e-6)
    assert np.array_equal(np.asarray(out.t1.dataobj), t1) and set(out.others) == {"T2", "inv2"}
    np.testing.assert_allclose(np.asarray(out.others["T2"].dataobj), t2, atol=1e-2)
    inv2 = np.asarray(out.others["inv2"].dataobj)
    assert inv2.shape == t1.shape and np.corrcoef(inv2.ravel(), t1.ravel())[0, 1] > 0.95
    assert "moved 4.0 mm" in out.notes[1] and "where it was given" in out.notes[2]


def test_the_command_writes_scans_that_lie_where_the_t1_did(tmp_path, head):
    from fastfuncstuff.cli.util_headscans import main

    _, t1, _ = head
    t1 = t1 + np.linspace(0, 9, 40, dtype=np.float32)  # no two axes alike
    tilt = _shifted((7, -3, 2))
    tilt[:3, :3] = [[0, 0, 0.9], [-0.8, 0, 0], [0, 0.7, 0]]
    main(["-t1", str(_write(tmp_path, "t1", t1, tilt)), "-prefix", str(tmp_path / "out" / "a")])
    back = nib.load(tmp_path / "out" / "a_T1.nii.gz")
    np.testing.assert_allclose(back.affine, tilt, atol=1e-5)
    np.testing.assert_allclose(np.asarray(back.dataobj), t1, atol=1e-3)


def test_small_voxels_are_halved_for_repeats_only_and_stay_in_place(tmp_path, monkeypatch, head):
    _, t1, t2 = head
    seen = []

    def fit(base, base_header, moving, moving_header, cost):
        def middle(scan, header):  # of the brightness, in scanner mm
            x, y, z = np.indices(scan.shape)
            at = np.stack([z, y, x], -1).reshape(-1, 3)  # the arrays run z, y, x
            mean = np.average(at, axis=0, weights=scan.numpy().ravel())
            return header["affine"][:3, :3] @ mean + header["affine"][:3, 3]

        seen.append((tuple(base.shape), middle(base, base_header), middle(moving, moving_header)))
        return np.eye(4)

    monkeypatch.setattr(scans, "fit", fit)
    for mm, side in ((0.8, 20), (1.0, 40)):
        affine = np.diag([mm, mm, mm, 1.0])
        affine[:3, 3] = -7, 3, 11
        a, b = (_write(tmp_path, n, t1, affine) for n in "ab")
        c, d = (_write(tmp_path, n, t2, affine) for n in "cd")
        seen.clear()
        average_t1([a, b], CPU)
        t2_on_t1([c, d], t1, affine, CPU)
        shapes = [s[0][0] for s in seen]
        assert shapes == [side, 40, side]  # T1 repeat, T2 on the T1, T2 repeat
        for _, base, moving in seen:
            np.testing.assert_allclose(
                base, affine[:3, :3] @ np.full(3, 19.5) + affine[:3, 3], atol=1e-3
            )
            np.testing.assert_allclose(moving, base, atol=1e-3)
