"""Whole-cortex figures: the rasterizer, view orientation, thresholds, ffs_util_surfplot."""

from __future__ import annotations

from types import SimpleNamespace

import nibabel as nib
import nibabel.freesurfer as nfs
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from fastfuncstuff.surface import figure as fig
from fastfuncstuff.surface.rasterize import rasterize
from fastfuncstuff.surface.render import HemiScene, Overlay, render_panel, view_basis

RED = np.zeros((256, 3), np.uint8)
RED[:, 0] = 255


def _ellipsoid(n=2000, radii=(30.0, 70.0, 40.0), centre=(0.0, 0.0, 0.0)):
    """A closed, outward-wound mesh: long in y (anterior-posterior), like a hemisphere."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    unit = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    faces = ConvexHull(unit).simplices.astype(np.int64)
    a, b, c = unit[faces[:, 0]], unit[faces[:, 1]], unit[faces[:, 2]]
    flip = (np.cross(b - a, c - a) * a).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    return unit * np.asarray(radii) + np.asarray(centre), faces


def test_rasterize_covers_exactly_the_pixel_centres_inside_and_interpolates_position():
    xy = np.array([[1.0, 1.0], [9.0, 2.0], [3.0, 8.0]])
    r = rasterize(xy, np.array([[0, 1, 2]]), 10, 10)
    rows, cols = np.divmod(np.arange(100), 10)
    p = np.stack([cols + 0.5, rows + 0.5], 1)

    # Inside test by edge functions, independent of the rasterizer's barycentrics.
    def edge(a, b):
        return (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])

    e = np.stack([edge(xy[0], xy[1]), edge(xy[1], xy[2]), edge(xy[2], xy[0])], 1)
    inside = (e >= 0).all(1) | (e <= 0).all(1)
    assert np.array_equal(r.inside, inside)
    np.testing.assert_allclose(r.interpolate(xy)[inside], p[inside], atol=1e-9)
    assert not r.interpolate(xy)[~inside].any()


def test_nearer_triangle_wins_whatever_the_draw_order():
    xy = np.array([[0, 0], [10, 0], [0, 10], [0, 0], [10, 0], [0, 10]], float)
    depth = np.array([0, 0, 0, 5, 5, 5], float)
    for tris in ([[0, 1, 2], [3, 4, 5]], [[3, 4, 5], [0, 1, 2]]):
        r = rasterize(xy, np.array(tris), 10, 10, depth=depth)
        assert set(r.corners[r.inside].ravel()) == {3, 4, 5}


def test_view_bases_are_right_handed_and_look_from_the_named_side():
    toward = {
        ("lateral", "lh"): [-1, 0, 0],
        ("lateral", "rh"): [1, 0, 0],
        ("medial", "lh"): [1, 0, 0],
        ("medial", "rh"): [-1, 0, 0],
        ("ventral", "lh"): [0, 0, -1],
        ("ventral", "rh"): [0, 0, -1],
        ("dorsal", "lh"): [0, 0, 1],
        ("dorsal", "rh"): [0, 0, 1],
        ("anterior", "lh"): [0, 1, 0],
        ("posterior", "rh"): [0, -1, 0],
    }
    for (view, hemi), t in toward.items():
        b = view_basis(view, hemi)
        np.testing.assert_allclose(b @ b.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(b) == pytest.approx(1.0)
        np.testing.assert_allclose(b[2], t, atol=1e-12)


def _scene(hemi, values, keep=None, views=("lateral", "medial", "ventral", "dorsal")):
    pos, faces = _ellipsoid()
    keep = np.ones(len(pos), bool) if keep is None else keep
    ov = Overlay(values(pos), keep, RED, 0.0, 1.0)
    return HemiScene(
        hemi,
        {v: pos for v in views},
        {v: faces for v in views},
        np.zeros(len(pos), np.float32),
        underlay_mode="off",
        overlay=ov,
        closed={v: True for v in views},
    )


def _red_side(img: np.ndarray, axis: int) -> str:
    """Which half of the drawn panel the red (kept) pixels sit in."""
    red = (img[..., 0] > 150) & (img[..., 1] < 100)
    idx = np.flatnonzero(red.any(axis=1 - axis))
    mid = img.shape[axis] / 2
    return (
        ("left" if axis == 1 else "top")
        if idx.mean() < mid
        else ("right" if axis == 1 else "bottom")
    )


@pytest.mark.parametrize(
    "view,hemi,side",
    [
        # Occipital poles meet at the seam: lh posterior right, rh posterior left...
        ("lateral", "lh", "left"),
        ("lateral", "rh", "right"),
        # ...except medial, where columns stay fixed and the frontal poles meet.
        ("medial", "lh", "right"),
        ("medial", "rh", "left"),
        ("ventral", "lh", "left"),
        ("ventral", "rh", "right"),
        ("dorsal", "lh", "left"),
        ("dorsal", "rh", "right"),
    ],
)
def test_which_way_anterior_points(view, hemi, side):
    # Colour only the anterior half (y > 0): where it lands says which way is front.
    keep_front = lambda p: (p[:, 1] > 0).astype(float)  # noqa: E731
    pos, _ = _ellipsoid()
    scene = _scene(hemi, keep_front, keep=pos[:, 1] > 0)
    img = render_panel(scene, view, px_per_mm=1.0, background=(0, 0, 0))
    assert _red_side(img, axis=1) == side


@pytest.mark.parametrize("view,hemi,edge", [("ventral", "lh", "top"), ("ventral", "rh", "top"),
                                            ("dorsal", "lh", "bottom"), ("dorsal", "rh", "bottom")])  # fmt: skip
def test_ventral_puts_the_lateral_edge_up_and_dorsal_the_medial(view, hemi, edge):
    pos, _ = _ellipsoid()
    lateral = pos[:, 0] < 0 if hemi == "lh" else pos[:, 0] > 0
    scene = _scene(hemi, lambda p: np.ones(len(p)), keep=lateral)
    img = render_panel(scene, view, px_per_mm=1.0, background=(0, 0, 0))
    assert _red_side(img, axis=0) == edge


def test_transparent_panel_has_alpha_only_where_the_surface_is():
    scene = _scene("lh", lambda p: np.zeros(len(p)), keep=np.zeros(2000, bool))
    img = render_panel(scene, "lateral", px_per_mm=2.0, background=None)
    alpha = img[..., 3]
    h, w = alpha.shape
    assert alpha[h // 2, w // 2] == 255  # the middle of the ellipse
    assert alpha[0, 0] == 0 and alpha[-1, -1] == 0  # the box's corners are outside it
    assert ((alpha > 0) & (alpha < 255)).any()  # antialiased edge
    opaque = render_panel(scene, "lateral", px_per_mm=2.0, background=(255, 255, 255))
    assert (opaque[..., 3] == 255).all() and tuple(opaque[0, 0, :3]) == (255, 255, 255)


def _hemi(pos, faces, cortex=None):
    return SimpleNamespace(
        states={"white": pos, "pial": pos * 1.02}, faces=faces, cortex=cortex, n_vertices=len(pos)
    )


def test_keep_mask_thresholds_sides_and_drops_small_clusters():
    pos, faces = _ellipsoid()
    v = np.zeros(len(pos))
    big = pos[:, 1] > 50  # a cap at the front, hundreds of mm^2
    small = np.argmin(np.linalg.norm(pos - [0, -70, 0], axis=1))  # one vertex at the back
    v[big], v[small] = 5.0, 5.0
    v[pos[:, 1] < -60] = -5.0
    v[small] = 5.0
    d = fig.HemiData("lh", v[:, None], ["t"], "x", {0: (3, (50.0,))})
    hemi = _hemi(pos, faces)
    keep, cut = fig.keep_mask(d, 0, fig.Threshold(value=3.0), hemi)
    assert cut == 3.0 and keep[big].all() and keep[small] and keep[pos[:, 1] < -60].any()
    keep, _ = fig.keep_mask(d, 0, fig.Threshold(value=3.0, sided="pos"), hemi)
    assert not keep[(pos[:, 1] < -60) & (v < 0)].any()
    keep, _ = fig.keep_mask(d, 0, fig.Threshold(value=3.0, cluster_area=100.0), hemi)
    assert keep[big].all() and not keep[small]
    # p through the t code: two-sided, 50 dof.
    from scipy import stats

    _, cut = fig.keep_mask(d, 0, fig.Threshold(p=0.01), hemi)
    assert cut == pytest.approx(stats.t.isf(0.005, 50))


def test_keep_mask_hides_the_medial_wall():
    pos, faces = _ellipsoid()
    cortex = pos[:, 0] < 20
    d = fig.HemiData("lh", np.ones((len(pos), 1)), ["x"], "x")
    keep, cut = fig.keep_mask(d, 0, fig.Threshold(), _hemi(pos, faces, cortex))
    assert cut is None and np.array_equal(keep, cortex)
    keep, _ = fig.keep_mask(d, 0, fig.Threshold(), _hemi(pos, faces, cortex), cortex_only=False)
    assert keep.all()


def test_colour_scale_symmetric_for_signed_and_from_the_cut_for_thresholded():
    s = fig.colour_scale(np.array([-4.0, 1.0, 2.0]))
    assert s.lo == -s.hi and s.name == "overlay"
    s = fig.colour_scale(np.array([3.5, 4.0, 9.0]), cut=3.0)
    assert s.lo == 3.0 and s.name == "overlay+"
    s = fig.colour_scale(np.linspace(0, 1, 101))  # a probability, shown whole
    assert s.name == "viridis" and s.lo == pytest.approx(0.01)
    assert fig.colour_scale(np.ones(50)).name == "single"  # a mask: one colour, no bar
    s = fig.colour_scale(np.array([1.0]), value_range=[2.0])
    assert (s.lo, s.hi) == (-2.0, 2.0)


def test_pick_brick_by_index_label_and_prefix():
    d = fig.HemiData("lh", np.zeros((3, 3)), ["face#0_Coef", "face#0_Tstat", "house"], "x")
    assert [fig.pick_brick(d, s) for s in ("1", "-1", "house", "face#0_T")] == [1, 2, 2, 1]
    with pytest.raises(ValueError):
        fig.pick_brick(d, "face")  # two labels start with it


def _volume_info() -> dict:
    return {
        "head": np.array([2, 0, 20], np.int32),
        "valid": "1  # volume info valid",
        "filename": "orig.mgz",
        "volume": np.array([256, 256, 256]),
        "voxelsize": np.array([1.0, 1.0, 1.0]),
        "xras": np.array([-1.0, 0, 0]),
        "yras": np.array([0, 0, -1.0]),
        "zras": np.array([0, 1.0, 0]),
        "cras": np.zeros(3),
    }


def _subject(tmp_path):
    surf = tmp_path / "subj" / "surf"
    surf.mkdir(parents=True)
    for h, cx in (("lh", -35.0), ("rh", 35.0)):
        white, faces = _ellipsoid(radii=(25.0, 60.0, 35.0), centre=(cx, 0, 0))
        pial = (white - [cx, 0, 0]) * 1.08 + [cx, 0, 0]
        for name, p in (("white", white), ("pial", pial), ("inflated", pial)):
            nfs.write_geometry(str(surf / f"{h}.{name}"), p, faces.astype(np.int32),
                               volume_info=_volume_info())  # fmt: skip
        nfs.write_morph_data(str(surf / f"{h}.curv"), np.sin(white[:, 1] / 5).astype(np.float32))
    return tmp_path / "subj", len(white)


def test_cli_draws_a_surface_pair_and_a_volume(tmp_path):
    from PIL import Image

    from fastfuncstuff.cli.util_surfplot import main

    subj, n = _subject(tmp_path)
    for h in ("lh", "rh"):
        g = nib.gifti.GiftiImage()
        g.meta["subject"] = str(subj)
        da = nib.gifti.GiftiDataArray(np.linspace(-5, 5, n).astype(np.float32), intent=0)
        da.meta["Name"] = "tstat"
        da.meta["StatCode"], da.meta["StatParams"] = "3", "40"
        g.add_gifti_data_array(da)
        nib.save(g, str(tmp_path / f"stat.{h}.func.gii"))
    out = tmp_path / "fig.png"
    assert main(["-input", str(tmp_path / "stat.lh.func.gii"), "-pthr", "0.01",
                 "-width", "400", "-prefix", str(out)]) == 0  # fmt: skip
    img = np.asarray(Image.open(out).convert("RGB"))
    red = (img[..., 0] > 180) & (img[..., 2] < 80)
    blue = (img[..., 2] > 180) & (img[..., 0] < 80)
    assert red.any() and blue.any()  # both signs survive and keep their hue

    # A volume read at the pial surface: x-coordinate as value, so lh negative, rh positive.
    vol = np.zeros((128, 128, 128), np.float32)
    vol[:] = np.arange(128, dtype=np.float32)[:, None, None] - 64.0
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = -64.0
    nib.save(nib.Nifti1Image(vol, aff), str(tmp_path / "x.nii.gz"))
    out = tmp_path / "vol.png"
    assert main(["-input", str(tmp_path / "x.nii.gz"), "-fs_subj", str(subj), "-depth", "1",
                 "-device", "cpu", "-bg", "transparent", "-views", "lateral", "-width", "400",
                 "-prefix", str(out)]) == 0  # fmt: skip
    rgba = np.asarray(Image.open(out))
    assert rgba.shape[2] == 4 and (rgba[..., 3] == 0).any()
    assert (tmp_path / "vol.colorbar.png").is_file()


def test_cli_flat_view_refuses_without_a_flattened_patch(tmp_path):
    from fastfuncstuff.cli.util_surfplot import main

    subj, _ = _subject(tmp_path)
    with pytest.raises(SystemExit, match="flattened patch"):
        main(["-fs_subj", str(subj), "-views", "flat", "-prefix", str(tmp_path / "f.png")])


def test_cli_qc_mode_names_figures_and_keeps_other_checks_in_the_record(tmp_path):
    import json

    from fastfuncstuff.cli.util_surfplot import main

    subj, n = _subject(tmp_path)
    for h in ("lh", "rh"):
        g = nib.gifti.GiftiImage()
        for name, arr, code in (("beta", np.linspace(-1, 1, n), None),
                                ("tstat", np.linspace(-5, 5, n), "3")):  # fmt: skip
            da = nib.gifti.GiftiDataArray(arr.astype(np.float32), intent=0)
            da.meta["Name"] = name
            if code:
                da.meta["StatCode"], da.meta["StatParams"] = code, "40"
            g.add_gifti_data_array(da)
        nib.save(g, str(tmp_path / f"b.{h}.func.gii"))
    qc = tmp_path / "qc"
    common = ["-input", str(tmp_path / "b.lh.func.gii"), "-fs_subj", str(subj), "-width", "300",
              "-views", "lateral", "-qc", str(qc), "-qc_label", "task-x.native"]  # fmt: skip
    assert main([*common, "-brick", "auto", "-pthr", "0.01", "-qc_check", "stats"]) == 0
    assert main([*common, "-qc_check", "beta", "-qc_step", "2"]) == 0
    assert (qc / "65.surface.01-stats.task-x.native.png").is_file()
    assert (qc / "65.surface.02-beta.task-x.native.png").is_file()
    rec = json.loads((qc / "records" / "65.surface.task-x.native.json").read_text())
    assert [f["check"] for f in rec["figures"]] == ["stats", "beta"]
    assert 0 < rec["metrics"]["stats.drawn_frac"]["value"] < 1
    assert rec["metrics"]["beta.drawn_frac"]["value"] == 1.0  # no threshold: all drawn


def test_borders_draw_where_the_label_changes_in_the_region_colour():
    from fastfuncstuff.surface.render import Borders

    pos, faces = _ellipsoid(n=8000)
    labels = np.where(pos[:, 1] > 0, 1, 0)  # anterior half is region 1
    scene = HemiScene(
        "lh", {"lateral": pos}, {"lateral": faces}, np.zeros(len(pos), np.float32),
        underlay_mode="off", closed={"lateral": True},
        borders=Borders(labels, {1: (0, 255, 0)}, names={1: "front"}, show_names=True),
    )  # fmt: skip
    anchors: list = []
    img = render_panel(scene, "lateral", px_per_mm=2.0, background=(0, 0, 0), anchors=anchors)
    green = (img[..., 1] > 150) & (img[..., 0] < 100) & (img[..., 2] < 100)
    # lh lateral: anterior on the left, so the y = 0 boundary runs down the middle of
    # the panel -- a thin line (vertex labels zig-zag it by a triangle at most).
    cols = np.flatnonzero(green.any(axis=0))
    assert green.any() and abs(cols.mean() - img.shape[1] / 2) < 4
    assert cols.max() - cols.min() < 0.1 * img.shape[1]
    assert green.sum() < 4 * img.shape[0]  # a line, not a filled region
    ((x, _, name),) = anchors
    assert name == "front" and x < img.shape[1] / 2  # named inside its own half
    scene.borders = None
    plain = render_panel(scene, "lateral", px_per_mm=2.0, background=(0, 0, 0))
    assert not ((plain[..., 1] > 150) & (plain[..., 0] < 100)).any()


def test_roi_files_find_freesurfer_names_and_one_hemisphere_files_partner(tmp_path):
    from fastfuncstuff.surface.labels import roi_files

    label = tmp_path / "subj" / "label"
    label.mkdir(parents=True)
    for f in ("lh.aparc.annot", "rh.aparc.annot", "lh.V1_exvivo.label", "rh.V1_exvivo.label",
              "lh.only.label"):  # fmt: skip
        (label / f).write_text("")
    mine = tmp_path / "mine.lh.label"
    mine.write_text("")
    subj = tmp_path / "subj"
    assert roi_files(["aparc", "V1_exvivo"], "rh", subj) == [
        str(label / "rh.aparc.annot"), str(label / "rh.V1_exvivo.label")]  # fmt: skip
    # a file given for lh: rh's partner is looked for by swapping the name, and a
    # hemisphere without one simply gets no outline from it
    assert roi_files([str(mine)], "lh", subj) == [str(mine)]
    assert roi_files([str(mine)], "rh", subj) == []
    assert roi_files(["only"], "rh", subj) == []  # exists for lh only
    with pytest.raises(ValueError, match="not found"):
        roi_files(["nope"], "lh", subj)


def test_cli_rois_outline_a_label_given_for_one_hemisphere(tmp_path):
    from PIL import Image

    from fastfuncstuff.cli.util_surfplot import main

    subj, n = _subject(tmp_path)
    (subj / "label").mkdir()
    white, _ = nfs.read_geometry(str(subj / "surf" / "lh.white"))
    ids = np.flatnonzero(white[:, 1] > 0)
    rows = "".join(f"{v} 0 0 0 0\n" for v in ids)
    (subj / "label" / "lh.front.label").write_text(f"#!ascii\n{len(ids)}\n{rows}")
    out = tmp_path / "roi.png"
    assert main(["-fs_subj", str(subj), "-rois", str(subj / "label" / "lh.front.label"),
                 "-roi_color", "#00ff00", "-views", "lateral", "-width", "400", "-plain",
                 "-prefix", str(out)]) == 0  # fmt: skip
    img = np.asarray(Image.open(out).convert("RGB"))
    green = (img[..., 1] > 150) & (img[..., 0] < 100) & (img[..., 2] < 100)
    left, right = green[:, : img.shape[1] // 2], green[:, img.shape[1] // 2 :]
    assert left.any() and not right.any()  # lh outlined, rh has no partner file
    with pytest.raises(SystemExit, match="no label 'X'"):
        main(["-fs_subj", str(subj), "-rois", "front", "-roi_labels", "X",
              "-prefix", str(tmp_path / "x.png")])  # fmt: skip
