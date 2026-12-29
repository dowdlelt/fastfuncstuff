"""Placing a surface: known borders are found, triangles never cross, held vertices stay."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from fastfuncstuff.surface.agreement import (
    compare_surfaces,
    gray_volume,
    surface_faults,
    thickness,
)
from fastfuncstuff.surface.crossing import (
    crossing_faces,
    folded_faces,
    gap_ahead,
    move_without_crossing,
    uncross,
)
from fastfuncstuff.surface.icosphere import icosphere
from fastfuncstuff.surface.mesh import MeshTopology, vertex_normals
from fastfuncstuff.surface.place import (
    NO_PIAL,
    PIAL,
    WHITE,
    BorderStats,
    Round,
    _Mesh,
    average_with_neighbours,
    even_white,
    held_near_subcortex,
    place_surface,
)

CPU = torch.device("cpu")
STATS = BorderStats(white_mean=110.0, gray_mean=70.0, gray_std=10.0)


def _sphere(radius, level=4):
    ico = icosphere(level)
    v = np.asarray(ico.vertices, np.float64)
    f = np.asarray(ico.faces[-1], np.int32)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (n * v[f[:, 0]]).sum() < 0:
        f = f[:, ::-1].copy()
    return radius * v, f


def _ball(white=12.0, pial=15.0, n=48):
    """White ball, gray shell, dark outside; borders blurred over a voxel as in a scan."""
    tkr = np.eye(4)
    tkr[:3, 3] = -(n - 1) / 2
    r = np.linalg.norm(np.stack(np.indices((n,) * 3)) - (n - 1) / 2, axis=0)
    step = lambda at: np.clip(r - at + 0.5, 0, 1)  # noqa: E731
    return (110 - 40 * step(white) - 50 * step(pial)).astype(np.float32), tkr


def _two_sheets(gap):
    """Two flat triangulated squares facing each other, ``gap`` apart in z."""
    g = np.stack(np.meshgrid(np.arange(9.0), np.arange(9.0), indexing="ij"), -1).reshape(-1, 2)
    q = np.array([[i * 9 + j, i * 9 + j + 9, i * 9 + j + 1] for i in range(8) for j in range(8)])
    w = np.array(
        [[i * 9 + j + 9, i * 9 + j + 10, i * 9 + j + 1] for i in range(8) for j in range(8)]
    )
    up = np.concatenate([q, w])
    low = np.c_[g, np.zeros(81)]
    # Shifted, so no edge of one lies in the plane of an edge of the other.
    high = np.c_[g + [0.31, 0.17], np.full(81, gap)]
    return np.concatenate([low, high]), np.concatenate([up, up[:, ::-1] + 81]).astype(np.int32)


def test_crossing_faces_agrees_with_every_pair_tested_by_geometry():
    """Random triangle soup against a separate test: the planes' intervals on their line."""
    rng = np.random.default_rng(3)
    centre = rng.uniform(0, 6, (150, 1, 3))
    tri = centre + rng.normal(0, 0.6, (150, 3, 3))

    def interval(t, n, d, line):
        h = t @ n - d
        pts = [
            t[a] + (h[a] / (h[a] - h[b])) * (t[b] - t[a])
            for a, b in ((0, 1), (1, 2), (2, 0))
            if h[a] * h[b] < 0
        ]
        return sorted(p @ line for p in pts)

    want = np.zeros(150, bool)
    for i in range(150):
        ni = np.cross(tri[i, 1] - tri[i, 0], tri[i, 2] - tri[i, 0])
        for j in range(i):
            nj = np.cross(tri[j, 1] - tri[j, 0], tri[j, 2] - tri[j, 0])
            line = np.cross(ni, nj)
            a = interval(tri[i], nj, nj @ tri[j, 0], line)
            b = interval(tri[j], ni, ni @ tri[i, 0], line)
            if a and b and a[0] < b[1] and b[0] < a[1]:
                want[[i, j]] = True
    got = crossing_faces(tri.reshape(-1, 3), np.arange(450).reshape(-1, 3))
    assert want.sum() > 20
    np.testing.assert_array_equal(got, want)


def test_faces_with_a_shared_corner_can_cross():
    v = np.array([[0, 0, 0], [2, -1, 0], [2, 1, 0], [2, 0, -1], [2, 0.1, 1], [2, 5, 1]], float)
    assert crossing_faces(v, np.array([[0, 1, 2], [0, 3, 4]])).all()
    assert not crossing_faces(v, np.array([[0, 1, 2], [0, 4, 5]])).any()


def test_a_move_stops_before_the_far_bank():
    v, f = _two_sheets(1.0)
    step = np.zeros_like(v)
    bump = 0.8 * np.exp(-((v[:, :2] - 4) ** 2).sum(axis=1) / 6)
    step[:81, 2], step[81:, 2] = bump[:81], -bump[81:]
    assert crossing_faces(v + step, f).any()
    out, shortened = move_without_crossing(v, f, step)
    assert shortened > 0
    assert not crossing_faces(out, f).any()
    assert out[40, 2] > 0.05  # shortened, not refused
    # Written as float32, as a surface file is, it is the same surface.
    np.testing.assert_array_equal(out.astype(np.float32), out)


def test_a_free_move_is_not_shortened():
    v, f = _two_sheets(3.0)
    step = np.zeros_like(v)
    step[:81, 2] = 0.5
    out, shortened = move_without_crossing(v, f, step)
    assert shortened == 0
    np.testing.assert_allclose(out, v + step, atol=1e-6)


def test_gap_ahead_is_the_distance_to_the_far_bank():
    v, f = _two_sheets(2.5)
    n = np.zeros_like(v)
    n[:81, 2], n[81:, 2] = 1, -1
    gap = gap_ahead(v, f, n, reach=6.0)
    inner = (v[:, :2] > 1).all(1) & (v[:, :2] < 7).all(1)
    np.testing.assert_allclose(gap[inner], 2.5, atol=1e-5)
    np.testing.assert_allclose(gap_ahead(v, f, -n, reach=6.0), 6.0)  # behind: nothing


def test_uncross_undoes_a_poke_through_and_nothing_else():
    v, f = _two_sheets(1.0)
    v[40, 2] = 1.6  # one vertex pushed through the other sheet
    assert crossing_faces(v, f).any()
    out = uncross(v, f)
    assert not crossing_faces(out, f).any()
    assert (out != v).any(axis=1).sum() < 40
    clean, _ = _two_sheets(1.0)
    np.testing.assert_array_equal(uncross(clean, f), clean)


def test_folded_faces_finds_a_flipped_triangle():
    v, f = _two_sheets(3.0)
    assert not folded_faces(v, f).any()
    v[40, :2] += [2.4, 0]  # past its neighbour, in the plane
    assert folded_faces(v, f).any()


@pytest.mark.parametrize("start", [10.8, 13.4])
def test_white_finds_the_border_from_either_side(start):
    image, tkr = _ball()
    v, f = _sphere(start)
    x = place_surface(v, f, image, tkr, STATS, WHITE, device=CPU)
    r = np.linalg.norm(x, axis=1)
    # The level is 55% of the way up from gray, on a ramp one voxel wide.
    assert abs(np.median(r) - 11.95) < 0.08
    assert np.percentile(np.abs(r - np.median(r)), 99) < 0.15
    assert surface_faults(x, f) == {"crossing": 0, "folded": 0}


def test_white_border_does_not_depend_on_how_bright_the_gray_is_there():
    """Bright gray on one side, as in motor cortex: one level for all is too far out there."""
    image, tkr = _ball()
    r = np.linalg.norm(np.stack(np.indices(image.shape)) - 23.5, axis=0)
    gray = np.where(np.indices(image.shape)[0] > 23.5, 82.0, 70.0)
    inner, outer = np.clip(r - 11.5, 0, 1), np.clip(r - 14.5, 0, 1)
    image = (110 - (110 - gray) * inner - (gray - 20) * outer).astype(np.float32)
    v, f = _sphere(11.0)
    out = place_surface(v, f, image, tkr, STATS, WHITE, device=CPU)
    radius = np.linalg.norm(out, axis=1)
    for side in (v[:, 0] > 7, v[:, 0] < -7):
        assert abs(np.median(radius[side]) - 12.0) < 0.12


def _ball_with_shelf(shelf_end):
    """The ball with bright gray up to ``shelf_end`` on one side, then a steep second fall."""
    image, tkr = _ball()
    r = np.linalg.norm(np.stack(np.indices(image.shape)) - 23.5, axis=0)
    near = np.where(np.indices(image.shape)[0] > 23.5, 94.0, 70.0)
    drops = [np.clip(r - at + 0.5, 0, 1) for at in (12.0, shelf_end, 17.0)]
    image = 110 - (110 - near) * drops[0] - (near - 60) * drops[1] - 40 * drops[2]
    return image.astype(np.float32), tkr


@pytest.mark.parametrize("start, shelf_end", [(11.5, 14.0), (13.8, 15.0)])
def test_white_stops_at_the_first_drop_where_bright_gray_makes_a_shelf(start, shelf_end):
    """White, 2 or 3 mm of bright gray, then darker: the border is the first drop.

    From outside a wide shelf, the white must be looked for far enough inwards.
    """
    image, tkr = _ball_with_shelf(shelf_end)
    v, f = _sphere(start)
    shelf_side, plain_side = v[:, 0] > 7, v[:, 0] < -7
    radius, unruled = (
        np.linalg.norm(place_surface(v, f, image, tkr, STATS, p, device=CPU), axis=1)
        for p in (WHITE, replace(WHITE, shelf=(8.0, 9.0)))
    )
    assert abs(np.median(radius[plain_side]) - 12.0) < 0.12
    # On so small a ball the averaging mixes in the plain side, and one unit of brightness is
    # 0.06 mm on the shallow first drop.
    assert abs(np.median(radius[shelf_side]) - 12.0) < 0.3
    assert np.median(radius[shelf_side]) < np.median(unruled[shelf_side]) - 1.0


@pytest.mark.parametrize(("start", "shelf_end", "steps"), [(13.0, 14.0, 2), (13.8, 15.0, 3)])
def test_a_short_second_look_does_not_undo_the_first(start, shelf_end, steps):
    """The second round sees 1 mm inwards, not to the clean white the first round read.

    The first round stops part-way, with the border within that 1 mm. Reading the white
    afresh there, the second went back out (12.5 to 12.9) or stayed (12.8).
    """
    image, tkr = _ball_with_shelf(shelf_end)
    v, f = _sphere(start)
    rounds = (Round(0.0, 2.5, 2.5, steps, deeper=2.0), Round(0.0, 1.0, 1.0, 12))
    out = place_surface(v, f, image, tkr, STATS, replace(WHITE, rounds=rounds), device=CPU)
    assert abs(np.median(np.linalg.norm(out, axis=1)[v[:, 0] > 7]) - 12.0) < 0.3


def _layers(*steps):
    """A ball of white matter whose brightness falls by ``drop`` at each radius ``at``."""
    tkr = np.eye(4)
    tkr[:3, 3] = -23.5
    r = np.linalg.norm(np.stack(np.indices((48,) * 3)) - 23.5, axis=0)
    image = 110 - sum(drop * np.clip(r - at + 0.5, 0, 1) for at, drop in steps)
    return image.astype(np.float32), tkr


def test_white_moves_in_where_it_leaves_no_room_for_gray():
    """Beyond a narrow shelf, 0.7 mm from the dark, only the missing room gives it away."""
    image, tkr = _layers((12.0, 18), (13.2, 22), (13.9, 50))
    v, f = _sphere(13.2)
    v = v.astype(np.float32).astype(np.float64)
    hold = v[:, 0] < -5
    x = place_surface(v, f, image, tkr, STATS, WHITE, hold=hold, device=CPU)
    np.testing.assert_array_equal(x[hold], v[hold])
    radius = np.linalg.norm(x, axis=1)[v[:, 0] > 0]
    assert abs(np.median(radius) - 12.0) < 0.25
    unmended = place_surface(v, f, image, tkr, STATS, replace(WHITE, room=(0.0, 0.0)), device=CPU)
    assert np.median(np.linalg.norm(unmended, axis=1)) > 12.6


def test_truly_thin_cortex_keeps_its_white():
    """It has little room too. The known cost is 0.2-0.3 mm, not the whole of the lack."""
    image, tkr = _layers((12.0, 40), (13.0, 50))
    v, f = _sphere(12.5)
    x = place_surface(v, f, image, tkr, STATS, WHITE, device=CPU)
    assert abs(np.median(np.linalg.norm(x, axis=1)) - 12.0) < 0.3


def test_smoothing_flattens_ripples_but_not_crowns():
    """At full strength, flattening every bend held the rim of this lens 0.25 mm inside."""
    axes = np.array([12.0, 12.0, 4.0])

    def outside(p):
        k = np.linalg.norm(p / axes, axis=-1)
        return k * (k - 1) / np.linalg.norm(p / axes**2, axis=-1)

    image, tkr = _ball()
    r = outside(np.stack(np.indices(image.shape), -1) - 23.5)
    lens = 110 - 40 * np.clip(r + 0.5, 0, 1) - 50 * np.clip(r - 2.5, 0, 1)
    v, f = _sphere(1.0)
    v = v * axes
    strong = replace(WHITE, curvature=1.0, room=(0.0, 0.0))
    x = place_surface(v, f, lens.astype(np.float32), tkr, STATS, strong, device=CPU)
    rim = np.linalg.norm(v[:, :2], axis=1) > 11.8
    assert abs(np.median(outside(x)[rim])) < 0.12

    v, f = _sphere(12.0)
    v *= 1 + np.random.default_rng(0).normal(0, 0.0125, (len(v), 1))
    x = place_surface(v, f, image, tkr, STATS, replace(WHITE, image=0.0), device=CPU)
    assert np.linalg.norm(x, axis=1).std() < 0.5 * np.linalg.norm(v, axis=1).std()


def test_a_steady_slope_is_no_shelf():
    """Bright past the first drop, but with no second fall: the ordinary level holds."""
    image, tkr = _ball()
    r = np.linalg.norm(np.stack(np.indices(image.shape)) - 23.5, axis=0)
    image = np.clip(110 - 11 * (r - 11), 20, 110).astype(np.float32)
    v, f = _sphere(12.0)
    with_rule, without = (
        np.median(np.linalg.norm(place_surface(v, f, image, tkr, STATS, p, device=CPU), axis=1))
        for p in (WHITE, replace(WHITE, shelf=(8.0, 9.0)))
    )
    assert abs(with_rule - without) < 0.1


def test_white_is_read_deeper_than_the_border_is_looked_for():
    """From 1.6 mm outside, a 1.7 mm look ends in the edge itself, short of clean white."""
    image, tkr = _ball_with_shelf(15.0)
    v, f = _sphere(13.6)
    off = {}
    for deeper in (0.0, 2.0):
        params = replace(WHITE, rounds=(Round(0.0, 1.7, 2.5, 6, deeper=deeper),))
        out = place_surface(v, f, image, tkr, STATS, params, device=CPU)
        off[deeper] = abs(np.median(np.linalg.norm(out, axis=1)[v[:, 0] > 7]) - 12.0)
    assert off[0.0] > 0.5
    assert off[2.0] < 0.3


def test_pial_goes_out_to_the_dark_and_gives_the_thickness():
    image, tkr = _ball()
    v, f = _sphere(12.0)
    x = place_surface(v, f, image, tkr, STATS, PIAL, device=CPU)
    # 1.4 SD below gray is 56, which the ramp from 70 to 20 passes at 14.78.
    assert abs(np.median(np.linalg.norm(x, axis=1)) - 14.78) < 0.12
    assert abs(np.median(thickness(v, x, f)) - 2.78) < 0.12
    assert surface_faults(x, f) == {"crossing": 0, "folded": 0}


def test_an_uneven_white_does_not_jam_the_way_to_the_pial():
    """Moving each vertex for itself left 38% of this one stuck in plain gray matter."""
    image, tkr = _ball(white=12.0, pial=17.0)
    v, f = _sphere(12.0)
    ripple = average_with_neighbours(np.random.default_rng(0).normal(size=(len(v), 1)), f, 3)
    white = v * (1 + 0.05 * ripple / ripple.std())
    x = place_surface(white, f, image, tkr, STATS, PIAL, device=CPU, white=white)
    assert (np.linalg.norm(x, axis=1) < 16.3).mean() < 0.02
    assert not crossing_faces(x, f).any()


def test_a_pial_left_short_by_the_first_round_still_gets_there():
    image, tkr = _ball()
    v, f = _sphere(12.0)
    # Two steps instead of twenty: far from the dark, as beside a crowded fold.
    rounds = (replace(PIAL.rounds[0], iterations=2), *PIAL.rounds[1:])
    stats = BorderStats(110.0, 70.0, 10.0)
    out = place_surface(v, f, image, tkr, stats, replace(PIAL, rounds=rounds), white=v)
    assert np.median(np.linalg.norm(out, axis=1)) == pytest.approx(15.0, abs=0.4)


def test_two_banks_with_no_dark_between_them_meet_halfway():
    """A sulcus too tight to see: all gray between two white blocks 5 mm apart."""
    v, f = _two_sheets(5.0)
    v[:, :2] = v[:, :2] * 0.9 + 6
    v[:, 2] += 8
    f = f.copy()
    image = np.full((20, 20, 22), 70.0, np.float32)
    image[:, :, :8] = image[:, :, 14:] = 110
    x = place_surface(v, f, image, np.eye(4), STATS, PIAL, device=CPU)
    inner = ((v[:, :2] > 8) & (v[:, :2] < 11)).all(axis=1)
    low, high = x[:81][inner[:81], 2], x[81:][inner[81:], 2]
    assert not crossing_faces(x, f).any()
    assert abs(low.mean() - 10.5) < 0.4 and abs(high.mean() - 10.5) < 0.4


def test_pial_keeps_off_the_white_where_the_image_says_nothing():
    v, f = _sphere(12.0)
    _, tkr = _ball()
    image = np.full((48, 48, 48), 70.0, np.float32)  # gray everywhere, no border to find
    x = place_surface(v, f, image, tkr, STATS, PIAL, device=CPU, white=v)
    assert np.linalg.norm(x, axis=1).min() > 12.5
    both = np.concatenate([v, x])
    assert not crossing_faces(both, np.concatenate([f, f + len(v)])).any()


def test_a_place_without_a_border_follows_the_cortex_around_it():
    image, tkr = _ball()
    r = np.linalg.norm(np.stack(np.indices(image.shape)) - 23.5, axis=0)
    image[24:][r[24:] > 13] = 70  # gray without end on the +x side
    v, f = _sphere(12.0)
    x = place_surface(v, f, image, tkr, STATS, PIAL, device=CPU, white=v)
    r = np.linalg.norm(x, axis=1)
    beside = (v[:, 0] > 1.0) & (v[:, 0] < 2.5)
    assert beside.sum() > 50
    # Left alone it would sit at the least depth, 12.8; the border around is at 14.78. The
    # carried-in distance pulls weakly on purpose, so it need not arrive.
    assert 13.4 < np.median(r[beside]) < 15.0


def test_a_patch_moves_alone_and_as_it_would_in_the_whole_mesh():
    image, tkr = _ball()
    v, f = _sphere(11.2, level=5)
    v = v.astype(np.float32).astype(np.float64)
    hold = v[:, 2] < 9.5
    assert 0.02 < (~hold).mean() < 0.3
    x = place_surface(v, f, image, tkr, STATS, WHITE, hold=hold, device=CPU)
    np.testing.assert_array_equal(x[hold], v[hold])
    core = v[:, 2] > 10.5
    assert abs(np.median(np.linalg.norm(x[core], axis=1)) - 11.95) < 0.08
    from fastfuncstuff.surface.place import _place

    whole = _place(v, f, ~hold, image, tkr, STATS, WHITE, CPU, None)
    np.testing.assert_allclose(x, whole, atol=2e-5)
    # A pial step is averaged over neighbours too, and must not reach past the held ones.
    pial = place_surface(v, f, image, tkr, STATS, PIAL, hold=hold, device=CPU)
    np.testing.assert_array_equal(pial[hold], v[hold])
    whole = _place(v, f, ~hold, image, tkr, STATS, PIAL, CPU, None)
    np.testing.assert_allclose(pial, whole, atol=2e-5)


def test_vertices_beside_a_subcortical_structure_are_held():
    v, f = _sphere(10.0)
    tkr = np.eye(4)
    tkr[:3, 3] = -15
    seg = np.zeros((31, 31, 31), np.int16)
    seg[:, :, 25:29] = 10  # thalamus, on the far side of the top
    held = held_near_subcortex(v, f, seg, tkr)
    n = vertex_normals(v, MeshTopology.from_faces(f, len(v)))
    assert held[n[:, 2] > 0.95].all()
    assert not held[n[:, 2] < 0.5].any()


def test_hippocampus_holds_only_when_asked_for():
    v, f = _sphere(10.0)
    tkr = np.eye(4)
    tkr[:3, 3] = -15
    seg = np.zeros((31, 31, 31), np.int16)
    seg[:, :, 25:29] = 17
    top = v[:, 2] > 9.5
    assert not held_near_subcortex(v, f, seg, tkr).any()
    assert held_near_subcortex(v, f, seg, tkr, structures=NO_PIAL)[top].all()


def test_pial_stops_at_a_thin_dark_line_before_dura():
    """In an image smoothed by 0.4 mm the line fades, and one vertex in twenty passed 15.9."""
    image, tkr = _ball()
    r = np.linalg.norm(np.stack(np.indices(image.shape)) - 23.5, axis=0)
    dura = 45 * np.clip(r - 15.4 + 0.5, 0, 1) * np.clip(17.4 - r + 0.5, 0, 1)
    v, f = _sphere(12.0)
    x = place_surface(v, f, image + dura.astype(np.float32), tkr, STATS, PIAL, device=CPU, white=v)
    assert np.percentile(np.linalg.norm(x, axis=1), 95) < 15.6


def test_the_second_look_does_not_see_past_a_faint_line():
    from fastfuncstuff.surface.place import _falls_to

    t = torch.arange(0, 5, 1.0)
    # Gray, a line too faint to be dark, dura, and the dark behind it; then plain gray and dark.
    profile = torch.tensor([[70.0, 60, 75, 75, 20], [70, 70, 65, 40, 20]])
    s, seen = _falls_to(profile, t, level=50.0, rise=4.0)
    assert seen.tolist() == [False, True]
    assert s[1] == 3


def test_averaging_counts_the_vertex_itself():
    v, f = _sphere(10.0, level=2)
    out = average_with_neighbours(v, f, 1)
    ring = np.unique(f[(f == 7).any(axis=1)])  # vertex 7 and its neighbours
    np.testing.assert_allclose(out[7], v[ring].mean(axis=0), atol=1e-12)


def test_a_surface_is_no_distance_from_itself_and_a_known_one_from_another():
    v, f = _sphere(10.0, level=5)
    same = compare_surfaces(v, v, f)
    assert max(same.values()) < 1e-5
    assert abs(compare_surfaces(v, v * 1.05, f)["median"] - 0.5) < 0.01


def test_stats_file_is_read_by_name(tmp_path):
    p = tmp_path / "autodet.gw.stats.lh.dat"
    p.write_text("hemicode 1\ngray_std 9.5\nwhite_mean 105.0\ngray_mean 68.0\n")
    assert BorderStats.read(p) == BorderStats(105.0, 68.0, 9.5)
    p.write_text("hemicode 1\n")
    with pytest.raises(ValueError, match="white_mean"):
        BorderStats.read(p)


@pytest.mark.parametrize("scale", [1.0, 3.9])
def test_brightness_is_measured_beside_the_first_mesh_on_any_scale(scale, tmp_path):
    image, tkr = _ball()
    noise = np.random.default_rng(0).normal(0, 5, image.shape)
    v, f = _sphere(12.0)
    got = BorderStats.measure(v, f, (image + noise) * scale, tkr)
    assert got.white_mean == pytest.approx(110 * scale, abs=2 * scale)
    assert got.gray_mean == pytest.approx(70 * scale, abs=2 * scale)
    # Averaging between voxels takes some of the noise away.
    assert 2 * scale < got.gray_std < 6 * scale
    got.write(tmp_path / "stats")
    back = BorderStats.read(tmp_path / "stats")
    assert vars(back) == pytest.approx(vars(got), abs=1e-5)


def test_an_image_with_dark_white_matter_is_refused():
    image, tkr = _ball()
    v, f = _sphere(12.0)
    with pytest.raises(ValueError, match="T1-weighted"):
        BorderStats.measure(v, f, 200 - image, tkr)


def test_a_patch_wants_the_brightness_its_surface_was_placed_with():
    from fastfuncstuff.cli.util_placesurf import main

    with pytest.raises(SystemExit, match="-save_stats"):
        main("-surf pial -in lh.pial -patch p.label -image t1.nii -out lh.pial2".split())


def test_the_gray_spread_for_the_pial_does_not_hang_on_the_first_mesh():
    image, tkr = _ball(24.0, 27.0, 72)
    # Gray that darkens outwards, so what a mesh reads depends on where it lies.
    r = np.linalg.norm(np.stack(np.indices(image.shape)) + tkr[0, 3], axis=0)
    image = image - 12 * np.clip(r - 24, 0, 3)
    noisy = image + np.random.default_rng(0).normal(0, 3, image.shape)
    first, last = [], []
    for radius in (24.0, 24.5):
        v, f = _sphere(radius)
        stats = BorderStats.measure(v, f, noisy, tkr)
        white = place_surface(v, f, noisy, tkr, stats, WHITE)
        first.append(stats.gray_std)
        last.append(BorderStats.measure_for_pial(white, f, noisy, tkr).gray_std)
    assert max(first) > 1.1 * min(first)
    assert max(last) < 1.03 * min(last)


def test_gray_volume_is_that_of_the_solid_between_the_surfaces():
    v, f = _sphere(1.0)

    def inside(x):
        t = x[f]
        return np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6

    white, pial = 12 * v, 15 * v
    got = gray_volume(white, pial, f)
    assert (got > 0).all()
    assert got.sum() == pytest.approx(inside(pial) - inside(white), rel=1e-9)


def test_a_first_mesh_too_deep_in_places_does_not_widen_the_gray():
    image, tkr = _ball()
    noisy = image + np.random.default_rng(0).normal(0, 10, image.shape)
    v, f = _sphere(12.0)
    good = BorderStats.measure(v, f, noisy, tkr)
    v[v[:, 2] > 6] *= 8 / 12  # a quarter of it, now deep in white matter
    got = BorderStats.measure(v, f, noisy, tkr)
    # 8% wider; the median distance from the median came out 90% wider.
    assert got.gray_std == pytest.approx(good.gray_std, rel=0.15)


def test_a_vessel_brighter_than_white_matter_does_not_draw_the_white_out():
    image, tkr = _ball()
    at = np.stack(np.indices(image.shape)) - 23.5
    vessel = (np.hypot(at[0], at[1]) < 2.5) & (at[2] > 12) & (at[2] < 15)
    image[vessel] = 200
    v, f = _sphere(12.6)
    x = place_surface(v, f, image, tkr, STATS, WHITE, device=CPU)
    under = (np.hypot(x[:, 0], x[:, 1]) < 1.5) & (x[:, 2] > 0)
    assert np.linalg.norm(x[under], axis=1).max() < 12.3


def test_shading_along_the_white_is_divided_out():
    # Large against the 10 mm reach. Without noise the gray spread is near zero, and the rule
    # that makes room for gray, which counts in it, would answer to the smallest shading.
    image, tkr = _ball(36.0, 39.0, 96)
    image = image + np.random.default_rng(0).normal(0, 5, image.shape)
    v, f = _sphere(36.0)
    # From 15% too dark on one side of the ball to 15% too bright on the other.
    z = np.arange(image.shape[2]) + tkr[2, 3]
    shaded = image * (1 + 0.15 * z / 36)

    def error(img):
        out = place_surface(v, f, img, tkr, BorderStats.measure(v, f, img, tkr), WHITE)
        return np.percentile(abs(np.linalg.norm(out, axis=1) - 36), 90)

    plain, before, after = error(image), error(shaded), error(even_white(v, f, shaded, tkr))
    assert before > plain + 0.05
    assert after < plain + 0.3 * (before - plain)


def test_evening_leaves_an_even_image_alone():
    image, tkr = _ball()
    v, f = _sphere(12.0)
    np.testing.assert_allclose(even_white(v, f, image, tkr), image, rtol=0.01)


def test_plain_loops_match_the_tensor_version():
    """The CPU loops for the neighbour mean and the bend, against what a GPU runs."""
    from fastfuncstuff.surface.place import _Mesh

    v, f = _sphere(5.0, 3)[:2]
    # One vertex without a face: it has no mean, and must not stop the others.
    x = torch.as_tensor(np.r_[v, [[9.0, 9.0, 9.0]]], dtype=torch.float32)
    x = x + 0.05 * torch.randn(x.shape, generator=torch.Generator().manual_seed(0))
    mesh = _Mesh(f, len(x), torch.device("cpu"))
    assert mesh.loops
    n = mesh.normals(x)
    got = [mesh.mean(x), mesh.mean(x[:, 0]), mesh.bend(x, n)]
    mesh.loops = False
    want = [mesh.mean(x), mesh.mean(x[:, 0]), mesh.bend(x, n)]
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5, equal_nan=True)
    assert torch.isfinite(got[0][:-1]).all()


def test_topology_is_kept_only_for_the_same_faces():
    from fastfuncstuff.surface.mesh import topology_of

    f = np.array([[0, 1, 2], [0, 2, 3]])
    first = topology_of(f)
    assert topology_of(f.astype(np.int32)) is first
    assert topology_of(f, 6).n_vertices == 6
    assert topology_of(f).n_vertices == 4
    f[1] = [1, 2, 3]  # changed in place by its owner
    assert (topology_of(f).faces == f).all()


def test_normals_sum_every_triangle_of_a_vertex_and_none_of_a_loose_one():
    v, f = _sphere(10.0, 3)
    v = np.random.default_rng(0).normal(0, 0.1, v.shape) + v
    loose = np.vstack([v, [[0.0, 0.0, 0.0]]])
    mesh = _Mesh(f, len(loose), torch.device("cpu"))
    n = mesh.normals(torch.as_tensor(loose, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(n[:-1], vertex_normals(v, MeshTopology.from_faces(f)), atol=1e-5)
    np.testing.assert_array_equal(n[-1], 0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_normals_are_the_same_every_time_on_a_gpu():
    """Adding triangles to their corners from many threads made every run's white its own."""
    v, f = _sphere(10.0, 6)
    device = torch.device("cuda")
    x = torch.as_tensor(v, dtype=torch.float32, device=device)
    mesh = _Mesh(f, len(v), device)
    first = mesh.normals(x)
    assert all(torch.equal(first, mesh.normals(x)) for _ in range(20))
