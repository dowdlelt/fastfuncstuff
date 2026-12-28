"""Handle removal: known handles, with the right answer set by the image."""

import numpy as np
import pytest

from fastfuncstuff.surface.crossing import crossing_faces
from fastfuncstuff.surface.handles import (
    CUT,
    FILL,
    HandleOptions,
    _worth_searching,
    cut_and_seal,
    edge_table,
    euler_number,
    remove_handles,
    smooth_staircase,
)

WHITE, GREY = 110.0, 70.0
R, r = 6.0, 2.0


def torus(nu=60, nv=20, shift=0.0):
    u, v = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a, b = 2 * np.pi * u / nu, 2 * np.pi * v / nv
    rad = R + r * np.cos(b)
    pos = np.stack([rad * np.cos(a) + shift, rad * np.sin(a), r * np.sin(b)], -1).reshape(-1, 3)
    p = lambda i, j: ((i % nu) * nv + j % nv).ravel()  # noqa: E731
    q = (p(u, v), p(u + 1, v), p(u + 1, v + 1), p(u, v + 1))
    return pos, np.concatenate([np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)])


def scan(centre=GREY, gap=False, shifts=(0.0,)):
    """White inside the torus; the hole is ``centre``; ``gap`` is a grey break at +x."""
    n = 128
    ax = (np.arange(n) - n / 2) * 0.5
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    vol = np.full((n,) * 3, GREY)
    for s in shifts:
        rad = np.hypot(x - s, y)
        vol[(rad < R) & (abs(z) < r)] = centre
        vol[np.hypot(rad - R, z) < r] = WHITE
        if gap:
            vol[(x - s > 0) & (abs(y) < 1.5) & (abs(rad - R) < r + 1)] = GREY
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = n / 2
    return vol, aff


def check_sphere(res):
    edge_table(res.faces, len(res.vertices))  # raises unless closed
    assert euler_number(res.faces, len(res.vertices)) == 2
    directed = np.concatenate([res.faces[:, [0, 1]], res.faces[:, [1, 2]], res.faces[:, [2, 0]]])
    assert len(np.unique(directed, axis=0)) == len(directed)  # consistently oriented
    assert np.array_equal(np.unique(res.faces), np.arange(len(res.vertices)))
    assert res.crossings == 0
    assert not crossing_faces(res.vertices, res.faces).any()


def test_grey_break_is_cut_there_and_nothing_else_moves():
    v, f = torus()
    vol, aff = scan(gap=True)
    res = remove_handles(v, f, vol, aff)
    check_sphere(res)
    assert [x.kind for x in res.repairs] == [CUT]
    assert np.linalg.norm(res.repairs[0].centre - [R, 0, 0]) < 1.5
    assert not res.repaired[: len(v)][np.linalg.norm(v - [R, 0, 0], axis=1) > 6].any()
    assert res.repaired[len(v) :].all()
    far = np.linalg.norm(v - [R, 0, 0], axis=1) > 6
    assert np.array_equal(res.vertices[: len(v)][far], v[far])


def test_white_hole_is_filled():
    v, f = torus()
    vol, aff = scan(centre=WHITE)
    res = remove_handles(v, f, vol, aff)
    check_sphere(res)
    assert [x.kind for x in res.repairs] == [FILL]
    assert np.linalg.norm(res.repairs[0].centre) < 1.0


def test_every_handle_goes_and_threads_do_not_change_the_answer():
    pytest.importorskip("skimage")
    from skimage.measure import marching_cubes

    shifts = (-9.0, 9.0)
    vol, aff = scan(gap=True, shifts=shifts)
    solid = np.zeros(vol.shape)
    ax = (np.arange(len(vol)) - len(vol) / 2) * 0.5
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    for s in shifts:
        solid[np.hypot(np.hypot(x - s, y) - R, z) < r] = 1
    solid[(abs(x) < 6) & (abs(y) < 1) & (abs(z) < 1)] = 1
    v, f, _, _ = marching_cubes(solid, 0.5, gradient_direction="ascent")
    v = (v - aff[:3, 3]) / 2.0
    f = f.astype(np.int64)
    if np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) < 0:
        f = f[:, ::-1]
    assert euler_number(f, len(v)) <= -2
    one = remove_handles(v, f, vol, aff, threads=1)
    many = remove_handles(v, f, vol, aff, threads=3)
    check_sphere(one)
    assert np.array_equal(one.faces, many.faces)
    np.testing.assert_allclose(one.vertices, many.vertices)


def test_cutting_along_a_loop_removes_one_handle():
    v, f = torus()
    ring = np.arange(20)  # once round the tube
    pos, faces, touched = cut_and_seal(v, f, [ring])
    edge_table(faces, len(pos))
    assert euler_number(faces, len(pos)) == 2
    assert set(ring) <= set(touched[0].tolist())


def test_crossings_are_found_and_touching_is_not_crossing():
    tet = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    tf = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    two = np.concatenate([tf, tf + 4])
    assert crossing_faces(np.concatenate([tet, tet + [0.2, 0.15, 0.1]]), two).any()
    assert not crossing_faces(np.concatenate([tet, tet + [1.0, 0, 0]]), two).any()


def test_an_open_mesh_is_refused():
    v, f = torus()
    with pytest.raises(ValueError, match="not closed"):
        edge_table(f[1:], len(v))


def voxel_ball(radius):
    """The faces between a ball's voxels and the outside, as a closed staircase mesh."""
    n = int(radius) + 3
    ax = np.arange(-n, n + 1)
    ball = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1)
    ball = (ball**2).sum(-1) < radius**2
    corners, tris = [], []
    for k in range(3):
        u, w = (k + 1) % 3, (k + 2) % 3
        for side in (0, 1):
            out = ball & ~np.roll(ball, -1 if side else 1, axis=k)
            at = np.argwhere(out)
            quad = []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = at.copy()
                c[:, k] += side
                c[:, u] += a
                c[:, w] += b
                quad.append(c)
            quad = quad if side else quad[::-1]
            base = sum(len(c) for c in corners)
            m = len(at)
            corners += quad
            i = base + np.arange(m)
            tris += [np.stack([i, i + m, i + 2 * m], 1), np.stack([i, i + 2 * m, i + 3 * m], 1)]
    v, inv = np.unique(np.concatenate(corners), axis=0, return_inverse=True)
    return v - n - 0.5, inv.ravel()[np.concatenate(tris)]


def test_smoothing_finds_the_ball_under_the_voxels():
    v, f = voxel_ball(12.4)
    out = smooth_staircase(v, f, 1.0)
    volume = lambda x: np.einsum("ij,ij->", x[f[:, 0]], np.cross(x[f[:, 1]], x[f[:, 2]])) / 6  # noqa: E731
    assert volume(out) == pytest.approx(volume(v), rel=0.02)
    assert np.linalg.norm(out - v, axis=1).max() <= 0.75 + 1e-5  # float32 positions
    assert np.linalg.norm(out, axis=1).std() < 0.5 * np.linalg.norm(v, axis=1).std()
    assert not crossing_faces(out, f).any()


def test_roots_search_as_far_as_the_loops_found_near_them():
    # Searching 60 mm from every root took 65 of 73 s; no loop chosen was that long.
    def ring(x, radius):
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        return np.stack([np.full(40, x), radius * np.cos(a), radius * np.sin(a)], 1)

    pos = np.concatenate([ring(0, 0.5), ring(50, 4.0), [[0, 0, 1.0], [50, 0, 4.5], [25, 0, 0]]])
    loops = [np.arange(40), np.arange(40, 80)]
    opt = HandleOptions()
    small, large, alone = _worth_searching(pos, np.array([80, 81, 82]), loops, opt)
    assert 2 * np.pi * 0.5 < small < 12  # room for a longer loop, not for a gyrus
    assert 2 * np.pi * 4 < large < opt.max_loop_mm
    assert alone == opt.max_loop_mm
