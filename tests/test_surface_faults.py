import numpy as np
from scipy import ndimage

from fastfuncstuff.surface.faults import dark_sheet, dura_depth, faces_out, find_faults
from fastfuncstuff.surface.icosphere import icosphere
from fastfuncstuff.surface.mesh import MeshTopology

WHITE, PIAL = 24.0, 27.0


def _head(bright_shell: bool):
    """A ball of white matter in 3 mm of gray in fluid, and if asked dura 1 mm further out."""
    grid = np.stack(np.meshgrid(*[np.arange(72.0) - 35.5] * 3, indexing="ij"))
    r = np.linalg.norm(grid, axis=0)
    scan = np.where(r < WHITE, 100.0, np.where(r < PIAL, 60.0, 10.0))
    if bright_shell:
        scan[(r > PIAL + 1) & (r < PIAL + 3)] = 90.0
    affine = np.eye(4)
    affine[:3, 3] = -35.5
    noise = np.random.default_rng(0).normal(0, 2, scan.shape)
    return (ndimage.gaussian_filter(scan, 0.4) + noise).astype(np.float32), affine


def _ball():
    ball = icosphere(5)
    out, faces = ball.vertices, ball.faces[-1]
    out = out / np.linalg.norm(out, axis=1, keepdims=True)
    return out, MeshTopology.from_faces(faces.astype(np.int64), len(out))


def _found(white, pial, scan, affine, topo):
    return find_faults(white, pial, topo, np.ones(len(white), bool), scan, affine)


def test_a_pial_surface_in_dura_is_found_where_it_is_and_measured():
    scan, affine = _head(bright_shell=True)
    out, topo = _ball()
    bump = 2.0 * (np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL < 6)
    faults = _found(out * WHITE, out * (PIAL + bump)[:, None], scan, affine, topo)
    assert faults[0].kind == "pial_out"
    assert np.linalg.norm(faults[0].centre - [0, 0, 25.5]) < 3
    assert 1.2 < faults[0].mm < 2.6


def test_a_white_surface_too_deep_is_found_and_a_right_one_left_alone():
    scan, affine = _head(bright_shell=False)
    out, topo = _ball()
    dent = 1.5 * (np.arccos(np.clip(out[:, 0], -1, 1)) * WHITE < 6)
    faults = _found(out * (WHITE - dent)[:, None], out * PIAL, scan, affine, topo)
    assert faults[0].kind == "white_deep" and np.linalg.norm(faults[0].centre - [24.5, 0, 0]) < 3
    right = _found(out * WHITE, out * PIAL, scan, affine, topo)
    assert sum(f.volume for f in right) < 0.2 * faults[0].volume


def test_the_walls_of_a_pit_do_not_face_the_skull():
    # Pulled in by a thickness rule, the shoulder of a gyrus loses gray matter; only what faces out may hold dura.
    out, topo = _ball()
    tilt = np.arccos(np.clip(out[:, 2], -1, 1))
    pial = out * (PIAL - 14 * np.exp(-((tilt / 0.18) ** 2)))[:, None]
    scan, affine = _head(bright_shell=False)
    grid = np.stack(np.meshgrid(*[np.arange(72.0) - 35.5] * 3, indexing="ij"), -1)
    r = np.linalg.norm(grid, axis=-1)
    angle = np.arccos(np.clip(grid[..., 2] / np.maximum(r, 1e-6), -1, 1))
    brain = (r < PIAL - 14 * np.exp(-((angle / 0.18) ** 2))).astype(np.float32)
    free = faces_out(0.8 * pial, pial, topo, brain, affine)
    assert np.median(free[(tilt > 0.06) & (tilt < 0.16)]) < 0.6
    assert free[tilt > 1.2].min() > 0.9


def test_gray_outside_cortex_of_the_usual_thickness_is_not_a_pial_surface_too_short():
    # The far bank of a sulcus whose fluid the voxels cannot show, or the other hemisphere.
    scan, affine = _head(bright_shell=False)
    out, topo = _ball()
    grid = np.stack(np.meshgrid(*[np.arange(72.0) - 35.5] * 3, indexing="ij"), -1)
    r = np.linalg.norm(grid, axis=-1)
    near = np.arccos(np.clip(grid[..., 2] / np.maximum(r, 1e-6), -1, 1)) * PIAL < 9
    leaning = np.where(near & (r >= PIAL) & (r < PIAL + 2), 60.0, scan).astype(np.float32)
    right = _found(out * WHITE, out * PIAL, leaning, affine, topo)
    assert not [f for f in right if f.kind == "pial_short"]
    dent = 1.7 * (np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL < 8)
    short = _found(out * WHITE, out * (PIAL - dent)[:, None], scan, affine, topo)
    assert short[0].kind == "pial_short" and np.linalg.norm(short[0].centre - [0, 0, 24.7]) < 3


def test_dim_gray_with_no_second_sheet_is_left_alone():
    # The lower temporal lobe: thick cortex, darker than elsewhere, and nothing bright outside it.
    scan, affine = _head(bright_shell=False)
    out, topo = _ball()
    grid = np.stack(np.meshgrid(*[np.arange(72.0) - 35.5] * 3, indexing="ij"), -1)
    r = np.linalg.norm(grid, axis=-1)
    near = np.arccos(np.clip(grid[..., 2] / np.maximum(r, 1e-6), -1, 1)) * PIAL < 9
    dim = np.where(near & (r >= WHITE + 1.5) & (r < PIAL + 1.5), 38.0, scan).astype(np.float32)
    bump = 1.5 * (np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL < 9)
    faults = _found(out * WHITE, out * (PIAL + bump)[:, None], dim, affine, topo)
    assert not [f for f in faults if f.kind == "pial_out"]


def test_those_who_cannot_see_the_gap_move_with_their_neighbours():
    # In a strip across the patch dura is as bright as cortex and touches it: nothing to see there.
    scan, affine = _head(bright_shell=True)
    out, topo = _ball()
    x, y, z = np.meshgrid(*[np.arange(72.0) - 35.5] * 3, indexing="ij")
    r = np.sqrt(x**2 + y**2 + z**2)
    scan = np.where((np.abs(x) < 3.6) & (z > 0) & (r > PIAL) & (r < PIAL + 3), 60.0, scan)
    far = np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL
    pial = out * (PIAL + 2.0 * (far < 10))[:, None]
    faults = _found(out * WHITE, pial, scan.astype(np.float32), affine, topo)
    move = np.zeros(len(out))
    for f in faults:
        if f.kind == "pial_out":
            move[f.vertices] = -f.move * f.certain
    strip = (np.abs(pial[:, 0]) < 3) & (far < 7)
    beside = (np.abs(pial[:, 0]) > 5) & (far < 7)
    assert np.median(move[beside]) > 1.2
    assert np.percentile(move[strip], 10) > 0.85 * np.median(move[beside])


def test_dura_on_flat_gray_is_left_at_its_edge_and_not_at_the_darkest_point_below():
    # Without fluid between them, noise alone says where in 3 mm of even gray the scan is darkest.
    scan, affine = _head(bright_shell=False)
    out, topo = _ball()
    r = np.linalg.norm(np.stack(np.meshgrid(*[np.arange(72.0) - 35.5] * 3, indexing="ij")), axis=0)
    noise = np.random.default_rng(3).normal(0, 3, scan.shape)
    scan = np.where((r >= PIAL) & (r < PIAL + 2.5), 85.0 + noise, scan).astype(np.float32)
    far = np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL
    pial = out * (PIAL + 2.0 * (far < 9))[:, None]
    move = np.zeros(len(out))
    for f in _found(out * WHITE, pial, scan, affine, topo):
        if f.kind == "pial_out":
            move[f.vertices] = -f.move * f.certain
    assert 1.4 < np.median(move[far < 6]) < 2.3


def test_a_white_surface_off_by_less_than_half_a_voxel_is_not_listed():
    scan, affine = _head(bright_shell=False)
    out, topo = _ball()
    # Against the drawing alone this came out as 0.84 mm, and lists were half made of such places.
    dent = 0.4 * (np.arccos(np.clip(out[:, 0], -1, 1)) * WHITE < 8)
    faults = _found(out * (WHITE - dent)[:, None], out * PIAL, scan, affine, topo)
    assert not [f for f in faults if f.kind.startswith("white")]


def _touching():
    """Dura as gray as cortex, lying on it with no gap, inside the pial surface over a patch."""
    scan, affine = _head(bright_shell=False)
    grid = np.stack(np.indices(scan.shape), -1) @ affine[:3, :3].T + affine[:3, 3]
    r = np.linalg.norm(grid, axis=-1)
    patch = np.arccos(np.clip(grid[..., 2] / r, -1, 1)) * PIAL < 9
    dura = patch & (r >= PIAL) & (r < PIAL + 2)
    scan[dura] = np.random.default_rng(1).normal(60, 2, dura.sum())
    out, topo = _ball()
    bump = 2.0 * (np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL < 9)
    # Another contrast: all of the brain one brightness, fluid too, dura and bone dark.
    other = np.where((r < PIAL) | ((r < PIAL + 2) & ~patch), 200.0, 40.0)
    other = ndimage.gaussian_filter(other, 0.4) + np.random.default_rng(2).normal(0, 6, r.shape)
    return scan, other.astype(np.float32), affine, r, out, topo, bump


def test_dura_that_only_a_second_scan_shows_is_certain_with_it():
    scan, other, affine, _, out, topo, bump = _touching()
    surfaces = out * WHITE, out * (PIAL + bump)[:, None], topo, np.ones(len(out), bool)

    def sure(others):
        found = find_faults(*surfaces, scan, affine, others=others)
        moves = np.zeros(len(out))
        for f in found:
            if f.kind == "pial_out":
                moves[f.vertices] = -f.move * f.certain
        return moves

    middle = np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL < 5
    assert np.median(sure([])[middle]) < 0.5
    with_it = sure([(other, affine)])
    assert 1.5 < np.median(with_it[middle]) < 2.5
    assert with_it[np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL > 14].max() < 0.3


def test_a_second_scan_that_fades_near_air_shows_no_dura():
    _, other, affine, r, out, topo, _ = _touching()
    fades = other * np.clip((PIAL + 2 - r) / 9, 0.1, 1)
    dark, _ = dark_sheet(
        out * WHITE, out * PIAL, topo, np.ones(len(out), bool), fades.astype(np.float32), affine
    )
    assert (dark > 0.5).mean() < 0.01


def test_speckle_is_not_taken_for_a_second_sheet():
    # At 7T the temporal pole is this noisy, and its healthy cortex was moved in by a millimetre.
    scan, affine = _head(bright_shell=False)
    noise = ndimage.gaussian_filter(np.random.default_rng(3).normal(size=scan.shape), 0.7)
    noise *= 20 / noise.std()
    out, topo = _ball()
    faults = _found(out * WHITE, out * PIAL, (scan + noise).astype(np.float32), affine, topo)
    moved = [(-f.move * f.certain).max() for f in faults if f.kind == "pial_out"]
    assert max(moved, default=0) < 0.5


def test_mending_takes_from_the_list_of_faults_what_lies_in_dura():
    scan, affine = _head(bright_shell=True)
    out, topo = _ball()
    bump = 2.0 * (np.arccos(np.clip(out[:, 2], -1, 1)) * PIAL < 6)
    white, pial = out * WHITE, out * (PIAL + bump)[:, None]
    cortex = out[:, 2] > -0.8
    want = np.zeros(len(out))
    for f in find_faults(white, pial, topo, cortex, scan, affine):
        if f.kind == "pial_out":
            want[f.vertices] = -f.move * f.certain
    assert want.max() > 1
    got = dura_depth(white, pial, topo, cortex, scan, affine)
    np.testing.assert_allclose(got, want, atol=1e-5)
