"""How well faults put into a finished surface on purpose are found again.

A finished subject's white and pial surfaces are damaged at places known only to
this script, by a known distance, and the finder is asked for its list. Counted is
how many of the damaged places stand among its first 10, 25 and 50 of each kind.
The other entries are the finder's opinion of the surface as it came, so they are
not all wrong: a list is better when the known faults stand higher in it.

  python scripts/surface_fault_bench.py SUBJECT [SUBJECT ...] -method viewer patch
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from fastfuncstuff.surface.mesh import geodesic_ball, vertex_areas, vertex_normals
from fastfuncstuff.surface.repair import read_side

#: Which surface moves, which way along the outward normal, and how far, in mm.
DAMAGE = {
    "pial_out": ("pial", +1, (1.0, 1.5, 2.5)),
    "pial_short": ("pial", -1, (0.7, 1.0, 1.5)),
    "white_deep": ("white", -1, (0.7, 1.0, 1.5)),
    "white_shallow": ("white", +1, (0.7, 1.0, 1.5)),
}
RADII_MM = (4.0, 6.0, 8.0)
FIRST = (10, 25, 50)


def read_subject(subject: Path, hemi: str):
    s = read_side(subject, hemi)
    return {"white": s.white, "pial": s.pial}, s.topo, s.cortex, s.scan, s.affine


def damage(surfaces, topo, cortex, per_kind: int, seed: int):
    """Damaged copies of the surfaces, and a list of (kind, vertices, mm, radius)."""
    rng = np.random.default_rng(seed)
    white, pial = (surfaces[k].copy() for k in ("white", "pial"))
    normal = vertex_normals(surfaces["pial"], topo)
    middle = (white + pial) / 2
    thick = np.linalg.norm(pial - white, axis=1)
    ok = cortex & (KDTree(middle[~cortex]).query(middle)[0] > 12) & (thick > 1.5)
    # Only where 3 mm further out is no other cortex: there a pial surface can run out into dura.
    probe = KDTree(surfaces["pial"][::3])
    free = probe.query(surfaces["pial"] + 3 * normal)[0] > 2.4
    taken, placed = np.zeros((0, 3)), []
    kinds = [k for k in DAMAGE for _ in range(per_kind)]
    for kind in rng.permutation(kinds):
        surface, way, sizes = DAMAGE[kind]
        spots = np.flatnonzero(ok & (free if kind == "pial_out" else True))
        for at in rng.permutation(spots)[:200]:
            if not len(taken) or np.linalg.norm(taken - middle[at], axis=1).min() > 20:
                break
        else:
            continue
        taken = np.vstack([taken, middle[at]])
        radius, mm = float(rng.choice(RADII_MM)), float(rng.choice(sizes))
        near, far = geodesic_ball(middle, topo, int(at), radius)
        share = np.cos(np.pi / 2 * far / radius) ** 0.5  # a plateau with a soft rim
        most = np.inf if kind in ("pial_out", "white_deep") else 0.7 * thick[near]
        step = np.minimum(mm * share, most)[:, None] * way * normal[near]
        target = pial if surface == "pial" else white
        target[near] += step
        placed.append((str(kind), near[far < 0.7 * radius], mm, radius))
    return {"white": white, "pial": pial}, placed


def patches(score, topo, area, least: float):
    """Connected patches of ``score`` above ``least``, the weightiest first."""
    on = np.flatnonzero(score > least)
    if not len(on):
        return []
    n, part = connected_components(topo.adjacency()[on][:, on], directed=False)
    weight = np.bincount(part, (score[on] - least) * area[on], n)
    order = np.argsort(-weight)
    split = np.split(on[np.argsort(part, kind="stable")], np.cumsum(np.bincount(part))[:-1])
    return [split[i] for i in order]


def run(args):
    subject, hemi, method, per_kind, seed = args
    surfaces, topo, cortex, scan, affine = read_subject(subject, hemi)
    hurt, placed = damage(surfaces, topo, cortex, per_kind, seed)
    since = time.perf_counter()
    if method == "viewer":
        from fastfuncstuff.surface.profiles import profile_scores, sample_profiles

        scores = profile_scores(sample_profiles(hurt["white"], hurt["pial"], scan, affine))
        area = vertex_areas(hurt["white"], topo.faces)
        found = {k: patches(np.where(cortex, scores[k], 0), topo, area, 0.5) for k in DAMAGE}
    else:
        from fastfuncstuff.surface.faults import find_faults

        found = {k: [] for k in DAMAGE}
        for f in find_faults(hurt["white"], hurt["pial"], topo, cortex, scan, affine):
            found[f.kind].append(f.vertices)
    seconds = time.perf_counter() - since
    out = []
    for kind, spot, mm, radius in placed:
        inside = np.zeros(topo.n_vertices, bool)
        inside[spot] = True
        ranks = [i for i, p in enumerate(found[kind]) if inside[p].sum() > 0.3 * len(spot)]
        out.append((kind, mm, radius, ranks[0] if ranks else 10**6))
    return subject.name, hemi, out, seconds, {k: len(v) for k, v in found.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("subjects", nargs="+", type=Path)
    p.add_argument("-method", nargs="+", default=["viewer", "patch"])
    p.add_argument("-hemi", nargs="+", default=["lh", "rh"])
    p.add_argument("-per_kind", type=int, default=8)
    p.add_argument("-seed", type=int, default=0)
    a = p.parse_args()
    for method in a.method:
        jobs = [(s, h, method, a.per_kind, a.seed) for s in a.subjects for h in a.hemi]
        with ProcessPoolExecutor(4) as pool:
            done = list(pool.map(run, jobs))
        rows = [r for d in done for r in d[2]]
        print(f"{method}: {np.mean([d[3] for d in done]):.1f} s a side; found among the first")
        for kind in DAMAGE:
            r = [x for x in rows if x[0] == kind]
            rank = np.array([x[3] for x in r])
            listed = np.mean([d[4][kind] for d in done])
            by_mm = ", ".join(
                f"{mm:g} mm {100 * np.mean([x[3] < 25 for x in r if x[1] == mm]):.0f}%"
                for mm in DAMAGE[kind][2]
            )
            share = "  ".join(f"{n}: {100 * (rank < n).mean():3.0f}%" for n in FIRST)
            print(
                f"  {kind:14s} {share}  | of {len(r)}, {listed:.0f} listed a side | in 25: {by_mm}"
            )


if __name__ == "__main__":
    main()
