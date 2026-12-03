"""A petri dish of soft-bodied organisms, each built from correlated voxels.

Every organism is a body of up to ``NODES`` nodes, and every node is one voxel:
a run of voxels that sit together on the correlation weave, so a body is a
clique of voxels that rise and fall together. What the voxels are like decides
what the body becomes -- slow-band voxels make long undulating eels, fast-band
voxels make darting fliers that flock, oscillatory ones make pulsing medusae,
high-tSNR ones make big amoebae full of organelles, and connectivity hubs make
spiny hunters. Its voxels are also its brain: their live value drives the
muscles (the wave down an eel, an amoeba's pseudopods), a small Braitenberg
controller steers it toward food, kin and prey and away from hunters, and the
lead voxel's own fluctuations are its whim.

Every voxel is also plankton: a speck near its place on the weave (or in the
head) that glows with its live value. Organisms graze it, so populations bloom
where the brain is active. Fed organisms divide -- the daughter takes a run of
voxels a little along the weave, so lineages drift through correlation space --
starved or old ones die into drifting debris and nutrient, and hunters that
catch nothing starve. Bodies are drawn as merging metaballs with oil-film
membranes; organelles are the body's own voxels, blinking with their signal.
"""

from __future__ import annotations

import math

import numba
import numpy as np
import torch
import torch.nn.functional as F

from fastfuncstuff.memory import dataviz_pixel_chunk

from ..drives import COLOR_SOURCES, Param, family_hues, hsv_to_rgb, splat
from .base import Scene, blur

S = "petri"
NODES = 16
STEP = 1 / 30
GRID = 4  # px per cell of the fine fields (crowding, food, mouths)
FLOCK = 8  # px per cell of the coarse fields (kin scent, flow, prey)
VARIANTS = 6
MORPHS = ("eel", "dart", "medusa", "amoeba", "hunter")
DISHES = ("ellipse", "full")
HOMES = ("weave", "head")
EEL, DART, MEDUSA, AMOEBA, HUNTER = range(5)

# Per morph: cruise speed (node spacings per step), body stiffness (shape
# matching), beat frequency range (Hz), appetite for plankton, metabolic cost
# per node, lifespan (s), and how strongly each node's own voxel bends it.
SPEED = (0.30, 0.65, 0.42, 0.07, 0.42)
STIFF = (0.32, 0.55, 0.30, 0.10, 0.45)
FREQ = ((0.6, 1.6), (2.5, 5.0), (0.45, 1.1), (0.15, 0.45), (1.0, 2.2))
APPETITE = (1.0, 1.3, 1.1, 1.15, 0.25)
COST = (1.0, 0.9, 0.9, 0.95, 1.15)
LIFESPAN = (55.0, 40.0, 60.0, 70.0, 50.0)
BEND = (0.12, 0.08, 0.10, 0.30, 0.10)
# How each morph looks: body size, and how opaque and bright its cytoplasm is
# (medusae are glass, darts solid sparks).
MORPH_SIZE = (1.0, 0.8, 1.15, 1.4, 1.15)
OPACITY = (0.55, 1.0, 0.2, 0.8, 0.9)

KIND_BODY, KIND_ORGANELLE, KIND_NUCLEUS = 0, 1, 2
#: Most organisms one superorganism may hold, and how often kin are checked
#: for fusion (ticks).
MAX_SUPER = 12
MERGE_EVERY = 6


def _template(morph: int, rng: np.random.Generator) -> dict:
    """Rest shape and muscle layout of one body plan variant, in node spacings.

    Head toward +x. ``lat`` is the direction a node moves when its muscle
    contracts, ``amp`` how far, ``cph`` its phase lag along the body, ``pulse``
    whether it beats as a jellyfish bell (one-sided) rather than a sine.
    """
    pos, kind, w, lat, amp, cph, pulse = [], [], [], [], [], [], []

    def node(x, y, k=KIND_BODY, wt=1.0, lx=0.0, ly=0.0, a=0.0, ph=0.0, pu=False):
        pos.append((x, y))
        kind.append(k)
        w.append(wt)
        lat.append((lx, ly))
        amp.append(a)
        cph.append(ph)
        pulse.append(pu)

    if morph == EEL:
        n = int(rng.integers(8, NODES - 1))
        for j in range(n):
            u = j / (n - 1)
            k = KIND_BODY
            if j % 3 == 2 and j < n - 2:
                k = KIND_ORGANELLE
            node(
                (n - 1) / 2 - j, 0.0, k, 1.3 - 0.75 * u, 0, 1, 0.15 + 1.0 * u, 2 * math.pi * 1.1 * u
            )
        front = (n - 1) / 2 + 0.6
    elif morph == HUNTER:
        spine = int(rng.integers(6, 9))
        for j in range(spine):
            u = j / (spine - 1)
            wt = 2.0 if j == 0 else 1.45 - 0.5 * u
            k = KIND_NUCLEUS if j == 0 else KIND_BODY
            node((spine - 1) / 2 - j, 0.0, k, wt, 0, 1, 0.1 + 0.55 * u, 2 * math.pi * 0.8 * u)
        # Spines stick out of the body outline, alternating sides: a serrated,
        # angry silhouette that reads at a glance.
        for j, s in zip(range(1, spine), range(NODES - spine), strict=False):
            side = 1 if s % 2 == 0 else -1
            u = j / (spine - 1)
            reach = float(rng.uniform(1.3, 1.7))
            node((spine - 1) / 2 - j + 0.4, side * reach, KIND_BODY, 0.75, 0, 1,
                 0.1 + 0.55 * u, 2 * math.pi * 0.8 * u)  # fmt: skip
        front = (spine - 1) / 2 + 0.8
    elif morph == DART:
        k = int(rng.integers(2, 4))
        node(1.6, 0.0, KIND_NUCLEUS, 1.2)
        for i in range(1, k + 1):
            for side in (1, -1):
                node(1.6 - 0.95 * i, side * 0.85 * i, KIND_BODY, 0.95 - 0.12 * i,
                     0, side, 0.45 * i, 0.0)  # fmt: skip
        node(0.3, 0.0, KIND_BODY, 0.9)
        node(-0.6, 0.0, KIND_BODY, 0.6, 0, 1, 0.3, 1.0)
        front = 2.0
    elif morph == MEDUSA:
        ring = 10
        radius = float(rng.uniform(1.5, 1.8))
        for i in range(ring):
            a = 2 * math.pi * i / ring
            ca, sa = math.cos(a), math.sin(a)
            # A bell: the front of the ring a little flatter than the back.
            r = radius * (0.9 if ca > 0.3 else 1.0)
            node(r * ca, r * sa, KIND_BODY, 0.85, ca, sa, -0.32 * r, 0.0, True)
        node(0.2, 0.0, KIND_NUCLEUS, 1.0)
        node(-0.6, 0.7, KIND_ORGANELLE, 0.75)
        node(-0.6, -0.7, KIND_ORGANELLE, 0.75)
        for side in (0.7, -0.7):
            node(-radius - 1.0, side, KIND_BODY, 0.5, 0, 1, 0.5, 1.2)
        front = radius + 0.4
    else:  # AMOEBA
        ring = int(rng.integers(10, 12))
        radius = float(rng.uniform(1.7, 2.0))
        for i in range(ring):
            a = 2 * math.pi * i / ring
            r = radius * float(rng.uniform(0.85, 1.15))
            node(r * math.cos(a), r * math.sin(a), KIND_BODY, 0.9,
                 math.cos(a), math.sin(a), 0.32 * r, float(rng.uniform(0, 2 * math.pi)))  # fmt: skip
        node(0.3, 0.1, KIND_NUCLEUS, 1.2)
        for _ in range(NODES - ring - 1):
            a, r = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0.5, 1.2))
            node(r * math.cos(a), r * math.sin(a), KIND_ORGANELLE, 0.8)
        front = radius
    n = len(pos)
    assert n <= NODES, (morph, n)
    pad = NODES - n
    return {
        "pos": pos + [(0.0, 0.0)] * pad,
        "kind": kind + [KIND_BODY] * pad,
        "w": w + [0.0] * pad,
        "lat": lat + [(0.0, 0.0)] * pad,
        "amp": amp + [0.0] * pad,
        "cph": cph + [0.0] * pad,
        "pulse": pulse + [False] * pad,
        "n": n,
        "front": front,
    }


def _template_bank(device: torch.device, seed: int) -> dict[str, torch.Tensor]:
    """Every morph's variants stacked: morph m, variant v sits at m * VARIANTS + v."""
    rng = np.random.default_rng(seed)
    plans = [_template(m, rng) for m in range(len(MORPHS)) for _ in range(VARIANTS)]
    out = {}
    for key in ("pos", "kind", "w", "lat", "amp", "cph", "pulse", "n", "front"):
        out[key] = torch.tensor([p[key] for p in plans], device=device)
    out["pos"] = out["pos"].float()
    out["lat"] = out["lat"].float()
    out["w"], out["amp"], out["cph"] = out["w"].float(), out["amp"].float(), out["cph"].float()
    out["front"] = out["front"].float()
    return out


def _morton(row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
    """Z-order key: a contiguous run of keys is a compact patch of the grid."""
    key = torch.zeros_like(row)
    for bit in range(16):
        key |= ((row >> bit) & 1) << (2 * bit + 1)
        key |= ((col >> bit) & 1) << (2 * bit)
    return key


def _rank_unit(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.float32)
    out[torch.argsort(x)] = torch.linspace(0, 1, x.numel(), device=x.device)
    return out


def _sample(grid: torch.Tensor, x: torch.Tensor, y: torch.Tensor, cell: int) -> torch.Tensor:
    """Bilinear read of a (gh, gw) or (L, gh, gw) field at pixel positions.

    For an (L, gh, gw) field, ``x`` and ``y`` index layer ``layer`` given as
    the leading dimension of the stacked index (see ``_sample_layer``).
    """
    gh, gw = grid.shape[-2:]
    gx = (x / cell - 0.5).clamp(0, gw - 1.001)
    gy = (y / cell - 0.5).clamp(0, gh - 1.001)
    x0, y0 = gx.floor().long(), gy.floor().long()
    fx, fy = gx - x0, gy - y0
    flat = grid.reshape(*grid.shape[:-2], -1)
    i00 = y0 * gw + x0
    v00, v01 = flat[..., i00], flat[..., i00 + 1]
    v10, v11 = flat[..., i00 + gw], flat[..., i00 + gw + 1]
    return (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy


def _sample_layer(
    grid: torch.Tensor, layer: torch.Tensor, x: torch.Tensor, y: torch.Tensor, cell: int
) -> torch.Tensor:
    """Bilinear read of an (L, gh, gw) field, each point in its own layer."""
    _, gh, gw = grid.shape
    return _sample(grid.reshape(-1, gw), x, y + (layer * gh * cell).to(y.dtype), cell).clamp_min(0)


def _deposit(
    grid: torch.Tensor, x: torch.Tensor, y: torch.Tensor, val: torch.Tensor, cell: int
) -> None:
    """Bilinear add of per-point values (P,) or (P, C) into a (gh, gw) or (C, gh, gw) field."""
    gh, gw = grid.shape[-2:]
    gx = (x / cell - 0.5).clamp(0, gw - 1.001)
    gy = (y / cell - 0.5).clamp(0, gh - 1.001)
    x0, y0 = gx.floor().long(), gy.floor().long()
    fx, fy = gx - x0, gy - y0
    i00 = y0 * gw + x0
    idx = torch.cat([i00, i00 + 1, i00 + gw, i00 + gw + 1])
    wt = torch.cat([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
    if grid.ndim == 2:
        grid.view(-1).index_add_(0, idx, val.repeat(4) * wt)
    else:
        c = grid.shape[0]
        grid.view(c, -1).index_add_(1, idx, (val.repeat(4, 1) * wt[:, None]).T)


def _gauss_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a (C, H, W) stack, as shifted adds.

    A grouped conv2d ran 18 ms on the CPU for seven 640x360 channels; the
    shifted adds take a few.
    """
    r = max(1, math.ceil(2.5 * sigma))
    k = [math.exp(-0.5 * (t / sigma) ** 2) for t in range(-r, r + 1)]
    total = sum(k)
    _, h, w = img.shape
    x = F.pad(img[None], (r, r, 0, 0), mode="replicate")[0]
    acc = x[:, :, 0:w] * (k[0] / total)
    for t in range(1, 2 * r + 1):
        acc.add_(x[:, :, t : t + w], alpha=k[t] / total)
    x = F.pad(acc[None], (0, 0, r, r), mode="replicate")[0]
    acc = x[:, 0:h] * (k[0] / total)
    for t in range(1, 2 * r + 1):
        acc.add_(x[:, t : t + h], alpha=k[t] / total)
    return acc


def _smoothstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


# Shading constants: the iso level of a membrane, the background, the haze
# tint, the white-hot of a fresh bite or division.
ISO = 0.7
BACKGROUND = (0.010, 0.012, 0.020)
HAZE = (0.009, 0.014, 0.019)
HOT = (1.0, 0.85, 0.7)
FILM_OFFSETS = (0.0, 0.33, 0.67)
#: Output tone curve as a table: a pow per channel per pixel was a third of the CPU shade.
GAMMA = (np.linspace(0, 1, 4097) ** (1 / 1.1) * 255 + 0.5).astype(np.uint8)


@numba.njit(cache=True, fastmath=True, inline="always")
def _lerp2(a, y0, x0, fy, fx):
    return (a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx) * (1 - fy) + (
        a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx
    ) * fy


@numba.njit(cache=True, fastmath=True, inline="always")
def _step01(e0, width, x):
    t = min(max((x - e0) / width, 0.0), 1.0)
    return t * t * (3 - 2 * t)


@numba.njit(cache=True, parallel=True, fastmath=True)
def _shade_cpu(chans, under, over, haze, dish, out, gamma, norm, filmk, tint, ellipse):
    """One fused pass: upsample the half-resolution body fields, shade
    membrane, cytoplasm, nucleus and film over the background, add the
    organelles, cut the dish. Mirrors ``_shade_tensor``."""
    h, w = out.shape[0], out.shape[1]
    bh, bw = chans.shape[1], chans.shape[2]
    gh, gw = haze.shape
    two_pi = 2 * math.pi
    dens, red, green, blue = chans[0], chans[1], chans[2], chans[3]
    films, nucs, flashes, opacities = chans[4], chans[5], chans[6], chans[7]
    lut = gamma.shape[0] - 1
    for y in numba.prange(h):  # ty: ignore[not-iterable]  # numba prange
        sy = min(max((y + 0.5) * 0.5 - 0.5, 0.0), bh - 1.001)
        y0 = int(sy)
        fy = sy - y0
        hy = min(max((y + 0.5) / GRID - 0.5, 0.0), gh - 1.001)
        hy0 = int(hy)
        fhy = hy - hy0
        for x in range(w):
            i = y * w + x
            r = dish[y, x]
            near_rim = ellipse > 0 and abs(r - 0.995) < 0.03
            ring = math.exp(-(((r - 0.995) / 0.006) ** 2)) * 0.12 if near_rim else 0.0
            if ellipse > 0 and r >= 1.0:
                for ch in range(3):
                    glass = 0.5 + 0.5 * math.cos(two_pi * (r * 6 + FILM_OFFSETS[ch]))
                    out[y, x, ch] = gamma[min(int(ring * glass * lut), lut)]
                continue
            sx = min(max((x + 0.5) * 0.5 - 0.5, 0.0), bw - 1.001)
            x0 = int(sx)
            fx = sx - x0
            hx = min(max((x + 0.5) / GRID - 0.5, 0.0), gw - 1.001)
            hx0 = int(hx)
            hz = min(max(_lerp2(haze, hy0, hx0, fhy, hx - hx0), 0.0), 2.0)
            c0 = _lerp2(dens, y0, x0, fy, fx)
            nuc = _lerp2(nucs, y0, x0, fy, fx) * norm
            d = c0 * norm
            if d < 0.08 and nuc < 0.3:
                # Open water: no body here, only background, plankton, sparks.
                for ch in range(3):
                    v = BACKGROUND[ch] + hz * HAZE[ch] + under[i, ch] + over[i, ch]
                    if ring > 1e-4:
                        v += ring * (0.5 + 0.5 * math.cos(two_pi * (r * 6 + FILM_OFFSETS[ch])))
                    out[y, x, ch] = gamma[min(max(int(v * lut), 0), lut)]
                continue
            raw = max(c0, 1e-6)
            film = _lerp2(films, y0, x0, fy, fx) / raw
            flash = _lerp2(flashes, y0, x0, fy, fx) / raw
            opacity = _lerp2(opacities, y0, x0, fy, fx) / raw
            cols = (
                _lerp2(red, y0, x0, fy, fx) / raw,
                _lerp2(green, y0, x0, fy, fx) / raw,
                _lerp2(blue, y0, x0, fy, fx) / raw,
            )
            thick = film + 0.55 * d + tint
            inside = _step01(ISO * 0.85, ISO * 0.4, d)
            rim = math.exp(-(((d - ISO) / (0.22 * ISO)) ** 2)) if d > 0.1 else 0.0
            core = _step01(0.35, 0.35, nuc)
            nucleolus = _step01(0.85, 0.2, nuc)
            for ch in range(3):
                col = cols[ch]
                oil = 0.5 + 0.5 * math.cos(two_pi * (thick + FILM_OFFSETS[ch]))
                v = BACKGROUND[ch] + hz * HAZE[ch] + under[i, ch]
                cyto = col * (0.08 + 0.3 * opacity) + oil * 0.16 * filmk + flash * 0.15 * HOT[ch]
                v = v * (1 - (0.35 + 0.6 * opacity) * inside) + cyto * inside
                v += rim * (col * (0.7 - 0.3 * filmk) + oil * 0.6 * filmk + flash * 0.9 * HOT[ch])
                v = v * (1 - 0.45 * core) + core * col * 0.75 + nucleolus * 0.1
                v += over[i, ch]
                if ring > 1e-4:
                    v += ring * (0.5 + 0.5 * math.cos(two_pi * (r * 6 + FILM_OFFSETS[ch])))
                out[y, x, ch] = gamma[min(max(int(v * lut), 0), lut)]


def _shade_tensor(chans, under, over, haze, dish, h, w, norm, filmk, tint, ellipse):
    """``_shade_cpu`` in tensor ops, for CUDA and Metal."""
    dev = chans.device
    # Exact factors, not target sizes: the fields' cells are 2 and GRID pixels,
    # and resizing to (h, w) would stretch them by a fraction of a cell.
    c = F.interpolate(chans[None], scale_factor=2, mode="bilinear", align_corners=False)
    c = c[0, :, :h, :w]
    hz = F.interpolate(haze[None, None], scale_factor=GRID, mode="bilinear", align_corners=False)
    hz = hz[0, :, :h, :w].clamp(0, 2)
    raw = c[0].clamp_min(1e-6)
    d = c[0] * norm
    col = c[1:4] / raw
    film, nuc, flash = c[4] / raw, c[5] * norm, (c[6] / raw)[None]
    opacity = (c[7] / raw)[None]
    offs = torch.tensor(FILM_OFFSETS, device=dev).view(3, 1, 1)
    hot = torch.tensor(HOT, device=dev).view(3, 1, 1)
    oil = 0.5 + 0.5 * torch.cos(2 * math.pi * ((film + 0.55 * d + tint)[None] + offs))
    inside = _smoothstep(ISO * 0.85, ISO * 1.25, d)[None]
    rim = (torch.exp(-(((d - ISO) / (0.22 * ISO)) ** 2)) * (d > 0.1))[None]
    core = _smoothstep(0.35, 0.7, nuc)[None]
    nucleolus = _smoothstep(0.85, 1.05, nuc)[None]
    v = torch.tensor(BACKGROUND, device=dev).view(3, 1, 1) + hz * torch.tensor(
        HAZE, device=dev
    ).view(3, 1, 1)
    v = v + under.T.reshape(3, h, w)
    cyto = col * (0.08 + 0.3 * opacity) + oil * (0.16 * filmk) + flash * 0.15 * hot
    v = v * (1 - (0.35 + 0.6 * opacity) * inside) + cyto * inside
    v = v + rim * (col * (0.7 - 0.3 * filmk) + oil * (0.6 * filmk) + flash * 0.9 * hot)
    v = v * (1 - 0.45 * core) + core * col * 0.75 + nucleolus * 0.1
    v = v + over.T.reshape(3, h, w)
    if ellipse > 0:
        ring = torch.exp(-(((dish - 0.995) / 0.006) ** 2))[None]
        glass = 0.5 + 0.5 * torch.cos(2 * math.pi * (dish[None] * 6 + offs))
        v = v * (dish < 1.0)[None] + ring * glass * 0.12
    out = (v.clamp(0, 1) ** (1 / 1.1) * 255).to(torch.uint8)
    return out.permute(1, 2, 0).contiguous()


class PetriScene(Scene):
    name = S
    blurb = "a petri dish of voxel organisms: eels, darts, medusae, amoebae and hunters"
    PARAMS = (
        Param("petri_zoom", 1.0, 0.5, 2.5, S, "organism size (node spacing)", scene=S),
        Param(
            "petri_population", 0.9, 0.2, 2.5, S, "how many organisms the dish can hold", scene=S
        ),
        Param(
            "petri_plankton",
            0.2,
            0.0,
            0.4,
            S,
            "voxel plankton per screen pixel (capped at one per voxel)",
            scene=S,
        ),
        Param(
            "petri_fertility",
            1.0,
            0.1,
            3.0,
            S,
            "how fast plankton feeds and organisms divide",
            scene=S,
        ),
        Param("petri_hunters", 0.0, -0.5, 0.5, S, "shift the share of hunters", scene=S),
        Param(
            "petri_drive",
            1.0,
            0.0,
            2.5,
            S,
            "how strongly the voxels' live value moves bodies",
            scene=S,
        ),
        Param(
            "petri_flock", 1.0, 0.0, 3.0, S, "how strongly kin follow and align with kin", scene=S
        ),
        Param("petri_film", 1.0, 0.0, 2.0, S, "oil-film iridescence on the membranes", scene=S),
        Param("petri_glow", 0.6, 0.0, 2.0, S, "organelle and plankton brightness", scene=S),
        Param(
            "petri_mutation",
            6,
            0,
            40,
            S,
            "how far a daughter's voxels drift along the weave",
            scene=S,
        ),
        Param(
            "petri_merge",
            1.0,
            0.0,
            3.0,
            S,
            "how readily touching, well-fed kin fuse into a superorganism (0: never)",
            scene=S,
        ),
        Param("petri_dish", 0, 0, 1, S, "dish shape", DISHES, scene=S),
        Param("petri_home", 0, 0, 1, S, "where the plankton lives", HOMES, scene=S),
    )

    def __init__(self, drives, width, height, seed=0):
        super().__init__(drives, width, height, seed)
        f, dev = self.f, self.device
        self.seed = seed
        self.bank = _template_bank(dev, seed)

        def table(values) -> torch.Tensor:
            return torch.tensor(values, device=dev, dtype=torch.float32)

        self.k_speed, self.k_stiff = table(SPEED), table(STIFF)
        self.k_appetite, self.k_cost = table(APPETITE), table(COST)
        self.k_lifespan, self.k_bend = table(LIFESPAN), table(BEND)
        self.k_morph_size, self.k_opacity = table(MORPH_SIZE), table(OPACITY)
        self.k_freq_lo = table([lo for lo, _ in FREQ])
        self.k_freq_hi = table([hi for _, hi in FREQ])
        self.elapsed = 0.0
        self.clock = 0.0
        n = f.n_voxels
        slow, mid, fast = f.extras["bands"].unbind(1)
        neighbours = f.extras["neighbours"]
        # Connectivity: how strongly a voxel's face neighbours share its PCA
        # profile, as in the pixels scene, chunked over the loadings.
        link = torch.empty(n, device=dev)
        chunk = max(1, dataviz_pixel_chunk(n * f.k_active, dev) // f.k_active)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            nb = neighbours[start:end]
            ids = torch.arange(start, end, device=dev)
            corr = (f.loadings[nb] * f.loadings[start:end, None]).sum(-1)
            link[start:end] = corr.masked_fill(nb == ids[:, None], 0.0).clamp_min(0).mean(1)
        self.link = link
        # Each morph's claim on a voxel, in rank units so every morph is drawn
        # from somewhere whatever the run's absolute levels.
        osc = f.phase_power[:, 0] if f.phase_power.shape[1] else mid
        self.claims = torch.stack(
            (
                _rank_unit(slow - fast),
                _rank_unit(fast - slow),
                _rank_unit(osc + 0.5 * mid),
                _rank_unit(f.tsnr),
            ),
            dim=1,
        )
        # Hubs -- voxels whose neighbours share their profile -- hunt.
        self.hub = _rank_unit(link * f.communality)
        self.fast = _rank_unit(fast)
        self.tsnr = f.tsnr.clamp(0, 1)
        self.voxel_hue = family_hues(drives.n_fam).to(dev)[f.family] + 0.15 * (slow - fast)
        self.on_resize()

    # ------------------------------------------------------------ layout

    def on_resize(self) -> None:
        h, w = self.height, self.width
        dev = self.device
        p = self.p
        self.spacing = 2.4 * p["petri_zoom"]
        self.gh, self.gw = math.ceil(h / GRID) + 1, math.ceil(w / GRID) + 1
        self.fh, self.fw = math.ceil(h / FLOCK) + 1, math.ceil(w / FLOCK) + 1
        self.cx, self.cy = w / 2, h / 2
        if DISHES[int(p["petri_dish"])] == "ellipse":
            self.rx, self.ry = 0.485 * w, 0.475 * h
        else:
            self.rx, self.ry = 0.5 * w * 1.25, 0.5 * h * 1.25  # walls only at the frame
        self.dish_key = (int(p["petri_dish"]), int(p["petri_home"]))
        self._layout_plankton()
        self.food = torch.zeros(self.gh, self.gw, device=dev)
        self.nutrient = torch.zeros_like(self.food)
        self.crowd = torch.zeros_like(self.food)
        self.mouths = torch.zeros_like(self.food)
        self.grazing = torch.zeros_like(self.food)
        n_fam = self.dr.n_fam
        self.kin = torch.zeros(n_fam, 3, self.fh, self.fw, device=dev)
        self.prey = torch.zeros(self.fh, self.fw, device=dev)
        self.threat = torch.zeros_like(self.prey)
        self.slime = torch.zeros_like(self.prey)
        self.school = torch.zeros(3, self.fh, self.fw, device=dev)
        self.school_far = torch.zeros_like(self.prey)
        self.flow = torch.zeros(2, self.fh, self.fw, device=dev)
        self.crowd_prey = torch.zeros_like(self.food)
        self._crowd_grad = (torch.zeros_like(self.food), torch.zeros_like(self.food))
        self._alloc_organisms()
        yy = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5 - self.cy) / self.ry
        xx = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5 - self.cx) / self.rx
        self.dish_r = (yy[:, None] ** 2 + xx[None, :] ** 2).sqrt()

    def _layout_plankton(self) -> None:
        f, dev = self.f, self.device
        h, w = self.height, self.width
        row, col, rows, cols = self.dr.weave(w / h)
        self.order = torch.argsort(_morton((row * rows).long(), (col * cols).long()))
        self.rank = torch.empty_like(self.order)
        self.rank[self.order] = torch.arange(f.n_voxels, device=dev)
        if HOMES[int(self.p["petri_home"])] == "weave":
            # The rectangle onto the ellipse by Shirley and Chiu's concentric
            # map: area-preserving, so plankton is as dense at the rim as in
            # the middle (an elliptical grid mapping piled the corners there),
            # and weave neighbours stay neighbours.
            u, v = col * 2 - 1, row * 2 - 1
            wide = u.abs() > v.abs()
            radius = torch.where(wide, u, v)
            safe = lambda a: torch.where(a.abs() < 1e-9, torch.full_like(a, 1e-9), a)  # noqa: E731
            angle = torch.where(
                wide, (math.pi / 4) * v / safe(u), math.pi / 2 - (math.pi / 4) * u / safe(v)
            )
            x, y = radius * angle.cos(), radius * angle.sin()
            scale_x = min(self.rx, w / 2) * 0.97
            scale_y = min(self.ry, h / 2) * 0.97
        else:
            xy = f.anat[:, :2]
            xy = (xy - xy.mean(0)) / xy.abs().amax(0).clamp_min(1e-6)
            x, y = xy[:, 0], -xy[:, 1]
            scale_x = min(self.rx, w / 2) * 0.8
            scale_y = min(self.ry, h / 2) * 0.9
        self.home_all = torch.stack((self.cx + x * scale_x, self.cy + y * scale_y), 1)
        budget = int(self.height * self.width * self.p["petri_plankton"])
        count = dataviz_pixel_chunk(max(1, min(f.n_voxels, budget)), dev)
        if count >= f.n_voxels:
            self.pvox = torch.arange(f.n_voxels, device=dev)
        else:
            self.pvox = torch.randperm(f.n_voxels, generator=self.gen)[:count].to(dev)
        self.plankton_budget = self.p["petri_plankton"]
        self.phome = self.home_all[self.pvox]
        self.ppos = self.phome + self.randn(len(self.pvox), 2) * 2.0
        self.palive = torch.ones(len(self.pvox), dtype=torch.bool, device=dev)
        self.ptimer = torch.zeros(len(self.pvox), device=dev)

    def _alloc_organisms(self) -> None:
        dev = self.device
        area = self.height * self.width
        cap = int(area * self.p["petri_population"] / (self.spacing**2 * 80))
        self.cap = max(32, min(cap, 20000))
        o = self.cap
        self.population_key = (self.p["petri_population"], self.p["petri_zoom"])
        self.alive = torch.zeros(o, dtype=torch.bool, device=dev)
        self.pos = torch.zeros(o, NODES, 2, device=dev)
        self.prev = torch.zeros_like(self.pos)
        self.vox = torch.zeros(o, NODES, dtype=torch.long, device=dev)
        self.plan = torch.zeros(o, dtype=torch.long, device=dev)
        self.morph = torch.zeros(o, dtype=torch.long, device=dev)
        self.lineage = torch.zeros(o, dtype=torch.long, device=dev)
        self.fam = torch.zeros(o, dtype=torch.long, device=dev)
        self.heading = torch.zeros(o, device=dev)
        self.phase = torch.zeros(o, device=dev)
        self.freq = torch.zeros(o, device=dev)
        self.size = torch.ones(o, device=dev)
        self.energy = torch.zeros(o, device=dev)
        self.emax = torch.ones(o, device=dev)
        self.age = torch.zeros(o, device=dev)
        self.life = torch.ones(o, device=dev)
        self.brain = torch.zeros(o, 6, device=dev)
        self.hue = torch.zeros(o, device=dev)
        self.pulse_prev = torch.zeros(o, device=dev)
        self.flash = torch.zeros(o, device=dev)
        # Superorganism label per body: a fresh label at every birth, shared
        # once kin fuse. Labels, not founder slots, so a reused slot never
        # inherits a group.
        self.group = torch.arange(o, device=dev)
        self.next_label = o
        self._ticks = 0
        self.debris_n = min(60000, o * NODES)
        self.dpos = torch.zeros(self.debris_n, 2, device=dev)
        self.dvel = torch.zeros_like(self.dpos)
        self.dlife = torch.zeros(self.debris_n, device=dev)
        self.drgb = torch.zeros(self.debris_n, 3, device=dev)
        self.dhead = 0
        self._hatch = 0.0
        self._spawn(int(self.cap * 0.55))
        seeded = torch.bincount(self.morph[self.alive], minlength=len(MORPHS)).float()
        self.target_share = (seeded / seeded.sum().clamp_min(1)).clamp_min(0.04)

    def on_param(self, name, value):
        if name in ("petri_dish", "petri_home") and self.dish_key != (
            int(self.p["petri_dish"]),
            int(self.p["petri_home"]),
        ):
            self.on_resize()
        elif name in ("petri_population", "petri_zoom") and self.population_key != (
            self.p["petri_population"],
            self.p["petri_zoom"],
        ):
            self.on_resize()
        elif name == "petri_plankton" and self.plankton_budget != value:
            self._layout_plankton()

    # ------------------------------------------------------------ genomes

    def _genome(self, slots: torch.Tensor, start: torch.Tensor, morph: torch.Tensor | None) -> None:
        """Give organisms in ``slots`` the voxel run starting at weave rank ``start``."""
        k = slots.numel()
        if k == 0:
            return
        dev, f = self.device, self.f
        n = f.n_voxels
        start = start % n
        run = self.order[(start[:, None] + torch.arange(NODES, device=dev)) % n]
        traits = self.claims[run].mean(1)
        if morph is None:
            morph = (traits + 0.32 * self.rand(k, traits.shape[1])).argmax(1)
            hunter = self.hub[run[:, 0]] > 0.93 - self.p["petri_hunters"]
            morph = torch.where(hunter, HUNTER, morph)
        variant = (self.rand(k) * VARIANTS).long().clamp_max(VARIANTS - 1)
        plan = morph * VARIANTS + variant
        # Shuffle the run onto the body so neighbouring voxels sit on
        # neighbouring nodes and the lead voxel -- the whim -- is the head.
        self.vox[slots] = run
        self.plan[slots] = plan
        self.morph[slots] = morph
        self.lineage[slots] = start
        tsnr = self.tsnr[run].mean(1)
        fast = self.fast[run].mean(1)
        lo, hi = self.k_freq_lo[morph], self.k_freq_hi[morph]
        self.freq[slots] = lo + (hi - lo) * fast
        self.size[slots] = (0.8 + 0.45 * tsnr + 0.15 * self.rand(k)) * self.k_morph_size[morph]
        nodes = self.bank["n"][plan].float()
        self.emax[slots] = nodes * (0.6 + tsnr)
        life = self.k_lifespan[morph]
        self.life[slots] = life * (0.6 + 0.8 * tsnr) * (0.8 + 0.4 * self.rand(k))
        self.age[slots] = 0
        self.phase[slots] = self.rand(k) * 2 * math.pi
        fam = f.family[run[:, 0]]
        coh = f.coherence[run].mean(1).clamp(0, 1)
        weight = f.family_weight[run].mean(1)
        is_dart = (morph == DART).float()
        is_hunter = (morph == HUNTER).float()
        jitter = 0.6 + 0.8 * self.rand(k, 6)
        # food, kin, align, fear, hunt, whim
        self.brain[slots] = (
            torch.stack(
                (
                    0.8 + 0.8 * tsnr - 0.6 * is_hunter,
                    (0.3 + weight + 1.6 * (morph == AMOEBA).float())
                    * (1 + 1.5 * is_dart)
                    * (1 - is_hunter),
                    0.4 * coh + 2.4 * is_dart,
                    1.2 * (1 - is_hunter),
                    2.2 * is_hunter,
                    0.3 + fast,
                ),
                1,
            )
            * jitter
        )
        self.hue[slots] = self.voxel_hue[run[:, 0]] + 0.04 * self.randn(k)
        self.fam[slots] = fam
        self.group[slots] = torch.arange(self.next_label, self.next_label + k, device=dev)
        self.next_label += k

    def _place(self, slots: torch.Tensor, x: torch.Tensor, y: torch.Tensor, angle: torch.Tensor):
        rest = self._rest(slots)
        c, s = angle.cos()[:, None], angle.sin()[:, None]
        px = x[:, None] + c * rest[..., 0] - s * rest[..., 1]
        py = y[:, None] + s * rest[..., 0] + c * rest[..., 1]
        self.pos[slots] = torch.stack((px, py), -1)
        self.prev[slots] = self.pos[slots]
        self.heading[slots] = angle

    def _rest(self, slots: torch.Tensor | None = None) -> torch.Tensor:
        plan = self.plan if slots is None else self.plan[slots]
        size = self.size if slots is None else self.size[slots]
        return self.bank["pos"][plan] * (self.spacing * size)[:, None, None]

    def _spawn(self, k: int) -> None:
        """Spontaneous generation where the plankton is rich: keeps a dish
        that has died back from staying empty."""
        free = torch.nonzero(~self.alive)[:, 0]
        k = min(k, free.numel())
        if k <= 0:
            return
        slots = free[:k]
        energy = self._plankton_energy() * self.palive
        pick = torch.multinomial(energy + 1e-3, k, replacement=True)
        where = self.ppos[pick]
        start = self.rank[self.pvox[pick]]
        self._genome(slots, start, None)
        self._place(slots, where[:, 0], where[:, 1], self.rand(k) * 2 * math.pi)
        self.energy[slots] = 0.55 * self.emax[slots]
        self.alive[slots] = True
        self.flash[slots] = 0.6

    def _divide(self, parents: torch.Tensor) -> None:
        free = torch.nonzero(~self.alive)[:, 0]
        k = min(parents.numel(), free.numel())
        if k == 0:
            return
        parents, kids = parents[:k], free[:k]
        drift = int(self.p["petri_mutation"])
        offset = torch.randint(-drift, drift + 1, (k,), generator=self.gen).to(self.device)
        self._genome(kids, self.lineage[parents] + offset, self.morph[parents])
        centre = self.pos[parents].mean(1)
        ang = self.heading[parents]
        side = torch.stack((-ang.sin(), ang.cos()), 1) * (self.spacing * 2.2)
        self._place(
            kids, centre[:, 0] - side[:, 0], centre[:, 1] - side[:, 1], ang + 0.4 * self.randn(k)
        )
        self.pos[parents] += side[:, None]
        self.prev[parents] += side[:, None]
        half = self.energy[parents] * 0.45
        self.energy[parents] = half
        self.energy[kids] = half.clamp_max(self.emax[kids] * 0.7)
        self.hue[kids] = self.hue[parents] + 0.03 * self.randn(k)
        self.flash[parents] = 1.0
        self.flash[kids] = 1.0
        self.alive[kids] = True

    def _die(self, dead: torch.Tensor) -> None:
        k = dead.numel()
        if k == 0:
            return
        mask = self.bank["w"][self.plan[dead]] > 0
        pts = self.pos[dead][mask]
        rgb = self._node_rgb(dead)[mask]
        vel = (self.pos[dead] - self.prev[dead])[mask]
        m = pts.shape[0]
        idx = (self.dhead + torch.arange(m, device=self.device)) % self.debris_n
        self.dhead = (self.dhead + m) % self.debris_n
        centre = self.pos[dead].mean(1, keepdim=True).expand(-1, NODES, -1)[mask]
        burst = (pts - centre) * 0.05 + self.randn(m, 2) * 0.25
        self.dpos[idx] = pts
        self.dvel[idx] = vel + burst
        self.dlife[idx] = 0.6 + 0.4 * self.rand(m)
        self.drgb[idx] = rgb
        share = (self.energy[dead].clamp_min(0)[:, None] + 0.3).expand(-1, NODES)[mask] / NODES
        _deposit(self.nutrient, pts[:, 0], pts[:, 1], share * 4.0, GRID)
        self.alive[dead] = False
        self.energy[dead] = 0

    # ------------------------------------------------------------ colour

    def _palette(self) -> torch.Tensor:
        source = COLOR_SOURCES[int(self.p["color"])]
        if source == "family":
            f = self.f
            phase = self.dr.fam_phase[f.family].sin()
            hue = self.voxel_hue + 0.06 * phase + 0.05 * self.dr.live.clamp(-2, 2)
            one = torch.ones_like(hue)
            rgb = hsv_to_rgb(hue, 0.55 + 0.4 * f.family_weight, one)
        elif source in ("phase", "sign"):
            rgb = self.dr.colors()
        else:
            rgb = self.dr.base_colors()
        return rgb * self.dr.voxel_mute()[:, None]

    def _node_rgb(self, slots: torch.Tensor | None = None) -> torch.Tensor:
        palette = self._palette()
        vox = self.vox if slots is None else self.vox[slots]
        hue = self.hue if slots is None else self.hue[slots]
        own = hsv_to_rgb(hue, torch.full_like(hue, 0.8), torch.ones_like(hue))
        return palette[vox] * 0.55 + own[:, None] * 0.45

    def _plankton_energy(self) -> torch.Tensor:
        act = self.relative(self.dr.live.clamp_min(0)[self.pvox], "plankton")
        return 0.12 + 1.2 * act + 0.15 * self.tsnr[self.pvox]

    # ------------------------------------------------------------ simulation

    def step(self, dt: float) -> None:
        self.elapsed += dt
        if self.elapsed < STEP:
            return
        while self.elapsed >= STEP:
            self.elapsed -= STEP
            self.clock += STEP
            self._tick()

    def _tick(self) -> None:
        p, dr, dev = self.p, self.dr, self.device
        bank = self.bank
        sp = self.spacing
        alive = self.alive
        af = alive.float()
        plan = self.plan
        w = bank["w"][plan] * af[:, None]  # (O, M) node weights, zero when dead
        live = dr.live.clamp(-3, 3)[self.vox]  # (O, M)
        act = (live.abs().mean(1) / 1.5).clamp(0, 1)
        drive = p["petri_drive"]

        # ---- muscles: a travelling wave, a bell beat, or voxel-driven pseudopods
        self.phase = (self.phase + 2 * math.pi * self.freq * STEP * (0.6 + 0.8 * act * drive)) % (
            2 * math.pi
        )
        arg = self.phase[:, None] - bank["cph"][plan]
        bell = ((arg.sin() + 1) / 2) ** 2
        wave = torch.where(bank["pulse"][plan], bell, arg.sin())
        morph = self.morph
        bend = self.k_bend[morph][:, None]
        strength = (0.45 + 0.9 * act * drive)[:, None]
        flex = bank["amp"][plan] * (strength * wave + bend * live * drive)
        rest = self._rest() + bank["lat"][plan] * (flex * sp * self.size[:, None])[..., None]

        gs = self._group_stats()
        is_super = (gs["size"] >= 2) & alive

        # ---- the brain: a desire vector, then turn toward it
        # Each drive is a direction -- a field's gradient at the head, made
        # contrast-relative so a faint trail steers as surely as a strong one,
        # or a neighbourhood's mean heading -- weighted by this body's own
        # genes (``brain``), plus inertia. Left/right sensor contrasts steered
        # too weakly to ever form a school.
        heading = self.heading
        hx, hy = heading.cos(), heading.sin()
        centre = (self.pos * w[..., None]).sum(1) / w.sum(1).clamp_min(1e-6)[:, None]
        front = bank["front"][plan] * sp * self.size
        head_x = centre[:, 0] + hx * front
        head_y = centre[:, 1] + hy * front
        reach = sp * (3.0 + 2.0 * self.size)

        def toward(read, x=head_x, y=head_y, e=reach) -> torch.Tensor:
            gx = read(x + e, y) - read(x - e, y)
            gy = read(x, y + e) - read(x, y - e)
            mid = read(x, y)
            g = torch.stack((gx, gy), 1)
            return g / (g.norm(dim=1, keepdim=True) + 0.5 * mid[:, None] + 1e-3)

        def along(vx, vy, n) -> torch.Tensor:
            return torch.stack((vx, vy), 1) / (n[:, None] + 0.3)

        flock = p["petri_flock"]
        brain = self.brain
        food_field = self.food + self.nutrient
        scent = self.kin[:, 0]
        is_dart = (morph == DART)[:, None]
        is_eel = (morph == EEL)[:, None]
        desire = torch.stack((hx, hy), 1) * 1.2
        desire += brain[:, 0:1] * toward(lambda x, y: _sample(food_field, x, y, GRID))
        desire += (
            brain[:, 1:2]
            * flock
            * toward(lambda x, y: _sample_layer(scent, self.fam, x, y, FLOCK), e=reach * 2)
        )
        desire += brain[:, 4:5] * toward(lambda x, y: _sample(self.prey, x, y, FLOCK), e=reach * 2)
        desire -= brain[:, 3:4] * toward(
            lambda x, y: _sample(self.threat, x, y, FLOCK), e=reach * 2
        )
        kin_v = along(
            _sample_layer(self.kin[:, 1], self.fam, head_x, head_y, FLOCK),
            _sample_layer(self.kin[:, 2], self.fam, head_x, head_y, FLOCK),
            _sample_layer(scent, self.fam, head_x, head_y, FLOCK),
        )
        desire += brain[:, 2:3] * flock * kin_v
        # Darts school: every dart toward darts far off, along darts near by.
        dart_v = along(
            _sample(self.school[1], head_x, head_y, FLOCK),
            _sample(self.school[2], head_x, head_y, FLOCK),
            _sample(self.school[0], head_x, head_y, FLOCK),
        )
        school = 1.6 * toward(lambda x, y: _sample(self.school_far, x, y, FLOCK), e=reach * 4)
        desire += torch.where(is_dart, flock * (school + 2.5 * dart_v), 0.0)
        # Eels follow slime.
        slime = 1.6 * toward(lambda x, y: _sample(self.slime, x, y, FLOCK), e=reach * 1.5)
        desire += torch.where(is_eel, flock * slime, 0.0)
        # A superorganism steers as one: along the group's heading, toward its
        # middle.
        to_mid = gs["centre"] - centre
        to_mid = to_mid / (to_mid.norm(dim=1, keepdim=True) + sp * 3)
        desire += torch.where(is_super[:, None], 3.0 * gs["head"] + 1.5 * to_mid, 0.0)
        # The rim pushes the wish inward as the head nears it.
        ex = (head_x + hx * reach - self.cx) / self.rx
        ey = (head_y + hy * reach - self.cy) / self.ry
        edge = (ex * ex + ey * ey).sqrt().clamp_min(1e-6)
        inward = -torch.stack((ex / self.rx, ey / self.ry), 1)
        inward = inward / inward.norm(dim=1, keepdim=True).clamp_min(1e-9)
        desire += inward * (25.0 * (edge - 0.88).clamp_min(0))[:, None]
        cross = hx * desire[:, 1] - hy * desire[:, 0]
        dot = hx * desire[:, 0] + hy * desire[:, 1]
        turn = torch.atan2(cross, dot) * 0.35
        # The whim: the lead voxel's own swings, and a little noise.
        whim = (dr.live - getattr(dr, "shadow", dr.live)).clamp(-2, 2)[self.vox[:, 0]]
        calm = torch.where(is_dart[:, 0], 0.3, 1.0)
        turn += 0.08 * brain[:, 5] * calm * (whim * drive + 0.5 * self.randn(self.cap))
        steer = turn.clamp(-0.22, 0.22)

        # ---- body: integrate, push apart, then match the (bent) rest shape
        vel = (self.pos - self.prev) * 0.86
        new = self.pos + vel
        gx, gy = self._crowd_grad
        px = _sample(gx, new[..., 0], new[..., 1], GRID)
        py = _sample(gy, new[..., 0], new[..., 1], GRID)
        # Crowding moves a body as a whole: pushed node by node, a soft body's
        # own nodes push each other out and it bursts into beads.
        push = (torch.stack((px, py), -1) * w[..., None]).sum(1) / w.sum(1).clamp_min(1e-6)[:, None]
        # Amoebae adhere to their own family: less mutual pressure, and a pull
        # up their kin scent, so they pack into tissue with many nuclei.
        is_amoeba = (morph == AMOEBA)[:, None]
        new = new - push[:, None] * (2.0 * sp) * torch.where(is_amoeba, 0.45, 1.0)[..., None]
        ks = self.kin[:, 0]
        e = sp * 2
        kgx = _sample_layer(ks, self.fam, centre[:, 0] + e, centre[:, 1], FLOCK) - _sample_layer(
            ks, self.fam, centre[:, 0] - e, centre[:, 1], FLOCK
        )
        kgy = _sample_layer(ks, self.fam, centre[:, 0], centre[:, 1] + e, FLOCK) - _sample_layer(
            ks, self.fam, centre[:, 0], centre[:, 1] - e, FLOCK
        )
        pull = torch.stack((kgx, kgy), 1)
        pull = pull / (pull.norm(dim=1, keepdim=True) + 0.05) * (0.25 * sp * p["petri_flock"])
        new = new + torch.where(is_amoeba, pull, 0.0)[:, None]
        new = new + torch.where(is_super[:, None], (gs["centre"] - centre) * 0.03, 0.0)[:, None]
        fx = _sample(self.flow[0], new[..., 0], new[..., 1], FLOCK)
        fy = _sample(self.flow[1], new[..., 0], new[..., 1], FLOCK)
        new = new + torch.stack((fx, fy), -1) * 0.04
        wn = w / w.sum(1, keepdim=True).clamp_min(1e-6)
        c = (new * wn[..., None]).sum(1)
        q = new - c[:, None]
        r = rest - (rest * wn[..., None]).sum(1)[:, None]
        cross = (wn * (r[..., 0] * q[..., 1] - r[..., 1] * q[..., 0])).sum(1)
        dot = (wn * (r[..., 0] * q[..., 0] + r[..., 1] * q[..., 1])).sum(1)
        theta = torch.atan2(cross, dot) + steer
        speed = self.k_speed[morph] * sp * self.size
        pulse_now = ((self.phase.sin() + 1) / 2) ** 2
        thrust = torch.where(
            morph == MEDUSA,
            speed * 9.0 * (pulse_now - self.pulse_prev).clamp_min(0),
            speed * (0.45 + 0.75 * act * drive),
        )
        self.pulse_prev = pulse_now
        ct, st = theta.cos(), theta.sin()
        goal_x = (
            c[:, 0:1] + ct[:, None] * r[..., 0] - st[:, None] * r[..., 1] + (ct * thrust)[:, None]
        )
        goal_y = (
            c[:, 1:2] + st[:, None] * r[..., 0] + ct[:, None] * r[..., 1] + (st * thrust)[:, None]
        )
        stiff = self.k_stiff[morph][:, None, None]
        new = new + (torch.stack((goal_x, goal_y), -1) - new) * stiff
        # A DVARS spike is a quake: every body is thrown from the middle.
        quake = max(0.0, dr.d - 2.0) * p["flash"]
        if quake > 0:
            out = new - torch.tensor([self.cx, self.cy], device=dev)
            new = new + out / out.norm(dim=-1, keepdim=True).clamp_min(1.0) * (quake * sp)
        # A soft wall before the hard one, so bodies bounce off the rim
        # rather than pile up against it.
        ox = (new[..., 0] - self.cx) / self.rx
        oy = (new[..., 1] - self.cy) / self.ry
        rr = (ox * ox + oy * oy).sqrt().clamp_min(1e-6)
        shove = ((rr - 0.9).clamp_min(0) * 12 * sp)[..., None]
        new = (
            new
            - torch.stack((ox * self.rx, oy * self.ry), -1)
            / (rr * min(self.rx, self.ry))[..., None]
            * shove
        )
        new = self._contain(new)
        keep = alive[:, None, None]
        self.prev = torch.where(keep, self.pos, self.prev)
        self.pos = torch.where(keep, new, self.pos)
        self.heading = torch.where(alive, theta, self.heading)

        # ---- metabolism, predation, division, death
        nx, ny = self.pos[..., 0], self.pos[..., 1]
        appetite = self.k_appetite[morph]
        eaten = (_sample(food_field, nx, ny, GRID) * w).sum(1) * appetite
        # A superorganism shrugs off bites in proportion to its size.
        bitten = (_sample(self.mouths, nx, ny, GRID) * w).sum(1) * (morph != HUNTER) / gs["size"]
        catch = _sample(self.crowd_prey, head_x, head_y, GRID) * (morph == HUNTER)
        fert = p["petri_fertility"]
        nodes = w.sum(1)
        # Kill the winner: a morph past its seeded share pays more to live, as
        # if its own parasites spread with it. Without it the best grazer took
        # the whole dish within a minute, every run.
        count = torch.bincount(morph[alive], minlength=len(MORPHS)).float()
        share = count / count.sum().clamp_min(1)
        crowding = (share / self.target_share).clamp(0.5, 6.0)
        cost = self.k_cost[morph] * nodes * (0.6 + 0.6 * act) * crowding[morph]
        cost = cost * gs["size"].clamp_min(1) ** -0.25  # fusion pays
        gain = 0.42 * fert * eaten + 25.0 * catch
        self.energy = torch.where(
            alive,
            (self.energy + STEP * (gain - 0.16 * cost - 2.5 * bitten)).clamp_max(self.emax),
            self.energy,
        )
        # Members share what they have.
        frac = self.energy / self.emax
        mean = torch.zeros_like(gs["count"]).index_add_(0, gs["inv"], frac * af)
        mean = mean / gs["count"].clamp_min(1)
        self.energy = torch.where(
            is_super, self.energy.lerp(mean[gs["inv"]] * self.emax, 0.1), self.energy
        )
        self.age += STEP * af
        self.flash = (self.flash * 0.88 + 1.5 * bitten).clamp_max(1.5)
        dead = torch.nonzero(alive & ((self.energy <= 0) | (self.age > self.life)))[:, 0]
        self._die(dead)
        ready = self.alive & (self.energy > 0.85 * self.emax) & (self.age > 4.0)
        ready = torch.nonzero(ready)[:, 0]
        if ready.numel():
            self._divide(ready[torch.randperm(ready.numel(), generator=self.gen).to(dev)])
        # New life keeps hatching where the plankton is rich (active voxels),
        # a trickle always and a flood when the dish has died back.
        self._hatch += self.cap * 0.004 * STEP * p["petri_fertility"]
        lull = self.cap * 0.25 - int(self.alive.sum())
        if lull > 0:
            self._hatch += lull * 0.02
        if self._hatch >= 1:
            self._spawn(int(self._hatch))
            self._hatch -= int(self._hatch)

        self._ticks += 1
        if self._ticks % MERGE_EVERY == 0 and p["petri_merge"] > 0:
            self._merge()
        self._fields(head_x, head_y)
        self._plankton(fert)
        self._debris()

    def _group_stats(self) -> dict[str, torch.Tensor]:
        """Per body: its superorganism's size, centre, mean heading and hue."""
        dev = self.device
        af = self.alive.float()
        w = self.bank["w"][self.plan] * af[:, None]
        centre = (self.pos * w[..., None]).sum(1) / w.sum(1).clamp_min(1e-6)[:, None]
        uniq, inv = torch.unique(self.group, return_inverse=True)
        g = uniq.numel()
        count = torch.zeros(g, device=dev).index_add_(0, inv, af)
        csum = torch.zeros(g, 2, device=dev).index_add_(0, inv, centre * af[:, None])
        hvec = torch.stack((self.heading.cos(), self.heading.sin()), 1) * af[:, None]
        hsum = torch.zeros(g, 2, device=dev).index_add_(0, inv, hvec)
        slot = torch.where(self.alive, torch.arange(self.cap, device=dev), self.cap - 1)
        rep = torch.full((g,), self.cap - 1, device=dev, dtype=torch.long)
        rep.scatter_reduce_(0, inv, slot, reduce="amin")
        n = count.clamp_min(1)[:, None]
        return {
            "inv": inv,
            "uniq": uniq,
            "count": count,
            "own_centre": centre,
            "size": count[inv],
            "centre": (csum / n)[inv],
            "head": (hsum / n)[inv],
            "hue": self.hue[rep][inv],
        }

    def _merge(self) -> None:
        """Fuse touching, well-fed kin into superorganisms; let strays go.

        Neighbours are found by sorting bodies on (16 px cell, family), so
        only adjacent entries can pair -- no all-pairs distance. Two grids
        offset by half a cell, so a touching pair shares a cell in at least
        one of them.
        """
        dev = self.device
        gs = self._group_stats()
        centre, inv, count = gs["own_centre"], gs["inv"], gs["count"]
        front = self.bank["front"][self.plan] * self.spacing * self.size
        ok = self.alive & (self.energy > 0.45 * self.emax)
        ids = torch.arange(self.cap, device=dev)
        target = torch.arange(len(count), device=dev)
        cols = self.width // 16 + 2
        for shift in (0.0, 8.0):
            cx = ((centre[:, 0] + shift) / 16).long().clamp(0, cols - 1)
            cy = ((centre[:, 1] + shift) / 16).long().clamp_min(0)
            key = (cy * cols + cx) * self.dr.n_fam + self.fam
            key = torch.where(ok, key, -1 - ids)
            order = torch.argsort(key)
            k = key[order]
            a, b = order[:-1], order[1:]
            gap = (centre[a] - centre[b]).norm(dim=1)
            pair = (
                (k[:-1] == k[1:])
                & (k[:-1] >= 0)
                & (gap < (front[a] + front[b]) * 1.3 * self.p["petri_merge"])
                & (inv[a] != inv[b])
                & (count[inv[a]] + count[inv[b]] <= MAX_SUPER)
            )
            lo, hi = torch.minimum(inv[a], inv[b]), torch.maximum(inv[a], inv[b])
            target.scatter_reduce_(0, hi, torch.where(pair, lo, hi), reduce="amin")
        for _ in range(4):  # pointer jumping: chains of fusions resolve
            target = target[target]
        joined = target[inv]
        # The whole new superorganism lights up, founder included.
        grown = torch.zeros(len(count), dtype=torch.bool, device=dev)
        grown[target[target != torch.arange(len(count), device=dev)]] = True
        self.flash = torch.where(grown[joined], 1.2, self.flash)
        group = gs["uniq"][joined]
        # Strays: a member that has drifted far from its group's middle leaves.
        reach = 3.0 * count[joined].sqrt() * front
        mid = torch.zeros(len(count), 2, device=dev).index_add_(
            0, joined, centre * self.alive.float()[:, None]
        )
        n = torch.zeros(len(count), device=dev).index_add_(0, joined, self.alive.float())
        mid = mid / n.clamp_min(1)[:, None]
        stray = (centre - mid[joined]).norm(dim=1) > reach
        fresh = torch.arange(self.next_label, self.next_label + self.cap, device=dev)
        self.next_label += self.cap
        self.group = torch.where(stray, fresh, group)

    def _contain(self, pts: torch.Tensor) -> torch.Tensor:
        dx = (pts[..., 0] - self.cx) / self.rx
        dy = (pts[..., 1] - self.cy) / self.ry
        r = (dx * dx + dy * dy).sqrt()
        scale = torch.where(r > 0.985, 0.985 / r.clamp_min(1e-6), torch.ones_like(r))
        x = self.cx + dx * scale * self.rx
        y = self.cy + dy * scale * self.ry
        x = x.clamp(1.0, self.width - 2.0)
        y = y.clamp(1.0, self.height - 2.0)
        return torch.stack((x, y), -1)

    def _fields(self, head_x: torch.Tensor, head_y: torch.Tensor) -> None:
        """The shared fields every brain reads on the next tick."""
        dev = self.device
        af = self.alive.float()
        w = self.bank["w"][self.plan] * af[:, None]
        nx, ny = self.pos[..., 0].reshape(-1), self.pos[..., 1].reshape(-1)
        wf = w.reshape(-1)
        crowd = torch.zeros(self.gh, self.gw, device=dev)
        _deposit(crowd, nx, ny, wf, GRID)
        crowd = blur(crowd, 1)
        self.crowd = crowd
        gy, gx = torch.gradient(crowd)
        self._crowd_grad = (gx.clamp(-1, 1), gy.clamp(-1, 1))
        is_hunter = self.morph == HUNTER
        prey_w = (w * (~is_hunter).float()[:, None]).reshape(-1)
        prey_fine = torch.zeros_like(crowd)
        _deposit(prey_fine, nx, ny, prey_w, GRID)
        self.crowd_prey = blur(prey_fine, 1) * 0.25
        mouths = torch.zeros_like(crowd)
        _deposit(mouths, head_x, head_y, af * is_hunter.float(), GRID)
        self.mouths = blur(mouths, 1)
        grazing = torch.zeros_like(crowd)
        appetite = self.k_appetite[self.morph]
        _deposit(grazing, nx, ny, (w * appetite[:, None]).reshape(-1), GRID)
        self.grazing = blur(grazing, 1)

        centre = (self.pos * w[..., None]).sum(1) / w.sum(1).clamp_min(1e-6)[:, None]
        vel = ((self.pos - self.prev) * w[..., None]).sum(1) / w.sum(1).clamp_min(1e-6)[:, None]
        n_fam = self.kin.shape[0]
        deposit = torch.zeros(n_fam * 3, self.fh * self.fw, device=dev)
        layer = self.fam.clamp(0, n_fam - 1)
        gxp = (centre[:, 0] / FLOCK - 0.5).round().long().clamp(0, self.fw - 1)
        gyp = (centre[:, 1] / FLOCK - 0.5).round().long().clamp(0, self.fh - 1)
        cell = gyp * self.fw + gxp
        speed = vel.norm(dim=1).clamp_min(1e-6)
        vals = torch.stack((af, af * vel[:, 0] / speed, af * vel[:, 1] / speed), 1)
        cells = self.fh * self.fw
        for ch in range(3):
            deposit.view(-1).index_add_(0, (layer * 3 + ch) * cells + cell, vals[:, ch])
        fresh = _gauss_blur(deposit.view(n_fam * 3, self.fh, self.fw), 3.0).view(
            n_fam, 3, self.fh, self.fw
        )
        self.kin = self.kin * 0.9 + fresh * 0.6
        prey = torch.zeros(self.fh * self.fw, device=dev)
        prey.index_add_(0, cell, af * (~is_hunter).float() * w.sum(1))
        self.prey = _gauss_blur(prey.view(1, self.fh, self.fw), 4.0)[0]
        threat = torch.zeros(self.fh * self.fw, device=dev)
        threat.index_add_(0, cell, af * is_hunter.float() * 4)
        self.threat = _gauss_blur(threat.view(1, self.fh, self.fw), 3.0)[0]
        # Eels lay slime and follow it, so their paths self-reinforce into
        # highways (the physarum rule, at the scale of whole bodies).
        is_eel = (self.morph == EEL).float()[:, None]
        slime = torch.zeros(self.fh, self.fw, device=dev)
        _deposit(slime, nx, ny, (w * is_eel).reshape(-1) * 0.08, FLOCK)
        self.slime = blur(self.slime, 1) * 0.985 + slime
        # Every dart reads every dart: one murmuration, whatever the family.
        dart = af * (self.morph == DART).float()
        school = torch.zeros(3, self.fh * self.fw, device=dev)
        school[0].index_add_(0, cell, dart)
        school[1].index_add_(0, cell, dart * vel[:, 0] / speed)
        school[2].index_add_(0, cell, dart * vel[:, 1] / speed)
        self.school = blur(school.view(3, self.fh, self.fw), 2)
        # A long-range copy for cohesion: darts sit ~70 px apart in a full
        # dish, out of reach of the near field, and never found each other.
        self.school_far = _gauss_blur(self.school[0][None], 7.0)[0]  # ~56 px
        flow = torch.zeros(3, self.fh * self.fw, device=dev)
        flow[0].index_add_(0, cell, af)
        flow[1].index_add_(0, cell, af * vel[:, 0])
        flow[2].index_add_(0, cell, af * vel[:, 1])
        flow = blur(flow.view(3, self.fh, self.fw), 3)
        self.flow = flow[1:] / (flow[0:1] + 0.05)
        self.nutrient = blur(self.nutrient, 1) * 0.993

    def _plankton(self, fert: float) -> None:
        dev = self.device
        n = self.ppos.shape[0]
        if n == 0:
            self.food.zero_()
            return
        x, y = self.ppos[:, 0], self.ppos[:, 1]
        fx = _sample(self.flow[0], x, y, FLOCK)
        fy = _sample(self.flow[1], x, y, FLOCK)
        jitter = self.randn(n, 2) * (0.12 + 0.5 * self.fast[self.pvox])[:, None]
        tether = (self.phome - self.ppos) * 0.02
        self.ppos = self.ppos + tether + torch.stack((fx, fy), 1) * 0.6 + jitter
        energy = self._plankton_energy()
        # Grazed plankton dies and regrows at home, faster where it is active.
        graze = _sample(self.grazing, self.ppos[:, 0], self.ppos[:, 1], GRID)
        eaten = self.palive & (self.rand(n) < (graze * 0.025).clamp_max(0.3))
        self.ptimer = torch.where(eaten, 1.0, self.ptimer - STEP * 0.9 * fert * energy)
        regrow = ~self.palive & (self.ptimer <= 0)
        self.ppos = torch.where(regrow[:, None], self.phome + self.randn(n, 2) * 1.5, self.ppos)
        self.palive = (self.palive & ~eaten) | regrow
        food = torch.zeros(self.gh, self.gw, device=dev)
        _deposit(food, self.ppos[:, 0], self.ppos[:, 1], energy * self.palive, GRID)
        # Per unit area, so the dish feeds alike at any plankton count.
        scale = (self.height * self.width * 0.12) / max(1, n)
        self.food = blur(food, 1) * (scale * 0.35)

    def _debris(self) -> None:
        live = self.dlife > 0
        x, y = self.dpos[:, 0], self.dpos[:, 1]
        fx = _sample(self.flow[0], x, y, FLOCK)
        fy = _sample(self.flow[1], x, y, FLOCK)
        self.dpos = self.dpos + self.dvel + torch.stack((fx, fy), 1) * 0.5
        self.dvel = self.dvel * 0.93 + self.randn(self.debris_n, 2) * 0.05
        self.dlife = torch.where(live, self.dlife - STEP / 3.5, self.dlife)

    # ------------------------------------------------------------ drawing

    def render(self) -> torch.Tensor:
        h, w = self.height, self.width
        dev = self.device
        p = self.p
        glow = p["petri_glow"]
        bank = self.bank
        af = self.alive.float()
        wnode = bank["w"][self.plan] * af[:, None]
        rgb = self._node_rgb()  # (O, M, 3)

        # Under the bodies: plankton and debris as single pixels.
        under = torch.zeros(h * w, 3, device=dev)
        palette = self._palette()
        pe = self.relative(self.dr.live.clamp_min(0)[self.pvox], "plankton_draw")
        prgb = palette[self.pvox] * (0.3 + 1.4 * pe * glow)[:, None] * self.palive[:, None]
        splat(under, self.ppos[:, 0], self.ppos[:, 1], prgb, w, h)
        dl = self.dlife.clamp_min(0)
        splat(under, self.dpos[:, 0], self.dpos[:, 1], self.drgb * (dl * 0.8)[:, None], w, h)

        # Bodies: metaball fields at half resolution, shaded at full.
        bh, bw = (h + 1) // 2, (w + 1) // 2
        nx = self.pos[..., 0].reshape(-1)
        ny = self.pos[..., 1].reshape(-1)
        wf = wnode.reshape(-1)
        kind = bank["kind"][self.plan]
        nuc = (kind == KIND_NUCLEUS).float().reshape(-1) * wf
        # Film phase: hue plus how fed the body is; hunters sit on the red
        # order of the film, so they read hot whatever their family.
        # A superorganism wears one film, its founder's, and shimmers.
        gs = self._group_stats()
        is_super = (gs["size"] >= 2) & self.alive
        hue = torch.where(is_super, gs["hue"], self.hue)
        film = (
            torch.where(self.morph == HUNTER, -0.42, hue + self.energy / self.emax * 0.4)[:, None]
            .expand(-1, NODES)
            .reshape(-1)
        )
        shimmer = torch.where(is_super, 0.2 + 0.1 * (self.clock * 3 + hue * 6).sin(), 0.0)
        flash = torch.maximum(self.flash, shimmer)[:, None].expand(-1, NODES).reshape(-1)
        vals = torch.cat(
            (
                wf[:, None],
                rgb.reshape(-1, 3) * wf[:, None],
                (film * wf)[:, None],
                nuc[:, None],
                (flash * wf)[:, None],
                (self.k_opacity[self.morph][:, None].expand(-1, NODES).reshape(-1) * wf)[:, None],
            ),
            1,
        )
        chans = torch.zeros(8, bh, bw, device=dev)
        _deposit(chans, nx, ny, vals, 2)
        sigma = max(0.6, 0.8 * self.spacing / 2)
        chans = _gauss_blur(chans, sigma)

        # Organelles: the body's own voxels, a pixel or two each, blinking with
        # their live value, drawn over the cytoplasm.
        inner = (kind != KIND_BODY) & (wnode > 0)
        bright = self.relative(self.dr.live.clamp_min(0)[self.vox] * inner, "organelle")
        orgb = (rgb * 0.6 + 0.4) * ((0.25 + 1.4 * bright) * glow * inner)[..., None]
        over = torch.zeros(h * w, 3, device=dev)
        splat(over, nx, ny, orgb.reshape(-1, 3), w, h)
        haze = self.nutrient + self.food * 0.3 + self.slime_up() * 1.5
        shade = (
            2 * math.pi * sigma * sigma,  # a lone unit node's peak becomes 1
            float(p["petri_film"]),
            0.3 * self.dr.g * float(p["tint"]),
            1.0 if DISHES[int(p["petri_dish"])] == "ellipse" else 0.0,
        )
        if dev.type == "cpu":
            out = torch.empty(h, w, 3, dtype=torch.uint8)
            _shade_cpu(
                chans.contiguous().numpy(),
                under.numpy(),
                over.numpy(),
                haze.contiguous().numpy(),
                self.dish_r.numpy(),
                out.numpy(),
                GAMMA,
                *shade,
            )
        else:
            out = _shade_tensor(chans, under, over, haze, self.dish_r, h, w, *shade)
        self._remember()
        return out

    def slime_up(self) -> torch.Tensor:
        """The slime field on the fine grid the shader's haze reads."""
        return F.interpolate(
            self.slime[None, None], size=(self.gh, self.gw), mode="bilinear", align_corners=False
        )[0, 0]

    def _remember(self) -> None:
        w = self.bank["w"][self.plan] * self.alive.float()[:, None]
        far = torch.full_like(self.pos[..., 0], 1e9)
        sx = torch.where(w > 0, self.pos[..., 0], far).reshape(-1)
        sy = torch.where(w > 0, self.pos[..., 1], far).reshape(-1)
        px = torch.where(self.palive, self.ppos[:, 0], 1e9)
        py = torch.where(self.palive, self.ppos[:, 1], 1e9)
        vox = torch.cat((self.vox.reshape(-1), self.pvox))
        weight = torch.cat((w.reshape(-1) + 1.0, torch.zeros_like(px)))
        self.remember(torch.cat((sx, px)), torch.cat((sy, py)), vox, weight)
