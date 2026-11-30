"""A voxel's gliders and sparks live, spend energy and hatch again."""

from __future__ import annotations

import math

import numba
import torch

from fastfuncstuff.memory import dataviz_pixel_chunk

from ..drives import Param, uniform_disc
from .base import Scene

S = "pixels"
HOMES = ("function", "anatomy")


@numba.njit(cache=True)
def _step_cpu(voxels, styles, temperaments, energy, offsets, headings, rates, wind, dt, tick):
    # A fused loop avoids copying a whole swarm through several temporary arrays.
    for i in range(len(energy)):
        voxel, style, temper = voxels[i], styles[i], temperaments[i]
        burn, recharge, push, cosine, sine = rates[style, voxel]
        x, y = offsets[i]
        hx, hy = headings[i]
        if energy[i] > 0:
            energy[i] -= dt * burn / temper
            if energy[i] <= 0:
                energy[i] = -temper
        else:
            energy[i] += dt * recharge
            if energy[i] > 0:
                energy[i] = 1
                radius = 0.035 + 0.09 * temper
                offsets[i, 0], offsets[i, 1] = hx * radius, hy * radius
                headings[i, 0], headings[i, 1] = -hy, hx
                continue
        wind_scale = 0.45 if style else 1.0
        wx, wy = wind[voxel]
        offsets[i, 0] = x * cosine - y * sine + tick * (wx * wind_scale + hx * push * temper)
        offsets[i, 1] = y * cosine + x * sine + tick * (wy * wind_scale + hy * push * temper)


@numba.njit(cache=True)
def _raster_cpu(
    raster, voxels, home, offsets, energy, mute, scale_x, scale_y, w, h, stride, stages
):
    for i in range(len(energy)):
        voxel = voxels[i]
        age = energy[i]
        if age <= 0 or mute[voxel]:
            continue
        x = math.floor((home[voxel, 0] + offsets[i, 0]) * scale_x + w * 0.5)
        y = math.floor((home[voxel, 1] + offsets[i, 1]) * scale_y + h * 0.5)
        if 0 <= x < w and 0 <= y < h:
            cell = y * w + x
            key = int(min(age, 1) * stages) * stride + i + 1
            raster[cell] = max(raster[cell], key)


@numba.njit(cache=True)
def _shade_cpu(raster, owner_mask, energy, palette, frame, winners):
    n_voxels = len(palette)
    for cell in range(len(raster)):
        agent = (raster[cell] & owner_mask) - 1
        if agent < 0:
            continue
        voxel = agent % n_voxels
        winners[cell] = voxel
        strength = 0.28 + 0.42 * min(energy[agent], 1) + 0.15 * ((agent // n_voxels) % 2)
        for channel in range(3):
            frame[cell, channel] = int(min(1, max(0, palette[voxel, channel] * strength)) * 255)


class PixelsScene(Scene):
    name = S
    blurb = "living pixels: voxel gliders and sparks hatch, drift and die"
    PARAMS = (
        Param("pixel_copies", 5, 1, 12, S, "agents per voxel", scene=S),
        Param("pixel_life", 1.5, 0.25, 5.0, S, "base lifetime in seconds", scene=S),
        Param("pixel_dormancy", 0.75, 0.1, 4.0, S, "time before a dead agent can hatch", scene=S),
        Param("pixel_drift", 0.6, 0.05, 2.0, S, "how fast agents move", scene=S),
        Param(
            "pixel_coupling",
            1.0,
            0.0,
            2.0,
            S,
            "how strongly correlated partners steer agents",
            scene=S,
        ),
        Param("pixel_home", 0, 0, 1, S, "where agents hatch", HOMES, scene=S),
        Param("pixel_zoom", 0.82, 0.3, 2.0, S, "zoom", scene=S),
    )

    def __init__(self, drives, width, height, seed=0):
        super().__init__(drives, width, height, seed)
        f = self.f
        self.homes = (
            uniform_disc(f.func[:, :2]),
            f.anat[:, :2] * f.anat.new_tensor([1.0, -1.0]),
        )
        # Pick one local partner using the existing low-rank correlation model.
        # A boundary self-entry must never win the comparison.
        neighbours = f.extras["neighbours"]
        self.partner = torch.empty(f.n_voxels, dtype=torch.long, device=self.device)
        self.link = torch.empty_like(f.coherence)
        chunk = dataviz_pixel_chunk(f.n_voxels * f.k_active, self.device) // f.k_active
        chunk = max(1, chunk)
        for start in range(0, f.n_voxels, chunk):
            end = min(start + chunk, f.n_voxels)
            nb = neighbours[start:end]
            ids = torch.arange(start, end, device=self.device)
            corr = (f.loadings[nb] * f.loadings[start:end, None]).sum(-1)
            corr = corr.masked_fill(nb == ids[:, None], -1.0)
            strength, best = corr.max(1)
            self.partner[start:end] = nb.gather(1, best[:, None])[:, 0]
            self.link[start:end] = strength.clamp(0.0, 1.0)
        self.reserve = 0.75 + 0.65 * f.extras["bands"][:, 0] + 0.35 * f.tsnr
        self._reset()

    def _reset(self) -> None:
        n = self.f.n_voxels
        count = n * int(self.p["pixel_copies"])
        ids = torch.arange(count, device=self.device)
        self.vox = ids % n
        self.style = (ids // n) % 2
        self.agent_ids = ids.to(torch.int32) + 1
        self.chunk = dataviz_pixel_chunk(count, self.device)
        self._set_home()
        # Per-agent temperaments and staggered ages keep births asynchronous.
        angle = self.rand(count) * (2 * math.pi)
        self.heading = torch.stack((angle.cos(), angle.sin()), dim=1)
        self.temper = 0.6 + self.rand(count) * 0.8
        self.energy = self.rand(count) * 1.9 - 0.9
        self.offset = torch.empty_like(self.heading)
        for sl in self._chunks():
            self.offset[sl] = self.heading[sl] * (0.035 + 0.18 * self.rand(len(self.vox[sl]), 1))

    def _chunks(self):
        for start in range(0, self.vox.numel(), self.chunk):
            yield slice(start, start + self.chunk)

    def _set_home(self) -> None:
        self.home = self.homes[int(self.p["pixel_home"])]
        self._vortex_phase = 10 * self.home.flip((1,))
        self._winner = None

    def on_param(self, name, value):
        if name == "pixel_copies" and self.vox.numel() != self.f.n_voxels * int(value):
            self._reset()
        elif name == "pixel_home":
            self._set_home()

    def on_resize(self):
        self._winner = None

    def step(self, dt: float) -> None:
        p, dr, f = self.p, self.dr, self.f
        if dt <= 0:
            return
        live = dr.live.clamp(-3.0, 3.0)
        activity = (live.abs() / 2).clamp_max(1)
        family = (dr.fam[f.family] / 2).clamp(-1, 1) * f.family_weight
        edge = (live * live[self.partner]).clamp(-2, 2) * (0.5 * self.link)
        # Signed co-fluctuation modulates the turn in place. The edge carries
        # no direction of influence between the two source voxels.
        current = (0.6 * family + 0.4 * edge) * p["pixel_coupling"]
        wake = 0.45 + 1.6 * activity + 0.5 * edge.clamp_min(0)
        trend = ((dr.live - dr.shadow).abs() * 1.8).clamp_max(1)
        # Nearby births feel the same eddies, whose direction follows the
        # phase of their network. Individual headings loosen that alignment.
        phase = dr.fam_phase[f.family, None]
        wind = (self._vortex_phase + phase).sin() * (0.15 + 0.35 * current.abs())[:, None]
        food = torch.stack((activity, trend))
        burn = (1.35 - 0.85 * food) / (p["pixel_life"] * self.reserve)
        recharge = wake * (0.55 + 0.9 * food) / p["pixel_dormancy"]
        push = (0.12 + 0.45 * food) * food.new_tensor([[0.65], [1.8]])
        tick = dt * p["pixel_drift"]
        # Normalise the rotation so strong currents cannot increase the orbit
        # radius by taking a larger integration step.
        rotation = (current * 3.5 + food.new_tensor([[1.0], [-1.4]])) * tick
        cosine = (1 - 0.9 * tick) * torch.rsqrt(1 + rotation.square())
        rates = torch.stack((burn, recharge, push, cosine, cosine * rotation), dim=-1)
        if self.device.type == "cpu":
            _step_cpu(
                self.vox.numpy(),
                self.style.numpy(),
                self.temper.numpy(),
                self.energy.numpy(),
                self.offset.numpy(),
                self.heading.numpy(),
                rates.numpy(),
                wind.numpy(),
                dt,
                tick,
            )
            return
        for sl in self._chunks():
            vox = self.vox[sl]
            style = self.style[sl]
            temper = self.temper[sl]
            energy = self.energy[sl]
            active = energy > 0
            burn, recharge, push, cosine, sine = rates[style, vox].unbind(-1)
            next_energy = torch.where(active, energy - dt * burn / temper, energy + dt * recharge)
            birth = ~active & (next_energy > 0)
            next_energy = torch.where(birth, 1.0, next_energy)
            self.energy[sl] = torch.where(active & (next_energy <= 0), -temper, next_energy)

            offset = self.offset[sl]
            heading = self.heading[sl]
            spin = torch.stack((-offset[:, 1], offset[:, 0]), dim=1)
            # The spring keeps a region recognisable while the circulation
            # lets its agents trace arcs through neighbouring territories.
            drift = wind[vox] * torch.where(style == 1, 0.45, 1.0)[:, None]
            turned = offset * cosine[:, None] + spin * sine[:, None]
            moved = turned + (drift + heading * (push * temper)[:, None]) * tick
            hatch = heading * (0.035 + 0.09 * temper[:, None])
            self.offset[sl] = torch.where(birth[:, None], hatch, moved)
            # Turn the next hatch away from the last path, without an RNG
            # draw or a transfer each frame.
            rotated = torch.stack((-heading[:, 1], heading[:, 0]), dim=1)
            self.heading[sl] = torch.where(birth[:, None], rotated, heading)

    def render(self) -> torch.Tensor:
        h, w = self.height, self.width
        zoom = 0.45 * self.p["pixel_zoom"]
        scale_x = zoom * (w if self.p["pixel_home"] == 0 else min(w, h))
        scale_y = zoom * (h if self.p["pixel_home"] == 0 else min(w, h))
        count = self.vox.numel()
        # Store the winning agent and its life stage in one integer. Integer
        # max is order independent and collisions keep a single crisp colour.
        stride = 1 << count.bit_length()
        stages = min(31, (2**31 - 1 - count) // stride)
        raster = torch.zeros(h * w, dtype=torch.int32, device=self.device)
        mute = self.dr.mute[self.f.family]
        palette = self.dr.colors()
        if self.device.type == "cpu":
            _raster_cpu(
                raster.numpy(),
                self.vox.numpy(),
                self.home.numpy(),
                self.offset.numpy(),
                self.energy.numpy(),
                mute.numpy(),
                scale_x,
                scale_y,
                w,
                h,
                stride,
                stages,
            )
            winners = torch.full((h * w,), -1, dtype=torch.int32, device=self.device)
            frame = torch.zeros((h * w, 3), dtype=torch.uint8, device=self.device)
            _shade_cpu(
                raster.numpy(),
                stride - 1,
                self.energy.numpy(),
                palette.numpy(),
                frame.numpy(),
                winners.numpy(),
            )
            self._winner = winners.view(h, w)
            return frame.view(h, w, 3)
        for sl in self._chunks():
            vox = self.vox[sl]
            xy = self.home[vox] + self.offset[sl]
            x = (xy[:, 0] * scale_x + w * 0.5).floor().long()
            y = (xy[:, 1] * scale_y + h * 0.5).floor().long()
            energy = self.energy[sl]
            visible = (energy > 0) & ~mute[vox] & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            cell = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
            score = (energy.clamp(0, 1) * stages).to(torch.int32)
            key = score * stride + self.agent_ids[sl]
            raster.scatter_reduce_(0, cell, torch.where(visible, key, 0), reduce="amax")
        owner = (raster & (stride - 1)).long()
        self._winner = torch.where(owner > 0, (owner - 1) % self.f.n_voxels, -1).view(h, w)
        slot = (owner - 1).clamp_min(0)
        strength = 0.28 + 0.42 * self.energy[slot].clamp(0, 1) + 0.15 * self.style[slot]
        rgb = palette[self._winner.flatten().clamp_min(0)]
        rgb = (rgb * strength[:, None]).clamp(0, 1) * 255
        return torch.where(owner[:, None] > 0, rgb, 0).to(torch.uint8).view(h, w, 3)

    def pick(self, x: float, y: float, radius: float = 6.0) -> int | None:
        if self._winner is None:
            return None
        r = math.ceil(radius)
        x0, x1 = max(0, math.floor(x) - r), min(self.width, math.floor(x) + r + 1)
        y0, y1 = max(0, math.floor(y) - r), min(self.height, math.floor(y) + r + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        patch = self._winner[y0:y1, x0:x1]
        dx = torch.arange(x0, x1, dtype=torch.float32, device=self.device) - x
        dy = torch.arange(y0, y1, dtype=torch.float32, device=self.device) - y
        distance = dx.square()[None, :] + dy.square()[:, None]
        distance.masked_fill_((patch < 0) | (distance > radius**2), math.inf)
        winner = int(distance.argmin())
        return (
            int(patch.flatten()[winner])
            if math.isfinite(float(distance.flatten()[winner]))
            else None
        )

    def locate(self, v: int) -> tuple[float, float] | None:
        if self._winner is None:
            return None
        hits = torch.nonzero(self._winner == v)
        if hits.numel() == 0:
            return None
        y, x = hits[0].tolist()
        return float(x), float(y)
