"""Voxel swarms with short-range pressure and longer-range attraction."""

from __future__ import annotations

import math

import torch

from fastfuncstuff.memory import dataviz_pixel_chunk

from ..drives import Param, splat
from .base import Scene

S = "shoal"


class ShoalScene(Scene):
    name = S
    blurb = "Correlated voxels swim together, gathering around active neighbours."
    PARAMS = (
        Param(
            "shoal_ground", 0, 0, 1, S, "light on dark or ink on paper", ("night", "paper"), scene=S
        ),
        Param("shoal_pull", 1.0, 0, 2, S, "attraction to active clusters", scene=S),
        Param("shoal_swim", 1.0, 0, 3, S, "family swimming speed", scene=S),
    )

    def __init__(self, drives, width, height, seed=0):
        super().__init__(drives, width, height, seed)
        row, col, _, _ = drives.weave(width / height)
        self.pos = torch.stack((col, row), 1)
        self.vel = torch.zeros_like(self.pos)
        self.heading = self.rand(drives.n_fam) * math.tau
        self.chunk = dataviz_pixel_chunk(len(row), self.device)
        self.on_resize()

    def on_resize(self):
        # Keep the interaction radius independent of output resolution.
        self.rows = 32
        self.cols = max(4, round(self.rows * self.width / self.height))
        self.size = torch.tensor([self.cols, self.rows], device=self.device, dtype=torch.float32)

    @staticmethod
    def _smooth(x):
        for axis in (0, 1):
            x = (x.roll(1, axis) + 2 * x + x.roll(-1, axis)) * 0.25
        return x

    def step(self, dt):
        dr = self.dr
        self.heading.add_(dr.fam.tanh(), alpha=dt * 1.6)
        course = torch.stack((self.heading.cos(), self.heading.sin()), 1)
        # Both deposition and sensing wrap at the edges of the dish.
        cell = (self.pos * self.size).long()
        idx = (cell[:, 1] % self.rows) * self.cols + cell[:, 0] % self.cols
        mass = torch.zeros(self.rows * self.cols, device=self.device)
        live = dr.live.tanh()
        mass.index_add_(0, idx, (1 + 0.65 * live) * dr.voxel_mute())
        near = self._smooth(mass.view(self.rows, self.cols))
        far = self._smooth(self._smooth(self._smooth(near)))
        mean = len(idx) / mass.numel()
        potential = self.p["shoal_pull"] * 2 * (far + mean * 0.25).log() - (near + mean * 0.1).log()
        force = torch.stack(
            [potential.roll(-1, i) - potential.roll(1, i) for i in (1, 0)], 2
        ).reshape(-1, 2)
        for start in range(0, len(idx), self.chunk):
            s = slice(start, start + self.chunk)
            swim = course[self.f.family[s]] * (1 + 0.45 * live[s, None]) * self.p["shoal_swim"]
            target = swim * 2.5 + force[idx[s]].tanh() * 6
            self.vel[s].lerp_(target, 1 - math.exp(-5 * dt))
            self.pos[s].add_(self.vel[s] / self.size, alpha=dt).remainder_(1)

    def render(self):
        dr = self.dr
        w, h = self.width, self.height
        x, y = self.pos[:, 0] * w, self.pos[:, 1] * h
        power = dr.brightness() + 0.18 * dr.voxel_mute()
        self.remember(x, y, weight=power)
        rgb = dr.colors()
        paper = bool(self.p["shoal_ground"])
        frame = torch.zeros_like(self.accum)
        for start in range(0, len(x), self.chunk):
            s = slice(start, start + self.chunk)
            color = rgb[s] / rgb[s].amax(1, keepdim=True).clamp_min(1e-6)
            pigment = 1 - 0.85 * color if paper else color.square()
            splat(frame, x[s], y[s], pigment * power[s, None] * min(6, 4 * self.density), w, h)
        self.fade_in(frame)
        image = dr.finish(self.accum, h, w)
        return 255 - image if paper else image

    def on_param(self, name, value):
        if name == "shoal_ground":
            self.accum.zero_()
