"""One agent per pixel, with a shared food supply and a trail field."""

from __future__ import annotations

import math

import numba
import torch
import torch.nn.functional as F

from fastfuncstuff.memory import dataviz_pixel_chunk

from ..drives import COLOR_SOURCES, Param, family_hues, hsv_to_rgb
from .base import Scene, blur, filled_field

S = "pixels"
HOMES = ("function", "anatomy")
FIELD_CELL = 4
STEP = 1 / 30
DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


@numba.njit(cache=True)
def _act_cpu(
    cells,
    heading,
    energy,
    homes,
    rates,
    random,
    dirs,
    family,
    stride,
    affinity,
    food,
    lure,
    flock,
    owners,
    next_owners,
    claims,
    proposals,
    deposits,
    w,
    h,
    reach,
    attraction,
    priority,
):
    """Fused proposal and commit passes over the same pre-step occupancy."""
    next_owners.fill(0)
    claims.fill(0)
    deposits.fill(0)
    count = len(cells)
    for i in range(count):
        old = cells[i]
        target = -1
        draw, jitter_x, jitter_y = random[i]
        burn, boost, recharge, pace = rates[i]
        if old < 0:
            energy[i] = min(0, energy[i] + recharge)
            if energy[i] == 0:
                x = min(w - 1, max(0, homes[i, 0] + int((jitter_x - 0.5) * 4 * reach)))
                y = min(h - 1, max(0, homes[i, 1] + int((jitter_y - 0.5) * 4 * reach)))
                if food[y // FIELD_CELL, x // FIELD_CELL] > 0.10 and draw < pace * 0.35:
                    target = y * w + x
                    heading[i] = int(jitter_x * 8)
        else:
            y, x = old // w, old % w
            energy[i] = min(1, energy[i] + boost * food[y // FIELD_CELL, x // FIELD_CELL] - burn)
            if energy[i] <= 0:
                cells[i] = -1
                energy[i] = -0.65 - 0.7 * jitter_x
            elif draw < pace:
                best = heading[i]
                score = -math.inf
                for turn in (0, -1, 1):
                    d = (heading[i] + turn) % 8
                    dx, dy = dirs[d]
                    probe = reach + 2 * (stride[i] - 1)
                    px = min(w - 1, max(0, x + probe * dx))
                    py = min(h - 1, max(0, y + probe * dy))
                    nx, ny = x + stride[i] * dx, y + stride[i] * dy
                    if 0 <= nx < w and 0 <= ny < h and owners[ny * w + nx] == 0:
                        gy, gx = py // FIELD_CELL, px // FIELD_CELL
                        scent, flow_x, flow_y = flock[family[i], gy, gx]
                        val = lure[gy, gx] + affinity[i] * (
                            attraction * scent + 0.9 * (dx * flow_x + dy * flow_y)
                        )
                        val += 0.16 * jitter_x if turn == -1 else 0.16 * jitter_y if turn else 0.15
                        if val > score:
                            best, score, target = d, val, ny * w + nx
                if target < 0 or jitter_x < 0.025:
                    best = (best + (-2 if jitter_y < 0.5 else 2)) % 8
                heading[i] = best
        proposals[i] = target
        if target >= 0 and owners[target] == 0:
            key = (i + priority) % count + 1
            claims[target] = max(claims[target], key)

    for i in range(count):
        target = proposals[i]
        if target >= 0 and claims[target] == (i + priority) % count + 1:
            if owners[target] == 0:
                if cells[i] < 0:
                    energy[i] = 0.62
                cells[i] = target
        if cells[i] >= 0:
            next_owners[cells[i]] = i + 1
            y, x = cells[i] // w, cells[i] % w
            group, gy, gx = family[i], y // FIELD_CELL, x // FIELD_CELL
            dx, dy = dirs[heading[i]]
            deposits[group, gy, gx, 0] += 1
            deposits[group, gy, gx, 1] += dx
            deposits[group, gy, gx, 2] += dy


@numba.njit(cache=True)
def _shade_cpu(owners, voxels, energy, palette, frame):
    for cell in range(len(owners)):
        agent = owners[cell] - 1
        if agent >= 0:
            voxel = voxels[agent]
            strength = 0.58 + 0.42 * energy[agent]
            for channel in range(3):
                frame[cell, channel] = int(min(1, max(0, palette[voxel, channel] * strength)) * 255)


class PixelsScene(Scene):
    name = S
    blurb = "a pixel petri dish: related voxels school as fast agents dart through"
    PARAMS = (
        Param("pixel_copies", 5, 1, 12, S, "maximum agents per voxel", scene=S),
        Param(
            "pixel_density",
            0.23,
            0.06,
            0.48,
            S,
            "fraction of pixels available to the population",
            scene=S,
        ),
        Param("pixel_life", 1.5, 0.25, 5.0, S, "how slowly agents gain and spend energy", scene=S),
        Param(
            "pixel_dormancy",
            0.75,
            0.1,
            4.0,
            S,
            "how long dead agents wait before hatching",
            scene=S,
        ),
        Param(
            "pixel_drift",
            0.82,
            0.05,
            1.0,
            S,
            "movement rate, scaled by each voxel's fast power",
            scene=S,
        ),
        Param(
            "pixel_coupling",
            1.0,
            0.0,
            2.0,
            S,
            "how strongly BOLD and connectivity feed the field",
            scene=S,
        ),
        Param(
            "pixel_trail",
            2.0,
            0.1,
            5.0,
            S,
            "how strongly agents follow their family's trails",
            scene=S,
        ),
        Param(
            "pixel_crowding", 1.35, 0.1, 3.0, S, "how strongly agents avoid crowded areas", scene=S
        ),
        Param("pixel_reach", 9, 3, 15, S, "how far ahead agents sense food and trails", scene=S),
        Param("pixel_home", 0, 0, 1, S, "layout of the food and hatch sites", HOMES, scene=S),
    )

    def __init__(self, drives, width, height, seed=0):
        super().__init__(drives, width, height, seed)
        f = self.f
        self.dirs = torch.tensor(DIRECTIONS, device=self.device)
        self.elapsed = 0.0
        self.tick = 0
        self.layout: int | None = None
        slow, _, fast = f.extras["bands"].unbind(1)
        self.reserve = 0.68 + 0.55 * slow + 0.65 * f.tsnr
        self.speed = (1.7 * fast + 0.35 * drives.innovation).clamp(0, 1)
        self.hue = family_hues(drives.n_fam).to(self.device)[f.family] + 0.22 * (slow - fast)
        self.saturation = 0.72 + 0.23 * f.family_weight
        self.value = 0.78 + 0.22 * f.mean
        # Face-neighbour correlations estimated in the shared PCA subspace.
        neighbours = f.extras["neighbours"]
        self.partner = torch.empty(f.n_voxels, dtype=torch.long, device=self.device)
        self.link = torch.empty_like(f.coherence)
        chunk = max(1, dataviz_pixel_chunk(f.n_voxels * f.k_active, self.device) // f.k_active)
        for start in range(0, f.n_voxels, chunk):
            end = min(start + chunk, f.n_voxels)
            nb = neighbours[start:end]
            ids = torch.arange(start, end, device=self.device)
            corr = (f.loadings[nb] * f.loadings[start:end, None]).sum(-1)
            strength, best = corr.masked_fill(nb == ids[:, None], -1.0).max(1)
            self.partner[start:end] = nb.gather(1, best[:, None])[:, 0]
            self.link[start:end] = strength.clamp(0.0, 1.0)
        self.on_resize()

    def on_resize(self):
        h, w = self.height, self.width
        self.gh, self.gw = math.ceil(h / FIELD_CELL), math.ceil(w / FIELD_CELL)
        self.layout = int(self.p["pixel_home"])
        if self.layout == 0:
            y, x, _, _ = self.dr.weave(w / h)
        else:
            scale = 0.44 * min(w, h)
            x = (self.f.anat[:, 0] * scale + w * 0.5) / w
            y = (-self.f.anat[:, 1] * scale + h * 0.5) / h
        home_x = (x * w).long().clamp(0, w - 1)
        home_y = (y * h).long().clamp(0, h - 1)
        self.homes = torch.stack((home_x, home_y), dim=1)
        self.sources = (home_y // FIELD_CELL) * self.gw + home_x // FIELD_CELL
        count = torch.bincount(self.sources, minlength=self.gh * self.gw).float()
        self.source_weight = blur(count.view(self.gh, self.gw), 2).clamp_min(1e-3)
        traits = (self.f.communality + self.f.coherence.clamp(0, 1) + self.reserve * 0.4) / 2
        support = filled_field(traits, self.sources, self.gh, self.gw)
        # Long- and short-scale gaps give distant foragers a reason to build
        # narrow bridges. Their usable food still follows the voxel map.
        hills = torch.zeros_like(support)
        for n, weight in ((7, 0.65), (19, 0.35)):
            hill = F.interpolate(
                self.rand(1, 1, n, 2 * n),
                size=(self.gh, self.gw),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            hills += hill * weight
        self.terrain = 0.07 + (hills.square() * 1.35) * (0.45 + support.clamp(0, 1))
        self.food = self.terrain.clone()
        shape = (self.dr.n_fam, self.gh, self.gw, 3)
        self.flock = torch.zeros(shape, device=self.device)
        self.deposits = torch.zeros_like(self.flock)
        tile_x = (w - FIELD_CELL * torch.arange(self.gw, device=self.device)).clamp_max(FIELD_CELL)
        tile_y = (h - FIELD_CELL * torch.arange(self.gh, device=self.device)).clamp_max(FIELD_CELL)
        self.tile_area = tile_y[:, None] * tile_x[None, :]
        self.crowd = torch.zeros_like(self.food)
        self._alloc_agents()

    def _alloc_agents(self) -> None:
        h, w = self.height, self.width
        n = self.f.n_voxels
        self.population = self.p["pixel_copies"], self.p["pixel_density"]
        copies, density = self.population
        requested = min(n * int(copies), int(h * w * density))
        count = dataviz_pixel_chunk(max(1, requested), self.device)
        self.ids = torch.arange(count, device=self.device)
        # Spread the budget across the full map when the screen has fewer
        # available slots than the volume has voxels.
        order = torch.randperm(n, generator=self.gen).to(self.device)
        ordinal = self.ids % n
        self.vox = order[ordinal]
        self.spark = (ordinal + self.ids // n) % 2 == 1
        self.birthplaces = self.homes[self.vox]
        self.agent_reserve = self.reserve[self.vox]
        self.species = self.f.family[self.vox]
        speed = (self.speed[self.vox] + 0.15 * self.spark).clamp_max(1)
        self.stride = 1 + (speed >= 0.61).long()
        self.pace = 0.48 + 0.52 * speed
        self.affinity = (0.6 + self.f.family_weight[self.vox]) * (1 - 0.62 * speed)
        self.cells = torch.full_like(self.ids, -1)
        self.heading = (self.rand(count) * 8).long()
        self.energy = -self.rand(count) * 0.25
        self.owners = torch.zeros(h * w + 1, dtype=torch.int32, device=self.device)
        self.next_owners = torch.zeros_like(self.owners)
        self.claims = torch.zeros_like(self.owners)
        self.proposals = torch.empty_like(self.cells)

    def on_param(self, name, value):
        if name == "pixel_home" and int(value) != self.layout:
            self.on_resize()
        elif name in ("pixel_copies", "pixel_density") and self.population != (
            self.p["pixel_copies"],
            self.p["pixel_density"],
        ):
            self._alloc_agents()

    def _advance_cpu(self, rates, random, lure, reach, attraction, priority) -> None:
        _act_cpu(
            self.cells.numpy(),
            self.heading.numpy(),
            self.energy.numpy(),
            self.birthplaces.numpy(),
            rates.numpy(),
            random.numpy(),
            self.dirs.numpy(),
            self.species.numpy(),
            self.stride.numpy(),
            self.affinity.numpy(),
            self.food.numpy(),
            lure.numpy(),
            self.flock.numpy(),
            self.owners.numpy(),
            self.next_owners.numpy(),
            self.claims.numpy(),
            self.proposals.numpy(),
            self.deposits.numpy(),
            self.width,
            self.height,
            reach,
            attraction,
            priority,
        )

    def _advance_tensor(self, rates, random, lure, reach, attraction, priority) -> None:
        w, h = self.width, self.height
        burn, boost, recharge, pace = rates.unbind(1)
        draw, jitter_x, jitter_y = random.unbind(1)
        old = self.cells
        was_alive = old >= 0
        y, x = old.clamp_min(0) // w, old.clamp_min(0) % w
        energy = (
            self.energy + boost * self.food[y // FIELD_CELL, x // FIELD_CELL] - burn
        ).clamp_max(1)
        awake = was_alive & (energy > 0)
        sleeping = (self.energy + recharge).clamp_max(0)
        self.energy = torch.where(
            was_alive, torch.where(awake, energy, -0.65 - 0.7 * jitter_x), sleeping
        )

        best = self.heading
        target = torch.full_like(old, w * h)
        score = torch.full_like(energy, -math.inf)
        probe = reach + 2 * (self.stride - 1)
        for turn, jitter in ((0, 0.15), (-1, 0.16 * jitter_x), (1, 0.16 * jitter_y)):
            direction = (self.heading + turn) % 8
            dx, dy = self.dirs[direction].unbind(1)
            px = (x + probe * dx).clamp(0, w - 1)
            py = (y + probe * dy).clamp(0, h - 1)
            nx, ny = x + self.stride * dx, y + self.stride * dy
            cell = ny.clamp(0, h - 1) * w + nx.clamp(0, w - 1)
            valid = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h) & (self.owners[cell] == 0)
            gy, gx = py // FIELD_CELL, px // FIELD_CELL
            scent, flow_x, flow_y = self.flock[self.species, gy, gx].unbind(1)
            value = (
                lure[gy, gx]
                + self.affinity * (attraction * scent + 0.9 * (dx * flow_x + dy * flow_y))
                + jitter
            )
            take = valid & (value > score)
            score = torch.where(take, value, score)
            target = torch.where(take, cell, target)
            best = torch.where(take, direction, best)
        moving = awake & (draw < pace)
        turn = (target == w * h) | (jitter_x < 0.025)
        heading = (best + torch.where(jitter_y < 0.5, -2, 2)) % 8
        self.heading = torch.where(moving, torch.where(turn, heading, best), self.heading)

        born_x = (self.birthplaces[:, 0] + ((jitter_x - 0.5) * (4 * reach)).long()).clamp(0, w - 1)
        born_y = (self.birthplaces[:, 1] + ((jitter_y - 0.5) * (4 * reach)).long()).clamp(0, h - 1)
        fertile = self.food[born_y // FIELD_CELL, born_x // FIELD_CELL] > 0.10
        hatching = ~was_alive & (sleeping == 0) & fertile & (draw < pace * 0.35)
        self.heading = torch.where(hatching, (jitter_x * 8).long(), self.heading)
        target = torch.where(hatching, born_y * w + born_x, torch.where(moving, target, w * h))

        key = ((self.ids + priority) % self.ids.numel() + 1).int()
        eligible = (target < w * h) & (self.owners[target] == 0)
        self.claims.zero_()
        self.claims.scatter_reduce_(0, target, torch.where(eligible, key, 0), reduce="amax")
        won = eligible & (self.claims[target] == key)
        self.energy = torch.where(won & hatching, 0.62, self.energy)
        self.cells = torch.where(won, target, torch.where(awake, old, -1))
        self.next_owners.zero_()
        self.next_owners.scatter_(
            0,
            torch.where(self.cells >= 0, self.cells, w * h),
            torch.where(self.cells >= 0, self.ids.int() + 1, 0),
        )
        y, x = self.cells.clamp_min(0) // w, self.cells.clamp_min(0) % w
        tile = (self.species * self.gh + y // FIELD_CELL) * self.gw + x // FIELD_CELL
        alive = (self.cells >= 0).float()[:, None]
        vectors = torch.cat((alive, self.dirs[self.heading] * alive), dim=1)
        self.deposits.zero_().view(-1, 3).index_add_(0, tile, vectors)

    def step(self, dt: float) -> None:
        self.elapsed += dt
        if self.elapsed < STEP:
            return
        p, dr = self.p, self.dr
        live = dr.live.clamp(-3, 3)
        activity = (live.abs() / 2).clamp_max(1)
        edge = (live * live[self.partner]).clamp(0, 2) * self.link
        source = (0.25 + 0.65 * activity + 0.25 * edge) * dr.voxel_mute()
        field = torch.zeros_like(self.food.flatten()).index_add_(0, self.sources, source)
        drive = blur(field.view_as(self.food), 2) / self.source_weight
        capacity = (self.terrain * (0.77 + p["pixel_coupling"] * drive)).clamp_max(1)
        reach = int(p["pixel_reach"])
        # Activity and rapid changes favour distinct copies of each voxel.
        trend = ((dr.live - dr.shadow).abs() * 2).clamp_max(1)
        wake = torch.where(self.spark, trend[self.vox], activity[self.vox])
        reserve = self.agent_reserve * p["pixel_life"]
        rates = torch.stack(
            (
                STEP * (0.79 - 0.29 * wake) / reserve,
                STEP * 2.25 / reserve,
                STEP * (0.25 + 1.5 * wake + 0.35 * edge[self.vox]) / p["pixel_dormancy"],
                p["pixel_drift"] * self.pace * (0.80 + 0.20 * wake),
            ),
            dim=1,
        )
        advance = self._advance_cpu if self.device.type == "cpu" else self._advance_tensor
        while self.elapsed >= STEP:
            self.elapsed -= STEP
            self.tick += 1
            lure = 0.95 * self.food - p["pixel_crowding"] * self.crowd
            random = self.rand(self.ids.numel(), 3)
            priority = (self.tick * 131) % self.ids.numel()
            advance(rates, random, lure, reach, p["pixel_trail"], priority)
            self.owners, self.next_owners = self.next_owners, self.owners
            deposit = self.deposits / self.tile_area[None, :, :, None]
            self.crowd = deposit[..., 0].sum(0)
            self.food = (self.food + 0.052 * (capacity - self.food) - 0.05 * self.crowd).clamp(0, 1)
            scent = self.flock[..., 0]
            scent.copy_(scent.lerp(blur(scent), 0.15) * 0.92 + 0.35 * deposit[..., 0])
            self.flock[..., 1:].lerp_(deposit[..., 1:], 0.45)

    def render(self) -> torch.Tensor:
        h, w = self.height, self.width
        source = COLOR_SOURCES[int(self.p["color"])]
        if source == "family":
            phase = self.dr.fam_phase[self.f.family].sin()
            hue = self.hue + 0.14 * phase + 0.09 * self.dr.live.clamp(-2, 2)
            palette = hsv_to_rgb(hue, self.saturation, self.value)
        else:
            palette = self.dr.colors() if source in ("phase", "sign") else self.dr.base_colors()
        palette = palette * self.dr.voxel_mute()[:, None]
        if self.device.type == "cpu":
            frame = torch.zeros((h * w, 3), dtype=torch.uint8, device=self.device)
            _shade_cpu(
                self.owners[:-1].numpy(),
                self.vox.numpy(),
                self.energy.numpy(),
                palette.numpy(),
                frame.numpy(),
            )
            return frame.view(h, w, 3)
        agent = self.owners[:-1].long() - 1
        slot = agent.clamp_min(0)
        strength = 0.58 + 0.42 * self.energy[slot].clamp(0, 1)
        rgb = (palette[self.vox[slot]] * strength[:, None]).clamp(0, 1) * 255
        return torch.where(agent[:, None] >= 0, rgb, 0).to(torch.uint8).view(h, w, 3)

    def pick(self, x: float, y: float, radius: float = 6.0) -> int | None:
        r = math.ceil(radius)
        x0, x1 = max(0, math.floor(x) - r), min(self.width, math.floor(x) + r + 1)
        y0, y1 = max(0, math.floor(y) - r), min(self.height, math.floor(y) + r + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        patch = self.owners[:-1].view(self.height, self.width)[y0:y1, x0:x1]
        dx = torch.arange(x0, x1, dtype=torch.float32, device=self.device) - x
        dy = torch.arange(y0, y1, dtype=torch.float32, device=self.device) - y
        distance = dx.square()[None, :] + dy.square()[:, None]
        distance.masked_fill_((patch == 0) | (distance > radius**2), math.inf)
        winner = int(distance.argmin())
        if not math.isfinite(float(distance.flatten()[winner])):
            return None
        return int(self.vox[int(patch.flatten()[winner]) - 1])

    def locate(self, v: int) -> tuple[float, float] | None:
        hits = torch.nonzero((self.vox == v) & (self.cells >= 0))
        if hits.numel() == 0:
            return None
        y, x = divmod(int(self.cells[int(hits[0, 0])]), self.width)
        return float(x), float(y)
