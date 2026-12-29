"""What a hemisphere looked like while it was being made, for :mod:`~fastfuncstuff.surface.recon_movie`.

The steps hand every state of the mesh to a :class:`Reel`, which keeps a few of each step, evenly
spread, however many there turn out to be.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Takes the vertices of a mesh whose triangles are known already.
Watch = Callable[[np.ndarray], None]


@dataclass
class Take:
    """The states of one step: vertices ``(n, V, 3)``, their triangles, and when each was seen."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    times: np.ndarray


@dataclass
class _Rolling:
    faces: np.ndarray
    states: list[np.ndarray] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    seen: int = 0
    stride: int = 1
    last: tuple[np.ndarray, float] | None = None  # if it is not among the states


class Reel:
    """Collects the takes of one hemisphere; :meth:`write` them, :func:`read` them later."""

    def __init__(self, most: int = 24):
        self.most = most
        self._takes: dict[str, _Rolling] = {}

    def show(self, step: str, vertices: np.ndarray, faces: np.ndarray) -> None:
        """One more state of ``step``."""
        take = self._takes.setdefault(step, _Rolling(np.array(faces, np.int32)))
        now = np.array(vertices, np.float32), time.time()
        take.last = now
        if take.seen % take.stride == 0:
            take.states.append(now[0])
            take.times.append(now[1])
            take.last = None
            if len(take.states) > self.most:
                # Too many: every second one goes, and half as many are kept from here on.
                if len(take.states) % 2 == 0:
                    take.last = now
                take.states, take.times = take.states[::2], take.times[::2]
                take.stride *= 2
        take.seen += 1

    def watch(self, step: str, faces: np.ndarray) -> Watch:
        """:meth:`show` for a loop that moves the vertices of one mesh."""
        return lambda vertices: self.show(step, vertices, faces)

    def write(self, path: str | Path) -> None:
        out = {}
        for k, (name, take) in enumerate(self._takes.items()):
            states, times = take.states, take.times
            if take.last is not None:
                states, times = [*states, take.last[0]], [*times, take.last[1]]
            for what, value in (
                ("vertices", np.stack(states)),
                ("faces", take.faces),
                ("times", np.array(times)),
            ):
                out[f"{k:02d}/{name}/{what}"] = value
        np.savez(path, **out)


def read(path: str | Path) -> dict[str, Take]:
    """The takes in ``path`` by name, in the order they were made."""
    with np.load(path) as data:
        names = sorted({key.rsplit("/", 1)[0] for key in data.files})
        return {
            n[3:]: Take(n[3:], *(data[f"{n}/{what}"] for what in ("vertices", "faces", "times")))
            for n in names
        }


__all__ = ["Reel", "Take", "Watch", "read"]
