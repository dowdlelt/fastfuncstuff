"""Which files a unit's judges read: the outputs a rescore needs, so the rest can go.

Judges run in this process (numpy, nibabel, json), fits run as subprocesses, so recording
every file opened *for reading* in-process during ``Check.run`` yields the judge inputs
without a hand-kept list per check that would go stale with the next judge. Prep a check
reads in-process is caught too; that only keeps a little more than strictly needed.

Two routes: a ``sys.addaudithook`` on ``open`` (builtins, io, os), and nibabel's
``Opener``, because nibabel reads ``.nii.gz`` through indexed_gzip, whose C code opens the
file without raising an audit event.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

_sink: set[str] | None = None
_installed = False
_WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _note(path) -> None:
    if _sink is not None and isinstance(path, (str, bytes, os.PathLike)):
        try:
            _sink.add(os.path.abspath(os.fsdecode(path)))
        except (TypeError, ValueError):
            pass


def _hook(event: str, args: tuple) -> None:
    if _sink is None or event != "open":
        return
    path, mode, flags = (tuple(args) + (None, None, None))[:3]
    if isinstance(mode, str):
        if any(c in mode for c in "wax+"):
            return
    elif isinstance(flags, int) and flags & _WRITE:
        return
    _note(path)


@contextmanager
def trace_reads(under: Path) -> Generator[set[Path]]:
    """Collect the files below ``under`` opened for reading in this process; the set is
    filled when the block exits."""
    global _sink, _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
    import nibabel.openers as nio

    init = nio.Opener.__init__

    def opener_init(self, fileish, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "rb")
        if isinstance(mode, str) and not any(c in mode for c in "wax+"):
            _note(fileish)
        init(self, fileish, *args, **kwargs)

    found: set[Path] = set()
    _sink, nio.Opener.__init__ = set(), opener_init
    try:
        yield found
    finally:
        seen, _sink, nio.Opener.__init__ = _sink, None, init
        root = os.path.realpath(under) + os.sep
        real = {os.path.realpath(p) for p in seen}
        found.update(Path(p) for p in real if p.startswith(root) and os.path.isfile(p))
