"""Lightweight I/O progress suppression state (torch-free).

Kept separate from :mod:`fastfuncstuff.utils` so CLI helpers such as
:func:`fastfuncstuff.cli_utils.spinner` can suppress low-level I/O notices
without importing PyTorch at module import time.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Generator

_io_progress_lock = threading.Lock()
_io_progress_depth = 0


def io_progress_suppressed() -> bool:
    """True while a caller-level progress display owns the terminal."""
    return _io_progress_depth > 0


@contextlib.contextmanager
def suppress_io_progress() -> Generator[None]:
    """Silence low-level write/read progress messages inside the block."""
    global _io_progress_depth
    with _io_progress_lock:
        _io_progress_depth += 1
    try:
        yield
    finally:
        with _io_progress_lock:
            _io_progress_depth -= 1
