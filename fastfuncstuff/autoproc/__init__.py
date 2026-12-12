"""ffs_autoproc: scan a BIDS tree and emit a readable, resumable ffs pipeline
script (the ffs analogue of afni_proc.py). See ``cli/autoproc.py`` for the CLI.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastfuncstuff._lazy import lazy_getattr

_LAZY: dict[str, str] = {
    "Subject": ".bids",
    "scan_subject": ".bids",
    "Options": ".plan",
    "Plan": ".plan",
    "build_plan": ".plan",
}

if TYPE_CHECKING:
    from fastfuncstuff.autoproc.bids import Subject, scan_subject
    from fastfuncstuff.autoproc.plan import Options, Plan, build_plan

__all__ = list(_LAZY)


def __getattr__(name: str):
    return lazy_getattr(__name__, globals(), _LAZY, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
