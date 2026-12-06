"""Which BIDS physio recordings belong to a run, and which columns are which.

Shared by the census (does an acquisition offer recorded physio?) and the physio check
(which file is a unit's truth?), so the two never disagree. Kept apart from census.py
because a check is aged by every file it imports.
"""

from __future__ import annotations

from typing import Any

# Column names seen on OpenNeuro: ppu = Philips peripheral pulse unit (ds007328), rsp
# (ds003823), belt + EKG (ds004499).
CARDIAC_KEYS = ("cardiac", "pulse", "puls", "ppg", "ppu", "ecg", "ekg")
RESP_KEYS = ("resp", "rsp", "belt")
_PER_FILE = {"echo", "part"}  # entities of one image file, not of the recording


def physio_columns(meta: dict[str, Any]) -> list[str]:
    """A physio sidecar's ``Columns``; a bare string is one column (ds001740, ds000249)."""
    cols = meta.get("Columns") or []
    return [cols] if isinstance(cols, str) else [str(c) for c in cols]


def physio_kind(name: str) -> str | None:
    """'cardiac', 'respiratory' or None for a recorded-physio column name."""
    low = name.lower()
    if any(k in low for k in CARDIAC_KEYS):
        return "cardiac"
    if any(k in low for k in RESP_KEYS):
        return "respiratory"
    return None


def _run_key(n) -> tuple:
    return tuple(sorted((k, v) for k, v in n.entities if k not in _PER_FILE))


def physio_for(run, physio_files: list, bolds: list) -> list:
    """The physio recordings of ``run`` (a BidsName of one of its images).

    A recording named with every entity of the run is its own. Failing that, one named
    with a subset of them (ds007328 drops ``acq-``: task-rest_run-01_physio beside
    task-rest_acq-3isoEO_run-01_bold) counts when, among ``bolds`` in the same folder,
    it fits this run alone; a recording that fits two runs stays unpaired.
    """
    own = {k: v for k, v in run.entities if k not in _PER_FILE}
    exact = [p for p in physio_files if all(p.ent.get(k) == v for k, v in own.items())]
    if exact:
        return exact
    out = []
    for p in physio_files:
        if p.dir != run.dir:
            continue
        pe = {k: v for k, v in p.entities if k != "recording"}
        if not all(own.get(k) == v for k, v in pe.items()):
            continue
        fits = {
            _run_key(b)
            for b in bolds
            if b.dir == p.dir and all(b.ent.get(k) == v for k, v in pe.items())
        }
        if fits == {_run_key(run)}:
            out.append(p)
    return out
