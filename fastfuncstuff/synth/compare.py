"""Two results tables of the same cases: what got better, what got worse, what cannot say.

A case near the edge of what a fit can do turns on rounding: 3e-6 mm in a header moved one
thin slab from 1.6 to 9 mm off. ``-nudge`` fits every case several times from headers moved by
a distance nobody could care about, and only a case whose fits agree counts for or against.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NUDGE_MM = 1e-3
"""How far a nudge moves the source's header: a thousandth of a millimetre."""

ERROR_COLUMN = {"warp": "epe_mean_mm"}  # the others: err_p95_mm
NOT_RECIPE = ("generator",)


@dataclass
class Verdict:
    """One case under one arm: all its fits, the plain one first."""

    row: dict
    errors: np.ndarray
    seconds: float

    def state(self, ok_mm: float) -> str:
        right = self.errors <= ok_mm  # a crash is NaN, so not right
        return "right" if right.all() else "flips" if right.any() else "wrong"

    @property
    def error(self) -> float:
        return _median(self.errors)


def read_rows(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def recipe_columns(row: dict) -> list[str]:
    """The columns that say what the case is: all of those before the arm's."""
    names = list(row)
    return [c for c in names[: names.index("arm")] if c not in NOT_RECIPE]


def _as_written(value) -> str:
    """A recipe value as the table holds it, so a sweep in memory matches one from a file."""
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def case_key(row: dict) -> tuple:
    return tuple(_as_written(row[c]) for c in recipe_columns(row))


def first_fits(rows: list[dict]) -> list[dict]:
    """The rows to rebuild cases from: one per case and arm, without its nudged fits."""
    return [r for r in rows if r.get("nudge") in (None, "", "0", 0)]


def verdicts(rows: list[dict]) -> dict[str, dict[tuple, Verdict]]:
    """Every arm's cases. Rows may come from a file (text) or straight from a sweep."""
    out: dict[str, dict[tuple, list[dict]]] = {}
    for r in rows:
        out.setdefault(str(r["arm"]), {}).setdefault(case_key(r), []).append(r)
    num = lambda v: float(v) if v not in (None, "") else float("nan")  # noqa: E731
    return {
        arm: {
            key: Verdict(
                fits[0],
                np.array([num(f.get(ERROR_COLUMN.get(f["suite"], "err_p95_mm"))) for f in fits]),
                float(np.median([num(f["seconds"]) for f in fits])),
            )
            for key, fits in cases.items()
        }
        for arm, cases in out.items()
    }


def _median(values) -> float:
    good = np.asarray(values, dtype=float)
    good = good[np.isfinite(good)]
    return float(np.median(good)) if good.size else float("nan")


def _shares(cases: list[Verdict], ok_mm: float) -> str:
    share = {
        s: 100 * np.mean([v.state(ok_mm) == s for v in cases]) for s in ("right", "flips", "wrong")
    }
    return (f"right {share['right']:5.1f}%  coin flips {share['flips']:5.1f}%  wrong {share['wrong']:5.1f}%  "
            f"median {_median([v.error for v in cases]):7.3f} mm  "
            f"{_median([v.seconds for v in cases]):6.1f} s")  # fmt: skip


def steadiness(rows: list[dict], ok_mm: float) -> str:
    """How many cases every nudged fit agrees on, an arm a line."""
    return "\n".join(
        f"{arm:>10s}  {len(cases):3d} cases  {_shares(list(cases.values()), ok_mm)}"
        for arm, cases in verdicts(rows).items()
    )


def pair_arms(old: dict, new: dict) -> list[tuple[str, str]]:
    """Arms of the same name; or the only arm of each table, whatever they are called."""
    if len(old) == len(new) == 1:
        return [(next(iter(old)), next(iter(new)))]
    return [(a, a) for a in old if a in new]


def changed_cases(old: dict, new: dict, ok_mm: float) -> list[tuple[str, Verdict, Verdict]]:
    """Cases whose state differs, steady losses first, then by how far the error moved."""
    order = {("right", "wrong"): 0, ("wrong", "right"): 1}
    found = []
    for key in old.keys() & new.keys():
        a, b = old[key], new[key]
        move = (a.state(ok_mm), b.state(ok_mm))
        if move[0] != move[1]:
            found.append((order.get(move, 2), -abs(np.nan_to_num(b.error - a.error)), key))
    kinds = ("lost", "gained", "unsteady")
    return [(kinds[k], old[key], new[key]) for k, _, key in sorted(found)]


def report(old_rows: list[dict], new_rows: list[dict], ok_mm: float, most: int = 20) -> str:
    """The comparison in words and a table; says so when single fits cannot settle it."""
    old, new = verdicts(old_rows), verdicts(new_rows)
    lines = []
    pairs = pair_arms(old, new)
    if not pairs:
        return f"no arm in common: {', '.join(old)} against {', '.join(new)}"
    for a, b in pairs:
        keys = old[a].keys() & new[b].keys()
        if not keys:
            lines.append(f"{a}: no case in common (other parents, seeds or axes)")
            continue
        change = changed_cases(old[a], new[b], ok_mm)
        count = {k: sum(c[0] == k for c in change) for k in ("gained", "lost", "unsteady")}
        lines.append(
            f"{a if a == b else f'{a} -> {b}'}: {len(keys)} cases, right = within {ok_mm:g} mm"
        )
        only = (len(old[a]) - len(keys), len(new[b]) - len(keys))
        if any(only):
            lines.append(
                f"  not compared: {only[0]} only in the old table, {only[1]} only in the new"
            )
        for name, table in (("old", old[a]), ("new", new[b])):
            lines.append(f"  {name}: {_shares([table[k] for k in keys], ok_mm)}")
        lines.append(
            f"  gained {count['gained']}, lost {count['lost']}, unsteady {count['unsteady']}"
        )
        fits = min(min(len(x.errors) for x in t.values()) for t in (old[a], new[b]))
        if change and fits < 2:
            lines.append("  One fit per case: a change may be a coin flip. Rerun with -nudge 4.")
        varying = [c for c in recipe_columns(next(iter(old[a].values())).row)
                   if len({str(v.row[c]) for v in old[a].values()}) > 1 and c not in ("parent_sha", "seed")]  # fmt: skip
        for kind, x, y in change[:most]:
            what = " ".join(f"{c}={x.row[c]}" for c in varying)
            lines.append(
                f"    {kind:8s} {x.error:8.3f} -> {y.error:8.3f} mm  seed={x.row['seed']} {what}"
            )
        if len(change) > most:
            lines.append(f"    ... and {len(change) - most} more")
    return "\n".join(lines)
