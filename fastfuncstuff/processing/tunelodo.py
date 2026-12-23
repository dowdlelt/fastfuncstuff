"""Leave one dataset out: does a setting chosen on some datasets hold on another?

Works on a table where every setting was fit on every pair (``ffs_tunewarp -search
spread``). The settings were laid out before anything was scored, so picking a winner from
N-1 datasets and reading it on the last uses nothing from that last one.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from .tunestore import BASELINE, Trial, TrialStore

ALL = "all"


def cohort_of(subject: str) -> str:
    """``"LPBA40/s02_to_s01"`` -> ``"LPBA40"``; a single-cohort name has none."""
    return subject.split("/", 1)[0] if "/" in subject else ""


@dataclass
class LodoRow:
    """What one held-out dataset says about the setting the others chose."""

    held_out: str
    backend: str
    config_id: int
    label: str
    # metric -> {"affine" | "default" | "chosen" | "best": mean over the held-out pairs}
    scores: dict[str, dict[str, float]]
    n_pairs: int
    n_failed: int  # held-out pairs where the chosen setting fails the regularity gate


def _complete(trials: Sequence[Trial]) -> dict[int, dict[str, Trial]]:
    """config id -> pair -> trial, for the settings that were fit on every pair."""
    table: dict[int, dict[str, Trial]] = {}
    for t in trials:
        table.setdefault(t.config_id, {})[t.subject] = t
    every = set().union(*(set(v) for v in table.values())) if table else set()
    return {c: v for c, v in table.items() if set(v) == every}


def _pair_scores(
    table: dict[int, dict[str, Trial]], panel: Sequence[str]
) -> dict[int, dict[str, float]]:
    """Mean z over ``panel`` within each pair (lower is better).

    Within a pair because brains differ far more than settings do. A fit that crashed has
    no scores and gets nan, which bars the setting wherever that pair is used to choose."""
    pairs = list(next(iter(table.values())))
    out: dict[int, dict[str, float]] = {c: {} for c in table}
    for p in pairs:
        total = dict.fromkeys(table, 0.0)
        used = 0
        for m in panel:
            v = {c: table[c][p].scores.get(m, math.nan) for c in table}
            ok = [x for x in v.values() if math.isfinite(x)]
            sd = statistics.pstdev(ok) if len(ok) > 1 else 0.0
            if sd <= 0:
                continue
            mu, used = statistics.fmean(ok), used + 1
            for c in table:
                total[c] += (v[c] - mu) / sd
        for c in table:
            out[c][p] = total[c] / used if used else math.nan
    return out


def _by_cohort_mean(values: dict[str, float], cohorts: Sequence[str]) -> float:
    """Each dataset counts once, however many pairs it brought."""
    return statistics.fmean(
        statistics.fmean([v for p, v in values.items() if cohort_of(p) == c]) for c in cohorts
    )


def choose(
    table: dict[int, dict[str, Trial]],
    z: dict[int, dict[str, float]],
    cohorts: Sequence[str],
) -> int | None:
    """The setting these datasets would pick.

    Settings within one standard error of the best are a tie, and the tie goes to the
    smoothest: overlap keeps creeping up as a warp overfits, so the raw maximum is always
    the loosest setting that got away with it."""
    use = [p for p in next(iter(table.values())) if cohort_of(p) in cohorts]
    legal = [
        c
        for c in table
        if all(table[c][p].margin > 0 and math.isfinite(z[c][p]) for p in use) and use
    ]
    if not legal:
        return None
    mean = {c: _by_cohort_mean({p: z[c][p] for p in use}, cohorts) for c in legal}
    best = min(legal, key=lambda c: mean[c])

    def tied(c: int) -> bool:
        d = [z[c][p] - z[best][p] for p in use]
        se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
        return mean[c] - mean[best] <= se

    def roughness(c: int) -> float:
        return statistics.fmean(
            math.log(max(float(table[c][p].warpqc.get("bending_energy", 0.0)), 1e-12)) for p in use
        )

    return min((c for c in legal if tied(c)), key=roughness)


def leave_one_out(store: TrialStore, backend: str, panel: Sequence[str]) -> list[LodoRow]:
    """One row per dataset held out, then ``ALL``: the setting every dataset together picks."""
    table = _complete([t for t in store.trials if t.backend == backend])
    if not table:
        return []
    base = {t.subject: t for t in store.trials if t.backend == BASELINE}
    z = _pair_scores(table, panel)
    pairs = list(next(iter(table.values())))
    cohorts = sorted({cohort_of(p) for p in pairs})
    default = next((c for c, v in table.items() if not next(iter(v.values())).config), None)

    rows = []
    for held in [*cohorts, ALL] if len(cohorts) > 1 else [ALL]:
        train = [c for c in cohorts if c != held]
        test = [p for p in pairs if held in (ALL, cohort_of(p))]
        pick = choose(table, z, train)
        if pick is None:
            continue
        # The setting this dataset would pick for itself: how much is left on the table.
        own = choose(table, z, cohorts if held == ALL else [held])

        def mean(config: int | None, metric: str, test: list[str] = test) -> float:
            got = {
                p: (table[config][p] if config is not None else base[p]).scores.get(metric)
                for p in test
                if config is not None or p in base
            }
            val = {p: v for p, v in got.items() if v is not None and math.isfinite(v)}
            return _by_cohort_mean(val, sorted({cohort_of(p) for p in val})) if val else math.nan

        first = next(iter(table[pick].values()))
        rows.append(
            LodoRow(
                held_out=held,
                backend=backend,
                config_id=pick,
                label=" ".join(f"{k}={v}" for k, v in sorted(first.config.items())) or "defaults",
                scores={
                    m: {
                        "affine": mean(None, m),
                        "default": mean(default, m) if default is not None else math.nan,
                        "chosen": mean(pick, m),
                        "best": mean(own, m) if own is not None else math.nan,
                    }
                    for m in panel
                },
                n_pairs=len(test),
                n_failed=sum(table[pick][p].margin <= 0 for p in test),
            )
        )
    return rows


def _shown(metric: str, value: float) -> str:
    """Overlaps are stored as 1 - Dice so that lower is always better; print Dice."""
    if not math.isfinite(value):
        return "-"
    return f"{1.0 - value:.3f}" if metric.startswith("dice") else f"{value:.2f}"


def format_lodo(store: TrialStore, panel: Sequence[str]) -> str:
    backends = sorted({t.backend for t in store.trials if t.backend != BASELINE})
    lines = [
        "Leave one dataset out: 'chosen' was picked without the held-out dataset;",
        "'own' is what that dataset would have picked for itself.",
    ]
    for b in backends:
        rows = leave_one_out(store, b, panel)
        if not rows:
            done = _complete([t for t in store.trials if t.backend == b])
            why = (
                f"all {len(done)} settings fit on every pair fold tissue somewhere"
                if done
                else "no setting has been fit on every pair yet"
            )
            lines.append(f"\n{b}: {why}")
            continue
        n = len(_complete([t for t in store.trials if t.backend == b]))
        lines.append(f"\n{b} ({n} settings on every pair)")
        for m in panel:
            lines.append(f"  {'Dice' if m == 'dice' else m}")
            lines.append(
                f"    {'held out':<16}{'affine':>8}{'default':>9}{'chosen':>8}{'own':>8}   setting"
            )
            for r in rows:
                s = r.scores[m]
                note = f"  ! fails on {r.n_failed}/{r.n_pairs}" if r.n_failed else ""
                lines.append(
                    f"    {r.held_out:<16}{_shown(m, s['affine']):>8}{_shown(m, s['default']):>9}"
                    f"{_shown(m, s['chosen']):>8}{_shown(m, s['best']):>8}"
                    f"   [{r.config_id}] {r.label}{note}"
                )
    return "\n".join(lines)
