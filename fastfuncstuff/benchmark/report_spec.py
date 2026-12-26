"""What a check promotes into the benchmark report: its headline metrics and tool names.

Kept free of plotting imports, since every check imports it. The report draws everything
else (sections, captions, hosts, architectures, code versions) from the worklist itself,
so new units, datasets and machines need no change here; a metric left out of a spec still
appears, under the check's "all metrics" table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# suffix of an ffs timing side run through a warm ffs_daemon (work -warm)
WARM = "_warm"


@dataclass(frozen=True)
class Metric:
    """One headline metric. ``{tool}`` in ``key`` expands over the spec's tools; a key
    without it compares two tools already (ffs against the reference) and is drawn per
    dataset."""

    key: str
    label: str
    better: str = "lower"  # lower | higher | none
    line: float | None = None  # a pass threshold or a meaningful level, drawn dashed
    line_label: str = ""
    kind: str = "value"  # value | rate (a 0/1 per unit, drawn as the share of units)
    log: bool = False
    note: str = ""  # one sentence for the caption: what the metric measures
    headline: bool = False  # the check's parity metric in ``work -paper``, judged by ``line``


@dataclass(frozen=True)
class ReportSpec:
    summary: str  # one sentence: what is compared with what
    tools: dict[str, str]  # metric suffix -> display name, in plot order
    timing: dict[str, str]  # timing side -> display name, in plot order
    references: tuple[str, ...] = ()  # metric suffixes / timing sides that are references
    metrics: tuple[Metric, ...] = ()
    # (ffs sides, reference sides): '+' sums sides, for a chain against one reference tool
    speedup: tuple[tuple[str, str], ...] = ()
    difficulty: tuple[str, str] | None = None  # (metric key, axis label)
    # (y metric key, x metric key), both with {tool}: each tool's median of y against its
    # median of x, e.g. label overlap against how hard the warp deforms. A score that a
    # tool buys by warping harder shows as a move along x, not a win.
    tradeoff: tuple[tuple[str, str], ...] = ()
    # Entry modules of the tools under test (CLI + check): a unit is drawn hollow when a file
    # they import changed between its run's commit and the newest run's.
    code: tuple[str, ...] = ()
    # Commit from which the check's own arguments hold (e.g. a changed -cost): runs on
    # commits that do not contain it are stale too. Check modules are outside ``code``.
    since: str | None = None
    # (ffs device, commit): ``since`` for one device's runs only, for a change that moved
    # only that device's numbers (e.g. Metal routing), so other devices' runs stay.
    since_device: tuple[tuple[str, str], ...] = ()
    # (ffs timing side, commit): ``since`` for one method of a tool, e.g. "ffs_auto". Older
    # runs lose that side's times and its scores (keys with "_auto" in them) and keep the
    # rest, where a MAJOR bump would also drop the tool's other methods, which did not change.
    since_arm: tuple[tuple[str, str], ...] = ()
    # (metric key with {tool}, ffs tool, reference tool, tie): ffs against the reference on
    # a judge neither optimises (labels, tissue contrast), tallied better/tied/worse by
    # ``work -paper``; the direction is the metric's ``better``, |difference| <= tie ties.
    judged: tuple[tuple[str, str, str, float], ...] = ()
    # (reference timing side, mark): times of that side count only when recorded with the
    # mark, for a reference that used to run on one core because its own threads flag was
    # not passed. Its accuracy stays; its old times would flatter ffs.
    timing_marks: tuple[tuple[str, str], ...] = ()
    # Shown as distributions by ``work -paper``, never graded: (metric key, ffs tool,
    # reference tool). With {tool} in the key the paired difference ffs - reference is drawn;
    # a key without it already compares the two and is drawn as it is (tools left "").
    info: tuple[tuple[str, str, str], ...] = ()
    # Checks this one was split out of: their units that recorded one of this spec's timing
    # sides count here too, until a unit of this check with the same dataset and key
    # replaces them, so a split never shrinks the tested set.
    carried_from: tuple[str, ...] = ()
    # Unit keys naming the labelled brains a unit scores. Accuracy counts only units whose
    # brains never chose a setting (label_split.yaml); times count from every unit.
    judged_brains: tuple[str, ...] = ()
    extra: dict[str, str] = field(default_factory=dict)  # free notes for the section


def is_reference_metric(name: str, references: tuple[str, ...]) -> bool:
    """Whether a metric scores a reference tool alone (``<metric>_<reference>``), so it does
    not age with our code. A name with an ``ffs`` token depends on ffs even when it ends in a
    reference suffix: ``mi_ffs_minus_ref`` is ffs's cost minus the reference's, and
    ``ffs_affine`` is ffs's own result."""
    if "ffs" in name.split("_"):
        return False
    return any(name.endswith(f"_{r}") for r in references)
