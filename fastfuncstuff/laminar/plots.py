"""Figures for a laminar fit: one page per ROI, the notebook's plots as functions.

Every panel is a function drawing onto an axes it is given, so a figure can be rebuilt
from any subset; :func:`plot_roi` composes the page ``ffs_laminar -plots`` writes.

Depth is drawn the way the model orders it -- superficial (pial side) first -- with the
ends named rather than numbered, so nobody has to remember which way a convention runs:
the tables say "depth 1 = deepest", the model says "k = 0 = surface", and a figure that
shows only the integer would be wrong half the time. Colour runs from superficial
(yellow) to deep (purple) in every panel that has depth.

matplotlib is imported inside the functions, on the Agg backend: a CLI must not need a
display.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from fastfuncstuff.laminar.pipeline import (
    EFFECT_WORDS,
    RoiFit,
    curve_pair,
    depth_names,
    profile_pair,
)

BEST = "#c44e52"
OTHER = "#4c72b0"
GOOD = "#55a868"
MODEL_LOCAL = "#8172b3"


def _req(a, what: str):
    """A figure input of the fit, or a plain error when the fit was made without it."""
    if a is None:
        raise ValueError(f"this RoiFit has no {what}; refit it with fit_roi to plot it")
    return a


def _plt():
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True}
    )
    return plt


def _depth_colours(k: int):
    cmap = _plt().get_cmap("viridis_r")  # superficial (index 0) bright, deep dark
    return [cmap(i / max(k - 1, 1)) for i in range(k)]


def _blocks(fit: RoiFit) -> list[slice]:
    # From the fitted rows: the two conditions' windows may differ in length.
    from fastfuncstuff.laminar.pipeline import _condition_slices

    return _condition_slices(fit.meta, fit.rows)


def _conds(fit: RoiFit, conditions) -> tuple[str, ...]:
    """One label per fitted condition: a single-event fit drawn with the two-condition
    default labels keeps only the first."""
    n = len(_blocks(fit))
    given = tuple(conditions)[:n]
    return given + tuple(f"cond {i + 1}" for i in range(len(given), n))


def _effect_title(fit: RoiFit, conditions) -> str:
    c = _conds(fit, conditions)
    if fit.effect == "drive":
        return f"P(depth driven: {c[0]})"
    return f"P(depth modulated: {c[1]} vs {c[0]})"


def _ends(ax, axis: str = "y") -> None:
    """Label the two ends of a depth axis instead of numbering it."""
    ticks, labels = [0, 1], ["superficial", "deep"]
    if axis == "y":
        ax.set_yticks(ticks, labels)
    else:
        ax.set_xticks(ticks, labels)


def panel_input(ax, fit: RoiFit) -> None:
    """What the model was given: the response(s), any padding between, and what was masked."""
    y = _req(fit.y_obs, "data")
    t = np.arange(len(y))
    for k, c in enumerate(_depth_colours(y.shape[1])):
        ax.plot(t, y[:, k], color=c, lw=1.2)
    ax.fill_between(t, np.nanmin(y) - 0.2, np.nanmax(y) + 0.2, where=~_req(fit.rows, "row mask"), color="0.85",
                    zorder=0, label="masked out of the fit")  # fmt: skip
    xlabel = "sample (concatenated)" if len(_blocks(fit)) > 1 else "sample"
    ax.set(xlabel=xlabel, ylabel="signal change (%)", title="Model input")
    ax.legend(fontsize=7, loc="upper right")


def panel_free_energy(ax, fit: RoiFit) -> None:
    """F of every model at every vascular resolution, relative to the best model at that K."""
    rel = fit.per_k_F - fit.per_k_F.max(axis=0, keepdims=True)
    im = ax.imshow(rel, aspect="auto", cmap="magma")
    ax.set_xticks(range(len(fit.k_values)), [f"K={k}" for k in fit.k_values])
    ax.set_yticks(range(len(fit.models)), fit.models, fontsize=7)
    ax.grid(False)
    ax.set_title("Free energy relative to the best model at each K")
    ax.figure.colorbar(im, ax=ax, label="dF (nats)", fraction=0.046)


def panel_model_probability(ax, fit: RoiFit) -> None:
    colours = [BEST if i == fit.best else OTHER for i in range(len(fit.models))]
    ax.bar(range(len(fit.models)), fit.p_model, color=colours)
    ax.set_xticks(range(len(fit.models)), fit.models, rotation=40, ha="right", fontsize=7)
    ax.set(ylabel="posterior probability", title="Model comparison (averaged over K)")


def panel_modulation(ax, fit: RoiFit) -> None:
    """The best model's effect per neuronal depth with 90% credible intervals, and the
    probability each depth carries it at all (marginalised over the model space): the
    modulation B for two conditions, the drive C for one."""
    names = depth_names(len(fit.B_mean))
    x = np.arange(len(names))
    ax.bar(x, fit.B_mean, yerr=1.6448536 * fit.B_sd, capsize=4, color=GOOD, alpha=0.85)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(x, [f"{n}\nP={p:.2f}" for n, p in zip(names, fit.p_depth, strict=True)])
    verb = EFFECT_WORDS[fit.effect]["verb"]
    if fit.effect == "drive":
        ylabel, what = "C (gain on the driving input)", "Drive"
    else:
        ylabel, what = "B (log change in excitability)", "Modulation"
    ax.set(ylabel=ylabel,
           title=f"{what}, '{fit.models[fit.best]}' (P = P(depth {verb}), all models)")  # fmt: skip


#: The per-depth effect panel, by its general name; ``panel_modulation`` draws either.
panel_effect = panel_modulation


def panel_fit(ax, fit: RoiFit, conditions: tuple[str, ...]) -> None:
    """Data (dotted) against the model (solid) at every depth, every condition."""
    y_obs, y_hat = _req(fit.y_obs, "data"), _req(fit.y_hat, "fit")
    cols = _depth_colours(y_obs.shape[1])
    offset = 0
    for name, sl in zip(_conds(fit, conditions), _blocks(fit), strict=True):
        x = np.arange(sl.stop - sl.start) + offset
        for k, c in enumerate(cols):
            ax.plot(x, y_obs[sl, k], ":o", color=c, ms=3, lw=1, alpha=0.8)
            ax.plot(x, y_hat[sl, k], "-", color=c, lw=1.8)
        ax.text(x.mean(), ax.get_ylim()[1] * 0.92, name, ha="center", fontsize=8)
        offset = x[-1] + 3
    r2 = fit.r2[fit.best]
    ax.set(xlabel="sample", ylabel="signal change (%)",
           title=f"Data (dotted) and fit (solid); variance explained {r2:.3f}")  # fmt: skip


def _era(fit: RoiFit, which: int) -> tuple[np.ndarray, slice]:
    blocks = _blocks(fit)
    which = which % len(blocks)
    sl = blocks[which]
    t0 = float(fit.meta.get("start", (0.0,) * len(blocks))[which])
    return t0 + np.arange(sl.stop - sl.start) * float(fit.meta["TR"]), sl


def panel_measured(ax, fit: RoiFit, conditions: tuple[str, ...]) -> None:
    """The measured BOLD of the condition the effect is read from: the second of two,
    or the only one."""
    t, sl = _era(fit, -1)
    y = _req(fit.y_obs, "data")
    for k, c in enumerate(_depth_colours(y.shape[1])):
        ax.plot(t, y[sl, k], color=c, lw=1.8)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set(xlabel="time (s)", ylabel="signal change (%)",
           title=f"Measured BOLD, {_conds(fit, conditions)[-1]}")  # fmt: skip


def panel_neuronal(ax, fit: RoiFit, conditions: tuple[str, ...]) -> None:
    """The deveined result: the model's neuronal states at each neuronal depth."""
    t, sl = _era(fit, -1)
    for i, name in enumerate(depth_names(fit.neuronal.shape[1])):
        ax.plot(t, fit.neuronal[sl, i], lw=2, label=name)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.legend(fontsize=7)
    ax.set(xlabel="time (s)", ylabel="excitatory activity (a.u.)",
           title=f"Deveined neuronal response, {_conds(fit, conditions)[-1]}")  # fmt: skip


def _pial_deep(profile: np.ndarray) -> float:
    """Pial / deep peak, the scale-free summary of the bias. Index 0 is superficial."""
    return float("nan") if abs(profile[-1]) < 1e-12 else float(profile[0] / profile[-1])


def panel_profiles(ax, fit: RoiFit, conditions: tuple[str, ...] = ("cond 1", "cond 2")) -> None:
    """Peak response by depth, measured and deveined, BOTH in percent on one axis.

    The measured profile ramps toward the pial surface. Two estimates of what each depth's
    own neurons made sit beside it. "static" is the operator applied to this profile, and
    on a nearly straight profile it starves the middle depth, an artifact of the
    least-squares inverse. "model" is the fitted model with the other depths' input zeroed,
    which also uses the time courses; it can sit below measured because the fit misses peaks.
    """
    labels = _conds(fit, conditions)
    styles = ("--", "-")[-len(labels) :]  # the condition the effect is read from is solid
    for which, (label, style) in enumerate(zip(labels, styles, strict=True)):
        meas, dev = profile_pair(fit, which)
        x = np.linspace(1, 0, len(meas))  # index 0 is superficial -> plot pial at x=1
        ax.plot(x, meas, style, color=BEST, lw=2.2, marker="o", ms=4,
                label=f"{label}: measured  ({_pial_deep(meas):.2f})")  # fmt: skip
        ax.plot(x, dev, style, color=GOOD, lw=2.2, marker="s", ms=5,
                label=f"{label}: static deveined  ({_pial_deep(dev):.2f})")  # fmt: skip
        if fit.model_local is not None:
            local = fit.model_local[which]
            ax.plot(x, local, style, color=MODEL_LOCAL, lw=2.2, marker="^", ms=5,
                    label=f"{label}: model own-depth  ({_pial_deep(local):.2f})")  # fmt: skip
    ax.axhline(0, color="0.75", lw=0.8)
    ax.set_xticks([0, 0.5, 1], ["WM", "mid", "pial"])
    ax.set(xlabel="cortical depth", ylabel="peak signal change (%)",
           title="Depth profile: measured vs own-depth (pial/deep)")  # fmt: skip
    ax.legend(fontsize=6.5, loc="best")


def panel_operator(ax, fit: RoiFit) -> None:
    """The forward mixing, rows normalised: strictly triangular -- the deepest depth is its own
    neurons, the superficial one draws much of its signal from below. A per-depth scalar
    cannot express that."""
    w = np.abs(fit.W)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
    im = ax.imshow(w, cmap="magma", aspect="auto", vmin=0, vmax=1)
    names = depth_names(w.shape[1])
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right", fontsize=7)
    _ends_rows(ax, w.shape[0])
    ax.grid(False)
    ax.set(
        xlabel="neuronal depth", ylabel="measured depth", title="Forward mixing W (row-normalised)"
    )
    ax.figure.colorbar(im, ax=ax, fraction=0.046)


def _ends_rows(ax, n: int) -> None:
    ax.set_yticks([0, n - 1], ["superficial", "deep"])


def panel_drainage(ax, fit: RoiFit) -> None:
    """How much deeper each depth sources its signal than the depth mapping alone gives --
    only a draining vein can cause it; zero at the deepest depth."""
    shift = _req(fit.drainage_shift, "drainage shift")
    k = len(shift)
    ax.plot(shift, np.linspace(0, 1, k), "o-", color=OTHER, lw=2)
    ax.axvline(0, color="0.7", lw=0.8)
    ax.invert_yaxis()
    _ends(ax)
    ax.set(
        xlabel="neuronal depths deeper than the mapping", title="Vein-attributable contamination"
    )


def panel_transit(ax, fit: RoiFit) -> None:
    """The transit delay and smearing a static operator discards: BOLD at three depths in
    response to the same neuronal drive, summed over neuronal depths."""
    ir = _req(fit.impulse, "impulse response")
    tr = float(fit.meta["TR"])
    t = np.arange(ir.shape[2]) * tr
    k = ir.shape[0]
    for idx, name in ((0, "superficial"), (k // 2, "middle"), (k - 1, "deep")):
        ax.plot(t, ir[idx].sum(axis=0), lw=2, label=name)
    ax.legend(fontsize=7)
    ax.set(xlabel="time after drive (s)", ylabel="BOLD (a.u.)", title="Transit delay and smearing")


def panel_psf(ax, fit: RoiFit) -> None:
    """The depth point-spread function at each vascular resolution: a 1-D kernel as the
    reference builds it, or the central row of a measured sampling matrix."""
    drawn = False
    for k, kern in (fit.kernels or {}).items():
        if kern is None:
            continue
        kern = np.asarray(kern)
        y = kern[kern.shape[0] // 2] if kern.ndim == 2 else kern
        ax.plot(np.linspace(0, 1, 2 * len(y) + 1)[1::2], y, "o-", lw=1.6, label=f"K={k}")
        drawn = True
    if drawn:
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "no depth PSF", ha="center", va="center", transform=ax.transAxes)
    ax.set(
        xlabel="depth (superficial to deep)", ylabel="weight", title="Depth point-spread function"
    )


def _label(f: RoiFit) -> str:
    """ROI label for a summary axis; '!' marks a fit with warnings (stalled, inconsistent)."""
    return f"{f.name} ({f.hemi})" + (" !" if f.warnings else "")


def plot_summary(
    fits: list[RoiFit], path: str | Path, conditions: tuple[str, ...] = ("cond 1", "cond 2")
) -> str:
    """Where the effect is, across ROIs: grouped bars, one group per ROI, one bar per
    neuronal depth (coloured as on every other page, superficial bright to deep dark).

    Top, the probability each depth is modulated -- or, for a single condition, driven --
    marginalised over the whole model space (prefer it to the winning model). Bottom, how
    much: the best model's B (or drive C) with its 90% credible interval, so heights are
    compared directly and an interval crossing zero is visible rather than starred. A depth
    the best model leaves out has no estimate and is marked 'out'. The winner and its
    probability sit under each ROI; ROIs whose fit stalled or contradicts nesting are
    marked '!' -- look at their pages.
    """
    plt = _plt()
    n = len(fits)
    n_d = len(fits[0].B_mean)
    names = depth_names(n_d)
    colours = _depth_colours(n_d)
    p = np.array([f.p_depth for f in fits])
    b = np.array([f.B_mean for f in fits])
    sd = np.array([f.B_sd for f in fits])
    words = EFFECT_WORDS[fits[0].effect]
    fig, (ax_p, ax_b) = plt.subplots(
        2, 1, figsize=(max(7.0, 1.6 * n * n_d / 3 + 3), 8.5), sharex=True,
        gridspec_kw={"height_ratios": [1, 1.4]},
    )  # fmt: skip
    width = 0.8 / n_d
    x = np.arange(n)
    for j, (name, colour) in enumerate(zip(names, colours, strict=True)):
        xj = x + (j - (n_d - 1) / 2) * width
        ax_p.bar(xj, p[:, j], width, color=colour, edgecolor="0.3", lw=0.5, label=name)
        fitted = sd[:, j] > 0
        ax_b.bar(xj[fitted], b[fitted, j], width, yerr=1.6448536 * sd[fitted, j], capsize=3,
                 color=colour, edgecolor="0.3", lw=0.5, error_kw={"lw": 1})  # fmt: skip
        for xi in xj[~fitted]:
            ax_b.text(xi, 0, "out", ha="center", va="bottom", fontsize=6, color="0.4")
    ax_p.axhline(0.5, color="0.6", lw=0.8, ls=":")
    ax_p.set(ylim=(0, 1.05), ylabel=f"P(depth {words['verb']})",
             title=_effect_title(fits[0], conditions) + ", all models")  # fmt: skip
    ax_p.legend(fontsize=7, ncol=n_d, loc="lower right", framealpha=0.9)
    ax_b.axhline(0, color="0.4", lw=0.8)
    if fits[0].effect == "drive":
        ylabel = "C, gain on the driving input"
    else:
        ylabel = "B, change in excitability"
    ax_b.set(ylabel=ylabel,
             title=f"How much: {words['param']} of the best model, bars = 90% interval")  # fmt: skip
    ax_b.set_xticks(
        x, [f"{_label(f)}\nbest: {f.models[f.best]}\np = {f.p_model[f.best]:.2f}" for f in fits],
        fontsize=7,
    )  # fmt: skip
    fig.suptitle(f"Laminar model, {n} ROI(s): where the effect is", y=0.995)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def plot_roi(
    fit: RoiFit, path: str | Path, conditions: tuple[str, ...] = ("cond 1", "cond 2")
) -> str:
    """One page for one ROI: input, evidence, modulation (or drive), fit, deveining.
    Returns the path."""
    plt = _plt()
    fig, axes = plt.subplots(4, 3, figsize=(16, 15))
    a = axes.ravel()
    panel_input(a[0], fit)
    panel_free_energy(a[1], fit)
    panel_model_probability(a[2], fit)
    panel_modulation(a[3], fit)
    panel_fit(a[4], fit, conditions)
    panel_profiles(a[5], fit, conditions)
    panel_measured(a[6], fit, conditions)
    panel_neuronal(a[7], fit, conditions)
    panel_operator(a[8], fit)
    panel_drainage(a[9], fit)
    panel_transit(a[10], fit)
    panel_psf(a[11], fit)
    what = (f"single event '{_conds(fit, conditions)[0]}', which depths are driven"
            if fit.effect == "drive" else "which depths are modulated")  # fmt: skip
    fig.suptitle(
        f"{fit.name} ({fit.hemi}), {what}:  best model '{fit.models[fit.best]}' "
        f"(p = {fit.p_model[fit.best]:.3f}),  K = {fit.k_values}"
        + ("   [WARNING: stalled or inconsistent fit -- see the table]" if fit.warnings else ""),
        y=0.995, fontsize=12,
    )  # fmt: skip
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def plot_curves(
    fit: RoiFit, path: str | Path, conditions: tuple[str, ...] = ("cond 1", "cond 2")
) -> str:
    """Before and after deveining, one page per ROI, at the finest K: each condition's
    curves measured and deveined, beside the peak depth profile. Returns the path.

    Dots are the data at its knots; lines are the fitted model between them, so the page
    also shows what the fit misses.
    """
    plt = _plt()
    d = _req(fit.detail, "curves (fit_roi(detail=True))")
    labels = _conds(fit, conditions)
    n_rows = len(labels)
    fig = plt.figure(figsize=(16, 4.6 + 3.9 * (n_rows - 1)))
    grid = fig.add_gridspec(n_rows, 3, width_ratios=[1, 1, 1.15])
    first = fig.add_subplot(grid[0, 0])
    colours = _depth_colours(d.k)
    for which, label in enumerate(labels):
        c = curve_pair(fit, which)
        columns = (
            ("measured", "fit", "measured"),
            ("measured_deveined", "fit_deveined", "deveined"),
        )
        for col, (dots, line, name) in enumerate(columns):
            ax = (
                first
                if (which, col) == (0, 0)
                else fig.add_subplot(grid[which, col], sharey=first, sharex=first)
            )
            for i, colour in enumerate(colours):
                ax.plot(c["t_fine"], c[line][:, i], color=colour, lw=1.6)
                ax.plot(c["t_knots"], c[dots][:, i], "o", color=colour, ms=3.5)
            ax.axhline(0, color="0.7", lw=0.8)
            ax.grid(alpha=0.3)
            ax.set(
                xlabel="time after event (s)", ylabel="signal change (%)", title=f"{label}: {name}"
            )
    first.plot([], [], color=colours[0], lw=2, label="pial")
    first.plot([], [], color=colours[-1], lw=2, label="deep")
    first.legend(fontsize=8, loc="upper right")
    panel_profiles(
        fig.add_subplot(grid[:, 2]),
        dataclasses.replace(fit, y_obs=d.y_obs, W=d.W, W_inv=d.W_inv, model_local=d.model_local),
        labels,
    )
    fig.suptitle(
        f"{fit.name} ({fit.hemi}):  best model '{fit.models[fit.best]}'"
        + (" driven" if fit.effect == "drive" else "") + f",  K = {d.k}"
        + ("   [WARNING: this fit stalled]" if d.stalled else "")
        + "\ndots = data, lines = fit; deveining corrects amplitude at each time point, "
        "transit delay stays in the curves",
        fontsize=12,
    )  # fmt: skip
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


__all__ = [
    "panel_drainage",
    "panel_effect",
    "panel_fit",
    "panel_free_energy",
    "panel_input",
    "panel_measured",
    "panel_model_probability",
    "panel_modulation",
    "panel_neuronal",
    "panel_operator",
    "panel_profiles",
    "panel_psf",
    "panel_transit",
    "plot_curves",
    "plot_roi",
    "plot_summary",
]


def plot_null(fit: RoiFit, nulls: list[RoiFit], path: str | Path) -> str:
    """One page per ROI: every statistic against its permutation distribution.

    The point of the figure is that the reader sees the null, not a p-value standing in
    for it.  A permutation distribution with a long right tail, or one whose median sits
    where the real value sits, says something no single number does.
    """
    from fastfuncstuff.laminar.pipeline import null_statistics

    plt = _plt()
    stats = null_statistics(fit, nulls)
    n = len(stats)
    cols = min(4, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.1 * rows), squeeze=False)
    for ax, (name, (real, p, draws)) in zip(axes.ravel(), stats.items(), strict=False):
        if draws:
            ax.hist(draws, bins=min(30, max(8, len(draws) // 4)), color="0.72",
                    edgecolor="0.45", linewidth=0.5)  # fmt: skip
            ax.axvline(float(np.percentile(draws, 95)), color="0.35", ls=":", lw=1.2,
                       label="null 95th")  # fmt: skip
        ax.axvline(real, color="crimson", lw=2, label="observed")
        ax.set_title(f"{name}\np_perm = {p:.3g}  (n = {len(draws)})", fontsize=9)
        ax.set_xlabel("statistic")
        ax.set_ylabel("permutations")
        ax.legend(fontsize=7, frameon=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    floor = 1 / (1 + len(nulls)) if nulls else float("nan")
    fig.suptitle(
        f"{fit.name} ({fit.hemi}): permutation null, {len(nulls)} replicate(s) "
        f"-- no p below {floor:.3g} is expressible"
        + ("   [the conditions were permuted; nothing here differs by design]"),
        y=0.995, fontsize=11,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def panel_null_profile(ax, fit: RoiFit, nulls: list[RoiFit]) -> None:
    """P(modulated) per depth with the permutation null's 5-95% band behind it."""
    names = _depth_names(len(fit.p_depth))
    x = np.arange(len(names))
    if nulls:
        draws = np.array([f.p_depth for f in nulls])  # (n_perm, N)
        lo, hi = np.percentile(draws, 5, axis=0), np.percentile(draws, 95, axis=0)
        ax.fill_between(x, lo, hi, color="0.8", label="null 5-95%")
        ax.plot(x, np.median(draws, 0), color="0.45", ls="--", lw=1, label="null median")
    ax.plot(x, fit.p_depth, "o-", color="crimson", lw=2, label="observed")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(depth modulated)")
    ax.set_title("depth probability against the null")
    ax.legend(fontsize=7, frameon=False)


def _depth_names(n):
    from fastfuncstuff.laminar.pipeline import depth_names

    return depth_names(n)
