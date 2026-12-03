"""Figures: what the 3D physio traces do for the data."""

import json

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from fastfuncstuff.termvis import to_ras  # noqa: E402

S = "/tmp/claude-1000/-home-logan-Dropbox-Resources-code-fastfuncstuff/b8cc6fdc-46d2-4c19-a7ae-bf2b2093a20b/scratchpad/p3d"
NAMES = ["fov208\n1.71 s", "A02Db\n1.54 s", "A01D\n1.70 s", "B20R1\n1.72 s", "A02Dz\n1.10 s",
         "E01Rb\n2.65 s", "E02Da r1\n3.5 s task", "E02Da r2\n3.5 s task"]  # fmt: skip
COL = {"cardiac": "#2a78d6", "respiration": "#eb6834", "rvt": "#1baf7a"}
NULL = "#a3a29c"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e7e6e1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})  # fmt: skip
V = [json.load(open(f"{S}/var/r{i}_variance.json")) for i in range(8)]
FOUND = [json.load(open(f"{S}/cli/r{i}.json"))["cardiac_3d"]["found"] for i in range(8)]


def fig_summary():
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=False)
    x = np.arange(8)
    for ax, g in zip(axes[:3], ("cardiac", "respiration", "rvt"), strict=True):
        real = [100 * v["real"][g]["frac_p001"] for v in V]
        null = [100 * v["null"][g]["frac_p001"] for v in V]
        ax.bar(x - 0.2, real, 0.38, color=COL[g], label=f"{g} (this run)")
        ax.bar(x + 0.2, null, 0.38, color=NULL, label="null (another run's)")
        for k in range(8):
            if g == "cardiac" and not FOUND[k]:
                ax.text(k, 1, "not\nfound", ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_title(f"{g}: % of brain voxels, p < 0.001", loc="left")
        ax.set_xticks(x, NAMES, fontsize=7)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax = axes[3]
    med = [v["real"]["tsnr_gain_median_pct"] for v in V]
    p90 = [v["real"]["tsnr_gain_p90_pct"] for v in V]
    ax.bar(x - 0.2, med, 0.38, color="#6250d6", label="median voxel")
    ax.bar(x + 0.2, p90, 0.38, color="#b3a9f0", label="90th percentile voxel")
    ax.set_title("tSNR gain from adding physio (%)", loc="left")
    ax.set_xticks(x, NAMES, fontsize=7)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.suptitle("3D EPI physio from phase: unique variance beyond drift + motion (+ task), vs a wrong-timing null",
                 x=0.01, ha="left", color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(f"{S}/var/fig1_summary.png", dpi=110)


def ramp(hexcol):
    return LinearSegmentedColormap.from_list("r", ["#000000", hexcol, "#ffffff"])


def fig_mips():
    from scipy import stats

    ncols = {"cardiac": 4, "respiration": 4, "rvt": 5}
    fig, axes = plt.subplots(8, 3, figsize=(12, 19), gridspec_kw={"hspace": 0.08, "wspace": 0.03})
    for i in range(8):
        s_ = json.load(open(f"{S}/cli/r{i}.json"))
        nt, tr = s_["n_volumes"], s_["tr"]
        p_full = (2 + int(nt * tr / 150)) + 12 + (5 if i >= 6 else 0) + 13
        dof = nt - p_full
        for j, g in enumerate(("cardiac", "respiration", "rvt")):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            im = nib.load(f"{S}/var/r{i}_pr2_{g}.nii.gz")
            d, _ = to_ras(im.get_fdata(), im.affine)
            if not np.any(d > 0):
                ax.text(0.5, 0.5, "cardiac not found:\nnot in the nuisance", ha="center", va="center",
                        transform=ax.transAxes, color=INK2, fontsize=8)  # fmt: skip
                continue
            k = ncols[g]
            fc = stats.f.isf(1e-3, k, dof)
            vmin = k * fc / (k * fc + dof)  # partial R2 at p = 0.001
            sig = d[d > vmin]
            vmax = np.percentile(sig, 99) if sig.size > 50 else vmin * 2
            sag, axi = d.max(0).T[::-1], d.max(2).T[::-1]
            h = max(sag.shape[0], axi.shape[0])
            pad = lambda a: np.pad(a, ((0, h - a.shape[0]), (0, 4)))  # noqa: E731
            ax.imshow(np.concatenate([pad(sag), pad(axi)], 1), cmap=ramp(COL[g]), vmin=vmin,
                      vmax=vmax, interpolation="nearest")  # fmt: skip
            ax.set_facecolor("black")
            if i == 0:
                ax.set_title(g, color=INK, fontsize=11)
        axes[i, 0].set_ylabel(NAMES[i], rotation=0, ha="right", va="center", fontsize=9, color=INK)
    fig.suptitle("Partial R² max-intensity projections (sagittal | axial). Each panel starts at its own p = 0.001 "
                 "threshold, so dark = not significant", x=0.01, ha="left", color=INK, fontsize=10)  # fmt: skip
    fig.subplots_adjust(left=0.12, right=0.99, top=0.965, bottom=0.01)
    fig.savefig(f"{S}/var/fig2_mips.png", dpi=90)


def fig_task():
    T = json.load(open(f"{S}/var/task_effect.json"))
    names = ["bodies>others", "faces>others", "objects>others", "scenes>others", "intact>scram"]
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[0, :2])
    x = np.arange(len(names))
    for k, (run, off) in enumerate(((1, -0.3), (2, 0.1))):
        b = [T[n]["base"][f"n_t4_run{run}"] for n in names]
        p = [T[n]["physio"][f"n_t4_run{run}"] for n in names]
        ax.bar(x + off, b, 0.18, color=NULL, label="base" if k == 0 else None)
        ax.bar(x + off + 0.18, p, 0.18, color=COL["respiration"], label="+ physio" if k == 0 else None)
        for xi, (bb, pp) in enumerate(zip(b, p, strict=True)):
            ax.text(xi + off + 0.09, max(bb, pp) + 40, f"r{run}\n{100 * (pp / bb - 1):+.0f}%",
                    ha="center", fontsize=7, color=INK2)  # fmt: skip
    ax.set_xticks(x, names, fontsize=8)
    ax.set_title("E02Da: voxels with |t| > 4 per contrast, run 1 and run 2", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax = fig.add_subplot(gs[0, 2:])
    rb = [T[n]["base"]["run_r"] for n in names]
    rp = [T[n]["physio"]["run_r"] for n in names]
    ax.bar(x - 0.2, rb, 0.38, color=NULL, label="base")
    ax.bar(x + 0.2, rp, 0.38, color=COL["respiration"], label="+ physio")
    ax.set_xticks(x, names, fontsize=8)
    ax.set_title("Run 1 vs run 2 agreement of each t-map (voxel correlation)", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    mean, _ = to_ras(nib.load(f"{S}/var/r6_mean.nii.gz").get_fdata(), nib.load(f"{S}/var/r6_mean.nii.gz").affine)
    ref, _ = to_ras(nib.load(f"{S}/var/r6_t_intact_gt_scram_physio.nii.gz").get_fdata(),
                    nib.load(f"{S}/var/r6_t_intact_gt_scram_physio.nii.gz").affine)  # fmt: skip
    counts = (np.abs(ref) > 4).sum((0, 1))
    zbest = [int(z) for z in np.argsort(counts)[::-1][:12]]
    zpick = [zbest[0], next(z for z in zbest if abs(z - zbest[0]) > 6)]
    for j, (k, title) in enumerate((("base", "intact > scrambled, run 1, base"),
                                     ("physio", "intact > scrambled, run 1, + physio"))):  # fmt: skip
        im = nib.load(f"{S}/var/r6_t_intact_gt_scram_{k}.nii.gz")
        t, _ = to_ras(im.get_fdata(), im.affine)
        for q, zz in enumerate(sorted(zpick)):
            ax = fig.add_subplot(gs[1, 2 * j + q])
            ax.imshow(mean[:, :, zz].T[::-1], cmap="gray", interpolation="nearest")
            m = np.ma.masked_where(np.abs(t[:, :, zz]) < 4, t[:, :, zz])
            ax.imshow(m.T[::-1], cmap="RdBu_r", vmin=-8, vmax=8, interpolation="nearest")
            ax.axis("off")
            n4 = int((np.abs(t[:, :, zz]) > 4).sum())
            ax.set_title(f"{title}\naxial {zz}: {n4} voxels |t| > 4", fontsize=8, color=INK)
    beta = T["beta_norm_ratio_physio_over_base_active"]
    fig.suptitle(f"Task results with vs without the 3D physio regressors (task betas change by "
                 f"{100 * (beta[0] - 1):+.1f}% / {100 * (beta[1] - 1):+.1f}%: physio removes noise, not task)",
                 x=0.01, ha="left", color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(f"{S}/var/fig3_task.png", dpi=100)


def fig_traces():
    fig, axes = plt.subplots(2, 1, figsize=(16, 6))
    for ax, (i, lab) in zip(axes, ((0, "fov208 (TR 1.71 s, 16 cells = 9.4 Hz)"),
                                  (6, "E02Da run 1 (TR 3.5 s, 19 cells = 5.4 Hz)")), strict=True):  # fmt: skip
        d = np.loadtxt(f"{S}/cli/r{i}.traces.tsv", skiprows=1)
        tr = json.load(open(f"{S}/cli/r{i}.json"))["tr"]
        from scipy.ndimage import uniform_filter1d

        fs = 1 / np.median(np.diff(d[:, 0]))
        hp = lambda x: x - uniform_filter1d(x, int(60 * fs), mode="nearest")  # noqa: E731  display only
        a, c = hp(d[:, 1]), hp(d[:, 2])
        sel = (d[:, 0] > 60) & (d[:, 0] < 120)
        off = 4 * a[sel].std()
        ax.plot(d[sel, 0], a[sel], color=COL["respiration"], lw=1.2)
        ax.plot(d[sel, 0], c[sel] * 3 - off, color=COL["cardiac"], lw=0.8)
        ax.text(120.6, a[sel][-1], "field change (Hz)", color=INK2, fontsize=8, va="center")
        clab = "minus breathing (x3):\nheartbeat (found)" if i == 0 else "minus breathing (x3):\ncardiac untestable here"
        ax.text(120.6, (c[sel] * 3 - off)[-1], clab, color=INK2, fontsize=8, va="center")
        ax.set_xlim(59, 128)
        for v in np.arange(np.ceil(60 / tr), 120 / tr) * tr:
            ax.axvline(v, color=GRID, lw=0.5, zorder=0)
        ax.set_title(lab + " -- grey lines = volume starts", loc="left", fontsize=10)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[-1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(f"{S}/var/fig0_traces.png", dpi=100)


fig_traces()
fig_summary()
fig_mips()
fig_task()
print("done")
