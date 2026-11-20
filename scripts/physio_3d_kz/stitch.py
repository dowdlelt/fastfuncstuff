"""Per-cell field trace from the per-kz phase: kz cells in ascending order across the volume,
field = TE slope (intercept dropped) of each (volume, kz) phase, cells stitched in time."""
import numpy as np, json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import signal
cases = [  # file, label, S, Rz, independent breathing rate (/min) or None
    ("r0.npz", "fov208 2·3x5z3", 2, 5, 19.6), ("r2.npz", "A01D 1·4x3z1", 1, 3, 16.8),
    ("r3n.npz", "B20R1 2·2x6z3", 2, 6, None), ("r4.npz", "A02Dz 1·4x3z1", 1, 3, 18.8),
    ("r5n.npz", "E01Rb 4·2x6z", 4, 6, None), ("r6.npz", "E02Da run1 4·2x6z3", 4, 6, None),
    ("r7.npz", "E02Da run2 4·2x6z3", 4, 6, None)]
out = []
fig, axs = plt.subplots(len(cases), 2, figsize=(18, 3.2 * len(cases)))
for row, (fn, lab, Sg, Rz, ref) in zip(axs, cases):
    z = np.load(fn); c, tes, TR = z["c"], z["tes"], float(z["tr"])
    nt, nz, ne = c.shape
    k = np.arange(nz) - nz // 2
    ph = np.unwrap(np.angle(c), axis=0); ph -= ph.mean(0)
    w_e = np.abs(c) ** 2  # (nt, nz, ne) SNR weight per echo
    # weighted TE fit with intercept per (v, kz)
    W = w_e; X0 = W.sum(-1); X1 = (W * tes).sum(-1); X2 = (W * tes ** 2).sum(-1)
    Y0 = (W * ph).sum(-1); Y1 = (W * ph * tes).sum(-1)
    slope = (X0 * Y1 - X1 * Y0) / (X0 * X2 - X1 ** 2)
    field = slope / (2 * np.pi)  # Hz, (nt, nz)
    ncell = int(np.ceil(nz / Rz)); cell = (k + nz // 2) // Rz
    keep = np.abs(k) >= 2
    wk = np.abs(c).mean((0, 2))
    tr_cell = TR / ncell
    vals = np.full((nt, ncell), np.nan)
    for j in range(ncell):
        m = keep & (cell == j)
        if m.any():
            vals[:, j] = (field[:, m] * wk[m]).sum(1) / wk[m].sum()
    good = ~np.isnan(vals[0])
    best = None
    for direction in (+1, -1):
        cols = np.flatnonzero(good)[:: direction]
        series = vals[:, cols].ravel()
        times = (np.arange(nt)[:, None] * TR + np.arange(len(cols))[None, :] * tr_cell).ravel()
        x = series - signal.savgol_filter(series, min(len(series) // 4 * 2 + 1, int(60 / tr_cell) | 1), 2)
        d = np.abs(np.diff(x)).reshape(-1)
        idx = np.arange(1, len(x))
        boundary = (idx % len(cols)) == 0
        jump_ratio = d[boundary].mean() / d[~boundary].mean()
        if best is None or jump_ratio < best[0]:
            best = (jump_ratio, direction, times, x)
    jr, direction, times, x = best
    fs = 1 / tr_cell
    f, P = signal.welch(x, fs, nperseg=min(len(x), int(120 * fs)))
    band = (f > 0.08) & (f < 0.7)
    fpk = f[band][np.argmax(P[band])]
    comb = np.zeros_like(f, bool)
    for kk in range(1, int(2.5 * TR) + 2):
        comb |= np.abs(f - kk / TR) < 1.5 / 60  # +-1.5/min around k/TR: the per-volume block term
    cband = (f > 0.75) & (f < 2.0) & ~comb
    cpk = f[cband][np.argmax(P[cband])] if cband.any() else np.nan
    cratio = P[cband].max() / np.median(P[cband]) if cband.any() else np.nan
    r = dict(run=lab, cell_rate_hz=round(fs, 2), cells_per_vol=int(good.sum()), boundary_jump_ratio=round(float(jr), 2),
             direction="ascending" if direction == 1 else "descending", resp_peak_per_min=round(60 * fpk, 1),
             independent_2d_per_min=ref, resp_peak_over_median=round(float(P[band].max() / np.median(P[band])), 1),
             field_sd_hz=round(float(x.std()), 3), cardiac_band_peak_per_min=round(60 * float(cpk), 1), cardiac_peak_over_median=round(float(cratio), 1))
    print(json.dumps(r)); out.append(r)
    seg = (times > 60) & (times < 100)
    row[0].plot(times[seg], x[seg], ".-", ms=2, lw=0.6)
    for vb in np.arange(np.ceil(60 / TR), 100 / TR) * TR:
        row[0].axvline(vb, color="0.85", lw=0.5, zorder=0)
    row[0].set_title(f"{lab}: field (Hz) at each cell, 40 s; grey = volume starts"); row[0].set_xlabel("s")
    row[1].semilogy(60 * f, P); row[1].axvline(60 * fpk, color="r", ls="--")
    if ref: row[1].axvline(ref, color="g", ls=":")
    row[1].set_xlim(0, 60 * fs / 2); row[1].set_title("spectrum (per min); red = peak, green = 2D same session"); 
fig.tight_layout(); fig.savefig("stitch2.png", dpi=50)
json.dump(out, open("stitch2.json", "w"), indent=1)
