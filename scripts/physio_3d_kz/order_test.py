"""Which kz-time model fits the breathing component's angle across kz?
linear: t = kz rank / N * TRvol (ascending or descending via sign); centric: t from |kz| rank."""
import numpy as np, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import signal
# run file, breathing rate (Hz) from same-session 2D or the timing-consistent branch, branch sign
cases = [("r0.npz", 19.6 / 60, "fov208 2·3x5z3"), ("r2.npz", 16.8 / 60, "A01D 1·4x3z1"),
         ("r3n.npz", 20.5 / 60, "B20R1 2·2x6z3"), ("r4.npz", 18.8 / 60, "A02Dz 1·4x3z1"),
         ("r5n.npz", 19.3 / 60, "E01Rb 4·2x6z"), ("r6.npz", 13.0 / 60, "E02Da run1 4·2x6z3"),
         ("r7.npz", 12.3 / 60, "E02Da run2 4·2x6z3")]
fig, axs = plt.subplots(2, 4, figsize=(20, 9)); axs = axs.ravel()
for ax, (fn, fr, lab) in zip(axs, cases):
    z = np.load(fn); c, TR = z["c"], float(z["tr"]); nt, nz, ne = c.shape
    k = np.arange(nz) - nz // 2
    ph = np.unwrap(np.angle(c), axis=0); ph -= ph.mean(0)
    hp = ph - signal.savgol_filter(ph, 31, 2, axis=0)
    f = np.fft.rfftfreq(nt, TR); w = np.abs(c).mean(0)[:, -1]
    P = np.abs(np.fft.rfft(hp[:, :, -1] * np.hanning(nt)[:, None], axis=0)) ** 2 @ (w / w.sum())
    b = f > 0.02; fa = f[b][np.argmax(P[b])]
    A = (hp[:, :, -1] * np.exp(-2j * np.pi * fa * np.arange(nt) * TR)[:, None]).sum(0)
    use = (np.abs(k) >= 2) & (np.abs(k) <= int(0.45 * nz))
    wt = np.abs(A[use]) ** 2
    t_lin = (k + nz / 2) / nz * TR
    order_c = np.argsort(np.abs(k) + 0.1 * (k < 0), kind="stable"); t_cen = np.empty(nz); t_cen[order_c] = np.arange(nz) / nz * TR
    res = {}
    for name, t in (("linear", t_lin), ("centric", t_cen)):
        best = None
        for s in (+1, -1):
            for scale in np.linspace(0.3, 2.0, 69):  # allow the effective sweep fraction to vary
                model = s * 2 * np.pi * fr * scale * t[use]
                r = A[use] * np.exp(-1j * model)
                cst = np.angle((wt * r / np.abs(r)).sum())
                err = (wt * (1 - np.cos(np.angle(r) - cst))).sum() / wt.sum()
                if best is None or err < best[0]:
                    best = (err, s, scale, cst)
        res[name] = best
        t_plot = t
        ax.plot(k, np.angle(np.exp(1j * (best[1] * 2 * np.pi * fr * best[2] * t_plot + best[3]))), "-", label=f"{name}: err {best[0]:.3f}, scale {best[2]:.2f}")
    ax.plot(k[use], np.angle(A[use]), "k.", ms=3, label="measured")
    ax.set_title(lab); ax.legend(fontsize=7); ax.set_ylim(-np.pi, np.pi)
    print(f"{lab:24s} alias {fa:.3f} Hz  linear err {res['linear'][0]:.3f} (scale {res['linear'][2]:.2f}, sign {res['linear'][1]:+d})"
          f"   centric err {res['centric'][0]:.3f} (scale {res['centric'][2]:.2f})")
fig.tight_layout(); fig.savefig("order_test.png", dpi=55)
