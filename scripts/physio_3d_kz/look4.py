import numpy as np, sys, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import signal
z = np.load(sys.argv[1]); c, tes, TR, name = z["c"], z["tes"], float(z["tr"]), str(z["name"])
nt, nz, ne = c.shape
k = np.arange(nz) - nz // 2
ph = np.unwrap(np.angle(c), axis=0); ph -= ph.mean(0)
win = min(31, (nt // 4) * 2 + 1)
hp = ph - signal.savgol_filter(ph, win, 2, axis=0)
f = np.fft.rfftfreq(nt, TR)
P = np.abs(np.fft.rfft(hp * np.hanning(nt)[:, None, None], axis=0)) ** 2
w = np.abs(c).mean(0); el = ne - 1
pk = P[:, :, el] @ (w[:, el] / w[:, el].sum())
band = f > 0.02
fa = f[band][np.argmax(pk[band])]
A = (hp * np.exp(-2j * np.pi * fa * np.arange(nt) * TR)[:, None, None]).sum(0)
inner = (np.abs(k) <= int(0.4 * nz)) & (np.abs(k) >= 2)
# straight-line test: complex A(kz) = a + b kz over inner kz, fraction unexplained
X = np.stack([np.ones(inner.sum()), k[inner]], 1).astype(complex)
res = A[inner, el] - X @ np.linalg.lstsq(X, A[inner, el], rcond=None)[0]
nonlin = float((np.abs(res) ** 2).sum() / (np.abs(A[inner, el] - A[inner, el].mean()) ** 2).sum())
ang = np.unwrap(np.angle(A[inner, el]))
span = float(ang[-1] - ang[0])
agree = float(np.abs(np.mean(np.exp(1j * np.angle(A[inner, el - 1] * A[inner, el].conj())))))
peak_ratio = float(pk[band].max() / np.median(pk[band]))
summ = dict(name=name, tr=TR, nt=nt, nz=nz, alias_hz=round(float(fa), 4),
            cands_per_min=[round(60 * x, 1) for x in (fa, 1 / TR - fa, 1 / TR + fa, 2 / TR - fa) if x < 0.7],
            peak_over_median=round(peak_ratio, 1), kz_phase_span_rad=round(span, 2),
            nonlinearity=round(nonlin, 3), echo_agreement=round(agree, 3),
            amp_ratio_vs_te=[round(float(np.median(np.abs(A[inner, e]) / np.abs(A[inner, el]))), 2) for e in range(ne)],
            te_ratio=[round(float(t / tes[el]), 2) for t in tes])
print(json.dumps(summ))
fig, ax = plt.subplots(2, 3, figsize=(18, 9)); fig.suptitle(name)
ax[0, 0].semilogy(f, pk); ax[0, 0].axvline(fa, color="r"); ax[0, 0].set_title(f"kz-weighted spectrum, echo {ne}")
for e in range(ne):
    ax[0, 1].plot(k, np.abs(A[:, e]), label=f"e{e+1}")
    ax[0, 2].plot(k, np.angle(A[:, e] * np.exp(-1j * np.angle(A[nz // 2 + 2, el]))), ".", ms=3, label=f"e{e+1}")
ax[0, 1].legend(); ax[0, 1].set_title("|A(kz)| at alias freq"); ax[0, 2].legend(); ax[0, 2].set_title("angle A(kz)")
sc = ax[1, 0].scatter(A[:, el].real, A[:, el].imag, c=k, cmap="coolwarm", s=10); plt.colorbar(sc, ax=ax[1, 0]); ax[1, 0].set_title("A(kz) last echo")
im = ax[1, 1].imshow(hp[:, :, el].T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-np.percentile(np.abs(hp[:, :, el]), 99), vmax=np.percentile(np.abs(hp[:, :, el]), 99), extent=[0, nt, k[0], k[-1]])
ax[1, 1].set_title("HP kz phase, last echo (vol x kz)")
for e in range(ne):
    ax[1, 2].plot(k, np.angle(A[:, e] * A[:, el].conj()), ".", ms=3, label=f"e{e+1} vs e{ne}")
ax[1, 2].legend(); ax[1, 2].set_title("angle diff between echoes")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=55)
with open("summary.jsonl", "a") as fh:
    fh.write(json.dumps(summ) + "\n")
