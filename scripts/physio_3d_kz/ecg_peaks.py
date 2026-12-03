"""R-peaks and belt from ds006926 physio (5 kHz, StartTime 0 = volume 0).
The ECG carries a gradient artifact exactly periodic in TR (scanner-synced clock):
removed by averaged-artifact subtraction (running mean of TR epochs).
Usage: ecg_peaks.py physio.json TR out.npz [png]"""
import json, sys
import numpy as np, pandas as pd
from scipy import signal
from scipy.ndimage import uniform_filter1d

pj, tr, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
meta = json.loads(open(pj).read())
fs = float(meta["SamplingFrequency"])
x = pd.read_csv(pj.replace(".json", ".tsv.gz"), sep="\t", header=None).values.astype(float)
resp, ecg = x[:, 0], x[:, 1]
t0 = float(meta["StartTime"])
L = int(round(tr * fs))
n = ecg.size // L
ep = ecg[: n * L].reshape(n, L)
tmpl = uniform_filter1d(ep, 21, axis=0, mode="nearest")
clean = (ep - tmpl).ravel()
q = int(fs // 250)
sos = signal.butter(4, [5, 30], btype="band", fs=fs, output="sos")
e = signal.sosfiltfilt(sos, clean)[::q]
fe = fs / q
te = t0 + np.arange(e.size) / fe
if abs(np.percentile(e, 0.2)) > abs(np.percentile(e, 99.8)):
    e = -e
f, P = signal.welch(e, fe, nperseg=int(fe * 30))
env = uniform_filter1d(e.clip(0) ** 2, int(0.05 * fe))
fP, PP = signal.welch(env - env.mean(), fe, nperseg=int(fe * 60))
b = (fP > 0.6) & (fP < 2.0)
f0 = fP[b][PP[b].argmax()]
pk, _ = signal.find_peaks(e, distance=int(0.6 * fe / f0), prominence=0.4 * np.percentile(e, 99.5))
peaks = te[pk]
ibi = np.diff(peaks)
print(f"{pj.split('/')[-1]}: f0 {60*f0:.1f}/min, {peaks.size} peaks, HR median {60/np.median(ibi):.1f}, "
      f"ibi cv {ibi.std()/ibi.mean():.3f}, frac ibi off >20% {np.mean(abs(ibi/np.median(ibi)-1)>0.2):.3f}")
rq = int(fs // 25)
r = signal.decimate(signal.decimate(resp - resp.mean(), 10), rq // 10)
tr_ = t0 + np.arange(r.size) / (fs / rq)
np.savez(out, peaks=peaks, belt_t=tr_, belt=r, ibi_bad=np.mean(abs(ibi/np.median(ibi)-1)>0.2))
if len(sys.argv) > 4:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(14, 8))
    s = (te > 100) & (te < 110)
    ax[0].plot(te[s], e[s]); m = (peaks > 100) & (peaks < 110)
    ax[0].plot(peaks[m], e[pk][m], "rx")
    ax[1].plot(peaks[1:], 60 / ibi, ".")
    s = (tr_ > 0) & (tr_ < 120); ax[2].plot(tr_[s], r[s])
    fig.savefig(sys.argv[4], dpi=70)
