"""Multi-echo ffs_physio variants vs ECG / belt on ds006926 rest runs.
Usage: me_eval.py BOLD_ECHO1_MAG PEAKS.npz OUT.jsonl [variants...]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from scipy import signal
from fastfuncstuff.io.afni import load_nifti
from fastfuncstuff.processing import physio as p

bold1, peaks_npz, out = sys.argv[1], sys.argv[2], sys.argv[3]
want = sys.argv[4:] or ["e1", "e2", "e3", "sum", "oc"]
dev = torch.device("cuda")
side = json.loads(Path(bold1.replace(".nii.gz", ".json")).read_text())
st, tr = np.array(side["SliceTiming"], float), float(side["RepetitionTime"])
paths = [bold1.replace("echo-1", f"echo-{e}") for e in (1, 2, 3)]
tes = [json.loads(Path(q.replace(".nii.gz", ".json")).read_text())["EchoTime"] for q in paths]
mags = [np.asarray(load_nifti(q).dataobj, dtype=np.float32) for q in paths]
phs = [np.asarray(load_nifti(q.replace("part-mag", "part-phase")).dataobj) for q in paths]
nt = mags[0].shape[-1]
z = np.load(peaks_npz)
peaks, bt, belt = z["peaks"], z["belt_t"], z["belt"]
# belt phase (Hilbert on band around its own rate)
f, P = signal.welch(belt, 25, nperseg=25 * 60)
bb = (f > 0.08) & (f < 0.8); f0 = f[bb][P[bb].argmax()]
sos = signal.butter(2, [0.6 * f0, 1.6 * f0], btype="band", fs=25, output="sos")
belt_ph = np.unwrap(np.angle(signal.hilbert(signal.sosfiltfilt(sos, belt))))

def mvariant(name):
    if name.startswith("e"):
        return mags[int(name[1]) - 1]
    if name == "sum":
        return sum(mags)
    if name == "oc":  # T2*-weighted (Posse): w_e = TE_e exp(-TE_e/T2*), T2* from mean log-linear
        means = np.stack([m.mean(-1) for m in mags], 0).clip(1e-3)
        TE = np.array(tes)[:, None, None, None]
        A = np.stack([np.ones_like(TE.ravel()), -TE.ravel()], 1)
        coef = np.linalg.lstsq(A, np.log(means).reshape(3, -1), rcond=None)[0]
        r2s = np.clip(coef[1], 1.0, 200.0).reshape(means.shape[1:])
        w = TE * np.exp(-TE * r2s[None])
        w = w / w.sum(0, keepdims=True)
        return sum(w[e][..., None] * mags[e] for e in range(3)).astype(np.float32)
    if name == "s0w":  # matched filter for an S0-like (TE-independent fractional) change
        means = [m.mean(-1, keepdims=True) for m in mags]
        tot = sum(means).clip(1e-3)
        return (sum(mu * m for mu, m in zip(means, mags)) / tot).astype(np.float32)
    if name == "stack":
        return np.concatenate(mags, axis=1)
    raise ValueError(name)

def stack_mask():
    ms = []
    for m in mags:
        mi = m.mean(-1)
        ms.append(mi > 0.25 * np.percentile(mi[mi > 0], 98))
    return np.concatenate(ms, axis=1)

def lock(a, b):
    return float(abs(np.mean(np.exp(1j * (a - b)))))

def resp_only(v):
    t0 = time.time()
    mag = mags[0]
    em = [m.mean(-1) for m in mags]
    if v.startswith("p") and v[1:].isdigit():
        traces = p.excitation_traces(mag, st, tr, phase=phs[int(v[1]) - 1], device=dev)
    else:
        traces = p.excitation_traces(mags, st, tr, phase=phs, echo_times=tes, device=dev)
    X, labels, diag = p.slice_regressors(traces, "magnitude", "phase")
    s = diag["series"]
    times = traces.times
    valid = (times > 10) & (times < times.max() - 10)
    pr = np.interp(times.ravel(), s["t_resp"], s["phi_resp"]).reshape(times.shape)
    br = np.interp(times.ravel(), bt, belt_ph).reshape(times.shape)
    # windowed lock (30 s), median and min
    wl = []
    for a in np.arange(10, times.max() - 40, 30):
        k = valid & (times >= a) & (times < a + 30)
        wl.append(lock(pr[k], br[k]))
    t_r, x_r = traces.series("phase", uniform=True)
    _, rf, prom = p.peak_rate(t_r, x_r, p.RESP_BAND)
    tb, rb = p.breath_rvt(bt, belt, f0)
    rvb = np.interp(s["t_resp"], tb, rb)
    vv = (s["t_resp"] > 10) & (s["t_resp"] < s["t_resp"].max() - 10)
    rvt_r = float(np.corrcoef(rvb[vv], s["rv"][vv])[0, 1])
    rvt_r = abs(rvt_r)  # field RVT sign is arbitrary
    return dict(run=Path(bold1).name.split("_echo")[0], variant=v, resp_lock=lock(pr[valid], br[valid]), rvt_r=rvt_r,
                resp_wlock_med=float(np.median(wl)), resp_wlock_min=float(np.min(wl)),
                br=float(np.median(diag["respiration_rate_hz"][1]) * 60), br_true=60 * f0,
                prominence=float(prom), secs=time.time() - t0)

res = []
for v in want:
    if v.startswith("p"):
        r = resp_only(v)
        print(json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()}), flush=True)
        res.append(r)
        continue
    t0 = time.time()
    mag = mvariant(v)
    ph = phs[1]
    if v != "stack":
        traces = p.excitation_traces(mag, st, tr, phase=ph, device=dev)
    if v == "stack":
        mag, ax = p.stack_echoes(3, lambda e: mags[e], 0)
        traces = p.excitation_traces(p.echo_views(mag, 3, ax), st, tr, phase=phs, echo_times=tes, device=dev)
        ref = p.refine_cardiac(mag, traces, st, tr, "phase", split_axis=0, device=dev, n_echoes=3, echo_axis=ax)
    else:
        ref = p.refine_cardiac(mag, traces, st, tr, "phase", split_axis=0, device=dev)
    traces.cardiac, traces.cardiac_phase = ref.trace, ref.phase
    X, labels, diag = p.slice_regressors(traces, "weighted" if ref.found else "magnitude", "phase")
    s = diag["series"]
    times = traces.times
    valid = (times > peaks[0] + 5) & (times < peaks[-1] - 5)
    truth = p.beat_phase(peaks, times.ravel()).reshape(times.shape)
    pc = np.interp(times.ravel(), s["t_card"], s["phi_card"]).reshape(times.shape)
    pr = np.interp(times.ravel(), s["t_resp"], s["phi_resp"]).reshape(times.shape)
    br = np.interp(times.ravel(), bt, belt_ph).reshape(times.shape)
    hr_true = 60 / np.median(np.diff(peaks))
    r = dict(run=Path(bold1).name.split("_echo")[0], variant=v, found=bool(ref.found),
             method=ref.method, hr=ref.heart_rate_per_min, hr_true=hr_true,
             card_lock=lock(pc[valid], truth[valid]), align=ref.alignment, null=ref.alignment_null,
             harm=ref.harmonic, harm_null=ref.harmonic_null, split=ref.split_half,
             resp_lock=lock(pr[valid], br[valid]), br=float(np.median(diag["respiration_rate_hz"][1]) * 60),
             br_true=60 * f0, secs=time.time() - t0)
    print(json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()}), flush=True)
    res.append(r)
with open(out, "a") as fh:
    for r in res:
        fh.write(json.dumps(r) + "\n")
