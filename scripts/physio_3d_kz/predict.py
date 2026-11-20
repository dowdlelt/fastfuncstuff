"""Phase-only displacement prediction vs locomoco flow (E02Da run1)."""
import numpy as np, nibabel as nib, torch, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
D = "/mnt/belegost/Data/dicom_data/OHBMPILOT/20260609_OHBMPilot04_ses-01"
P = np.load("run1_cells.npy", mmap_mode="r")          # (nt, ne, ncell, nx, ny)
tes = np.array([7.61, 21.71, 35.81]) / 1e3; TR = 3.5
nt, ne, ncell, nx, ny = P.shape
dev = torch.device("cuda")
# Gaussian smoothing of complex maps on GPU (separable conv)
sig = 3.0; r = int(3 * sig); g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=dev) / sig) ** 2); g /= g.sum()
def smooth(z):  # z (..., nx, ny) complex
    sh = z.shape; z = z.reshape(-1, 1, nx, ny)
    out = []
    for part in (z.real, z.imag):
        p = torch.nn.functional.conv2d(part, g.view(1, 1, -1, 1), padding=(r, 0))
        p = torch.nn.functional.conv2d(p, g.view(1, 1, 1, -1), padding=(0, r))
        out.append(p)
    return torch.complex(out[0], out[1]).reshape(sh)
b = np.zeros((nt, ncell, nx, ny), np.float32); wsum = np.zeros((nx, ny), np.float64)
T = torch.tensor(tes, device=dev, dtype=torch.float32)
for v in range(nt):
    z = smooth(torch.from_numpy(np.array(P[v])).to(dev))  # (ne, ncell, nx, ny)
    ph = torch.angle(z); w = z.abs() ** 2; w = w / w.sum(0, keepdim=True).clamp_min(1e-30)  # per-pixel normalised: raw |z|^2 overflows float32 in the products
    X0 = w.sum(0); X1 = (w * T[:, None, None, None]).sum(0); X2 = (w * T[:, None, None, None] ** 2).sum(0)
    Y0 = (w * ph).sum(0); Y1 = (w * ph * T[:, None, None, None]).sum(0)
    slope = (X0 * Y1 - X1 * Y0) / (X0 * X2 - X1 ** 2).clamp_min(1e-30)
    b[v] = (slope / (2 * np.pi)).cpu().numpy()
    wsum += z[-1].abs().sum(0).cpu().numpy()
# acquisition time of each cell within the volume: stitch fit preferred decreasing index
tc = (ncell - 1 - np.arange(ncell)) / ncell * TR
A = np.stack([np.ones(ncell), tc - tc.mean()], 1)
coef = np.linalg.lstsq(A, b.reshape(nt, ncell, -1).transpose(1, 0, 2).reshape(ncell, -1), rcond=None)[0]
level = coef[0].reshape(nt, nx, ny)                 # volume-average field (the 'field map' picture)
dB = (coef[1] * TR).reshape(nt, nx, ny)             # field change across the sweep (Hz)
# locomoco shared field: flow_e / TE_e, echo-averaged, column mean over brain voxels
mask = nib.load(f"{D}/automask_E02Da_run1_e1.nii.gz").get_fdata() > 0
flows = [nib.load(f"{D}/linecho_nordic_flow_e{e}_flow.nii.gz") for e in (1, 2, 3)]
F = np.zeros((nt, nx, ny), np.float32); cnt = mask.sum(2)
for v in range(nt):
    acc = 0
    for e, im in enumerate(flows):
        acc = acc + np.asarray(im.dataobj[..., v]) / tes[e]
    F[v] = np.where(cnt > 0, (acc / 3 * mask).sum(2) / np.maximum(cnt, 1), 0)
col = (cnt >= 20) & (wsum > np.percentile(wsum[cnt >= 20], 20))
def prep(x):  # remove temporal mean per pixel and per-volume spatial mean (global part)
    x = x - x.mean(0)
    g = np.array([x[v][col].mean() for v in range(nt)])
    return x - g[:, None, None], g
Fl, Fg = prep(F); dBl, dBg = prep(dB); Lvl, Lg = prep(level)
res = {}
for name, pred_l, pred_g in (("sweep_change_dB", dBl, dBg), ("volume_level", Lvl, Lg)):
    # global
    rg = float(np.corrcoef(Fg, pred_g)[0, 1])
    # local: per-pixel temporal correlation
    a = Fl[:, col]; p = pred_l[:, col]
    rp = ((a - a.mean(0)) * (p - p.mean(0))).sum(0) / np.sqrt(((a - a.mean(0)) ** 2).sum(0) * ((p - p.mean(0)) ** 2).sum(0))
    slope = float((a * p).sum() / (p * p).sum())
    # spatial: per-volume pattern correlation
    rs = [np.corrcoef(Fl[v][col], pred_l[v][col])[0, 1] for v in range(nt)]
    res[name] = dict(global_r=round(rg, 3), local_temporal_r_median=round(float(np.median(rp)), 3),
                     local_frac_r_gt_0p3=round(float(np.mean(np.abs(rp) > 0.3)), 3),
                     pooled_slope_flow_per_pred=round(slope, 3),
                     spatial_r_median=round(float(np.median(rs)), 3))
print(json.dumps(res, indent=1))
print("sd (Hz): flow/TE local", float(Fl[:, col].std()), "global", float(Fg.std()), "| dB local", float(dBl[:, col].std()), "global", float(dBg.std()))
np.savez("predict_run1.npz", dB=dB, level=level, F=F, col=col, Fg=Fg, dBg=dBg)
# figure: global series and an example volume map
fig, ax = plt.subplots(2, 3, figsize=(18, 9))
ax[0, 0].plot(Fg / Fg.std(), label="locomoco flow/TE (global)"); ax[0, 0].plot(dBg / dBg.std() * np.sign(np.corrcoef(Fg, dBg)[0, 1]), label="phase: sweep change"); ax[0, 0].legend(); ax[0, 0].set_title("global (spatial mean), z-scored")
loc_r = np.zeros((nx, ny)); a = Fl[:, col]; p = dBl[:, col]
loc_r[col] = ((a - a.mean(0)) * (p - p.mean(0))).sum(0) / np.sqrt(((a - a.mean(0)) ** 2).sum(0) * ((p - p.mean(0)) ** 2).sum(0))
im = ax[0, 1].imshow(loc_r.T, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar(im, ax=ax[0, 1]); ax[0, 1].set_title("per-column temporal r: flow vs sweep change (global removed)")
loc_r2 = np.zeros((nx, ny)); p = Lvl[:, col]
loc_r2[col] = ((a - a.mean(0)) * (p - p.mean(0))).sum(0) / np.sqrt(((a - a.mean(0)) ** 2).sum(0) * ((p - p.mean(0)) ** 2).sum(0))
im = ax[0, 2].imshow(loc_r2.T, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar(im, ax=ax[0, 2]); ax[0, 2].set_title("same, vs volume-average field")
v = int(np.argmax(np.abs(Fg)))
for j, (x, t) in enumerate(((Fl[v], f"flow/TE, vol {v}"), (dBl[v], "phase sweep change"), (Lvl[v], "volume-average field"))):
    m = np.where(col, x, np.nan); lim = np.nanpercentile(np.abs(m), 98)
    im = ax[1, j].imshow(m.T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim); plt.colorbar(im, ax=ax[1, j]); ax[1, j].set_title(t)
fig.tight_layout(); fig.savefig("predict_run1.png", dpi=55)
