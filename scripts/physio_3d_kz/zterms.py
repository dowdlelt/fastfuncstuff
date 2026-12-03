"""Per-cell, per-column fit K_v(kz) ~ alpha K_ref(kz) + beta dK_ref/dkz over the cell's kz rows,
normal equations smoothed in x-y. z origin at the slab centre (ifftshift before the FFT).
Saves alpha (complex) and delta = -Re(beta/alpha) (kz-index offset): (nt, ne, ncell, nx, ny)."""
import sys, json
import numpy as np, nibabel as nib, torch
runs = json.load(open(sys.argv[1])); r = runs[int(sys.argv[2])]; Rz = int(sys.argv[3]); out = sys.argv[4]
dev = torch.device("cuda")
def phase_rad(path):
    im = nib.load(path); u = np.asarray(im.dataobj.get_unscaled())
    s, b = float(im.dataobj.slope or 1), float(im.dataobj.inter or 0)
    return u, s * np.pi / 4096, b * np.pi / 4096
mags = [np.asarray(nib.load(m).dataobj.get_unscaled()) for m in r["mags"]]
phs = [phase_rad(p) for p in r["phases"]]
ne = len(mags); nx, ny, nz, nt = mags[0].shape; ncell = nz // Rz
cellid = (torch.arange(nz, device=dev) // Rz).clamp_max(ncell - 1)
oh = torch.zeros((nz, ncell), device=dev); oh[torch.arange(nz), cellid] = 1
sig = 3.0; rr = int(3 * sig); g = torch.exp(-0.5 * (torch.arange(-rr, rr + 1, device=dev) / sig) ** 2); g /= g.sum()
def smooth(x):  # real (..., nx, ny)
    sh = x.shape; x = x.reshape(-1, 1, nx, ny)
    x = torch.nn.functional.conv2d(x, g.view(1, 1, -1, 1), padding=(rr, 0))
    x = torch.nn.functional.conv2d(x, g.view(1, 1, 1, -1), padding=(0, rr))
    return x.reshape(sh)
def csmooth(z): return torch.complex(smooth(z.real), smooth(z.imag))
def kspace(e, a, b):
    m = torch.from_numpy(np.ascontiguousarray(mags[e][..., a:b])).to(dev).float()
    u, s, o = phs[e]
    p = torch.from_numpy(np.ascontiguousarray(u[..., a:b])).to(dev).float() * s + o
    z = torch.fft.ifftshift(torch.polar(m, p), dim=2)  # z origin at the slab centre
    return torch.fft.fftshift(torch.fft.fft(z, dim=2), dim=2)
def cellsum(x):  # (x, y, z[, t]) -> (cell, x, y[, t])
    return torch.einsum("xyz...,zc->cxy...", x, oh.to(x.dtype))
ALPHA = np.lib.format.open_memmap(out + "_alpha.npy", mode="w+", dtype=np.complex64, shape=(nt, ne, ncell, nx, ny))
DELTA = np.lib.format.open_memmap(out + "_delta.npy", mode="w+", dtype=np.float32, shape=(nt, ne, ncell, nx, ny))
CH = 5
for e in range(ne):
    R = torch.zeros((nx, ny, nz), dtype=torch.complex64, device=dev)
    for a in range(0, nt, CH):
        R += kspace(e, a, min(nt, a + CH)).sum(-1)
    R /= nt
    Dk = torch.zeros_like(R); Dk[:, :, 1:-1] = (R[:, :, 2:] - R[:, :, :-2]) / 2
    scale = 1.0 / R.abs().max()
    Rn, Dn = R * scale, Dk * scale
    Srr = smooth(cellsum((Rn.abs() ** 2)))
    Sdd = smooth(cellsum((Dn.abs() ** 2)))
    Srd = csmooth(cellsum(Rn.conj() * Dn))
    for a in range(0, nt, CH):
        b = min(nt, a + CH)
        V = kspace(e, a, b) * scale                                   # (x, y, z, t)
        Srv = cellsum(Rn.conj()[..., None] * V).permute(3, 0, 1, 2)    # (t, cell, x, y)
        Sdv = cellsum(Dn.conj()[..., None] * V).permute(3, 0, 1, 2)
        Srv, Sdv = csmooth(Srv), csmooth(Sdv)
        det = Srr * Sdd - (Srd.abs() ** 2)
        alpha = (Sdd * Srv - Srd * Sdv) / det.clamp_min(1e-30)
        beta = (Srr * Sdv - Srd.conj() * Srv) / det.clamp_min(1e-30)
        delta = -(beta / alpha).real
        ALPHA[a:b, e] = alpha.cpu().numpy(); DELTA[a:b, e] = delta.cpu().numpy()
ALPHA.flush(); DELTA.flush(); print("saved", out)
