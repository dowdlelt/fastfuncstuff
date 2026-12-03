"""Per-cell x-y maps: P(v, e, cell, x, y) = sum over the cell's kz rows of K_v conj(K_ref),
hybrid space (x, y image; kz k-space). Usage: cellmaps.py runs.json INDEX RZ OUT.npy"""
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
ne = len(mags); nx, ny, nz, nt = mags[0].shape
ncell = nz // Rz
cell = torch.arange(nz, device=dev) // Rz  # fftshifted kz index -> cell
onehot = torch.zeros((nz, ncell), device=dev, dtype=torch.complex64)
onehot[torch.arange(nz), cell.clamp_max(ncell - 1)] = 1
CH = 10
def kspace(e, a, b):
    m = torch.from_numpy(np.ascontiguousarray(mags[e][..., a:b])).to(dev).float()
    u, s, o = phs[e]
    p = torch.from_numpy(np.ascontiguousarray(u[..., a:b])).to(dev).float() * s + o
    return torch.fft.fftshift(torch.fft.fft(torch.polar(m, p), dim=2), dim=2)
P = np.lib.format.open_memmap(out, mode="w+", dtype=np.complex64, shape=(nt, ne, ncell, nx, ny))
for e in range(ne):
    ref = torch.zeros((nx, ny, nz), dtype=torch.complex64, device=dev)
    for a in range(0, nt, CH):
        ref += kspace(e, a, min(nt, a + CH)).sum(-1)
    ref /= nt
    for a in range(0, nt, CH):
        b = min(nt, a + CH)
        prod = kspace(e, a, b) * ref.conj()[..., None]          # (x, y, z, t)
        cm = torch.einsum("xyzt,zc->tcxy", prod, onehot)        # (t, cell, x, y)
        P[a:b, e] = cm.cpu().numpy()
P.flush(); print("saved", out, P.shape)
