"""List 3D multi-echo runs with phase: protocol -> echoes (TE, mag file, phase file)."""
import json, glob, os, sys
from collections import defaultdict
import nibabel as nib
root = "/mnt/belegost/Data/dicom_data/OHBMPILOT"
runs = defaultdict(lambda: defaultdict(dict))
meta = {}
for j in sorted(glob.glob(f"{root}/2026*/**/*.json", recursive=True)):
    if "/unsorted/" in j or "SBRef" in j or "localizer" in j:
        continue
    try:
        d = json.load(open(j))
    except Exception:
        continue
    if d.get("MRAcquisitionType") != "3D" or d.get("EchoTime") is None:
        continue
    n = j[:-5] + ".nii.gz"
    if not os.path.exists(n):
        continue
    shp = nib.load(n).shape
    if len(shp) < 4 or shp[3] < 100:
        continue
    it = d.get("ImageType", [])
    kind = "P" if ("P" in it or "PHASE" in it) else "M"
    ses = j.split(root + "/")[1].split("/")[0]
    key = (ses, d.get("ProtocolName"), shp)
    runs[key][round(d["EchoTime"] * 1e3, 2)][kind] = n
    meta[key] = d
out = []
for key, ech in runs.items():
    tes = sorted(ech)
    full = [t for t in tes if "M" in ech[t] and "P" in ech[t]]
    if len(full) < 2:
        continue
    d = meta[key]
    name = d.get("ProtocolName")
    import re
    m = re.search(r"(\d{3,4})TR", name) or re.search(r"TR(\d{3,4})", name)
    trv = float(d["RepetitionTime"]) if d["RepetitionTime"] > 0.5 else (int(m.group(1)) / 1000 if m else None)
    out.append(dict(session=key[0], protocol=name, shape=list(key[2]), tr=trv, tes=full,
                    mags=[ech[t]["M"] for t in full], phases=[ech[t]["P"] for t in full],
                    rz=d.get("ParallelReductionFactorOutOfPlane"), ry=d.get("ParallelReductionFactorInPlane"),
                    pf=d.get("PartialFourier"), vox=d.get("SliceThickness")))
json.dump(out, open(sys.argv[1], "w"), indent=1)
for r in out:
    print(r["session"][:27], r["protocol"][:62], r["shape"], "TR", r["tr"], "TE", r["tes"], "Rz", r["rz"], "Ry", r["ry"])
