# 3D EPI: does the per-kz phase sample the field over time? (2026-11-20)

Scratch research, no library code. Data: /mnt/belegost/Data/dicom_data/OHBMPILOT
(3D multi-echo runs with phase, found by find_runs.py -> results/runs.json).

- kz_probe2.py: complex image -> FFT along the partition axis only (hybrid x,y / kz);
  c(vol, kz, echo) = sum_xy K * conj(run-mean K). Phase from header-SCALED values
  (Siemens +-4096; get_unscaled alone halves every angle -- first pass had that bug).
- look4.py: high-pass over volumes, alias peak of breathing, A(kz) = that component per kz.
  A within-volume-static field change gives one temporal phase for all kz;
  sampling over the volume gives a phase advancing across kz ~ 2 pi f_resp tau(kz).

Results (results/summary.jsonl, figures l4_r*.png; r3n / r5n = B20R1 / E01Rb with their 2 trailing
NORDIC noise volumes cut -- the R protocols carry them; no other run does):
amplitude ratio across echoes = TE ratio, echo agreement 0.998-1.000 in all 8 runs once the
noise volumes are cut (B20R1 untrimmed read 0.92). B20R1 span 2.98 vs 2.89 at 20.5/min (2.03 at 14.4). kz phase span vs linear-fill prediction with breathing from
same-session 2D ffs_physio: Linear A02Dz 1.57/1.72, fov208 2.64/2.73, E01Rb 5.38/4.18,
E02Da 3.91/3.71 and 3.47/3.52. A02Db's alias sits at Nyquist (real by construction:
untestable). Partition order unknown except A02Dz (Linear); user is finding it out.
ecg_peaks.py / me_eval.py: the ds006926 multi-echo ffs_physio evaluation (same day).
