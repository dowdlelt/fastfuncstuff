# Which kernel should write resampled data?

Six candidates against wsinc5, the toolbox default (`processing/prefiltered_interp.py`).
Background: the wiki note *Prefiltered interpolation*.

**Rules, written 2026-12-23 before any result was seen.**

1. **Controls first.** On real runs at matched smoothness, Fourier must come out worse than
   wsinc5 (it left 3-4% more motion-locked variance in 10 runs, 2026-11-20). If the referee
   cannot see that, its verdict on the others does not count.
2. **Primary measure:** motion-locked variance left in the brain after correction, at matched
   smoothness, as a ratio to wsinc5; geometric mean over datasets, with a bootstrap interval
   over datasets (runs of one dataset are averaged first).
3. **A kernel may replace wsinc5** only if the ratio is at most 1.00 with the upper end of the
   95% interval at most 1.01, *and* its error is below wsinc5's under all three simulated
   scanners, *and* it is not slower.
4. **A kernel is worth offering as an option** if it is at least 1.5x faster with an interval
   that ends at or below 1.02.
5. Otherwise it is dropped. No setting is retuned on the real runs.

**Round 1 (34 runs, 27 datasets) and why it does not count.** The primary measure was the
brain *mean* of motion-locked variance, each arm in % of its own voxel mean. Beside a dark edge
that mean can pass through zero; one run (ds002295 sub-06) came out 2.5e7 times worse for four
kernels. Fourier was not seen to be worse (1.002 [0.993, 1.011]), so rule 1 voids the verdict.

**Round 2, written 2026-12-23 before any of its runs was scored.** Every arm is divided by the
same voxel mean (the trilinear arm's, which cannot be negative), and the primary measure is the
*median* voxel. In round 1 the median did see Fourier (1.022 [1.009, 1.035]); choosing it is
hindsight, so it is judged only on runs round 1 never used: up to two per dataset, picked by a
seeded shuffle. Rules 1 to 5 stand as written, with the median in rules 1 to 4, and rule 4 also
wants the mean's interval to end at or below 1.02.

**Round 2, result (60 runs, 35 datasets, 2026-12-24).** The control holds: Fourier 1.022
[1.008, 1.036].

| kernel | median voxel, ratio to wsinc5 | brain mean | faster than wsinc5 | verdict |
|---|---|---|---|---|
| omoms3 | 0.991 [0.988, 0.994] | 0.996 [0.993, 0.998] | 4.3x | **offered** |
| omoms5 | 0.999 [0.993, 1.005] | 0.995 [0.992, 0.999] | 2.3x | **offered** |
| lanczos5 | 1.002 [0.995, 1.010] | 0.997 [0.993, 1.002] | 1.0x | dropped, no faster |
| kb6 | 1.017 [1.005, 1.031] | 0.998 [0.991, 1.007] | 1.7x | dropped |
| heptic | 1.027 [1.017, 1.035] | 1.018 [1.011, 1.023] | 2.0x | already offered; not a wsinc5 substitute |

wsinc5 stays the default. Neither survivor beat it under all three simulated scanners (rule 3):
omoms3 is 0.7% worse and omoms5 2.2% worse when a voxel is a plain average over its box.
Without matching smoothness both leave more variance than wsinc5 (omoms3 3%, omoms5 1%),
because they blur less.

Speeds are for 176 x 256 x 256 on an M4 after wsinc5 itself became 2.5x faster
(`speed_routes.py`). The dropped kernels, and the code the other scripts import, are in commit
8981a81e; the kernels in the toolbox now match it to 7e-7 of the image maximum.

| script | question | data |
|---|---|---|
| `speed.py` | how long, filter and resampling apart | none |
| `speed_routes.py` | the same through the toolbox's resampler, today | none |
| `blur_meter.py` | how much white noise survives, and does that change with position? | none |
| `sim_motion.py` | error when the true motion is undone | one image, three simulated scanners |
| `real_runs.py` | the primary measure | real runs |
| `summarize.py` | the tables and the verdict | output of the above |

`run_all.sh OUT PARENTS RUNS` runs the lot on an idle machine and keeps finished parts.
