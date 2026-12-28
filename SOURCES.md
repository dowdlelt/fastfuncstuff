# Sources of the surface placement

Where every formula, rule and constant in `surface/place.py`, `surface/crossing.py`,
`surface/agreement.py` and `cli/util_placesurf.py` came from. No FreeSurfer source, script or
package was opened. FreeSurfer 8.0's finished files for three brains (tune01-03) were
measured, which is what "measured" means below.

Dale 1999 = Dale, Fischl & Sereno, NeuroImage 9:179-194, section 2.7.
Fischl 2000 = Fischl & Dale, PNAS 97:11050-11055, Methods.

## Forces and search (`place.py`)

| What | From |
|---|---|
| Spring along the surface, towards the mean of the neighbours | Dale 1999, eq. 6 |
| Spring across the surface | Dale 1999, eq. 5; not used: the next term does its work without flattening folds |
| Term that keeps a patch's curvature | Idea from Fischl 2000 ("alter the surface so that the local surface has this curvature"); the form, height = c + k r^2 fitted over two rings without the centre, is our own derivation |
| Descent with momentum | Fischl 2000 |
| Trilinear sampling | Dale 1999; Fischl 2000 |
| Several rounds, border searched anew in each | Fischl 2000. Its image blurs (2 to 0.25 mm) are not used: measured, blur moves the steepest place off FreeSurfer's surface (0.0 mm off without blur, 0.4 at 1 mm, 0.8 at 2 mm) |
| Border as a place on the normal, not a brightness difference | Own idea |
| First guess of the white level: gray mean + 0.55 of the white-gray contrast, nearest crossing | A target brightness is Dale 1999, eq. 7. Halfway was a guess from the median brightness at FreeSurfer's white (87.7 where halfway is 86.5; 77 where it is 75). Of halfway -4, -2, 0, +2, +4, +2 or +4 was nearest on tune01 and tune03. It beat the nearest or strongest steepest place on all three |
| White level: halfway between the white 1.5 mm inside the first guess and the gray 1 mm outside it, both averaged 30 times over the surface | Own idea. By region, the brightness at FreeSurfer's finished white was 0.60-0.63 of the scan's contrast in precentral and 0.36-0.45 at the poles and rostral cingulate, on three left sides, so one level for all is wrong. Parts 0.45, 0.5, 0.55; averagings 10, 30, 100; gray 1, 1.5 mm; white 1, 1.5 mm compared on the same three. Reading twice or more, and leaving out dark gray readings, were tried and dropped. The level is kept within 0.45-0.65 of the contrast: without a bound, 2-10% of entorhinal cortex came out more than 1 mm off, with it under 0.5% on three left sides; five ranges compared |
| White level on a bright shelf: halfway between the brightest white inside and the gray 1 mm past the first drop of 0.25 of the contrast, used where that gray is above 0.4-0.5 of the contrast, never above 0.8 | Own idea, from the two-step profiles clean_linux measured at finished surfaces in precentral cortex, where that session also measured FreeSurfer's border at 0.76-0.82. Drops 0.2, 0.25, 0.3; shelf 0.15-0.5; caps 0.75, 0.8, 0.85, none; averagings 5, 10, 20, 30 compared on three left sides. That white is looked for up to 4 mm inwards: with 2.5, places starting over 1 mm too far out never saw clean white (2.5 and 4 compared on six sides). The first round therefore reads 2 mm deeper than it looks for a border (clean_linux found that it did not). Looking for the border deeper too, or reading deeper in both rounds, pulled the insula in further. Used everywhere it pulls the white in by 0.1-0.2 mm, so it acts only on a shelf. Limit, on a synthetic ball: a 2 mm shelf comes out within 0.02 mm, a 1.5 mm one is only partly corrected |
| It is a shelf only if the brightness falls more steeply again within 3 mm: by 0.15 (no) to 0.3 (yes) of the contrast per mm more than in the first drop. Averaged 3 times over the surface | Own idea. In the profiles clean_linux sent of places Logan judged, that difference is 0.31-0.97 where the white belongs further in, 0.16 at a gyral tip where it does not, -0.06 on an ordinary crown. Seven ranges from -0.05 to 0.3, views of 2, 2.5, 3 mm and averagings 3, 10 compared on three left sides |
| On a shelf the second round keeps the white the first one read | clean_linux's idea, after finding that the second round undid part of the first. Compared on three left sides with reading 3.5 mm deeper everywhere (same gain, whole white 0.01-0.04 mm further in) and with keeping the whole level (pulls more of the rest in) |
| In the first pial round each step is averaged 8 times over the neighbours, held vertices counting as still | Logan's rule that neighbours move together, and our own measurement: where the pial stopped short, the border was found but about half the vertices had over half their steps stopped by the crossing guard, with no far bank ahead. Moving a mesh by a smoothed step is known from the literature on active contours; nothing was taken from it. 0, 2, 5, 8, 10, 12, 20 averagings, in all rounds or the first, of the whole step or its outward part, and at blocked vertices only, compared on three left sides. No gain for the white, so not used there |
| Where the white leaves under 1.2 mm of gray (first brightness 1.4 gray SD below the gray mean, averaged 3 times), it is placed again as on a shelf with the gray read 0.5 mm past the drop, but goes in only until there are 1.6 mm | Logan's remark that in many places no gray is left for the pial; turned into a second pass by clean_linux (1.2 mm, 3 averagings, 3 rings around are its first guesses); the stop at 1.6 mm is ours. FreeSurfer's white leaves under 1.2 mm in 0-0.1% of cortex on three left sides; where ours was truly too far out its room was 1.6-1.7 mm in the median. Without the stop 5-10% of postcentral cortex came out over 0.5 mm too far in on two of three sides. 1.4, 1.5, 1.6 compared on six sides. Logan found the version without the stop spiky; with it, 0.4-1.1% of the edges in these patches bend over 60 degrees, against 0.9-1.4% in FreeSurfer's (three sides), and averaging the steps over neighbours changed that little; it is kept because clean_linux gains a little more. Known cost, on a synthetic ball: cortex truly 1 mm thin gets its white 0.2-0.3 mm too far in |
| The smoothing force flattens a vertex's bend only as far as it differs from the bend around it (4 neighbour averagings) | Own idea, after measuring the white's offset by curvature on three sides: 0.15-0.21 mm too far in at the sharpest 5% of crowns, near 0 elsewhere, and the brightness there showed the force, not the level, to be the cause. Weights 0, 0.05, 0.1, 0.2 and 1, 2, 4 averagings compared for distance and roughness; weight 0 fits best but ripples more than FreeSurfer's |
| Tissue brightness without FreeSurfer's file: white = median 1.25-1.5 mm inside the first mesh (averaged 5 times), gray = median 1-1.5 mm outside it, spread = standard deviation of what lies outside and is darker than halfway between the two | Own choice. Medians and modes at 0.5-3 mm compared with the numbers in `autodet.gw.stats` on ten sides of five people: these depths come within 3 units of white and gray (contrast 35-70). For the spread 18 measures were compared: this one is within 3% of the file on all ten sides, unscaled; the median distance from the median, used first, was up to 16% off and moved the pial with it (found by mac_agent's scores). Six sides placed with either: thickness within 0.07 mm, 90% distance to FreeSurfer's pial from 0.04 mm less to 0.03 mm more |
| The gray spread of both hemispheres is averaged | `autodet.gw.stats` holds one number for both sides in all five people. Ours differed by up to 5% between sides, and averaged is within 1% of the file. Suggested by mac_agent's scores, where the side with the lower spread did worst |
| For the pial, all three are read again beside the placed white, and the gray spread is multiplied by 1.08 | Own idea. Beside our own first mesh the spread was 9-12% below that beside FreeSurfer's `orig`, on four sides, and the pial stopped 0.08 mm early; beside the white placed from either it agrees within 3%. 1.08 brings it back to what the pial level was set on: the ratio is 1.04-1.10 on ten sides of five people, 1.16 and 1.21 on ds001555. From our own first mesh, four sides: median thickness 2.43, 2.44, 2.32, 2.30 becomes 2.48, 2.49, 2.39, 2.39 (FreeSurfer 2.59, 2.55, 2.37, 2.40). 1.00 and 1.15 compared. On tune02, both sides, 90% of the pial from 0.64/0.65 to 0.55/0.55; 1.04 and 1.00 gain less. Scored by mac_agent on three unseen people: better on one, thicker than FreeSurfer (by up to 0.12) on one, no change on one with strong shading. What then lies too far out is where the dark outside the cortex is faint and only just reaches the level |
| Tissue brighter than the white mean by 0.8 of the contrast is read as gray, for both surfaces | Own idea, from the brightness along the normals at nine places mac_agent named in ds001555-sub-001 where the pial stayed on the white: at seven, 1.5-2.5 of the contrast. Six sides of five people: 23-85% fewer vertices with a thickness under 0.5 mm, distances to FreeSurfer's level or up to 0.01 mm better at 90%. 0.4 instead of 0.8 was worse for the white, reading it as dark for the pial, or changing only the white, gave more such vertices |
| Shading left in the image: the white 1.25-1.5 mm inside the first mesh, averaged with a Gaussian of SD 10 mm, is divided out. Only what lies between halfway to gray and one contrast above the white counts, chosen again once the first field is out | Own idea, after mac_agent reported a scan with 5% shading left at a white-gray contrast of 24% of the white. Tested on two sides with shading added (SD 5% at 25% contrast; SD 10% at full contrast): 90% white distance from 0.41/0.46 to 0.26/0.23 mm and from 0.58/0.31 to 0.24/0.19; 15 and 20 mm leave more of it. Without shading the white is the same or better, the pial's 90% between 0.02 better and 0.05 worse. One pass left 0.34 where two leave 0.24. On `ffs_segment`'s image of tune01, right: white 0.29 to 0.23, pial 0.47 to 0.42 |
| Pial level: 1.4 gray SD below the gray mean, first crossing | One global target is Dale 1999. Value measured: FreeSurfer's pial lies 1.41 and 1.31 SD below; 1.0 to 1.75 compared |
| Dip where two banks touch, noticed by a rise of 0.35 of the contrast | Own idea; rises of 4, 8, 16 and none compared first (8 best at contrast 37, 16 at contrast 60), then 0.15, 0.25, 0.35, 0.5 of the contrast once the last rounds read the unsmoothed image, where a small rise is noise |
| Only the first pial round smooths the image (0.4 mm); the last two read it as it is | Logan suspected the smoothing. Measured as the cortex whose pial lies over 0.5 mm past the first dark line outside the white: without smoothing 26-62% less on six sides. 0, 0.2, 0.4 mm in the first and in the last rounds compared on three left sides. Stopping each vertex at its own border instead gave 12% at most and was dropped |
| In the second pial round, where no border lies within 1.5 mm, a second look goes out to 4 mm, and counts only if the brightness falls to the pial level without rising by 0.1 of the contrast on the way | Own idea, from sorting the places where our pial lay over 1 mm inside FreeSurfer's by the brightness between the two: with a dip and a rise it is mostly dura that FreeSurfer took in (77-85% on two 0.7 mm scans), without one it is cortex we missed, and there the first round had often stopped short of the border it had found. A plain 4 mm look closed more of the misses (17-38%) but let more of the pial through thin dark lines into dura in a test image (120 to 228 of 2562 vertices); with the rule none more. Rise 0.05 and 0.1, 3 to 6 mm, and the last round as well compared |
| The pial is held on the white beside hippocampus and amygdala too (aseg labels 17, 18, 53, 54, from the public colour table) | Found by clean_linux. Within 2 mm outwards, as for the other structures, that is 78-84% of the vertices FreeSurfer leaves on the white and we did not yet hold, and 25-52 cortex vertices a side |
| Middle of the dip's floor, within 0.05 of the contrast | Own idea, for flat floors; no effect on distances up to 0.05 |
| At most half of the gap to the far bank | Fischl 2000: opposing banks settle "at approximately the midpoint of the sulcus"; the ray search is our own |
| Where no border is found: the distance is carried in from the cortex around, 20 averagings, and pulls weakly | Own idea; compared with staying put, going halfway to the far bank, and a fainter rise; stronger pulls (0.25, 0.5, 1) compared and worse |
| Pial keeps 0.8 mm from the white | Own idea, below the 1 mm that 99% of cortex exceeds (Fischl 2000). 0, 0.5 and 0.8 compared: 0.8 left no pial-white crossing on tune01 lh, tune02 rh, tune03 lh |
| White means, gray means, gray SD | Read from the run's `autodet.gw.stats.?h.dat` by name |
| Five averagings of the start mesh (white) | The logged command (`--nsmooth 5`). That a vertex counts in its own mean: measured, this form reproduces the vertices FreeSurfer held still to under 0.001 mm |
| Vertices held still beside subcortical structures | That it is done: help page (`--rip-bg`, `--rip-midline`). Which structures: measured on three left hemispheres, the share of still vertices within 2 mm of each aseg label. 0.83 to 1.00 for 4, 10, 14, 16, 26, 28, 43, 49, 60 and 251-255. Labels 5, 11, 15, 31, 44, 50, 58 and 63 were added as neighbours or by symmetry, not measured. Putamen (12) scored 0.85 to 0.90 and was left out by oversight; to be tested |
| Outward probe of 2 mm in 0.5 mm steps | Own idea, from the 2 mm above |
| Search 2.5 mm each way (white), 6 mm out (pial), then shorter | Own choice: white from the start distances (99% under 1.9 mm); pial from thickness, 99% under 4.5 mm (Fischl 2000), plus room |
| Weights: image 0.3, tangential 0.8, curvature 0.1, momentum 0.3 | Measured: sweeps on one or more left hemispheres |
| Largest step 0.3 mm; iterations per round | Measured for speed and distance: 0.3 and 0.5 mm; 24 and 40 pial iterations |
| Two averagings of the border distance | Own idea; 0, 1, 2 and 4 compared |

## Crossings (`crossing.py`)

| What | From |
|---|---|
| Table of cells listing faces; test only faces sharing a cell | Dale 1999 (theirs 4 mm; ours 1.5 mm, measured for speed) |
| A move is shortened until nothing crosses | Dale 1999; Fischl 2000 |
| Pair test by segments through triangles, with the shared corner apart | Own derivation, from plane heights and barycentric coordinates. The papers cite Moller 1997, which was not read |
| All vertices at once, halved once, then dropped | Own idea. Measured on two brains: one halving scores as three do and saves about a quarter of the time |
| Undoing crossings already in the input | Own idea: smoothest sheet through the rim |
| Folded face: against the mean direction of the faces around it | Own definition |

## Scoring (`agreement.py`)

| What | From |
|---|---|
| Thickness: mean of the closest distances both ways | Fischl 2000 |
| Distance to the other surface | The hand-off, point 2 |

## Tried and left out

A gray level that follows the local gray brightness (worse on two of three brains); pushing
on through gray matter where no border is found (vertices jam).

A second, smaller white step once the pial's inputs are ready, as FreeSurfer goes from
`white.preaparc` to `white`: on eight sides that step moves 90% of the surface by under
0.065 mm and median thickness by up to 0.013 mm, and our white is already as close to the
first as to the last.

Less smoothing of the white in the first rounds, for sharper crowns: from our own first mesh
crowns come 0.03-0.05 mm closer, and the surface 25% rougher.

## Cortex label (`cortex.py`)

| What | From |
|---|---|
| A vertex of the white is cortex if the segmentation says cortex 1 mm outside it; one piece, with one gap | Own idea, from counting which labels lie -1 to 5 mm along the normals inside and outside FreeSurfer's label: at 1 mm 97-98% of cortex vertices lie in the side's cortex, the others almost never. Compared on ten sides of five people: 0.7, 1 and 1.3 mm, four averages over depth and the surface, and filling gaps under 100 mm^2 instead. This one differs from `?h.cortex.label` by 0.3-0.5% of the surface. For `?h.cortex+hipamyg.label` the difference is about 1%, mostly hippocampus that FreeSurfer leaves out |
| Label numbers | FreeSurfer's published colour table, as in the aseg files |

## Region labels and tables (`regions.py`)

| What | From |
|---|---|
| A region label is that of the nearest vertex of fsaverage on the aligned sphere | Alignment by folding: Fischl 1999 (folding alignment). Labels are read from the user's own fsaverage, never copied. On four sides, with FreeSurfer's alignment: `aparc` agrees with FreeSurfer's per-person label on 93% of cortex, `aparc.a2009s` on 83%. A vote of the 8 nearest and smoothing gain 0.1% and are not used |
| Vertices, area, volume, mean and SD of thickness per region | Plain sums and means; equal `?h.aparc.stats` to its rounding on two sides, given the same thickness |
| Layout of the stats file | FreeSurfer's finished `?h.aparc.stats` files; `aparcstats2table`, run as a closed box, reads ours |

## Thickness, area and volume

| What | From |
|---|---|
| Thickness: distance to the closest vertex of the other surface that faces the same way, averaged both ways | Average of the closest distances: Fischl 2000. The facing rule is our own, from asking where the plain distance departs from `?h.thickness` (two sides): in 87% of the vertices whose closest partner faces the opposite way, in 1% where it faces the same way. Cut-offs of -0.5 to 0.5 for the cosine between the normals compared; 0 is best: regional means within 0.02 mm of the file, where the plain distance is up to 0.35 lower |
| Area: a third of each triangle around the vertex | Already in `mesh.py`; equals `?h.area` on two sides |
| Gray matter volume: each wedge cut into three tetrahedra, absolute volumes, a third to each corner | Winkler et al. 2018, Cerebral Cortex 28:738-749, Materials and Methods, steps 1-3; equals `?h.volume` inside the cortex label on two sides |

The faults that led to the 0.8 mm floor and the filled-in distances were reported by the
tester `mac_agent` as places on the brain, in plain words: no code, constants or account of how
FreeSurfer does a step.
