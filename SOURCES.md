# Sources of ffs_surffast

Implemented from published methods. The tables give the source of each part.

## Handles

`fastfuncstuff/surface/handles.py` and `crossing.py`.

| Part | Source |
|---|---|
| Handles counted by the Euler number, V - E + F = 2 - 2g | Fischl, Liu & Dale 2001, section I |
| Removing a handle by cutting along a non-separating loop and sealing both sides | Guskov & Wood 2001, as described in Segonne, Pacheco & Fischl 2007, section IV |
| The same operation cuts a bridge or fills a hole, depending on the loop | Segonne et al. 2007, section IV and Fig. 5 |
| Loops from a shortest-path tree and a spanning tree of the dual that avoids it | Erickson & Whittlesey 2005 (greedy homotopy generators); from memory of the paper, not re-read |
| Naming a loop's homology class by bits on edges, XORed along the loop | Standard Z2 homology (crossings with a dual cycle basis); the arrangement here is our own |
| Compatible loops = disjoint and linearly independent in homology | Own idea, from the same standard result |
| Second search from each root only up to 1.5 times the longest loop first found within 4 mm, plus 5 mm | own choice; of 1352 loops chosen on two hemispheres none was longer than the first ones nearby plus 5 mm |
| Heap Dijkstra; loops grown from many seeds, near-uniformly spread | Segonne et al. 2007, sections IV-A and IV-E (they grow fronts of triangles) |
| Choosing by white and grey intensity inside and outside, estimated from intact surface nearby | Segonne, Grimson & Fischl 2005, section 2.3 D; Segonne et al. 2007, section IV-C |
| Scoring a loop by the tissue on the disk that would seal it, before any surgery | Own idea; replaces scoring each finished surface, which both papers name as the slow part |
| Seal made of a disk with its own inner points, then relaxed towards neighbour means | Segonne et al. 2007, section IV-B; the concentric rings are our own |
| Smoothing that does not shrink: a step in, a larger step back | Taubin 1995; from memory of the paper, not re-read |
| Holding each vertex near its voxel while smoothing | Gibson 1998 (constrained elastic surface nets); from memory; a distance limit here, not a box |
| Everything in `surface/crossing.py` (crossing test, moves that cannot cross) | Dale, Fischl & Sereno 1999, section 2.7 (cell table, shortened moves); own ideas (the rest) |

## Taking off arteries and optic nerves

`fastfuncstuff/surface/tubes.py`. Our own ideas and standard graph results. It uses the
segmentation file (aseg) only as labels.

| Part | Source |
|---|---|
| Short loops from a shortest-path tree, each closed by one edge | As for the handles above |
| Area behind a loop as a flow summed over its edges (areas sent along a tree of triangles to one drain) | Standard planar-graph fact (a flow with one drain; the discrete divergence theorem); the use here is our own |
| Gain of a cut: area outside the brain, less brain, less the disk the loop could span | Own idea |
| Threads the labels call gray: the same loops, but any surface that is not white counts as gain, and the neck must be far narrower | Own idea, after seeing threads along vessels in the Sylvian and calcarine folds of one person as the cause of folds and of edges up to 24 mm on the sphere |
| Cut, seal and relax | `handles.py`, unchanged |

| Constant | Value | Why |
|---|---|---|
| `max_loop_mm` | 25 | own choice; the longest neck cut so far was 22.5 mm |
| `root_spacing_mm` | 1.5 | as for the handles |
| `inside_mm` | 0.5 | own choice: inside even a 2 mm artery |
| `brain_weight`, `neck`, `min_gain_mm2` | 2, 2, 10 | own choice; first values tried, not tuned |
| `thread_loop_mm`, `thread_neck` | 8, 64 | `thread_neck` chosen from 8, 16, 32 and 64 on eight sides of four people against the released reference surfaces: at 8 a low-contrast scan lost 217 and 308 mm2 of white the reference has, at 64 none, and one side of another 14, while 85% of the false white on the worst side still went |
| labels outside the brain | 0, 24, 30, 62, 85 | nothing, CSF, vessels, optic chiasm in the aseg label table |

## Even triangles

`fastfuncstuff/surface/retriangulate.py`.

| Part | Source |
|---|---|
| Split long edges, merge short ones, flip towards six neighbours, slide in the tangent plane, project back | Botsch & Kobbelt 2004, "A remeshing approach to multiresolution modeling"; from memory of the paper, not re-read |
| Edge limits 4/3 and 4/5 of the wanted length | The same paper, from memory |
| Merging only where the two ends share exactly two neighbours | Standard link condition for edge collapse; from memory |
| Pockets of at most 60 triangles on a ring of three edges cut off where an edge is under 0.4 of the wanted length | own choice, after finding which check kept the collapsed edges of three hemispheres |
| Up to three rounds more while triangles cross that `uncross` cannot free | own choice; one hemisphere of eight needed it |
| Limits on turning (0.7 for a merge, 0.85 for a flip), at most 9 neighbours after a merge, 5 rounds | own choice; first values tried, not tuned |
| Carrying data over by the closest point on the input | `surface/voxelize.py` and `surface/remesh.py`, already in this repository |

## Layout on a sphere

`fastfuncstuff/surface/sphere.py`.

| Part | Source |
|---|---|
| Thin to four vertices, put them on the sphere, bring the rest back inside their holes | Praun & Hoppe 2003, "Spherical parametrization and remeshing"; from memory of the paper, not re-read |
| Symmetric Dirichlet energy, never stepping past a turned triangle | Smith & Schaefer 2015, "Bijective parameterization with free boundaries"; from memory |
| Lengths on thinned meshes measured in the flattened ring | Idea of intrinsic simplification, Liu et al. 2023, "Surface simplification using intrinsic error metrics"; from memory |
| Goal of a sphere with little metric distortion | Fischl, Sereno & Dale 1999; its method (project, then undo folds) is not used |
| Before registration, broadly crowded regions flow into empty ones until as crowded as on fsaverage's `sphere.reg` with `white.avg.area` | Gastner & Newman 2004, "Diffusion-based method for producing density-equalizing maps"; the idea from memory, not re-read. Harmonics up to degree 6, stopping at a density difference of 0.1 (SD): own choice, compared by labels on three hemispheres, checked on eight |
| Thin triangles count as fuller ones until every vertex is back; eight layouts from 1000 vertices, the one with the most even areas kept | own choice, from tracing layouts of one difficult hemisphere: good or bad is settled below 1000 vertices |
| Laid out from the starting mesh, not the white | own choice: the starting mesh repeats to the last bit from run to run on one device; labels on eight sides 0.01 points lower on average, no side down more than 0.7 |
| Triangle size as seen from the centre, direction into a hole, step of 1.7 with halving, passes per level | own choice; step and passes compared on one hemisphere and a ball |

## From a T1 to the first mesh

`fastfuncstuff/surface/firstmesh.py`, `recon.py` and `cli/surffast.py`.

| Part | Source |
|---|---|
| Even brightness, brain and tissue maps, warp to template space | `processing/segment.py`, already in this repository; needs SPM's `TPM.nii` from the user |
| Deep structures and sides from a labelled average brain | `cvs_avg35_inMNI152/mri/aseg.mgz` of the user's FreeSurfer, read in place, not copied into this repository |
| White matter where brightness is over half way from gray to white | own choice; compared with the tissue maps on the left side of two people: 0.5-1.3% of FreeSurfer's white missed by over 2 mm, against 3.2-6.3% |
| Filling what lies over 2.5 mm from cortex, within 5 mm of a deep structure | own choice, first values tried; without the 5 mm limit the average brain's white matter filled sulci |
| Ventricles followed through dark voxels enclosed by white matter; a cutoff halfway to the brightest white within 2 mm, for thin blades | own choice, after scores on held-back people and Logan's marks; checked on three people |
| Inferior horn: ventricle nearer to hippocampus or amygdala than to thalamus or caudate, from 5 mm ahead of the hippocampus's back end | own choice, from FreeSurfer's output labels of three people: applied to those it gives the same horn (Dice 0.95-0.99 on six sides; without the 5 mm 0.41-0.57, with 10 mm 0.89-0.94). Known limit: our ventricles are larger than FreeSurfer's, by 1.2 to 1.8 times with the choroid plexus, partly bright voxels the average brain calls ventricle or plexus |
| Bias field of the segmentation 45 mm, regularisation 1e-3 | own choice, from scores of 30 to 60 mm on an open scan and a held-back one |
| Air left out of the segmentation's fit, kept for the alignment: the head is what is brighter than a tenth of the 95th percentile, in pieces of at least a tenth of the largest, gaps up to 3 mm closed, cavities filled, 3 mm added around | own choice and measurements, 2026-12-28 and 29. Voxels inside the white too dark plus voxels in the cortex too bright, with the air and without: ds001555-sub-001 11.4 and 9.5%, our low-contrast scan 9.4 and 6.3%, a scan of ds000205 10.2 and 9.8%, two scans of 0.7 mm 10.6 and 10.5% and 7.1 and 7.2%. The margin from 0, 3, 6, 12 and 25 mm on the first two. On 12 people white and pial came 0.8 points of cortex closer to FreeSurfer's on average. The pial of ds001555-sub-001 missed 2 to 5 points more at first; on the left that was mostly cortex taken for none where a voxel has no label, mended since. Its white moves inwards: by over 1 mm it leaves out 2.5 and 2.6% before, 4.4 and 3.5% after, and lies too far out on 1.9 and 1.5%, then 1.0 and 0.9%. Of labelled brain voxels on three people at most 0.22% fall outside, all but one of them fluid |
| Left out: a freer field and a longer fit | Own measurements, 2026-12-28. On our low-contrast scan (contrast 27% of the white) segmentation calls dark frontal white gray and bright occipital gray white. A tolerance of 1e-5 or 3e-5 instead of 1e-4 mends the front and worsens the back (white over 1 mm outside FreeSurfer's 2.1 to 3.3 and 2.8%); a 35 mm field does the opposite. Both together (35 mm, 1e-3, 1e-5) halve the missed white there, but on ds001555-sub-001 raise the pial that is really missed from 1.8/1.5 to 2.6/2.4%, past the limit of 0.2 points set beforehand. Dividing by the local bright level first helped less and repeats what the unified fit does |
| Segmentation's warp solver: stops at a millionfold smaller residual, and takes its cosine transform as a matrix product when a grid length has a prime factor over 61 | own measurements, 2026-12-28, for speed only: past that residual the warp moves by about 1e-5 voxels or less; transform timed on grids of 60 to 109 nodes. On a Mac no voxel swaps gray and white on our low-contrast scan or ds001555-sub-001. On Linux 640 of 1.33 M do on ds001555-sub-001: that fit sits at the edge of its stopping rule, where rounding decides on one round more; with the input moved by 1e-7, old and new code differ by 43 and 60 voxels, as the old code does from itself |
| Scans without a skull: known by less than 2.3 litres that are not zero and less than a quarter of any image face filled, and over 92% inside the template's brain when aligned by the outline or 65% when aligned as a head; then aligned to the template with the zeros counted and the tissues after gray, white and fluid as one | own choice and measurements, 2026-12-29: full scans here hold 6 to 10 litres, stripped ones 1.7. Five people: bare brains 94-97% and 52-98%, whole heads shrunk to 1.5 and 2.2 litres 68-90% and 32-56%. Tried on ds001555-sub-001, checked on another 0.7 mm scan and our low-contrast scan |
| Shading divided out along the white matter the segmentation is sure of, Gaussian of 10 mm, before the first mesh | own choice; the 10 mm as in `place.even_white` |
| Front 5 mm of the amygdala inside the white surface | own choice, from FreeSurfer's output surfaces; 5, 8 and 12 mm did nearly the same |
| Left out: a rule against bright tissue at the brain's edge | Own measurements, 2026-12-29. In low-contrast scans marrow or fat brighter than white matter, just inside the brain mask, is taken for white (about 0.2% of cortex on ds001555-sub-001). Seven rules on distance to the mask's edge and brightness each took more real white matter there than false (at best 98 against 15 mm3), so it stays as a known limit |
| Leaving out arteries: over 1.2 on the gray-to-white scale where the segmentation sees no white matter | own choice, after seeing the middle cerebral artery in the first mesh of one person |
| Surface of the solid | Marching cubes, `skimage`; filling the cell where two sheets share an edge is our own |
| File formats and the axis order (left, inferior, anterior) | nibabel's code and documentation, and FreeSurfer's output files |

## Inflation, sulcal depth, curvature, first turn

`fastfuncstuff/surface/folding.py`.

| Part | Source |
|---|---|
| Depth as movement along the normal while the surface unfolds | Fischl, Sereno & Dale 1999, eq. 9 |
| Unfolding by neighbour means, scaled to the original area at the end; 400 steps | own choice; step counts and three ways of holding the size compared by correlation with FreeSurfer's `sulc` output |
| Mean curvature from cotangents | Standard formula (Pinkall & Polthier 1993), from memory |
| First turn from nearest vertices of the scaled brains | own choice; least-squares rotation, Kabsch 1976, from memory |
| Registration itself | `surface/spherewarp.py`, already in this repository, defaults unchanged |
| Template: fsaverage's `sphere.reg`, `avg_sulc`, `avg_curv`, `white_avg`, cortex label | Released data of FreeSurfer 8.2.0, read in place, not copied into this repository; read with Logan's permission |

## Constants

All were chosen by judgement and tried on three people. None has been tuned in a sweep.

| Constant | Value | Why |
|---|---|---|
| `region_mm` | 8 | own choice: keeps tissue statistics off the defect |
| `search_mm`, `root_spacing_mm`, `loops_per_root` | 4, 1.5, 24 | own choice, for speed |
| `max_loop_mm` | 60 | own choice; the longest loop used so far was 25 mm |
| `area_weight` | 0.1 | own choice: breaks ties towards the smaller change |
| `relax_mm`, `relax_iterations` | 2, 30 | 3 mm and 100 visibly shaved corners off intact surface near a cut |
| smoothing: 30 passes, 0.75 voxel | | measured on the left side of three people, 10 settings: triangle angles as small as FreeSurfer's `orig.premesh` and the least spread of scan intensity over the vertices; going to 1 voxel gained little and gave more crossings |
| smoothing steps 0.5 and -0.53 | | own choice within Taubin's condition (step back slightly larger) |
| `tissue_mm` | 1 | own choice: about one voxel to each side |
| nearest 3000 vertices, 10 mm cells, 0.5 mm samples | | own choice |

# Surface placement

`surface/place.py`, `surface/crossing.py`, `surface/agreement.py` and `cli/util_placesurf.py`.
"Measured" means measured on FreeSurfer 8.0's finished files for three brains (tune01-03).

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
| White level on a bright shelf: halfway between the brightest white inside and the gray 1 mm past the first drop of 0.25 of the contrast, used where that gray is above 0.4-0.5 of the contrast, never above 0.8 | Own idea, from two-step profiles measured at finished surfaces in precentral cortex, where FreeSurfer's border lay at 0.76-0.82. Drops 0.2, 0.25, 0.3; shelf 0.15-0.5; caps 0.75, 0.8, 0.85, none; averagings 5, 10, 20, 30 compared on three left sides. That white is looked for up to 4 mm inwards: with 2.5, places starting over 1 mm too far out never saw clean white (2.5 and 4 compared on six sides). The first round therefore reads 2 mm deeper than it looks for a border. Looking for the border deeper too, or reading deeper in both rounds, pulled the insula in further. Used everywhere it pulls the white in by 0.1-0.2 mm, so it acts only on a shelf. Limit, on a synthetic ball: a 2 mm shelf comes out within 0.02 mm, a 1.5 mm one is only partly corrected |
| It is a shelf only if the brightness falls more steeply again within 3 mm: by 0.15 (no) to 0.3 (yes) of the contrast per mm more than in the first drop. Averaged 3 times over the surface | Own idea. In profiles at places judged by eye, that difference is 0.31-0.97 where the white belongs further in, 0.16 at a gyral tip where it does not, -0.06 on an ordinary crown. Seven ranges from -0.05 to 0.3, views of 2, 2.5, 3 mm and averagings 3, 10 compared on three left sides |
| On a shelf the second round keeps the white the first one read | Own idea, after finding that the second round undid part of the first. Compared on three left sides with reading 3.5 mm deeper everywhere (same gain, whole white 0.01-0.04 mm further in) and with keeping the whole level (pulls more of the rest in) |
| In the first pial round each step is averaged 8 times over the neighbours, held vertices counting as still | Logan's rule that neighbours move together, and our own measurement: where the pial stopped short, the border was found but about half the vertices had over half their steps stopped by the crossing guard, with no far bank ahead. Moving a mesh by a smoothed step is known from the literature on active contours; nothing was taken from it. 0, 2, 5, 8, 10, 12, 20 averagings, in all rounds or the first, of the whole step or its outward part, and at blocked vertices only, compared on three left sides. No gain for the white, so not used there |
| Where the white leaves under 1.2 mm of gray (first brightness 1.4 gray SD below the gray mean, averaged 3 times), it is placed again as on a shelf with the gray read 0.5 mm past the drop, but goes in only until there are 1.6 mm | Logan's remark that in many places no gray is left for the pial; turned into a second pass (1.2 mm, 3 averagings, 3 rings around are first guesses) with a stop at 1.6 mm. FreeSurfer's white leaves under 1.2 mm in 0-0.1% of cortex on three left sides; where ours was truly too far out its room was 1.6-1.7 mm in the median. Without the stop 5-10% of postcentral cortex came out over 0.5 mm too far in on two of three sides. 1.4, 1.5, 1.6 compared on six sides. Logan found the version without the stop spiky; with it, 0.4-1.1% of the edges in these patches bend over 60 degrees, against 0.9-1.4% in FreeSurfer's (three sides), and averaging the steps over neighbours changed that little; it is kept because it gains a little. Known cost, on a synthetic ball: cortex truly 1 mm thin gets its white 0.2-0.3 mm too far in |
| The smoothing force flattens a vertex's bend only as far as it differs from the bend around it (4 neighbour averagings) | Own idea, after measuring the white's offset by curvature on three sides: 0.15-0.21 mm too far in at the sharpest 5% of crowns, near 0 elsewhere, and the brightness there showed the force, not the level, to be the cause. Weights 0, 0.05, 0.1, 0.2 and 1, 2, 4 averagings compared for distance and roughness; weight 0 fits best but ripples more than FreeSurfer's |
| Tissue brightness without FreeSurfer's file: white = median 1.25-1.5 mm inside the first mesh (averaged 5 times), gray = median 1-1.5 mm outside it, spread = standard deviation of what lies outside and is darker than halfway between the two | Own choice. Medians and modes at 0.5-3 mm compared with the numbers in `autodet.gw.stats` on ten sides of five people: these depths come within 3 units of white and gray (contrast 35-70). For the spread 18 measures were compared: this one is within 3% of the file on all ten sides, unscaled; the median distance from the median, used first, was up to 16% off and moved the pial with it. Six sides placed with either: thickness within 0.07 mm, 90% distance to FreeSurfer's pial from 0.04 mm less to 0.03 mm more |
| The gray spread of both hemispheres is averaged | `autodet.gw.stats` holds one number for both sides in all five people. Ours differed by up to 5% between sides, and averaged is within 1% of the file. Suggested by scores in which the side with the lower spread did worst |
| For the pial, all three are read again beside the placed white, and the gray spread is multiplied by 1.08 | Own idea. Beside our own first mesh the spread was 9-12% below that beside FreeSurfer's `orig`, on four sides, and the pial stopped 0.08 mm early; beside the white placed from either it agrees within 3%. 1.08 brings it back to what the pial level was set on: the ratio is 1.04-1.10 on ten sides of five people, 1.16 and 1.21 on ds001555. From our own first mesh, four sides: median thickness 2.43, 2.44, 2.32, 2.30 becomes 2.48, 2.49, 2.39, 2.39 (FreeSurfer 2.59, 2.55, 2.37, 2.40). 1.00 and 1.15 compared. On tune02, both sides, 90% of the pial from 0.64/0.65 to 0.55/0.55; 1.04 and 1.00 gain less. Scored on three unseen people: better on one, thicker than FreeSurfer (by up to 0.12) on one, no change on one with strong shading. What then lies too far out is where the dark outside the cortex is faint and only just reaches the level |
| Tissue brighter than the white mean by 0.8 of the contrast is read as gray, for both surfaces | Own idea, from the brightness along the normals at nine places in ds001555-sub-001 where the pial stayed on the white: at seven, 1.5-2.5 of the contrast. Six sides of five people: 23-85% fewer vertices with a thickness under 0.5 mm, distances to FreeSurfer's level or up to 0.01 mm better at 90%. 0.4 instead of 0.8 was worse for the white, reading it as dark for the pial, or changing only the white, gave more such vertices |
| Shading left in the image: the white 1.25-1.5 mm inside the first mesh, averaged with a Gaussian of SD 10 mm, is divided out. Only what lies between halfway to gray and one contrast above the white counts, chosen again once the first field is out | Own idea, after a scan with 5% shading left at a white-gray contrast of 24% of the white. Tested on two sides with shading added (SD 5% at 25% contrast; SD 10% at full contrast): 90% white distance from 0.41/0.46 to 0.26/0.23 mm and from 0.58/0.31 to 0.24/0.19; 15 and 20 mm leave more of it. Without shading the white is the same or better, the pial's 90% between 0.02 better and 0.05 worse. One pass left 0.34 where two leave 0.24. On `ffs_segment`'s image of tune01, right: white 0.29 to 0.23, pial 0.47 to 0.42 |
| Pial level: 1.4 gray SD below the gray mean, first crossing | One global target is Dale 1999. Value measured: FreeSurfer's pial lies 1.41 and 1.31 SD below; 1.0 to 1.75 compared |
| Dip where two banks touch, noticed by a rise of 0.35 of the contrast | Own idea; rises of 4, 8, 16 and none compared first (8 best at contrast 37, 16 at contrast 60), then 0.15, 0.25, 0.35, 0.5 of the contrast once the last rounds read the unsmoothed image, where a small rise is noise |
| Only the first pial round smooths the image (0.4 mm); the last two read it as it is | Logan suspected the smoothing. Measured as the cortex whose pial lies over 0.5 mm past the first dark line outside the white: without smoothing 26-62% less on six sides. 0, 0.2, 0.4 mm in the first and in the last rounds compared on three left sides. Stopping each vertex at its own border instead gave 12% at most and was dropped |
| In the second pial round, where no border lies within 1.5 mm, a second look goes out to 4 mm, and counts only if the brightness falls to the pial level without rising by 0.1 of the contrast on the way | Own idea, from sorting the places where our pial lay over 1 mm inside FreeSurfer's by the brightness between the two: with a dip and a rise it is mostly dura that FreeSurfer took in (77-85% on two 0.7 mm scans), without one it is cortex we missed, and there the first round had often stopped short of the border it had found. A plain 4 mm look closed more of the misses (17-38%) but let more of the pial through thin dark lines into dura in a test image (120 to 228 of 2562 vertices); with the rule none more. Rise 0.05 and 0.1, 3 to 6 mm, and the last round as well compared |
| The pial is held on the white beside hippocampus and amygdala too (aseg labels 17, 18, 53, 54, from the public colour table) | Within 2 mm outwards, as for the other structures, that is 78-84% of the vertices FreeSurfer leaves on the white and we did not yet hold, and 25-52 cortex vertices a side |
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
| Where the voxel 1 mm outside the white has no label, or this side's own white, the nearest other label tells whether it is cortex | own measurements, 2026-12-29. Against FreeSurfer's cortex label on 16 sides of 8 open people: missed 968 mm2 a side, 390 too many; with the nearest label for places without one 432 and 533; for own white as well 188 and 606. On 4 people held back 1024 and 360 became 135 and 559. Found because two scans of one person gave an isthmus of 489 and 154 mm2: a strip without a label had cut it off as an island |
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

# Bringing the scans together

`fastfuncstuff/surface/scans.py`, `line_up.py`, `cli/util_headscans.py`, and `inv2_without_coil` in
`processing/presurf.py`.

| Part | Source |
|---|---|
| Rigid fits | `ffs_allineate`, already in this repository (AFNI, credited in PROVENANCE.md) |
| UNI times INV2 rid of the coil | presurfer (Kashyap), as in `ffs_util_presurf`, already here. The coil field with a sample every 3 mm and no warp is our own choice, for speed, tried on one 0.7 mm MP2RAGE: the T1 differs by 1.3% (SD in the brain), by 0.3% once another field of 45 mm is taken out; 4 mm with the warp gave 1.8% |
| Mean of repeats, each scaled by the median over the head | own choice |
| A fit counts if it moves the head by 0.12 mm or more and mutual information goes up | own idea; 0.12 from two runs of one person |
| A T2 lies right if gray is brighter than white in 80% of border pairs | own idea; 96% or more when lined up, 50% by chance |

## The rest of the folder

`fastfuncstuff/surface/folder.py`.

| Part | Source |
|---|---|
| What each file holds, its label numbers and value ranges | Read from finished subject folders and FreeSurfer's public colour tables |
| Whole-brain measures (BrainSeg, SupraTentorial and so on) | Which labels each one adds up was worked out from the tables of four finished folders, whose numbers it gives to the last digit |
| BrainSegVol and SupraTentorialVol | About 0.8 of FreeSurfer 8's: its label volume also holds some 300 ml of fluid around the brain (24), ours does not. The measures without ventricles leave that fluid out, and agree |
| Known limits of the volumes, from 11 people against FreeSurfer 8 | Ventricles with choroid plexus 1.1-2.2 times its volume; inferior horns Dice 0.2-0.7; hippocampus Dice 0.5-0.8; amygdala 0.7-0.9 of its volume. Cortex 0.92-1.02, white matter 0.95-0.98 |
| Voxels inside a surface | `voxelize.py` (winding number) |
| Region of a voxel | Nearest labelled vertex; white matter up to 5 mm from cortex, the default stated in `mri_aparc2aseg`'s help |
| Callosum in five parts of equal length along its long axis | Read from finished folders |
| Transform to MNI305 space from the same folds on both brains | Own idea; least squares over all vertices |
| Head size as a constant over the determinant of that transform | Buckner et al. 2004; the constant is the product of the two in every finished folder |
| DKT regions | FreeSurfer's own `mris_ca_label`, run from the user's install |
