# Where the handle-removal method comes from

`fastfuncstuff/surface/handles.py` and `crossing.py`. Written from published papers and measurements.
FreeSurfer's source, scripts and Python packages, and ports of them, were not opened.
FreeSurfer was used only through its output files, its run logs and its programs.

| Part | Source |
|---|---|
| Handles counted by the Euler number, V - E + F = 2 - 2g | Fischl, Liu & Dale 2001, section I |
| Removing a handle by cutting along a non-separating loop and sealing both sides | Guskov & Wood 2001, as described in Segonne, Pacheco & Fischl 2007, section IV |
| The same operation cuts a bridge or fills a hole, depending on the loop | Segonne et al. 2007, section IV and Fig. 5 |
| Loops from a shortest-path tree and a spanning tree of the dual that avoids it | Erickson & Whittlesey 2005 (greedy homotopy generators); from memory of the paper, not re-read |
| Naming a loop's homology class by bits on edges, XORed along the loop | Standard Z2 homology (crossings with a dual cycle basis); the arrangement here is our own |
| Compatible loops = disjoint and linearly independent in homology | Own idea, from the same standard result |
| Heap Dijkstra; loops grown from many seeds, near-uniformly spread | Segonne et al. 2007, sections IV-A and IV-E (they grow fronts of triangles) |
| Choosing by white and grey intensity inside and outside, estimated from intact surface nearby | Segonne, Grimson & Fischl 2005, section 2.3 D; Segonne et al. 2007, section IV-C |
| Scoring a loop by the tissue on the disk that would seal it, before any surgery | Own idea; replaces scoring each finished surface, which both papers name as the slow part |
| Seal made of a disk with its own inner points, then relaxed towards neighbour means | Segonne et al. 2007, section IV-B; the concentric rings are our own |
| Smoothing that does not shrink: a step in, a larger step back | Taubin 1995; from memory of the paper, not re-read |
| Holding each vertex near its voxel while smoothing | Gibson 1998 (constrained elastic surface nets); from memory; a distance limit here, not a box |
| Everything in `surface/crossing.py` (crossing test, moves that cannot cross) | Written by another session, clean_mac, which names as sources Dale, Fischl & Sereno 1999, section 2.7 (cell table, shortened moves) and its own ideas (the rest) |

`fastfuncstuff/surface/place.py` was written by the clean_mac session and is used unchanged. Its
docstring names its papers (Dale, Fischl & Sereno 1999, section 2.7; Fischl & Dale 2000, Methods).
The origin of its constants is in that session's own SOURCES.md, still to be merged here.

## Taking off arteries and optic nerves

`fastfuncstuff/surface/tubes.py`. Written from our own ideas and standard graph results; no paper or
program for this step was read. It uses the segmentation file (aseg) only as labels.

| Part | Source |
|---|---|
| Short loops from a shortest-path tree, each closed by one edge | As for the handles above |
| Area behind a loop as a flow summed over its edges (areas sent along a tree of triangles to one drain) | Standard planar-graph fact (a flow with one drain; the discrete divergence theorem); the use here is our own |
| Gain of a cut: area outside the brain, less brain, less the disk the loop could span | Own idea |
| Cut, seal and relax | `handles.py`, unchanged |

| Constant | Value | Why |
|---|---|---|
| `max_loop_mm` | 25 | own choice; the longest neck cut so far was 22.5 mm |
| `root_spacing_mm` | 1.5 | as for the handles |
| `inside_mm` | 0.5 | own choice: inside even a 2 mm artery |
| `brain_weight`, `neck`, `min_gain_mm2` | 2, 2, 10 | own choice; first values tried, not tuned |
| labels outside the brain | 0, 24, 30, 62, 85 | nothing, CSF, vessels, optic chiasm in the aseg label table |

## Even triangles

`fastfuncstuff/surface/retriangulate.py`.

| Part | Source |
|---|---|
| Split long edges, merge short ones, flip towards six neighbours, slide in the tangent plane, project back | Botsch & Kobbelt 2004, "A remeshing approach to multiresolution modeling"; from memory of the paper, not re-read |
| Edge limits 4/3 and 4/5 of the wanted length | The same paper, from memory |
| Merging only where the two ends share exactly two neighbours | Standard link condition for edge collapse; from memory |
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
| Triangle size as seen from the centre, direction into a hole, step of 1.7 with halving, passes per level | own choice; step and passes compared on one hemisphere and a ball |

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
