# Where the handle-removal method comes from

`fastfuncstuff/surface/handles.py`. Written from published papers and measurements.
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
| Crossing triangles found through a spatial lookup table | Fischl et al. 2001, section II-C; Segonne et al. 2007, section IV-B |
| Edge-through-triangle test by signed volumes | Standard computational geometry |

## Constants

All were chosen by judgement and tried on three people. None has been tuned in a sweep.

| Constant | Value | Why |
|---|---|---|
| `region_mm` | 8 | own choice: keeps tissue statistics off the defect |
| `search_mm`, `root_spacing_mm`, `loops_per_root` | 4, 1.5, 24 | own choice, for speed |
| `max_loop_mm` | 60 | own choice; the longest loop used so far was 25 mm |
| `area_weight` | 0.1 | own choice: breaks ties towards the smaller change |
| `relax_mm`, `relax_iterations` | 2, 30 | 3 mm and 100 visibly shaved corners off intact surface near a cut |
| `tissue_mm` | 1 | own choice: about one voxel to each side |
| nearest 3000 vertices, 10 mm cells, 0.5 mm samples | | own choice |
