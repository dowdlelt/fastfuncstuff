#!/bin/bash
# Everything, on an idle machine: speed alone first, then two jobs of five threads each.
# usage: run_all.sh OUTDIR PARENTS_LIST RUNS_LIST   (one path per line; finished parts are kept)
set -u
out=$1 parents=$2 runs=$3
cd "$(dirname "$0")" || exit 1
root=$(cd ../.. && pwd)
export FFS_DAEMON=0 PYTHONPATH=$root out
py=${PYTHON:-python}; export py
mkdir -p "$out"
[ -s "$out/speed.tsv" ] || $py speed.py "$out/speed.tsv" > "$out/speed.log" 2>&1
export FFS_NUM_THREADS=5 OMP_NUM_THREADS=5 VECLIB_MAXIMUM_THREADS=5
[ -s "$out/blur.tsv" ] || $py blur_meter.py "$out/blur.tsv" > "$out/blur.log" 2>&1
part() {
  n=$(basename "$2" | sed 's/\.nii.*//')
  [ -s "$out/$1_$n.tsv" ] && return
  if [ "$1" = sim ]; then $py sim_motion.py "$2" "$out/tmp_$n.tsv"; else $py real_runs.py "$out/tmp_$n.tsv" "$2"; fi > "$out/$1_$n.log" 2>&1
  [ -s "$out/tmp_$n.tsv" ] && mv "$out/tmp_$n.tsv" "$out/$1_$n.tsv"
}
export -f part
tr '\n' '\0' < "$parents" | xargs -0 -n 1 -P 2 bash -c 'part sim "$0"'
tr '\n' '\0' < "$runs" | xargs -0 -n 1 -P 2 bash -c 'part real "$0"'
grep -l -E "FAILED|SKIPPED|Traceback" "$out"/*.log
$py summarize.py "$out" > "$out/summary.txt" 2>&1
echo finished
