#!/usr/bin/env bash
# run_analyzeprf.sh DRIVER.m IN.mat OUT.mat
#
# The pyrf check's reference command. Every path is its own argument so the reference
# store hashes the driver and the input by content (a single `matlab -batch` string would
# hide them). The worker count and the MATLAB binary come from the environment, so the
# store key is the same on every host:
#   FFS_PRF_WORKERS  parpool size (default: physical cores)
#   FFS_MATLAB       MATLAB binary (default: matlab on PATH, else R2025a's)
set -euo pipefail
driver_dir=$(cd "$(dirname "$1")" && pwd)
driver=$(basename "$1" .m)
matlab=${FFS_MATLAB:-$(command -v matlab || echo /usr/local/MATLAB/R2025a/bin/matlab)}
workers=${FFS_PRF_WORKERS:-$(lscpu -p=Core,Socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)}
[ "$workers" -gt 0 ] 2>/dev/null || workers=$(sysctl -n hw.physicalcpu 2>/dev/null || echo 4)
in=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
out=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
exec "$matlab" -batch "addpath('$driver_dir'); $driver('$in', '$out', $workers)"
