"""Default censoring thresholds shared by ``ffs_autoproc`` and ``processing.censor``.

Kept free of PyTorch and NumPy so CLI parsers (like ``ffs_autoproc``) can read
the defaults without paying the ~550 ms ``import torch`` cost.
"""

from __future__ import annotations

# afni_proc.py's documented values for a bare -censor_motion / -censor_outliers
# are task-dependent (0.2-0.3, 0.05-0.1); these are the ffs defaults, chosen to
# catch real events without eating a run.
DEFAULT_MOTION_LIMIT = 0.5
DEFAULT_OUTLIER_LIMIT = 0.1
# Power et al. 2012: rotations become arc length on a 50 mm sphere.
FD_HEAD_RADIUS_MM = 50.0
