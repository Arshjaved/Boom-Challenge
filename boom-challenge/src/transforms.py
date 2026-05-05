"""
Per-target output transforms.

Different ejecta outcomes live on different scales / supports:
  - P80, R95, R50_fines, R50_oversize  : positive, heavy tailed → log
  - fines_frac, oversize_frac          : in [0, 1]               → logit (clipped)

We train models in transformed space and invert at predict time.
"""

import numpy as np

EPS_FRAC = 1e-4    # keep logit numerically stable

LOG_TARGETS  = ["P80", "R95", "R50_fines", "R50_oversize"]
LOGIT_TARGETS = ["fines_frac", "oversize_frac"]


def forward(y, target):
    y = np.asarray(y, dtype=float)
    if target in LOG_TARGETS:
        return np.log(np.maximum(y, 1e-9))
    if target in LOGIT_TARGETS:
        y = np.clip(y, EPS_FRAC, 1.0 - EPS_FRAC)
        return np.log(y / (1.0 - y))
    return y


def inverse(z, target):
    z = np.asarray(z, dtype=float)
    if target in LOG_TARGETS:
        return np.exp(z)
    if target in LOGIT_TARGETS:
        return 1.0 / (1.0 + np.exp(-z))
    return z
