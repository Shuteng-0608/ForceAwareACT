"""Pointwise physical-unit force preprocessing shared by training and inference."""

import numpy as np


def apply_force_deadband(values, thresholds=None):
    """Zero both signs inside inclusive per-axis deadbands, preserving larger values.

    No bias subtraction, amplitude shrinkage, filtering, or mask changes. Inputs
    are never mutated. Apply before normalization and before model float32 casts.
    A zero threshold disables suppression of nonzero readings on that channel.
    Nonfinite invalid samples are preserved for the existing validity masks.
    """
    data = np.asarray(values)
    if thresholds is None:
        return data
    limits = np.asarray(thresholds, dtype=np.float64)
    if (data.ndim < 1 or limits.shape != (data.shape[-1],)
            or not np.isfinite(limits).all() or np.any(limits < 0)):
        raise ValueError("deadband thresholds must match force channels and be finite nonnegative")
    return np.where(np.abs(data.astype(np.float64)) <= limits, np.zeros((), dtype=data.dtype), data)
