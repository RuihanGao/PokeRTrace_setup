"""Compute at-rest baseline mean/std per taxel/axis, and flag drift against a reference sample.

Used by Phase 3's log_baseline.py to validate the sensor's factory calibration is still valid
without touching the sensor.
"""
import numpy as np

TAXEL_COUNT = 4
AXES_PER_TAXEL = 3


def compute_baseline_stats(samples):
    """samples: (N, 4, 3) float array of force readings over time.

    Returns {"mean": (4,3), "std": (4,3)} per-taxel, per-axis.
    """
    samples = np.asarray(samples)
    if samples.ndim != 3 or samples.shape[1:] != (TAXEL_COUNT, AXES_PER_TAXEL):
        raise ValueError(f"expected samples shaped (N, {TAXEL_COUNT}, {AXES_PER_TAXEL}), "
                          f"got {samples.shape}")
    if samples.shape[0] == 0:
        raise ValueError("need at least one sample to compute baseline stats")
    return {"mean": samples.mean(axis=0), "std": samples.std(axis=0)}


def compare_to_reference(mean, reference, tolerance):
    """Flag (taxel, axis) entries where |mean - reference| exceeds tolerance.

    Returns a (4, 3) bool array, True where the measured mean has drifted from the reference.
    """
    return np.abs(mean - reference) > tolerance
