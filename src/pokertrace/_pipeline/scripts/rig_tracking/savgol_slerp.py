"""Phase 7 comparison baseline (2026-08-24): a numpy-only Savitzky-Golay +
SLERP-style smoother, per the plan's comparison list (raw / EMA / online KF /
offline RTS / Savitzky-Golay+SLERP). No scipy dependency, matching this
package's existing convention (pose_metrics.py).

Translation: a local (sliding-window) least-squares polynomial fit, evaluated
at the window center -- the same thing scipy.signal.savgol_filter does
internally, just without the scipy dependency.

Rotation: the equivalent in the tangent space at the window's own center pose
(not a fixed global reference, and NOT independent per-axis Euler smoothing --
see this project's _doc/multicamera_apriltag_pose_fusion_and_smoothing.md's
explicit warning against that): every neighboring rotation is expressed as a
so3_log rotation vector RELATIVE TO the center pose, polynomial-fit in that
local tangent space, then mapped back via so3_exp. Centering on the window's
own pose keeps every log-map small/well-conditioned regardless of the
window's absolute orientation.
"""
import numpy as np

from joint_pose_fusion import so3_exp, so3_log


def _local_polyfit_eval(xs, ys, eval_x, polyorder):
    A = np.vander(xs, N=polyorder + 1, increasing=True)
    coeffs, *_ = np.linalg.lstsq(A, ys, rcond=None)
    basis = np.array([eval_x ** p for p in range(polyorder + 1)])
    return basis @ coeffs


def savgol_slerp_smooth(measurements, window=15, polyorder=2):
    """measurements: list of (R, t) or None (gap). Returns a same-length list
    of (R_smooth, t_smooth) or None -- gap frames stay None (no motion model
    to interpolate through them, unlike rig_smoother_offline's RTS pass).
    """
    n = len(measurements)
    half = window // 2
    result = [None] * n

    for i in range(n):
        if measurements[i] is None:
            continue
        R_center, t_center = measurements[i]
        lo, hi = max(0, i - half), min(n, i + half + 1)

        xs, ts, phis = [], [], []
        for j in range(lo, hi):
            if measurements[j] is None:
                continue
            R_j, t_j = measurements[j]
            xs.append(float(j - i))
            ts.append(t_j)
            phis.append(so3_log(R_center.T @ R_j))
        xs = np.array(xs)
        ts = np.array(ts)
        phis = np.array(phis)

        order = min(polyorder, len(xs) - 1)
        if order < 0:
            result[i] = (R_center, t_center)
            continue

        t_smooth = _local_polyfit_eval(xs, ts, 0.0, order)
        phi_smooth = _local_polyfit_eval(xs, phis, 0.0, order)
        R_smooth = R_center @ so3_exp(phi_smooth)
        result[i] = (R_smooth, t_smooth)

    return result
