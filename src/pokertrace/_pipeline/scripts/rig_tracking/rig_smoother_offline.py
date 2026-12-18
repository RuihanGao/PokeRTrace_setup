"""Phase 7 (2026-08-24): offline (non-causal) SE(3) RTS smoothing over
se3_kalman.SE3PoseKalmanFilter's forward-pass history, per
_doc/multicamera_apriltag_pose_fusion_and_smoothing.md Section 2 (the "SE(3)
Kalman/RTS smoother" option, chosen over batch trajectory optimization).

Standard Rauch-Tung-Striebel backward recursion, applied directly to the
filter's 12-dim coupled [pose-error, velocity-error] state -- because the
filter's own error-state convention already re-centers to [0, v_post] at every
step's *end* (see se3_kalman's module docstring), the same linear-Gaussian RTS
algebra used for an ordinary state-space model applies here unmodified; the
only SE(3)-specific step is composing the final smoothed 6-dim pose-error
correction back onto each step's own posterior nominal pose via
apply_right_perturbation (matching se3_kalman.py's body-frame convention),
once, after the backward pass finishes.

Gap frames (recorded via SE3PoseKalmanFilter.predict_only, no measurement) are
not a special case: they enter the history with posterior=prediction, and the
backward recursion pulls them toward their neighbors' trend exactly like any
other step -- non-causal gap interpolation falls directly out of the RTS math,
no separate interpolation routine needed.
"""
import numpy as np

import rig_geometry as rg
from joint_pose_fusion import apply_right_perturbation, se3_log
from se3_kalman import SE3PoseKalmanFilter


def _nominal_gauge_shift(R_k, t_k, R_k1, t_k1):
    """The forward filter re-centers its error state to zero at every step's
    OWN posterior nominal pose (R_post_k, t_post_k) -- so x_post_k and
    x_post_{k+1} are each expressed relative to a DIFFERENT, data-dependent
    reference point, not a shared absolute frame. The standard RTS formula
    (x_smooth_k = x_post_k + C_k(x_smooth_{k+1} - x_pred_{k+1})) implicitly
    assumes x_smooth_{k+1} and x_pred_{k+1} are expressed in the SAME frame;
    here they are not, by exactly this per-step "gauge shift" -- the pose part
    of nominal_{k+1} expressed relative to nominal_k's own tangent frame.
    Re-deriving the recursion in terms of the two steps' *absolute* posterior
    poses (both equal to their own nominal, since the reset convention keeps
    the pose part of every x_post at exactly zero) shows the standard formula
    needs this term added back in before subtracting x_pred_next -- confirmed
    against a from-scratch 1D toy KF+RTS with the same reset convention: the
    naive (un-shifted) formula made the smoothed estimate WORSE than the
    forward-only filter (RMSE ~2x worse), which is impossible for a correctly
    implemented linear-Gaussian RTS smoother and is what caught this bug.
    The velocity part of the state has no such reference point (v is tracked
    as an absolute quantity, never reset), so its gauge shift is always zero.

    Right-convention gauge shift: nominal_{k+1} expressed in nominal_k's OWN
    body frame is Exp(gauge_shift) = T_k^{-1} . T_{k+1} (matches
    se3_kalman.py's T_pred . Exp(xi) convention -- must stay consistent with
    whichever perturbation side the forward filter uses, or this cancels
    incorrectly).
    """
    R_rel, t_rel = rg.compose_poses(*rg.invert_pose(R_k, t_k), R_k1, t_k1)
    return np.concatenate([se3_log(R_rel, t_rel), np.zeros(6)])


def se3_rts_smooth(history):
    """RTS-smooth a se3_kalman.SE3PoseKalmanFilter.history list (built with
    record_history=True). Returns a list of (R_smooth, t_smooth, v_smooth), one
    per history entry, same length and order as `history`.
    """
    n = len(history)
    if n == 0:
        return []

    x_post = [np.concatenate([np.zeros(6), h['v_post']]) for h in history]
    P_post = [h['P_post'] for h in history]

    x_smooth = [None] * n
    P_smooth = [None] * n
    x_smooth[-1] = x_post[-1]
    P_smooth[-1] = P_post[-1]

    for k in range(n - 2, -1, -1):
        F_next = history[k + 1]['F']
        P_pred_next = history[k + 1]['P_pred']
        x_pred_next = F_next @ x_post[k]
        gauge_shift = _nominal_gauge_shift(history[k]['R_post'], history[k]['t_post'],
                                            history[k + 1]['R_post'], history[k + 1]['t_post'])

        C_k = P_post[k] @ F_next.T @ np.linalg.inv(P_pred_next)
        x_smooth[k] = x_post[k] + C_k @ (x_smooth[k + 1] + gauge_shift - x_pred_next)
        P_smooth[k] = P_post[k] + C_k @ (P_smooth[k + 1] - P_pred_next) @ C_k.T

    result = []
    for k in range(n):
        R_smooth, t_smooth = apply_right_perturbation(
            history[k]['R_post'], history[k]['t_post'], x_smooth[k][:6])
        v_smooth = x_smooth[k][6:]
        result.append((R_smooth, t_smooth, v_smooth))
    return result


def online_and_smoothed_session(measurements, timestamps, filter_kwargs=None):
    """Run the forward SE3PoseKalmanFilter over a whole session (measurements[i]
    is (R, t) or None for a gap frame), returning BOTH the online (causal,
    forward-only) trajectory and the offline RTS-smoothed one -- for comparing
    lag/accuracy between the two (Phase 7 breakpoint).

    Frames before the filter has seen its first measurement contribute no
    filter step at all (nothing to predict from) and come back as None in
    both outputs. Every other frame -- whether a real measurement or a gap
    bridged via predict_only -- gets an entry in both.

    Returns (online, smoothed), each a list the same length as `measurements`:
    (R, t) or None.
    """
    kf = SE3PoseKalmanFilter(record_history=True, **(filter_kwargs or {}))

    history_frame_indices = []
    online_by_hist_idx = []
    for i, (meas, now) in enumerate(zip(measurements, timestamps)):
        if meas is not None:
            R_out, t_out = kf.update(meas[0], meas[1], now=now)
            history_frame_indices.append(i)
            online_by_hist_idx.append((R_out, t_out))
        elif kf.history:
            R_out, t_out = kf.predict_only(now=now)
            history_frame_indices.append(i)
            online_by_hist_idx.append((R_out, t_out))
        # else: leading gap, filter has no prior state yet -- nothing to record.

    smoothed_history = se3_rts_smooth(kf.history)

    online = [None] * len(measurements)
    smoothed = [None] * len(measurements)
    for hist_idx, frame_idx in enumerate(history_frame_indices):
        online[frame_idx] = online_by_hist_idx[hist_idx]
        R_s, t_s, _ = smoothed_history[hist_idx]
        smoothed[frame_idx] = (R_s, t_s)
    return online, smoothed


def rts_smooth_session(measurements, timestamps, filter_kwargs=None):
    """Run the forward SE3PoseKalmanFilter over a whole session followed by
    the RTS backward pass -- see online_and_smoothed_session for the shared
    implementation. Returns just the smoothed trajectory, a list the same
    length as `measurements`: (R_smooth, t_smooth) or None.
    """
    _, smoothed = online_and_smoothed_session(measurements, timestamps, filter_kwargs)
    return smoothed
