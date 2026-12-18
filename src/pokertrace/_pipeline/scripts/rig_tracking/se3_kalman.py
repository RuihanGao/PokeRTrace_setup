"""Phase 7 (2026-08-24): a genuinely coupled SE(3) Kalman filter, per the
user's explicit choice (over rig_kalman.py's decoupled quaternion+translation
filter) and _doc/multicamera_apriltag_pose_fusion_and_smoothing.md Section 2's
"SE(3) Kalman/RTS smoother" option.

State: one nominal pose (R, t) plus a 6-DOF body twist velocity
v = [rho_dot(3), phi_dot(3)], with a SINGLE 12x12 covariance over the error
state [xi(6) pose error, delta_v(6) velocity error] -- unlike rig_kalman.py,
rotation and translation share one state/covariance, so any cross-correlation
between them is represented instead of assumed zero.

Error-state convention: RIGHT (body-frame) perturbation, T_true = T_nominal .
Exp(xi) -- not left (T_true = Exp(xi) . T_nominal). This choice matters
concretely, not just stylistically: with a LEFT perturbation, a pure rotation
correction R_delta still moves t via `t_new = R_delta @ t_pred + t_delta`,
proportional to ||t_pred|| -- for this rig (~0.5-0.7m from the world origin),
even the median few-tenths-of-a-degree rotation jitter this project's joint
multi-camera fusion still has (Phase 7) showed up as a ~1mm+ contamination of
an otherwise ~0.03-0.07mm-precise translation estimate, confirmed both
analytically and by reprocessing real recorded sessions. A RIGHT perturbation
has no such lever arm: t_new = t_pred + R_pred @ t_delta, and t_delta =
so3_left_jacobian(phi) @ rho is exactly zero whenever rho=0, for ANY phi --
a rotation-only correction cannot move t at all, regardless of distance from
the origin. (An earlier left-perturbation version of this module was used,
found to have this issue against real data, and replaced -- kept in git
history, not as dead code here.)

"Reset" EKF convention (same pattern rig_kalman.py already uses per-component,
unified here into one 12-dim system): at the start of each predict/update call
the error state is [0, v_prev]; after predicting, the propagated correction is
folded into the nominal pose (T_pred = T_prev . Exp(xi_pred)) and the state is
re-centered to [0, v_pred] before the measurement update -- keeps every step's
linearization close to the current estimate instead of tracking a growing raw
offset.

Not an exact Lie-group (invariant) EKF: the transition matrix is the same
simple block-constant-velocity form rig_kalman.py already uses
([[I, dt*I],[0, I]]), without an adjoint-transport correction term. That is a
standard, documented first-order approximation valid when the per-step
rotation increment is small (true at this rig's ~10-30Hz capture rate) --
exactly the same simplification rig_kalman.py's own per-component filter
already makes, just carried over to the coupled 12-dim state.
"""
import time as _time

import numpy as np

import rig_geometry as rg
from joint_pose_fusion import apply_right_perturbation, se3_log
from rig_kalman import _cv_measurement, _cv_transition, _kf_predict, _kf_update

DEFAULT_JUMP_THRESHOLD_DEG = 90.0


class SE3PoseKalmanFilter:
    """`.update(R, t, now=None) -> (R, t)`, `.reset()` -- interface mirrors
    rig_kalman.RigPoseKalmanFilter. `.predict_only(now=None) -> (R, t)`
    advances the filter with no measurement, for a gap frame. Optional
    `record_history=True` captures, per call, {'F', 'P_pred', 'P_post',
    'R_post', 't_post', 'v_post', 'jump_rejected'} in `self.history` -- 'F'/
    'P_pred' are None on the very first call (no predict step yet);
    'jump_rejected' is None for a `predict_only` step (not applicable, no
    measurement to accept/reject). Consumed by se3_rts_smooth's backward pass.
    """

    def __init__(self,
                 process_noise_pos=1e-5, process_noise_rot=1e-4,
                 process_noise_vel_lin=1e-2, process_noise_vel_ang=1.0,
                 measurement_noise_pos=1e-4, measurement_noise_rot=0.12,
                 jump_threshold_deg=DEFAULT_JUMP_THRESHOLD_DEG,
                 initial_vel_lin_var=1.0, initial_vel_ang_var=1.0,
                 min_dt=1e-3, record_history=False):
        self.process_noise_pos = process_noise_pos
        self.process_noise_rot = process_noise_rot
        self.process_noise_vel_lin = process_noise_vel_lin
        self.process_noise_vel_ang = process_noise_vel_ang
        self.measurement_noise_pos = measurement_noise_pos
        self.measurement_noise_rot = measurement_noise_rot
        self.jump_threshold_rad = np.radians(jump_threshold_deg)
        self.initial_vel_lin_var = initial_vel_lin_var
        self.initial_vel_ang_var = initial_vel_ang_var
        self.min_dt = min_dt
        self.record_history = record_history
        self.reset()

    def reset(self):
        self._R = None
        self._t = None
        self._v = None
        self._P = None
        self._last_time = None
        self.num_jumps_rejected = 0
        self.history = []

    def _process_noise_diag(self):
        return np.array([self.process_noise_pos] * 3 + [self.process_noise_rot] * 3
                         + [self.process_noise_vel_lin] * 3 + [self.process_noise_vel_ang] * 3)

    def _predict(self, dt):
        F = _cv_transition(dt, n=6)
        Q = np.diag(self._process_noise_diag()) * dt
        x = np.concatenate([np.zeros(6), self._v])
        x_pred, P_pred = _kf_predict(x, self._P, F, Q)
        R_pred, t_pred = apply_right_perturbation(self._R, self._t, x_pred[:6])
        v_pred = x_pred[6:]
        return F, P_pred, R_pred, t_pred, v_pred

    def _append_history(self, F, P_pred, jump_rejected):
        if not self.record_history:
            return
        self.history.append({
            'F': None if F is None else F.copy(),
            'P_pred': None if P_pred is None else P_pred.copy(),
            'P_post': self._P.copy(), 'R_post': self._R.copy(), 't_post': self._t.copy(),
            'v_post': self._v.copy(), 'jump_rejected': jump_rejected,
        })

    def update(self, R, t, now=None):
        R = np.asarray(R, dtype=float)
        t = np.asarray(t, dtype=float)
        now = _time.time() if now is None else now

        if self._R is None:
            self._R, self._t = R.copy(), t.copy()
            self._v = np.zeros(6)
            self._P = np.diag([self.measurement_noise_pos] * 3 + [self.measurement_noise_rot] * 3
                               + [self.initial_vel_lin_var] * 3 + [self.initial_vel_ang_var] * 3)
            self._last_time = now
            self._append_history(None, None, False)
            return self._R, self._t

        dt = max(now - self._last_time, self.min_dt)
        self._last_time = now
        F, P_pred, R_pred, t_pred, v_pred = self._predict(dt)

        # Right-convention innovation: xi such that T_meas = T_pred . Exp(xi),
        # i.e. Exp(xi) = T_pred^{-1} . T_meas.
        R_innov, t_innov = rg.compose_poses(*rg.invert_pose(R_pred, t_pred), R, t)
        xi_meas = se3_log(R_innov, t_innov)

        jump_rejected = bool(np.linalg.norm(xi_meas[3:]) > self.jump_threshold_rad)
        if jump_rejected:
            self.num_jumps_rejected += 1
            self._R, self._t, self._v, self._P = R_pred, t_pred, v_pred, P_pred
        else:
            H = _cv_measurement(n=6)
            R_meas = np.diag([self.measurement_noise_pos] * 3 + [self.measurement_noise_rot] * 3)
            x_pred_reset = np.concatenate([np.zeros(6), v_pred])
            dx, P_post = _kf_update(x_pred_reset, P_pred, xi_meas, H, R_meas)
            self._R, self._t = apply_right_perturbation(R_pred, t_pred, dx[:6])
            self._v = dx[6:]
            self._P = P_post

        self._append_history(F, P_pred, jump_rejected)
        return self._R, self._t

    def predict_only(self, now=None):
        now = _time.time() if now is None else now
        if self._R is None:
            raise ValueError("predict_only: no prior state -- call update() at least once first")
        dt = max(now - self._last_time, self.min_dt)
        self._last_time = now
        F, P_pred, R_pred, t_pred, v_pred = self._predict(dt)
        self._R, self._t, self._v, self._P = R_pred, t_pred, v_pred, P_pred
        self._append_history(F, P_pred, None)
        return self._R, self._t
