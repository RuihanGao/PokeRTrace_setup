"""Phase 8: 6-DOF constant-velocity Kalman-filter smoothing for the fused rig
pose, as a drop-in alternative to rig_fusion.TemporalSmoother's single-pole
EMA (`--smoother kalman` in rig_fusion_live.py).

Design, per the plan's quantify-before-designing step (2026-08-12, run
against data/phase6_breakpoint/manifest.jsonl): translation deltas are small
(~1cm/frame) but rotation deltas are large (median ~20deg/frame at ~10Hz,
with ~1% of frame-to-frame pairs exceeding 90deg -- axis-flip-class jumps,
not continuous noise). The user resolved the plan's design-decision bullet
in favor of a full 6-DOF filter (not translation-only), with an explicit
jump-rejection gate ahead of the rotation KF's measurement update, since a
constant-velocity KF alone smooths continuous noise but would either lag
behind or actively fight a genuine outlier.

Translation: textbook constant-velocity KF, state [position(3), velocity(3)].

Rotation: a multiplicative (error-state) EKF -- nominal quaternion `q` +
angular velocity `omega`, with a 6-state covariance over
[delta_theta(3), omega(3)]. Standard technique for attitude estimation
(avoids quaternion double-cover/normalization issues a naive additive KF on
raw quaternion components would have). Before folding a new measurement in,
the innovation (the rotation-vector residual between predicted and measured
orientation) is checked against `jump_threshold_deg`; if it exceeds that,
the measurement is treated as an outlier and only the predict step is kept
(see `.num_jumps_rejected`).

Default noise constants below are starting points informed by the quantify
step's delta statistics, not a tuned result -- Phase 8's live breakpoint
(ema vs. kalman on the physical rig) is where they get validated/adjusted.
"""
import numpy as np
import tf.transformations as tft

DEFAULT_JUMP_THRESHOLD_DEG = 90.0


def quaternion_from_rotation_matrix(R):
    M = np.eye(4)
    M[:3, :3] = R
    return tft.quaternion_from_matrix(M)


def rotation_matrix_from_quaternion(q):
    return tft.quaternion_matrix(q)[:3, :3]


def rotvec_from_quaternion(q):
    """Log map: unit quaternion [x, y, z, w] -> rotation vector (rad), the
    axis scaled by the rotation angle. Picks the shortest-arc representation
    (angle in [0, pi]) by flipping to the positive-scalar hemisphere first."""
    q = np.asarray(q, dtype=float)
    if q[3] < 0:
        q = -q
    v, w = q[:3], q[3]
    norm_v = np.linalg.norm(v)
    if norm_v < 1e-12:
        return np.zeros(3)
    angle = 2.0 * np.arctan2(norm_v, w)
    return angle * (v / norm_v)


def quaternion_from_rotvec(rotvec):
    """Exp map: rotation vector (rad) -> unit quaternion [x, y, z, w]."""
    rotvec = np.asarray(rotvec, dtype=float)
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return tft.quaternion_about_axis(angle, rotvec / angle)


def _cv_transition(dt, n=3):
    I, Z = np.eye(n), np.zeros((n, n))
    return np.block([[I, dt * I], [Z, I]])


def _cv_measurement(n=3):
    return np.hstack([np.eye(n), np.zeros((n, n))])


def _kf_predict(x, P, F, Q):
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


def _kf_update(x_pred, P_pred, innovation, H, R_meas):
    S = H @ P_pred @ H.T + R_meas
    K = P_pred @ H.T @ np.linalg.inv(S)
    x_new = x_pred + K @ innovation
    P_new = (np.eye(len(x_pred)) - K @ H) @ P_pred
    return x_new, P_new


class RigPoseKalmanFilter:
    """Interface mirrors rig_fusion.TemporalSmoother: `.update(R, t) ->
    (R, t)`, `.reset()` -- a drop-in alternative for rig_fusion_live.py's
    `--smoother` choice. `now` is an optional explicit timestamp (seconds)
    for the elapsed-time calculation, defaulting to `time.time()`; tests
    pass it explicitly for deterministic, controlled dt sequences (same
    precedent as rig_fusion_live.should_record's `now` parameter)."""

    def __init__(self,
                 process_noise_pos=1e-5, process_noise_vel=1e-2,
                 measurement_noise_pos=1e-4,
                 process_noise_theta=1e-4, process_noise_omega=1.0,
                 measurement_noise_theta=0.12,
                 jump_threshold_deg=DEFAULT_JUMP_THRESHOLD_DEG,
                 initial_velocity_var=1.0, initial_omega_var=1.0,
                 min_dt=1e-3):
        self.process_noise_pos = process_noise_pos
        self.process_noise_vel = process_noise_vel
        self.measurement_noise_pos = measurement_noise_pos
        self.process_noise_theta = process_noise_theta
        self.process_noise_omega = process_noise_omega
        self.measurement_noise_theta = measurement_noise_theta
        self.jump_threshold_rad = np.radians(jump_threshold_deg)
        self.initial_velocity_var = initial_velocity_var
        self.initial_omega_var = initial_omega_var
        self.min_dt = min_dt
        self.num_jumps_rejected = 0
        self.reset()

    def reset(self):
        self._t = None
        self._v = None
        self._P_t = None
        self._q = None
        self._omega = None
        self._P_r = None
        self._last_time = None
        self.num_jumps_rejected = 0

    def update(self, R, t, now=None):
        import time as _time
        R = np.asarray(R, dtype=float)
        t = np.asarray(t, dtype=float)
        now = _time.time() if now is None else now

        if self._t is None:
            self._t, self._v = t.copy(), np.zeros(3)
            self._P_t = np.diag([self.measurement_noise_pos] * 3 +
                                 [self.initial_velocity_var] * 3)
            self._q = quaternion_from_rotation_matrix(R)
            self._omega = np.zeros(3)
            self._P_r = np.diag([self.measurement_noise_theta] * 3 +
                                 [self.initial_omega_var] * 3)
            self._last_time = now
            return R, t

        dt = max(now - self._last_time, self.min_dt)
        self._last_time = now

        t_out = self._update_translation(t, dt)
        R_out = self._update_rotation(R, dt)
        return R_out, t_out

    def _update_translation(self, t, dt):
        F = _cv_transition(dt)
        Q = np.diag([self.process_noise_pos] * 3 +
                     [self.process_noise_vel] * 3) * dt
        H = _cv_measurement()
        R_meas = np.diag([self.measurement_noise_pos] * 3)

        x = np.concatenate([self._t, self._v])
        x_pred, P_pred = _kf_predict(x, self._P_t, F, Q)
        innovation = t - H @ x_pred
        x_new, self._P_t = _kf_update(x_pred, P_pred, innovation, H, R_meas)
        self._t, self._v = x_new[:3], x_new[3:]
        return self._t

    def _update_rotation(self, R, dt):
        F = _cv_transition(dt)
        Q = np.diag([self.process_noise_theta] * 3 +
                     [self.process_noise_omega] * 3) * dt
        H = _cv_measurement()
        R_meas = np.diag([self.measurement_noise_theta] * 3)

        x = np.concatenate([np.zeros(3), self._omega])
        x_pred, P_pred = _kf_predict(x, self._P_r, F, Q)
        q_pred = tft.quaternion_multiply(
            self._q, quaternion_from_rotvec(x_pred[:3]))
        omega_pred = x_pred[3:]

        q_meas = quaternion_from_rotation_matrix(R)
        if np.dot(q_pred, q_meas) < 0:
            q_meas = -q_meas
        q_err = tft.quaternion_multiply(tft.quaternion_inverse(q_pred), q_meas)
        rotvec_err = rotvec_from_quaternion(q_err)

        if np.linalg.norm(rotvec_err) > self.jump_threshold_rad:
            self.num_jumps_rejected += 1
            self._q, self._omega, self._P_r = q_pred, omega_pred, P_pred
            return rotation_matrix_from_quaternion(self._q)

        x_pred_reset = np.concatenate([np.zeros(3), omega_pred])
        dx, self._P_r = _kf_update(x_pred_reset, P_pred, rotvec_err, H, R_meas)
        self._q = tft.quaternion_multiply(q_pred, quaternion_from_rotvec(dx[:3]))
        self._q = self._q / np.linalg.norm(self._q)
        self._omega = dx[3:]
        return rotation_matrix_from_quaternion(self._q)
