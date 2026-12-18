"""Assert-based tests for se3_kalman.py (Phase 7, 2026-08-24) -- a coupled
SE(3) Kalman filter (single 12-dim state/covariance over pose-error + body
twist velocity), chosen over rig_kalman.py's decoupled quaternion+translation
filter per the user's explicit choice and
_doc/multicamera_apriltag_pose_fusion_and_smoothing.md Section 2. No pytest in
this env: run directly `python3 scripts/rig_tracking/test_se3_kalman.py`."""
import numpy as np

import rig_fusion as rf
import se3_kalman as sk


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def rotation_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def rotvec_from_R(R):
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-8:
        return np.zeros(3)
    axis_unnorm = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return theta / (2.0 * np.sin(theta)) * axis_unnorm


# ---- basic interface contract ----

def test_first_update_passes_through_unchanged():
    kf = sk.SE3PoseKalmanFilter()
    R, t = rotation_from_axis_angle([0, 0, 1], 0.4), np.array([1.0, 2.0, 3.0])
    R_out, t_out = kf.update(R, t, now=0.0)
    assert_close(R_out, R)
    assert_close(t_out, t)


def test_reset_clears_state():
    kf = sk.SE3PoseKalmanFilter()
    kf.update(np.eye(3), np.array([1.0, 1.0, 1.0]), now=0.0)
    kf.update(np.eye(3), np.array([1.01, 1.0, 1.0]), now=0.1)
    kf.reset()
    R2, t2 = np.eye(3), np.array([9.0, 9.0, 9.0])
    R_out, t_out = kf.update(R2, t2, now=0.0)
    assert_close(R_out, R2)
    assert_close(t_out, t2)
    assert kf.num_jumps_rejected == 0
    assert kf.history == []


def test_update_returns_valid_rotation_matrix():
    kf = sk.SE3PoseKalmanFilter()
    rng = np.random.default_rng(1)
    now = 0.0
    for i in range(30):
        axis = rng.normal(size=3)
        R = rotation_from_axis_angle(axis, 0.05 * i)
        pos = np.array([0.01 * i, 0.0, 0.0])
        now += 0.1
        R_out, _ = kf.update(R, pos, now=now)
        assert_close(R_out @ R_out.T, np.eye(3), tol=1e-6, msg="not orthonormal")
        assert abs(np.linalg.det(R_out) - 1.0) < 1e-6


# ---- noise reduction vs. EMA (translation) ----

def test_translation_steady_state_noise_reduction_beats_ema():
    n, dt, velocity, noise_std = 200, 0.1, np.array([0.05, 0.0, 0.0]), 0.01
    rng = np.random.default_rng(42)
    true_positions = np.array([velocity * dt * k for k in range(n)])
    noisy = true_positions + rng.normal(scale=noise_std, size=true_positions.shape)

    kf = sk.SE3PoseKalmanFilter(measurement_noise_pos=noise_std ** 2, process_noise_vel_lin=1e-3)
    ema = rf.TemporalSmoother(alpha=0.3)

    kf_out, ema_out = [], []
    now = 0.0
    for pos in noisy:
        _, t_out = kf.update(np.eye(3), pos, now=now)
        kf_out.append(t_out.copy())
        _, t_out_e = ema.update(np.eye(3), pos)
        ema_out.append(t_out_e.copy())
        now += dt
    kf_out, ema_out = np.array(kf_out), np.array(ema_out)

    warmup = 50
    kf_var = np.var(kf_out[warmup:] - true_positions[warmup:])
    ema_var = np.var(ema_out[warmup:] - true_positions[warmup:])
    assert kf_var < ema_var, f"KF variance ({kf_var:.6f}) should beat EMA's ({ema_var:.6f})"


# ---- rotation: tracking + jump rejection ----

def test_rotation_jump_rejection_holds_prediction_on_axis_flip():
    kf = sk.SE3PoseKalmanFilter(jump_threshold_deg=90.0)
    t = np.zeros(3)
    now = 0.0
    kf.update(np.eye(3), t, now=now)
    for _ in range(5):
        now += 0.1
        kf.update(np.eye(3), t, now=now)

    R_flip = rotation_from_axis_angle([0, 0, 1], np.pi)
    now += 0.1
    R_out, _ = kf.update(R_flip, t, now=now)

    assert np.linalg.norm(rotvec_from_R(R_out)) < np.radians(10), \
        "filtered rotation should stay near identity, not jump to the 180deg flip"
    assert kf.num_jumps_rejected == 1


def test_rotation_tracks_moderate_continuous_rotation():
    kf = sk.SE3PoseKalmanFilter(jump_threshold_deg=90.0, measurement_noise_rot=0.01,
                                 process_noise_vel_ang=0.5)
    dt = 0.1
    angular_velocity_deg = 20.0
    now, angle_deg = 0.0, 0.0
    R_out = np.eye(3)
    for _ in range(60):
        angle_deg += angular_velocity_deg * dt
        R_true = rotation_from_axis_angle([0, 0, 1], np.radians(angle_deg))
        now += dt
        R_out, _ = kf.update(R_true, np.zeros(3), now=now)

    R_true_final = rotation_from_axis_angle([0, 0, 1], np.radians(angle_deg))
    residual = rotvec_from_R(R_true_final.T @ R_out)
    assert np.linalg.norm(residual) < np.radians(15), \
        f"should track steady rotation, residual {np.degrees(np.linalg.norm(residual)):.1f}deg too large"
    assert kf.num_jumps_rejected == 0


# ---- gap handling ----

def test_predict_only_advances_position_using_prior_velocity_no_measurement():
    kf = sk.SE3PoseKalmanFilter(process_noise_vel_lin=1e-6, measurement_noise_pos=1e-8)
    now = 0.0
    velocity = np.array([0.1, 0.0, 0.0])
    for i in range(20):
        now += 0.1
        kf.update(np.eye(3), velocity * now, now=now)

    t_before = kf._t.copy()
    now += 0.1
    R_out, t_out = kf.predict_only(now=now)
    assert_close(R_out, np.eye(3), tol=1e-3)
    # Should have advanced roughly one more velocity*dt step forward, not stayed put.
    assert np.linalg.norm(t_out - t_before) > 0.05 * 0.1 * 0.5, \
        "predict_only should propagate position using the tracked velocity"


def test_predict_only_requires_prior_state():
    kf = sk.SE3PoseKalmanFilter()
    try:
        kf.predict_only(now=0.0)
        assert False, "predict_only should raise without a prior update()"
    except ValueError:
        pass


# ---- history recording for the RTS smoother ----

def test_record_history_false_by_default_stays_empty():
    kf = sk.SE3PoseKalmanFilter()
    kf.update(np.eye(3), np.zeros(3), now=0.0)
    kf.update(np.eye(3), np.array([0.01, 0, 0]), now=0.1)
    assert kf.history == []


def test_record_history_true_captures_expected_shape_per_step():
    kf = sk.SE3PoseKalmanFilter(record_history=True)
    now = 0.0
    kf.update(np.eye(3), np.zeros(3), now=now)
    now += 0.1
    kf.update(np.eye(3), np.array([0.01, 0, 0]), now=now)
    now += 0.1
    kf.predict_only(now=now)

    assert len(kf.history) == 3
    assert kf.history[0]['F'] is None and kf.history[0]['P_pred'] is None
    for entry in kf.history[1:]:
        assert entry['F'].shape == (12, 12)
        assert entry['P_pred'].shape == (12, 12)
        assert entry['P_post'].shape == (12, 12)
        assert entry['R_post'].shape == (3, 3)
        assert entry['t_post'].shape == (3,)
        assert entry['v_post'].shape == (6,)
    assert kf.history[1]['jump_rejected'] is False
    assert kf.history[2]['jump_rejected'] is None  # predict_only: not applicable


def run_all():
    tests = [obj for name, obj in list(globals().items())
             if name.startswith("test_") and callable(obj)]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
