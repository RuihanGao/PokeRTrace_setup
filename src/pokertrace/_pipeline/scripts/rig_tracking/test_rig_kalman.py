"""Assert-based tests for rig_kalman.py (no pytest in this env -- run directly:
`python3 scripts/rig_tracking/test_rig_kalman.py`)."""
import numpy as np

import rig_fusion as rf
import rig_kalman as rk


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def rotation_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


# ---- quaternion log/exp helpers ----

def test_rotvec_quaternion_round_trip():
    # The log map returns the shortest-arc representation (angle in [0, pi]),
    # so only rotation vectors within that range round-trip exactly -- sample
    # a random axis and angle in [0, pi) rather than independent per-axis
    # components (whose vector norm can exceed pi).
    rng = np.random.default_rng(0)
    for _ in range(20):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = rng.uniform(0, np.pi * 0.95)
        rotvec = angle * axis
        q = rk.quaternion_from_rotvec(rotvec)
        rotvec_out = rk.rotvec_from_quaternion(q)
        assert_close(rotvec_out, rotvec, tol=1e-8)


def test_quaternion_from_rotation_matrix_matches_known_90deg_yaw():
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    q = rk.quaternion_from_rotation_matrix(R)
    expected = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    assert_close(q, expected, tol=1e-9)
    assert_close(rk.rotation_matrix_from_quaternion(q), R, tol=1e-9)


# ---- basic interface contract ----

def test_first_update_passes_through_unchanged():
    kf = rk.RigPoseKalmanFilter()
    R, t = rotation_from_axis_angle([0, 0, 1], 0.4), np.array([1.0, 2.0, 3.0])
    R_out, t_out = kf.update(R, t, now=0.0)
    assert_close(R_out, R)
    assert_close(t_out, t)


def test_reset_clears_state():
    kf = rk.RigPoseKalmanFilter()
    R, t = np.eye(3), np.array([1.0, 1.0, 1.0])
    kf.update(R, t, now=0.0)
    kf.update(R, t + 0.01, now=0.1)
    kf.reset()
    R2, t2 = np.eye(3), np.array([9.0, 9.0, 9.0])
    R_out, t_out = kf.update(R2, t2, now=0.0)
    assert_close(R_out, R2)
    assert_close(t_out, t2)
    assert kf.num_jumps_rejected == 0


def test_update_returns_valid_rotation_matrix():
    kf = rk.RigPoseKalmanFilter()
    rng = np.random.default_rng(1)
    t = 0.0
    for i in range(30):
        axis = rng.normal(size=3)
        R = rotation_from_axis_angle(axis, 0.05 * i)
        pos = np.array([0.01 * i, 0.0, 0.0])
        t += 0.1
        R_out, _ = kf.update(R, pos, now=t)
        assert_close(R_out @ R_out.T, np.eye(3), tol=1e-6, msg="not orthonormal")
        assert abs(np.linalg.det(R_out) - 1.0) < 1e-6


# ---- synthetic trajectory helpers ----

def _constant_velocity_translation_trajectory(n, dt, velocity, noise_std, seed):
    rng = np.random.default_rng(seed)
    true_positions = np.array([velocity * dt * k for k in range(n)])
    noisy = true_positions + rng.normal(scale=noise_std, size=true_positions.shape)
    return true_positions, noisy


def _run_translation_filter(filt, noisy_positions, dt, update_fn):
    outputs = []
    now = 0.0
    for pos in noisy_positions:
        _, t_out = update_fn(filt, np.eye(3), pos, now)
        outputs.append(t_out.copy())
        now += dt
    return np.array(outputs)


def _kf_update_fn(filt, R, t, now):
    return filt.update(R, t, now=now)


def _ema_update_fn(filt, R, t, now):
    return filt.update(R, t)


# ---- (a) steady-state noise reduction vs. TemporalSmoother ----

def test_translation_steady_state_noise_reduction_beats_or_matches_ema():
    n, dt, velocity, noise_std = 200, 0.1, np.array([0.05, 0.0, 0.0]), 0.01
    true_positions, noisy = _constant_velocity_translation_trajectory(
        n, dt, velocity, noise_std, seed=42)

    kf = rk.RigPoseKalmanFilter(measurement_noise_pos=noise_std ** 2,
                                 process_noise_vel=1e-3)
    ema = rf.TemporalSmoother(alpha=0.3)

    kf_out = _run_translation_filter(kf, noisy, dt, _kf_update_fn)
    ema_out = _run_translation_filter(ema, noisy, dt, _ema_update_fn)

    warmup = 50
    kf_err = kf_out[warmup:] - true_positions[warmup:]
    ema_err = ema_out[warmup:] - true_positions[warmup:]
    kf_var = np.var(kf_err)
    ema_var = np.var(ema_err)
    assert kf_var < ema_var, (
        f"expected KF steady-state variance ({kf_var:.6f}) to beat EMA's "
        f"({ema_var:.6f}) on a constant-velocity trajectory")


# ---- (b) step-response lag vs. TemporalSmoother ----

def test_translation_step_response_converges_no_slower_than_ema():
    dt = 0.1
    n_before, n_after = 30, 60
    jump = np.array([0.2, 0.0, 0.0])
    positions = [np.array([0.0, 0.0, 0.0])] * n_before + \
                [jump.copy()] * n_after
    positions = np.array(positions)

    kf = rk.RigPoseKalmanFilter(measurement_noise_pos=1e-6, process_noise_vel=1.0)
    ema = rf.TemporalSmoother(alpha=0.3)

    kf_out = _run_translation_filter(kf, positions, dt, _kf_update_fn)
    ema_out = _run_translation_filter(ema, positions, dt, _ema_update_fn)

    tol = 0.02

    def samples_to_converge(out):
        for i in range(n_before, len(out)):
            if np.all(np.abs(out[i:] - jump) < tol):
                return i - n_before
        return None

    kf_lag = samples_to_converge(kf_out)
    ema_lag = samples_to_converge(ema_out)
    assert kf_lag is not None and ema_lag is not None
    assert kf_lag <= ema_lag + 2, (
        f"KF step-response lag ({kf_lag} samples) should not be much worse "
        f"than EMA's ({ema_lag} samples)")


# ---- rotation: jump rejection ----

def test_rotation_jump_rejection_holds_prediction_on_axis_flip():
    kf = rk.RigPoseKalmanFilter(jump_threshold_deg=90.0)
    R_identity = np.eye(3)
    t = np.zeros(3)
    now = 0.0
    kf.update(R_identity, t, now=now)
    for _ in range(5):
        now += 0.1
        kf.update(R_identity, t, now=now)

    # A ~180deg flip about an arbitrary axis -- should be rejected, not
    # absorbed into the filtered output.
    R_flip = rotation_from_axis_angle([0, 0, 1], np.pi)
    now += 0.1
    R_out, _ = kf.update(R_flip, t, now=now)

    angle_from_identity = rk.rotvec_from_quaternion(
        rk.quaternion_from_rotation_matrix(R_out))
    assert np.linalg.norm(angle_from_identity) < np.radians(10), (
        "filtered rotation should stay near identity, not jump to the "
        f"180deg flip: got rotvec {angle_from_identity}")
    assert kf.num_jumps_rejected == 1


def test_rotation_tracks_moderate_continuous_rotation():
    kf = rk.RigPoseKalmanFilter(jump_threshold_deg=90.0,
                                 measurement_noise_theta=0.01,
                                 process_noise_omega=0.5)
    dt = 0.1
    angular_velocity_deg = 20.0
    now = 0.0
    angle_deg = 0.0
    R_out = np.eye(3)
    for i in range(60):
        angle_deg += angular_velocity_deg * dt
        R_true = rotation_from_axis_angle([0, 0, 1], np.radians(angle_deg))
        now += dt
        R_out, _ = kf.update(R_true, np.zeros(3), now=now)

    R_true_final = rotation_from_axis_angle([0, 0, 1], np.radians(angle_deg))
    residual = rk.rotvec_from_quaternion(
        rk.quaternion_from_rotation_matrix(R_true_final.T @ R_out))
    assert np.linalg.norm(residual) < np.radians(15), (
        f"filter should track a steady moderate rotation, residual "
        f"{np.degrees(np.linalg.norm(residual)):.1f}deg too large")
    assert kf.num_jumps_rejected == 0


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
