"""Assert-based tests for rig_smoother_offline.py (Phase 7, 2026-08-24) -- the
SE(3) RTS (Rauch-Tung-Striebel) backward smoothing pass over se3_kalman's
coupled forward filter history. No pytest in this env: run directly
`python3 scripts/rig_tracking/test_rig_smoother_offline.py`."""
import numpy as np

from rig_smoother_offline import online_and_smoothed_session, rts_smooth_session, se3_rts_smooth
from se3_kalman import SE3PoseKalmanFilter


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def rotation_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def rotvec_angle_deg(R):
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def _synthetic_trajectory(n, dt, lin_velocity, ang_velocity_deg, noise_pos_std, noise_rot_std,
                           seed):
    rng = np.random.default_rng(seed)
    true_R, true_t, meas = [], [], []
    for k in range(n):
        R_true = rotation_from_axis_angle([0, 0, 1], np.radians(ang_velocity_deg * dt * k))
        t_true = lin_velocity * dt * k
        true_R.append(R_true)
        true_t.append(t_true)
        noise_rvec = rng.normal(scale=noise_rot_std, size=3)
        theta = np.linalg.norm(noise_rvec)
        R_noise = np.eye(3) if theta < 1e-12 else rotation_from_axis_angle(
            noise_rvec / theta, theta)
        meas.append((R_true @ R_noise, t_true + rng.normal(scale=noise_pos_std, size=3)))
    return true_R, true_t, meas


def test_rts_smoothed_rmse_beats_forward_only_on_noisy_constant_velocity():
    n, dt = 200, 0.1
    true_R, true_t, meas = _synthetic_trajectory(
        n, dt, lin_velocity=np.array([0.05, 0.0, 0.0]), ang_velocity_deg=10.0,
        noise_pos_std=0.01, noise_rot_std=0.03, seed=0)

    kf = SE3PoseKalmanFilter(record_history=True, measurement_noise_pos=0.01 ** 2,
                              measurement_noise_rot=0.03 ** 2, process_noise_vel_lin=1e-3,
                              process_noise_vel_ang=1e-2)
    now = 0.0
    forward_t = []
    for R, t in meas:
        _, t_out = kf.update(R, t, now=now)
        forward_t.append(t_out.copy())
        now += dt
    forward_t = np.array(forward_t)

    smoothed = se3_rts_smooth(kf.history)
    smoothed_t = np.array([s[1] for s in smoothed])

    warmup = 20
    true_t_arr = np.array(true_t)
    forward_rmse = np.sqrt(np.mean(np.sum((forward_t[warmup:] - true_t_arr[warmup:]) ** 2, axis=1)))
    smoothed_rmse = np.sqrt(np.mean(np.sum((smoothed_t[warmup:] - true_t_arr[warmup:]) ** 2, axis=1)))
    assert smoothed_rmse < forward_rmse, \
        f"RTS-smoothed RMSE ({smoothed_rmse:.5f}) should beat forward-only ({forward_rmse:.5f})"


def test_rts_smoothed_step_response_is_centered_not_lagging():
    dt = 0.1
    n_before, n_after = 40, 40
    a, b = np.array([0.0, 0.0, 0.0]), np.array([0.2, 0.0, 0.0])
    positions = [a.copy()] * n_before + [b.copy()] * n_after

    kf = SE3PoseKalmanFilter(record_history=True, measurement_noise_pos=1e-6,
                              process_noise_vel_lin=1.0)
    now = 0.0
    for pos in positions:
        kf.update(np.eye(3), pos, now=now)
        now += dt
    smoothed = se3_rts_smooth(kf.history)
    smoothed_t = np.array([s[1] for s in smoothed])

    # Right at the step, the forward-only filter is still essentially at `a` (it
    # hasn't seen the future). The RTS smoother, having seen the whole trajectory,
    # should already be roughly midway or further -- centered on the transition,
    # not lagging behind it.
    at_step = smoothed_t[n_before]
    dist_to_a = np.linalg.norm(at_step - a)
    dist_to_b = np.linalg.norm(at_step - b)
    assert dist_to_b < dist_to_a, \
        f"RTS-smoothed value right at the step should already lean toward b: {at_step}"


def test_rotation_and_translation_round_trip_near_noiseless_trajectory():
    n, dt = 60, 0.1
    true_R, true_t, meas = _synthetic_trajectory(
        n, dt, lin_velocity=np.array([0.02, -0.01, 0.0]), ang_velocity_deg=15.0,
        noise_pos_std=1e-5, noise_rot_std=1e-5, seed=1)

    kf = SE3PoseKalmanFilter(record_history=True, measurement_noise_pos=1e-8,
                              measurement_noise_rot=1e-8, process_noise_vel_lin=1e-2,
                              process_noise_vel_ang=1e-1)
    now = 0.0
    for R, t in meas:
        kf.update(R, t, now=now)
        now += dt
    smoothed = se3_rts_smooth(kf.history)

    warmup = 10
    for i in range(warmup, n):
        R_s, t_s, _ = smoothed[i]
        assert rotvec_angle_deg(R_s.T @ true_R[i]) < 1.0, f"rotation off at frame {i}"
        assert np.linalg.norm(t_s - true_t[i]) < 0.005, f"translation off at frame {i}"


def test_rts_smooth_session_interpolates_gap_better_than_holding_last_value():
    n, dt = 60, 0.1
    lin_velocity = np.array([0.05, 0.0, 0.0])
    true_R, true_t, meas = _synthetic_trajectory(
        n, dt, lin_velocity=lin_velocity, ang_velocity_deg=5.0,
        noise_pos_std=0.002, noise_rot_std=0.01, seed=2)

    gap_start, gap_len = 25, 10
    measurements = list(meas)
    for i in range(gap_start, gap_start + gap_len):
        measurements[i] = None
    timestamps = [dt * k for k in range(n)]

    smoothed = rts_smooth_session(measurements, timestamps,
                                   filter_kwargs=dict(measurement_noise_pos=0.002 ** 2,
                                                       measurement_noise_rot=0.01 ** 2,
                                                       process_noise_vel_lin=1e-3,
                                                       process_noise_vel_ang=1e-2))

    assert all(smoothed[i] is not None for i in range(gap_start, gap_start + gap_len)), \
        "gap frames should still get a smoothed (interpolated) pose, not None"

    hold_last_value_t = true_t[gap_start - 1]
    gap_errors_smoothed = [np.linalg.norm(smoothed[i][1] - true_t[i])
                            for i in range(gap_start, gap_start + gap_len)]
    gap_errors_hold = [np.linalg.norm(hold_last_value_t - true_t[i])
                       for i in range(gap_start, gap_start + gap_len)]
    assert max(gap_errors_smoothed) < max(gap_errors_hold), \
        (f"RTS gap interpolation ({max(gap_errors_smoothed):.4f}) should beat holding the last "
         f"observed value flat ({max(gap_errors_hold):.4f})")

    # Surrounding (non-gap) samples should still track the trajectory well --
    # the gap shouldn't have degraded neighboring accuracy.
    for i in [gap_start - 1, gap_start + gap_len]:
        assert np.linalg.norm(smoothed[i][1] - true_t[i]) < 0.02, \
            f"sample adjacent to the gap (frame {i}) should not be perturbed much"


def test_rotation_jitter_does_not_leak_into_far_from_origin_translation():
    # Regression for a real bug caught against real recorded data (2026-08-24):
    # with a LEFT SE(3) perturbation, a rotation correction R_delta is applied
    # as R_delta @ t_pred, moving t proportional to ||t_pred|| -- for a
    # translation far from the origin (this rig sits ~0.5-0.7m out), even tiny
    # rotation jitter contaminated an otherwise near-noiseless translation
    # signal (median 0.22deg jitter -> ~0.75mm contamination, matching the
    # real-data finding almost exactly). Fixed by switching to a RIGHT
    # (body-frame) perturbation, where a pure rotation correction cannot move
    # t at all. This test is static (true rotation and translation both
    # constant) so ANY smoothed translation variation beyond the injected
    # measurement noise floor is contamination, not real motion.
    n, dt = 300, 0.1
    rng = np.random.default_rng(7)
    t_true = np.array([0.16, -0.11, 0.68])  # far from the origin, ~0.7m
    R_true = np.eye(3)
    trans_noise_std = 0.00005  # 0.05mm -- matches the real joint-fusion precision
    rot_noise_std = 0.01  # a few tenths of a degree of jitter, like real data

    meas = []
    for _ in range(n):
        noise_rvec = rng.normal(scale=rot_noise_std, size=3)
        theta = np.linalg.norm(noise_rvec)
        R_noise = np.eye(3) if theta < 1e-12 else rotation_from_axis_angle(
            noise_rvec / theta, theta)
        meas.append((R_true @ R_noise, t_true + rng.normal(scale=trans_noise_std, size=3)))

    kf = SE3PoseKalmanFilter(record_history=True, measurement_noise_pos=trans_noise_std ** 2,
                              measurement_noise_rot=rot_noise_std ** 2, process_noise_vel_lin=1e-4,
                              process_noise_vel_ang=1e-3)
    now = 0.0
    for R, t in meas:
        kf.update(R, t, now=now)
        now += dt
    smoothed = se3_rts_smooth(kf.history)
    smoothed_t = np.array([s[1] for s in smoothed])

    warmup = 20
    smoothed_std = smoothed_t[warmup:].std(axis=0)
    # A generous margin over the injected noise floor -- real contamination
    # was ~15-70x the noise floor (0.75mm vs 0.05mm median case), so even 10x
    # comfortably catches a regression without being a flaky, exact bound.
    assert np.all(smoothed_std < trans_noise_std * 10), (
        f"rotation jitter leaked into translation: smoothed std {smoothed_std}, "
        f"expected close to the {trans_noise_std} noise floor")


def test_online_and_smoothed_session_online_matches_plain_forward_filter():
    n, dt = 60, 0.1
    true_R, true_t, meas = _synthetic_trajectory(
        n, dt, lin_velocity=np.array([0.02, -0.01, 0.0]), ang_velocity_deg=15.0,
        noise_pos_std=0.005, noise_rot_std=0.01, seed=4)
    timestamps = [dt * k for k in range(n)]
    filter_kwargs = dict(measurement_noise_pos=0.005 ** 2, measurement_noise_rot=0.01 ** 2,
                          process_noise_vel_lin=1e-3, process_noise_vel_ang=1e-2)

    kf = SE3PoseKalmanFilter(**filter_kwargs)
    expected_online = []
    now = 0.0
    for R, t in meas:
        R_out, t_out = kf.update(R, t, now=now)
        expected_online.append((R_out, t_out))
        now += dt

    online, smoothed = online_and_smoothed_session(meas, timestamps, filter_kwargs=filter_kwargs)

    for i in range(n):
        assert_close(online[i][0], expected_online[i][0], tol=1e-9,
                      msg=f"online[{i}] rotation should match a plain forward-only filter run")
        assert_close(online[i][1], expected_online[i][1], tol=1e-9,
                      msg=f"online[{i}] translation should match a plain forward-only filter run")

    # And the smoothed result should differ from the online one -- otherwise
    # the RTS pass isn't doing anything.
    diffs = [np.linalg.norm(online[i][1] - smoothed[i][1]) for i in range(n)]
    assert max(diffs) > 1e-6, "smoothed trajectory should differ from the online one"


def test_rts_smooth_session_leading_gap_returns_none():
    n, dt = 20, 0.1
    _, _, meas = _synthetic_trajectory(n, dt, np.array([0.01, 0, 0]), 0.0, 0.001, 0.001, seed=3)
    measurements = [None, None] + list(meas[2:])
    timestamps = [dt * k for k in range(n)]
    smoothed = rts_smooth_session(measurements, timestamps)
    assert smoothed[0] is None and smoothed[1] is None
    assert smoothed[2] is not None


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
