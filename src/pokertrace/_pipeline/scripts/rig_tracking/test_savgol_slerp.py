"""Assert-based tests for savgol_slerp.py (Phase 7 comparison baseline,
2026-08-24) -- no pytest in this env: run directly
`python3 scripts/rig_tracking/test_savgol_slerp.py`."""
import numpy as np

from joint_pose_fusion import so3_exp
from savgol_slerp import savgol_slerp_smooth


def assert_close(a, b, tol=1e-6, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def rotation_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def test_noiseless_linear_trajectory_round_trips():
    n = 40
    velocity = np.array([0.02, -0.01, 0.0])
    ang_velocity_deg = 3.0
    measurements = []
    for k in range(n):
        R = rotation_from_axis_angle([0, 0, 1], np.radians(ang_velocity_deg * k))
        t = velocity * k
        measurements.append((R, t))

    smoothed = savgol_slerp_smooth(measurements, window=9, polyorder=2)
    for i in range(5, n - 5):
        R_s, t_s = smoothed[i]
        R_true, t_true = measurements[i]
        assert_close(t_s, t_true, tol=1e-6, msg=f"translation at {i}")
        assert_close(R_s, R_true, tol=1e-5, msg=f"rotation at {i}")


def test_noisy_constant_velocity_smoothed_beats_raw():
    n = 200
    rng = np.random.default_rng(0)
    velocity = np.array([0.03, 0.0, 0.0])
    true_t = np.array([velocity * k for k in range(n)])
    noisy = true_t + rng.normal(scale=0.01, size=true_t.shape)
    measurements = [(np.eye(3), t) for t in noisy]

    smoothed = savgol_slerp_smooth(measurements, window=15, polyorder=2)
    smoothed_t = np.array([s[1] for s in smoothed])

    warmup = 10
    raw_rmse = np.sqrt(np.mean(np.sum((noisy[warmup:-warmup] - true_t[warmup:-warmup]) ** 2, axis=1)))
    smoothed_rmse = np.sqrt(np.mean(
        np.sum((smoothed_t[warmup:-warmup] - true_t[warmup:-warmup]) ** 2, axis=1)))
    assert smoothed_rmse < raw_rmse, f"smoothed RMSE ({smoothed_rmse}) should beat raw ({raw_rmse})"


def test_gap_frames_return_none():
    measurements = [(np.eye(3), np.array([0.01 * k, 0, 0])) for k in range(20)]
    measurements[10] = None
    smoothed = savgol_slerp_smooth(measurements, window=9, polyorder=2)
    assert smoothed[10] is None
    assert smoothed[9] is not None and smoothed[11] is not None


def test_insufficient_neighbors_at_edge_falls_back_to_raw():
    measurements = [(np.eye(3), np.array([0.0, 0.0, 0.0]))]  # single point, window can't fit poly
    smoothed = savgol_slerp_smooth(measurements, window=9, polyorder=2)
    assert smoothed[0] is not None
    assert_close(smoothed[0][1], measurements[0][1])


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
