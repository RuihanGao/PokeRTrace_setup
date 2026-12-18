"""Assert-based tests for pose_metrics.py (no pytest in this env -- run directly:
`python3 scripts/rig_tracking/test_pose_metrics.py`)."""
import json
import os
import tempfile

import numpy as np

import pose_metrics as pm


def assert_close(a, b, tol=1e-6, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def rotation_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


# ---------------------------------------------------------------------------
# translation_std_about_local_mean / rotation_deviation_std_deg: recover known
# injected noise std from a synthetic trajectory.
# ---------------------------------------------------------------------------

def test_translation_std_about_local_mean_recovers_known_noise_std():
    rng = np.random.default_rng(0)
    n = 2000
    true_std = 0.004
    base = np.array([0.1, 0.2, 0.3])
    translations = base + rng.normal(scale=true_std, size=(n, 3))
    std = pm.translation_std_about_local_mean(translations, window=n)
    # window >= n means the "local mean" degenerates to the global mean since
    # the trajectory is stationary -- std should recover the injected std.
    assert_close(std, [true_std] * 3, tol=0.0005, msg="recovered translation std")


def test_translation_std_about_local_mean_ignores_slow_drift():
    rng = np.random.default_rng(1)
    n = 3000
    true_std = 0.002
    drift = np.linspace(0, 0.2, n)  # slow trend, much bigger than the noise
    translations = np.stack([drift, drift, drift], axis=1) \
        + rng.normal(scale=true_std, size=(n, 3))
    std = pm.translation_std_about_local_mean(translations, window=15)
    # A local (windowed) mean should track the drift and leave mostly the
    # injected noise behind -- a *global* mean would be swamped by the drift
    # and report a much larger std.
    assert np.all(std < 5 * true_std), f"local-mean std too large: {std}"


def test_rotation_deviation_std_deg_recovers_known_noise_std():
    # rotation_angle_deg is inherently non-negative (an arccos-derived
    # magnitude), so the ground truth to compare against is the std of the
    # *magnitude* of each injected angle, not the signed std used to draw
    # them -- rotation_from_axis_angle(axis, angle)'s principal rotation
    # angle is exactly abs(angle) regardless of angle's sign or axis choice.
    rng = np.random.default_rng(2)
    n = 2000
    true_std_deg = 0.5
    base = rotation_from_axis_angle([0.3, 0.6, -0.2], 0.9)
    rotations = []
    injected_angles_deg = []
    for _ in range(n):
        axis = rng.normal(size=3)
        angle_deg = rng.normal(scale=true_std_deg)
        injected_angles_deg.append(angle_deg)
        rotations.append(rotation_from_axis_angle(axis, np.radians(angle_deg)) @ base)
    expected_std_deg = float(np.std(np.abs(injected_angles_deg)))
    std_deg = pm.rotation_deviation_std_deg(rotations, window=n)
    assert abs(std_deg - expected_std_deg) < 0.02, \
        f"recovered rotation std {std_deg} != expected {expected_std_deg}"


# ---------------------------------------------------------------------------
# frame_to_frame_deltas
# ---------------------------------------------------------------------------

def test_frame_to_frame_deltas_skips_gaps():
    translations = [np.array([0., 0., 0.]), np.array([1., 0., 0.]),
                    np.array([5., 0., 0.])]
    rotations = [np.eye(3), np.eye(3), np.eye(3)]
    indices = [0, 1, 3]  # gap between row 1 (idx 1) and row 2 (idx 3)
    trans_deltas, rot_deltas, num_gaps = pm.frame_to_frame_deltas(
        translations, rotations, indices)
    assert len(trans_deltas) == 1, f"expected 1 consecutive pair, got {len(trans_deltas)}"
    assert_close(trans_deltas, [1.0])
    assert num_gaps == 1


# ---------------------------------------------------------------------------
# jump_rate: a synthetic 180-degree flip is counted exactly once, not once per
# large delta either side of it.
# ---------------------------------------------------------------------------

def test_jump_rate_counts_single_flip_once():
    base = rotation_from_axis_angle([1., 0., 0.], 0.0)
    flipped = rotation_from_axis_angle([1., 0., 0.], np.pi)
    rotations = [base, base, base, flipped, base, base, base]
    indices = list(range(len(rotations)))
    translations = [np.zeros(3)] * len(rotations)
    _, rot_deltas, _ = pm.frame_to_frame_deltas(translations, rotations, indices)
    rate, num_flips = pm.jump_rate(rot_deltas, threshold_deg=90.0)
    assert num_flips == 1, f"expected exactly 1 flip event, got {num_flips}"
    assert_close(rate, 1.0 / len(rot_deltas))


def test_jump_rate_no_flips_when_all_deltas_small():
    rot_deltas = np.array([0.1, 0.2, 0.05, 0.3])
    rate, num_flips = pm.jump_rate(rot_deltas, threshold_deg=90.0)
    assert num_flips == 0
    assert rate == 0.0


# ---------------------------------------------------------------------------
# dropout_rate
# ---------------------------------------------------------------------------

def test_dropout_rate_counts_nulls_correctly():
    rows = [{"rig_pose": {"R": np.eye(3).tolist(), "t": [0, 0, 0]}},
            {"rig_pose": None},
            {"rig_pose": None},
            {"rig_pose": {"R": np.eye(3).tolist(), "t": [0, 0, 0]}}]
    rate = pm.dropout_rate(rows)
    assert_close(rate, 0.5)


def test_dropout_rate_of_no_nulls_is_zero():
    rows = [{"rig_pose": {"R": np.eye(3).tolist(), "t": [0, 0, 0]}}] * 5
    assert pm.dropout_rate(rows) == 0.0


# ---------------------------------------------------------------------------
# inter_camera_disagreement
# ---------------------------------------------------------------------------

def _det_row(per_camera_poses):
    """per_camera_poses: {serial: (R, t) | None} -> a manifest-shaped row."""
    detections = {}
    for serial, pose in per_camera_poses.items():
        detections[serial] = {
            "tags": {},
            "per_camera_rig_pose": None if pose is None else
                {"R": np.asarray(pose[0]).tolist(), "t": np.asarray(pose[1]).tolist()},
            "num_tags": 0 if pose is None else 1,
        }
    return {"detections": detections}


def test_inter_camera_disagreement_zero_for_identical_estimates():
    R = rotation_from_axis_angle([0.1, 0.2, 0.3], 0.4)
    t = np.array([0.1, 0.2, 0.3])
    row = _det_row({"a": (R, t), "b": (R, t), "c": (R, t)})
    trans_spread, rot_spread_deg = pm.inter_camera_disagreement([row])
    assert_close(trans_spread, [0.0], tol=1e-9)
    assert_close(rot_spread_deg, [0.0], tol=1e-9)


def test_inter_camera_disagreement_matches_known_constructed_angle():
    R_a = rotation_from_axis_angle([0., 0., 1.], 0.0)
    known_angle_deg = 10.0
    R_b = rotation_from_axis_angle([0., 0., 1.], np.radians(known_angle_deg))
    t = np.array([0., 0., 0.])
    row = _det_row({"a": (R_a, t), "b": (R_b, t)})
    trans_spread, rot_spread_deg = pm.inter_camera_disagreement([row])
    assert_close(trans_spread, [0.0], tol=1e-9)
    assert abs(rot_spread_deg[0] - known_angle_deg) < 1e-3, rot_spread_deg


def test_inter_camera_disagreement_skips_rows_with_fewer_than_two_estimates():
    row = _det_row({"a": (np.eye(3), np.zeros(3)), "b": None})
    trans_spread, rot_spread_deg = pm.inter_camera_disagreement([row])
    assert len(trans_spread) == 0
    assert len(rot_spread_deg) == 0


# ---------------------------------------------------------------------------
# reprojection_error_distribution
# ---------------------------------------------------------------------------

def test_reprojection_error_distribution_groups_by_camera():
    rows = [
        {"detections": {
            "cam1": {"tags": {"0": {"corners": [], "reproj_err_px": 0.5},
                               "1": {"corners": [], "reproj_err_px": 1.5}},
                      "per_camera_rig_pose": None, "num_tags": 2},
            "cam2": {"tags": {"0": {"corners": [], "reproj_err_px": 2.0}},
                      "per_camera_rig_pose": None, "num_tags": 1},
        }},
    ]
    dist = pm.reprojection_error_distribution(rows)
    assert_close(sorted(dist["cam1"]), [0.5, 1.5])
    assert_close(dist["cam2"], [2.0])


# ---------------------------------------------------------------------------
# translation_power_spectrum: a pure sinusoid shows its energy at the injected
# frequency.
# ---------------------------------------------------------------------------

def test_translation_power_spectrum_peaks_at_injected_frequency():
    dt = 1.0 / 30.0
    n = 900
    freq_hz = 3.0
    t = np.arange(n) * dt
    signal = 0.01 * np.sin(2 * np.pi * freq_hz * t)
    translations = np.stack([signal, np.zeros(n), np.zeros(n)], axis=1)
    freqs, power = pm.translation_power_spectrum(translations, dt)
    peak_freq = freqs[np.argmax(power[:, 0])]
    assert abs(peak_freq - freq_hz) < (freqs[1] - freqs[0]), \
        f"expected peak near {freq_hz}Hz, got {peak_freq}Hz"


# ---------------------------------------------------------------------------
# fit_line / project_onto_line: known-motion clip's straightness + distance
# check reduces to fitting the dominant motion axis and measuring perpendicular
# residual off of it.
# ---------------------------------------------------------------------------

def test_fit_line_recovers_known_axis_direction():
    rng = np.random.default_rng(4)
    true_axis = np.array([1.0, 2.0, -1.0])
    true_axis /= np.linalg.norm(true_axis)
    s = np.linspace(-0.5, 0.5, 200)
    points = np.array([0.3, -0.1, 0.2]) + np.outer(s, true_axis)
    axis, point = pm.fit_line(points)
    # axis is only defined up to sign
    assert abs(abs(np.dot(axis, true_axis)) - 1.0) < 1e-6, axis


def test_project_onto_line_zero_residual_for_exact_line():
    true_axis = np.array([1.0, 0.0, 0.0])
    mean_point = np.array([0.0, 0.0, 0.0])
    points = np.array([[x, 0.0, 0.0] for x in np.linspace(-1, 1, 20)])
    proj, residual = pm.project_onto_line(points, true_axis, mean_point)
    assert_close(proj, np.linspace(-1, 1, 20))
    assert_close(residual, np.zeros(20))


def test_project_onto_line_residual_matches_known_perpendicular_offset():
    true_axis = np.array([1.0, 0.0, 0.0])
    mean_point = np.array([0.0, 0.0, 0.0])
    offset = 0.02
    points = np.array([[x, offset, 0.0] for x in np.linspace(-1, 1, 20)])
    proj, residual = pm.project_onto_line(points, true_axis, mean_point)
    assert_close(residual, np.full(20, offset))


# ---------------------------------------------------------------------------
# zigzag_turning_points: segments a back-and-forth known-motion trace into
# individual legs, ignoring small-amplitude noise wiggles.
# ---------------------------------------------------------------------------

def test_zigzag_turning_points_recovers_clean_triangle_wave_legs():
    # 0 -> 15 -> 0 -> 15 -> 0 (cm, as meters): 4 legs of 15cm each.
    leg = np.linspace(0, 0.15, 50)
    values = np.concatenate([leg, leg[-2::-1], leg[1:], leg[-2::-1]])
    turning_idx = pm.zigzag_turning_points(values, min_amplitude=0.05)
    turning_vals = values[turning_idx]
    leg_distances = np.abs(np.diff(turning_vals))
    assert len(leg_distances) == 4, f"expected 4 legs, got {len(leg_distances)}: {turning_vals}"
    assert_close(leg_distances, [0.15] * 4, tol=1e-9)


def test_zigzag_turning_points_ignores_small_noise_wiggles():
    rng = np.random.default_rng(5)
    leg = np.linspace(0, 0.15, 50)
    values = np.concatenate([leg, leg[-2::-1]])
    noisy = values + rng.normal(scale=0.005, size=len(values))  # 5mm noise, well under min_amplitude
    turning_idx = pm.zigzag_turning_points(noisy, min_amplitude=0.05)
    # should still find exactly the 2 real legs (3 turning points), not extra
    # spurious ones from noise.
    assert len(turning_idx) == 3, f"expected 3 turning points, got {len(turning_idx)}"


# ---------------------------------------------------------------------------
# load_manifest_rows / rig_pose_arrays: end-to-end read of a real manifest.jsonl
# shape.
# ---------------------------------------------------------------------------

def test_load_manifest_rows_and_rig_pose_arrays_round_trip():
    rows = [
        {"index": 0, "rig_pose": {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}},
        {"index": 1, "rig_pose": None},
        {"index": 2, "rig_pose": {"R": np.eye(3).tolist(), "t": [1.0, 0.0, 0.0]}},
    ]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "manifest.jsonl")
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        loaded = pm.load_manifest_rows(path)
        assert len(loaded) == 3
        translations, rotations, indices = pm.rig_pose_arrays(loaded)
        assert len(translations) == 2  # only the 2 non-null rows
        assert_close(translations[1], [1.0, 0.0, 0.0])
        assert list(indices) == [0, 2]


def test_cross_correlation_lag_recovers_known_delay():
    rng = np.random.default_rng(0)
    n = 200
    a = np.sin(np.linspace(0, 8 * np.pi, n)) + rng.normal(scale=0.01, size=n)
    delay = 5
    b = np.concatenate([np.zeros(delay), a[:n - delay]])
    lag, corr = pm.cross_correlation_lag(a, b, max_lag=15)
    assert lag == delay, f"expected recovered lag {delay}, got {lag}"
    assert corr > 0.9


def test_cross_correlation_lag_zero_for_identical_signals():
    a = np.sin(np.linspace(0, 8 * np.pi, 100))
    lag, corr = pm.cross_correlation_lag(a, a, max_lag=10)
    assert lag == 0
    assert corr > 0.999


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
