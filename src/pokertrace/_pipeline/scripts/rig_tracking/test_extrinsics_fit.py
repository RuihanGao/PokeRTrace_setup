"""Assert-based tests for extrinsics_fit.py (no pytest in this env -- run directly:
`python3 scripts/rig_tracking/test_extrinsics_fit.py`)."""
import numpy as np

import extrinsics_fit as ef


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


def test_average_rotations_of_identical_rotation_is_itself():
    R = rotation_from_axis_angle([0.2, -0.5, 1.0], 0.7)
    R_avg = ef.average_rotations([R, R, R])
    assert_close(R_avg, R, tol=1e-9)


def test_average_rotations_returns_valid_rotation_matrix_under_noise():
    rng = np.random.default_rng(3)
    true_R = rotation_from_axis_angle([1.0, 0.0, 0.0], 0.5)
    samples = []
    for _ in range(20):
        noise_axis = rng.normal(size=3)
        noise_angle = rng.normal(scale=0.05)
        noisy = rotation_from_axis_angle(noise_axis, noise_angle) @ true_R
        samples.append(noisy)
    R_avg = ef.average_rotations(samples)
    assert_close(R_avg @ R_avg.T, np.eye(3), tol=1e-9, msg="average not orthonormal")
    assert abs(np.linalg.det(R_avg) - 1.0) < 1e-9, f"det(R_avg)={np.linalg.det(R_avg)}"


def test_average_rotations_recovers_true_rotation_under_symmetric_noise():
    # Perturbations that cancel out in aggregate (+angle and -angle pairs about the
    # same axis) should average back to very close to the true rotation.
    true_R = rotation_from_axis_angle([0.0, 1.0, 0.0], 1.0)
    axis = [0.3, 0.4, 0.5]
    samples = [
        rotation_from_axis_angle(axis, 0.05) @ true_R,
        rotation_from_axis_angle(axis, -0.05) @ true_R,
        rotation_from_axis_angle(axis, 0.03) @ true_R,
        rotation_from_axis_angle(axis, -0.03) @ true_R,
        true_R,
    ]
    R_avg = ef.average_rotations(samples)
    assert_close(R_avg, true_R, tol=1e-6, msg="symmetric noise should average out")


def test_average_rotations_requires_at_least_one_sample():
    try:
        ef.average_rotations([])
        assert False, "expected ValueError on empty input"
    except ValueError:
        pass


def test_average_relative_poses_translation_is_mean():
    R = np.eye(3)
    samples = [(R, np.array([1.0, 2.0, 3.0])),
               (R, np.array([1.2, 1.8, 3.4])),
               (R, np.array([0.8, 2.2, 2.6]))]
    _, t_avg = ef.average_relative_poses(samples)
    assert_close(t_avg, [1.0, 2.0, 3.0], tol=1e-9)


def test_average_relative_poses_matches_manual_rotation_average():
    rng = np.random.default_rng(4)
    rotations = [rotation_from_axis_angle(rng.normal(size=3), rng.normal(scale=0.02))
                 for _ in range(5)]
    translations = [rng.normal(size=3) for _ in range(5)]
    samples = list(zip(rotations, translations))

    R_avg, t_avg = ef.average_relative_poses(samples)
    assert_close(R_avg, ef.average_rotations(rotations), tol=1e-9)
    assert_close(t_avg, np.mean(translations, axis=0), tol=1e-9)


def test_average_relative_poses_requires_at_least_one_sample():
    try:
        ef.average_relative_poses([])
        assert False, "expected ValueError on empty input"
    except ValueError:
        pass


def test_rotation_angle_deg_identity_is_zero():
    assert_close(ef.rotation_angle_deg(np.eye(3)), 0.0, tol=1e-9)


def test_rotation_angle_deg_matches_known_axis_angle():
    R = rotation_from_axis_angle([0, 0, 1], np.radians(30))
    assert_close(ef.rotation_angle_deg(R), 30.0, tol=1e-6)


def test_average_relative_poses_robust_rejects_flip_ambiguity_outliers():
    true_R = np.eye(3)
    true_t = np.array([0.3, 0.0, 0.0])
    rng = np.random.default_rng(7)
    good = [(rotation_from_axis_angle(rng.normal(size=3), rng.normal(scale=0.01)) @ true_R,
             true_t + rng.normal(scale=0.002, size=3))
            for _ in range(20)]
    # near-180-degree "flip" outliers, far from the true pose
    flips = [(rotation_from_axis_angle([0, 1, 0], np.pi) @ true_R, true_t + np.array([0.5, 0, 0]))
              for _ in range(4)]
    samples = good + flips

    R_fit, t_fit, n_inliers, n_total = ef.average_relative_poses_robust(samples)
    assert n_total == len(samples)
    assert n_inliers == len(good), f"expected {len(good)} inliers, got {n_inliers}"
    assert n_inliers < n_total, "flip outliers should have been rejected"
    assert_close(R_fit, true_R, tol=1e-2, msg="robust fit should ignore flip outliers")
    assert_close(t_fit, true_t, tol=1e-2, msg="robust fit should ignore flip outliers")


def test_average_relative_poses_robust_keeps_all_when_no_outliers():
    R = np.eye(3)
    samples = [(R, np.array([1.0, 0.0, 0.0])), (R, np.array([1.01, 0.0, 0.0]))]
    R_fit, t_fit, n_inliers, n_total = ef.average_relative_poses_robust(samples)
    assert n_inliers == n_total == 2


def test_average_rotations_weighted_biases_toward_higher_weight():
    R_a = rotation_from_axis_angle([0, 0, 1], 0.0)
    R_b = rotation_from_axis_angle([0, 0, 1], np.radians(90))
    R_heavy_a = ef.average_rotations([R_a, R_b], weights=[100.0, 1.0])
    R_heavy_b = ef.average_rotations([R_a, R_b], weights=[1.0, 100.0])
    assert ef.rotation_angle_deg(R_a.T @ R_heavy_a) < 5.0, \
        "heavily-weighted sample should dominate the average"
    assert ef.rotation_angle_deg(R_b.T @ R_heavy_b) < 5.0, \
        "heavily-weighted sample should dominate the average"


def test_average_rotations_weights_length_mismatch_raises():
    try:
        ef.average_rotations([np.eye(3), np.eye(3)], weights=[1.0])
        assert False, "expected ValueError on mismatched weights length"
    except ValueError:
        pass


def test_average_rotations_default_weights_match_unweighted_call():
    rng = np.random.default_rng(9)
    rotations = [rotation_from_axis_angle(rng.normal(size=3), rng.normal(scale=0.1))
                 for _ in range(4)]
    assert_close(ef.average_rotations(rotations),
                 ef.average_rotations(rotations, weights=[1.0, 1.0, 1.0, 1.0]), tol=1e-9)


def test_average_relative_poses_weighted_translation_is_weighted_mean():
    R = np.eye(3)
    samples = [(R, np.array([0.0, 0.0, 0.0])), (R, np.array([10.0, 0.0, 0.0]))]
    _, t_avg = ef.average_relative_poses(samples, weights=[3.0, 1.0])
    assert_close(t_avg, [2.5, 0.0, 0.0], tol=1e-9)


def test_average_relative_poses_weights_length_mismatch_raises():
    try:
        ef.average_relative_poses([(np.eye(3), np.zeros(3))], weights=[1.0, 2.0])
        assert False, "expected ValueError on mismatched weights length"
    except ValueError:
        pass


def test_average_relative_poses_robust_requires_at_least_one_sample():
    try:
        ef.average_relative_poses_robust([])
        assert False, "expected ValueError on empty input"
    except ValueError:
        pass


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
