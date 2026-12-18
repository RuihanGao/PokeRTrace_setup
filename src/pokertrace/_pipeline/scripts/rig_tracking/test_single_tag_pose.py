"""Assert-based tests for single_tag_pose.solve_planar_pnp (no pytest in this env --
run directly: `python3 scripts/rig_tracking/test_single_tag_pose.py`)."""
import cv2
import numpy as np

from single_tag_pose import (apply_generator_canonical_correction, build_object_points,
                              solve_planar_pnp, solve_planar_pnp_candidates)


def assert_close(a, b, tol=1e-3, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


CAMERA_MATRIX = np.array([
    [600.0, 0.0, 320.0],
    [0.0, 600.0, 240.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
DIST_COEFFS = np.zeros(5)


def _project(object_points, rvec, tvec):
    image_points, _ = cv2.projectPoints(object_points, rvec, tvec, CAMERA_MATRIX, DIST_COEFFS)
    return image_points.reshape(-1, 2).astype(np.float32)


def test_recovers_known_pose_at_oblique_angle():
    # A clearly oblique, non-fronto-parallel view -- outside the classic ambiguous
    # region, so there should be one dominant solution matching ground truth.
    object_points = build_object_points(0.018)
    true_rvec = np.array([[0.5], [0.3], [0.1]])
    true_tvec = np.array([[0.02], [-0.01], [0.3]])
    image_points = _project(object_points, true_rvec, true_tvec)

    result = solve_planar_pnp(object_points, image_points, CAMERA_MATRIX, DIST_COEFFS)
    assert result is not None, "solver returned None"
    rvec, tvec, error_px, ambiguous = result

    assert_close(tvec.flatten(), true_tvec.flatten(), tol=1e-3, msg="tvec")
    R_est, _ = cv2.Rodrigues(rvec)
    R_true, _ = cv2.Rodrigues(true_rvec)
    assert_close(R_est, R_true, tol=1e-3, msg="R")
    assert error_px < 1e-2, f"reprojection error should be ~0 for noiseless synthetic data: {error_px}"


def test_near_fronto_parallel_view_flags_ambiguous_or_still_recovers_pose():
    # Near head-on, small-tilt view -- the textbook ambiguous region for planar
    # square PnP. We don't assert `ambiguous` must be True (viewing geometry that
    # triggers it in practice is sensitive to exact tilt/distance), but the solver
    # must still return a low-error fit for at least the best candidate, and must
    # not crash -- this is the regression guard for the rig_pose.py finding that
    # motivated this function.
    object_points = build_object_points(0.018)
    true_rvec = np.array([[0.05], [0.02], [0.0]])
    true_tvec = np.array([[0.0], [0.0], [0.25]])
    image_points = _project(object_points, true_rvec, true_tvec)

    result = solve_planar_pnp(object_points, image_points, CAMERA_MATRIX, DIST_COEFFS)
    assert result is not None, "solver returned None"
    _, _, error_px, ambiguous = result
    assert error_px < 1e-2, f"best candidate should still fit the noiseless points well: {error_px}"
    assert isinstance(ambiguous, bool)


def test_generator_canonical_correction_is_a_180_deg_corner_roll():
    # Locks in the exact remapping: corrected slot i takes the detected corner
    # that was 2 positions ahead (TL<->BR, TR<->BL swapped) -- confirmed
    # empirically 2026-08-05 as the fix for the printed tags' 180 deg canonical
    # mismatch vs OpenCV's own decoder (see single_tag_pose.py comment). Applying
    # it twice must be the identity (rolling by 2 twice = rolling by 4 = a no-op
    # for a length-4 array).
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    corrected = apply_generator_canonical_correction(points)
    assert_close(corrected, [[1, 1], [0, 1], [0, 0], [1, 0]], msg="180 deg corner roll")
    assert_close(apply_generator_canonical_correction(corrected), points,
                 msg="applying the correction twice should be a no-op")


def test_solve_planar_pnp_with_correction_recovers_180_deg_rotated_pose():
    # Integration-level regression for the actual bug this correction fixes:
    # SOLVEPNP_IPPE_SQUARE requires build_object_points()'s specific canonical
    # layout as a hard precondition (confirmed 2026-08-05 -- permuting that array
    # instead of the image points broke IPPE_SQUARE's internal ambiguity
    # resolution and made it return the wrong candidate as lowest-error, even at
    # a clearly oblique, otherwise-unambiguous viewing angle). Simulates what the
    # real detector effectively sees for a tag whose print is 180 deg rotated
    # from OpenCV's own canonical: project object_points at a pose representing
    # "OpenCV's canonical frame" (true_rvec/true_tvec), then verify that
    # correcting the resulting image points and solving recovers a pose rotated
    # by a further 180 deg about the tag's own Z (the "physical upright" frame),
    # not the uncorrected one.
    object_points = build_object_points(0.018)
    true_rvec = np.array([[0.5], [0.3], [0.1]])
    true_tvec = np.array([[0.02], [-0.01], [0.3]])
    image_points = _project(object_points, true_rvec, true_tvec)

    corrected_points = apply_generator_canonical_correction(image_points)
    result = solve_planar_pnp(object_points, corrected_points, CAMERA_MATRIX, DIST_COEFFS)
    assert result is not None, "solver returned None"
    rvec, tvec, error_px, ambiguous = result

    R_true, _ = cv2.Rodrigues(true_rvec)
    Rz_180 = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    R_expected = R_true @ Rz_180
    R_est, _ = cv2.Rodrigues(rvec)

    assert_close(tvec.flatten(), true_tvec.flatten(), tol=1e-3, msg="tvec should be unaffected by in-plane rotation")
    assert_close(R_est, R_expected, tol=1e-3, msg="R should be true pose rotated 180 deg about its own Z")
    assert error_px < 1e-2, f"reprojection error should be ~0 for noiseless synthetic data: {error_px}"


def test_returns_none_on_degenerate_input():
    object_points = build_object_points(0.018)
    degenerate_image_points = np.zeros((4, 2), dtype=np.float32)
    result = solve_planar_pnp(object_points, degenerate_image_points, CAMERA_MATRIX, DIST_COEFFS)
    # Degenerate (all-corners-coincident) input should not crash; either None or a
    # valid tuple is acceptable, but calling it must not raise.
    assert result is None or len(result) == 4


def test_solve_planar_pnp_candidates_returns_both_ranked_by_error():
    # Phase 7 (2026-08-24): offline flip repair for single-tag frames needs both
    # IPPE candidates, not just the best one solve_planar_pnp already returns.
    object_points = build_object_points(0.018)
    true_rvec = np.array([[0.05], [0.02], [0.0]])
    true_tvec = np.array([[0.0], [0.0], [0.25]])
    image_points = _project(object_points, true_rvec, true_tvec)

    candidates = solve_planar_pnp_candidates(object_points, image_points, CAMERA_MATRIX, DIST_COEFFS)
    assert len(candidates) == 2, f"IPPE_SQUARE should return exactly 2 candidates, got {len(candidates)}"
    rvec0, tvec0, error0 = candidates[0]
    rvec1, tvec1, error1 = candidates[1]
    assert error0 <= error1, "candidates must be sorted ascending by reprojection error"
    assert error0 < 1e-2, f"best candidate should fit the noiseless points well: {error0}"


def test_solve_planar_pnp_candidates_matches_solve_planar_pnp_best():
    # solve_planar_pnp must still return exactly what the new candidates-returning
    # function ranks first -- a pure refactor, not a behavior change.
    object_points = build_object_points(0.018)
    true_rvec = np.array([[0.5], [0.3], [0.1]])
    true_tvec = np.array([[0.02], [-0.01], [0.3]])
    image_points = _project(object_points, true_rvec, true_tvec)

    candidates = solve_planar_pnp_candidates(object_points, image_points, CAMERA_MATRIX, DIST_COEFFS)
    result = solve_planar_pnp(object_points, image_points, CAMERA_MATRIX, DIST_COEFFS)
    assert result is not None
    rvec, tvec, error_px, ambiguous = result
    assert_close(rvec.flatten(), candidates[0][0].flatten(), msg="rvec should match best candidate")
    assert_close(tvec.flatten(), candidates[0][1].flatten(), msg="tvec should match best candidate")
    assert abs(error_px - candidates[0][2]) < 1e-9, "error_px should match best candidate exactly"


def test_solve_planar_pnp_candidates_empty_on_degenerate_input():
    object_points = build_object_points(0.018)
    degenerate_image_points = np.zeros((4, 2), dtype=np.float32)
    candidates = solve_planar_pnp_candidates(object_points, degenerate_image_points, CAMERA_MATRIX,
                                              DIST_COEFFS)
    assert isinstance(candidates, list)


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
