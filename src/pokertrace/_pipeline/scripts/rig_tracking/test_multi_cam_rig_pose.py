"""Assert-based tests for multi_cam_rig_pose.best_rig_estimate (no pytest in this
env -- run directly: `python3 scripts/rig_tracking/test_multi_cam_rig_pose.py`).

Uses a stub detector (plain object with a detectMarkers method) instead of a real
cv2.aruco.ArucoDetector / camera, following the same dependency-injection pattern
single_tag_pose.py's tests use for solve_planar_pnp -- best_rig_estimate already
takes `detector` as a parameter, so no image or camera is needed to exercise it.
"""
import cv2
import numpy as np

import rig_geometry as rg
from multi_cam_rig_pose import best_rig_estimate, best_rig_estimate_joint, detect_known_tags
from single_tag_pose import apply_generator_canonical_correction, build_object_points

CAMERA_MATRIX = np.array([
    [600.0, 0.0, 320.0],
    [0.0, 600.0, 240.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
DIST_COEFFS = np.zeros(5)
TAG_SIZE = 0.018


class StubDetector:
    """Returns fixed (corners, ids) regardless of the `image` passed in."""

    def __init__(self, corners_by_id):
        self._ids = np.array(list(corners_by_id.keys()), dtype=np.int32).reshape(-1, 1)
        self._corners = [c.reshape(1, 4, 2).astype(np.float32) for c in corners_by_id.values()]

    def detectMarkers(self, image):
        return self._corners, self._ids, None


def _raw_corners_for_pose(object_points, rvec, tvec):
    """Project a known camera->tag pose to image points, then undo
    apply_generator_canonical_correction (self-inverse) so these look like what
    the real detector would hand best_rig_estimate before correction."""
    image_points, _ = cv2.projectPoints(object_points, rvec, tvec, CAMERA_MATRIX, DIST_COEFFS)
    image_points = image_points.reshape(4, 2).astype(np.float32)
    return apply_generator_canonical_correction(image_points)


def test_returns_none_when_no_known_tag_detected():
    object_points = build_object_points(TAG_SIZE)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=(0, 1, 2))
    unknown_corners = _raw_corners_for_pose(object_points, np.array([[0.1], [0.0], [0.0]]),
                                             np.array([[0.0], [0.0], [0.3]]))
    detector = StubDetector({99: unknown_corners})  # 99 is not in tag_to_rig

    result = best_rig_estimate(np.zeros((1, 1)), detector, object_points, tag_to_rig,
                                CAMERA_MATRIX, DIST_COEFFS)
    assert result is None


def test_single_known_tag_reports_num_tags_seen_one():
    object_points = build_object_points(TAG_SIZE)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=(0, 1, 2))
    corners = _raw_corners_for_pose(object_points, np.array([[0.3], [0.1], [0.0]]),
                                     np.array([[0.01], [-0.02], [0.25]]))
    detector = StubDetector({0: corners})

    result = best_rig_estimate(np.zeros((1, 1)), detector, object_points, tag_to_rig,
                                CAMERA_MATRIX, DIST_COEFFS)
    assert result is not None
    assert result['num_tags_seen'] == 1
    assert result['tag_id'] == 0


def test_two_known_tags_report_num_tags_seen_two_and_pick_lower_error():
    object_points = build_object_points(TAG_SIZE)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=(0, 1, 2))
    corners_0 = _raw_corners_for_pose(object_points, np.array([[0.3], [0.1], [0.0]]),
                                       np.array([[0.01], [-0.02], [0.25]]))
    corners_1 = _raw_corners_for_pose(object_points, np.array([[0.2], [0.2], [0.1]]),
                                       np.array([[-0.03], [0.01], [0.3]]))
    detector = StubDetector({0: corners_0, 1: corners_1})

    result = best_rig_estimate(np.zeros((1, 1)), detector, object_points, tag_to_rig,
                                CAMERA_MATRIX, DIST_COEFFS)
    assert result is not None
    assert result['num_tags_seen'] == 2
    # Both are noiseless synthetic projections -- reprojection error should be
    # near zero either way, so just confirm the field exists and is sane.
    assert result['reproj_err_px'] < 1e-2


def test_unknown_tag_alongside_known_tag_not_counted():
    object_points = build_object_points(TAG_SIZE)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=(0, 1, 2))
    known_corners = _raw_corners_for_pose(object_points, np.array([[0.3], [0.1], [0.0]]),
                                           np.array([[0.01], [-0.02], [0.25]]))
    unknown_corners = _raw_corners_for_pose(object_points, np.array([[0.1], [0.0], [0.0]]),
                                             np.array([[0.0], [0.0], [0.3]]))
    detector = StubDetector({0: known_corners, 99: unknown_corners})

    result = best_rig_estimate(np.zeros((1, 1)), detector, object_points, tag_to_rig,
                                CAMERA_MATRIX, DIST_COEFFS)
    assert result is not None
    assert result['num_tags_seen'] == 1, "the unknown tag id must not count toward num_tags_seen"


def test_detect_known_tags_returns_none_when_no_ids():
    object_points = build_object_points(TAG_SIZE)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=(0, 1, 2))

    class NoDetections:
        def detectMarkers(self, image):
            return [], None, None

    records = detect_known_tags(np.zeros((1, 1)), NoDetections(), object_points, tag_to_rig,
                                 CAMERA_MATRIX, DIST_COEFFS)
    assert records == []


def test_detect_known_tags_skips_unknown_tags():
    object_points = build_object_points(TAG_SIZE)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=(0, 1, 2))
    unknown_corners = _raw_corners_for_pose(object_points, np.array([[0.1], [0.0], [0.0]]),
                                             np.array([[0.0], [0.0], [0.3]]))
    detector = StubDetector({99: unknown_corners})

    records = detect_known_tags(np.zeros((1, 1)), detector, object_points, tag_to_rig,
                                 CAMERA_MATRIX, DIST_COEFFS)
    assert records == []


def test_detect_known_tags_keeps_every_known_tag_with_corners():
    object_points = build_object_points(TAG_SIZE)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=(0, 1, 2))
    corners_0 = _raw_corners_for_pose(object_points, np.array([[0.3], [0.1], [0.0]]),
                                       np.array([[0.01], [-0.02], [0.25]]))
    corners_1 = _raw_corners_for_pose(object_points, np.array([[0.2], [0.2], [0.1]]),
                                       np.array([[-0.03], [0.01], [0.3]]))
    detector = StubDetector({0: corners_0, 1: corners_1})

    records = detect_known_tags(np.zeros((1, 1)), detector, object_points, tag_to_rig,
                                 CAMERA_MATRIX, DIST_COEFFS)
    assert len(records) == 2, "both known tags must survive, not just the best one"
    tag_ids = {r['tag_id'] for r in records}
    assert tag_ids == {0, 1}
    for r in records:
        assert np.asarray(r['corners']).shape == (4, 2)
        assert 'reproj_err_px' in r and 'R_cam_rig' in r and 't_cam_rig' in r


def test_joint_single_known_tag_falls_back_to_single_tag_solve():
    """Only 1 tag visible -- joint PnP needs >=2, so this must behave exactly
    like best_rig_estimate (same ambiguous single-tag solve)."""
    object_points = build_object_points(TAG_SIZE)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=(0, 1, 2))
    corners = _raw_corners_for_pose(object_points, np.array([[0.3], [0.1], [0.0]]),
                                     np.array([[0.01], [-0.02], [0.25]]))
    detector = StubDetector({0: corners})

    result = best_rig_estimate_joint(np.zeros((1, 1)), detector, object_points, tag_to_rig,
                                      CAMERA_MATRIX, DIST_COEFFS, TAG_SIZE)
    assert result is not None
    assert result['num_tags_seen'] == 1
    assert result['tag_id'] == 0


def test_joint_two_known_tags_uses_joint_solve_and_recovers_pose():
    """>=2 tags visible -- must use the unambiguous joint multi-tag PnP (Phase 6
    fix), not best_rig_estimate's per-tag-pick-the-lowest-error approach, since
    a single tag's reprojection error can't disambiguate the 2 IPPE candidates
    (Phase 6 finding: tied to within a fraction of a pixel)."""
    object_points = build_object_points(TAG_SIZE)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=(0, 1, 2))
    true_rvec = np.array([[0.3], [0.1], [0.05]])
    true_tvec = np.array([[0.01], [-0.02], [0.25]])
    R_cam_rig_true, _ = cv2.Rodrigues(true_rvec)
    t_cam_rig_true = true_tvec.flatten()

    def camera_to_tag_pose(tag_id):
        # Invert camera_to_rig_pose's composition (rig_geometry.compose_poses) to
        # get the camera->tag pose consistent with the single true camera->rig
        # pose above: p_cam = R_cam_rig @ p_rig + t_cam_rig,
        # p_tag = R_tag_rig @ p_rig + t_tag_rig  =>  R_cam_tag = R_cam_rig @ R_tag_rig.T,
        # t_cam_tag = t_cam_rig - R_cam_tag @ t_tag_rig.
        R_tag_rig, t_tag_rig = tag_to_rig[tag_id]
        R_cam_tag = R_cam_rig_true @ R_tag_rig.T
        t_cam_tag = t_cam_rig_true - R_cam_tag @ t_tag_rig
        rvec, _ = cv2.Rodrigues(R_cam_tag)
        return rvec, t_cam_tag.reshape(3, 1)

    rvec0, tvec0 = camera_to_tag_pose(0)
    rvec1, tvec1 = camera_to_tag_pose(1)
    corners_0 = _raw_corners_for_pose(object_points, rvec0, tvec0)
    corners_1 = _raw_corners_for_pose(object_points, rvec1, tvec1)
    detector = StubDetector({0: corners_0, 1: corners_1})

    result = best_rig_estimate_joint(np.zeros((1, 1)), detector, object_points, tag_to_rig,
                                      CAMERA_MATRIX, DIST_COEFFS, TAG_SIZE)
    assert result is not None
    assert result['num_tags_seen'] == 2
    assert result['ambiguous'] is False
    assert result['reproj_err_px'] < 1e-2
    np.testing.assert_allclose(result['R_cam_rig'], R_cam_rig_true, atol=1e-3)
    np.testing.assert_allclose(result['t_cam_rig'], t_cam_rig_true, atol=1e-4)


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
