"""Assert-based tests for board_pose.py (no pytest in this env -- run directly:
`python3 scripts/scene_mesh/test_board_pose.py`). Follows multi_cam_rig_pose.py's
precedent: a stub detector (plain object with detectMarkers) instead of a real
cv2.aruco.ArucoDetector/camera, so detect_board_tag is testable without an image."""
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
from single_tag_pose import apply_generator_canonical_correction, build_object_points

import board_pose as bp

CAMERA_MATRIX = np.array([
    [600.0, 0.0, 320.0],
    [0.0, 600.0, 240.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
DIST_COEFFS = np.zeros(5)
TAG_SIZE = 0.064  # board_tag_size_mm = 64, per A2


class StubDetector:
    def __init__(self, corners_by_id):
        self._ids = np.array(list(corners_by_id.keys()), dtype=np.int32).reshape(-1, 1)
        self._corners = [c.reshape(1, 4, 2).astype(np.float32) for c in corners_by_id.values()]

    def detectMarkers(self, image):
        return self._corners, self._ids, None


def _raw_corners_for_pose(object_points, rvec, tvec):
    image_points, _ = cv2.projectPoints(object_points, rvec, tvec, CAMERA_MATRIX, DIST_COEFFS)
    image_points = image_points.reshape(4, 2).astype(np.float32)
    return apply_generator_canonical_correction(image_points)


def test_detect_board_tag_returns_none_when_tag_not_seen():
    object_points = build_object_points(TAG_SIZE)
    corners = _raw_corners_for_pose(object_points, np.array([[0.1], [0.0], [0.0]]),
                                     np.array([[0.0], [0.0], [0.3]]))
    detector = StubDetector({11: corners})  # only tag 11, we ask for tag 10

    result = bp.detect_board_tag(np.zeros((1, 1)), detector, 10, object_points,
                                  CAMERA_MATRIX, DIST_COEFFS)
    assert result is None


def test_detect_board_tag_ignores_other_known_ids_present_in_same_frame():
    # tags 11/12/13 also visible (the rest of the 4-tag board) -- only 10 is asked for
    object_points = build_object_points(TAG_SIZE)
    corners_10 = _raw_corners_for_pose(object_points, np.array([[0.3], [0.1], [0.0]]),
                                        np.array([[0.01], [-0.02], [0.6]]))
    corners_11 = _raw_corners_for_pose(object_points, np.array([[0.2], [0.2], [0.1]]),
                                        np.array([[0.08], [-0.02], [0.6]]))
    detector = StubDetector({10: corners_10, 11: corners_11})

    result = bp.detect_board_tag(np.zeros((1, 1)), detector, 10, object_points,
                                  CAMERA_MATRIX, DIST_COEFFS)
    assert result is not None
    R_cam_tag, t_cam_tag, reproj_err_px, ambiguous = result
    assert R_cam_tag.shape == (3, 3)
    assert reproj_err_px < 1e-2


def test_fuse_board_pose_estimates_empty_returns_none():
    assert bp.fuse_board_pose_estimates([]) is None


def test_fuse_board_pose_estimates_single_estimate_returned_unchanged():
    R = np.eye(3)
    t = np.array([0.5, 0.1, 0.2])
    R_fused, t_fused = bp.fuse_board_pose_estimates([(R, t, 1.0)])
    assert np.allclose(R_fused, R)
    assert np.allclose(t_fused, t)


def test_fuse_board_pose_estimates_averages_translation():
    R = np.eye(3)
    t_a = np.array([0.0, 0.0, 0.6])
    t_b = np.array([0.02, 0.0, 0.6])  # 2cm off -- a noisier second observation
    R_fused, t_fused = bp.fuse_board_pose_estimates([(R, t_a, 1.0), (R, t_b, 1.0)])
    assert np.allclose(t_fused, [0.01, 0.0, 0.6], atol=1e-6)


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
