"""Assert-based tests for multi_tag_pnp.py (no pytest -- run directly:
`python3 scripts/rig_tracking/test_multi_tag_pnp.py`).

Phase 6 follow-up: single-tag solve_planar_pnp is essentially always tied
between its 2 IPPE candidates for the rig's 18mm tags at ~0.5m (empirically
confirmed 2026-08-24: reprojection-error gap 0.07-0.16px across 3836 static-
clip detections, two orders of magnitude below normal corner-detection noise
-- see logs/20260824). A single tag's 4 coplanar points can't break that
ambiguity by construction. Jointly solving with >=2 of the rig's 3 tags (each
tilted differently in azimuth, so their combined corners are NOT coplanar)
should give the solver a real out-of-plane baseline to disambiguate.
"""
import numpy as np
import cv2

import extrinsics_fit as ef
import rig_geometry as rg
import multi_tag_pnp as mtp
from single_tag_pose import build_object_points


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


SYNTHETIC_K = np.array([
    [700.0, 0.0, 320.0],
    [0.0, 700.0, 240.0],
    [0.0, 0.0, 1.0],
])
SYNTHETIC_DIST = np.zeros(5)


def project_tag_corners(R_cam_rig, t_cam_rig, tag_id, tag_size, tag_to_rig):
    """Synthetic image corners for one tag, as seen by a camera at the given
    camera->rig_center pose -- the inverse of what solve_joint_multi_tag_pnp
    is trying to recover, used to build closed-loop tests."""
    R_tag_rig, t_tag_rig = tag_to_rig[tag_id]
    R_rig_tag, t_rig_tag = rg.invert_pose(R_tag_rig, t_tag_rig)
    object_points_tag = build_object_points(tag_size)
    object_points_rig = (R_rig_tag @ object_points_tag.T).T + t_rig_tag
    object_points_cam = (R_cam_rig @ object_points_rig.T).T + t_cam_rig
    rvec, _ = cv2.Rodrigues(R_cam_rig)
    image_points, _ = cv2.projectPoints(
        object_points_cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), SYNTHETIC_K, SYNTHETIC_DIST)
    return image_points.reshape(4, 2)


def test_build_rig_frame_object_points_places_tag_centroid_at_known_radius():
    tag_size = 0.018
    tag_to_rig = rg.build_tag_to_rig_transforms()
    points = mtp.build_rig_frame_object_points([0, 1, 2], tag_size, tag_to_rig)
    for tag_id in (0, 1, 2):
        centroid = points[tag_id].mean(axis=0)
        radial_dist = np.linalg.norm(centroid[:2])
        assert abs(radial_dist - np.hypot(rg.DEFAULT_RADIUS_M, rg.DEFAULT_TANGENTIAL_OFFSET_M)) < 1e-6, \
            f"tag {tag_id} centroid radial distance {radial_dist} != {rg.DEFAULT_RADIUS_M}"


def test_solve_joint_multi_tag_pnp_recovers_known_camera_pose_two_tags():
    tag_size = 0.018
    tag_to_rig = rg.build_tag_to_rig_transforms()

    # A camera looking roughly down at the rig from 0.5m away, tilted so it
    # can plausibly see 2 adjacent tags at once.
    true_t_cam_rig = np.array([0.05, -0.02, 0.5])
    axis = np.array([1.0, 0.3, 0.0])
    axis = axis / np.linalg.norm(axis)
    true_R_cam_rig, _ = cv2.Rodrigues(axis * np.radians(20.0))

    tag_corners = {}
    for tag_id in (0, 1):
        tag_corners[tag_id] = project_tag_corners(
            true_R_cam_rig, true_t_cam_rig, tag_id, tag_size, tag_to_rig)

    result = mtp.solve_joint_multi_tag_pnp(
        tag_corners, tag_size, tag_to_rig, SYNTHETIC_K, SYNTHETIC_DIST)
    assert result is not None
    R_cam_rig, t_cam_rig, reproj_error = result

    rot_error_deg = ef.rotation_angle_deg(true_R_cam_rig.T @ R_cam_rig)
    trans_error_m = np.linalg.norm(t_cam_rig - true_t_cam_rig)
    assert rot_error_deg < 0.1, f"rotation error {rot_error_deg} deg too large"
    assert trans_error_m < 1e-4, f"translation error {trans_error_m} m too large"
    assert reproj_error < 1e-3, f"reprojection error {reproj_error} px too large for noiseless synthetic case"


def test_solve_joint_multi_tag_pnp_recovers_known_camera_pose_three_tags():
    tag_size = 0.018
    tag_to_rig = rg.build_tag_to_rig_transforms()

    true_t_cam_rig = np.array([-0.03, 0.04, 0.45])
    axis = np.array([-0.2, 1.0, 0.4])
    axis = axis / np.linalg.norm(axis)
    true_R_cam_rig, _ = cv2.Rodrigues(axis * np.radians(35.0))

    tag_corners = {
        tag_id: project_tag_corners(true_R_cam_rig, true_t_cam_rig, tag_id, tag_size, tag_to_rig)
        for tag_id in (0, 1, 2)
    }

    result = mtp.solve_joint_multi_tag_pnp(
        tag_corners, tag_size, tag_to_rig, SYNTHETIC_K, SYNTHETIC_DIST)
    assert result is not None
    R_cam_rig, t_cam_rig, reproj_error = result

    rot_error_deg = ef.rotation_angle_deg(true_R_cam_rig.T @ R_cam_rig)
    trans_error_m = np.linalg.norm(t_cam_rig - true_t_cam_rig)
    assert rot_error_deg < 0.1, f"rotation error {rot_error_deg} deg too large"
    assert trans_error_m < 1e-4, f"translation error {trans_error_m} m too large"


def test_solve_joint_multi_tag_pnp_returns_none_for_fewer_than_two_tags():
    tag_size = 0.018
    tag_to_rig = rg.build_tag_to_rig_transforms()
    true_t_cam_rig = np.array([0.0, 0.0, 0.5])
    true_R_cam_rig = np.eye(3)

    single = {0: project_tag_corners(true_R_cam_rig, true_t_cam_rig, 0, tag_size, tag_to_rig)}
    assert mtp.solve_joint_multi_tag_pnp(single, tag_size, tag_to_rig, SYNTHETIC_K, SYNTHETIC_DIST) is None
    assert mtp.solve_joint_multi_tag_pnp({}, tag_size, tag_to_rig, SYNTHETIC_K, SYNTHETIC_DIST) is None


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
