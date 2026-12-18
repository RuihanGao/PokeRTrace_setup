"""Assert-based tests for offline_tag_diagnostic.py's pure comparison logic (no
pytest in this env -- run directly: `python3 scripts/rig_tracking/test_offline_tag_diagnostic.py`).

Only `tag_to_tag_empirical`, `rotation_angle_deg`, and `pairwise_diagnostics` are
pure/testable without a live camera or real corner detections -- the PnP-solving
step (`solve_all_tags`) is a cv2 boundary function with no synthetic-image fixture,
same untested-boundary precedent as multi_cam_rig_pose.detect_known_tags (itself
built from these same tested rig_geometry primitives).
"""
import numpy as np

import rig_geometry as rg
from offline_tag_diagnostic import pairwise_diagnostics, rotation_angle_deg, tag_to_tag_empirical


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def _rotation_about_z(angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_rotation_angle_deg_identity_and_known_angle():
    assert abs(rotation_angle_deg(np.eye(3))) < 1e-9
    R = _rotation_about_z(np.radians(30.0))
    assert abs(rotation_angle_deg(R) - 30.0) < 1e-6


def test_tag_to_tag_empirical_matches_model_for_perfect_synthetic_rig():
    # Build a synthetic "camera" that sees tags 0 and 1 exactly where the model
    # (rig_geometry, perfect geometry) predicts, then confirm the empirical
    # tag0->tag1 transform recovered from those two camera-frame poses exactly
    # matches rg.tag_to_tag_transform's own prediction -- i.e. zero model-vs-
    # empirical error when the "detections" are noiseless and geometry is exact.
    tag_to_rig = rg.build_tag_to_rig_transforms(radius_m=0.02, tilt_deg=45.0)

    # Arbitrary camera pose relative to the rig center.
    R_cam_rig = _rotation_about_z(np.radians(17.0))
    t_cam_rig = np.array([0.05, -0.02, 0.6])

    poses = {}
    for tag_id, (R_tag_rig, t_tag_rig) in tag_to_rig.items():
        R_rig_tag, t_rig_tag = rg.invert_pose(R_tag_rig, t_tag_rig)
        R_cam_tag, t_cam_tag = rg.compose_poses(R_cam_rig, t_cam_rig, R_rig_tag, t_rig_tag)
        poses[tag_id] = (R_cam_tag, t_cam_tag)

    R_emp, t_emp = tag_to_tag_empirical(*poses[0], *poses[1])
    R_model, t_model = rg.tag_to_tag_transform(0, 1, tag_to_rig)
    assert_close(R_emp, R_model, tol=1e-9, msg="empirical rotation should exactly match model")
    assert_close(t_emp, t_model, tol=1e-9, msg="empirical translation should exactly match model")


def test_pairwise_diagnostics_reports_zero_error_for_perfect_rig():
    tag_to_rig = rg.build_tag_to_rig_transforms(radius_m=0.01934, tilt_deg=45.0)
    R_cam_rig = np.eye(3)
    t_cam_rig = np.array([0.0, 0.0, 0.5])
    poses = {}
    for tag_id, (R_tag_rig, t_tag_rig) in tag_to_rig.items():
        R_rig_tag, t_rig_tag = rg.invert_pose(R_tag_rig, t_tag_rig)
        R_cam_tag, t_cam_tag = rg.compose_poses(R_cam_rig, t_cam_rig, R_rig_tag, t_rig_tag)
        poses[tag_id] = (R_cam_tag, t_cam_tag)

    results = pairwise_diagnostics(poses, tag_to_rig)
    assert len(results) == 3, f"expected 3 pairs from 3 tags, got {len(results)}"
    for r in results:
        assert r['rot_diff_deg'] < 1e-4, r
        assert r['trans_diff_cm'] < 1e-6, r


def test_pairwise_diagnostics_detects_a_deliberately_wrong_model():
    # Same perfect synthetic detections, but tag_to_rig built from a deliberately
    # wrong radius -- pairwise_diagnostics should report a large translation error,
    # confirming it's actually sensitive to a geometry mismatch (not vacuously zero).
    tag_to_rig_truth = rg.build_tag_to_rig_transforms(radius_m=0.01934, tilt_deg=45.0)
    tag_to_rig_wrong = rg.build_tag_to_rig_transforms(radius_m=0.05, tilt_deg=45.0)
    R_cam_rig = np.eye(3)
    t_cam_rig = np.array([0.0, 0.0, 0.5])
    poses = {}
    for tag_id, (R_tag_rig, t_tag_rig) in tag_to_rig_truth.items():
        R_rig_tag, t_rig_tag = rg.invert_pose(R_tag_rig, t_tag_rig)
        R_cam_tag, t_cam_tag = rg.compose_poses(R_cam_rig, t_cam_rig, R_rig_tag, t_rig_tag)
        poses[tag_id] = (R_cam_tag, t_cam_tag)

    results = pairwise_diagnostics(poses, tag_to_rig_wrong)
    assert all(r['trans_diff_cm'] > 1.0 for r in results), results


def test_pairwise_diagnostics_skips_pairs_with_fewer_than_two_tags():
    tag_to_rig = rg.build_tag_to_rig_transforms(radius_m=0.01934, tilt_deg=45.0)
    poses = {0: (np.eye(3), np.array([0.0, 0.0, 0.5]))}
    results = pairwise_diagnostics(poses, tag_to_rig)
    assert results == []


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
