"""Assert-based tests for registration_validation.py (no pytest in this env -- run
directly: `python3 scripts/scene_mesh/test_registration_validation.py`). Synthetic
matched corners + a known transform, following grid_pose's/mesh_align's own
synthetic-fixture precedent -- `validate_session` (file I/O + real detector) is exercised
against the real session instead, not unit-tested here."""
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_geometry as rg

import registration_validation as rv

IDENTITY_T = (1.0, np.eye(3), np.zeros(3))


def _random_corners_by_tag(tag_ids=(10, 11), seed=0):
    rng = np.random.default_rng(seed)
    return {tag_id: rng.normal(size=(4, 3)) for tag_id in tag_ids}


# ---- corner_alignment_error_3d ----

def test_corner_alignment_error_3d_zero_for_identical_registered_points():
    corners = _random_corners_by_tag()
    result = rv.corner_alignment_error_3d(IDENTITY_T, corners, IDENTITY_T, corners)
    assert result['mean_error_mm'] < 1e-9
    assert result['rms_error_mm'] < 1e-9
    assert result['num_corners'] == 8


def test_corner_alignment_error_3d_matches_known_offset():
    corners = _random_corners_by_tag()
    offset = np.array([0.01, 0.0, 0.0])  # 10mm along X
    T_P = (1.0, np.eye(3), offset)
    result = rv.corner_alignment_error_3d(T_P, corners, IDENTITY_T, corners)
    assert np.isclose(result['mean_error_mm'], 10.0, atol=1e-6)
    assert np.isclose(result['max_error_mm'], 10.0, atol=1e-6)


def test_corner_alignment_error_3d_only_scores_common_tags():
    Y_corners_P = _random_corners_by_tag(tag_ids=(10, 11, 99))
    X_corners_G = _random_corners_by_tag(tag_ids=(10, 11))
    result = rv.corner_alignment_error_3d(IDENTITY_T, Y_corners_P, IDENTITY_T, X_corners_G)
    assert result['num_corners'] == 8  # tag 99 excluded, not raised on


def test_corner_alignment_error_3d_raises_when_no_tag_in_common():
    a = _random_corners_by_tag(tag_ids=(10,))
    b = _random_corners_by_tag(tag_ids=(99,))
    try:
        rv.corner_alignment_error_3d(IDENTITY_T, a, IDENTITY_T, b)
        assert False, "expected ValueError"
    except ValueError:
        pass


# ---- reprojection_error_registered_corners ----

def _synthetic_camera(eye=(0.0, 0.0, -1.0), target=(0.0, 0.0, 0.0)):
    import cv2
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    R_world_cam = np.column_stack([right, -true_up, forward])
    t_world_cam = eye
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    return K, np.zeros(5), R_world_cam, t_world_cam


def test_reprojection_error_registered_corners_zero_for_consistent_data():
    import cv2
    K, dist, R_world_cam, t_world_cam = _synthetic_camera()
    camera_params = {'cam0': (K, dist)}
    world_transforms = {'cam0': (R_world_cam, t_world_cam)}

    Y_corners_P = {10: np.array([[-0.05, -0.05, 0.0], [0.05, -0.05, 0.0],
                                  [0.05, 0.05, 0.0], [-0.05, 0.05, 0.0]])}
    R_cam_world, t_cam_world = rg.invert_pose(R_world_cam, t_world_cam)
    corners_C = (R_cam_world @ Y_corners_P[10].T).T + t_cam_world
    pixels, _ = cv2.projectPoints(corners_C, np.zeros(3), np.zeros(3), K, dist)
    pixels = pixels.reshape(4, 2)

    observations = [{'camera_serial': 'cam0', 'tag_id': 10, 'corner_id': i, 'pixel': pixels[i]}
                     for i in range(4)]

    result = rv.reprojection_error_registered_corners(IDENTITY_T, Y_corners_P, camera_params,
                                                        world_transforms, observations)
    assert result['overall_rmse_px'] < 1e-6
    assert result['num_observations_used'] == 4
    assert result['per_camera_rmse_px']['cam0'] < 1e-6


def test_reprojection_error_registered_corners_detects_known_pixel_offset():
    import cv2
    K, dist, R_world_cam, t_world_cam = _synthetic_camera()
    camera_params = {'cam0': (K, dist)}
    world_transforms = {'cam0': (R_world_cam, t_world_cam)}

    Y_corners_P = {10: np.array([[-0.05, -0.05, 0.0], [0.05, -0.05, 0.0],
                                  [0.05, 0.05, 0.0], [-0.05, 0.05, 0.0]])}
    R_cam_world, t_cam_world = rg.invert_pose(R_world_cam, t_world_cam)
    corners_C = (R_cam_world @ Y_corners_P[10].T).T + t_cam_world
    pixels, _ = cv2.projectPoints(corners_C, np.zeros(3), np.zeros(3), K, dist)
    pixels = pixels.reshape(4, 2) + np.array([3.0, 4.0])  # inject a known 5px offset

    observations = [{'camera_serial': 'cam0', 'tag_id': 10, 'corner_id': i, 'pixel': pixels[i]}
                     for i in range(4)]

    result = rv.reprojection_error_registered_corners(IDENTITY_T, Y_corners_P, camera_params,
                                                        world_transforms, observations)
    assert np.isclose(result['overall_rmse_px'], 5.0, atol=1e-6)


def test_reprojection_error_registered_corners_ignores_unmatched_tags():
    K, dist, R_world_cam, t_world_cam = _synthetic_camera()
    camera_params = {'cam0': (K, dist)}
    world_transforms = {'cam0': (R_world_cam, t_world_cam)}
    Y_corners_P = {10: np.zeros((4, 3))}
    observations = [{'camera_serial': 'cam0', 'tag_id': 99, 'corner_id': 0,
                      'pixel': np.array([100.0, 100.0])}]
    try:
        rv.reprojection_error_registered_corners(IDENTITY_T, Y_corners_P, camera_params,
                                                   world_transforms, observations)
        assert False, "expected ValueError"
    except ValueError:
        pass


# ---- build_registration_metrics ----

def test_build_registration_metrics_matches_doc_schema():
    import cv2
    K, dist, R_world_cam, t_world_cam = _synthetic_camera()
    camera_params = {'cam0': (K, dist)}
    world_transforms = {'cam0': (R_world_cam, t_world_cam)}
    corners = {10: np.array([[-0.05, -0.05, 0.0], [0.05, -0.05, 0.0],
                              [0.05, 0.05, 0.0], [-0.05, 0.05, 0.0]])}
    R_cam_world, t_cam_world = rg.invert_pose(R_world_cam, t_world_cam)
    corners_C = (R_cam_world @ corners[10].T).T + t_cam_world
    pixels, _ = cv2.projectPoints(corners_C, np.zeros(3), np.zeros(3), K, dist)
    observations = [{'camera_serial': 'cam0', 'tag_id': 10, 'corner_id': i,
                      'pixel': pixels.reshape(4, 2)[i]} for i in range(4)]

    metrics = rv.build_registration_metrics(IDENTITY_T, corners, IDENTITY_T, corners,
                                             camera_params, world_transforms, observations)
    expected_keys = {'polycam_scale', 'num_correspondences', 'mean_3d_error_mm',
                      'median_3d_error_mm', 'rms_3d_error_mm', 'max_3d_error_mm',
                      'per_camera_reprojection_rmse_px', 'overall_reprojection_rmse_px'}
    assert expected_keys.issubset(metrics.keys())
    assert metrics['polycam_scale'] == 1.0
    assert metrics['mean_3d_error_mm'] < 1e-9
    assert metrics['overall_reprojection_rmse_px'] < 1e-6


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
        except Exception as exc:
            failures += 1
            print(f"ERROR {test.__name__}: {exc!r}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
