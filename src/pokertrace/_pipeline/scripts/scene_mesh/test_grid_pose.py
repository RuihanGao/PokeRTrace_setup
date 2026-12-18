"""Assert-based tests for grid_pose.py (no pytest in this env -- run directly:
`python3 scripts/scene_mesh/test_grid_pose.py`). Synthetic multi-camera fixtures with a
known ground-truth T_{W<-G} and known tag layout (mirrors multi_cam_rig_pose.py's/
board_pose.py's stub-detector precedent, but at the observations-list level since
grid_pose's solve functions take pre-collected observations, not raw images) --
`solve_joint_grid_pose`/`calibrate_board_geometry` never see an image or a detector in
these tests, only the (observations, camera_params, world_transforms) contract."""
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_geometry as rg

import grid_pose as gp

CAMERA_MATRIX = np.array([
    [800.0, 0.0, 320.0],
    [0.0, 800.0, 240.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
DIST_COEFFS = np.zeros(5)

# Ground truth T_{W<-G}: a nontrivial rotation+translation, small enough to keep the
# synthetic grid comfortably inside all 3 cameras' fields of view.
_RVEC_WG_TRUE = np.array([0.15, -0.25, 0.4])
R_WG_TRUE, _ = cv2.Rodrigues(_RVEC_WG_TRUE)
T_WG_TRUE = np.array([0.08, -0.05, 0.03])


def _look_at_world_pose(eye, target, up=(0.0, 1.0, 0.0)):
    """T_{W<-C} for a camera at `eye` looking at `target` -- OpenCV pinhole convention
    (points in front of the camera have positive Z in the camera frame)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, forward)
    R_world_cam = np.column_stack([right, -true_up, forward])
    return R_world_cam, eye


def _synthetic_world_transforms():
    target = T_WG_TRUE
    eyes = [(0.3, 0.35, -0.6), (-0.4, 0.3, -0.65), (0.05, -0.45, -0.7)]
    serials = ['cam_a', 'cam_b', 'cam_c']
    return {serial: _look_at_world_pose(eye, target) for serial, eye in zip(serials, eyes)}


def _synthetic_camera_params(serials):
    return {serial: (CAMERA_MATRIX, DIST_COEFFS) for serial in serials}


def _project_corners(grid_corners_G, world_transforms, R_wg=R_WG_TRUE, t_wg=T_WG_TRUE):
    """{serial: {tag_id: 4x2 pixel array}} -- noise-free ground-truth projections."""
    result = {}
    for serial, (R_world_cam, t_world_cam) in world_transforms.items():
        R_cam_world, t_cam_world = rg.invert_pose(R_world_cam, t_world_cam)
        per_tag = {}
        for tag_id, corners_G in grid_corners_G.items():
            corners_W = (R_wg @ corners_G.T).T + t_wg
            corners_C = (R_cam_world @ corners_W.T).T + t_cam_world
            assert np.all(corners_C[:, 2] > 0), "synthetic fixture: point behind camera"
            pixels, _ = cv2.projectPoints(corners_C, np.zeros(3), np.zeros(3),
                                           CAMERA_MATRIX, DIST_COEFFS)
            per_tag[tag_id] = pixels.reshape(4, 2)
        result[serial] = per_tag
    return result


def _observations_from_projections(projections, num_frames=1, noise_std=0.0, rng=None):
    observations = []
    for frame_index in range(num_frames):
        for serial, per_tag in projections.items():
            for tag_id, pixels in per_tag.items():
                noisy = pixels if noise_std == 0.0 else pixels + rng.normal(0, noise_std, pixels.shape)
                for corner_id in range(4):
                    observations.append({
                        'frame_index': frame_index, 'camera_serial': serial, 'tag_id': tag_id,
                        'corner_id': corner_id, 'pixel': noisy[corner_id],
                    })
    return observations


# ---- build_measured_grid_geometry ----

def test_build_measured_grid_geometry_pitch_matches_gap_plus_tag_size():
    corners = gp.build_measured_grid_geometry(gap_h_m=0.025, gap_v_m=0.030, tag_size_m=0.064)
    center_10 = corners[10].mean(axis=0)
    center_11 = corners[11].mean(axis=0)
    center_12 = corners[12].mean(axis=0)
    center_13 = corners[13].mean(axis=0)

    assert np.allclose(np.linalg.norm(center_11 - center_10), 0.089, atol=1e-9)
    assert np.allclose(np.linalg.norm(center_12 - center_10), 0.094, atol=1e-9)
    # perfect-rectangle assumption: tag 13 = tag 11's offset + tag 12's offset
    assert np.allclose(center_13 - center_10, (center_11 - center_10) + (center_12 - center_10))


def test_build_measured_grid_geometry_reference_tag_is_untranslated():
    corners = gp.build_measured_grid_geometry()
    assert np.allclose(corners[10].mean(axis=0), 0.0)


# ---- solve_joint_grid_pose ----

def test_solve_joint_grid_pose_recovers_known_pose_noise_free():
    grid_corners_G = gp.build_measured_grid_geometry()
    world_transforms = _synthetic_world_transforms()
    camera_params = _synthetic_camera_params(world_transforms.keys())
    projections = _project_corners(grid_corners_G, world_transforms)
    observations = _observations_from_projections(projections)

    result = gp.solve_joint_grid_pose(observations, camera_params, world_transforms,
                                       grid_corners_G, reject_outliers=False)

    assert result['optimizer_success']
    assert result['mean_reprojection_error_px'] < 1e-3
    angle_err = rg.compose_poses(result['R'].T, np.zeros(3), R_WG_TRUE, np.zeros(3))[0]
    angle_deg = np.degrees(np.arccos(np.clip((np.trace(angle_err) - 1) / 2, -1, 1)))
    assert angle_deg < 0.01
    assert np.allclose(result['t'], T_WG_TRUE, atol=1e-4)


def test_solve_joint_grid_pose_uses_all_cameras():
    grid_corners_G = gp.build_measured_grid_geometry()
    world_transforms = _synthetic_world_transforms()
    camera_params = _synthetic_camera_params(world_transforms.keys())
    projections = _project_corners(grid_corners_G, world_transforms)
    observations = _observations_from_projections(projections)

    result = gp.solve_joint_grid_pose(observations, camera_params, world_transforms,
                                       grid_corners_G, reject_outliers=False)
    assert result['num_cameras'] == 3
    assert set(result['per_camera_rmse_px'].keys()) == {'cam_a', 'cam_b', 'cam_c'}
    assert result['num_observations'] == 3 * 4 * 4  # 3 cams x 4 tags x 4 corners


def test_solve_joint_grid_pose_rejects_injected_outliers():
    grid_corners_G = gp.build_measured_grid_geometry()
    world_transforms = _synthetic_world_transforms()
    camera_params = _synthetic_camera_params(world_transforms.keys())
    projections = _project_corners(grid_corners_G, world_transforms)
    rng = np.random.default_rng(0)
    observations = _observations_from_projections(projections, num_frames=8, noise_std=0.2, rng=rng)

    # Inject a handful of grossly wrong corner observations (simulating a bad detection).
    for i in (0, 17, 33, 50):
        observations[i]['pixel'] = observations[i]['pixel'] + np.array([80.0, -60.0])

    result = gp.solve_joint_grid_pose(observations, camera_params, world_transforms,
                                       grid_corners_G, reject_outliers=True)

    assert result['num_outliers_rejected'] >= 4
    assert result['mean_reprojection_error_px'] < 1.0
    assert np.linalg.norm(result['t'] - T_WG_TRUE) < 0.002


def test_solve_joint_grid_pose_raises_on_empty_observations():
    grid_corners_G = gp.build_measured_grid_geometry()
    try:
        gp.solve_joint_grid_pose([], {}, {}, grid_corners_G)
        assert False, "expected ValueError"
    except ValueError:
        pass


# ---- calibrate_board_geometry ----

def test_calibrate_board_geometry_recovers_known_offsets_noise_free():
    grid_corners_G = gp.build_measured_grid_geometry()
    world_transforms = _synthetic_world_transforms()
    camera_params = _synthetic_camera_params(world_transforms.keys())
    projections = _project_corners(grid_corners_G, world_transforms)
    observations = _observations_from_projections(projections)

    result = gp.calibrate_board_geometry(observations, camera_params, world_transforms,
                                          reject_outliers=False)

    assert result['optimizer_success']
    assert result['mean_reprojection_error_px'] < 1e-2

    true_offsets = {
        11: grid_corners_G[11].mean(axis=0) - grid_corners_G[10].mean(axis=0),
        12: grid_corners_G[12].mean(axis=0) - grid_corners_G[10].mean(axis=0),
        13: grid_corners_G[13].mean(axis=0) - grid_corners_G[10].mean(axis=0),
    }
    for tag_id, true_t in true_offsets.items():
        fitted_t = np.array(result['tag_offsets'][tag_id]['t'])
        assert np.allclose(fitted_t, true_t, atol=1e-3), f"tag {tag_id}: {fitted_t} vs {true_t}"
        fitted_R = np.array(result['tag_offsets'][tag_id]['R'])
        assert np.allclose(fitted_R, np.eye(3), atol=1e-3)


# ---- compare_geometries ----

def test_compare_geometries_zero_when_identical():
    grid_corners_G = gp.build_measured_grid_geometry()
    empirical_offsets = {
        str(tag_id): {'R': np.eye(3).tolist(),
                       't': (grid_corners_G[tag_id].mean(axis=0)).tolist()}
        for tag_id in (11, 12, 13)
    }
    diffs = gp.compare_geometries(grid_corners_G, empirical_offsets)
    for tag_id, d in diffs.items():
        assert d['center_diff_mm'] < 1e-6
        assert d['max_corner_diff_mm'] < 1e-6


def test_compare_geometries_reports_nonzero_offset():
    grid_corners_G = gp.build_measured_grid_geometry()
    empirical_offsets = {
        '11': {'R': np.eye(3).tolist(),
               't': (grid_corners_G[11].mean(axis=0) + np.array([0.005, 0, 0])).tolist()},
    }
    diffs = gp.compare_geometries(grid_corners_G, empirical_offsets)
    assert np.isclose(diffs[11]['center_diff_mm'], 5.0, atol=1e-3)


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
