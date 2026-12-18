"""Assert-based tests for project_candidates.py (no pytest in this env --
run directly: `~/.sam2_venv/bin/python3 scripts/sparse_tracking/test_project_candidates.py`;
needs Open3D >=0.19 for RaycastingScene, only present in ~/.sam2_venv)."""
import os
import sys

import numpy as np
import open3d as o3d

sys.path.append(os.path.dirname(__file__))
import project_candidates as pc


def _identity_camera_K():
    return np.array([[100.0, 0.0, 50.0],
                      [0.0, 100.0, 50.0],
                      [0.0, 0.0, 1.0]])


def _quad_mesh(z=0.0, half_size=1.0):
    """A single flat 2-triangle quad centered at (0, 0, z), normal +z."""
    v = np.array([
        [-half_size, -half_size, z], [half_size, -half_size, z],
        [half_size, half_size, z], [-half_size, half_size, z],
    ])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),
                                      o3d.utility.Vector3iVector(tris))
    return mesh


def test_project_point_at_principal_axis_lands_on_principal_point():
    K = _identity_camera_K()
    R_world_cam = np.eye(3)
    t_world_cam = np.array([0.0, 0.0, 0.0])
    point_world = np.array([0.0, 0.0, 2.0])  # straight ahead
    uv = pc.project_point(K, R_world_cam, t_world_cam, point_world)
    assert uv is not None
    assert np.allclose(uv, (50.0, 50.0), atol=1e-9)


def test_project_point_behind_camera_returns_none():
    K = _identity_camera_K()
    R_world_cam = np.eye(3)
    t_world_cam = np.array([0.0, 0.0, 0.0])
    point_world = np.array([0.0, 0.0, -2.0])  # behind the camera
    assert pc.project_point(K, R_world_cam, t_world_cam, point_world) is None


def test_project_point_respects_camera_pose_not_just_identity():
    K = _identity_camera_K()
    # camera sits at world (0,0,5) looking back toward -z (world +z is "up"
    # in this synthetic setup, i.e. R_world_cam maps cam +z axis to world -z).
    R_world_cam = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    t_world_cam = np.array([0.0, 0.0, 5.0])
    point_world = np.array([0.0, 0.0, 2.0])  # 3 units in front of the camera along its +z
    uv = pc.project_point(K, R_world_cam, t_world_cam, point_world)
    assert uv is not None
    assert np.allclose(uv, (50.0, 50.0), atol=1e-9)


def test_in_bounds_true_inside_false_outside():
    image_size = (640, 480)
    assert pc.in_bounds((320.0, 240.0), image_size)
    assert pc.in_bounds((0.0, 0.0), image_size)
    assert not pc.in_bounds((640.0, 240.0), image_size)  # exclusive upper bound
    assert not pc.in_bounds((-1.0, 240.0), image_size)
    assert not pc.in_bounds((320.0, 480.0), image_size)


def test_cast_visibility_true_for_a_point_facing_the_camera():
    mesh = _quad_mesh(z=0.0)
    scene = pc.build_raycasting_scene(mesh)
    camera_world = np.array([0.0, 0.0, 5.0])
    points_world = np.array([[0.0, 0.0, 0.0]])  # dead center of the quad
    result = pc.cast_visibility(scene, camera_world, points_world)
    assert result.tolist() == [True]


def test_cast_visibility_false_when_a_nearer_occluder_blocks_the_ray():
    # Two parallel quads: a near one at z=1 (closer to the camera at z=5)
    # directly between the camera and a far one at z=0. The far quad's
    # center point must be reported occluded.
    near = _quad_mesh(z=1.0)
    far = _quad_mesh(z=0.0)
    combined_v = np.vstack([np.asarray(near.vertices), np.asarray(far.vertices)])
    combined_t = np.vstack([np.asarray(near.triangles),
                             np.asarray(far.triangles) + len(near.vertices)])
    combined = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(combined_v),
                                          o3d.utility.Vector3iVector(combined_t))
    scene = pc.build_raycasting_scene(combined)
    camera_world = np.array([0.0, 0.0, 5.0])
    far_center = np.array([[0.0, 0.0, 0.0]])
    result = pc.cast_visibility(scene, camera_world, far_center)
    assert result.tolist() == [False]


def test_cast_visibility_vectorized_matches_per_point_expectations():
    mesh = _quad_mesh(z=0.0, half_size=1.0)
    scene = pc.build_raycasting_scene(mesh)
    camera_world = np.array([0.0, 0.0, 5.0])
    points_world = np.array([
        [0.0, 0.0, 0.0],    # on the quad -- visible
        [5.0, 5.0, 0.0],    # off the quad entirely -- ray misses the mesh -> not visible
    ])
    result = pc.cast_visibility(scene, camera_world, points_world)
    assert result.tolist() == [True, False]


def test_camera_reliability_weights_down_weights_only_the_named_camera():
    serials = ['104122064031', '104122064169', '145522066514']
    weights = pc.camera_reliability_weights(serials, unreliable_serial='145522066514',
                                             unreliable_weight=0.2)
    assert weights.tolist() == [1.0, 1.0, 0.2]


def test_project_candidates_end_to_end_on_a_synthetic_single_camera_scene():
    mesh = _quad_mesh(z=0.0, half_size=1.0)
    scene = pc.build_raycasting_scene(mesh)
    serials = ['camA']
    # camera forward (+z in its own frame) points toward world -z, i.e. down
    # at the quad -- same convention as test_project_point_respects_camera_pose_not_just_identity.
    R_world_cam = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    camera_poses = {'camA': (R_world_cam, np.array([0.0, 0.0, 5.0]))}
    K_by_serial = {'camA': _identity_camera_K()}
    image_size_by_serial = {'camA': (100, 100)}
    xyz_world = np.array([
        [0.0, 0.0, 0.0],   # on-quad, in-frustum, unoccluded -> visible
        [0.0, 0.0, 10.0],  # behind the camera -> not visible, uv is NaN
    ])

    uv, visibility = pc.project_candidates(xyz_world, serials, camera_poses, K_by_serial,
                                            image_size_by_serial, scene)
    assert uv.shape == (2, 1, 2)
    assert visibility.shape == (2, 1)
    assert visibility[0, 0] == True
    assert visibility[1, 0] == False
    assert np.allclose(uv[0, 0], (50.0, 50.0))
    assert np.all(np.isnan(uv[1, 0]))


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
