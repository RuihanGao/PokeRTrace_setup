"""Assert-based tests for triangulate_and_validate.py (no pytest in this env
-- run directly: `~/.sam2_venv/bin/python3 scripts/sparse_tracking/test_triangulate_and_validate.py`).
All synthetic, no real session/model dependency -- mirrors
test_project_candidates.py's camera-pose convention (camera looking along
-z in its own frame maps to world +z "up")."""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
import triangulate_and_validate as tv
import project_candidates as pc


def _K():
    return np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])


def _camera_looking_down_minus_z(t_world_cam):
    R_world_cam = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return R_world_cam, np.array(t_world_cam)


def test_build_projection_matrix_matches_project_point_for_a_visible_point():
    K = _K()
    R, t = _camera_looking_down_minus_z([0.0, 0.0, 5.0])
    P = tv.build_projection_matrix(K, R, t)
    point_world = np.array([0.1, -0.2, 2.0])
    u, v, depth = tv.project_with_matrix(P, point_world)
    assert depth > 0
    uv_expected = pc.project_point(K, R, t, point_world)
    assert np.allclose((u, v), uv_expected, atol=1e-9)


def test_project_with_matrix_reports_nonpositive_depth_behind_camera():
    K = _K()
    R, t = _camera_looking_down_minus_z([0.0, 0.0, 5.0])
    P = tv.build_projection_matrix(K, R, t)
    _, _, depth = tv.project_with_matrix(P, np.array([0.0, 0.0, 10.0]))  # behind camera
    assert depth <= 0


def test_triangulate_linear_recovers_exact_point_from_two_noise_free_cameras():
    K = _K()
    cams = [_camera_looking_down_minus_z([-0.5, 0.0, 5.0]),
            _camera_looking_down_minus_z([0.5, 0.0, 5.0])]
    P_list = [tv.build_projection_matrix(K, R, t) for R, t in cams]
    true_xyz = np.array([0.05, 0.03, 1.0])
    uv_list = [tv.project_with_matrix(P, true_xyz)[:2] for P in P_list]
    xyz = tv.triangulate_linear(P_list, uv_list, weights=[1.0, 1.0])
    assert np.allclose(xyz, true_xyz, atol=1e-6)


def test_huber_weights_full_weight_within_delta_and_downweights_beyond():
    w = tv.huber_weights([1.0, 10.0], delta=5.0)
    assert np.allclose(w, [1.0, 0.5])


def test_triangulate_robust_downweights_a_single_outlier_camera():
    # Baseline/depth ratio ~0.5 (not the razor-shallow ~0.1 of the other
    # tests' geometry) -- with a very shallow baseline, a single 15-40px
    # outlier already makes even the *initial equal-weight* DLT solution
    # wildly wrong (verified empirically: it swings the solved depth by
    # 4x), which no amount of Huber reweighting can recover from since the
    # very first residual computation is already garbage for every camera,
    # not just the corrupted one. This wider-baseline setup keeps the
    # initial estimate close enough to true for IRLS to actually isolate
    # and downweight just the bad view, which is the behavior under test.
    K = np.array([[200.0, 0.0, 50.0], [0.0, 200.0, 50.0], [0.0, 0.0, 1.0]])
    cams = [_camera_looking_down_minus_z([-0.3, 0.0, 1.2]),
            _camera_looking_down_minus_z([0.3, 0.0, 1.2]),
            _camera_looking_down_minus_z([0.0, 0.4, 1.2])]
    P_list = [tv.build_projection_matrix(K, R, t) for R, t in cams]
    true_xyz = np.array([0.02, -0.01, 0.2])
    uv_list = [list(tv.project_with_matrix(P, true_xyz)[:2]) for P in P_list]
    uv_list[2][0] += 15.0  # inject an outlier in camera 2's u pixel only
    xyz, weights = tv.triangulate_robust(P_list, uv_list, prior_weights=[1.0, 1.0, 1.0])
    assert np.allclose(xyz, true_xyz, atol=0.02)
    assert weights[2] < weights[0]
    naive_xyz = tv.triangulate_linear(P_list, uv_list, weights=[1.0, 1.0, 1.0])
    assert np.linalg.norm(xyz - true_xyz) < np.linalg.norm(naive_xyz - true_xyz)


def test_triangulate_frame_point_returns_none_with_fewer_than_two_cameras():
    K = _K()
    R, t = _camera_looking_down_minus_z([0.0, 0.0, 5.0])
    P = tv.build_projection_matrix(K, R, t)
    xyz, errors = tv.triangulate_frame_point(
        {0: P}, uv_row=np.array([[50.0, 50.0]]), visible_indices=np.array([0]),
        prior_weight_by_index={0: 1.0})
    assert xyz is None and errors == {}


def test_triangulate_frame_point_returns_none_when_solution_lands_behind_a_camera():
    # Two cameras both looking at +z from z=5, but feed them uv consistent
    # with a point *behind* one of them (z=10, beyond both camera centers'
    # far side is impossible here, so instead construct degenerate
    # parallel-ray uv that solves to a point behind camera 0).
    K = _K()
    R, t = _camera_looking_down_minus_z([0.0, 0.0, 5.0])
    P = tv.build_projection_matrix(K, R, t)
    # A second "camera" at the exact same pose duplicated -- with identical
    # uv this is a degenerate (rank-deficient) system; use it only to check
    # the behind-camera guard fires when we hand it uv from a point behind
    # the shared camera pose instead of solving through triangulate_linear.
    # Simpler: directly craft P_list/uv_list where the analytic solution is
    # behind cam already known to be true_xyz behind the camera.
    behind_xyz = np.array([0.0, 0.0, 10.0])  # behind cam looking toward -z from z=5... wait
    # cam faces -z from t=(0,0,5), so points with world z < 5 are in front.
    # Craft two side-by-side cameras and a point at world z=6 (behind both).
    cams = [_camera_looking_down_minus_z([-0.5, 0.0, 5.0]),
            _camera_looking_down_minus_z([0.5, 0.0, 5.0])]
    P_list_bad = [tv.build_projection_matrix(K, R, t) for R, t in cams]
    behind_xyz = np.array([0.0, 0.0, 6.0])
    # uv computed via the raw homogeneous math (not project_with_matrix's
    # early-return), so we get pixels even though the point is behind.
    uv_row = np.array([tv.project_with_matrix(P_list_bad[0], behind_xyz)[:2],
                        tv.project_with_matrix(P_list_bad[1], behind_xyz)[:2]])
    P_by_index = {0: P_list_bad[0], 1: P_list_bad[1]}
    xyz, errors = tv.triangulate_frame_point(
        P_by_index, uv_row, visible_indices=np.array([0, 1]),
        prior_weight_by_index={0: 1.0, 1: 1.0})
    assert xyz is None and errors == {}


def test_triangulate_frame_point_reports_per_camera_reprojection_error():
    K = _K()
    cams = [_camera_looking_down_minus_z([-0.5, 0.0, 5.0]),
            _camera_looking_down_minus_z([0.5, 0.0, 5.0])]
    P_by_index = {i: tv.build_projection_matrix(K, R, t) for i, (R, t) in enumerate(cams)}
    true_xyz = np.array([0.0, 0.0, 1.0])
    uv_row = np.array([list(tv.project_with_matrix(P_by_index[i], true_xyz)[:2])
                        for i in range(2)])
    uv_row[1, 0] += 3.0  # small known perturbation on camera 1 only
    xyz, errors = tv.triangulate_frame_point(
        P_by_index, uv_row, visible_indices=np.array([0, 1]),
        prior_weight_by_index={0: 1.0, 1: 1.0})
    assert xyz is not None
    assert errors[0] < errors[1]  # camera 0 (unperturbed) should reproject better


def test_run_triangulation_shapes_and_skips_frames_with_lt2_visible_cameras():
    K = _K()
    cams = [_camera_looking_down_minus_z([-0.5, 0.0, 5.0]),
            _camera_looking_down_minus_z([0.5, 0.0, 5.0]),
            _camera_looking_down_minus_z([0.0, 0.6, 5.0])]
    P_by_index = {i: tv.build_projection_matrix(K, R, t) for i, (R, t) in enumerate(cams)}
    n_points, n_frames, n_cams = 2, 2, 3
    true_xyz = np.array([0.0, 0.0, 1.0])
    uv = np.full((n_points, n_frames, n_cams, 2), np.nan)
    visibility = np.zeros((n_points, n_frames, n_cams), dtype=bool)
    for i in (0, 1):
        uv[0, 0, i] = tv.project_with_matrix(P_by_index[i], true_xyz)[:2]
        visibility[0, 0, i] = True
    uv[0, 1, 0] = tv.project_with_matrix(P_by_index[0], true_xyz)[:2]
    visibility[0, 1, 0] = True  # only 1 camera visible this frame

    xyz_out, valid_out, err_out = tv.run_triangulation(
        uv, visibility, P_by_index, prior_weight_by_index={0: 1.0, 1: 1.0, 2: 1.0})

    assert xyz_out.shape == (n_points, n_frames, 3)
    assert valid_out.shape == (n_points, n_frames)
    assert err_out.shape == (n_points, n_frames, n_cams)
    assert valid_out[0, 0] == True
    assert np.allclose(xyz_out[0, 0], true_xyz, atol=1e-6)
    assert valid_out[0, 1] == False
    assert np.all(np.isnan(xyz_out[0, 1]))
    assert valid_out[1].sum() == 0
    assert np.all(np.isnan(xyz_out[1]))


def test_mask_excluded_cameras_zeroes_only_the_named_columns():
    visibility = np.ones((2, 3, 3), dtype=bool)
    serials = ['A', 'B', 'C']
    out, excluded = tv.mask_excluded_cameras(visibility, serials, ['C'])
    assert excluded == [2]
    assert out[:, :, 2].sum() == 0
    assert out[:, :, 0].all() and out[:, :, 1].all()
    # input untouched (copy, not in-place).
    assert visibility.all()
    out2, excluded2 = tv.mask_excluded_cameras(visibility, serials, [])
    assert excluded2 == [] and out2.all()


def test_excluding_a_static_camera_stops_it_damping_real_motion():
    """The concrete failure mode `mask_excluded_cameras` exists for: a camera
    whose 2D observation is *self-consistent but stuck* (it tracks a static
    background region whose ray still passes through the rest-pose 3D point,
    because its query pixel was produced by projecting that very point
    through its own wrong camera model). Such a camera reprojects near-zero
    yet pins the triangulated point in place, so down-weighting alone leaves
    the recovered motion too small."""
    K = _K()
    cams = [_camera_looking_down_minus_z([-1.5, 0.0, 3.0]),
            _camera_looking_down_minus_z([1.5, 0.0, 3.0]),
            _camera_looking_down_minus_z([0.0, 1.5, 3.0])]
    P_by_index = {i: tv.build_projection_matrix(K, R, t) for i, (R, t) in enumerate(cams)}
    rest = np.array([0.0, 0.0, 1.0])
    moved = np.array([0.06, 0.0, 1.0])

    uv = np.full((1, 1, 3, 2), np.nan)
    visibility = np.ones((1, 1, 3), dtype=bool)
    # cameras 0 and 1 see the real (moved) point; camera 2 is stuck reporting
    # the pixel the *rest* point projected to through its own model.
    for i in (0, 1):
        uv[0, 0, i] = tv.project_with_matrix(P_by_index[i], moved)[:2]
    uv[0, 0, 2] = tv.project_with_matrix(P_by_index[2], rest)[:2]
    priors = {0: 1.0, 1: 1.0, 2: 0.2}

    xyz_all, valid_all, _ = tv.run_triangulation(uv, visibility, P_by_index, priors)
    vis_excl, _ = tv.mask_excluded_cameras(visibility, ['A', 'B', 'C'], ['C'])
    xyz_excl, valid_excl, _ = tv.run_triangulation(uv, vis_excl, P_by_index, priors)

    assert valid_all[0, 0] and valid_excl[0, 0]
    true_disp = np.linalg.norm(moved - rest)
    disp_all = np.linalg.norm(xyz_all[0, 0] - rest)
    disp_excl = np.linalg.norm(xyz_excl[0, 0] - rest)
    # excluding the stuck camera recovers the true displacement...
    assert abs(disp_excl - true_disp) < 1e-6
    # ...while keeping it (even at prior weight 0.2) measurably damps it.
    assert disp_all < 0.95 * true_disp


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
