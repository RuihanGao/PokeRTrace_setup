"""Assert-based tests for mesh_align.py's pure functions (no pytest in this env --
run directly: `python3 scripts/scene_mesh/test_mesh_align.py`). No Open3D viewer, no
hardware -- per the plan, these exercise only umeyama_similarity/crop_to_object/the
world<->mesh composition round-trip, all plain numpy."""
import numpy as np

import mesh_align as ma


def _rotation_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


NONCOLLINEAR_SRC = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.3, 0.6, 0.9],
])


def test_umeyama_recovers_known_transform_exactly_noiseless():
    s_true = 2.5
    R_true = _rotation_from_axis_angle([0.2, 1.0, -0.3], 0.7)
    t_true = np.array([1.0, -2.0, 0.5])
    dst = (s_true * (R_true @ NONCOLLINEAR_SRC.T)).T + t_true

    s, R, t = ma.umeyama_similarity(NONCOLLINEAR_SRC, dst)
    assert abs(s - s_true) < 1e-8
    assert np.allclose(R, R_true, atol=1e-8)
    assert np.allclose(t, t_true, atol=1e-8)


def test_umeyama_stays_close_under_noise():
    rng = np.random.RandomState(0)
    s_true = 1.3
    R_true = _rotation_from_axis_angle([0.0, 0.0, 1.0], 0.4)
    t_true = np.array([0.1, 0.2, 0.3])
    dst_clean = (s_true * (R_true @ NONCOLLINEAR_SRC.T)).T + t_true
    dst_noisy = dst_clean + rng.normal(scale=1e-3, size=dst_clean.shape)

    s, R, t = ma.umeyama_similarity(NONCOLLINEAR_SRC, dst_noisy)
    assert abs(s - s_true) < 0.05
    assert np.allclose(R, R_true, atol=0.05)
    assert np.allclose(t, t_true, atol=0.02)


def test_umeyama_raises_on_collinear_input():
    collinear_src = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    collinear_dst = collinear_src * 2.0 + np.array([1.0, 1.0, 1.0])
    try:
        ma.umeyama_similarity(collinear_src, collinear_dst)
        assert False, "expected ValueError on collinear input"
    except ValueError:
        pass


def test_umeyama_raises_on_too_few_points():
    try:
        ma.umeyama_similarity(NONCOLLINEAR_SRC[:2], NONCOLLINEAR_SRC[:2])
        assert False, "expected ValueError with fewer than 3 points"
    except ValueError:
        pass


def test_crop_to_object_keeps_only_above_plane_within_radius():
    points = np.array([
        [0.0, 0.0, 0.5],    # above plane (z=0), near center -> kept
        [0.0, 0.0, -0.5],   # below plane -> dropped
        [5.0, 5.0, 0.5],    # above plane but far from center -> dropped
        [0.05, 0.0, 0.3],   # above plane, near center -> kept
    ])
    kept = ma.crop_to_object(points, plane_point=[0, 0, 0], plane_normal=[0, 0, 1],
                              center=[0, 0, 0.5], radius=1.0)
    assert len(kept) == 2
    assert any(np.allclose(p, [0.0, 0.0, 0.5]) for p in kept)
    assert any(np.allclose(p, [0.05, 0.0, 0.3]) for p in kept)


def test_apply_and_invert_similarity_round_trips():
    s = 1.7
    R = _rotation_from_axis_angle([0.1, -0.4, 1.0], 1.1)
    t = np.array([0.3, -0.1, 0.2])
    points = NONCOLLINEAR_SRC

    transformed = ma.apply_similarity(points, s, R, t)
    s_inv, R_inv, t_inv = ma.invert_similarity(s, R, t)
    recovered = ma.apply_similarity(transformed, s_inv, R_inv, t_inv)
    assert np.allclose(recovered, points, atol=1e-8)


# ---- guided hand-picking pipeline (route (a) failed on the real scan -- C6's
# fallback: user picks each tag's 4 corners in any order/winding, this figures
# out which picked group is which tag id and which corner is which) ----

SQUARE_LOCAL = np.array([  # a unit square in some tag's own local frame, matching
    [-1.0, 1.0, 0.0],      # build_object_points' TL, TR, BR, BL convention
    [1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
])


def test_resolve_tag_correspondence_recovers_correct_order_from_scrambled_mesh_points():
    s_true, R_true, t_true = 0.05, _rotation_from_axis_angle([0, 0, 1], 0.9), \
        np.array([0.1, 0.2, 0.6])
    world_corners = ma.apply_similarity(SQUARE_LOCAL, s_true, R_true, t_true)
    # mesh points are the SAME physical corners but picked starting from a
    # different corner and in the opposite winding direction
    scrambled_mesh = SQUARE_LOCAL[[2, 1, 0, 3]]

    resolved_mesh, residual = ma.resolve_tag_correspondence(scrambled_mesh, world_corners)
    s, R, t = ma.umeyama_similarity(resolved_mesh, world_corners)
    assert residual < 1e-8
    assert np.allclose(ma.apply_similarity(resolved_mesh, s, R, t), world_corners, atol=1e-8)


def test_match_tag_groups_to_world_assigns_by_relative_layout():
    # 3 "world" tags in a scalene-triangle layout (no rotational symmetry -- unlike
    # a rectangular 2x2 board, whose diagonal-swap ambiguity under pure
    # pairwise-distance matching is a real, separately-documented limitation, see
    # match_tag_groups_to_world's docstring).
    world_corners_by_tag = {
        10: SQUARE_LOCAL + np.array([0.0, 0.0, 0.0]),
        11: SQUARE_LOCAL + np.array([10.0, 0.0, 0.0]),
        12: SQUARE_LOCAL + np.array([2.0, 7.0, 0.0]),
    }
    # Mesh groups: a rigid+scaled copy of the *same relative layout*, supplied in a
    # shuffled order and rotated/scaled/shifted -- matching must use relative
    # geometry, not group order.
    s, R, t = 2.0, _rotation_from_axis_angle([0, 1, 0], 0.3), np.array([1.0, -1.0, 5.0])
    mesh_groups_by_id = {tid: ma.apply_similarity(corners, s, R, t)
                          for tid, corners in world_corners_by_tag.items()}
    mesh_groups = [mesh_groups_by_id[11], mesh_groups_by_id[12], mesh_groups_by_id[10]]

    matched = ma.match_tag_groups_to_world(mesh_groups, world_corners_by_tag)
    assert [tag_id for _, _, tag_id in matched] == [11, 12, 10]


def test_coarse_align_from_picked_corners_recovers_known_transform():
    s_true = 1.8
    R_true = _rotation_from_axis_angle([0.2, 0.4, 1.0], 0.5)
    t_true = np.array([0.2, -0.3, 0.9])
    world_corners_by_tag = {  # scalene spacing (5, 7, sqrt(74)) -- no permutation
        10: SQUARE_LOCAL + np.array([0.0, 0.0, 0.0]),   # symmetry to confound matching,
        11: SQUARE_LOCAL + np.array([5.0, 0.0, 0.0]),   # unlike an equal-legged layout
        12: SQUARE_LOCAL + np.array([0.0, 7.0, 0.0]),
    }
    # "mesh" points: apply the true transform's *inverse* to world points, so
    # applying (s_true, R_true, t_true) to the mesh points recovers world points --
    # i.e. these stand in for corners as measured in the mesh's own frame.
    s_inv, R_inv, t_inv = ma.invert_similarity(s_true, R_true, t_true)
    mesh_groups = [ma.apply_similarity(world_corners_by_tag[tid], s_inv, R_inv, t_inv)[[1, 2, 3, 0]]
                   for tid in (12, 10, 11)]  # shuffled order + rewound corners

    s, R, t, info = ma.coarse_align_from_picked_corners(mesh_groups, world_corners_by_tag)
    assert abs(s - s_true) < 1e-6
    assert np.allclose(R, R_true, atol=1e-6)
    assert np.allclose(t, t_true, atol=1e-6)
    assert set(info['matched_tag_ids']) == {10, 11, 12}


# ---- manual_tag_ids override (2026-08-25 fix): a rectangular 2x2 board's
# pairwise-centroid-distance matching is provably tied between the correct
# assignment and its mirror image (match_tag_groups_to_world's own docstring
# warning) -- confirmed as the real root cause of a genuine flipped/upside-down
# registration on the 2026-08-19 GingerBreadOctopus scan (mesh's own pole+camera
# landmark ended up on the wrong side of the table plane). manual_tag_ids lets a
# caller who has pinned the correct assignment by some independent means (here:
# treating the pole/camera as a 5th correspondence point, see
# _plans/2026-08-25_polycam_world_registration_pipeline_run.md) bypass the
# ambiguous search entirely. ----

# A perfect square layout: pairwise centroid distances are identical under all 4
# rectangle symmetries (identity, 180-rotation, 2 mirrors), so distance-only
# matching genuinely cannot tell them apart -- the worst case the real bug hit.
SQUARE_BOARD_WORLD_CORNERS_BY_TAG = {
    10: SQUARE_LOCAL * 0.03 + np.array([0.0, 0.0, 0.0]),
    11: SQUARE_LOCAL * 0.03 + np.array([1.0, 0.0, 0.0]),
    12: SQUARE_LOCAL * 0.03 + np.array([0.0, 1.0, 0.0]),
    13: SQUARE_LOCAL * 0.03 + np.array([1.0, 1.0, 0.0]),
}


def test_match_tag_groups_to_world_manual_tag_ids_bypasses_search():
    world_corners_by_tag = SQUARE_BOARD_WORLD_CORNERS_BY_TAG
    # mesh groups in arbitrary input order -- manual_tag_ids must control the
    # output regardless of how well (or ambiguously) auto-matching would score it.
    mesh_groups = [world_corners_by_tag[11], world_corners_by_tag[10],
                   world_corners_by_tag[13], world_corners_by_tag[12]]

    matched = ma.match_tag_groups_to_world(mesh_groups, world_corners_by_tag,
                                            manual_tag_ids=[10, 11, 12, 13])
    assert [tag_id for _, _, tag_id in matched] == [10, 11, 12, 13]
    # groups themselves pass through unchanged, just re-labeled/re-paired.
    assert matched[0][0] is mesh_groups[0]
    assert np.array_equal(matched[0][1], world_corners_by_tag[10])


def test_match_tag_groups_to_world_manual_tag_ids_wrong_length_raises():
    world_corners_by_tag = SQUARE_BOARD_WORLD_CORNERS_BY_TAG
    mesh_groups = [world_corners_by_tag[10], world_corners_by_tag[11]]
    try:
        ma.match_tag_groups_to_world(mesh_groups, world_corners_by_tag,
                                      manual_tag_ids=[10, 11, 12])
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_match_tag_groups_to_world_manual_tag_ids_unknown_id_raises():
    world_corners_by_tag = SQUARE_BOARD_WORLD_CORNERS_BY_TAG
    mesh_groups = [world_corners_by_tag[10], world_corners_by_tag[11]]
    try:
        ma.match_tag_groups_to_world(mesh_groups, world_corners_by_tag,
                                      manual_tag_ids=[10, 99])
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_coarse_align_from_picked_corners_manual_tag_ids_recovers_true_transform_on_symmetric_board():
    # Regression test for the real bug: on a perfectly symmetric board, the
    # auto-matcher's distance-only search cannot distinguish the correct
    # assignment from its mirror image (both score identically) -- so an
    # end-to-end caller relying on auto-matching alone has no guarantee of
    # recovering s_true/R_true/t_true here. manual_tag_ids must recover it exactly.
    s_true = 1.4
    R_true = _rotation_from_axis_angle([0.1, 0.3, 1.0], 0.6)
    t_true = np.array([0.3, -0.2, 0.8])
    world_corners_by_tag = SQUARE_BOARD_WORLD_CORNERS_BY_TAG

    s_inv, R_inv, t_inv = ma.invert_similarity(s_true, R_true, t_true)
    # mesh groups shuffled + rewound, but the TRUE physical correspondence is
    # [11, 10, 13, 12] (i.e. mesh_groups[0] is actually tag 11's corners, etc.)
    true_order = [11, 10, 13, 12]
    mesh_groups = [ma.apply_similarity(world_corners_by_tag[tid], s_inv, R_inv, t_inv)[[2, 3, 0, 1]]
                   for tid in true_order]

    s, R, t, info = ma.coarse_align_from_picked_corners(
        mesh_groups, world_corners_by_tag, manual_tag_ids=true_order)
    assert abs(s - s_true) < 1e-6
    assert np.allclose(R, R_true, atol=1e-6)
    assert np.allclose(t, t_true, atol=1e-6)
    assert info['matched_tag_ids'] == true_order


# ---- ray-triangle intersection (backs backproject_pixel_via_raycast, used by
# pick_board_corners_2d.py's 2D-click fallback after Open3D's 3D point-picking
# proved to have a systemic HiDPI click-coordinate bug on this machine) ----

def _unit_square_mesh():
    # a 2x2 flat quad (as 2 triangles) in the XY plane at Z=0, spanning
    # [-1,1]x[-1,1] -- simple enough to hand-verify intersections against.
    verts = np.array([
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    return verts, tris


def test_ray_triangle_intersect_hits_center_of_quad():
    verts, tris = _unit_square_mesh()
    t_hit = ma._ray_triangle_intersect_nearest(
        np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, -1.0]), verts, tris)
    assert t_hit is not None
    assert abs(t_hit - 5.0) < 1e-9


def test_ray_triangle_intersect_misses_outside_quad():
    verts, tris = _unit_square_mesh()
    t_hit = ma._ray_triangle_intersect_nearest(
        np.array([5.0, 5.0, 5.0]), np.array([0.0, 0.0, -1.0]), verts, tris)
    assert t_hit is None


def test_backproject_pixel_via_raycast_recovers_known_point():
    verts, tris = _unit_square_mesh()
    scene = (verts, tris)
    # Identity-ish camera looking straight down the -Z axis from (0.3, -0.2, 5.0):
    # pixel (cx, cy) should back-project to (0.3, -0.2, 0.0) on the quad.
    camera_matrix = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1.0]])
    R_cam_world = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    t_cam_world = -R_cam_world @ np.array([0.3, -0.2, 5.0])

    point = ma.backproject_pixel_via_raycast(scene, 320.0, 240.0, camera_matrix,
                                              R_cam_world, t_cam_world)
    assert point is not None
    assert np.allclose(point, [0.3, -0.2, 0.0], atol=1e-6)


# ---- C7 fine stage: similarity<->4x4 matrix, depth backprojection, table-plane
# fit, and scaled ICP refinement ----

def test_similarity_matrix_round_trips_through_decompose():
    s = 1.3
    R = _rotation_from_axis_angle([0.0, 1.0, 0.0], 0.4)
    t = np.array([0.1, -0.2, 0.3])
    M = ma.similarity_matrix(s, R, t)
    s2, R2, t2 = ma.decompose_similarity_matrix(M)
    assert abs(s2 - s) < 1e-9
    assert np.allclose(R2, R, atol=1e-9)
    assert np.allclose(t2, t, atol=1e-9)


def test_decompose_similarity_matrix_orthonormalizes_noisy_rotation_block():
    s, R, t = 0.9, _rotation_from_axis_angle([1.0, 0.0, 0.0], 1.2), np.array([0.0, 0.1, 0.2])
    M = ma.similarity_matrix(s, R, t)
    rng = np.random.RandomState(2)
    M[:3, :3] += rng.normal(scale=1e-6, size=(3, 3))  # numerical ICP-output-level noise
    s2, R2, t2 = ma.decompose_similarity_matrix(M)
    assert abs(s2 - s) < 1e-4
    assert np.allclose(R2 @ R2.T, np.eye(3), atol=1e-8)  # still exactly orthonormal
    assert np.allclose(R2, R, atol=1e-4)


def test_backproject_depth_to_points_recovers_known_point_and_drops_invalid():
    depth_m = np.array([[0.0, 2.0], [0.0, 0.0]])  # only pixel (row=0, col=1) is valid
    pts = ma.backproject_depth_to_points(depth_m, fx=500.0, fy=500.0, ppx=0.0, ppy=0.0,
                                          min_depth=0.1, max_depth=5.0)
    assert pts.shape == (1, 3)
    assert np.allclose(pts[0], [0.004, 0.0, 2.0])  # x=(1-0)/500*2, y=(0-0)/500*2, z=2.0


def test_backproject_depth_to_points_all_invalid_returns_empty():
    depth_m = np.zeros((3, 3))
    pts = ma.backproject_depth_to_points(depth_m, fx=500.0, fy=500.0, ppx=1.0, ppy=1.0)
    assert pts.shape == (0, 3)


def test_fit_table_plane_recovers_known_plane_and_orients_by_reference():
    world_corners_by_tag = {
        10: np.array([[0.0, 0.0, 0.5], [0.1, 0.0, 0.5], [0.1, 0.1, 0.5], [0.0, 0.1, 0.5]]),
        11: np.array([[1.0, 0.0, 0.5], [1.1, 0.0, 0.5], [1.1, 0.1, 0.5], [1.0, 0.1, 0.5]]),
    }
    centroid, normal = ma.fit_table_plane(world_corners_by_tag,
                                           reference_normal=np.array([0.0, 0.0, 1.0]))
    assert abs(centroid[2] - 0.5) < 1e-9
    assert np.allclose(np.abs(normal), [0.0, 0.0, 1.0], atol=1e-9)
    assert normal[2] > 0  # flipped to agree with reference_normal, not the arbitrary SVD sign


def test_fit_table_plane_flips_to_disagree_with_negated_reference():
    world_corners_by_tag = {
        10: np.array([[0.0, 0.0, 0.5], [0.1, 0.0, 0.5], [0.1, 0.1, 0.5], [0.0, 0.1, 0.5]]),
        11: np.array([[1.0, 0.0, 0.5], [1.1, 0.0, 0.5], [1.1, 0.1, 0.5], [1.0, 0.1, 0.5]]),
    }
    _, normal = ma.fit_table_plane(world_corners_by_tag, reference_normal=np.array([0.0, 0.0, -1.0]))
    assert normal[2] < 0


def test_run_fine_icp_raises_on_empty_point_sets():
    try:
        ma.run_fine_icp(np.zeros((0, 3)), np.zeros((5, 3)), 1.0, np.eye(3), np.zeros(3))
        assert False, "expected ValueError on empty source points"
    except ValueError:
        pass


def test_run_fine_icp_recovers_known_transform_from_perturbed_init():
    rng = np.random.RandomState(1)
    mesh_points = rng.normal(scale=0.1, size=(300, 3)) + np.array([0.02, 0.0, 0.05])
    s_true = 1.05
    R_true = _rotation_from_axis_angle([0.1, 0.2, 1.0], 0.3)
    t_true = np.array([0.3, -0.1, 0.6])
    world_points = ma.apply_similarity(mesh_points, s_true, R_true, t_true)

    # Perturbed initial guess -- close but not exact, standing in for a real
    # coarse stage's residual error (C6's real run was off by ~2% in scale).
    init_s = s_true * 1.02
    init_R = _rotation_from_axis_angle([0.1, 0.2, 1.0], 0.35)
    init_t = t_true + np.array([0.01, -0.01, 0.005])

    result = ma.run_fine_icp(mesh_points, world_points, init_s, init_R, init_t,
                              max_correspondence_distance=0.05, max_iteration=100)
    assert abs(result['s'] - s_true) < 1e-3
    assert np.allclose(result['R'], R_true, atol=1e-2)
    assert np.allclose(result['t'], t_true, atol=1e-2)
    assert result['fitness'] > 0.9


def test_crop_mesh_points_to_object_keeps_only_points_within_radius():
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.3, 0.0], [1.0, 1.0, 1.0]])
    kept = ma.crop_mesh_points_to_object(points, center=[0.0, 0.0, 0.0], radius=0.15)
    assert len(kept) == 2
    assert any(np.allclose(p, [0.0, 0.0, 0.0]) for p in kept)
    assert any(np.allclose(p, [0.1, 0.0, 0.0]) for p in kept)


def test_run_multiscale_icp_recovers_known_transform_from_grossly_perturbed_init():
    # Real C4-capture finding (2026-08-20): the coarse stage's residual against the
    # actual fused depth cloud is several cm, not the few-mm the per-tag Umeyama
    # residual suggested -- a single tight-threshold ICP call can't bridge that.
    # This test bakes in that finding: assert the single-call baseline FAILS (so the
    # test's premise doesn't silently stop being true), then assert the staged
    # coarse-to-fine schedule succeeds from the same grossly-perturbed start.
    # 5 well-separated clusters, not a single isotropic blob -- a blob is nearly
    # rotationally symmetric and lets scaled ICP lock onto a wrong-but-plausible
    # rotation/scale (confirmed empirically: an isotropic-Gaussian version of this
    # test converged to s=0.56, way off). Distinct clusters penalize a wrong
    # rotation/scale hard (a cluster lands in the gap between real clusters), so
    # they still resolve the true transform from a grossly-perturbed start.
    rng = np.random.RandomState(3)
    cluster_centers = np.array([
        [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.0, 0.12, 0.05],
        [-0.06, 0.09, 0.13], [0.04, -0.13, -0.08],
    ])
    mesh_points = np.concatenate(
        [c + rng.normal(scale=0.01, size=(80, 3)) for c in cluster_centers], axis=0)
    s_true = 1.0
    R_true = _rotation_from_axis_angle([0.0, 0.0, 1.0], 0.2)
    t_true = np.array([0.3, -0.1, 0.6])
    world_points = ma.apply_similarity(mesh_points, s_true, R_true, t_true)

    # ~8cm translation error + ~15 degree rotation error, standing in for the real
    # coarse stage's residual on the C4 capture.
    init_s = 1.0
    init_R = _rotation_from_axis_angle([0.0, 0.0, 1.0], 0.2 + np.deg2rad(15))
    init_t = t_true + np.array([0.08, -0.05, 0.02])

    tight = ma.run_fine_icp(mesh_points, world_points, init_s, init_R, init_t,
                             max_correspondence_distance=0.02, max_iteration=100)
    assert np.linalg.norm(tight['t'] - t_true) > 0.02  # single tight-threshold call fails

    result = ma.run_multiscale_icp(mesh_points, world_points, init_s, init_R, init_t,
                                    distances=(0.15, 0.08, 0.04, 0.02, 0.01), max_iteration=50)
    assert abs(result['s'] - s_true) < 1e-2
    assert np.allclose(result['R'], R_true, atol=0.02)
    assert np.allclose(result['t'], t_true, atol=0.01)


def test_run_fine_icp_with_scaling_false_holds_init_scale_fixed():
    # Phase 8 finding (2026-08-24): run_multiscale_icp's early stages need to be
    # able to refine R/t without touching scale (see its own docstring for why).
    # Pin the with_scaling=False contract directly: even when the init scale is
    # grossly wrong and correspondences would want to shrink it, the returned
    # 's' stays exactly the init value -- only R/t move.
    rng = np.random.RandomState(2)
    mesh_points = rng.normal(scale=0.1, size=(300, 3)) + np.array([0.02, 0.0, 0.05])
    s_true = 1.0
    R_true = _rotation_from_axis_angle([0.1, 0.2, 1.0], 0.3)
    t_true = np.array([0.3, -0.1, 0.6])
    world_points = ma.apply_similarity(mesh_points, s_true, R_true, t_true)

    init_s_wrong = 1.4  # grossly wrong -- a free-scaling ICP would pull this toward 1.0
    result = ma.run_fine_icp(mesh_points, world_points, init_s_wrong, R_true, t_true,
                              max_correspondence_distance=0.05, max_iteration=50,
                              with_scaling=False)
    assert result['s'] == init_s_wrong


def test_run_multiscale_icp_lock_scale_until_final_stage_recovers_true_scale_despite_bad_init():
    # Same 5-cluster fixture as the grossly-perturbed-init test above, but this
    # time the INIT SCALE is also badly wrong (1.3 instead of 1.0) -- reproducing
    # the shape (not the exact real-data density) of the Phase 8 finding: locking
    # scale through the early stages lets R/t converge on the true correspondence
    # first, then the final unlocked stage recovers the true scale from that
    # already-good alignment, rather than an early free-scaling stage collapsing
    # scale before R/t are resolved.
    rng = np.random.RandomState(3)
    cluster_centers = np.array([
        [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.0, 0.12, 0.05],
        [-0.06, 0.09, 0.13], [0.04, -0.13, -0.08],
    ])
    mesh_points = np.concatenate(
        [c + rng.normal(scale=0.01, size=(80, 3)) for c in cluster_centers], axis=0)
    s_true = 1.0
    R_true = _rotation_from_axis_angle([0.0, 0.0, 1.0], 0.2)
    t_true = np.array([0.3, -0.1, 0.6])
    world_points = ma.apply_similarity(mesh_points, s_true, R_true, t_true)

    init_s = 1.3  # badly wrong, unlike the sibling test's init_s == s_true
    init_R = _rotation_from_axis_angle([0.0, 0.0, 1.0], 0.2 + np.deg2rad(15))
    init_t = t_true + np.array([0.08, -0.05, 0.02])

    result = ma.run_multiscale_icp(mesh_points, world_points, init_s, init_R, init_t,
                                    distances=(0.15, 0.08, 0.04, 0.02, 0.01), max_iteration=50,
                                    lock_scale_until_final_stage=True)
    assert abs(result['s'] - s_true) < 1e-2
    assert np.allclose(result['R'], R_true, atol=0.02)
    assert np.allclose(result['t'], t_true, atol=0.01)


def test_save_registered_mesh_world_applies_transform_and_round_trips():
    # Doc Step 5 ("save the transformed mesh in world coordinates") -- a tiny synthetic
    # mesh written to a temp OBJ, registered, and read back; vertices should match
    # apply_similarity(original_verts, s, R, t) exactly (up to OBJ text round-trip
    # precision), and triangle connectivity must be unchanged.
    import os
    import tempfile

    import open3d as o3d

    src_verts = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    tris = np.array([[0, 1, 2]])

    s_true = 1.5
    R_true = _rotation_from_axis_angle([0.1, 0.9, -0.2], 0.6)
    t_true = np.array([0.2, -0.4, 1.1])
    expected_verts = ma.apply_similarity(src_verts, s_true, R_true, t_true)

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "src.obj")
        out_path = os.path.join(tmpdir, "registered.obj")

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(src_verts)
        mesh.triangles = o3d.utility.Vector3iVector(tris)
        o3d.io.write_triangle_mesh(src_path, mesh)

        ma.save_registered_mesh_world(src_path, s_true, R_true, t_true, out_path)

        assert os.path.exists(out_path)
        result = o3d.io.read_triangle_mesh(out_path)
        result_verts = np.asarray(result.vertices)
        result_tris = np.asarray(result.triangles)

        assert result_verts.shape == expected_verts.shape
        assert np.allclose(result_verts, expected_verts, atol=1e-5)
        assert np.array_equal(result_tris, tris)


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
