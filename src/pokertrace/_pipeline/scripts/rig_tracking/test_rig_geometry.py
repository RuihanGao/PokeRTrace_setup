"""Assert-based tests for rig_geometry.py (no pytest in this env -- run directly:
`python3 scripts/rig_tracking/test_rig_geometry.py`)."""
import numpy as np

import rig_geometry as rg


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def test_rig_tag_rotation_is_orthonormal_right_handed():
    for tilt in (0.0, 30.0, 45.0, 60.0, 90.0):
        for i in range(3):
            R, _ = rg.tag_pose_in_rig_frame(i, 3, tilt_deg=tilt, tangential_offset_m=0.0)
            assert_close(R @ R.T, np.eye(3), tol=1e-9, msg="R not orthonormal")
            assert abs(np.linalg.det(R) - 1.0) < 1e-9, f"det(R)={np.linalg.det(R)}"


def test_tag0_position_and_normal_at_azimuth_zero():
    # Tag index 0 always sits at azimuth phi=0 -> radial=(1,0,0) exactly.
    radius = 0.025
    R, t = rg.tag_pose_in_rig_frame(0, 3, radius_m=radius, tilt_deg=0.0, tangential_offset_m=0.0)
    assert_close(t, [radius, 0, 0], msg="tag0 position at tilt=0")
    assert_close(R[:, 2], [1, 0, 0], msg="tag0 normal at tilt=0 (flush, purely radial)")

    R, t = rg.tag_pose_in_rig_frame(0, 3, radius_m=radius, tilt_deg=90.0, tangential_offset_m=0.0)
    assert_close(t, [radius, 0, 0], msg="tag0 position at tilt=90")
    assert_close(R[:, 2], [0, 0, 1], msg="tag0 normal at tilt=90 (purely axial)")

    R, t = rg.tag_pose_in_rig_frame(0, 3, radius_m=radius, tilt_deg=45.0, tangential_offset_m=0.0)
    s = np.sqrt(0.5)
    assert_close(R[:, 2], [s, 0, s], msg="tag0 normal at tilt=45")


def test_tag_azimuth_direction_matches_physical_cw_ordering():
    # Confirmed empirically 2026-08-05: tags 0->1->2 go CW around the tube when
    # viewed looking toward the far end (from the tag-mounted end). Z_rig points
    # toward the mount end (topline leans that way), so with phi negated, tag 1
    # (index 1 of 3) must land at azimuth -120 deg, i.e. radial=(-0.5,-sqrt(3)/2,0).
    _, t1 = rg.tag_pose_in_rig_frame(1, 3, radius_m=1.0, tilt_deg=0.0, tangential_offset_m=0.0)
    assert_close(t1, [-0.5, -np.sqrt(3) / 2, 0], msg="tag1 azimuth should be -120 deg")


def test_tag_x_in_plane_direction_matches_confirmed_convention():
    # This in-plane choice must match single_tag_pose.build_object_points()'s
    # corner convention exactly (verified empirically 2026-08-05 via the
    # model-vs-empirical tag-to-tag diagnostic in rig_pose.py: mismatched ->
    # ~150 deg rotation error; matched -> 2.3 deg). The live-validated pairing is
    # tag_x=tangent here together with the 180-deg-corrected object_points in
    # single_tag_pose.py (see that file's comment: the printed tags' pattern is
    # canonically rotated 180 deg from OpenCV's own decoder, confirmed by direct
    # visual comparison against cv2.aruco.generateImageMarker's own rendering).
    # None of the other tests pin down this in-plane choice (they only check
    # position/normal/orthonormality, which are insensitive to it), so lock it
    # in explicitly: at azimuth 0 (tag index 0), tag_x should be tangent = (0, 1, 0).
    R, _ = rg.tag_pose_in_rig_frame(0, 3, tilt_deg=45.0, tangential_offset_m=0.0)
    assert_close(R[:, 0], [0, 1, 0], msg="tag0 tag_x should be tangent")


def test_centroid_of_symmetric_tags_is_rig_origin():
    for num_tags in (3, 4):
        positions = [rg.tag_pose_in_rig_frame(i, num_tags, tilt_deg=45.0, tangential_offset_m=0.0)[1]
                     for i in range(num_tags)]
        centroid = np.mean(positions, axis=0)
        assert_close(centroid, [0, 0, 0], tol=1e-9,
                     msg=f"centroid not at origin for num_tags={num_tags}")


def test_normal_sum_points_along_tube_axis():
    for tilt in (30.0, 45.0, 60.0):
        normals = [rg.tag_pose_in_rig_frame(i, 3, tilt_deg=tilt, tangential_offset_m=0.0)[0][:, 2] for i in range(3)]
        total = np.sum(normals, axis=0)
        assert abs(total[0]) < 1e-9 and abs(total[1]) < 1e-9, \
            f"normal sum has radial component at tilt={tilt}: {total}"
        assert total[2] > 0, f"normal sum should point along +Z axis: {total}"


def test_tag_to_rig_translation_norm_equals_radius():
    radius = 0.025
    transforms = rg.build_tag_to_rig_transforms(radius_m=radius, tilt_deg=45.0, tangential_offset_m=0.0)
    for tag_id, (R_tag_rig, t_tag_rig) in transforms.items():
        assert abs(np.linalg.norm(t_tag_rig) - radius) < 1e-9, \
            f"tag {tag_id}: |t_tag_rig|={np.linalg.norm(t_tag_rig)} != radius={radius}"


def test_invert_pose_roundtrip():
    rng = np.random.default_rng(0)
    v = rng.normal(size=3)
    v /= np.linalg.norm(v)
    angle = 0.7
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    t = np.array([0.1, -0.2, 0.3])

    R_inv, t_inv = rg.invert_pose(R, t)
    R_back, t_back = rg.invert_pose(R_inv, t_inv)
    assert_close(R_back, R, msg="invert_pose roundtrip R")
    assert_close(t_back, t, msg="invert_pose roundtrip t")


def test_compose_poses_identity_is_passthrough():
    R_b_c = np.eye(3)
    axis = np.array([0.0, 1.0, 0.0])
    angle = 0.3
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R_b_c = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    t_b_c = np.array([1.0, 2.0, 3.0])

    R_a_b, t_a_b = np.eye(3), np.zeros(3)
    R_a_c, t_a_c = rg.compose_poses(R_a_b, t_a_b, R_b_c, t_b_c)
    assert_close(R_a_c, R_b_c, msg="compose with identity a->b should pass through R")
    assert_close(t_a_c, t_b_c, msg="compose with identity a->b should pass through t")


def test_camera_to_rig_pose_matches_manual_composition():
    radius = 0.025
    transforms = rg.build_tag_to_rig_transforms(radius_m=radius, tilt_deg=45.0, tangential_offset_m=0.0)
    R_tag_rig, t_tag_rig = transforms[0]

    # Camera coincides with tag 0's frame exactly (identity camera->tag).
    R_cam_tag, t_cam_tag = np.eye(3), np.zeros(3)
    R_cam_rig, t_cam_rig = rg.camera_to_rig_pose(R_cam_tag, t_cam_tag, R_tag_rig, t_tag_rig)
    assert_close(R_cam_rig, R_tag_rig, msg="camera==tag frame: R_cam_rig should equal R_tag_rig")
    assert_close(t_cam_rig, t_tag_rig, msg="camera==tag frame: t_cam_rig should equal t_tag_rig")

    # Camera translated +1m along its own Z from the tag: rig center should be
    # exactly 1m further away along that same axis, orientation unchanged.
    R_cam_tag, t_cam_tag = np.eye(3), np.array([0.0, 0.0, 1.0])
    R_cam_rig, t_cam_rig = rg.camera_to_rig_pose(R_cam_tag, t_cam_tag, R_tag_rig, t_tag_rig)
    assert_close(t_cam_rig, t_tag_rig + [0, 0, 1], msg="translated camera")


def test_relative_camera_pose_recovers_known_extrinsic():
    # Build a synthetic scene: cam A sits at an arbitrary camera->rig pose, and a
    # known "true" camera_a->camera_b extrinsic determines cam B's camera->rig pose
    # (by construction, via the same compose/invert primitives already covered by
    # the roundtrip/passthrough tests above). relative_camera_pose should recover
    # the true extrinsic exactly, regardless of where the rig instant was.
    rng = np.random.default_rng(2)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = 1.1
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R_a_b_true = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    t_a_b_true = np.array([0.5, -0.3, 0.2])

    R_a_rig = np.eye(3)
    t_a_rig = np.array([0.1, 0.2, 1.0])
    R_b_a, t_b_a = rg.invert_pose(R_a_b_true, t_a_b_true)
    R_b_rig, t_b_rig = rg.compose_poses(R_b_a, t_b_a, R_a_rig, t_a_rig)

    R_a_b, t_a_b = rg.relative_camera_pose(R_a_rig, t_a_rig, R_b_rig, t_b_rig)
    assert_close(R_a_b, R_a_b_true, msg="recovered rotation should match true extrinsic")
    assert_close(t_a_b, t_a_b_true, msg="recovered translation should match true extrinsic")


def test_relative_camera_pose_is_independent_of_rig_placement():
    # Same true extrinsic, different arbitrary camA->rig pose (different rig
    # instant) -- must recover the identical extrinsic both times.
    R_a_b_true = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    t_a_b_true = np.array([0.03, 0.0, -0.02])

    for t_a_rig in ([0.0, 0.0, 0.5], [0.2, -0.1, 0.8], [-0.3, 0.4, 1.2]):
        R_a_rig = np.eye(3)
        t_a_rig = np.array(t_a_rig)
        R_b_a, t_b_a = rg.invert_pose(R_a_b_true, t_a_b_true)
        R_b_rig, t_b_rig = rg.compose_poses(R_b_a, t_b_a, R_a_rig, t_a_rig)
        R_a_b, t_a_b = rg.relative_camera_pose(R_a_rig, t_a_rig, R_b_rig, t_b_rig)
        assert_close(R_a_b, R_a_b_true, msg=f"rotation should not depend on rig placement {t_a_rig}")
        assert_close(t_a_b, t_a_b_true, msg=f"translation should not depend on rig placement {t_a_rig}")


def test_tag_to_tag_transform_translation_matches_chord_length():
    # Tag origins all lie in the rig's z=0 plane (t_rig_tag has no axial component --
    # tilt only rotates the tag's orientation, not its position), so the distance
    # between any two tag origins is the plain 2D chord length on a circle of
    # radius `radius`, independent of tilt.
    radius = 1.0
    transforms = rg.build_tag_to_rig_transforms(radius_m=radius, tilt_deg=45.0, tangential_offset_m=0.0)
    R_a_b, t_a_b = rg.tag_to_tag_transform(0, 1, transforms)
    expected_chord = 2 * radius * np.sin(np.pi / 3)  # 120 deg apart, 3 tags
    assert abs(np.linalg.norm(t_a_b) - expected_chord) < 1e-9, \
        f"chord length mismatch: {np.linalg.norm(t_a_b)} != {expected_chord}"


def test_tag_to_tag_transform_is_self_inverse_consistent():
    transforms = rg.build_tag_to_rig_transforms(radius_m=0.02, tilt_deg=45.0, tangential_offset_m=0.0)
    R_a_b, t_a_b = rg.tag_to_tag_transform(0, 1, transforms)
    R_b_a, t_b_a = rg.tag_to_tag_transform(1, 0, transforms)
    R_b_a_from_inv, t_b_a_from_inv = rg.invert_pose(R_a_b, t_a_b)
    assert_close(R_b_a, R_b_a_from_inv, msg="tag_to_tag_transform(1,0) should invert (0,1)")
    assert_close(t_b_a, t_b_a_from_inv, msg="tag_to_tag_transform(1,0) translation should invert (0,1)")


def test_tactile_point_offset_direction_and_magnitude():
    offset = 0.135
    R, t = rg.tactile_point_in_rig_frame(offset_m=offset)
    assert_close(R, np.eye(3), msg="tactile point orientation should be identity in rig frame")
    assert_close(t, [0, 0, -offset], msg="tactile point should sit at -offset along Z_rig")


def test_tactile_point_default_offset():
    R, t = rg.tactile_point_in_rig_frame()
    assert_close(t, [0, 0, -rg.DEFAULT_TACTILE_OFFSET_M],
                 msg="default offset should be DEFAULT_TACTILE_OFFSET_M along -Z")


def test_default_radius_matches_measured_marker_placement():
    # F2b (2026-08-19): CAD-derived tag-centre radius from `april tags support.stl`
    # is 19.34mm (all 3 faces: 19.34/19.34/19.38), replacing the 20.0mm caliper guess.
    assert_close(rg.DEFAULT_RADIUS_M, 0.020848, tol=1e-9,
                 msg="DEFAULT_RADIUS_M preserves the measured corner-aligned marker placement")


def test_default_tactile_offset_matches_cad_derivation():
    # F2b (2026-08-19): rig_center->contact_face = 8.16mm (CAD tag-centre height)
    # + 121.0mm (caliper tube span) + 13.0mm (CAD cap height) = 142.2mm, replacing
    # the old 135.0mm description-based guess.
    assert_close(rg.DEFAULT_TACTILE_OFFSET_M, 0.1422, tol=1e-9,
                 msg="DEFAULT_TACTILE_OFFSET_M should be the CAD+caliper-derived value")


def test_tactile_point_composes_like_tag_transforms():
    # Camera coincides with the rig frame exactly (identity camera->rig): composing
    # with rig->tactile should just return the tactile pose unchanged, same passthrough
    # check test_camera_to_rig_pose_matches_manual_composition uses for tag transforms.
    R_rig_tactile, t_rig_tactile = rg.tactile_point_in_rig_frame()
    R_cam_rig, t_cam_rig = np.eye(3), np.zeros(3)
    R_cam_tactile, t_cam_tactile = rg.compose_poses(
        R_cam_rig, t_cam_rig, R_rig_tactile, t_rig_tactile)
    assert_close(R_cam_tactile, R_rig_tactile, msg="identity camera->rig: R passthrough")
    assert_close(t_cam_tactile, t_rig_tactile, msg="identity camera->rig: t passthrough")

    # Camera translated +1m along its own Z from the rig center: tactile point should
    # be exactly 1m further away along that axis too (mirrors the tag-transform test).
    R_cam_rig, t_cam_rig = np.eye(3), np.array([0.0, 0.0, 1.0])
    R_cam_tactile, t_cam_tactile = rg.compose_poses(
        R_cam_rig, t_cam_rig, R_rig_tactile, t_rig_tactile)
    assert_close(t_cam_tactile, t_rig_tactile + [0, 0, 1], msg="translated camera")


def test_default_taxel_grid_spacing_and_depth_match_user_measurement():
    # User measurement, 2026-08-23: 2x2 taxel grid, 4.5mm between adjacent taxel
    # centers, grid center 3mm inward from the solid top/contact surface along Z.
    assert_close(rg.DEFAULT_TAXEL_GRID_SPACING_M, 0.0045, tol=1e-9,
                 msg="DEFAULT_TAXEL_GRID_SPACING_M should match the 4.5mm user measurement")
    assert_close(rg.DEFAULT_TAXEL_GRID_DEPTH_M, 0.003, tol=1e-9,
                 msg="DEFAULT_TAXEL_GRID_DEPTH_M should match the 3mm user measurement")


def test_taxel_offsets_in_tactile_frame_is_symmetric_2x2_grid():
    spacing = 0.0045
    offsets = rg.taxel_offsets_in_tactile_frame(spacing_m=spacing)
    assert offsets.shape == (4, 3), f"expected 4 taxel offsets, got shape {offsets.shape}"
    assert_close(np.mean(offsets, axis=0), [0, 0, 0], msg="grid centroid should be its own origin")
    assert_close(offsets[:, 2], [0, 0, 0, 0], msg="all taxels should sit at the same depth (Z=0)")

    # Adjacent (non-diagonal) taxels are `spacing` apart; diagonal ones are
    # spacing*sqrt(2) apart -- distinguishes a 2x2 grid from some other layout.
    dists = [np.linalg.norm(offsets[i] - offsets[j]) for i in range(4) for j in range(i + 1, 4)]
    n_adjacent = sum(1 for d in dists if abs(d - spacing) < 1e-9)
    n_diagonal = sum(1 for d in dists if abs(d - spacing * np.sqrt(2)) < 1e-9)
    assert n_adjacent == 4, f"expected 4 adjacent pairs at spacing={spacing}, got {n_adjacent}"
    assert n_diagonal == 2, f"expected 2 diagonal pairs, got {n_diagonal}"


def test_taxel_positions_in_rig_frame_matches_tactile_point_when_degenerate():
    # With zero grid depth and zero spacing, every taxel collapses onto the
    # tactile point itself -- a degenerate-case check that the composition logic
    # (grid-center offset + in-plane offset) reduces correctly.
    _, t_tactile = rg.tactile_point_in_rig_frame()
    positions = rg.taxel_positions_in_rig_frame(grid_depth_m=0.0, spacing_m=0.0)
    for p in positions:
        assert_close(p, t_tactile, msg="degenerate grid should collapse onto the tactile point")


def test_taxel_positions_in_rig_frame_sit_inward_of_tactile_point_by_grid_depth():
    offset = rg.DEFAULT_TACTILE_OFFSET_M
    depth = rg.DEFAULT_TAXEL_GRID_DEPTH_M
    positions = rg.taxel_positions_in_rig_frame()
    assert_close(np.mean(positions, axis=0), [0, 0, -(offset - depth)],
                 msg="taxel grid center should sit `grid_depth_m` inward of the contact face")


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


def test_default_tangential_offset_changes_centroid_norm():
    _, t = rg.tag_pose_in_rig_frame(0, 3)
    assert np.isclose(np.linalg.norm(t), np.hypot(rg.DEFAULT_RADIUS_M, rg.DEFAULT_TANGENTIAL_OFFSET_M), atol=1e-12)
