"""Assert-based tests for scene_visualizer_3d.py's pure (non-matplotlib) helper,
row_to_scene -- no pytest in this env, run directly:
`python3 scripts/multimodal_sync/test_scene_visualizer_3d.py`. Covers the null-rig_pose
gap (no triad/point/arrow), the null-forces gap (triad/point but no arrow), the
tactile_pose recorded-field-vs-fallback split (reusing playback_session's already-tested
tactile_pose_for_row, so only a light integration check here), and a known
pose+force producing the expected world-frame force vector."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_geometry as rg

import scene_visualizer_3d as sv


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def _pose_json(R, t):
    return {"R": np.asarray(R).tolist(), "t": np.asarray(t).flatten().tolist()}


def test_row_to_scene_null_rig_pose_hides_everything():
    # No fused estimate this tick -> nothing to draw, even if forces happen to be
    # present, since there's no tactile point to anchor a force arrow at (same
    # "don't mask a gap" principle as Phase 6/9's null handling).
    row = {"rig_pose": None, "forces": [[1.0, 0.0, 0.0]] * 4}
    scene = sv.row_to_scene(row, rg.tactile_point_in_rig_frame())
    assert scene["rig_triad_pose"] is None
    assert scene["tactile_point"] is None
    assert scene["force_vector_world"] is None


def test_row_to_scene_null_forces_keeps_triad_and_point():
    R_rig, t_rig = np.eye(3), np.array([0.0, 0.0, 0.5])
    row = {"rig_pose": _pose_json(R_rig, t_rig), "forces": None}
    scene = sv.row_to_scene(row, rg.tactile_point_in_rig_frame())
    assert scene["rig_triad_pose"] is not None
    assert scene["tactile_point"] is not None
    assert scene["force_vector_world"] is None


def test_row_to_scene_identity_rotation_known_force():
    # Identity rig rotation and a zero-offset tactile transform isolate the
    # resultant-force math: world vector should equal -force_scale * sum(forces) --
    # row_to_scene renders the force_on_object convention (2026-08-21), negated from
    # the raw sensor_measurement reading, so the arrow points into the object rather
    # than away from it (see dataset_export.py's module docstring for why).
    R_rig, t_rig = np.eye(3), np.array([1.0, 2.0, 3.0])
    forces = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]
    row = {
        "rig_pose": _pose_json(R_rig, t_rig),
        "tactile_pose": _pose_json(np.eye(3), t_rig),
        "forces": forces,
    }
    scene = sv.row_to_scene(row, rg.tactile_point_in_rig_frame(), force_scale=2.0)
    assert_close(scene["tactile_point"], t_rig)
    assert_close(scene["force_vector_world"], [-4.0, -4.0, -4.0])


def test_row_to_scene_rotates_resultant_into_world_frame():
    # 90-degree yaw on the tactile pose: a purely-local +X resultant force should
    # come out along world -Y (force_on_object convention, negated), not world +X or
    # +Y -- catches a missing/backwards rotation as well as a missing sign flip.
    R_yaw90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t_tac = np.array([0.0, 0.0, 0.0])
    forces = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    row = {
        "rig_pose": _pose_json(np.eye(3), t_tac),
        "tactile_pose": _pose_json(R_yaw90, t_tac),
        "forces": forces,
    }
    scene = sv.row_to_scene(row, rg.tactile_point_in_rig_frame(), force_scale=1.0)
    assert_close(scene["force_vector_world"], [0.0, -1.0, 0.0])


def test_row_to_scene_falls_back_to_rig_pose_when_tactile_pose_key_missing():
    # Old-format manifest (e.g. data/phase6_breakpoint/, predates Phase 7) has no
    # "tactile_pose" key -- reuses playback_session.tactile_pose_for_row's already-
    # tested fallback (compose rig_pose + the rig_geometry offset).
    R_rig, t_rig = np.eye(3), np.array([0.0, 0.0, 0.5])
    offset = rg.tactile_point_in_rig_frame()
    row = {"rig_pose": _pose_json(R_rig, t_rig), "forces": None}  # no "tactile_pose" key
    scene = sv.row_to_scene(row, offset)
    _, t_expected = rg.compose_poses(R_rig, t_rig, *offset)
    assert_close(scene["tactile_point"], t_expected)


def test_row_to_scene_reads_smoothed_pose_fields_when_requested():
    # Phase 7 wrap-up: a row can carry BOTH raw and smoothed poses at once
    # (smooth_session.py never overwrites the raw fields) -- row_to_scene must be able
    # to select the smoothed ones by field name so a raw-vs-smoothed comparison render
    # can share one manifest/session directory instead of needing two.
    R_raw, t_raw = np.eye(3), np.array([0.0, 0.0, 0.0])
    R_smooth, t_smooth = np.eye(3), np.array([9.0, 9.0, 9.0])
    row = {
        "rig_pose": _pose_json(R_raw, t_raw),
        "rig_pose_smoothed": _pose_json(R_smooth, t_smooth),
        "tactile_pose": _pose_json(np.eye(3), t_raw),
        "tactile_pose_smoothed": _pose_json(np.eye(3), t_smooth),
        "forces": None,
    }
    scene = sv.row_to_scene(row, (np.eye(3), np.zeros(3)),
                             pose_field="rig_pose_smoothed", tactile_field="tactile_pose_smoothed")
    assert_close(scene["rig_triad_pose"][1], t_smooth)
    assert_close(scene["tactile_point"], t_smooth)


def test_resultant_force_local_sums_over_taxels():
    forces = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [1.0, 1.0, 1.0]]
    assert_close(sv.resultant_force_local(forces), [2.0, 3.0, 4.0])


def test_rig_mesh_polys_for_row_null_rig_pose_returns_none():
    # Same "gap hides everything" convention as row_to_scene's rig_triad_pose.
    row = {"rig_pose": None}
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tris = np.array([[0, 1, 2]])
    assert sv.rig_mesh_polys_for_row(row, verts, tris) is None


def test_rig_mesh_polys_for_row_transforms_into_world_frame():
    # 90 deg yaw + translation on rig_pose should carry straight through to the
    # mesh's world-frame triangle vertices, the same compose rule row_to_scene's
    # triad/point already use.
    R_rig = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t_rig = np.array([1.0, 2.0, 3.0])
    row = {"rig_pose": _pose_json(R_rig, t_rig)}
    verts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    tris = np.array([[0, 1, 2]])

    polys = sv.rig_mesh_polys_for_row(row, verts, tris)
    expected_world_verts = verts @ R_rig.T + t_rig
    assert polys.shape == (1, 3, 3)
    assert_close(polys[0], expected_world_verts, msg="mesh triangle should land in world frame")


def test_rig_mesh_polys_for_row_reads_smoothed_pose_field_when_requested():
    R_rig = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t_rig = np.array([1.0, 2.0, 3.0])
    row = {"rig_pose": None, "rig_pose_smoothed": _pose_json(R_rig, t_rig)}
    verts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    tris = np.array([[0, 1, 2]])

    polys = sv.rig_mesh_polys_for_row(row, verts, tris, pose_field="rig_pose_smoothed")
    expected_world_verts = verts @ R_rig.T + t_rig
    assert_close(polys[0], expected_world_verts)


def test_cap_mesh_verts_to_rig_frame_places_contact_face_at_tactile_point():
    # force_sensor_cap.stl's own contact-face-center vertex (X=Y=0, Z=RIG_STL_CAP_HEIGHT_M,
    # per F2's "cap IS XY-centred on its own origin" finding) must land exactly on
    # tactile_point_in_rig_frame's own contact-face position -- that's the whole point of
    # DEFAULT_TACTILE_OFFSET_M's 142.2mm derivation (F2b): rig_center -> contact face =
    # 8.16 (CAD, mount) + 121.0 (caliper) + 13.0 (CAD cap height).
    offset_m = 0.05
    verts = np.array([[0.0, 0.0, sv.RIG_STL_CAP_HEIGHT_M]])
    rig_frame = sv.cap_mesh_verts_to_rig_frame(verts, tactile_offset_m=offset_m)
    _, t_rig_tactile = rg.tactile_point_in_rig_frame(offset_m)
    assert_close(rig_frame[0], t_rig_tactile,
                 msg="cap's own contact face should coincide with tactile_point")


def test_cap_mesh_verts_to_rig_frame_mating_face_sits_toward_rig_center():
    # The cap's local z=0 face is where it slides onto the tube (F2) -- CAP_HEIGHT_M
    # closer to rig_center than the contact face, along the same -Z_rig axis
    # tactile_point_in_rig_frame's own offset uses.
    offset_m = 0.05
    verts = np.array([[0.0, 0.0, 0.0]])
    rig_frame = sv.cap_mesh_verts_to_rig_frame(verts, tactile_offset_m=offset_m)
    expected_z = sv.RIG_STL_CAP_HEIGHT_M - offset_m
    assert_close(rig_frame[0], [0.0, 0.0, expected_z])


def test_cap_mesh_verts_to_rig_frame_uses_a_proper_rotation():
    # The cap-local -> rig-frame map flips local Z onto -Z_rig; keeping this a proper
    # (det=+1) rotation, not a mirror, requires also flipping exactly one of X/Y --
    # implemented here as a Y flip. A mirror would silently invert the mesh's face
    # winding/normals when rendered.
    offset_m = 0.05
    verts = np.array([[0.01, 0.02, 0.0]])
    rig_frame = sv.cap_mesh_verts_to_rig_frame(verts, tactile_offset_m=offset_m)
    assert_close(rig_frame[0], [0.01, -0.02, sv.RIG_STL_CAP_HEIGHT_M - offset_m])


def test_cap_mesh_in_rig_frame_reaches_world_via_rig_mesh_polys_for_row():
    # cap_mesh_verts_to_rig_frame's whole point is to produce verts in the SAME "rig
    # frame" convention load_rig_mesh_in_rig_frame uses, so the existing (already
    # tested) rig_mesh_polys_for_row can place it at a row's tracked pose unchanged --
    # no new per-row placement function needed for the cap.
    offset_m = 0.05
    R_rig = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t_rig = np.array([1.0, 2.0, 3.0])
    row = {"rig_pose": _pose_json(R_rig, t_rig)}
    cap_verts_rig_frame = sv.cap_mesh_verts_to_rig_frame(
        np.array([[0.0, 0.0, sv.RIG_STL_CAP_HEIGHT_M]]), tactile_offset_m=offset_m)
    tris = np.array([[0, 0, 0]])
    polys = sv.rig_mesh_polys_for_row(row, cap_verts_rig_frame, tris)
    _, t_rig_tactile = rg.tactile_point_in_rig_frame(offset_m)
    expected_world = R_rig @ t_rig_tactile + t_rig
    assert_close(polys[0, 0], expected_world,
                 msg="cap's contact face should land at the row's world-frame tactile point")


def test_load_object_pose_json_reads_r_and_t():
    R = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    t = [0.1, 0.2, 0.3]
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump({"R": R, "t": t}, f)
        path = f.name
    try:
        R_loaded, t_loaded = sv.load_object_pose_json(path)
        assert_close(R_loaded, R, msg="loaded R should match file")
        assert_close(t_loaded, t, msg="loaded t should match file")
    finally:
        os.remove(path)


def test_load_object_pose_json_defaults_to_identity_rotation():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump({"t": [1.0, -1.0, 2.0]}, f)
        path = f.name
    try:
        R_loaded, t_loaded = sv.load_object_pose_json(path)
        assert_close(R_loaded, np.eye(3), msg="missing R should default to identity")
        assert_close(t_loaded, [1.0, -1.0, 2.0], msg="loaded t should match file")
    finally:
        os.remove(path)


def test_load_mesh_alignment_json_reads_s_r_t_and_mesh_path():
    payload = {"s": 0.99, "R": np.eye(3).tolist(), "t": [0.1, 0.2, 0.3],
               "mesh_path": "data/meshes/obj.obj", "fitness": 0.5}
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(payload, f)
        path = f.name
    try:
        s, R, t, mesh_path = sv.load_mesh_alignment_json(path)
        assert s == 0.99
        assert_close(R, np.eye(3))
        assert_close(t, [0.1, 0.2, 0.3])
        assert mesh_path == "data/meshes/obj.obj"
    finally:
        os.remove(path)


def test_place_object_mesh_similarity_applies_scale_rotation_translation():
    verts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    R_yaw90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = np.array([1.0, 1.0, 1.0])
    placed = sv.place_object_mesh_similarity(verts, 2.0, R_yaw90, t)
    # p' = s*(R@p) + t: [1,0,0] -> 2*[0,1,0] + t = [1,3,1]; [0,1,0] -> 2*[-1,0,0] + t = [-1,1,1]
    assert_close(placed, [[1.0, 3.0, 1.0], [-1.0, 1.0, 1.0]])


def test_viz_frame_pose_is_a_proper_rotation_not_a_mirror():
    # R_VIZ_UP must be a true rotation (det +1, orthonormal), not a reflection --
    # a reflection would flip mesh winding/normals when applied to triangle verts.
    R, _ = sv.viz_frame_pose(np.eye(3), np.zeros(3))
    assert_close(np.linalg.det(R), 1.0)
    assert_close(R @ R.T, np.eye(3))


def test_viz_frame_points_point_in_front_of_downward_camera_renders_below_it():
    # world_serial's own camera sits at the world-frame origin (t=(0,0,0), see
    # rig_fusion.resolve_world_transform's world_serial==target_serial case).
    # CLAUDE.md mounts all 3 D415s looking down at the tabletop from above, so a
    # point 0.5m along that camera's own +Z (forward/optical) axis is physically
    # BELOW the camera. Before the 2026-08-21 fix this point's raw world-frame Z
    # (0.5) is greater than the camera's (0.0), so matplotlib (which renders +Z
    # as "up") would plot the point ABOVE the camera -- backwards, matching the
    # user-reported bug. After the fix the point's viz-frame Z must be LESS than
    # the camera's viz-frame Z.
    _, t_cam_viz = sv.viz_frame_pose(np.eye(3), np.zeros(3))
    point_viz = sv.viz_frame_points(np.array([0.0, 0.0, 0.5]))
    assert point_viz[2] < t_cam_viz[2], (
        f"point in front of a downward-looking camera should render below it: "
        f"point_viz_z={point_viz[2]} camera_viz_z={t_cam_viz[2]}")


def test_scene_bounds_applies_viz_frame_not_raw_world_frame():
    # Two cameras straddling the world_serial camera along raw +Z (i.e. one
    # further "in front of"/physically below the other) should produce a scene
    # center whose Z reflects the viz-frame (negated) values, not the raw ones.
    world_transforms = {"a": (np.eye(3), np.array([0.0, 0.0, 0.0])),
                         "b": (np.eye(3), np.array([0.0, 0.0, 1.0]))}
    center, _ = sv._scene_bounds(world_transforms, rows=[],
                                  tactile_offset=rg.tactile_point_in_rig_frame())
    assert_close(center[2], -0.5, msg="scene center Z should be computed in the viz frame")


def test_build_figure_places_camera_triad_in_viz_frame():
    world_transforms = {"cam0": (np.eye(3), np.array([0.0, 0.0, 0.4]))}
    fig, ax = sv.build_figure(world_transforms, rows=[],
                               tactile_offset=rg.tactile_point_in_rig_frame(),
                               cam_axis_length=0.05)
    try:
        xs, ys, zs = ax.lines[0].get_data_3d()
        assert_close([xs[0], ys[0], zs[0]], [0.0, 0.0, -0.4],
                     msg="camera triad origin should render in the viz (world-up) frame, "
                         "not the raw world_serial camera frame")
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


def test_render_row_places_rig_triad_and_tactile_point_in_viz_frame():
    world_transforms = {"cam0": (np.eye(3), np.zeros(3))}
    offset = rg.tactile_point_in_rig_frame()
    row = {"index": 0, "t": 0.0,
           "rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.5]), "forces": None}
    fig, ax = sv.build_figure(world_transforms, rows=[row], tactile_offset=offset,
                               cam_axis_length=0.05)
    try:
        artists = sv.render_row(ax, row, offset, rig_axis_length=0.03, force_scale=1.0,
                                 dynamic_artists=[])
        # First 3 artists are the rig triad's X/Y/Z axis lines (see _draw_triad).
        xs, ys, zs = artists[0].get_data_3d()
        R_rig, t_rig = np.eye(3), np.array([0.0, 0.0, 0.5])
        _, t_rig_viz = sv.viz_frame_pose(R_rig, t_rig)
        assert_close([xs[0], ys[0], zs[0]], t_rig_viz,
                     msg="rig triad origin should render in the viz frame")
        # The tactile-point marker is the 4th artist (after the 3 triad lines).
        p_xs, p_ys, p_zs = artists[3].get_data_3d()
        expected_tactile_viz = sv.viz_frame_points(sv.row_to_scene(row, offset)['tactile_point'])
        assert_close([p_xs[0], p_ys[0], p_zs[0]], expected_tactile_viz,
                     msg="tactile point should render in the viz frame")
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


def test_rotation_aligning_vectors_maps_a_to_b():
    a = np.array([0.07003984, 0.44763665, 0.89146837])  # a real measured mesh-up-in-world
    b = np.array([0.0, 0.0, 1.0])
    R = sv.rotation_aligning_vectors(a, b)
    assert_close(R @ (a / np.linalg.norm(a)), b, msg="R should carry a onto b")


def test_rotation_aligning_vectors_is_a_proper_rotation():
    R = sv.rotation_aligning_vectors([0.1, 0.9, 0.2], [0.0, 0.0, 1.0])
    assert_close(np.linalg.det(R), 1.0, msg="must be a rotation, not a reflection")
    assert_close(R @ R.T, np.eye(3))


def test_rotation_aligning_vectors_identity_when_already_aligned():
    R = sv.rotation_aligning_vectors([0.0, 0.0, 2.0], [0.0, 0.0, 1.0])
    assert_close(R, np.eye(3), msg="a already parallel to b should need no rotation")


def test_rotation_aligning_vectors_180_when_antiparallel():
    R = sv.rotation_aligning_vectors([0.0, 0.0, -1.0], [0.0, 0.0, 1.0])
    assert_close(R @ np.array([0.0, 0.0, -1.0]), [0.0, 0.0, 1.0])
    assert_close(np.linalg.det(R), 1.0)


def test_viz_up_rotation_from_mesh_alignment_maps_measured_up_to_viz_z():
    # Whatever R_align a real registration produces, the mesh's own physically-up
    # direction (MESH_UP_DIRECTION_POLYCAM, expressed in world frame via R_align)
    # must land on viz +Z -- this is the whole point of deriving the render's "up"
    # from the measured registration instead of scene_visualizer_3d's older
    # camera-mount-geometry guess (R_VIZ_UP), which 2026-08-21 user feedback found
    # left the registered object mesh looking tilted/upside-down even though the
    # camera/rig/force triads looked fine (those don't depend on mesh_alignment).
    R_align = np.array([[-0.3894547230434515, 0.07003983694339133, 0.9183787018110185],
                        [0.8350121207591266, 0.4476366471778157, 0.3199627951633586],
                        [-0.38868982091700605, 0.8914683692337864, -0.2328183192344602]])
    R_viz = sv.viz_up_rotation_from_mesh_alignment(R_align)
    world_up = R_align @ sv.MESH_UP_DIRECTION_POLYCAM
    world_up = world_up / np.linalg.norm(world_up)
    assert_close(R_viz @ world_up, [0.0, 0.0, 1.0])


def test_viz_up_rotation_from_mesh_alignment_is_a_proper_rotation():
    R_viz = sv.viz_up_rotation_from_mesh_alignment(np.eye(3))
    assert_close(np.linalg.det(R_viz), 1.0)
    assert_close(R_viz @ R_viz.T, np.eye(3))


def test_viz_frame_pose_accepts_explicit_r_viz_override():
    # Threading a session-specific R_viz (e.g. from viz_up_rotation_from_mesh_alignment)
    # through viz_frame_pose must actually change the output, not silently fall back
    # to the R_VIZ_UP default -- otherwise a registered mesh would render with the
    # right rotation while cameras/rig still used the old heuristic, producing an
    # internally-inconsistent scene.
    custom = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R_out, t_out = sv.viz_frame_pose(np.eye(3), np.array([1.0, 0.0, 0.0]), R_viz=custom)
    assert_close(R_out, custom)
    assert_close(t_out, [0.0, -1.0, 0.0])


def test_viz_frame_points_accepts_explicit_r_viz_override():
    custom = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    out = sv.viz_frame_points(np.array([1.0, 0.0, 0.0]), R_viz=custom)
    assert_close(out, [0.0, -1.0, 0.0])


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
