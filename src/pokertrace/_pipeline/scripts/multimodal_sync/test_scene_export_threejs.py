"""Assert-based tests for scene_export_threejs.py's pure numeric helpers -- no
pytest in this env, run directly:
`python3 scripts/multimodal_sync/test_scene_export_threejs.py`. Covers the
viz-frame (Z-up) -> three.js-frame (Y-up) axis remap, the rotation-matrix ->
quaternion conversion (round-tripped through the standard quaternion-rotates-
a-vector formula rather than re-deriving a matrix, so the test doesn't just
re-implement the function under test), and per-row timeline assembly against
synthetic manifest rows mirroring test_scene_visualizer_open3d.py's own
fixtures."""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_geometry as rg

import scene_export_threejs as se


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def _pose_json(R, t):
    return {"R": np.asarray(R).tolist(), "t": np.asarray(t).flatten().tolist()}


def _rotate_by_quaternion(q, v):
    """Standard quaternion-vector rotation v' = q*v*q^-1, q=(x,y,z,w) -- an
    independent formula from mat3_to_quaternion's own conversion algorithm,
    so a test comparing this against R@v is a real cross-check, not a tautology."""
    x, y, z, w = q
    v = np.asarray(v, dtype=float)
    u = np.array([x, y, z])
    s = w
    return 2.0 * np.dot(u, v) * u + (s * s - np.dot(u, u)) * v + 2.0 * s * np.cross(u, v)


def test_to_threejs_maps_world_up_to_threejs_up():
    assert_close(se.to_threejs([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0],
                 msg="world +Z (up) should map to threejs +Y (up)")


def test_to_threejs_maps_world_x_to_itself():
    assert_close(se.to_threejs([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0])


def test_to_threejs_is_orthonormal_proper_rotation():
    C = se.C_YUP
    assert_close(C @ C.T, np.eye(3), msg="C must be orthonormal")
    assert abs(np.linalg.det(C) - 1.0) < 1e-9, "C must be a proper rotation (det=+1)"


def test_to_threejs_handles_batch_points():
    pts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    out = se.to_threejs(pts)
    assert out.shape == (3, 3)
    assert_close(out[0], [0.0, 1.0, 0.0])


def test_mat3_to_quaternion_identity():
    q = se.mat3_to_quaternion(np.eye(3))
    assert_close(q, [0.0, 0.0, 0.0, 1.0])


def test_mat3_to_quaternion_matches_matrix_rotation_on_test_vectors():
    rng = np.random.default_rng(0)
    for _ in range(20):
        # Build a random proper rotation via QR decomposition, forcing det=+1.
        A = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(A)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        q = se.mat3_to_quaternion(Q)
        assert abs(np.linalg.norm(q) - 1.0) < 1e-9, "quaternion must be unit-norm"
        for v in (np.array([1.0, 0.0, 0.0]), np.array([0.3, -0.7, 1.1])):
            assert_close(_rotate_by_quaternion(q, v), Q @ v, tol=1e-8,
                         msg="quaternion-rotated vector should match matrix-rotated vector")


def test_mat3_to_quaternion_handles_180_degree_rotation():
    # R_flip from scene_visualizer_3d.cap_mesh_verts_to_rig_frame -- a real
    # matrix this exporter must convert correctly, and a case (trace <= 0)
    # that the naive quaternion formula's sqrt(1+trace) breaks on.
    R_flip = np.diag([1.0, -1.0, -1.0])
    q = se.mat3_to_quaternion(R_flip)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-9
    for v in (np.array([1.0, 0.0, 0.0]), np.array([0.2, 0.5, -0.3])):
        assert_close(_rotate_by_quaternion(q, v), R_flip @ v, tol=1e-8)


def test_object_transform_for_row_position_matches_viz_frame_pose():
    from scene_visualizer_3d import viz_frame_pose
    R_row, t_row = np.eye(3), np.array([0.1, 0.2, 0.3])
    position, quaternion = se.object_transform_for_row(R_row, t_row, R_viz=None)
    _, t_viz = viz_frame_pose(R_row, t_row, R_viz=None)
    assert_close(position, se.to_threejs(t_viz))


def test_object_transform_for_row_quaternion_rotates_consistently_with_viz_frame_pose():
    from scene_visualizer_3d import viz_frame_pose
    R_row = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t_row = np.array([0.0, 0.0, 0.0])
    position, quaternion = se.object_transform_for_row(R_row, t_row, R_viz=None)
    R_viz_row, _ = viz_frame_pose(R_row, t_row, R_viz=None)
    # A local-frame vector placed by this row's rotation, then remapped to
    # threejs axes, must equal the same local vector rotated by the exported
    # quaternion directly in threejs axes -- i.e. the quaternion is the correct
    # conjugation C @ R_viz_row @ C.T, not just R_viz_row's own quaternion.
    local_v = np.array([0.0, 1.0, 0.0])
    expected = se.to_threejs(R_viz_row @ local_v)
    assert_close(_rotate_by_quaternion(quaternion, se.to_threejs(local_v)), expected, tol=1e-8)


def test_build_timeline_row_tactile_point_honors_r_viz_like_rig_position_does():
    # Bug caught 2026-08-25: build_timeline_row applied R_viz (via
    # object_transform_for_row -> viz_frame_pose) to the rig CAD transform but
    # forgot to apply the SAME R_viz to the tactile point/force vector before
    # to_threejs -- with a non-identity R_viz (e.g. from
    # viz_up_rotation_from_mesh_alignment, the normal case whenever
    # --mesh-alignment is given) this put the tactile point and the rig CAD in
    # two different, inconsistent coordinate frames, so the cap mesh silently
    # rendered nowhere near the tactile point/object surface.
    from scene_visualizer_3d import viz_frame_points
    R_viz = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R_rig, t_rig = np.eye(3), np.array([0.1, 0.2, 0.3])
    row = {"t": 1.0, "rig_pose": _pose_json(R_rig, t_rig),
           "tactile_pose": _pose_json(np.eye(3), t_rig), "forces": None}
    offset = rg.tactile_point_in_rig_frame()
    entry = se.build_timeline_row(row, offset, R_viz=R_viz)
    expected = se.to_threejs(viz_frame_points(t_rig, R_viz=R_viz))
    assert_close(entry["tactile_point"], expected,
                 msg="tactile_point must go through the same R_viz as rig_position")


def test_build_timeline_row_null_rig_pose_is_invalid():
    row = {"t": 1.0, "rig_pose": None, "forces": None}
    offset = rg.tactile_point_in_rig_frame()
    entry = se.build_timeline_row(row, offset)
    assert entry["valid"] is False
    assert entry["rig_position"] is None
    assert entry["tactile_point"] is None


def test_build_timeline_row_full_row_has_rig_and_tactile_and_force():
    R_rig, t_rig = np.eye(3), np.array([0.0, 0.0, 0.5])
    forces = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    row = {"t": 2.0, "rig_pose": _pose_json(R_rig, t_rig),
           "tactile_pose": _pose_json(np.eye(3), t_rig), "forces": forces}
    offset = rg.tactile_point_in_rig_frame()
    entry = se.build_timeline_row(row, offset, force_scale=1.0)
    assert entry["valid"] is True
    assert entry["rig_position"] is not None
    assert len(entry["rig_quaternion"]) == 4
    assert entry["tactile_point"] is not None
    assert entry["force_vector"] is not None


def test_build_timeline_row_reads_smoothed_fields_when_requested():
    R_raw, t_raw = np.eye(3), np.array([0.0, 0.0, 0.0])
    R_smooth, t_smooth = np.eye(3), np.array([9.0, 9.0, 9.0])
    row = {"t": 3.0, "rig_pose": _pose_json(R_raw, t_raw),
           "rig_pose_smoothed": _pose_json(R_smooth, t_smooth),
           "tactile_pose": _pose_json(np.eye(3), t_raw),
           "tactile_pose_smoothed": _pose_json(np.eye(3), t_smooth), "forces": None}
    offset = (np.eye(3), np.zeros(3))
    entry = se.build_timeline_row(row, offset, pose_field="rig_pose_smoothed",
                                   tactile_field="tactile_pose_smoothed")
    from scene_visualizer_3d import viz_frame_points
    assert_close(entry["tactile_point"], se.to_threejs(viz_frame_points(t_smooth)))


def test_build_timeline_skips_nothing_preserves_row_count_and_order():
    rows = [
        {"t": 1.0, "rig_pose": None, "forces": None},
        {"t": 2.0, "rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.1]), "forces": None},
    ]
    offset = rg.tactile_point_in_rig_frame()
    timeline = se.build_timeline(rows, offset)
    assert len(timeline) == 2, "every row (including gap rows) must produce one timeline entry"
    assert timeline[0]["valid"] is False
    assert timeline[1]["valid"] is True
    assert timeline[0]["t"] == 1.0 and timeline[1]["t"] == 2.0


# ------------------------------------------- sparse-tracking layer (Step 10) --

def test_track_positions_threejs_is_frame_major():
    xyz = np.zeros((3, 2, 3))          # P=3 points, T=2 frames
    pos = se.track_positions_threejs(xyz, np.ones((3, 2), dtype=bool))
    assert pos.shape == (2, 3, 3), "expected (T, P, 3) -- the player uploads one frame at a time"


def test_track_positions_threejs_lands_where_the_tactile_layer_puts_the_same_world_point():
    """The invariant that actually matters: a trajectory sample at some world
    coordinate must render at the same three.js position as any other layer
    given that same coordinate. Checked against build_timeline_row's own
    tactile point (an independently tested code path) rather than against a
    hand-written axis remap, which would just re-implement the function under
    test -- and it is a real cross-check, since getting the viz-frame step
    wrong here would float every trajectory off the object."""
    p = [0.1, -0.2, 0.55]
    row = {"t": 0.0, "rig_pose": _pose_json(np.eye(3), p), "forces": None}
    entry = se.build_timeline_row(row, (np.eye(3), np.zeros(3)))
    pos = se.track_positions_threejs(np.array([[p]], dtype=float), np.ones((1, 1), dtype=bool))
    assert_close(pos[0, 0], entry['tactile_point'],
                 msg='trajectory sample must coincide with the tactile point layer')


def test_track_positions_threejs_honors_r_viz_like_every_other_layer():
    p = [0.1, -0.2, 0.55]
    R_viz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    row = {"t": 0.0, "rig_pose": _pose_json(np.eye(3), p), "forces": None}
    entry = se.build_timeline_row(row, (np.eye(3), np.zeros(3)), R_viz=R_viz)
    pos = se.track_positions_threejs(np.array([[p]], dtype=float),
                                     np.ones((1, 1), dtype=bool), R_viz=R_viz)
    assert_close(pos[0, 0], entry['tactile_point'])


def test_track_positions_threejs_nans_out_invalid_samples():
    xyz = np.zeros((1, 2, 3))
    valid = np.array([[True, False]])
    pos = se.track_positions_threejs(xyz, valid)
    assert np.isfinite(pos[0, 0]).all()
    assert np.isnan(pos[1, 0]).all()


def test_track_positions_threejs_nans_out_samples_that_are_already_nan():
    """Step 9's file carries `xyz_triangulated` as all-NaN for the 36 of 100
    selected points that only one camera ever saw; those must drop out even
    if a caller passes an all-True valid mask."""
    xyz = np.full((1, 1, 3), np.nan)
    pos = se.track_positions_threejs(xyz, np.ones((1, 1), dtype=bool))
    assert np.isnan(pos[0, 0]).all()


def test_track_trail_segments_pairs_consecutive_valid_samples():
    xyz = np.zeros((1, 3, 3))
    xyz[0, 0] = [0.0, 0.0, 0.0]
    xyz[0, 1] = [1.0, 0.0, 0.0]
    xyz[0, 2] = [2.0, 0.0, 0.0]
    valid = np.ones((1, 3), dtype=bool)
    seg = se.track_trail_segments(xyz, valid, {0: (1.0, 0.0, 0.0)})
    # 2 segments x 2 endpoints x 3 coords
    assert len(seg['positions']) == 2 * 2 * 3
    assert len(seg['colors']) == 2 * 2 * 3


def test_track_trail_segments_does_not_bridge_a_gap():
    """Same rule as the 2D overlay's trails: a segment across frames the
    point was not triangulated in would draw motion that was never
    measured."""
    xyz = np.zeros((1, 3, 3))
    xyz[0, 2] = [2.0, 0.0, 0.0]
    valid = np.array([[True, False, True]])
    seg = se.track_trail_segments(xyz, valid, {0: (1.0, 0.0, 0.0)})
    assert seg['positions'] == []


def test_track_trail_segments_colors_each_point_with_its_own_color():
    xyz = np.zeros((2, 2, 3))
    valid = np.ones((2, 2), dtype=bool)
    seg = se.track_trail_segments(xyz, valid, {0: (1.0, 0.0, 0.0), 1: (0.0, 0.0, 1.0)})
    assert seg['colors'][0:3] == [1.0, 0.0, 0.0]
    assert seg['colors'][6:9] == [0.0, 0.0, 1.0]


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
