"""Assert-based tests for scene_visualizer_open3d.py's pure (non-Open3D-object)
helpers -- no pytest in this env, run directly:
`python3 scripts/multimodal_sync/test_scene_visualizer_open3d.py`. Covers
triad_lines/force_arrow_lines's raw LineSet arrays, merge_linesets's index
offsetting, and build_scene_linesets's null-rig_pose / full-scene integration
with row_to_scene + the viz-frame fix (scene_visualizer_3d.viz_frame_pose)."""
import os
import sys

import numpy as np
import open3d as o3d

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_geometry as rg

import scene_visualizer_open3d as svo
from scene_visualizer_3d import R_VIZ_UP, viz_frame_pose, viz_frame_points


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def _pose_json(R, t):
    return {"R": np.asarray(R).tolist(), "t": np.asarray(t).flatten().tolist()}


def test_triad_lines_shape_and_values():
    R, t, length = np.eye(3), np.array([1.0, 2.0, 3.0]), 0.1
    points, lines, colors = svo.triad_lines(R, t, length)
    assert points.shape == (6, 3)
    assert lines.shape == (3, 2)
    assert colors.shape == (3, 3)
    assert_close(points[0], t)
    assert_close(points[1], t + [0.1, 0.0, 0.0])
    assert_close(points[2], t)
    assert_close(points[3], t + [0.0, 0.1, 0.0])
    assert_close(points[4], t)
    assert_close(points[5], t + [0.0, 0.0, 0.1])
    assert_close(lines, [[0, 1], [2, 3], [4, 5]])
    assert_close(colors, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_force_arrow_lines_shape_and_values():
    point, vector = np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 2.0])
    points, lines, colors = svo.force_arrow_lines(point, vector)
    assert points.shape == (2, 3)
    assert_close(points[0], point)
    assert_close(points[1], [1.0, 1.0, 3.0])
    assert_close(lines, [[0, 1]])
    assert colors.shape == (1, 3)


def test_merge_linesets_offsets_indices():
    a = (np.zeros((2, 3)), np.array([[0, 1]]), np.array([[1.0, 0.0, 0.0]]))
    b = (np.ones((3, 3)), np.array([[0, 1], [1, 2]]), np.array([[0, 1.0, 0], [0, 1.0, 0]]))
    points, lines, colors = svo.merge_linesets([a, b])
    assert points.shape == (5, 3)
    assert_close(lines, [[0, 1], [2, 3], [3, 4]], msg="second lineset's indices should offset by 2")
    assert colors.shape == (3, 3)


def test_merge_linesets_empty_input():
    points, lines, colors = svo.merge_linesets([])
    assert points.shape == (0, 3)
    assert lines.shape == (0, 2)
    assert colors.shape == (0, 3)


def test_build_scene_linesets_null_rig_pose_only_draws_cameras():
    world_transforms = {"cam0": (np.eye(3), np.zeros(3)), "cam1": (np.eye(3), np.array([1., 0., 0.]))}
    row = {"rig_pose": None, "forces": None}
    points, lines, colors, tactile_point_viz = svo.build_scene_linesets(
        world_transforms, row, rg.tactile_point_in_rig_frame())
    assert len(lines) == 6, "2 cameras x 3 axes, no rig triad, no force arrow"
    assert tactile_point_viz is None


def test_build_scene_linesets_includes_rig_triad_tactile_and_force_in_viz_frame():
    world_transforms = {"cam0": (np.eye(3), np.zeros(3))}
    R_rig, t_rig = np.eye(3), np.array([0.0, 0.0, 0.5])
    forces = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    row = {"rig_pose": _pose_json(R_rig, t_rig), "tactile_pose": _pose_json(np.eye(3), t_rig),
           "forces": forces}
    offset = rg.tactile_point_in_rig_frame()
    points, lines, colors, tactile_point_viz = svo.build_scene_linesets(
        world_transforms, row, offset, force_scale=1.0)
    assert len(lines) == 3 + 3 + 1, "1 camera triad + 1 rig triad + 1 force arrow"
    assert_close(tactile_point_viz, viz_frame_points(t_rig),
                 msg="tactile point should be in the viz frame")


def test_build_scene_linesets_reads_smoothed_pose_fields_when_requested():
    # Phase 8 gap (plan's Known gap #4): scene_visualizer_open3d.py only ever read
    # the raw 'rig_pose'/'tactile_pose' fields, so a corrected-trajectory render
    # (Phase 7's RTS-smoothed poses) silently fell back to the stale raw one. Mirrors
    # scene_visualizer_3d.row_to_scene's own pose_field/tactile_field passthrough.
    world_transforms = {"cam0": (np.eye(3), np.zeros(3))}
    R_raw, t_raw = np.eye(3), np.array([0.0, 0.0, 0.0])
    R_smooth, t_smooth = np.eye(3), np.array([9.0, 9.0, 9.0])
    row = {
        "rig_pose": _pose_json(R_raw, t_raw),
        "rig_pose_smoothed": _pose_json(R_smooth, t_smooth),
        "tactile_pose": _pose_json(np.eye(3), t_raw),
        "tactile_pose_smoothed": _pose_json(np.eye(3), t_smooth),
        "forces": None,
    }
    offset = (np.eye(3), np.zeros(3))
    points, lines, colors, tactile_point_viz = svo.build_scene_linesets(
        world_transforms, row, offset, pose_field="rig_pose_smoothed",
        tactile_field="tactile_pose_smoothed")
    assert_close(tactile_point_viz, viz_frame_points(t_smooth),
                 msg="should read the smoothed tactile point, not the stale raw one")


def test_tactile_trail_points_reads_smoothed_pose_fields_when_requested():
    offset = (np.eye(3), np.zeros(3))
    rows = [{"rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
             "rig_pose_smoothed": _pose_json(np.eye(3), [5.0, 0.0, 0.0]),
             "tactile_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
             "tactile_pose_smoothed": _pose_json(np.eye(3), [5.0, 0.0, 0.0]),
             "forces": None}]
    trail = svo.tactile_trail_points(rows, offset, pose_field="rig_pose_smoothed",
                                      tactile_field="tactile_pose_smoothed")
    assert_close(trail[0], viz_frame_points([5.0, 0.0, 0.0]),
                 msg="should read the smoothed trail point, not the stale raw one")


def test_tactile_trail_points_skips_gap_rows():
    offset = rg.tactile_point_in_rig_frame()
    rows = [
        {"rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.1]), "forces": None},
        {"rig_pose": None, "forces": None},
        {"rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.2]), "forces": None},
    ]
    trail = svo.tactile_trail_points(rows, offset)
    assert trail.shape == (2, 3), "the gap row should be skipped, not held-last"


def test_build_scene_linesets_accepts_explicit_r_viz_override():
    # Threading a session-specific R_viz (e.g. from
    # scene_visualizer_3d.viz_up_rotation_from_mesh_alignment) through must
    # actually change the output, not silently fall back to the R_VIZ_UP
    # default -- otherwise a registered mesh would render with the derived
    # rotation while cameras/rig/tactile still used the old heuristic,
    # producing an internally-inconsistent scene (2026-08-21 fix).
    custom = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    world_transforms = {"cam0": (np.eye(3), np.array([1.0, 0.0, 0.0]))}
    row = {"rig_pose": None, "forces": None}
    points, lines, colors, tactile_point_viz = svo.build_scene_linesets(
        world_transforms, row, rg.tactile_point_in_rig_frame(), R_viz=custom)
    assert_close(points[0], [0.0, -1.0, 0.0], msg="camera triad origin should use the custom R_viz")


def test_tactile_trail_points_accepts_explicit_r_viz_override():
    custom = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    offset = rg.tactile_point_in_rig_frame()
    rows = [{"rig_pose": _pose_json(np.eye(3), [1.0, 0.0, 0.0]),
             "tactile_pose": _pose_json(np.eye(3), [1.0, 0.0, 0.0]), "forces": None}]
    trail = svo.tactile_trail_points(rows, offset, R_viz=custom)
    assert_close(trail[0], viz_frame_points([1.0, 0.0, 0.0], R_viz=custom))


class _FakeViewControl:
    """Records the extrinsic matrix _apply_viewpoint actually hands to the
    renderer on each call, without needing a real Open3D window."""
    def __init__(self):
        self.applied_extrinsics = []

    def convert_from_pinhole_camera_parameters(self, params, allow_arbitrary=True):
        self.applied_extrinsics.append(np.array(params.extrinsic))


def _make_viewpoint_params(extrinsic):
    params = o3d.camera.PinholeCameraParameters()
    params.intrinsic = o3d.camera.PinholeCameraIntrinsic(640, 480, 500.0, 500.0, 320.0, 240.0)
    params.extrinsic = np.asarray(extrinsic, dtype=float)
    return params


def test_apply_viewpoint_is_stable_across_repeated_calls_with_mismatched_r_viz():
    # 2026-08-21 bug (round6_myview.mp4): a picked viewpoint's R_viz (recorded in
    # the .rviz.json sidecar) can legitimately differ from the current scene's
    # R_viz (e.g. picked without --mesh-alignment, rendered with it) -- that's
    # expected and _apply_viewpoint corrects for it. What must NOT happen is the
    # correction compounding call over call: export_video() calls
    # _apply_viewpoint once per row with the SAME loaded `viewpoint` object, so
    # repeated calls with identical inputs must produce the identical output --
    # not an ever-rotating camera, which is what the user saw as "the whole
    # tabletop scene is rotating per-frame".
    original_extrinsic = np.eye(4)
    params = _make_viewpoint_params(original_extrinsic)
    R_viz_at_pick = R_VIZ_UP
    current_R_viz = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    viewpoint = (params, R_viz_at_pick)

    ctr = _FakeViewControl()
    for _ in range(5):
        svo._apply_viewpoint(ctr, np.zeros(3), viewpoint=viewpoint, current_R_viz=current_R_viz)

    for extrinsic in ctr.applied_extrinsics[1:]:
        assert_close(extrinsic, ctr.applied_extrinsics[0],
                      msg="repeated calls with identical inputs must apply the identical viewpoint")
    assert_close(np.array(params.extrinsic), original_extrinsic,
                 msg="the loaded viewpoint's own params must never be mutated by applying it")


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
