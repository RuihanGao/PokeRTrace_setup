"""Assert-based tests for playback_session.py's pure (non-cv2/display) helpers -- no pytest in
this env, run directly: `python3 scripts/multimodal_sync/test_playback_session.py`. Covers the
per-row overlay-pose computation, the tactile_pose recorded-field-vs-fallback logic (plan Phase
9's caveat about data/phase6_breakpoint/ predating the Phase 7 tactile_pose field), fps inference,
and the force-summary text -- none of which need cv2.imshow/a display to check."""
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_geometry as rg

import playback_session as ps


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def _pose_json(R, t):
    return {"R": np.asarray(R).tolist(), "t": np.asarray(t).flatten().tolist()}


def test_pose_from_json_none_when_null():
    assert ps._pose_from_json(None) is None


def test_pose_from_json_roundtrips_R_and_t():
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    t = np.array([0.1, 0.2, 0.3])
    R_out, t_out = ps._pose_from_json(_pose_json(R, t))
    assert_close(R_out, R)
    assert_close(t_out, t)


def test_world_rig_pose_defaults_to_rig_pose_field():
    R, t = np.eye(3), np.array([1.0, 2.0, 3.0])
    row = {"rig_pose": _pose_json(R, t), "rig_pose_smoothed": None}
    R_out, t_out = ps.world_rig_pose(row)
    assert_close(R_out, R)
    assert_close(t_out, t)


def test_world_rig_pose_reads_alternate_pose_field():
    # smooth_session.py (Phase 7) adds 'rig_pose_smoothed' alongside the raw 'rig_pose'
    # in the SAME manifest row -- world_rig_pose must be able to select either field by
    # name so a raw-vs-smoothed side-by-side render can share one manifest.
    R_raw, t_raw = np.eye(3), np.array([1.0, 2.0, 3.0])
    R_smooth, t_smooth = np.eye(3), np.array([9.0, 9.0, 9.0])
    row = {"rig_pose": _pose_json(R_raw, t_raw), "rig_pose_smoothed": _pose_json(R_smooth, t_smooth)}
    R_out, t_out = ps.world_rig_pose(row, pose_field="rig_pose_smoothed")
    assert_close(R_out, R_smooth)
    assert_close(t_out, t_smooth)


def test_world_rig_pose_alternate_field_null_returns_none():
    row = {"rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]), "rig_pose_smoothed": None}
    assert ps.world_rig_pose(row, pose_field="rig_pose_smoothed") is None


def test_tactile_pose_for_row_reads_alternate_tactile_field():
    R_smooth, t_smooth = np.eye(3), np.array([5.0, 5.0, 5.0])
    row = {
        "rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
        "tactile_pose": _pose_json(np.eye(3), [1.0, 1.0, 1.0]),
        "tactile_pose_smoothed": _pose_json(R_smooth, t_smooth),
        "rig_pose_smoothed": _pose_json(R_smooth, t_smooth - [0, 0, -rg.DEFAULT_TACTILE_OFFSET_M]),
    }
    R_out, t_out = ps.tactile_pose_for_row(row, rg.tactile_point_in_rig_frame(),
                                            tactile_field="tactile_pose_smoothed", pose_field="rig_pose_smoothed")
    assert_close(R_out, R_smooth)
    assert_close(t_out, t_smooth)


def test_tactile_pose_for_row_explicit_derivation_uses_alternate_pose_field():
    # Missing corrected tactile fields require explicit derivation from selected geometry.
    R_rig, t_rig = np.eye(3), np.array([0.0, 0.0, 0.5])
    row = {"rig_pose": _pose_json(np.eye(3), [9.0, 9.0, 9.0]),
           "rig_pose_smoothed": _pose_json(R_rig, t_rig)}
    offset = rg.tactile_point_in_rig_frame()
    R_out, t_out = ps.tactile_pose_for_row(row, offset, tactile_field="derive",
                                            pose_field="rig_pose_smoothed")
    R_expected, t_expected = rg.compose_poses(R_rig, t_rig, *offset)
    assert_close(R_out, R_expected)
    assert_close(t_out, t_expected)


def test_tactile_pose_prefers_recorded_field_when_present():
    # Row has an explicit tactile_pose (Phase 7+ manifest) that differs from what
    # rig_pose+offset would compose to -- the recorded field must win, not be
    # recomputed, since it's the authoritative value rig_fusion_live.py already
    # composed at record time.
    recorded_R, recorded_t = np.eye(3), np.array([9.0, 9.0, 9.0])
    row = {
        "rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
        "tactile_pose": _pose_json(recorded_R, recorded_t),
    }
    R_out, t_out = ps.tactile_pose_for_row(row, rg.tactile_point_in_rig_frame())
    assert_close(R_out, recorded_R)
    assert_close(t_out, recorded_t)


def test_tactile_pose_recorded_field_null_stays_null_even_with_rig_pose():
    # tactile_pose key present but null means "no fused estimate that tick" (same
    # condition rig_pose is null under, per multimodal_recorder.py) -- must NOT fall
    # back to composing from rig_pose just because rig_pose happens to be non-null
    # (defensive case; in practice rig_fusion_live.py sets both together).
    row = {
        "rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
        "tactile_pose": None,
    }
    assert ps.tactile_pose_for_row(row, rg.tactile_point_in_rig_frame()) is None


def test_tactile_pose_falls_back_to_rig_pose_when_key_missing():
    # Old-format manifest (e.g. data/phase6_breakpoint/, predates Phase 7) has no
    # "tactile_pose" key at all -- must compose it from rig_pose + the offset instead.
    R_rig, t_rig = np.eye(3), np.array([0.0, 0.0, 0.5])
    row = {"rig_pose": _pose_json(R_rig, t_rig)}  # no "tactile_pose" key
    offset = rg.tactile_point_in_rig_frame()
    R_out, t_out = ps.tactile_pose_for_row(row, offset)
    R_expected, t_expected = rg.compose_poses(R_rig, t_rig, *offset)
    assert_close(R_out, R_expected)
    assert_close(t_out, t_expected)


def test_tactile_pose_none_when_key_missing_and_rig_pose_none():
    row = {"rig_pose": None}
    assert ps.tactile_pose_for_row(row, rg.tactile_point_in_rig_frame()) is None


def test_camera_overlay_poses_both_none_when_no_rig_pose():
    row = {"rig_pose": None}
    world_transforms = {"camA": (np.eye(3), np.zeros(3))}
    overlays = ps.camera_overlay_poses(row, world_transforms, rg.tactile_point_in_rig_frame())
    assert overlays["camA"]["rig"] is None
    assert overlays["camA"]["tactile"] is None


def test_camera_overlay_poses_identity_world_transform():
    # World frame == camA's own frame (identity world transform) -> camA's overlay
    # pose should equal the row's rig_pose/tactile_pose directly.
    R_rig, t_rig = np.eye(3), np.array([0.0, 0.0, 0.5])
    offset = rg.tactile_point_in_rig_frame()
    row = {"rig_pose": _pose_json(R_rig, t_rig)}  # no tactile_pose -> composed fallback
    world_transforms = {"camA": (np.eye(3), np.zeros(3))}
    overlays = ps.camera_overlay_poses(row, world_transforms, offset)

    assert_close(overlays["camA"]["rig"][0], R_rig)
    assert_close(overlays["camA"]["rig"][1], t_rig)
    R_expected, t_expected = rg.compose_poses(R_rig, t_rig, *offset)
    assert_close(overlays["camA"]["tactile"][0], R_expected)
    assert_close(overlays["camA"]["tactile"][1], t_expected)


def test_infer_fps_matches_recorded_rate():
    rows = [{"t": 0.0 + 0.1 * i} for i in range(10)]
    fps = ps.infer_fps(rows)
    assert abs(fps - 10.0) < 1e-6, f"expected ~10.0, got {fps}"


def test_infer_fps_default_when_insufficient_data():
    assert ps.infer_fps([{"t": 0.0}], default_fps=7.5) == 7.5
    assert ps.infer_fps([], default_fps=7.5) == 7.5


def test_force_summary_text_none_when_forces_none():
    assert ps.force_summary_text(None) is None


def test_force_summary_text_identifies_peak_taxel_axis():
    forces = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.29, 0.13, 3.72], [0.0, 0.0, 0.0]]
    text = ps.force_summary_text(forces)
    assert "taxel 2" in text, text
    assert "Fz" in text, text
    assert "3.72" in text, text


def test_export_video_writes_one_frame_per_row():
    # No calib/rig_pose involved -- rows have no rig_pose, so draw_camera_tile never
    # touches cam['camera_matrix']/dist_coeffs, letting this test avoid needing real
    # calibration files or a display (cv2.VideoWriter works headless).
    tmpdir = tempfile.mkdtemp()
    try:
        serials = ['camA', 'camB', 'camC']
        for serial in serials:
            frame_dir = os.path.join(tmpdir, 'frames', serial)
            os.makedirs(frame_dir)
            cv2.imwrite(os.path.join(frame_dir, 'rgb_0.png'), np.zeros((48, 64, 3), np.uint8))
            cv2.imwrite(os.path.join(frame_dir, 'rgb_1.png'), np.zeros((48, 64, 3), np.uint8))
        rows = [
            {"index": 0, "image_paths": {s: f"frames/{s}/rgb_0.png" for s in serials},
             "rig_pose": None, "forces": None},
            {"index": 1, "image_paths": {s: f"frames/{s}/rgb_1.png" for s in serials},
             "rig_pose": None, "forces": None},
        ]
        cams = {s: {"camera_matrix": None, "dist_coeffs": None} for s in serials}
        world_transforms = {s: (np.eye(3), np.zeros(3)) for s in serials}
        output_path = os.path.join(tmpdir, "out.mp4")

        wrote = ps.export_video(tmpdir, rows, serials, cams, world_transforms,
                                 rg.tactile_point_in_rig_frame(), tag_size=0.02, scale=1.0,
                                 fps=10.0, output_path=output_path)
        assert wrote is True
        assert os.path.exists(output_path)

        cap = cv2.VideoCapture(output_path)
        count = 0
        while cap.read()[0]:
            count += 1
        cap.release()
        assert count == len(rows), f"expected {len(rows)} frames written, got {count}"
    finally:
        shutil.rmtree(tmpdir)


def test_export_video_false_and_no_file_when_no_rows():
    wrote = ps.export_video("unused", [], ['camA'], {}, {}, rg.tactile_point_in_rig_frame(),
                             tag_size=0.02, scale=1.0, fps=10.0,
                             output_path=os.path.join(tempfile.mkdtemp(), "out.mp4"))
    assert wrote is False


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
