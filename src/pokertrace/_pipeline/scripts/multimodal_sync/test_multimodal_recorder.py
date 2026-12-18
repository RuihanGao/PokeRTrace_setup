"""Assert-based tests for multimodal_recorder.py (no pytest in this env -- run directly:
`python3 scripts/multimodal_sync/test_multimodal_recorder.py`). No cv2/rospy required: image
writes go through an injected fake `image_writer` so these tests never touch real image codecs,
matching tactile_recorder's precedent of testing the buffering/export logic in isolation."""
import json
import os
import shutil
import tempfile

import numpy as np

import multimodal_recorder as mr

SERIALS = ("camA", "camB")
NO_DEPTH = {s: None for s in SERIALS}
NO_DETECTIONS = {s: {"tags": {}, "per_camera_rig_pose": None, "num_tags": 0} for s in SERIALS}


def _fake_writer(calls):
    def writer(path, image):
        calls.append((path, image))
    return writer


def _make_recorder(tmpdir, calls, camera_meta=None):
    return mr.MultimodalRecorder(os.path.join(tmpdir, "session"), SERIALS,
                                  image_writer=_fake_writer(calls), camera_meta=camera_meta)


def _read_manifest(tmpdir):
    path = os.path.join(tmpdir, "session", "manifest.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_add_timestep_writes_one_image_per_camera_and_manifest_row():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {"camA": np.zeros((2, 2, 3), dtype=np.uint8),
                  "camB": np.ones((2, 2, 3), dtype=np.uint8)}
        recorder.add_timestep(t=1.0, images=images, rig_pose=None, forces=None,
                               tactile_pose=None, depth_images=NO_DEPTH,
                               detections=NO_DETECTIONS)
        recorder.close()

        assert len(recorder) == 1
        assert len(calls) == 2  # no depth frames this tick -> rgb writes only
        written_paths = {p for p, _ in calls}
        assert any("camA" in p and "000000" in p for p in written_paths)
        assert any("camB" in p and "000000" in p for p in written_paths)

        rows = _read_manifest(tmpdir)
        assert len(rows) == 1
        assert rows[0]["index"] == 0
        assert rows[0]["t"] == 1.0
        assert rows[0]["rig_pose"] is None
        assert rows[0]["forces"] is None
        assert rows[0]["tactile_pose"] is None
        assert set(rows[0]["image_paths"].keys()) == set(SERIALS)
    finally:
        shutil.rmtree(tmpdir)


def test_rig_pose_serialized_as_R_t_lists():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {s: np.zeros((2, 2, 3), dtype=np.uint8) for s in SERIALS}
        R = np.eye(3)
        t = np.array([0.1, 0.2, 0.3])
        recorder.add_timestep(t=2.0, images=images, rig_pose=(R, t), forces=None,
                               tactile_pose=None, depth_images=NO_DEPTH,
                               detections=NO_DETECTIONS)
        recorder.close()

        rows = _read_manifest(tmpdir)
        assert rows[0]["rig_pose"]["R"] == R.tolist()
        assert rows[0]["rig_pose"]["t"] == t.tolist()
    finally:
        shutil.rmtree(tmpdir)


def test_tactile_pose_serialized_as_R_t_lists():
    # Same (R, t) -> {"R": ..., "t": ...} serialization as rig_pose, but recorded as its
    # own field -- the tactile point's world-frame pose (rig_pose composed with Phase 7's
    # rig_geometry.tactile_point_in_rig_frame() offset), not the tag-centroid rig_pose.
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {s: np.zeros((2, 2, 3), dtype=np.uint8) for s in SERIALS}
        R = np.eye(3)
        t = np.array([0.1, 0.2, 0.165])
        recorder.add_timestep(t=2.0, images=images, rig_pose=None, forces=None,
                               tactile_pose=(R, t), depth_images=NO_DEPTH,
                               detections=NO_DETECTIONS)
        recorder.close()

        rows = _read_manifest(tmpdir)
        assert rows[0]["tactile_pose"]["R"] == R.tolist()
        assert rows[0]["tactile_pose"]["t"] == t.tolist()
    finally:
        shutil.rmtree(tmpdir)


def test_forces_serialized_as_nested_list():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {s: np.zeros((2, 2, 3), dtype=np.uint8) for s in SERIALS}
        forces = np.arange(12, dtype=np.float32).reshape(4, 3)
        recorder.add_timestep(t=3.0, images=images, rig_pose=None, forces=forces,
                               tactile_pose=None, depth_images=NO_DEPTH,
                               detections=NO_DETECTIONS)
        recorder.close()

        rows = _read_manifest(tmpdir)
        assert rows[0]["forces"] == forces.tolist()
    finally:
        shutil.rmtree(tmpdir)


def test_wrong_shape_forces_raises():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {s: np.zeros((2, 2, 3), dtype=np.uint8) for s in SERIALS}
        try:
            recorder.add_timestep(t=1.0, images=images, rig_pose=None,
                                   forces=np.zeros((3, 3)), tactile_pose=None,
                                   depth_images=NO_DEPTH, detections=NO_DETECTIONS)
            assert False, "expected ValueError"
        except ValueError:
            pass
        recorder.close()
    finally:
        shutil.rmtree(tmpdir)


def test_missing_camera_key_raises():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {"camA": np.zeros((2, 2, 3), dtype=np.uint8)}  # camB missing
        try:
            recorder.add_timestep(t=1.0, images=images, rig_pose=None, forces=None,
                                   tactile_pose=None, depth_images=NO_DEPTH,
                                   detections=NO_DETECTIONS)
            assert False, "expected ValueError"
        except ValueError:
            pass
        recorder.close()
    finally:
        shutil.rmtree(tmpdir)


def test_index_increments_across_timesteps():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {s: np.zeros((2, 2, 3), dtype=np.uint8) for s in SERIALS}
        for i in range(3):
            recorder.add_timestep(t=float(i), images=images, rig_pose=None, forces=None,
                                   tactile_pose=None, depth_images=NO_DEPTH,
                                   detections=NO_DETECTIONS)
        recorder.close()

        assert len(recorder) == 3
        rows = _read_manifest(tmpdir)
        assert [r["index"] for r in rows] == [0, 1, 2]
        assert [r["t"] for r in rows] == [0.0, 1.0, 2.0]
        camA_paths = [r["image_paths"]["camA"] for r in rows]
        assert len(set(camA_paths)) == 3  # unique filenames, no overwrite
    finally:
        shutil.rmtree(tmpdir)


def test_depth_written_per_camera_with_uint16_dtype_and_filename():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {s: np.zeros((2, 2, 3), dtype=np.uint8) for s in SERIALS}
        depth_images = {"camA": np.zeros((2, 2), dtype=np.uint16),
                         "camB": np.full((2, 2), 1000, dtype=np.uint16)}
        recorder.add_timestep(t=1.0, images=images, rig_pose=None, forces=None,
                               tactile_pose=None, depth_images=depth_images,
                               detections=NO_DETECTIONS)
        recorder.close()

        assert len(calls) == 4  # 2 rgb + 2 depth
        depth_calls = {p: img for p, img in calls if "depth_" in p}
        assert len(depth_calls) == 2
        for path, img in depth_calls.items():
            assert "000000" in path
            assert img.dtype == np.uint16

        rows = _read_manifest(tmpdir)
        assert set(rows[0]["depth_paths"].keys()) == set(SERIALS)
        assert "camA" in rows[0]["depth_paths"]["camA"]
        assert "camB" in rows[0]["depth_paths"]["camB"]
    finally:
        shutil.rmtree(tmpdir)


def test_depth_none_for_one_camera_recorded_as_null_path_no_write():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {s: np.zeros((2, 2, 3), dtype=np.uint8) for s in SERIALS}
        depth_images = {"camA": None, "camB": np.zeros((2, 2), dtype=np.uint16)}
        recorder.add_timestep(t=1.0, images=images, rig_pose=None, forces=None,
                               tactile_pose=None, depth_images=depth_images,
                               detections=NO_DETECTIONS)
        recorder.close()

        depth_calls = [p for p, _ in calls if "depth_" in p]
        assert len(depth_calls) == 1  # camA had no depth frame this tick -> not written

        rows = _read_manifest(tmpdir)
        assert rows[0]["depth_paths"]["camA"] is None
        assert rows[0]["depth_paths"]["camB"] is not None
    finally:
        shutil.rmtree(tmpdir)


def test_detections_serialized_with_tags_pose_and_count():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)
        images = {s: np.zeros((2, 2, 3), dtype=np.uint8) for s in SERIALS}
        detections = {
            "camA": {
                "tags": {0: {"corners": [[1, 2], [3, 4], [5, 6], [7, 8]],
                             "reproj_err_px": 0.5}},
                "per_camera_rig_pose": (np.eye(3), np.array([0.1, 0.2, 0.3])),
                "num_tags": 1,
            },
            "camB": {"tags": {}, "per_camera_rig_pose": None, "num_tags": 0},
        }
        recorder.add_timestep(t=1.0, images=images, rig_pose=None, forces=None,
                               tactile_pose=None, depth_images=NO_DEPTH,
                               detections=detections)
        recorder.close()

        rows = _read_manifest(tmpdir)
        det = rows[0]["detections"]
        assert det["camA"]["tags"]["0"]["corners"] == [[1, 2], [3, 4], [5, 6], [7, 8]]
        assert det["camA"]["tags"]["0"]["reproj_err_px"] == 0.5
        assert det["camA"]["per_camera_rig_pose"]["R"] == np.eye(3).tolist()
        assert det["camA"]["per_camera_rig_pose"]["t"] == [0.1, 0.2, 0.3]
        assert det["camA"]["num_tags"] == 1
        assert det["camB"]["tags"] == {}
        assert det["camB"]["per_camera_rig_pose"] is None
        assert det["camB"]["num_tags"] == 0
    finally:
        shutil.rmtree(tmpdir)


def test_camera_meta_written_once_at_construction_with_expected_keys():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        camera_meta = {
            "camA": {"intrinsics": [[600, 0, 320], [0, 600, 240], [0, 0, 1]],
                     "depth_scale": 0.001, "image_size": [640, 480]},
            "camB": {"intrinsics": [[600, 0, 320], [0, 600, 240], [0, 0, 1]],
                     "depth_scale": 0.001, "image_size": [640, 480]},
            "fitted_extrinsics": {"camA_camB": {"R": np.eye(3).tolist(), "t": [0, 0, 0]}},
            "tag_size_m": 0.018,
            "rig_geometry": {"radius_m": 0.01934, "tilt_deg": 45.0},
            "git_commit": "abc1234",
        }
        recorder = _make_recorder(tmpdir, calls, camera_meta=camera_meta)

        meta_path = os.path.join(tmpdir, "session", "camera_meta.json")
        assert os.path.exists(meta_path)  # written eagerly at construction, before any timestep
        with open(meta_path) as f:
            written = json.load(f)
        assert set(written.keys()) == set(camera_meta.keys())
        assert written["tag_size_m"] == 0.018
        assert written["git_commit"] == "abc1234"

        images = {s: np.zeros((2, 2, 3), dtype=np.uint8) for s in SERIALS}
        for _ in range(2):
            recorder.add_timestep(t=1.0, images=images, rig_pose=None, forces=None,
                                   tactile_pose=None, depth_images=NO_DEPTH,
                                   detections=NO_DETECTIONS)
        recorder.close()

        with open(meta_path) as f:
            written_after = json.load(f)
        assert written_after == written  # untouched by add_timestep calls
    finally:
        shutil.rmtree(tmpdir)


def test_no_camera_meta_by_default():
    tmpdir = tempfile.mkdtemp()
    try:
        calls = []
        recorder = _make_recorder(tmpdir, calls)  # camera_meta=None (default)
        recorder.close()
        assert not os.path.exists(os.path.join(tmpdir, "session", "camera_meta.json"))
    finally:
        shutil.rmtree(tmpdir)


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
