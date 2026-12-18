"""Assert-based tests for smooth_session.py (Phase 7, 2026-08-24) -- no pytest
in this env: run directly `python3 scripts/rig_tracking/test_smooth_session.py`."""
import numpy as np

import rig_geometry as rg
from smooth_session import augment_rows_with_smoothed_poses


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def test_augment_rows_adds_smoothed_fields_without_touching_originals():
    rows = [
        {"index": 0, "rig_pose": {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.5]}, "other": "keep"},
        {"index": 1, "rig_pose": None, "other": "keep2"},
    ]
    R0 = np.eye(3)
    t0 = np.array([0.1, 0.2, 0.6])
    smoothed = [(R0, t0), None]

    result = augment_rows_with_smoothed_poses(rows, smoothed, tactile_offset_m=0.1)

    # Row 0: smoothed fields present and correctly composed.
    assert_close(result[0]["rig_pose_smoothed"]["R"], R0)
    assert_close(result[0]["rig_pose_smoothed"]["t"], t0)
    R_tac_off, t_tac_off = rg.tactile_point_in_rig_frame(0.1)
    R_tac_expected, t_tac_expected = rg.compose_poses(R0, t0, R_tac_off, t_tac_off)
    assert_close(result[0]["tactile_pose_smoothed"]["R"], R_tac_expected)
    assert_close(result[0]["tactile_pose_smoothed"]["t"], t_tac_expected)

    # Row 1: no smoothed estimate -> both new fields None, not dropped.
    assert result[1]["rig_pose_smoothed"] is None
    assert result[1]["tactile_pose_smoothed"] is None

    # Original fields (including 'rig_pose', the RAW pose) must be untouched.
    assert result[0]["other"] == "keep"
    assert result[1]["other"] == "keep2"
    assert_close(result[0]["rig_pose"]["R"], np.eye(3))
    assert result[1]["rig_pose"] is None

    # Original input rows must not be mutated.
    assert "rig_pose_smoothed" not in rows[0]
    assert "rig_pose_smoothed" not in rows[1]


def test_augment_rows_length_mismatch_raises():
    rows = [{"index": 0}]
    try:
        augment_rows_with_smoothed_poses(rows, [None, None])
        assert False, "should raise on length mismatch"
    except ValueError:
        pass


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
