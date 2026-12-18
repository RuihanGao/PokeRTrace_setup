"""Assert-based tests for tactile_recorder.py (no pytest in this env -- run directly:
`python3 scripts/tactile_sensor/test_tactile_recorder.py`).

Pure-function/class test: TactileRecorder takes plain (t, message, calibrated) values, the same
shape a rospy SensorData callback would hand it -- no rospy or network needed to run this.
"""
import os
import tempfile

import numpy as np

import tactile_recorder as tr


def make_forces(fill):
    return np.full((tr.TAXEL_COUNT, tr.AXES_PER_TAXEL), fill, dtype=np.float32)


def test_export_round_trips_forces_raw():
    rec = tr.TactileRecorder(baseline_duration=0.0)
    rec.add_message(t=0.0, message=0, calibrated=make_forces(1.0).flatten())
    rec.add_message(t=0.1, message=1, calibrated=make_forces(2.0).flatten())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tactile.npz")
        rec.export(path)
        loaded = np.load(path)
        assert loaded["forces_raw"].shape == (2, 4, 3)
        assert np.allclose(loaded["forces_raw"][0], 1.0)
        assert np.allclose(loaded["forces_raw"][1], 2.0)


def test_export_preserves_t_and_message_order():
    rec = tr.TactileRecorder(baseline_duration=0.0)
    rec.add_message(t=10.0, message=5, calibrated=make_forces(0.0).flatten())
    rec.add_message(t=10.1, message=6, calibrated=make_forces(0.0).flatten())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tactile.npz")
        rec.export(path)
        loaded = np.load(path)
        assert np.allclose(loaded["t"], [10.0, 10.1])
        assert list(loaded["message"]) == [5, 6]


def test_offset_computed_from_baseline_window_only():
    rec = tr.TactileRecorder(baseline_duration=1.0)
    # two baseline samples (within the first 1.0s), both at rest with a fixed bias
    rec.add_message(t=0.0, message=0, calibrated=make_forces(0.5).flatten())
    rec.add_message(t=0.5, message=1, calibrated=make_forces(0.5).flatten())
    # a later "press" sample outside the baseline window -- must not pollute the offset
    rec.add_message(t=2.0, message=2, calibrated=make_forces(9.0).flatten())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tactile.npz")
        rec.export(path)
        loaded = np.load(path)
        assert np.allclose(loaded["offset"], 0.5), f"expected offset 0.5, got {loaded['offset']}"
        assert np.allclose(loaded["forces_corrected"][0], 0.0)
        assert np.allclose(loaded["forces_corrected"][2], 8.5)


def test_zero_offset_when_baseline_duration_is_zero():
    rec = tr.TactileRecorder(baseline_duration=0.0)
    rec.add_message(t=0.0, message=0, calibrated=make_forces(3.0).flatten())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tactile.npz")
        rec.export(path)
        loaded = np.load(path)
        assert np.allclose(loaded["offset"], 0.0)
        assert np.allclose(loaded["forces_corrected"], loaded["forces_raw"])


def test_export_rejects_no_samples():
    rec = tr.TactileRecorder(baseline_duration=1.0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tactile.npz")
        try:
            rec.export(path)
            assert False, "expected ValueError for exporting with no samples"
        except ValueError:
            pass


def test_add_message_rejects_wrong_length_calibrated():
    rec = tr.TactileRecorder(baseline_duration=0.0)
    try:
        rec.add_message(t=0.0, message=0, calibrated=[0.0] * 11)
        assert False, "expected ValueError for wrong-length calibrated array"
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
