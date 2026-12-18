"""Assert-based tests for xela_bridge_node.build_sensor_data_msg (no pytest in this env -- run
directly: `python3 scripts/tactile_sensor/test_xela_bridge_node.py`).

Pure-function test: importing xela_bridge_node pulls in rospy/websocket/xela_msgs, but none of
that needs a roscore or network connection to run -- only main() touches those.

Fixture reused from Phase 1 (captured live from xela_server on 2026-08-12, sensor at rest).
"""
import json
import os

import numpy as np

import xela_bridge_node as xbn

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "sample_message.json")


def load_fixture():
    with open(FIXTURE_PATH) as f:
        return json.load(f)


def test_build_returns_sensor_data_msg():
    msg = xbn.build_sensor_data_msg(load_fixture())
    assert type(msg).__name__ == "SensorData"


def test_build_uses_outer_message_as_sequence_number():
    raw = load_fixture()
    msg = xbn.build_sensor_data_msg(raw)
    assert msg.message == raw["message"]


def test_build_uses_sensor_own_time_not_outer_relay_time():
    raw = load_fixture()
    msg = xbn.build_sensor_data_msg(raw)
    assert msg.t == raw["1"]["time"]
    assert msg.t != raw["time"]


def test_build_preserves_flat_calibrated_order():
    raw = load_fixture()
    msg = xbn.build_sensor_data_msg(raw)
    expected = np.array(raw["1"]["calibrated"], dtype=np.float32)
    assert np.allclose(np.array(msg.calibrated, dtype=np.float32), expected), \
        "flat calibrated order must match the wire format, not a reshuffled one"


def test_build_rejects_wrong_length_calibrated():
    raw = load_fixture()
    raw["1"]["calibrated"] = raw["1"]["calibrated"][:11]
    try:
        xbn.build_sensor_data_msg(raw)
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
