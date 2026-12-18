"""Assert-based tests for sensor_parser.py (no pytest in this env -- run directly:
`python3 scripts/tactile_sensor/test_sensor_parser.py`).

Fixture captured live from xela_server on 2026-08-12 (sensor at rest, untouched)."""
import json
import os

import numpy as np

import sensor_parser as sp

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "sample_message.json")


def load_fixture_str():
    with open(FIXTURE_PATH) as f:
        return f.read()


def test_parse_returns_4x3_forces():
    result = sp.parse_sensor_message(load_fixture_str())
    assert result["forces"].shape == (4, 3), f"unexpected shape {result['forces'].shape}"


def test_parse_preserves_flat_taxel_order():
    result = sp.parse_sensor_message(load_fixture_str())
    raw = json.loads(load_fixture_str())["1"]["calibrated"]
    expected = np.array(raw, dtype=np.float32).reshape(4, 3)
    assert np.allclose(result["forces"], expected), "reshape should preserve flat taxel order"


def test_parse_uses_sensor_own_time_not_outer_relay_time():
    raw = json.loads(load_fixture_str())
    result = sp.parse_sensor_message(load_fixture_str())
    assert result["sensor_time"] == raw["1"]["time"], \
        "must read data['1']['time'], not the outer 'time'/'sendtime' relay fields"
    assert result["sensor_time"] != raw["time"], \
        "sensor_time should not equal the outer message's relay timestamp"


def test_parse_rejects_wrong_length_calibrated():
    raw = json.loads(load_fixture_str())
    raw["1"]["calibrated"] = raw["1"]["calibrated"][:11]
    try:
        sp.parse_sensor_message(json.dumps(raw))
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
