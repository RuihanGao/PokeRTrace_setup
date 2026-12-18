"""Assert-based tests for sync_core.py (no pytest in this env -- run directly:
`python3 scripts/multimodal_sync/test_sync_core.py`).

Uses bare message_filters.SimpleFilter() stand-ins fed via .signalMessage() instead of real
rospy.Subscriber/message_filters.Subscriber -- exercises the same ApproximateTimeSynchronizer
pairing/slop logic sync_node.py wires to real topics, with no roscore required.
"""
import message_filters
import rospy
import rospy.rostime as rostime

import sync_core

# ApproximateTimeSynchronizer.add() calls rospy.Time.now() unconditionally (for its
# jump-back-in-time check), even for fully-stamped messages -- needs rostime "initialized"
# to answer as wall-clock without a live node/roscore.
rostime.set_rostime_initialized(True)


class _Header:
    def __init__(self, stamp):
        self.stamp = stamp


class StampedMsg:
    """Stand-in for a headered message (sensor_msgs/Image, geometry_msgs/PoseStamped)."""

    def __init__(self, stamp_sec, label):
        self.header = _Header(rospy.Time.from_sec(stamp_sec))
        self.label = label


class HeaderlessMsg:
    """Stand-in for xela_msgs/SensorData, which has no Header field at all."""

    def __init__(self, label):
        self.label = label


def _make_synchronizer(slop, n_filters=3, allow_headerless=True):
    filters = [message_filters.SimpleFilter() for _ in range(n_filters)]
    received = []
    ats = sync_core.build_synchronizer(filters, slop=slop, allow_headerless=allow_headerless)
    ats.registerCallback(lambda *msgs: received.append(msgs))
    return filters, received


def test_pairs_within_slop():
    filters, received = _make_synchronizer(slop=0.02)
    cam, rig, tactile = filters
    cam.signalMessage(StampedMsg(10.000, "cam"))
    rig.signalMessage(StampedMsg(10.005, "rig"))
    tactile.signalMessage(StampedMsg(9.997, "tactile"))
    assert len(received) == 1, f"expected 1 matched set, got {len(received)}"
    labels = {m.label for m in received[0]}
    assert labels == {"cam", "rig", "tactile"}, f"unexpected labels {labels}"


def test_drops_pairs_outside_slop():
    filters, received = _make_synchronizer(slop=0.02)
    cam, rig, tactile = filters
    cam.signalMessage(StampedMsg(10.000, "cam"))
    rig.signalMessage(StampedMsg(10.500, "rig"))  # 0.5s away, far outside 0.02s slop
    tactile.signalMessage(StampedMsg(10.001, "tactile"))
    assert len(received) == 0, f"expected no matched set, got {len(received)}"


def test_picks_nearest_candidate_within_slop():
    filters, received = _make_synchronizer(slop=0.05)
    cam, rig, tactile = filters
    cam.signalMessage(StampedMsg(10.000, "cam"))
    rig.signalMessage(StampedMsg(10.040, "rig_far"))  # within slop but farther
    rig.signalMessage(StampedMsg(10.010, "rig_near"))  # within slop and nearer
    tactile.signalMessage(StampedMsg(10.005, "tactile"))
    assert len(received) == 1, f"expected 1 matched set, got {len(received)}"
    labels = {m.label for m in received[0]}
    assert "rig_near" in labels, f"expected nearest candidate to win, got {labels}"
    assert "rig_far" not in labels, f"nearest-candidate pick should exclude the farther one"


def test_headerless_message_matches_via_arrival_time():
    filters, received = _make_synchronizer(slop=0.5, allow_headerless=True)
    cam, rig, tactile = filters
    now = rospy.Time.now().to_sec()
    cam.signalMessage(StampedMsg(now, "cam"))
    rig.signalMessage(StampedMsg(now, "rig"))
    tactile.signalMessage(HeaderlessMsg("tactile"))  # stamped internally with arrival time ~ now
    assert len(received) == 1, f"expected 1 matched set, got {len(received)}"
    labels = {m.label for m in received[0]}
    assert labels == {"cam", "rig", "tactile"}, f"unexpected labels {labels}"


def test_headerless_rejected_without_allow_headerless():
    filters, received = _make_synchronizer(slop=0.5, allow_headerless=False)
    cam, rig, tactile = filters
    now = rospy.Time.now().to_sec()
    cam.signalMessage(StampedMsg(now, "cam"))
    rig.signalMessage(StampedMsg(now, "rig"))
    tactile.signalMessage(HeaderlessMsg("tactile"))  # dropped: no header, headerless disallowed
    assert len(received) == 0, f"expected headerless message to be dropped, got {len(received)}"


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
