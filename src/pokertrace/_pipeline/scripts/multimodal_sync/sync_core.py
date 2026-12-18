"""Approximate-time join across camera, rig-pose, and tactile streams (plan Phase 5).

Thin wrapper around message_filters.ApproximateTimeSynchronizer rather than a hand-rolled
nearest-timestamp join: it already implements the slop-windowed pairing/dropping logic the plan
asks for, and both stamped inputs (sensor_msgs/Image, geometry_msgs/PoseStamped) and the
headerless xela_msgs/SensorData (no Header field, see xela_msgs/msg/SensorData.msg) can feed the
same synchronizer via `allow_headerless` -- headerless messages are stamped with their arrival
time instead of a payload timestamp. Kept separate from sync_node.py so the pairing/slop
behavior is testable with synthetic messages and no roscore (test_sync_core.py).
"""
import message_filters


def build_synchronizer(filters, slop, queue_size=10, allow_headerless=True):
    """filters: message_filters.SimpleFilter instances (message_filters.Subscriber in the real
    node, or bare message_filters.SimpleFilter() stand-ins fed via .signalMessage() in tests).
    slop: max allowed spread (seconds) between the earliest and latest message in a matched set.
    """
    return message_filters.ApproximateTimeSynchronizer(
        filters, queue_size=queue_size, slop=slop, allow_headerless=allow_headerless)
