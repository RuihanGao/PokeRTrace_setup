#!/usr/bin/env python3
"""Approximate-time join across camera + rig-pose + tactile topics (plan Phase 5).

Subscribes to N camera color topics (sensor_msgs/Image), the rig-pose topic
(geometry_msgs/PoseStamped, published by rig_fusion_live.py --publish-ros), and the tactile
topic (xela_msgs/SensorData, headerless -- see sync_core.py) via
message_filters.ApproximateTimeSynchronizer (sync_core.build_synchronizer). Logs each matched
set's cross-stream time spread so the plan's breakpoint (run all three producers together,
confirm camera rate doesn't regress) can be checked directly from this node's output plus
`rostopic hz` on the camera topics.

This is Phase 5's synchronization demonstration, not Phase 6's recorder -- it does not persist
anything to disk (see tactile_recorder.py-style export, not yet wired to this synced tuple).

Usage:
    python3 sync_node.py --camera-topics /cam1/color/image_raw /cam2/color/image_raw \\
        /cam3/color/image_raw --rig-topic /rig/pose --tactile-topic /tactile/sensor_data \\
        --slop 0.05
"""
import argparse
import sys

import message_filters
import rospy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image

import sync_core
from xela_msgs.msg import SensorData

DEFAULT_CAMERA_TOPICS = (
    "/cam1/color/image_raw",
    "/cam2/color/image_raw",
    "/cam3/color/image_raw",
)
DEFAULT_RIG_TOPIC = "/rig/pose"
DEFAULT_TACTILE_TOPIC = "/tactile/sensor_data"
DEFAULT_SLOP = 0.05


def _stamp_of(msg):
    if hasattr(msg, "header"):
        return msg.header.stamp.to_sec()
    return None  # headerless (xela_msgs/SensorData) -- stamped internally by arrival time


def build_callback(topics):
    count = [0]

    def callback(*msgs):
        count[0] += 1
        stamps = [_stamp_of(m) for m in msgs]
        known = [s for s in stamps if s is not None]
        spread_ms = (max(known) - min(known)) * 1000.0 if known else float("nan")
        if count[0] % 10 == 1:
            rospy.loginfo(f"synced set #{count[0]}: spread={spread_ms:.1f}ms "
                          f"topics={list(topics)}")

    return callback


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-topics", nargs="*", default=list(DEFAULT_CAMERA_TOPICS),
                         help="Pass with no arguments to sync only /rig/pose + tactile -- e.g. "
                              "when rig_fusion_live.py owns the cameras directly and "
                              "multi_camera.launch (the source of these topics) isn't running "
                              "(camera-ownership conflict, see rig_fusion_live.py docstring).")
    parser.add_argument("--rig-topic", default=DEFAULT_RIG_TOPIC)
    parser.add_argument("--tactile-topic", default=DEFAULT_TACTILE_TOPIC)
    parser.add_argument("--slop", type=float, default=DEFAULT_SLOP,
                         help="Max allowed time spread (s) across a matched set.")
    parser.add_argument("--queue-size", type=int, default=10)
    return parser.parse_args(argv[1:])


def main():
    args = parse_args(rospy.myargv(sys.argv))
    rospy.init_node("multimodal_sync_node")

    topics = list(args.camera_topics) + [args.rig_topic, args.tactile_topic]
    filters = (
        [message_filters.Subscriber(t, Image) for t in args.camera_topics]
        + [message_filters.Subscriber(args.rig_topic, PoseStamped)]
        + [message_filters.Subscriber(args.tactile_topic, SensorData)]
    )
    ats = sync_core.build_synchronizer(filters, slop=args.slop, queue_size=args.queue_size,
                                        allow_headerless=True)
    ats.registerCallback(build_callback(topics))

    rospy.loginfo(f"multimodal_sync_node: synchronizing {topics} (slop={args.slop}s)")
    rospy.spin()


if __name__ == "__main__":
    main()
