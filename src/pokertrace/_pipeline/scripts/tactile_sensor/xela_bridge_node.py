#!/usr/bin/env python3
"""Native rospy bridge: xela_server websocket -> xela_msgs/SensorData.

Replaces the inherited roslibpy/rosbridge relay (demo_ros.py) -- xela_server now runs on this
same machine, so the rosbridge indirection is unnecessary. See
_plans/2026-08-12_tactile_sensor_integration.md Phase 2.

Usage:
    python3 xela_bridge_node.py --host <xela_server's bound LAN IP> [--port 5000]

The host is never hardcoded here -- xela_server binds to the machine's current LAN IP (DHCP,
changes over time); find it with `ss -tlnp | grep 5000` and pass it explicitly each session.
"""
import argparse
import json
import sys
import threading

import rospy
import websocket

import sensor_parser
from xela_msgs.msg import SensorData

DEFAULT_PORT = 5000
DEFAULT_TOPIC = "/tactile/sensor_data"


def build_sensor_data_msg(data):
    """Build an xela_msgs/SensorData from one decoded xela_server websocket message.

    `data` is a full json.loads'd message (welcome or routine). Delegates the taxel reshape and
    length validation to sensor_parser.parse_sensor_message (single source of truth, reused as-is
    per the Phase 1 plan) -- re-serializes since that function's contract takes a JSON string.
    `t` is the sensor's own per-sample timestamp, not the outer relay time (see sensor_parser
    docstring); `message` is the server's own broadcast sequence number.
    """
    parsed = sensor_parser.parse_sensor_message(json.dumps(data))
    msg = SensorData()
    msg.message = int(data["message"])
    msg.t = parsed["sensor_time"]
    msg.calibrated = parsed["forces"].flatten().tolist()
    return msg


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True,
                         help="xela_server's bound LAN IP (see `ss -tlnp | grep 5000`)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    return parser.parse_args(argv[1:])


def _publish_loop(ws, pub):
    """Runs in a background thread; a blocking ws.recv() in the main thread would swallow
    rospy's SIGTERM/SIGINT handling (rospy.is_shutdown() is only checked between recv() calls,
    and CPython won't run the signal handler while blocked in that C call). Shutdown instead
    closes the socket (see rospy.on_shutdown below), which breaks recv() out of this loop.
    """
    while not rospy.is_shutdown():
        try:
            raw = ws.recv()
        except (OSError, websocket.WebSocketException):
            break
        if not raw:
            break  # ws.close() (shutdown) unblocks recv() with an empty read, not an exception
        try:
            data = json.loads(raw)
            msg = build_sensor_data_msg(data)
        except (ValueError, KeyError, TypeError) as exc:
            rospy.logwarn_throttle(5, f"xela_bridge_node: skipping malformed message: {exc}")
            continue
        pub.publish(msg)


def main():
    args = parse_args(rospy.myargv(sys.argv))
    rospy.init_node("xela_bridge_node")
    pub = rospy.Publisher(args.topic, SensorData, queue_size=10)

    url = f"ws://{args.host}:{args.port}"
    rospy.loginfo(f"xela_bridge_node: connecting to {url}")
    ws = websocket.create_connection(url, timeout=5)
    rospy.on_shutdown(ws.close)

    thread = threading.Thread(target=_publish_loop, args=(ws, pub), daemon=True)
    thread.start()
    rospy.spin()


if __name__ == "__main__":
    main()
