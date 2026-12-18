#!/usr/bin/env python3
"""Phase 4: record /tactile/sensor_data to a single per-session .npz.

Buffers every (t, message, calibrated) sample via tactile_recorder.TactileRecorder, which also
subtracts a fresh at-rest offset measured from the first `--baseline-duration` seconds of this
same recording (Phase 3's chosen fix for the observed bias drift -- don't touch the sensor
during that window). Exported file has shape (N,), (N,), (N,4,3), (N,4,3), (4,3) for
t/message/forces_raw/forces_corrected/offset respectively.

Requires a roscore and a running xela_bridge_node publishing /tactile/sensor_data.

Usage:
    python3 record_tactile.py --output my_session [--duration 10] [--baseline-duration 2]
    # Ctrl+C to stop early if --duration is omitted; recording exports on stop either way.
"""
import argparse
import os
import sys

import rospy

from tactile_recorder import TactileRecorder
from xela_msgs.msg import SensorData


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True,
                         help="session name; written to data/<output>/tactile.npz")
    parser.add_argument("--duration", type=float, default=None,
                         help="seconds to record; omit to record until Ctrl+C")
    parser.add_argument("--baseline-duration", type=float, default=2.0,
                         help="seconds at the start of the recording to treat as at-rest, for "
                              "offset correction (default 2, per Phase 3's finding); pass 0 to "
                              "skip offset correction")
    parser.add_argument("--topic", default="/tactile/sensor_data")
    return parser.parse_args(argv[1:])


def main():
    args = parse_args(rospy.myargv(sys.argv))
    rospy.init_node("record_tactile", anonymous=True)

    recorder = TactileRecorder(baseline_duration=args.baseline_duration)

    def callback(msg):
        recorder.add_message(t=msg.t, message=msg.message, calibrated=msg.calibrated)

    sub = rospy.Subscriber(args.topic, SensorData, callback)

    if args.duration is not None:
        rospy.loginfo(f"record_tactile: recording {args.topic} for {args.duration}s "
                       f"(first {args.baseline_duration}s at rest for offset baseline -- "
                       "don't touch the sensor yet)...")
        rospy.sleep(args.duration)
        sub.unregister()
    else:
        rospy.loginfo(f"record_tactile: recording {args.topic} until Ctrl+C "
                       f"(first {args.baseline_duration}s at rest for offset baseline -- "
                       "don't touch the sensor yet)...")
        rospy.on_shutdown(sub.unregister)
        rospy.spin()

    if len(recorder) == 0:
        rospy.logerr("record_tactile: no messages received -- is xela_bridge_node running?")
        sys.exit(1)

    output_path = os.path.join("data", args.output, "tactile.npz")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    recorder.export(output_path)
    rospy.loginfo(f"record_tactile: wrote {len(recorder)} samples to {output_path}")


if __name__ == "__main__":
    main()
