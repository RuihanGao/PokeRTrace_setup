#!/usr/bin/env python3
"""Phase 3: log N seconds of /tactile/sensor_data at rest and report per-taxel, per-axis
mean/std, flagged against the Phase 1 reference sample (fixtures/sample_message.json).

Usage:
    python3 log_baseline.py [--duration 8] [--tolerance 0.01]

Requires a roscore and a running xela_bridge_node publishing /tactile/sensor_data.
"""
import argparse
import json
import os
import sys

import numpy as np
import rospy

import baseline_stats
import sensor_parser
from xela_msgs.msg import SensorData

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "sample_message.json")
TAXEL_COUNT = 4
AXES_PER_TAXEL = 3
AXIS_NAMES = ("Fx", "Fy", "Fz")


def load_reference_forces():
    with open(FIXTURE_PATH) as f:
        raw = json.load(f)
    calibrated = raw["1"]["calibrated"]
    return np.array(calibrated, dtype=np.float32).reshape(TAXEL_COUNT, AXES_PER_TAXEL)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=8.0,
                         help="seconds to log at rest (default 8, per plan's 5-10s window)")
    parser.add_argument("--tolerance", type=float, default=0.01,
                         help="max |mean - reference| (N) before flagging drift")
    parser.add_argument("--topic", default="/tactile/sensor_data")
    return parser.parse_args(argv[1:])


def main():
    args = parse_args(rospy.myargv(sys.argv))
    rospy.init_node("log_baseline", anonymous=True)

    samples = []

    def callback(msg):
        forces = np.array(msg.calibrated, dtype=np.float32).reshape(TAXEL_COUNT, AXES_PER_TAXEL)
        samples.append(forces)

    sub = rospy.Subscriber(args.topic, SensorData, callback)
    rospy.loginfo(f"log_baseline: logging {args.topic} at rest for {args.duration}s...")
    rospy.sleep(args.duration)
    sub.unregister()

    if not samples:
        rospy.logerr("log_baseline: no messages received -- is xela_bridge_node running?")
        sys.exit(1)

    stats = baseline_stats.compute_baseline_stats(np.stack(samples))
    reference = load_reference_forces()
    drift = baseline_stats.compare_to_reference(stats["mean"], reference, args.tolerance)

    print(f"\n{len(samples)} samples over {args.duration}s")
    print(f"{'taxel':>6} {'axis':>4} {'mean':>12} {'std':>12} {'reference':>12} {'drift?':>7}")
    any_drift = False
    for taxel in range(TAXEL_COUNT):
        for axis in range(AXES_PER_TAXEL):
            flagged = bool(drift[taxel, axis])
            any_drift = any_drift or flagged
            print(f"{taxel:>6} {AXIS_NAMES[axis]:>4} "
                  f"{stats['mean'][taxel, axis]:>12.6f} {stats['std'][taxel, axis]:>12.6f} "
                  f"{reference[taxel, axis]:>12.6f} {'DRIFT' if flagged else '':>7}")

    print()
    if any_drift:
        print(f"DRIFT DETECTED beyond tolerance {args.tolerance} -- see Phase 3 options "
              "(a) subtract measured offset in exporter, (b) run xela_conf recalibration.")
    else:
        print(f"No drift beyond tolerance {args.tolerance} -- calibration still valid.")


if __name__ == "__main__":
    main()
