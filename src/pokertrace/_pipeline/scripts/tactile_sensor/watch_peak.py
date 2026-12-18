#!/usr/bin/env python3
"""Phase 3 known-load sanity check: watch /tactile/sensor_data live and show the taxel/axis
with the largest deviation from the first second's baseline, so a physical press shows up in
real time.

**This is a terminal tool -- it opens no window.** It refreshes one line in place while it
runs, then prints a peak table at the end. Run it in the foreground where you can see it.

(2026-10-11: it used to print *nothing* between the baseline message and the final table, so
"press it and watch the reading respond" was impossible to actually do -- you pressed blind
for the whole run and only learned the answer afterwards. The live line was added for that.
Pass --no-live for the old silent behaviour.)

Usage:
    python3 watch_peak.py [--duration 45] [--no-live] [--full-scale 1.0]
"""
import argparse
import sys

import numpy as np
import rospy

from xela_msgs.msg import SensorData

TAXEL_COUNT = 4
AXES_PER_TAXEL = 3
AXIS_NAMES = ("Fx", "Fy", "Fz")
BASELINE_SECONDS = 1.0
LIVE_REFRESH_HZ = 10.0
BAR_WIDTH = 24
LINE_WIDTH = 110


def format_live_line(elapsed, dev, full_scale, bar_width=BAR_WIDTH, width=LINE_WIDTH):
    """One fixed-width status line for the in-place live display.

    `dev` is the (TAXEL_COUNT, AXES_PER_TAXEL) signed deviation from baseline.
    The bar tracks the largest per-taxel force *magnitude* (vector norm over the
    3 axes), while the numeric readout names the single largest signed axis --
    the magnitude is what you watch to see a press land, the signed axis is what
    tells you which way it pushed.

    Fixed width matters: the caller refreshes with a carriage return, and a
    shorter line would leave tail characters from the previous, longer one on
    screen.
    """
    dev = np.asarray(dev, dtype=np.float64).reshape(TAXEL_COUNT, AXES_PER_TAXEL)
    magnitudes = np.linalg.norm(dev, axis=1)
    taxel, axis = np.unravel_index(np.argmax(np.abs(dev)), dev.shape)
    scale = max(float(full_scale), 1e-9)
    filled = int(round(bar_width * min(1.0, float(magnitudes.max()) / scale)))
    bar = "#" * filled + "-" * (bar_width - filled)
    per_taxel = " ".join(f"t{i}:{magnitudes[i]:.3f}" for i in range(TAXEL_COUNT))
    line = (f"t={elapsed:5.1f}s [{bar}] peak taxel {taxel} "
            f"{AXIS_NAMES[axis]}={dev[taxel, axis]:+.4f} N | {per_taxel}")
    return line[:width].ljust(width)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--topic", default="/tactile/sensor_data")
    parser.add_argument("--live", dest="live", action="store_true", default=True,
                        help="Refresh a status line in place while running (default).")
    parser.add_argument("--no-live", dest="live", action="store_false",
                        help="Silent until the final table (pre-2026-10-11 behaviour).")
    parser.add_argument("--full-scale", type=float, default=1.0,
                        help="Force magnitude (N) that fills the bar. Auto-grows if "
                             "exceeded, so a too-small value is self-correcting.")
    return parser.parse_args(argv[1:])


def main():
    args = parse_args(rospy.myargv(sys.argv))
    rospy.init_node("watch_peak", anonymous=True)

    state = {"baseline": None, "baseline_samples": [], "start": None,
             "peak_dev": np.zeros((TAXEL_COUNT, AXES_PER_TAXEL)),
             "peak_val": np.zeros((TAXEL_COUNT, AXES_PER_TAXEL)),
             "last_print": 0.0, "full_scale": args.full_scale}

    def callback(msg):
        forces = np.array(msg.calibrated, dtype=np.float32).reshape(TAXEL_COUNT, AXES_PER_TAXEL)
        now = rospy.get_time()
        if state["start"] is None:
            state["start"] = now
        if state["baseline"] is None:
            state["baseline_samples"].append(forces)
            if now - state["start"] >= BASELINE_SECONDS:
                state["baseline"] = np.mean(state["baseline_samples"], axis=0)
                rospy.loginfo("watch_peak: baseline captured, press a taxel now")
            return
        dev = forces - state["baseline"]
        abs_dev = np.abs(dev)
        larger = abs_dev > state["peak_dev"]
        state["peak_dev"] = np.where(larger, abs_dev, state["peak_dev"])
        state["peak_val"] = np.where(larger, dev, state["peak_val"])

        if args.live and now - state["last_print"] >= 1.0 / LIVE_REFRESH_HZ:
            state["last_print"] = now
            magnitude = float(np.linalg.norm(dev, axis=1).max())
            if magnitude > state["full_scale"]:
                state["full_scale"] = magnitude
            sys.stdout.write("\r" + format_live_line(now - state["start"], dev,
                                                      state["full_scale"]))
            sys.stdout.flush()

    rospy.Subscriber(args.topic, SensorData, callback)
    rospy.sleep(args.duration)

    if args.live:
        sys.stdout.write("\r" + " " * LINE_WIDTH + "\r")
        sys.stdout.flush()

    peak_dev = state["peak_dev"]
    peak_val = state["peak_val"]
    taxel, axis = np.unravel_index(np.argmax(peak_dev), peak_dev.shape)
    print(f"\nLargest deviation from baseline over {args.duration}s: "
          f"taxel {taxel}, {AXIS_NAMES[axis]} = {peak_val[taxel, axis]:+.4f} N "
          f"(|dev|={peak_dev[taxel, axis]:.4f} N)")
    print(f"Full peak-deviation table (signed N):")
    print(f"{'taxel':>6} {'Fx':>10} {'Fy':>10} {'Fz':>10}")
    for t in range(TAXEL_COUNT):
        print(f"{t:>6} {peak_val[t, 0]:>10.4f} {peak_val[t, 1]:>10.4f} {peak_val[t, 2]:>10.4f}")


if __name__ == "__main__":
    main()
