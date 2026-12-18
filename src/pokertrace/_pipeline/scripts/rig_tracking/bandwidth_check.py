"""Phase 2 / Track C2 bandwidth check: stream all 3 D415s with depth enabled for a
fixed duration and report delivered color/depth frames per camera, so a USB
bandwidth bottleneck under 3-camera + depth load (CLAUDE.md's documented budget
risk) is caught empirically before anything (Phase 2's recorder, Phase 3's
registration) is built on top of it.

Run directly, e.g.:
    python3 scripts/rig_tracking/bandwidth_check.py --duration 30
If `Incomplete frame`/`Discarding frame` warnings appear, drop down the documented
fallback ladder (depth 848x480 -> 640x480 -> 640x480@15fps -> lower color res) and
re-run before trusting the numbers.
"""
import argparse
import os
import sys
import time

import cv2
import pyrealsense2 as rs

sys.path.append(os.path.dirname(__file__))
from multi_cam_rig_pose import DEFAULT_SERIALS, open_camera

DEFAULT_CALIB_DIR = os.path.join(os.path.dirname(__file__), '..', 'camera_calibration', 'data')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Stream 3 D415s with depth enabled and count frames/sec + '
                    'librealsense frame-drop warnings (Phase 2 bandwidth check).')
    parser.add_argument('--serials', nargs=3, default=list(DEFAULT_SERIALS),
                         metavar=('CAM1', 'CAM2', 'CAM3'))
    parser.add_argument('--calib-dir', default=DEFAULT_CALIB_DIR, type=str)
    parser.add_argument('--width', default=640, type=int, help='Color stream width.')
    parser.add_argument('--height', default=480, type=int, help='Color stream height.')
    parser.add_argument('--fps', default=30, type=int, help='Color stream fps.')
    parser.add_argument('--depth-width', default=848, type=int)
    parser.add_argument('--depth-height', default=480, type=int)
    parser.add_argument('--depth-fps', default=30, type=int)
    parser.add_argument('--duration', default=30.0, type=float, help='Seconds to stream.')
    return parser.parse_args()


def main():
    args = parse_args()
    rs.log_to_console(rs.log_severity.warn)  # surfaces Incomplete/Discarding frame warnings

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)

    cams = []
    try:
        for serial in args.serials:
            print(f"Starting {serial} (color {args.width}x{args.height}@{args.fps}, "
                  f"depth {args.depth_width}x{args.depth_height}@{args.depth_fps})...")
            cams.append(open_camera(
                serial, args.calib_dir, args.width, args.height, args.fps, aruco_dict,
                enable_depth=True, depth_width=args.depth_width,
                depth_height=args.depth_height, depth_fps=args.depth_fps))
    except Exception:
        for cam in cams:
            cam['pipeline'].stop()
        raise

    color_counts = {cam['serial']: 0 for cam in cams}
    depth_counts = {cam['serial']: 0 for cam in cams}
    print(f"Streaming for {args.duration:.0f}s...")
    start = time.time()
    try:
        while time.time() - start < args.duration:
            for cam in cams:
                frames = cam['pipeline'].poll_for_frames()
                if frames.size() == 0:
                    continue
                if frames.get_color_frame():
                    color_counts[cam['serial']] += 1
                aligned = cam['align'].process(frames)
                if aligned.get_depth_frame():
                    depth_counts[cam['serial']] += 1
    finally:
        elapsed = time.time() - start
        for cam in cams:
            cam['pipeline'].stop()

    print(f"\n=== Bandwidth check results ({elapsed:.1f}s) ===")
    for cam in cams:
        serial = cam['serial']
        print(f"{serial}: color {color_counts[serial] / elapsed:.1f} fps "
              f"({color_counts[serial]} frames), depth {depth_counts[serial] / elapsed:.1f} fps "
              f"({depth_counts[serial]} frames)")


if __name__ == '__main__':
    main()
