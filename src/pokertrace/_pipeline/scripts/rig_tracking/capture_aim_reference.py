"""Grab one settled-exposure still from each D415 and tile them into a single reference
image (plan Phase 3.5).

Two uses, both of which the project has needed and not had:

1. **Checking the aim** without a live GUI session -- the agent can look at the saved
   tiled PNG and say whether the board and the object are actually in every camera's view.
2. **Detecting an accidental bump.** Every artifact from extrinsics onward silently assumes
   the cameras have not moved since calibration, and the symptom of a nudged camera is a
   mysterious reprojection error, not an error message. Re-run this at any later point and
   diff against the reference to tell "someone knocked a pole" apart from "the maths is
   wrong" in one step.

**Discards the exposure ramp.** Per CLAUDE.md known issue #9, the first 4-6 colour frames of
every RealSense session are pure black and the next ~5 are a brightness ramp; this grabs
`--warmup` frames and keeps only the last, so the reference is never a black or half-exposed
image. The per-camera mean grey of the kept frame is printed so a still-dark frame is
visible rather than assumed away.

Hardware ownership: stop multi_camera.launch first -- pyrealsense2 and the ROS nodelet both
claim the USB device exclusively (same constraint as multi_cam_preview.py).

Usage:
    python3 scripts/rig_tracking/capture_aim_reference.py --output logs/20261005/phase3_camera_aim.png
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from multi_cam_rig_pose import DEFAULT_SERIALS
from view_utils import tile_grid


def parse_args():
    parser = argparse.ArgumentParser(
        description='Save one settled-exposure colour still per camera, tiled into one PNG.')
    parser.add_argument('--serials', nargs='+', default=list(DEFAULT_SERIALS),
                        help='Camera serials, in the order they should be tiled.')
    parser.add_argument('--width', default=640, type=int)
    parser.add_argument('--height', default=480, type=int)
    parser.add_argument('--fps', default=30, type=int)
    parser.add_argument('--warmup', default=40, type=int,
                        help='Frames to pull and discard before keeping one, so the '
                             'black/ramping exposure frames are never what gets saved.')
    parser.add_argument('--output', required=True, type=str,
                        help='Output PNG path for the tiled reference image.')
    parser.add_argument('--save-individual', action='store_true',
                        help='Also write <output_dir>/<serial>.png per camera.')
    return parser.parse_args()


def grab_settled_frame(serial, width, height, fps, warmup):
    """Open one camera, pull `warmup` colour frames, return the last one (BGR)."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline.start(config)
    try:
        frame = None
        for _ in range(max(1, warmup)):
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            color = frames.get_color_frame()
            if color:
                frame = np.asanyarray(color.get_data()).copy()
        if frame is None:
            raise RuntimeError(f'{serial}: no colour frame received')
        return frame
    finally:
        pipeline.stop()


def annotate(frame, serial, mean_grey):
    out = frame.copy()
    label = f'{serial}  mean={mean_grey:.1f}'
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    args = parse_args()
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    panels = []
    for serial in args.serials:
        frame = grab_settled_frame(serial, args.width, args.height, args.fps, args.warmup)
        mean_grey = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        print(f'{serial}: {frame.shape[1]}x{frame.shape[0]}, mean grey {mean_grey:.1f}'
              + ('   <-- SUSPICIOUSLY DARK, raise --warmup' if mean_grey < 20 else ''))
        if args.save_individual:
            cv2.imwrite(os.path.join(out_dir, f'{serial}.png'), frame)
        panels.append(annotate(frame, serial, mean_grey))
        # Cameras are opened one at a time rather than concurrently: this is a static
        # reference shot, so there is nothing to synchronise, and sequential opens avoid
        # the documented RS2_USB_STATUS_BUSY claim race.
        time.sleep(0.2)

    cv2.imwrite(args.output, tile_grid(panels))
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
