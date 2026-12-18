"""Quick live preview of all 3 D415 color streams tiled in one window -- for
physically adjusting camera FOV/aim before running detection scripts. No AprilTag
detection, no intrinsics loading: lowest-latency loop possible for this purpose.

Camera ownership conflict (see CLAUDE.md): stop multi_camera.launch first --
pyrealsense2 opening a device directly and the ROS nodelet both claim the USB
device exclusively.
"""
import argparse

import cv2
import numpy as np
import pyrealsense2 as rs

from view_utils import tile_grid

DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Tile all 3 D415 color streams in one window for quick FOV/aim '
                    'adjustment.')
    parser.add_argument('--serials', nargs=3, default=list(DEFAULT_SERIALS),
                         metavar=('CAM1', 'CAM2', 'CAM3'),
                         help='RealSense D415 serial numbers, in display order '
                              '(left to right).')
    parser.add_argument('--width', default=640, type=int, help='Color stream width.')
    parser.add_argument('--height', default=480, type=int, help='Color stream height.')
    parser.add_argument('--fps', default=30, type=int, help='Color stream fps.')
    parser.add_argument('--scale', default=0.5, type=float,
                         help='Shrink each tile by this factor before display, so the '
                              '2-top/1-bottom grid fits on screen. 1.0 = full res.')
    parser.add_argument('--no-crosshair', action='store_true',
                         help='Hide the centre crosshair/box aiming guide.')
    parser.add_argument('--centre-box-frac', default=0.25, type=float,
                         help='Size of the centre tolerance box, as a fraction of frame.')
    return parser.parse_args()


def start_pipeline(serial, width, height, fps):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline.start(config)
    return pipeline


def draw_centre_crosshair(image, box_frac=0.25):
    """Crosshair plus a centre box, for aiming every camera at one physical point.

    Pointing all three cameras at a common target is what maximises their shared workspace
    -- measured on this rig, re-aiming alone grows the three-camera overlap by ~1.4x at no
    cost in object resolution. Doing that by eye needs a reference mark in the live view,
    which this supplies; the box is a tolerance guide, since the overlap is insensitive to
    a few cm of aiming error.
    """
    h, w = image.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(image, (cx, 0), (cx, h), (0, 255, 255), 1)
    cv2.line(image, (0, cy), (w, cy), (0, 255, 255), 1)
    bw, bh = int(w * box_frac / 2), int(h * box_frac / 2)
    cv2.rectangle(image, (cx - bw, cy - bh), (cx + bw, cy + bh), (0, 255, 255), 1)
    return image


def main():
    args = parse_args()

    pipelines = []
    try:
        for serial in args.serials:
            print(f"Starting {serial}...")
            pipelines.append(start_pipeline(serial, args.width, args.height, args.fps))
    except Exception:
        for pipeline in pipelines:
            pipeline.stop()
        raise

    print("Streaming all 3 cameras tiled side by side. Press 'q' to quit.")
    last_images = [np.zeros((args.height, args.width, 3), dtype=np.uint8) for _ in args.serials]

    try:
        while True:
            for i, pipeline in enumerate(pipelines):
                frames = pipeline.poll_for_frames()
                if frames.size() == 0:
                    continue
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                last_images[i] = np.asanyarray(color_frame.get_data())

            tiles = []
            for serial, image in zip(args.serials, last_images):
                tile = image.copy()
                if not args.no_crosshair:
                    draw_centre_crosshair(tile, args.centre_box_frac)
                cv2.putText(tile, serial, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0), 2)
                tiles.append(tile)

            grid = tile_grid(tiles, scale=args.scale)
            cv2.imshow("multi_cam_preview (top: cam1, cam2 | bottom: cam3)", grid)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        for pipeline in pipelines:
            pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
