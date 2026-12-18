"""Live preview for placing the OBJECT, not for aiming the cameras.

`multi_cam_preview.py` answers "where is each camera pointed". This answers a different
question that cost a session to discover: **with the rig tip on the object, does every camera
still see the rig's tags?**

The rig's three tags sit ~142 mm above its contact point (the lever arm, settled in
CLAUDE.md). A camera can therefore frame the object perfectly -- `check_aim.py` passes it,
the magenta box is on the object, the board decodes 4/4 -- and still lose the tags on every
poke, because the tags project *above* the object and off the top of the frame. On
2026-11-09 `145522066514` had 108 px of object and only 65 px of room above it.

Re-aiming the camera is the expensive fix: all three share one frame, so touching a pole
invalidates the extrinsics and every artifact fitted against them. Moving the object is free
and changes nothing that is calibrated. This window is for doing that, with the rig actually
held in poke position so the answer is measured rather than modelled -- a vertical world
displacement does not project at the in-plane board scale under a tilted view, so the
headroom line drawn here is a guide, and the detected rig tags are the truth.

Usage -- hold the rig tip on the object while this runs, and slide the object until every
tile reads OK:

    python3 scripts/rig_tracking/place_object_preview.py
    python3 scripts/rig_tracking/place_object_preview.py --save-dir logs/<DATE>

Keys: `q` quit, `s` write one still per camera to --save-dir.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from check_aim import (DEFAULT_BOARD_TAG_IDS, DEFAULT_OBJ_MIN_SATURATION,
                       detect_board_tags, object_coverage)
from multi_cam_rig_pose import DEFAULT_SERIALS
from view_utils import tile_grid

RIG_TAG_IDS = (0, 1, 2)
BOARD_TAG_EDGE_MM = 64.0        # calipered; PIPELINE Stage 2a
LEVER_ARM_MM = 142.363          # rig_center -> contact, CLAUDE.md (settled 2026-11-02)
# The tag ring's own extent above rig_center (20.8 mm radius at 45 deg plus half a 18 mm
# tag) plus slack for a tube held a few degrees off vertical. Not a tight bound -- it only
# sets where the guide line is drawn, and the detected tags override it.
RING_MARGIN_MM = 40.0
# Joint multi-tag PnP needs two tags per camera to resolve the planar flip; one tag is the
# ~100%-ambiguous case that contaminated every early round of this project.
MIN_RIG_TAGS = 2


def required_object_top_px(px_per_mm, lever_arm_mm=LEVER_ARM_MM,
                           margin_mm=RING_MARGIN_MM):
    """Lowest frame row the object's top may occupy and still leave room for the tag ring.

    Returns None when `px_per_mm` is unknown (no board tags decoded this frame), so callers
    can draw nothing rather than draw a line at an invented scale.
    """
    if not px_per_mm or px_per_mm <= 0:
        return None
    return (lever_arm_mm + margin_mm) * px_per_mm


def board_scale_px_per_mm(board_tags, tag_edge_mm=BOARD_TAG_EDGE_MM):
    """Mean px-per-mm from the decoded board tags' edge lengths, or None if none decoded."""
    if not board_tags:
        return None
    return float(np.mean([t['edge_px'] for t in board_tags.values()])) / tag_edge_mm


def camera_placement_verdict(board_ids, rig_ids, object_bbox, required_top_px,
                             board_tag_ids=DEFAULT_BOARD_TAG_IDS,
                             min_rig_tags=MIN_RIG_TAGS):
    """Is this camera ready to record a poke? Pure logic, so it is unit-tested.

    The verdict rests ONLY on what the detector actually sees -- the board tags and the rig
    tags. The headroom line is returned as `advice`, never as a reason to fail: it is
    computed from the in-plane board scale, which is not the scale at which a *vertical*
    displacement projects under a tilted view, so it can easily read "too high" for a
    placement where the camera demonstrably holds the tags. A model must not veto a
    measurement.

    `required_top_px` may be None (no board tags this frame, so no scale) and `object_bbox`
    may be None (no blob); the headroom arm then abstains rather than inventing a number.
    """
    reasons = []
    missing = sorted(set(board_tag_ids) - set(board_ids))
    if missing:
        reasons.append(f'board tags {missing} not decoded')
    n_rig = len(set(rig_ids) & set(RIG_TAG_IDS))
    if n_rig < min_rig_tags:
        reasons.append(f'sees {n_rig} rig tag(s), needs >={min_rig_tags} '
                       '(move the object away from this camera)')
    advice, headroom_px = [], None
    if object_bbox is not None and required_top_px is not None:
        headroom_px = float(object_bbox[1])
        if headroom_px < required_top_px:
            advice.append(f'object top y={headroom_px:.0f}px vs guide '
                          f'{required_top_px:.0f}px -- tight above')
    return {'ok': not reasons, 'reasons': reasons, 'advice': advice,
            'n_rig_tags': n_rig, 'missing_board_tags': missing,
            'object_top_px': headroom_px, 'required_top_px': required_top_px}


def annotate(tile, serial, board_tags, rig_tags, coverage, px_per_mm, verdict):
    """Draw the board tags, rig tags, object box, headroom line and per-camera status."""
    h, w = tile.shape[:2]
    for tag_id, det in board_tags.items():
        cx, cy = det['center']
        cv2.circle(tile, (int(cx), int(cy)), 4, (0, 255, 0), -1)
        cv2.putText(tile, str(tag_id), (int(cx) + 6, int(cy) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    for tag_id, det in rig_tags.items():
        cx, cy = det['center']
        cv2.circle(tile, (int(cx), int(cy)), 6, (255, 0, 255), -1)
        cv2.putText(tile, f'rig{tag_id}', (int(cx) + 8, int(cy) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
    if coverage['bbox'] is not None:
        x, y, bw, bh = coverage['bbox']
        cv2.rectangle(tile, (x, y), (x + bw, y + bh), (255, 0, 255), 2)
    req = verdict['required_top_px']
    if req is not None and req < h:
        cv2.line(tile, (0, int(req)), (w, int(req)), (255, 255, 0), 1)
        cv2.putText(tile, 'keep object top below this line', (8, int(req) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    colour = (0, 255, 0) if verdict['ok'] else (0, 0, 255)
    top = (f'{serial}  board {len(board_tags)}/4  rig {verdict["n_rig_tags"]}/3  '
           f'{"OK" if verdict["ok"] else "NOT READY"}')
    cv2.putText(tile, top, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
    if px_per_mm:
        cv2.putText(tile, f'{px_per_mm:.2f} px/mm', (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    lines = [(r, (0, 0, 255)) for r in verdict['reasons'][:2]]
    lines += [(a, (0, 200, 255)) for a in verdict['advice'][:1]]
    for i, (text, col) in enumerate(lines):
        cv2.putText(tile, text[:58], (8, 40 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, col, 1)
    return tile


def start_pipeline(serial, width, height, fps):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline.start(config)
    return pipeline


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--serials', nargs=3, default=list(DEFAULT_SERIALS))
    p.add_argument('--width', default=640, type=int)
    p.add_argument('--height', default=480, type=int)
    p.add_argument('--fps', default=30, type=int)
    p.add_argument('--scale', default=0.75, type=float)
    p.add_argument('--obj-min-saturation', default=DEFAULT_OBJ_MIN_SATURATION, type=int)
    p.add_argument('--min-rig-tags', default=MIN_RIG_TAGS, type=int)
    p.add_argument('--ring-margin-mm', default=RING_MARGIN_MM, type=float)
    p.add_argument('--save-dir', default=None,
                   help="Where 's' writes stills. Defaults to no saving.")
    p.add_argument('--label', default='placement')
    return p.parse_args()


def main():
    args = parse_args()
    pipelines = []
    try:
        for serial in args.serials:
            print(f'Starting {serial}...')
            pipelines.append(start_pipeline(serial, args.width, args.height, args.fps))
    except Exception:
        for pipeline in pipelines:
            pipeline.stop()
        raise

    print('Hold the rig tip on the object and slide the OBJECT until every tile reads OK.')
    print("Do not touch the camera poles. 'q' quits, 's' saves stills.")
    blank = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    last = [blank.copy() for _ in args.serials]
    try:
        while True:
            for i, pipeline in enumerate(pipelines):
                frames = pipeline.poll_for_frames()
                if frames.size() == 0:
                    continue
                color = frames.get_color_frame()
                if color:
                    last[i] = np.asanyarray(color.get_data())

            tiles, all_ok = [], True
            for serial, image in zip(args.serials, last):
                tile = image.copy()
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                board, _ = detect_board_tags(gray, DEFAULT_BOARD_TAG_IDS)
                rig, _ = detect_board_tags(gray, RIG_TAG_IDS)
                cov = object_coverage(image, min_saturation=args.obj_min_saturation)
                px_per_mm = board_scale_px_per_mm(board)
                req = required_object_top_px(px_per_mm, margin_mm=args.ring_margin_mm)
                verdict = camera_placement_verdict(board, rig, cov['bbox'], req,
                                                   min_rig_tags=args.min_rig_tags)
                all_ok = all_ok and verdict['ok']
                tiles.append(annotate(tile, serial, board, rig, cov, px_per_mm, verdict))

            grid = tile_grid(tiles, scale=args.scale)
            banner = 'ALL CAMERAS OK' if all_ok else 'NOT READY'
            cv2.putText(grid, banner, (10, grid.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if all_ok else (0, 0, 255), 2)
            cv2.imshow('place_object_preview  (top: cam1 cam2 | bottom: cam3)', grid)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s') and args.save_dir:
                os.makedirs(args.save_dir, exist_ok=True)
                for serial, image in zip(args.serials, last):
                    dest = os.path.join(args.save_dir, f'{args.label}_{serial}.png')
                    cv2.imwrite(dest, image)
                print(f'saved stills to {args.save_dir} with label {args.label}')
    finally:
        for pipeline in pipelines:
            pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
