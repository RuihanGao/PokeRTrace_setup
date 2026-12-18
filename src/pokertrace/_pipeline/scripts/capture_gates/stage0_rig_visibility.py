"""Stage 0 gate: with the rig tip ON the object, does every camera still decode its tags?

`check_aim.py` grades the board and the object. It cannot answer this one, and the difference
has cost a session: the rig's three tags sit ~142 mm **above** its contact point (the lever
arm, settled in CLAUDE.md), so a camera can frame the object perfectly -- 4/4 board tags, the
magenta box on the object -- and still lose the rig off the top of the frame on every poke.

`logs/<DATE>/aim_headroom.py` models the same thing from the object bbox and a board-derived
px/mm scale. **The model is a screen, not a measurement, and it is conservative**: it flagged
YellowPuff at 116.8 mm and BrownSandwich at 96.8 mm against a 142.363 mm lever arm and both
shipped fine. A vertical world displacement does not project at the in-plane board scale under
a tilted view. The decoded rig tags are the truth; this gate counts them.

What has to be true, and why:

* **>=2 tags in a camera** -- the joint multi-tag PnP that `refuse_session_poses.py` runs needs
  two tags to escape the planar flip. One tag is the ~100 %-ambiguous case that contaminated
  every early round of this project (CLAUDE.md, Phase 6 finding).
* **>=2 such cameras** -- triangulation needs two views.

Read the **frame margin** even on a pass. BrownSandwich's third camera decoded its 2 tags at a
3 px margin, which works and leaves no tolerance for tube tilt; it is recorded in that
package's caveats for exactly that reason.

Run it before the Polycam scan, while sliding the object is still free. After the object is
glued and the scene scanned, it is not -- and the fix is **never** to re-aim a pole, since all
three cameras share one frame.

Usage:
    python3 scripts/rig_tracking/place_object_preview.py --save-dir logs/<DATE> --label rigtest
    # operator holds the tip on the object, presses 's' then 'q'

    python3 scripts/capture_gates/stage0_rig_visibility.py \\
        --dir logs/<DATE> --label rigtest --output logs/<DATE>/stage0_rig_visibility.json

Note this one runs under the **system** `python3`, not `~/.sam2_venv` -- it imports
`check_aim`, which pulls in `pyrealsense2`, which only the system interpreter has. Every
other gate in this directory runs under the venv.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             '..', 'rig_tracking'))
from check_aim import detect_board_tags, object_coverage  # noqa: E402

BOARD_TAG_EDGE_MM = 64.0        # calipered
LEVER_ARM_MM = 142.363          # rig_center -> contact, settled 2026-11-02
SERIALS = ('104122064031', '104122064169', '145522066514')
RIG_TAG_IDS = (0, 1, 2)
BOARD_TAG_IDS = (10, 11, 12, 13)
TIGHT_MARGIN_PX = 10.0          # BrownSandwich shipped at 3 px; below this, say so


def score_camera(frame_wh, board_tags, rig_tags, object_bbox, min_rig_tags=2):
    """Score one camera's still.

    `object_bbox` may be None -- `object_coverage` returns `bbox: None` whenever the
    saturated-blob detector finds nothing, which happens routinely here because the operator's
    hand and the rig tube sit over the object. The object is incidental to this gate; the rig
    tags are the measurement. Degrading to null beats raising (the hand-rolled predecessor
    crashed on the unpack mid-session).
    """
    w, h = int(frame_wh[0]), int(frame_wh[1])

    detail = {}
    for tag_id, tag in sorted(rig_tags.items()):
        cx, cy = tag['center']
        detail[int(tag_id)] = {
            'center_px': [round(float(cx), 1), round(float(cy), 1)],
            'edge_px': round(float(tag['edge_px']), 1),
            'frame_margin_px': round(float(tag['frame_margin_px']), 1),
        }

    margins = [d['frame_margin_px'] for d in detail.values()]
    min_margin = min(margins) if margins else None

    edges = [t['edge_px'] for t in board_tags.values()]
    px_per_mm = float(np.mean(edges)) / BOARD_TAG_EDGE_MM if edges else None

    headroom = None
    if object_bbox is not None and px_per_mm:
        headroom = float(object_bbox[1]) / px_per_mm

    return {
        'frame': [w, h],
        'board_tags': sorted(int(k) for k in board_tags),
        'rig_tags': sorted(int(k) for k in rig_tags),
        'n_rig_tags': len(rig_tags),
        'rig_tag_detail': detail,
        'min_frame_margin_px': min_margin,
        'tight_margin': bool(min_margin is not None and min_margin < TIGHT_MARGIN_PX),
        'object_bbox': None if object_bbox is None else [int(v) for v in object_bbox],
        'px_per_mm_at_board': None if px_per_mm is None else round(px_per_mm, 3),
        'modelled_headroom_mm': None if headroom is None else round(headroom, 1),
        'lever_arm_mm': LEVER_ARM_MM,
        'usable_for_joint_pnp': len(rig_tags) >= min_rig_tags,
    }


def verdict(per_camera, min_rig_tags=2, min_cameras=2):
    ok = [s for s, r in per_camera.items() if r['n_rig_tags'] >= min_rig_tags]
    tight = [s for s, r in per_camera.items() if r['tight_margin']]
    return {
        'n_cameras_ok': len(ok),
        'cameras_ok': sorted(ok),
        'cameras_tight_margin': sorted(tight),
        'min_rig_tags': min_rig_tags,
        'min_cameras': min_cameras,
        'passed': len(ok) >= min_cameras,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', required=True, help='Directory holding the saved stills.')
    ap.add_argument('--label', required=True, help='place_object_preview.py --label.')
    ap.add_argument('--serials', nargs='+', default=list(SERIALS))
    ap.add_argument('--min-rig-tags', type=int, default=2)
    ap.add_argument('--min-cameras', type=int, default=2)
    ap.add_argument('--obj-min-saturation', type=int, default=None,
                    help='Override the object-blob threshold. Only affects the advisory '
                         'headroom line -- the verdict is the decoded rig tags.')
    ap.add_argument('--output')
    args = ap.parse_args()

    per_camera = {}
    for serial in args.serials:
        path = os.path.join(args.dir, f'{args.label}_{serial}.png')
        bgr = cv2.imread(path)
        if bgr is None:
            raise SystemExit(f'missing still: {path}')
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        board, _ = detect_board_tags(gray, BOARD_TAG_IDS)
        rig, _ = detect_board_tags(gray, RIG_TAG_IDS)
        kw = {} if args.obj_min_saturation is None else \
            {'min_saturation': args.obj_min_saturation}
        cov = object_coverage(bgr, **kw)
        per_camera[serial] = score_camera((w, h), board, rig, cov.get('bbox'),
                                          min_rig_tags=args.min_rig_tags)

    v = verdict(per_camera, args.min_rig_tags, args.min_cameras)

    print(f'{"camera":<16}{"board":<20}{"rig tags":<14}{"min margin":<13}'
          f'{"headroom":<12}{"verdict"}')
    print('-' * 90)
    for serial, r in per_camera.items():
        margin = '--' if r['min_frame_margin_px'] is None else f'{r["min_frame_margin_px"]:.0f}px'
        if r['tight_margin']:
            margin += ' !'
        head = '--' if r['modelled_headroom_mm'] is None else f'{r["modelled_headroom_mm"]:.0f}mm'
        tag = 'OK (>=2 tags)' if r['usable_for_joint_pnp'] else 'INSUFFICIENT'
        print(f'{serial:<16}{str(r["board_tags"]):<20}{str(r["rig_tags"]):<14}'
              f'{margin:<13}{head:<12}{tag}')
    print('-' * 90)
    print(f'{v["n_cameras_ok"]}/{len(per_camera)} cameras decode >={args.min_rig_tags} rig tags '
          f'(triangulation needs >={args.min_cameras} cameras; joint PnP needs '
          f'>={args.min_rig_tags} tags per camera)')
    if v['cameras_tight_margin']:
        print(f'TIGHT frame margin (<{TIGHT_MARGIN_PX:.0f} px, no tolerance for tube tilt): '
              f'{", ".join(v["cameras_tight_margin"])}')
    print('headroom above is the MODELLED screen and is known conservative; the decoded '
          'rig tags are the measurement')
    print('PASS' if v['passed'] else 'FAIL')

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w') as fh:
            json.dump({'per_camera': per_camera, 'verdict': v}, fh, indent=2)
        print(f'wrote {args.output}')

    return 0 if v['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
