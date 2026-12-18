"""One-off Stage 0 diagnostic: how much room is there ABOVE the object in each camera?

`check_aim.py` grades whether the object is big enough and whether the board decodes. It says
nothing about whether the *rig* will still be in frame when its tip is on the object -- and the
rig's tags sit ~142 mm above the contact point (the lever arm in CLAUDE.md), so a camera that
frames the object tightly against the top edge will lose the tags during every poke.

Measures, per camera, from the stills `check_aim.py` already wrote:
  * the object blob's bbox and its distance to each frame edge, in px;
  * a px-per-mm scale from the board tags (64.0 mm black-square edge, calipered);
  * the headroom above the object expressed in mm at board scale.

The mm figure is an estimate: vertical world displacement does not project at exactly the
in-plane board scale under a tilted view. It is here to separate "comfortable" from
"nowhere near enough", not to be a measurement. The authoritative check is to hold the rig in
poke position and see whether check_aim reports its tags.
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'scripts', 'rig_tracking'))
from check_aim import detect_board_tags, object_coverage  # noqa: E402

BOARD_TAG_EDGE_MM = 64.0          # calipered; PIPELINE Stage 2a
LEVER_ARM_MM = 142.363            # rig_center -> contact, CLAUDE.md (settled)
SERIALS = ('104122064031', '104122064169', '145522066514')


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else 'prescan'
    out = {}
    for serial in SERIALS:
        path = os.path.join(HERE, f'{label}_{serial}.png')
        bgr = cv2.imread(path)
        if bgr is None:
            raise SystemExit(f'missing still: {path}')
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        tags, _ = detect_board_tags(gray, (10, 11, 12, 13))
        cov = object_coverage(bgr)
        x, y, bw, bh = cov['bbox']
        edges = np.mean([t['edge_px'] for t in tags.values()])
        px_per_mm = edges / BOARD_TAG_EDGE_MM
        out[serial] = {
            'frame': [w, h],
            'bbox': [x, y, bw, bh],
            'margin_px': {'top': y, 'bottom': h - (y + bh),
                          'left': x, 'right': w - (x + bw)},
            'board_tag_edge_px_mean': round(float(edges), 1),
            'px_per_mm_at_board': round(float(px_per_mm), 3),
            'headroom_above_object_mm': round(y / px_per_mm, 1),
            'lever_arm_mm': LEVER_ARM_MM,
            'headroom_sufficient_for_tags': bool(y / px_per_mm >= LEVER_ARM_MM),
        }
    print(f'{"camera":<16}{"frame":<12}{"obj bbox":<20}{"top margin":<12}'
          f'{"px/mm":<8}{"headroom mm":<13}verdict')
    print('-' * 95)
    for serial, d in out.items():
        verdict = 'ok' if d['headroom_sufficient_for_tags'] else 'TIGHT'
        print(f'{serial:<16}{str(d["frame"]):<12}{str(d["bbox"]):<20}'
              f'{d["margin_px"]["top"]:<12}{d["px_per_mm_at_board"]:<8}'
              f'{d["headroom_above_object_mm"]:<13}{verdict}')
    print(f'\nrig tags sit ~{LEVER_ARM_MM:.0f} mm above the contact point, so a camera needs '
          f'at least that much\nroom above the object top to keep them in frame during a poke.')
    dest = os.path.join(HERE, f'aim_headroom_{label}.json')
    json.dump(out, open(dest, 'w'), indent=2)
    print(f'wrote {dest}')


if __name__ == '__main__':
    main()
