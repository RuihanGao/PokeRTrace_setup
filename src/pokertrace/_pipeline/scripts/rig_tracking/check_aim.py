"""Capture one settled still per camera and grade the aim against the Phase 3 acceptance
bar: every board tag detected in every camera, and the object large enough in frame.

Why this exists as a script rather than an eyeball check: "can all three cameras see the
board" is the precondition for Phases 7-8 (registration), and "is the object big enough in
every camera" is the precondition for Phases 11-13 (tracking) -- and both have failed
silently in this project before. C9 shipped with one camera's tracks sitting on the table
instead of the plush, and neither pre-contact drift nor reprojection error could detect it
because both are self-consistent for a track parked on a static surface. What *did* detect
it was colour saturation, which is what `object_coverage` measures here.

The two measurements are deliberately different in kind:
  - **board tags**: the real `cv2.aruco` detector, so this is exactly what the registration
    pipeline will or will not see -- not a proxy for it.
  - **object**: an HSV saturation/hue blob, which assumes a saturated object on a desaturated
    table. That assumption holds for the brown plush on pale wood and is stated in
    `--obj-*` flags so it can be retuned rather than silently believed.

**The saturation threshold is object- and lighting-specific, and getting it wrong is silent.**
Measured on the real UIUC scene 2026-10-05: at `S>110` the largest warm blob was the *wood
table*, not the plush, in two of three cameras (bboxes spanning half the image) -- and nothing
about the resulting number looked wrong. Raising the threshold fixed those two but not
`145522066514`, where a dark warm region of desk-and-cables kept winning.

**Border-touching blobs are rejected, which is what actually makes this robust.** The cameras
are deliberately aimed at an object sitting on a table, so the object is never clipped by the
frame edge; the things that kept being mistaken for it -- desk running out of frame, monitor
bezel, cable shadow -- always are. On the real scene the false blob on `145522066514` touched
the border every time, while the plush never did in any camera. Solidity was also measured and
deliberately *not* used: the plush's own star shape scores 0.39-0.51, overlapping the false
blobs' 0.45-0.51, so it separates nothing.

With border rejection in place the threshold can sit at a less aggressive 140 -- comfortably
above the wood table's measured 127-132 saturation, while keeping the whole toy rather than
only its most saturated core. All three cameras then agree on a 116-148 px object.
**Always check the overlay PNG that this writes before believing the numbers** -- the magenta
box has to be on the object.

The reported size is the blob's **bounding box in pixels**, not its area fraction. Area
fraction is extremely threshold-sensitive (the same camera reads 3.4% at S>110 and 1.5% at
S>160 for the identical object); the bbox of the high-saturation core is stable and directly
comparable across cameras.

Usage:
    python3 scripts/rig_tracking/check_aim.py --output-dir logs/20261005
    python3 scripts/rig_tracking/check_aim.py --output-dir logs/20261005 --label round2
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from view_utils import tile_grid

# `detect_board_tags` / `object_coverage` below are pure OpenCV and get reused OFFLINE by
# scripts that run under ~/.sam2_venv (scene_mesh/locate_object_center.py's projection test,
# capture_gates/stage0_rig_visibility.py). The venv has no pyrealsense2, so neither the live
# frame grab nor `multi_cam_rig_pose` (which imports it at module scope just to reach a
# three-element tuple) may be imported eagerly. Only live capture needs the camera binding.
try:
    from multi_cam_rig_pose import DEFAULT_SERIALS
except ImportError:                      # no pyrealsense2 -- offline reuse of the detectors
    DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')

DEFAULT_BOARD_TAG_IDS = (10, 11, 12, 13)
# Tuned on the real UIUC scene 2026-10-05 by a threshold sweep -- see the module docstring.
DEFAULT_OBJ_MIN_SATURATION = 140
# C9 parity: its plush covered "less than a fifth" of a 640x480 frame, i.e. ~128px across,
# and its two good cameras tracked fine at that scale. Require the shorter bbox side to
# clear 90px so a camera that is markedly further out than the others gets flagged.
DEFAULT_MIN_OBJECT_PX = 90
DEFAULT_MIN_TAG_EDGE_PX = 25.0


def detect_board_tags(gray, tag_ids, dictionary='DICT_APRILTAG_36h11'):
    """{tag_id: {'edge_px', 'center', 'frame_margin_px'}} for every requested tag found."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}, ([], None)
    h, w = gray.shape[:2]
    found = {}
    for tag_id, corner in zip(ids.ravel().tolist(), corners):
        if tag_id not in tag_ids:
            continue
        c = np.asarray(corner).reshape(4, 2)
        edge = float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))
        found[int(tag_id)] = {
            'edge_px': edge,
            'center': c.mean(axis=0).tolist(),
            'frame_margin_px': float(min(c[:, 0].min(), c[:, 1].min(),
                                         w - 1 - c[:, 0].max(), h - 1 - c[:, 1].max())),
        }
    return found, (ids.ravel().tolist(), corners)


def object_coverage(bgr, min_saturation=DEFAULT_OBJ_MIN_SATURATION, min_value=60, max_hue=30,
                    reject_border_blobs=True):
    """Largest saturated-warm-coloured interior blob: its bbox size, area fraction, centroid
    and median saturation. The median saturation is the number that matters most -- C9's
    unusable camera scored 22 against 148/160 for the good ones.

    Blobs touching the image border are skipped by default (see module docstring): the object
    under test sits on a table in the middle of frame, while the desk/monitor/cable regions
    that keep being mistaken for it always run off the edge.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    mask = ((sat > min_saturation) & (val > min_value) & (hue < max_hue)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    h, w = bgr.shape[:2]

    best_k, best_area = None, -1
    for k in range(1, n):
        x, y = int(stats[k, cv2.CC_STAT_LEFT]), int(stats[k, cv2.CC_STAT_TOP])
        bw, bh = int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT])
        if reject_border_blobs and (x <= 0 or y <= 0 or x + bw >= w or y + bh >= h):
            continue
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area > best_area:
            best_k, best_area = k, area

    if best_k is None:
        return {'area_px': 0, 'fraction': 0.0, 'bbox': None, 'centroid': None,
                'median_saturation': 0, 'min_side_px': 0}
    bw = int(stats[best_k, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_k, cv2.CC_STAT_HEIGHT])
    return {
        'area_px': best_area,
        'fraction': best_area / float(w * h),
        'bbox': [int(stats[best_k, cv2.CC_STAT_LEFT]), int(stats[best_k, cv2.CC_STAT_TOP]),
                 bw, bh],
        'min_side_px': min(bw, bh),
        'centroid': centroids[best_k].tolist(),
        'median_saturation': int(np.median(sat[labels == best_k])),
    }


def evaluate_camera(found_tags, coverage, tag_ids=DEFAULT_BOARD_TAG_IDS,
                    min_object_px=DEFAULT_MIN_OBJECT_PX,
                    min_tag_edge_px=DEFAULT_MIN_TAG_EDGE_PX):
    """Verdict + human-readable reasons for one camera. Pure logic, so it is unit-tested."""
    reasons = []
    missing = sorted(set(tag_ids) - set(found_tags))
    if missing:
        reasons.append(f'board tags {missing} not detected')
    small = sorted(t for t, d in found_tags.items() if d['edge_px'] < min_tag_edge_px)
    if small:
        reasons.append(f'tags {small} smaller than {min_tag_edge_px:.0f}px edge '
                       '(move closer or raise resolution)')
    clipped = sorted(t for t, d in found_tags.items() if d['frame_margin_px'] < 10.0)
    if clipped:
        reasons.append(f'tags {clipped} within 10px of the frame edge (re-centre)')
    if coverage['min_side_px'] < min_object_px:
        reasons.append(f'object bbox is only {coverage["min_side_px"]}px on its short side, '
                       f'want >={min_object_px}px (tilt down / move closer)')
    return {'ok': not reasons, 'reasons': reasons, 'missing_tags': missing}


def flag_saturation_outlier(coverages, ratio=0.5):
    """Cross-camera check: a camera whose object-blob saturation is far below its peers is
    very likely not looking at the object at all.

    This is the test that caught C9's unusable camera, where the tracked pixels sat on pale
    wood (median saturation 22 vs 148 and 160) -- and which neither drift nor reprojection
    error could catch, because both are self-consistent for a track parked on a static
    surface. Returns the serials that look wrong.
    """
    sats = {s: c['median_saturation'] for s, c in coverages.items()}
    if len(sats) < 2:
        return []
    best = max(sats.values())
    if best <= 0:
        return list(sats)
    return sorted(s for s, v in sats.items() if v < ratio * best)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Grade camera aim: board-tag detection + object frame coverage.')
    parser.add_argument('--serials', nargs='+', default=list(DEFAULT_SERIALS))
    parser.add_argument('--tag-ids', nargs='+', type=int, default=list(DEFAULT_BOARD_TAG_IDS))
    parser.add_argument('--width', default=640, type=int)
    parser.add_argument('--height', default=480, type=int)
    parser.add_argument('--fps', default=30, type=int)
    parser.add_argument('--warmup', default=40, type=int)
    parser.add_argument('--min-object-px', default=DEFAULT_MIN_OBJECT_PX, type=int,
                        help='Minimum short side of the object bbox, px.')
    parser.add_argument('--min-tag-edge-px', default=DEFAULT_MIN_TAG_EDGE_PX, type=float)
    parser.add_argument('--obj-min-saturation', default=DEFAULT_OBJ_MIN_SATURATION, type=int,
                        help='Object/table separation threshold. Object-specific -- verify '
                             'the magenta box lands on the object in the output PNG.')
    parser.add_argument('--obj-min-value', default=60, type=int)
    parser.add_argument('--obj-max-hue', default=30, type=int)
    parser.add_argument('--output-dir', required=True, type=str)
    parser.add_argument('--label', default='aim_check', type=str,
                        help='Filename stem, e.g. "round2", so successive rounds do not '
                             'overwrite each other.')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    tag_ids = tuple(args.tag_ids)

    panels, verdicts = [], {}
    for serial in args.serials:
        from capture_aim_reference import grab_settled_frame
        bgr = grab_settled_frame(serial, args.width, args.height, args.fps, args.warmup)
        found, (raw_ids, raw_corners) = detect_board_tags(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), tag_ids)
        coverage = object_coverage(bgr, args.obj_min_saturation, args.obj_min_value,
                                   args.obj_max_hue)
        verdict = evaluate_camera(found, coverage, tag_ids, args.min_object_px,
                                  args.min_tag_edge_px)
        verdicts[serial] = {'found_tags': found, 'coverage': coverage, 'verdict': verdict}
        # Keep the raw still so a threshold can be re-tuned offline without re-capturing.
        cv2.imwrite(os.path.join(args.output_dir, f'{args.label}_{serial}.png'), bgr)

        vis = bgr.copy()
        if raw_corners:
            cv2.aruco.drawDetectedMarkers(vis, raw_corners, np.array(raw_ids).reshape(-1, 1))
        if coverage['bbox']:
            x, y, bw, bh = coverage['bbox']
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 0, 255), 2)
        colour = (0, 220, 0) if verdict['ok'] else (0, 0, 255)
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
        bbox = coverage['bbox'] or [0, 0, 0, 0]
        cv2.putText(vis, f'{serial}  tags {sorted(found)}  obj {bbox[2]}x{bbox[3]}px  '
                         f'{"PASS" if verdict["ok"] else "FAIL"}',
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        panels.append(vis)

    out_png = os.path.join(args.output_dir, f'{args.label}.png')
    cv2.imwrite(out_png, tile_grid(panels))

    print(f'\n{"camera":<16}{"tags":<18}{"obj bbox":<14}{"med S":<8}verdict')
    print('-' * 74)
    all_ok = True
    for serial in args.serials:
        v = verdicts[serial]
        all_ok &= v['verdict']['ok']
        bbox = v['coverage']['bbox'] or [0, 0, 0, 0]
        print(f'{serial:<16}{str(sorted(v["found_tags"])):<18}'
              f'{f"{bbox[2]}x{bbox[3]}px":<14}'
              f'{v["coverage"]["median_saturation"]:<8}'
              f'{"PASS" if v["verdict"]["ok"] else "FAIL"}')
        for reason in v['verdict']['reasons']:
            print(f'{"":<16}  - {reason}')

    outliers = flag_saturation_outlier({s: v['coverage'] for s, v in verdicts.items()})
    print('-' * 74)
    if outliers:
        all_ok = False
        print(f'SATURATION OUTLIER: {outliers} -- object-blob saturation is far below the '
              'other cameras, so this blob is probably not the object. This is the C9 '
              'failure mode; check the overlay before proceeding.')
    print('ALL CAMERAS PASS' if all_ok else 'NOT READY -- adjust the cameras flagged above')
    print(f'Wrote {out_png} (+ per-camera raw stills)')
    print('Confirm the magenta box is on the object in that PNG -- the saturation threshold '
          'is object-specific and a wrong box still produces plausible numbers.')
    return 0 if all_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
