"""Did a camera move? Compare board-tag pixel positions between two `check_aim.py` runs.

Every artifact from the extrinsics fit onward assumes the cameras have not moved since
calibration, and the failure mode of a nudged camera is a plausible-but-wrong number
somewhere far downstream -- never an error message. This gives a direct, cheap answer, using
the board tags as fiducials: the board is fixed to the table, so if a tag's pixel position
changed, the camera moved (or the board did).

Deliberately uses **tag corner positions, not raw image difference**: a lighting change, a
shadow, or something moved on the desk changes the pixels everywhere while the geometry is
untouched. Tag corners move if and only if the camera-to-board geometry actually changed.

Run `check_aim.py` with a `--label` to lay down a reference, then again later, and compare:

    python3 scripts/rig_tracking/check_aim.py --output-dir logs/20261005 --label before
    # ... do something physical ...
    python3 scripts/rig_tracking/check_aim.py --output-dir logs/20261005 --label after
    python3 scripts/rig_tracking/compare_aim.py --dir logs/20261005 --reference before --current after

Interpreting the number: detection noise on a static rig is well under a pixel, so a
sub-pixel median shift means nothing moved. A few pixels is a real nudge and means re-running
the extrinsics fit; tens of pixels means a pole was knocked.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from check_aim import DEFAULT_BOARD_TAG_IDS, detect_board_tags
from multi_cam_rig_pose import DEFAULT_SERIALS

DEFAULT_MAX_SHIFT_PX = 2.0


def tag_center_shifts(reference_tags, current_tags):
    """{tag_id: shift_px} for every tag seen in BOTH runs, plus the ids seen in only one.

    Tags present in only one run are reported separately rather than silently skipped --
    a tag that stopped being detected is itself evidence something changed.
    """
    shared = sorted(set(reference_tags) & set(current_tags))
    shifts = {}
    for tag_id in shared:
        a = np.asarray(reference_tags[tag_id]['center'], dtype=float)
        b = np.asarray(current_tags[tag_id]['center'], dtype=float)
        shifts[tag_id] = float(np.linalg.norm(b - a))
    return {
        'shifts_px': shifts,
        'only_in_reference': sorted(set(reference_tags) - set(current_tags)),
        'only_in_current': sorted(set(current_tags) - set(reference_tags)),
    }


def summarize_shift(comparison, max_shift_px=DEFAULT_MAX_SHIFT_PX):
    """Verdict for one camera: moved or not, with the numbers behind it."""
    shifts = comparison['shifts_px']
    reasons = []
    if comparison['only_in_reference']:
        reasons.append(f'tags {comparison["only_in_reference"]} were detected before but '
                       'not now')
    if comparison['only_in_current']:
        reasons.append(f'tags {comparison["only_in_current"]} are detected now but were '
                       'not before')
    if not shifts:
        reasons.append('no tag seen in both runs -- cannot compare')
        return {'moved': True, 'median_px': None, 'max_px': None, 'reasons': reasons}

    values = np.array(list(shifts.values()), dtype=float)
    median_px, max_px = float(np.median(values)), float(values.max())
    if max_px > max_shift_px:
        worst = max(shifts, key=shifts.get)
        reasons.append(f'tag {worst} moved {max_px:.2f}px (limit {max_shift_px:.1f}px)')
    return {'moved': bool(reasons), 'median_px': median_px, 'max_px': max_px,
            'reasons': reasons}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compare board-tag pixel positions between two check_aim.py runs.')
    parser.add_argument('--dir', required=True, type=str,
                        help='Directory holding both runs\' per-camera stills.')
    parser.add_argument('--reference', required=True, type=str, help='Reference --label.')
    parser.add_argument('--current', required=True, type=str, help='Current --label.')
    parser.add_argument('--serials', nargs='+', default=list(DEFAULT_SERIALS))
    parser.add_argument('--tag-ids', nargs='+', type=int, default=list(DEFAULT_BOARD_TAG_IDS))
    parser.add_argument('--max-shift-px', default=DEFAULT_MAX_SHIFT_PX, type=float)
    return parser.parse_args()


def _tags_from_still(path, tag_ids):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    found, _ = detect_board_tags(img, tuple(tag_ids))
    return found


def main():
    args = parse_args()
    print(f'\n{"camera":<16}{"median":<11}{"max":<11}verdict')
    print('-' * 62)
    any_moved = False
    for serial in args.serials:
        ref = _tags_from_still(os.path.join(args.dir, f'{args.reference}_{serial}.png'),
                               args.tag_ids)
        cur = _tags_from_still(os.path.join(args.dir, f'{args.current}_{serial}.png'),
                               args.tag_ids)
        summary = summarize_shift(tag_center_shifts(ref, cur), args.max_shift_px)
        any_moved |= summary['moved']
        med = '--' if summary['median_px'] is None else f'{summary["median_px"]:.2f}px'
        mx = '--' if summary['max_px'] is None else f'{summary["max_px"]:.2f}px'
        print(f'{serial:<16}{med:<11}{mx:<11}'
              f'{"MOVED" if summary["moved"] else "unchanged"}')
        for reason in summary['reasons']:
            print(f'{"":<16}  - {reason}')
    print('-' * 62)
    print('A CAMERA MOVED -- re-fit extrinsics before capturing anything else'
          if any_moved else 'No camera moved.')
    return 1 if any_moved else 0


if __name__ == '__main__':
    raise SystemExit(main())
