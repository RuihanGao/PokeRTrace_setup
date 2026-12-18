"""Decisive scale check (2026-10-11): triangulate the TABLETOP BOARD through the
session's own extrinsics and see whether it comes back at its known printed size.

The rig's tags triangulate to a 16.6mm black square against a calipered 18.0mm
(-8%), and subpixel corner refinement does not explain it. Either triangulation
through these extrinsics is scale-short, or the rig tags are not 18mm. The
tabletop board settles it: tags 10-13, printed black square BOARD_TAG_SIZE_M =
64mm, centre-to-centre pitch 84mm horizontal / 124mm vertical. It is a large,
independently-specified object lying in the same scene.

A pure camera-baseline scale error scales the whole triangulated reconstruction
uniformly about the reference camera, so it must shrink the 64mm board by the
same ~8% it shrinks the rig tags. If instead the board triangulates at its true
64mm, the extrinsics are sound and the defect is specific to the rig tags.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 '..', 'scene_mesh'))

from single_tag_pose import apply_generator_canonical_correction
from rig_center_spread import load_session, world_transforms
from triangulate_rig_tags import projection_matrices, triangulate, undistort_to_normalized

BOARD_TAG_IDS = (10, 11, 12, 13)
BOARD_TAG_SIZE_MM = 64.0
PITCH_H_MM = 84.0   # 10-11 and 12-13
PITCH_V_MM = 124.0  # 10-12 and 11-13


def make_detector():
    return cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--limit', type=int, default=60)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    meta, records = load_session(args.session)
    serials = [s for s in meta if len(s) == 12 and s.isdigit()]
    transforms = world_transforms(meta, serials[0], serials)
    cams = projection_matrices(meta, transforms, serials)
    detector = make_detector()

    step = max(1, len(records) // args.limit)
    sample = records[::step][:args.limit]

    edges = []
    pitch_h, pitch_v = [], []
    seen_counts = []

    for rec in sample:
        by_tag = {}
        for serial in serials:
            path = os.path.join(args.session, rec['image_paths'][serial])
            img = cv2.imread(path)
            if img is None:
                continue
            corners, ids, _ = detector.detectMarkers(img)
            if ids is None:
                continue
            for marker_corners, marker_id in zip(corners, ids.flatten()):
                if int(marker_id) not in BOARD_TAG_IDS:
                    continue
                pts = apply_generator_canonical_correction(
                    marker_corners.reshape(4, 2).astype(np.float64))
                by_tag.setdefault(int(marker_id), []).append((serial, pts))

        centres = {}
        for tag_id, obs in by_tag.items():
            if len(obs) < 2:
                continue
            cw = []
            for ci in range(4):
                views = []
                for serial, pts in obs:
                    P, K, dist = cams[serial]
                    views.append((P, undistort_to_normalized(pts[ci], K, dist)[0]))
                cw.append(triangulate(views))
            cw = np.asarray(cw)
            centres[tag_id] = cw.mean(axis=0)
            for i in range(4):
                edges.append(float(np.linalg.norm(cw[i] - cw[(i + 1) % 4])) * 1000.0)
        seen_counts.append(len(centres))

        for a, b in ((10, 11), (12, 13)):
            if a in centres and b in centres:
                pitch_h.append(float(np.linalg.norm(centres[a] - centres[b])) * 1000.0)
        for a, b in ((10, 12), (11, 13)):
            if a in centres and b in centres:
                pitch_v.append(float(np.linalg.norm(centres[a] - centres[b])) * 1000.0)

    lines = []
    def emit(s=''):
        print(s)
        lines.append(s)

    emit(f"sampled {len(sample)} frames from {args.session}")
    emit(f"board tags triangulated per frame: median {np.median(seen_counts):.1f} of 4")
    emit()

    def report(label, values, truth):
        v = np.asarray(values, dtype=float)
        if v.size == 0:
            emit(f"  {label:<28} (never triangulated)")
            return None
        med = float(np.median(v))
        emit(f"  {label:<28} n={v.size:5d}  median {med:8.2f} mm   "
             f"printed {truth:7.2f} mm   ratio {med / truth:6.4f}")
        return med / truth

    emit("Triangulated TABLETOP BOARD through the session extrinsics:")
    r1 = report("black-square edge", edges, BOARD_TAG_SIZE_MM)
    r2 = report("pitch 10-11 / 12-13", pitch_h, PITCH_H_MM)
    r3 = report("pitch 10-12 / 11-13", pitch_v, PITCH_V_MM)
    emit()
    ratios = [r for r in (r1, r2, r3) if r is not None]
    if ratios:
        emit(f"mean scale ratio vs printed board: {np.mean(ratios):.4f}")
        emit(f"(the rig tags triangulate at 16.55/18.00 = 0.9194)")

    if args.output:
        with open(args.output, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"\nwrote {args.output}")


if __name__ == '__main__':
    main()
