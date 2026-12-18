"""Falsification probe (2026-10-11) for the rig-pose defect diagnosis.

Hypothesis: the rig tags image at only ~27px across, every detector in this repo
uses a bare cv2.aruco.DetectorParameters() (cornerRefinementMethod =
CORNER_REFINE_NONE), and the recorded corners are consequently integer-valued.
A ~1px inward bias per side on a 27px square is ~8%, and single/multi-tag PnP
converts an under-measured square directly into an OVER-estimate of range --
pushing rig_center down each camera's viewing ray.

Prediction, if that is the mechanism: re-detecting the SAME stored frames with
CORNER_REFINE_SUBPIX must (a) yield non-integer corners, (b) raise the
triangulated black-square edge from 16.55mm toward the calipered 18.00mm, and
(c) shorten the PnP camera->rig range.

If re-detection moves none of these, the diagnosis is wrong.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg
from single_tag_pose import apply_generator_canonical_correction, build_object_points
from multi_tag_pnp import solve_joint_multi_tag_pnp
from rig_center_spread import load_session, world_transforms
from triangulate_rig_tags import projection_matrices, triangulate, undistort_to_normalized


def make_detector(refine):
    params = cv2.aruco.DetectorParameters()
    if refine:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)


def detect(image, detector, known_ids):
    corners, ids, _ = detector.detectMarkers(image)
    out = {}
    if ids is None:
        return out
    for marker_corners, marker_id in zip(corners, ids.flatten()):
        if int(marker_id) not in known_ids:
            continue
        pts = marker_corners.reshape(4, 2).astype(np.float64)
        out[int(marker_id)] = apply_generator_canonical_correction(pts)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--limit', type=int, default=150,
                        help='Number of frames to sample (evenly spaced).')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    meta, records = load_session(args.session)
    serials = [s for s in meta if len(s) == 12 and s.isdigit()]
    transforms = world_transforms(meta, serials[0], serials)
    cams = projection_matrices(meta, transforms, serials)
    tag_size = meta['tag_size_m']
    geom = meta['rig_geometry']
    tag_to_rig = rg.build_tag_to_rig_transforms(
        radius_m=geom['radius_m'], tilt_deg=geom['tilt_deg'])
    known_ids = set(rg.DEFAULT_TAG_IDS)

    detectors = {'none': make_detector(False), 'subpix': make_detector(True)}

    posed = [r for r in records if r['rig_pose'] is not None]
    step = max(1, len(posed) // args.limit)
    sample = posed[::step][:args.limit]

    results = {k: {'edges': [], 'ranges': [], 'frac_int': [], 'centre_dist': []}
               for k in detectors}

    for rec in sample:
        images = {}
        for serial in serials:
            path = os.path.join(args.session, rec['image_paths'][serial])
            img = cv2.imread(path)
            if img is not None:
                images[serial] = img

        for key, detector in detectors.items():
            per_cam = {serial: detect(img, detector, known_ids)
                       for serial, img in images.items()}

            for serial, tags in per_cam.items():
                for pts in tags.values():
                    results[key]['frac_int'].append(float(np.mean(pts == np.round(pts))))
                if len(tags) >= 2:
                    K = np.asarray(meta[serial]['color_intrinsics'], dtype=np.float64)
                    dist = np.asarray(meta[serial]['dist_coeffs'], dtype=np.float64)
                    solved = solve_joint_multi_tag_pnp(tags, tag_size, tag_to_rig, K, dist)
                    if solved is not None:
                        results[key]['ranges'].append(float(np.linalg.norm(solved[1])) * 1000.0)

            # Triangulate any tag seen by >=2 cameras.
            by_tag = {}
            for serial, tags in per_cam.items():
                for tag_id, pts in tags.items():
                    by_tag.setdefault(tag_id, []).append((serial, pts))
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
                    results[key]['edges'].append(
                        float(np.linalg.norm(cw[i] - cw[(i + 1) % 4])) * 1000.0)
            ids = sorted(centres)
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    results[key]['centre_dist'].append(
                        float(np.linalg.norm(centres[ids[i]] - centres[ids[j]])) * 1000.0)

    lines = []
    def emit(s=''):
        print(s)
        lines.append(s)

    emit(f"sampled {len(sample)} posed frames from {args.session}")
    emit(f"assumed tag size in the model: {tag_size * 1000:.2f} mm (calipered 18.0 mm)")
    emit()
    emit(f"{'refinement':<12} {'corners int':>12} {'tri edge mm':>14} "
         f"{'tri centre mm':>15} {'PnP range mm':>14}")
    for key in ('none', 'subpix'):
        r = results[key]
        emit(f"{key:<12} {np.mean(r['frac_int']) * 100:11.1f}% "
             f"{np.median(r['edges']):14.2f} {np.median(r['centre_dist']):15.2f} "
             f"{np.median(r['ranges']):14.1f}")
    emit()
    d_edge = np.median(results['subpix']['edges']) - np.median(results['none']['edges'])
    d_range = np.median(results['subpix']['ranges']) - np.median(results['none']['ranges'])
    emit(f"subpix - none:  edge {d_edge:+.2f} mm   PnP range {d_range:+.1f} mm")
    emit(f"edge vs calipered 18.00 mm:  none {np.median(results['none']['edges']) - 18.0:+.2f} mm, "
         f"subpix {np.median(results['subpix']['edges']) - 18.0:+.2f} mm")

    if args.output:
        with open(args.output, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"\nwrote {args.output}")


if __name__ == '__main__':
    main()
