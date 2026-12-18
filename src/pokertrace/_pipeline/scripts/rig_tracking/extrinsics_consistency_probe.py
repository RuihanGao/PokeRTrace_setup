"""Diagnostic (2026-10-11): are the session extrinsics self-consistent, and
does their accuracy depend on WHERE in the scene you look?

Camera 104122064031 *is* the world frame, so its own single-camera PnP produces
world points with no extrinsics involved at all. Projecting those points into
the other two cameras therefore tests the extrinsics directly, with nothing
else in the loop.

Run against two targets at different places in the scene:
  * the tabletop board (tags 10-13) -- low, peripheral in the image
  * the rig tags (0,1,2)            -- held up, central in the image

If the error is large on one and small on the other, the extrinsics are not
uniformly wrong; the defect is local (a bad camera, or a distortion model that
fails off-centre) and must be localized before anything is "corrected".
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg
from single_tag_pose import apply_generator_canonical_correction, build_object_points
from multi_tag_pnp import solve_joint_multi_tag_pnp, build_rig_frame_object_points
from rig_center_spread import load_session, world_transforms

BOARD_IDS = (10, 11, 12, 13)
BOARD_TAG_SIZE_M = 0.064


def detect(image, detector, keep_ids):
    corners, ids, _ = detector.detectMarkers(image)
    out = {}
    if ids is None:
        return out
    for marker_corners, marker_id in zip(corners, ids.flatten()):
        if int(marker_id) in keep_ids:
            out[int(marker_id)] = apply_generator_canonical_correction(
                marker_corners.reshape(4, 2).astype(np.float64))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--limit', type=int, default=80)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    meta, records = load_session(args.session)
    serials = [s for s in meta if len(s) == 12 and s.isdigit()]
    world = serials[0]
    tf = world_transforms(meta, world, serials)
    tag_size = meta['tag_size_m']
    geom = meta['rig_geometry']
    tag_to_rig = rg.build_tag_to_rig_transforms(
        radius_m=geom['radius_m'], tilt_deg=geom['tilt_deg'])
    rig_obj = build_rig_frame_object_points(rg.DEFAULT_TAG_IDS, tag_size, tag_to_rig)

    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters())
    K = {s: np.asarray(meta[s]['color_intrinsics'], dtype=np.float64) for s in serials}
    D = {s: np.asarray(meta[s]['dist_coeffs'], dtype=np.float64) for s in serials}
    board_obj = build_object_points(BOARD_TAG_SIZE_M).astype(np.float64)

    step = max(1, len(records) // args.limit)
    sample = records[::step][:args.limit]

    errs = {'board': {s: [] for s in serials[1:]}, 'rig': {s: [] for s in serials[1:]}}
    radii = {'board': [], 'rig': []}

    for rec in sample:
        dets = {}
        for s in serials:
            img = cv2.imread(os.path.join(args.session, rec['image_paths'][s]))
            if img is not None:
                dets[s] = detect(img, detector, set(BOARD_IDS) | set(rg.DEFAULT_TAG_IDS))
        if world not in dets:
            continue

        # --- world points from camera 1's own PnP (no extrinsics used) ---
        world_pts = {'board': {}, 'rig': {}}
        for tid, pts in dets[world].items():
            if tid in BOARD_IDS:
                ok, rv, tv = cv2.solvePnP(board_obj, pts, K[world], D[world],
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    R, _ = cv2.Rodrigues(rv)
                    world_pts['board'][tid] = (R @ board_obj.T).T + tv.flatten()
        rig_tags = {t: p for t, p in dets[world].items() if t in rg.DEFAULT_TAG_IDS}
        if len(rig_tags) >= 2:
            solved = solve_joint_multi_tag_pnp(rig_tags, tag_size, tag_to_rig,
                                               K[world], D[world])
            if solved is not None:
                R_cr, t_cr, _e = solved
                for tid in rig_tags:
                    world_pts['rig'][tid] = (R_cr @ rig_obj[tid].T).T + t_cr

        for target in ('board', 'rig'):
            for tid, wp in world_pts[target].items():
                cx, cy = K[world][0, 2], K[world][1, 2]
                px = dets[world][tid].mean(axis=0)
                radii[target].append(float(np.hypot(px[0] - cx, px[1] - cy)))

        # --- project into the other cameras ---
        for s in serials[1:]:
            if s not in dets:
                continue
            R_w_c, t_w_c = tf[s]
            R_c_w = R_w_c.T
            t_c_w = -R_c_w @ t_w_c
            rvec, _ = cv2.Rodrigues(R_c_w)
            for target in ('board', 'rig'):
                for tid, wp in world_pts[target].items():
                    if tid not in dets[s]:
                        continue
                    proj, _ = cv2.projectPoints(wp, rvec, t_c_w, K[s], D[s])
                    e = np.linalg.norm(proj.reshape(-1, 2) - dets[s][tid], axis=1)
                    errs[target][s].extend(e.tolist())

    lines = []
    def emit(s=''):
        print(s)
        lines.append(s)

    emit(f"sampled {len(sample)} frames from {args.session}")
    emit(f"world frame (PnP source, extrinsics-free): {world}")
    emit()
    emit("Reprojection error of camera-1-PnP world points, via the fitted extrinsics:")
    emit(f"  {'target':<8}{'camera':<16}{'n':>7}{'median px':>12}{'p90 px':>10}")
    for target in ('board', 'rig'):
        for s in serials[1:]:
            e = np.asarray(errs[target][s])
            if e.size == 0:
                emit(f"  {target:<8}{s:<16}{0:>7}   (never co-observed)")
                continue
            emit(f"  {target:<8}{s:<16}{e.size:>7}{np.median(e):12.2f}{np.percentile(e, 90):10.2f}")
    emit()
    for target in ('board', 'rig'):
        r = np.asarray(radii[target])
        if r.size:
            emit(f"  {target} tags sit {np.median(r):.0f} px from camera-1's principal point "
                 f"(p90 {np.percentile(r, 90):.0f})")

    if args.output:
        with open(args.output, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"\nwrote {args.output}")


if __name__ == '__main__':
    main()
