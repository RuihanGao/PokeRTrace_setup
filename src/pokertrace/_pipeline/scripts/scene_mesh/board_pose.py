"""Fiducial board -> world-frame pose (plan Phase 3 / Track C5).

The printed board (tag36h11, IDs 10-13, see A1/A2 in the 2026-08-19 plan) has no
measured tag-to-tag layout -- only the per-tag black-square edge length
(`board_tag_size_mm = 64`) was caliper-measured. Rather than guess or newly measure
the 4-tag grid spacing, `T_world_board` here is defined as the fused world-frame
pose of a single designated reference tag (`--board-tag-id`, default 10) -- each
tag is independently a metric square of known size, so this needs no board-wide
geometry model at all. If the reference tag turns out to be poorly seen (fewer
cameras/angles than the others), rerun with a different `--board-tag-id`; fusing
across all 4 tags is future work gated on physically measuring their layout.

Reuses single_tag_pose.py's planar-PnP solver (same ambiguity-resolution precedent
as multi_cam_rig_pose.py) and extrinsics_fit.py's outlier-robust pose averaging
(same precedent as compute_extrinsics.py) rather than new pose-fitting code.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import extrinsics_fit as ef
import rig_fusion as rf
import rig_geometry as rg
from single_tag_pose import (MEASURED_TAG_SIZE_M, apply_generator_canonical_correction,
                              build_object_points, solve_planar_pnp)

DEFAULT_BOARD_TAG_ID = 10
# Caliper-measured 2026-08-19 (plan step A2) -- the printed board's black-square
# edge length, distinct from the rig tags' MEASURED_TAG_SIZE_M (0.018 m).
BOARD_TAG_SIZE_M = 0.064


def detect_board_tag(image, detector, tag_id, object_points, camera_matrix, dist_coeffs):
    """Detect one specific tag id in `image`, ignoring every other decoded marker
    (including the board's other 3 tags, or a rig tag if one happens to be in
    frame -- see C4's stray-tag-2 finding). Returns
    (R_cam_tag, t_cam_tag, reproj_err_px, ambiguous) or None if `tag_id` wasn't
    seen or its pose didn't solve."""
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return None

    for marker_corners, marker_id in zip(corners, ids.flatten()):
        if marker_id != tag_id:
            continue
        image_points = marker_corners.reshape(4, 2).astype(np.float32)
        image_points = apply_generator_canonical_correction(image_points)
        result = solve_planar_pnp(object_points, image_points, camera_matrix, dist_coeffs)
        if result is None:
            continue
        rvec, tvec, reproj_err_px, ambiguous = result
        R_cam_tag, _ = cv2.Rodrigues(rvec)
        return R_cam_tag, tvec.flatten(), float(reproj_err_px), bool(ambiguous)
    return None


def fuse_board_pose_estimates(estimates, robust=True):
    """estimates: list of (R_world_tag, t_world_tag, weight) -- one per
    camera+frame that saw the reference tag this session. Reuses
    extrinsics_fit.average_relative_poses(_robust) (compute_extrinsics.py's own
    averaging code) rather than new fitting logic. None if `estimates` is empty.
    """
    if not estimates:
        return None
    poses = [(R, t) for R, t, _ in estimates]
    weights = [w for _, _, w in estimates]
    if robust and len(poses) > 1:
        R_avg, t_avg, n_inliers, n_total = ef.average_relative_poses_robust(poses)
        if n_inliers < n_total:
            print(f"  (robust fit: rejected {n_total - n_inliers}/{n_total} outlier samples)")
        return R_avg, t_avg
    return ef.average_relative_poses(poses, weights=weights)


def compute_world_board_pose(session_dir, camera_meta, world_transforms, board_tag_id,
                              board_tag_size_m, aruco_dict, robust=True):
    """Detect `board_tag_id` in every frame's every camera image in `session_dir`
    (a rig_fusion_live.py --record session, e.g. C4's static registration capture),
    lift each sighting to world via `world_transforms`, and fuse into one
    T_world_board = (R, t). Returns None if the tag was never seen.
    """
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    object_points = build_object_points(board_tag_size_m)

    manifest_path = os.path.join(session_dir, 'manifest.jsonl')
    with open(manifest_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]

    estimates = []
    for row in rows:
        for serial, rel_path in row['image_paths'].items():
            image = cv2.imread(os.path.join(session_dir, rel_path))
            if image is None:
                continue
            calib = camera_meta[serial]
            camera_matrix = np.array(calib['color_intrinsics'])
            dist_coeffs = np.array(calib['dist_coeffs'])
            result = detect_board_tag(image, detector, board_tag_id, object_points,
                                       camera_matrix, dist_coeffs)
            if result is None:
                continue
            R_cam_tag, t_cam_tag, reproj_err_px, _ = result
            R_world_cam, t_world_cam = world_transforms[serial]
            R_world_tag, t_world_tag = rg.compose_poses(
                R_world_cam, t_world_cam, R_cam_tag, t_cam_tag)
            weight = 1.0 / (reproj_err_px ** 2 + 1e-6)
            estimates.append((R_world_tag, t_world_tag, weight))

    print(f"tag {board_tag_id}: {len(estimates)} sightings across "
          f"{len(rows)} frames x {len(camera_meta.keys() & {s for r in rows for s in r['image_paths']})} cameras")
    return fuse_board_pose_estimates(estimates, robust=robust)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Fuse a fiducial board tag\'s sightings across a recorded session '
                    'into one world-frame T_world_board (plan Phase 3 / C5).')
    parser.add_argument('--session', required=True, type=str,
                         help='Session dir written by rig_fusion_live.py --record '
                              '(must contain manifest.jsonl + camera_meta.json).')
    parser.add_argument('--board-tag-id', default=DEFAULT_BOARD_TAG_ID, type=int,
                         help='Which board tag anchors T_world_board (default: the '
                              'lowest of IDs 10-13).')
    parser.add_argument('--board-tag-size-m', default=BOARD_TAG_SIZE_M, type=float)
    parser.add_argument('--world-serial', default=None, type=str,
                         help='Camera whose frame is world (default: first serial '
                              'in camera_meta.json).')
    parser.add_argument('--dict', default='DICT_APRILTAG_36h11', type=str)
    parser.add_argument('--no-robust', action='store_true',
                         help='Use plain weighted averaging instead of MAD-based '
                              'outlier rejection.')
    parser.add_argument('--output', default=None, type=str,
                         help='Optional path to save T_world_board as JSON. Always '
                              'printed to stdout.')
    return parser.parse_args()


def main():
    args = parse_args()

    with open(os.path.join(args.session, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    serials = [k for k in camera_meta.keys()
               if k not in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]
    world_serial = args.world_serial or serials[0]

    edges = rf.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world_transforms = rf.build_world_transforms(edges, world_serial, serials)
    print(f"World frame = {world_serial}. Cameras: {serials}")

    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    fused = compute_world_board_pose(
        args.session, camera_meta, world_transforms, args.board_tag_id,
        args.board_tag_size_m, aruco_dict, robust=not args.no_robust)

    if fused is None:
        print(f"Tag {args.board_tag_id} was never seen in {args.session} -- no pose fused.")
        return

    R, t = fused
    print(f"T_world_board (anchor tag {args.board_tag_id}):\nR=\n{R}\nt={t}")

    if args.output:
        with open(args.output, 'w') as f:
            json.dump({'R': R.tolist(), 't': t.tolist(),
                       'anchor_tag_id': args.board_tag_id,
                       'world_serial': world_serial}, f, indent=2)
        print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
