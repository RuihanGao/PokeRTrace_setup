"""Fit camera-pair extrinsics from the fixed tabletop AprilTag board instead of the rig.

`multi_cam_rig_pose.py` + `compute_extrinsics.py` derive `fitted_extrinsics.json` from the
hand-waved 3-tag rig. That path has a known, documented weakness: it composes each camera's
pose through `rig_geometry.py`'s `radius`/`tilt`/azimuth constants, which are
eyeball-and-caliper guesses that were never CAD-measured or self-calibrated, and the
2026-08-28 investigation concluded they are the prime suspect behind camera
`145522066514`'s ~160 px reprojection ceiling (see
`_plans/2026-08-28_camera3_extrinsics_ambiguity_fix.md`, Finding 5).

The tabletop board has none of those problems. It is rigid, flat, glued down, its geometry
is a printed design rather than a guess, and all three cameras see all 16 of its corners
**simultaneously** -- so a pair's relative pose follows from two PnP solves against a shared
target, with no rig model in the chain at all.

Measured on the real UIUC rig, 2026-10-05 (two independent captures, identical physical
state): the board method repeats to **1.2-3.1 mm / 0.17-0.23 deg**, while the rig-based fit
disagrees with it by **13.6-34.6 mm / 2.1-2.6 deg** -- about 10x the board method's own
noise. A scale error in the board model would stretch translations but leave rotations
untouched, so that 2 deg rotation gap cannot be blamed on the board geometry; it is a
systematic bias in the rig path.

**The circularity caveat, stated up front.** Extrinsics fitted from the board must NOT then
be validated by "how well does the board reproject" -- that metric would be partly
self-fulfilling, which is exactly the trap recorded in the project's own notes about a
self-consistent wrong camera. Validate these against something the fit never saw: the rig,
or the depth streams.

Output is byte-compatible with `compute_extrinsics.py`'s, so everything downstream
(`rig_fusion.parse_fitted_extrinsics`, `rig_fusion_live.py --record`, `dataset_export.py`)
consumes it unchanged.

Usage (live, needs the cameras free -- stop multi_camera.launch first):
    python3 scripts/rig_tracking/board_extrinsics.py --frames 120 \
        --output scripts/rig_tracking/data/fitted_extrinsics_board_uiuc_20261005.json

Usage (offline, from stills already saved by check_aim.py):
    python3 scripts/rig_tracking/board_extrinsics.py \
        --stills logs/20261005 --labels phase5_glued phase5_glued_v2 --output /dev/stdout
"""
import argparse
import itertools
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             '..', 'camera_calibration'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             '..', 'scene_mesh'))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import calib_io

import grid_pose as gp
import rig_geometry as rg
from extrinsics_fit import average_relative_poses_robust

DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')
DEFAULT_CALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 '..', 'camera_calibration', 'data')
DEFAULT_MAX_REPROJ_PX = 3.0
MIN_TAGS_FOR_POSE = 2


def solve_board_pose(gray, detector, grid_corners_G, camera_matrix, dist_coeffs,
                     tag_ids=gp.BOARD_TAG_IDS, min_tags=MIN_TAGS_FOR_POSE):
    """One camera's pose relative to the board's grid frame G, from every visible tag's
    corners solved as a single PnP.

    Returns `(R_cam_G, t_cam_G, reproj_err_px, n_tags)` or None if too few tags are
    visible. `R`/`t` map grid-frame points into the camera frame -- the same direction as
    `solvePnP` and as the `R_cam_rig`/`t_cam_rig` convention used elsewhere in this module.

    Solving all tags jointly (rather than per-tag then averaging) is deliberate: the 16
    corners of a 2x2 board are not collinear, so unlike a single planar tag this has no
    2-solution IPPE ambiguity to resolve.
    """
    found = gp.detect_all_board_tags(gray, detector, tuple(tag_ids), None,
                                     camera_matrix, dist_coeffs)
    found = {t: c for t, c in found.items() if t in grid_corners_G}
    if len(found) < min_tags:
        return None

    obj = np.concatenate([np.asarray(grid_corners_G[t], np.float64)
                          for t in sorted(found)])
    img = np.concatenate([np.asarray(found[t], np.float64) for t in sorted(found)])
    ok, rvec, tvec = cv2.solvePnP(obj, img, camera_matrix, dist_coeffs,
                                  flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, camera_matrix, dist_coeffs, rvec, tvec)
    proj, _ = cv2.projectPoints(rvec=rvec, tvec=tvec, objectPoints=obj,
                                cameraMatrix=camera_matrix, distCoeffs=dist_coeffs)
    err = float(np.sqrt(((proj.reshape(-1, 2) - img) ** 2).sum(axis=1).mean()))
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.ravel(), err, len(found)


def relative_pose_from_board(pose_a, pose_b):
    """T_a_b (maps points in camera b's frame into camera a's) from two camera->board poses.

    Same composition `rig_geometry.relative_camera_pose` performs for the rig, with the
    board's grid frame playing the rig centre's role: the shared reference cancels out.
    """
    R_a_G, t_a_G = pose_a
    R_b_G, t_b_G = pose_b
    R_G_b, t_G_b = rg.invert_pose(R_b_G, t_b_G)
    return rg.compose_poses(R_a_G, t_a_G, R_G_b, t_G_b)


def collect_pair_samples(frame_poses, serials, max_reproj_px=DEFAULT_MAX_REPROJ_PX):
    """{(a, b): [(R, t), ...]} over frames where BOTH cameras solved the board cleanly.

    `frame_poses` is a list of `{serial: (R, t, reproj_err, n_tags) or None}`, one per frame.
    A camera whose board PnP reprojects worse than `max_reproj_px` is dropped for that frame
    rather than contributing a bad sample.
    """
    samples = {pair: [] for pair in itertools.combinations(serials, 2)}
    for per_frame in frame_poses:
        usable = {}
        for serial, entry in per_frame.items():
            if entry is None:
                continue
            R, t, err, _ = entry
            if err <= max_reproj_px:
                usable[serial] = (R, t)
        for a, b in samples:
            if a in usable and b in usable:
                samples[(a, b)].append(relative_pose_from_board(usable[a], usable[b]))
    return samples


def fit_pairs(samples, robust=True):
    """Robust-averaged extrinsic per pair, plus how many samples survived trimming."""
    results = {}
    for (a, b), entries in samples.items():
        if not entries:
            continue
        if robust:
            R, t, kept, total = average_relative_poses_robust(entries)
        else:
            from extrinsics_fit import average_relative_poses
            R, t = average_relative_poses(entries)
            kept = total = len(entries)
        results[f'{a}->{b}'] = {'R': R.tolist(), 't': t.tolist(),
                                'n_samples': kept, 'n_total': total}
    return results


def _load_calibrations(serials, calib_dir):
    out = {}
    for serial in serials:
        cfg = json.load(open(os.path.join(calib_dir, f'calib_param_{serial}.json')))
        K = calib_io.get_camera_params(cfg, 'intrinsics')
        dist = calib_io.get_camera_params(cfg, 'distortion').reshape(1, -1)
        out[serial] = (K, dist)
    return out


def _capture_live(serials, calib, detector, grid, args):
    import pyrealsense2 as rs
    from multi_cam_rig_pose import open_camera

    aruco_dict = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, 'DICT_APRILTAG_36h11'))
    cams = []
    try:
        for serial in serials:
            print(f'Starting {serial}...')
            cams.append(open_camera(serial, args.calib_dir, args.width, args.height,
                                    args.fps, aruco_dict))
    except Exception:
        for cam in cams:
            cam['pipeline'].stop()
        raise

    frame_poses = []
    try:
        # Discard the exposure ramp before using anything (CLAUDE.md known issue #9).
        for _ in range(args.warmup):
            for cam in cams:
                cam['pipeline'].poll_for_frames()
            time.sleep(0.01)

        while len(frame_poses) < args.frames:
            per_frame = {}
            for cam in cams:
                frames = cam['pipeline'].wait_for_frames(timeout_ms=5000)
                color = frames.get_color_frame()
                if not color:
                    per_frame[cam['serial']] = None
                    continue
                bgr = np.asanyarray(color.get_data())
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                K, dist = calib[cam['serial']]
                per_frame[cam['serial']] = solve_board_pose(gray, detector, grid, K, dist)
            frame_poses.append(per_frame)
            if len(frame_poses) % 20 == 0:
                print(f'  {len(frame_poses)}/{args.frames} frames')
    finally:
        for cam in cams:
            cam['pipeline'].stop()
    return frame_poses


def _capture_stills(serials, calib, detector, grid, args):
    frame_poses = []
    for label in args.labels:
        per_frame = {}
        for serial in serials:
            path = os.path.join(args.stills, f'{label}_{serial}.png')
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(path)
            K, dist = calib[serial]
            per_frame[serial] = solve_board_pose(gray, detector, grid, K, dist)
        frame_poses.append(per_frame)
    return frame_poses


def parse_args():
    parser = argparse.ArgumentParser(
        description='Fit camera-pair extrinsics from the fixed tabletop AprilTag board.')
    parser.add_argument('--serials', nargs='+', default=list(DEFAULT_SERIALS))
    parser.add_argument('--calib-dir', default=DEFAULT_CALIB_DIR, type=str)
    parser.add_argument('--frames', default=120, type=int,
                        help='Live mode: number of frames to collect.')
    parser.add_argument('--warmup', default=40, type=int,
                        help='Live mode: frames discarded before collecting, so the '
                             'exposure ramp never contributes a sample.')
    parser.add_argument('--width', default=640, type=int)
    parser.add_argument('--height', default=480, type=int)
    parser.add_argument('--fps', default=30, type=int)
    parser.add_argument('--stills', default=None, type=str,
                        help='Offline mode: directory of <label>_<serial>.png stills.')
    parser.add_argument('--labels', nargs='+', default=None,
                        help='Offline mode: still labels to use as frames.')
    parser.add_argument('--max-reproj-px', default=DEFAULT_MAX_REPROJ_PX, type=float)
    parser.add_argument('--no-robust', action='store_true')
    parser.add_argument('--output', required=True, type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    serials = list(args.serials)
    calib = _load_calibrations(serials, args.calib_dir)
    grid = gp.build_measured_grid_geometry()
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters())

    if args.stills:
        if not args.labels:
            raise SystemExit('--stills requires --labels')
        frame_poses = _capture_stills(serials, calib, detector, grid, args)
    else:
        frame_poses = _capture_live(serials, calib, detector, grid, args)

    errs = {s: [fp[s][2] for fp in frame_poses if fp.get(s)] for s in serials}
    print('\nPer-camera board-PnP reprojection (px):')
    for serial in serials:
        e = errs[serial]
        if e:
            print(f'  {serial}: n={len(e):4d}  median {np.median(e):.2f}  max {max(e):.2f}')
        else:
            print(f'  {serial}: NO board pose solved in any frame')

    samples = collect_pair_samples(frame_poses, serials, args.max_reproj_px)
    results = fit_pairs(samples, robust=not args.no_robust)
    if not results:
        raise SystemExit('No pair had a usable sample -- is the board visible to >=2 cameras?')

    print('\nFitted pairs:')
    for key, val in results.items():
        t = np.asarray(val['t'])
        print(f'  {key}: {val["n_samples"]}/{val["n_total"]} samples, '
              f'|t| = {np.linalg.norm(t):.4f} m')

    payload = {k: {'R': v['R'], 't': v['t']} for k, v in results.items()}
    with open(args.output, 'w') as fh:
        json.dump(payload, fh, indent=2)
    print(f'\nSaved {args.output}')
    print('NOTE: do not validate these by board reprojection -- that is circular. '
          'Validate against the rig or the depth streams.')


if __name__ == '__main__':
    main()
