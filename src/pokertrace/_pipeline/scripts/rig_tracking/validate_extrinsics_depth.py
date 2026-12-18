"""Judge competing camera-pair extrinsics using the depth streams -- evidence neither
candidate was fitted to.

Why this exists: the project has an explicit, hard-won lesson that a low reprojection error
proves nothing when the thing being reprojected is the same data the model was fitted to.
Board-fitted extrinsics will always reproject the board well; rig-fitted extrinsics will
always reproject the rig well. Neither fact distinguishes them.

The D415s' depth is independent of both. The test: take camera A's depth map, back-project
it to 3D, transform into camera B through the candidate extrinsic, project into B, and ask
whether B's *own* depth sensor agrees about how far away that surface is. A wrong extrinsic
puts the points in the wrong place and the two depth sensors disagree.

What the numbers mean:
  - `median_abs_err_mm` -- robust central disagreement. Lower is better. Occlusion and
    depth noise put a floor under this; what matters is the *comparison* between two
    candidate extrinsics measured on identical frames, not the absolute value.
  - `inlier_frac` -- fraction of sampled points agreeing within `--inlier-mm`. Higher is
    better, and it degrades more sharply than the median when an extrinsic is wrong.

Correctness caveat kept in view: points visible to A are often genuinely occluded in B, and
those contribute large, legitimate errors. That is why the headline statistic is a median
and an inlier fraction rather than a mean -- and why both candidates must be scored on the
*same captured frames*, which this tool does in one pass.

Usage:
    python3 scripts/rig_tracking/validate_extrinsics_depth.py --frames 20 \
        --candidate rig=scripts/rig_tracking/data/fitted_extrinsics_uiuc_20261005.json \
        --candidate board=scripts/rig_tracking/data/fitted_extrinsics_board_uiuc_20261005.json
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             '..', 'camera_calibration'))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import calib_io

import rig_geometry as rg

DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')
DEFAULT_CALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 '..', 'camera_calibration', 'data')
DEFAULT_INLIER_MM = 10.0
DEPTH_MIN_M = 0.2
DEPTH_MAX_M = 1.5


def backproject(depth_m, K, stride=4):
    """Valid depth pixels -> Nx3 points in that camera's frame, subsampled by `stride`."""
    h, w = depth_m.shape
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    z = depth_m[::stride, ::stride]
    ok = (z > DEPTH_MIN_M) & (z < DEPTH_MAX_M)
    xs, ys, z = xs[ok].astype(np.float64), ys[ok].astype(np.float64), z[ok].astype(np.float64)
    x = (xs - K[0, 2]) * z / K[0, 0]
    y = (ys - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1)


def transform_points(points_a, R_a_b, t_a_b):
    """Points in camera A's frame -> camera B's frame.

    `fitted_extrinsics.json`'s `a->b` entry is T_a_b, which by this project's convention
    maps points **in B into A** (see rig_geometry.relative_camera_pose's docstring). So
    going A -> B needs its inverse. Getting this backwards is a silent sign error that
    still produces finite, plausible-looking numbers, which is why it has its own test.
    """
    R_b_a, t_b_a = rg.invert_pose(np.asarray(R_a_b, float), np.asarray(t_a_b, float))
    return points_a @ R_b_a.T + t_b_a


def depth_agreement(points_b, depth_b_m, K_b, inlier_mm=DEFAULT_INLIER_MM):
    """Compare each transformed point's depth against camera B's own measurement there."""
    h, w = depth_b_m.shape
    z = points_b[:, 2]
    in_front = z > DEPTH_MIN_M
    pts = points_b[in_front]
    if pts.size == 0:
        return {'n': 0, 'median_abs_err_mm': None, 'inlier_frac': 0.0}

    u = np.round(pts[:, 0] * K_b[0, 0] / pts[:, 2] + K_b[0, 2]).astype(int)
    v = np.round(pts[:, 1] * K_b[1, 1] / pts[:, 2] + K_b[1, 2]).astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not inside.any():
        return {'n': 0, 'median_abs_err_mm': None, 'inlier_frac': 0.0}

    u, v, z_pred = u[inside], v[inside], pts[inside, 2]
    z_meas = depth_b_m[v, u]
    valid = (z_meas > DEPTH_MIN_M) & (z_meas < DEPTH_MAX_M)
    if not valid.any():
        return {'n': 0, 'median_abs_err_mm': None, 'inlier_frac': 0.0}

    err_mm = np.abs(z_pred[valid] - z_meas[valid]) * 1000.0
    return {'n': int(valid.sum()),
            'median_abs_err_mm': float(np.median(err_mm)),
            'inlier_frac': float((err_mm < inlier_mm).mean())}


def score_candidate(frames, extrinsics, intrinsics, serials, stride=4,
                    inlier_mm=DEFAULT_INLIER_MM):
    """Score one extrinsics hypothesis over captured frames. `frames` is a list of
    `{serial: depth_m}`. Returns {pair_key: aggregated stats}."""
    per_pair = {}
    for a, b in itertools.permutations(serials, 2):
        key = f'{a}->{b}' if f'{a}->{b}' in extrinsics else None
        inverted = False
        if key is None:
            key = f'{b}->{a}'
            if key not in extrinsics:
                continue
            inverted = True
        R = np.asarray(extrinsics[key]['R'], float)
        t = np.asarray(extrinsics[key]['t'], float)
        if inverted:
            R, t = rg.invert_pose(R, t)

        meds, fracs, counts = [], [], 0
        for frame in frames:
            if frame.get(a) is None or frame.get(b) is None:
                continue
            pts_a = backproject(frame[a], intrinsics[a], stride)
            if pts_a.size == 0:
                continue
            stats = depth_agreement(transform_points(pts_a, R, t), frame[b],
                                    intrinsics[b], inlier_mm)
            if stats['n'] == 0:
                continue
            meds.append(stats['median_abs_err_mm'])
            fracs.append(stats['inlier_frac'])
            counts += stats['n']
        if meds:
            per_pair[f'{a}->{b}'] = {
                'median_abs_err_mm': float(np.median(meds)),
                'inlier_frac': float(np.median(fracs)),
                'n_points': counts,
            }
    return per_pair


def parse_args():
    parser = argparse.ArgumentParser(
        description='Score competing extrinsics against the depth streams.')
    parser.add_argument('--serials', nargs='+', default=list(DEFAULT_SERIALS))
    parser.add_argument('--calib-dir', default=DEFAULT_CALIB_DIR, type=str)
    parser.add_argument('--candidate', action='append', required=True,
                        help='name=path/to/fitted_extrinsics.json (repeatable).')
    parser.add_argument('--frames', default=20, type=int)
    parser.add_argument('--warmup', default=40, type=int)
    parser.add_argument('--stride', default=4, type=int)
    parser.add_argument('--inlier-mm', default=DEFAULT_INLIER_MM, type=float)
    parser.add_argument('--width', default=640, type=int)
    parser.add_argument('--height', default=480, type=int)
    parser.add_argument('--fps', default=30, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    import pyrealsense2 as rs
    from multi_cam_rig_pose import open_camera
    import cv2

    serials = list(args.serials)
    intrinsics = {}
    for serial in serials:
        cfg = json.load(open(os.path.join(args.calib_dir, f'calib_param_{serial}.json')))
        intrinsics[serial] = calib_io.get_camera_params(cfg, 'intrinsics')

    candidates = {}
    for spec in args.candidate:
        name, _, path = spec.partition('=')
        candidates[name] = json.load(open(path))

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    cams = []
    try:
        for serial in serials:
            print(f'Starting {serial} (with depth)...')
            cams.append(open_camera(serial, args.calib_dir, args.width, args.height,
                                    args.fps, aruco_dict, enable_depth=True))
    except Exception:
        for cam in cams:
            cam['pipeline'].stop()
        raise

    frames = []
    try:
        for _ in range(args.warmup):
            for cam in cams:
                cam['pipeline'].poll_for_frames()
        while len(frames) < args.frames:
            per_frame = {}
            for cam in cams:
                fs = cam['pipeline'].wait_for_frames(timeout_ms=5000)
                if cam['align'] is not None:
                    fs = cam['align'].process(fs)
                depth = fs.get_depth_frame()
                per_frame[cam['serial']] = (
                    np.asanyarray(depth.get_data()).astype(np.float64) * cam['depth_scale']
                    if depth else None)
            frames.append(per_frame)
    finally:
        for cam in cams:
            cam['pipeline'].stop()

    print(f'\nCaptured {len(frames)} depth frames from {len(serials)} cameras.')
    print(f'Scoring {len(candidates)} candidate(s) on the SAME frames.\n')

    scores = {name: score_candidate(frames, ext, intrinsics, serials,
                                    args.stride, args.inlier_mm)
              for name, ext in candidates.items()}

    pairs = sorted({p for s in scores.values() for p in s})
    names = list(scores)
    header = f'{"pair":<32}' + ''.join(
        f'{n + " med/inlier":<26}' for n in names)
    print(header)
    print('-' * len(header))
    for pair in pairs:
        row = f'{pair:<32}'
        for name in names:
            s = scores[name].get(pair)
            row += (f'{s["median_abs_err_mm"]:7.1f} mm /{100 * s["inlier_frac"]:5.1f}%     '
                    if s else f'{"--":<26}')
        print(row)
    print('-' * len(header))
    for name in names:
        vals = [s['median_abs_err_mm'] for s in scores[name].values()]
        fr = [s['inlier_frac'] for s in scores[name].values()]
        if vals:
            print(f'{name}: overall median {np.median(vals):.1f} mm, '
                  f'median inlier {100 * np.median(fr):.1f}%')
    print('\nLower median and higher inlier fraction is better. Depth was not used to fit '
          'either candidate, so this comparison is not circular.')


if __name__ == '__main__':
    main()
