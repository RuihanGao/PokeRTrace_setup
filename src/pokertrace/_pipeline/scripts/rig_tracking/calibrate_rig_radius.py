"""Calibrate the rig's tag-ring radius against the marker board, self-consistently.

The question
------------
`board_scale_check.py` shows the reconstructed world is 4-5 % short: triangulating
the 84/124 mm board through rig-derived extrinsic baselines returns k = 0.947-0.959.
The baselines' scale is set entirely by the assumed rig model, so the rig model is
4-5 % smaller than the physical rig. The tag edge is NOT the culprit -- 18.0 mm,
calipered twice. That leaves the ring geometry.

Why handoff section 4.4's radius sweep reached the opposite conclusion
----------------------------------------------------------------------
It swept the assumed radius while holding the SHIPPED EXTRINSICS FIXED. But the
extrinsics are themselves derived from the rig model, so that is a half-change:
enlarging the model pushes rig_center further from each camera without the
baselines growing to match, which drags the tip down and makes the fit look
worse. Hence "the correction runs the wrong way". A self-consistent sweep must
re-derive the extrinsics at every radius -- which only became possible with
`offline_extrinsic_samples.py` replaying the recorded corners.

The loop, per candidate radius r
--------------------------------
  1. re-solve every camera's rig pose with model(tag 18 mm, radius r, tilt 45 deg)
  2. re-derive pairwise extrinsics from those poses, robustly averaged
  3. triangulate the board's tag centres through those baselines
  4. k(r) = measured board size / its physically measured size

The physical radius is the r where k = 1. The board is an independent ruler: its
84/124 mm pitch was calipered after printing and is corroborated by the Polycam
scan's own measurements once the scan's similarity scale is applied.
"""
import argparse
import itertools
import json
import os

import cv2
import numpy as np

import extrinsics_fit as ef
import rig_geometry as rg
from board_scale_check import (NOMINAL_CENTRE_DIST_M, collect, projection_matrices,
                               triangulate)
from offline_extrinsic_samples import load_intrinsics, samples_from_row


def samples_for_model(sessions, serials, matrices, dists, tag_size, tag_to_rig, stride):
    by_pair = {}
    for session in sessions:
        with open(os.path.join(session, 'manifest.jsonl')) as fh:
            for i, line in enumerate(fh):
                if i % stride:
                    continue
                line = line.strip()
                if not line:
                    continue
                for s in samples_from_row(json.loads(line), serials, tag_size,
                                          matrices, dists, tag_to_rig=tag_to_rig):
                    by_pair.setdefault((s['cam_a'], s['cam_b']), []).append(
                        (np.array(s['pose_a_b']['R']), np.array(s['pose_a_b']['t'])))
    return by_pair


def fit_extrinsics(by_pair):
    out = {}
    for (a, b), poses in by_pair.items():
        R, t, _n, _tot = ef.average_relative_poses_robust(poses)
        out[f'{a}->{b}'] = {'R': np.asarray(R).tolist(), 't': np.asarray(t).tolist()}
    return out


def board_scale(frames, meta, serials, world_serial, extrinsics):
    meta = dict(meta)
    meta['fitted_extrinsics'] = extrinsics
    proj = projection_matrices(meta, serials, world_serial)
    dists = {pair: [] for pair in NOMINAL_CENTRE_DIST_M}
    for idx in sorted(frames):
        centres = {}
        for tag_id, by_cam in frames[idx].items():
            if len(by_cam) < 2:
                continue
            c3d = np.array([triangulate({s: tuple(c[j]) for s, c in by_cam.items()}, proj)
                            for j in range(4)])
            centres[tag_id] = c3d.mean(axis=0)
        for a, b in itertools.combinations(sorted(centres), 2):
            pair = (a, b) if (a, b) in dists else (b, a)
            if pair in dists:
                dists[pair].append(float(np.linalg.norm(centres[a] - centres[b])))
    ks = [np.median(v) / NOMINAL_CENTRE_DIST_M[p]
          for p, v in dists.items() if len(v) >= 3]
    return float(np.median(ks)), float(np.ptp(ks))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rig-session', action='append', required=True,
                        help='Session(s) with rig observations, for the extrinsics.')
    parser.add_argument('--board-session', required=True,
                        help='Session where all cameras see the board.')
    parser.add_argument('--serials', nargs='+',
                        default=['104122064031', '104122064169', '145522066514'])
    parser.add_argument('--world-serial', default='104122064031')
    parser.add_argument('--calib-dir',
                        default=os.path.join(os.environ.get("POKERTRACE_WORKSPACE", os.getcwd()), 'scripts/camera_calibration/data'))
    parser.add_argument('--tag-size', type=float, default=0.018,
                        help='Calipered twice; held fixed.')
    parser.add_argument('--tilt-deg', type=float, default=rg.DEFAULT_TILT_DEG)
    parser.add_argument('--radii-mm', nargs='+', type=float,
                        default=[19.34, 20.0, 20.5, 21.0, 21.5, 22.0])
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    matrices, dists = load_intrinsics(args.serials, args.calib_dir)
    meta = json.load(open(os.path.join(args.board_session, 'camera_meta.json')))
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters())
    print('detecting board tags ...')
    frames = collect(args.board_session, args.serials, detector)
    print(f'  {len(frames)} frames with board tags')

    print(f"\n{'radius mm':>10} {'pairs':>7} {'samples':>9} {'k':>9} {'spread':>8} "
          f"{'world err %':>12}")
    rows = []
    for r_mm in args.radii_mm:
        tag_to_rig = rg.build_tag_to_rig_transforms(
            radius_m=r_mm / 1000.0, tilt_deg=args.tilt_deg)
        by_pair = samples_for_model(args.rig_session, args.serials, matrices, dists,
                                    args.tag_size, tag_to_rig, args.stride)
        if len(by_pair) < 3:
            print(f'{r_mm:10.2f}   only {len(by_pair)} pairs -- skipped')
            continue
        ext = fit_extrinsics(by_pair)
        k, spread = board_scale(frames, meta, args.serials, args.world_serial, ext)
        n = sum(len(v) for v in by_pair.values())
        print(f'{r_mm:10.2f} {len(by_pair):>7} {n:>9} {k:9.4f} {spread:8.4f} '
              f'{100 * (k - 1):12.2f}')
        rows.append({'radius_mm': r_mm, 'k': k, 'k_spread': spread, 'n_samples': n})

    result = {'tag_size_mm': args.tag_size * 1000, 'tilt_deg': args.tilt_deg,
              'sweep': rows}
    if len(rows) >= 2:
        r = np.array([x['radius_mm'] for x in rows])
        k = np.array([x['k'] for x in rows])
        order = np.argsort(k)
        r_star = float(np.interp(1.0, k[order], r[order]))
        result['radius_for_unit_scale_mm'] = r_star
        print(f'\n  radius giving k = 1.000 (linear interpolation): {r_star:.2f} mm')
        print(f'  coded/CAD radius: {rg.DEFAULT_RADIUS_M * 1000:.2f} mm  '
              f'=> model is short by {r_star - rg.DEFAULT_RADIUS_M * 1000:.2f} mm')
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    json.dump(result, open(args.output, 'w'), indent=2)
    print(f'\n-> {args.output}')


if __name__ == '__main__':
    main()
