"""Re-triangulate an existing tracks H5 under a corrected calibration.

The 2D CoTracker output (`uv`, `visibility`, `confidence`) is pixel-space and
survives any change to the camera model. Only `xyz_triangulated` depends on the
intrinsics and extrinsics, so when those are corrected the 3D points must be
rebuilt or they stay baked in the old, mis-scaled world -- which is exactly how
they end up floating next to a correctly-posed rig.

Reuses the production triangulator (`triangulate_and_validate.run_triangulation`,
IRLS with Huber weights) and the session's own `camera_meta`, so the result goes
through the same path as the original, with only the calibration changed. Every
other dataset in the file is copied through byte-for-byte.
"""
import argparse
import os
import sys

import cv2
import h5py
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import project_candidates as pc            # noqa: E402
from triangulate_and_validate import (DEFAULT_HUBER_DELTA_PX,  # noqa: E402
                                      DEFAULT_IRLS_ITERS, DEFAULT_MIN_CAMERAS,
                                      build_projection_matrix, run_triangulation)

# Datasets that are functions of the 3D solve and must not be carried over stale.
DERIVED = {'xyz_triangulated', 'triangulation_valid', 'reprojection_error',
           'xyz_rest_world'}


def remap_uv_to_raw_pixels(uv, serials, old_calib_dir, datestamp='20261026'):
    """Stored `uv` live in the OLD undistorted image space, not in raw pixels.

    The tracking pipeline undistorted each frame with (K_raw_old, dist_old) onto
    K_opt_old and ran CoTracker on that. So a stored (u, v) is only meaningful
    together with K_opt_old. Handing it to a different camera model silently
    mixes two image spaces -- which shows up immediately as inflated
    triangulation reprojection error.

    Undoes that mapping back to raw sensor pixels:
        normalised = K_opt_old^-1 @ (u, v, 1)      -- undistorted, normalised
        raw        = project(normalised, K_raw_old, dist_old)

    `cv2.projectPoints` with zero rotation/translation applies exactly the
    forward distortion model, which is the inverse of what undistortion did.
    With the corrected calibration carrying zero distortion, raw pixels ARE the
    undistorted pixels, so the result can be used directly.
    """
    out = np.array(uv, dtype=float, copy=True)
    zero = np.zeros(3)
    for i, serial in enumerate(serials):
        path = os.path.join(old_calib_dir, f'calib_param_{serial}_pre_factory_{datestamp}.json')
        with open(path) as fh:
            calib = json.load(fh)
        o, r, d = calib['optimal_intrinsics'], calib['intrinsics'], calib['distortion']
        K_opt = np.array([[o['fx'], 0, o['cx']], [0, o['fy'], o['cy']], [0, 0, 1.0]])
        K_raw = np.array([[r['fx'], 0, r['cx']], [0, r['fy'], r['cy']], [0, 0, 1.0]])
        dist = np.array([d['k1'], d['k2'], d['p1'], d['p2'], d['k3'],
                         d['k4'], d['k5'], d['k6']], dtype=float)

        pts = uv[:, :, i, :].reshape(-1, 2)
        finite = np.isfinite(pts).all(axis=1)
        if not finite.any():
            continue
        p = pts[finite]
        norm = np.column_stack([(p[:, 0] - o['cx']) / o['fx'],
                                (p[:, 1] - o['cy']) / o['fy'],
                                np.ones(len(p))])
        raw, _ = cv2.projectPoints(norm.astype(np.float64), zero, zero, K_raw, dist)
        remapped = np.full_like(pts, np.nan)
        remapped[finite] = raw.reshape(-1, 2)
        out[:, :, i, :] = remapped.reshape(uv.shape[0], uv.shape[1], 2)
        moved = np.linalg.norm(remapped[finite] - p, axis=1)
        print(f'  {serial}: uv remapped to raw pixels, median shift '
              f'{np.median(moved):.2f} px, p95 {np.percentile(moved, 95):.2f} px')
    return out


def projection_matrices(session_dir, serials_in_file):
    """P matrices in the file's camera order, built from the session's calibration."""
    world_transforms, serials, camera_meta = pc.resolve_camera_poses(session_dir)
    P = {}
    for i, serial in enumerate(serials_in_file):
        if serial not in world_transforms:
            raise ValueError(f'{serial} is in the tracks file but not in {session_dir}')
        K = pc.load_optimal_intrinsics(serial)
        R_wc, t_wc = world_transforms[serial]
        P[i] = build_projection_matrix(K, np.asarray(R_wc), np.asarray(t_wc).ravel())
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tracks', required=True)
    ap.add_argument('--session', required=True,
                    help='Session whose camera_meta carries the corrected calibration.')
    ap.add_argument('--output', required=True)
    ap.add_argument('--rest-frames', type=int, default=None,
                    help='Frames [start_frame, start_frame+N) averaged for xyz_rest_world. '
                         'Defaults to the span used originally where recoverable.')
    ap.add_argument('--old-calib-dir', default=None,
                    help='Directory holding calib_param_<serial>_pre_factory_<date>.json. '
                         'Required when the tracks were produced under a different camera '
                         'model: the stored uv live in that model\'s undistorted image '
                         'space and must be mapped back to raw pixels first.')
    ap.add_argument('--old-calib-datestamp', default='20261026')
    ap.add_argument('--huber-delta-px', type=float, default=DEFAULT_HUBER_DELTA_PX)
    ap.add_argument('--irls-iters', type=int, default=DEFAULT_IRLS_ITERS)
    ap.add_argument('--min-cameras', type=int, default=DEFAULT_MIN_CAMERAS)
    args = ap.parse_args()

    with h5py.File(args.tracks, 'r') as f:
        uv = f['uv'][:]
        visibility = f['visibility'][:]
        confidence = f['confidence'][:]
        serials = [s.decode() if isinstance(s, bytes) else str(s)
                   for s in f['camera_serials'][:]]
        attrs = dict(f.attrs)
        others = {k: f[k][:] for k in f.keys() if k not in DERIVED}
        had = {k: f[k][:] for k in DERIVED if k in f}

    print(f'{uv.shape[0]} points x {uv.shape[1]} frames x {uv.shape[2]} cameras')
    print(f'cameras: {serials}')
    if args.old_calib_dir:
        print('remapping uv out of the old undistorted image space:')
        uv = remap_uv_to_raw_pixels(uv, serials, args.old_calib_dir,
                                    args.old_calib_datestamp)
    P = projection_matrices(args.session, serials)
    for i, s in enumerate(serials):
        print(f'  {s}: fx={P[i][0, 0] / P[i][2, 3] if P[i][2, 3] else float("nan"):.1f}'
              if False else f'  {s}: projection matrix rebuilt')

    # Mean per-camera confidence as the prior weight, matching the original run's
    # convention of down-weighting low-confidence views before the Huber pass.
    prior = {i: float(np.nanmean(confidence[:, :, i])) for i in range(len(serials))}
    print(f'prior weights from mean confidence: '
          f'{ {serials[i]: round(w, 3) for i, w in prior.items()} }')

    xyz, valid, err = run_triangulation(
        uv, visibility, P, prior, huber_delta=args.huber_delta_px,
        n_iters=args.irls_iters, min_cameras=args.min_cameras)

    n_valid = int(valid.sum())
    print(f'\ntriangulated {n_valid} / {valid.size} (point, frame) pairs '
          f'({100 * n_valid / valid.size:.1f} %)')
    if 'triangulation_valid' in had:
        before = int(had['triangulation_valid'].sum())
        print(f'  previously {before} ({100 * before / valid.size:.1f} %)')
    finite = np.isfinite(err)
    print(f'reprojection error: median {np.nanmedian(err[finite]):.3f} px, '
          f'p95 {np.nanpercentile(err[finite], 95):.3f} px')
    if 'reprojection_error' in had:
        e0 = had['reprojection_error']
        f0 = np.isfinite(e0)
        print(f'  previously median {np.nanmedian(e0[f0]):.3f} px, '
              f'p95 {np.nanpercentile(e0[f0], 95):.3f} px')

    # Rest position: mean over the settled pre-contact span, as originally defined.
    start = int(attrs.get('start_frame', 0))
    span = args.rest_frames if args.rest_frames is not None else 50
    rest = np.full((uv.shape[0], 3), np.nan)
    for j in range(uv.shape[0]):
        m = valid[j, start:start + span]
        if m.any():
            rest[j] = np.nanmean(xyz[j, start:start + span][m], axis=0)
    print(f'xyz_rest_world from frames [{start}, {start + span}) '
          f'-- {int(np.isfinite(rest[:, 0]).sum())} / {len(rest)} points resolved')
    if 'xyz_rest_world' in had:
        shift = np.linalg.norm(rest - had['xyz_rest_world'], axis=1)
        shift = shift[np.isfinite(shift)]
        print(f'  rest points moved: median {np.median(shift) * 1000:.1f} mm, '
              f'max {shift.max() * 1000:.1f} mm')

    with h5py.File(args.output, 'w') as f:
        for k, v in others.items():
            f.create_dataset(k, data=v)
        f.create_dataset('xyz_triangulated', data=xyz)
        f.create_dataset('triangulation_valid', data=valid)
        f.create_dataset('reprojection_error', data=err)
        f.create_dataset('xyz_rest_world', data=rest)
        for k, v in attrs.items():
            f.attrs[k] = v
        f.attrs['retriangulated_from'] = args.tracks
        f.attrs['retriangulated_session'] = args.session
        f.attrs['retriangulated_note'] = (
            '2D uv tracks reused unchanged; 3D rebuilt under the corrected '
            'intrinsics/extrinsics (marker-placement rig geometry, 2026-10-26)')
    print(f'\n-> {args.output}')


if __name__ == '__main__':
    main()
