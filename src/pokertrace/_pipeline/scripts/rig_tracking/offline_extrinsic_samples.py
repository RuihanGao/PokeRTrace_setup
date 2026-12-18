"""Regenerate camera-pair extrinsic samples from a session's recorded corner
detections, under whatever intrinsics you supply.

Why this exists (2026-10-26)
----------------------------
`multi_cam_rig_pose.py` produces extrinsic samples live, solving each camera's
rig pose with the intrinsics loaded at that moment and writing only the
*resulting relative pose* to the samples file. So when the intrinsics turn out to
have been wrong (Phase 0 Finding A: stored focals 1.8-4.1 % below the D415's own
factory values), every existing samples file is unrecoverably baked at the old
camera model and the usual fix is to re-wave the rig in front of the cameras.

But a recorded session stores the raw per-(camera, tag) corner pixels in its
manifest. Those are the actual measurements; the intrinsics are only an
interpretation layer on top. This module replays them, so extrinsics can be
re-fitted under corrected intrinsics with no new capture — which is what makes
reprocessing an already-captured session possible at all.

Only frames where a camera sees >= 2 rig tags contribute: a single tag's four
coplanar points carry the ~100 %-ambiguous planar two-fold ambiguity that
produced the shipped c10 pose defect in the first place.

Output is the exact line format `compute_extrinsics.py` consumes, so the rest of
the pipeline (compute_extrinsics -> pose_graph_extrinsics) is unchanged.
"""
import argparse
import itertools
import json
import os

import numpy as np

import rig_geometry as rg
from multi_tag_pnp import solve_joint_multi_tag_pnp


def _per_camera_joint_pose(det, tag_size, tag_to_rig, camera_matrix, dist_coeffs):
    """Joint multi-tag camera->rig pose for one camera's detections, or None."""
    tags = (det or {}).get('tags') or {}
    known = {int(k): np.asarray(v['corners'], dtype=np.float64)
             for k, v in tags.items() if int(k) in tag_to_rig}
    if len(known) < 2:
        return None
    return solve_joint_multi_tag_pnp(known, tag_size, tag_to_rig, camera_matrix, dist_coeffs)


def samples_from_row(row, serials, tag_size, camera_matrices, dist_coeffs_by_cam,
                     frame_index=None, tag_ids=rg.DEFAULT_TAG_IDS, tag_to_rig=None):
    """One manifest row -> a list of pair samples, one per camera pair that both
    solved a joint multi-tag pose this frame.

    `tag_to_rig` lets a caller supply a non-default rig model (e.g. a swept ring
    radius) and also hoists the build out of the per-row loop.
    """
    if tag_to_rig is None:
        tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=tag_ids)
    detections = row.get('detections') or {}
    solved = {}
    for serial in serials:
        result = _per_camera_joint_pose(detections.get(serial), tag_size, tag_to_rig,
                                        camera_matrices[serial], dist_coeffs_by_cam[serial])
        if result is not None:
            R, t, err = result
            solved[serial] = (R, t, err,
                              sorted(int(k) for k in (detections[serial].get('tags') or {})))

    out = []
    for cam_a, cam_b in itertools.combinations(serials, 2):
        if cam_a not in solved or cam_b not in solved:
            continue
        R_a, t_a, err_a, tags_a = solved[cam_a]
        R_b, t_b, err_b, tags_b = solved[cam_b]
        R_ab, t_ab = rg.relative_camera_pose(R_a, t_a, R_b, t_b)
        out.append({
            'timestamp': row.get('t'),
            'frame_index': row.get('index') if frame_index is None else frame_index,
            'cam_a': cam_a, 'cam_b': cam_b,
            'pose_a_b': {'R': np.asarray(R_ab).tolist(), 't': np.asarray(t_ab).tolist()},
            # Joint solves use every visible tag at once; no single tag "is" the
            # solve, so these record the tag sets actually used.
            'tag_id_a': tags_a[0] if tags_a else None,
            'tag_id_b': tags_b[0] if tags_b else None,
            'tag_ids_a': tags_a, 'tag_ids_b': tags_b,
            'reproj_err_px_a': float(err_a), 'reproj_err_px_b': float(err_b),
            # Unambiguous by construction -- >=2 differently-tilted tags make the
            # combined point set genuinely non-planar.
            'ambiguous_a': False, 'ambiguous_b': False,
            'source': 'offline_extrinsic_samples',
        })
    return out


def write_samples(path, samples):
    """Write one JSON object per line. Refuses to append -- the live recorders in
    this repo append by default and have twice silently blended two datasets."""
    if os.path.exists(path):
        raise FileExistsError(f'{path} already exists; choose a fresh output name')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        for s in samples:
            fh.write(json.dumps(s) + '\n')
    return len(samples)


def load_intrinsics(serials, calib_dir):
    matrices, dists = {}, {}
    for serial in serials:
        cfg = json.load(open(os.path.join(calib_dir, f'calib_param_{serial}.json')))
        i, d = cfg['intrinsics'], cfg['distortion']
        matrices[serial] = np.array([[i['fx'], 0, i['cx']],
                                     [0, i['fy'], i['cy']], [0, 0, 1]], dtype=float)
        dists[serial] = np.array([d['k1'], d['k2'], d['p1'], d['p2'], d['k3'],
                                  d['k4'], d['k5'], d['k6']], dtype=float)
    return matrices, dists


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--session', action='append', required=True,
                        help='Recorded session directory; repeatable to pool sessions.')
    parser.add_argument('--serials', nargs='+',
                        default=['104122064031', '104122064169', '145522066514'])
    parser.add_argument('--calib-dir',
                        default=os.path.join(os.environ.get("POKERTRACE_WORKSPACE", os.getcwd()), 'scripts/camera_calibration/data'))
    parser.add_argument('--tag-size', type=float, default=None,
                        help="Defaults to each session's recorded tag_size_m.")
    parser.add_argument('--radius-mm', type=float, default=None,
                        help='Rig tag-ring radius. Defaults to rig_geometry.DEFAULT_RADIUS_M. '
                             'Calibrated against the board by calibrate_rig_radius.py.')
    parser.add_argument('--tilt-deg', type=float, default=rg.DEFAULT_TILT_DEG)
    parser.add_argument('--tangential-offset-mm', type=float,
                        default=rg.DEFAULT_TANGENTIAL_OFFSET_M * 1000.0,
                        help='In-plane tangential displacement of the tag centre, from '
                             'the marker sheets being glued corner-aligned rather than '
                             'centred. See marker_placement.py. Defaults to '
                             'rig_geometry.DEFAULT_TANGENTIAL_OFFSET_M -- the model poses '
                             'are SOLVED under, which the fit must match.')
    parser.add_argument('--output', required=True)
    return parser


def main():
    args = build_parser().parse_args()

    radius_m = (args.radius_mm / 1000.0) if args.radius_mm is not None else rg.DEFAULT_RADIUS_M
    tag_to_rig = rg.build_tag_to_rig_transforms(
        radius_m=radius_m, tilt_deg=args.tilt_deg,
        tangential_offset_m=args.tangential_offset_mm / 1000.0)
    print(f'rig model: radius {radius_m * 1000:.3f} mm, tilt {args.tilt_deg:.1f} deg, '
          f'tangential offset {args.tangential_offset_mm:.3f} mm')
    matrices, dists = load_intrinsics(args.serials, args.calib_dir)
    all_samples = []
    for session in args.session:
        meta = json.load(open(os.path.join(session, 'camera_meta.json')))
        tag_size = args.tag_size if args.tag_size is not None else meta['tag_size_m']
        rows = 0
        before = len(all_samples)
        with open(os.path.join(session, 'manifest.jsonl')) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rows += 1
                all_samples.extend(samples_from_row(
                    json.loads(line), args.serials, tag_size, matrices, dists,
                    tag_to_rig=tag_to_rig))
        print(f'{os.path.basename(session.rstrip("/"))}: {rows} rows -> '
              f'{len(all_samples) - before} pair samples (tag size {tag_size})')

    pairs = {}
    for s in all_samples:
        pairs[(s['cam_a'], s['cam_b'])] = pairs.get((s['cam_a'], s['cam_b']), 0) + 1
    print('\nper-pair sample counts:')
    for (a, b), n in sorted(pairs.items()):
        print(f'  {a} -> {b}: {n}')

    n = write_samples(args.output, all_samples)
    print(f'\n-> {args.output} ({n} samples)')


if __name__ == '__main__':
    main()
