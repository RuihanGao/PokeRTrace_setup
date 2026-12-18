"""The 11-20 depth A/B test, run offline on recorded frames.

On 2026-11-20 `validate_extrinsics_depth.py` decided tan0 vs tan24 by back-projecting each
camera's depth into each other camera and asking whether that camera's OWN depth sensor
agrees. tan24 won all six directed pairs, 7.5 -> 3.9 mm median and 68.1 -> 88.5 % inlier.
That test opens the cameras with pyrealsense2, so it was called unavailable for the 2026-11-02
fit -- but only its HARNESS is live-only. The algorithm (backproject / transform_points /
depth_agreement) works on any depth frames, and the static-registration sessions recorded
them.

This matters because the evidence I substituted on 11-02 was NOT the same test: it compared
each camera's modal TABLETOP height against the board plane and took the spread of three
numbers. That is a table-only statistic on a low-texture surface at an oblique angle,
dominated by per-camera depth bias, and far too crude to detect what the pairwise test
detects. Concluding "none of the 11-20 cross-camera gain reappears" from it was an
overreach.

Scores both candidates on IDENTICAL recorded frames, like the live tool, so the comparison
is not confounded by which frames each saw.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.append(os.path.join(ROOT, 'scripts', 'rig_tracking'))
sys.path.append(os.path.join(ROOT, 'scripts', 'capture_gates'))
sys.path.append(os.path.join(ROOT, 'scripts', 'scene_mesh'))

import mesh_align as ma  # noqa: E402
import _common as c  # noqa: E402
from validate_extrinsics_depth import (backproject, depth_agreement,  # noqa: E402
                                       transform_points)

SERIALS = ['104122064031', '104122064169', '145522066514']


def K_of(calib):
    i = calib['depth_intrinsics']
    return np.array([[i['fx'], 0, i['ppx']], [0, i['fy'], i['ppy']], [0, 0, 1]], float)


def load_frames(session, n_frames, skip_leading, stride):
    """[{serial: depth_m}] for a handful of recorded timesteps."""
    meta = c.load_json(os.path.join(session, 'camera_meta.json'))
    rows = c.load_rows(session)[skip_leading::stride][:n_frames]
    frames = []
    for row in rows:
        d = {}
        for serial, rel in (row.get('depth_paths') or {}).items():
            if rel is None or serial not in SERIALS:
                continue
            d[serial] = ma.load_depth_m(os.path.join(session, rel),
                                        meta[serial]['depth_scale'])
        if len(d) == len(SERIALS):
            frames.append(d)
    return meta, frames


def score(frames, meta, ext, stride):
    """{(a,b): {median_abs_err_mm, inlier_frac}} pooled over frames."""
    pairs = {}
    for a in SERIALS:
        for b in SERIALS:
            if a == b:
                continue
            key = f'{a}->{b}'
            # fitted_extrinsics stores one direction; use it or its inverse as needed
            if f'{a}->{b}' in ext:
                R, t = np.asarray(ext[f'{a}->{b}']['R'], float), \
                       np.asarray(ext[f'{a}->{b}']['t'], float).ravel()
            elif f'{b}->{a}' in ext:
                import rig_geometry as rg
                R0 = np.asarray(ext[f'{b}->{a}']['R'], float)
                t0 = np.asarray(ext[f'{b}->{a}']['t'], float).ravel()
                R, t = rg.invert_pose(R0, t0)
            else:
                continue
            errs, inl, n = [], [], 0
            for fr in frames:
                pts_a = backproject(fr[a], K_of(meta[a]), stride=stride)
                if not len(pts_a):
                    continue
                pts_b = transform_points(pts_a, R, t)
                r = depth_agreement(pts_b, fr[b], K_of(meta[b]))
                if r['n']:
                    errs.append(r['median_abs_err_mm'])
                    inl.append(r['inlier_frac'])
                    n += r['n']
            if errs:
                pairs[key] = {'median_abs_err_mm': round(float(np.median(errs)), 2),
                              'inlier_frac': round(float(np.median(inl)), 4), 'n': n}
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True)
    ap.add_argument('--candidate', action='append', required=True, help='name=path.json')
    ap.add_argument('--frames', type=int, default=12)
    ap.add_argument('--skip-leading', type=int, default=20)
    ap.add_argument('--row-stride', type=int, default=15)
    ap.add_argument('--pixel-stride', type=int, default=4)
    ap.add_argument('--output')
    args = ap.parse_args()

    meta, frames = load_frames(args.session, args.frames, args.skip_leading,
                               args.row_stride)
    print(f'{len(frames)} recorded timesteps x {len(SERIALS)} cameras from '
          f'{os.path.basename(args.session)}')
    cands = {}
    for spec in args.candidate:
        name, _, path = spec.partition('=')
        cands[name] = json.load(open(path))

    results = {n: score(frames, meta, e, args.pixel_stride) for n, e in cands.items()}
    names = list(cands)
    print(f'\n{"pair":<32}' + ''.join(f'{n+" med/inlier":<26}' for n in names))
    print('-' * (32 + 26 * len(names)))
    keys = sorted(set().union(*[set(r) for r in results.values()]))
    for k in keys:
        line = f'{k:<32}'
        for n in names:
            r = results[n].get(k)
            line += (f'{r["median_abs_err_mm"]:>8.1f} mm / {100*r["inlier_frac"]:>5.1f}%   '
                     if r else f'{"--":<26}')
        print(line)
    print('-' * (32 + 26 * len(names)))
    summary = {}
    for n in names:
        meds = [v['median_abs_err_mm'] for v in results[n].values()]
        inls = [v['inlier_frac'] for v in results[n].values()]
        summary[n] = {'overall_median_mm': round(float(np.median(meds)), 2),
                      'median_inlier_frac': round(float(np.median(inls)), 4)}
        print(f'{n}: overall median {summary[n]["overall_median_mm"]} mm, '
              f'median inlier {100*summary[n]["median_inlier_frac"]:.1f}%')
    wins = {n: 0 for n in names}
    for k in keys:
        vals = {n: results[n][k]['median_abs_err_mm'] for n in names if k in results[n]}
        if len(vals) == len(names):
            wins[min(vals, key=vals.get)] += 1
    print('\ndirected pairs won (lower median): ' +
          ', '.join(f'{n} {wins[n]}/{len(keys)}' for n in names))
    print('depth was not used to fit either candidate, so this is not circular.')

    if args.output:
        with open(args.output, 'w') as fh:
            json.dump({'session': args.session, 'pairs': results,
                       'summary': summary, 'wins': wins}, fh, indent=2)
        print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
