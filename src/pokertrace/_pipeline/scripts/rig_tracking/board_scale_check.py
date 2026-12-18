"""Measure the reconstructed world's absolute scale against the marker board.

The point this settles
----------------------
The pipeline does take physical lengths as INPUT -- the rig's 18 mm tag edge, the
board's 64 mm tags on an 84 x 124 mm centre pitch, both calipered. What it has
never had is a physical length as a CHECK. Every downstream test is either
relative (reprojection residual, cross-camera agreement) or absorbs scale
outright (`mesh_align` fits a similarity, so a uniformly mis-scaled world is
soaked up by `s` and the registration still "passes").

That distinction matters because the two lengths are independent measurements of
two different objects, which makes one a ruler for the other:

  * the extrinsic baselines are derived from the RIG, so their scale is set by
    the assumed 18 mm rig tag;
  * triangulating the BOARD through those baselines therefore reports the board's
    size in rig-derived units.

If the board comes back short by a factor k, the reconstructed world is scaled by
k, and a lever arm applied in true millimetres misplaces the tip by L*(1-k) along
the rig axis. Handoff section 4.3 noted the board "triangulates ~5 % short" and
set it aside as unreliable because it came from single-tag planar PnP. This
re-runs it without that weakness: tag CENTRES (the mean of four corners, which is
far more robust than any single corner and order-independent), triangulated
across cameras, compared over 84 / 124 / 149.87 mm baselines rather than a 64 mm
tag edge.

Caveat kept in view: small-target DLT triangulation is biased in this setup
(handoff section 4.8 -- the rig's 18 mm black square triangulates 8 % short while
its tag-centre spacing triangulates 6 % large). That is why only the long
centre-to-centre baselines are quoted here, and why the per-tag edge lengths are
reported separately as a sanity read rather than as the measurement.
"""
import argparse
import itertools
import json
import os

import cv2
import numpy as np

import rig_fusion as rf

BOARD_TAG_IDS = (10, 11, 12, 13)
# Caliper-measured printed board (scripts/camera_calibration/data/
# apriltag_board_4tag_64mm_uiuc.json, measured_after_printing).
TAG_EDGE_M = 0.064
PITCH_H_M = 0.084   # 10-11 and 12-13
PITCH_V_M = 0.124   # 10-12 and 11-13
NOMINAL_CENTRE_DIST_M = {
    (10, 11): PITCH_H_M, (12, 13): PITCH_H_M,
    (10, 12): PITCH_V_M, (11, 13): PITCH_V_M,
    (10, 13): float(np.hypot(PITCH_H_M, PITCH_V_M)),
    (11, 12): float(np.hypot(PITCH_H_M, PITCH_V_M)),
}


def triangulate(points_by_cam, projections):
    """DLT across >= 2 cameras. points_by_cam: {serial: (u, v)}."""
    rows = []
    for serial, (u, v) in points_by_cam.items():
        P = projections[serial]
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    _u, _s, vt = np.linalg.svd(np.asarray(rows))
    X = vt[-1]
    return X[:3] / X[3]


def projection_matrices(camera_meta, serials, world_serial):
    edges = rf.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world = rf.build_world_transforms(edges, world_serial, serials)
    out = {}
    for serial in serials:
        R_wc, t_wc = world[serial]          # camera -> world
        R_cw = np.asarray(R_wc).T           # world -> camera
        t_cw = -R_cw @ np.asarray(t_wc).ravel()
        K = np.array(camera_meta[serial]['color_intrinsics'], dtype=float)
        out[serial] = K @ np.hstack([R_cw, t_cw.reshape(3, 1)])
    return out


def collect(session_dir, serials, detector):
    """{frame_index: {tag_id: {serial: 4x2 corners}}} for the board tags."""
    frames = {}
    manifest = os.path.join(session_dir, 'manifest.jsonl')
    with open(manifest) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            idx = row['index']
            per_tag = {}
            for serial in serials:
                path = (row.get('image_paths') or {}).get(serial)
                if not path:
                    continue
                img = cv2.imread(os.path.join(session_dir, path))
                if img is None:
                    continue
                corners, ids, _ = detector.detectMarkers(img)
                if ids is None:
                    continue
                for c, i in zip(corners, ids.ravel()):
                    i = int(i)
                    if i not in BOARD_TAG_IDS:
                        continue
                    per_tag.setdefault(i, {})[serial] = c.reshape(4, 2).astype(float)
            if per_tag:
                frames[idx] = per_tag
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--session', required=True)
    parser.add_argument('--world-serial', default='104122064031')
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--label', default=None)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    meta = json.load(open(os.path.join(args.session, 'camera_meta.json')))
    serials = [k for k in meta if k not in
               ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit',
                'reprocessing_note')]
    projections = projection_matrices(meta, serials, args.world_serial)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters())

    frames = collect(args.session, serials, detector)
    dists = {pair: [] for pair in NOMINAL_CENTRE_DIST_M}
    edges = []
    used = 0
    for idx in sorted(frames)[::args.stride]:
        per_tag = frames[idx]
        centres = {}
        for tag_id, by_cam in per_tag.items():
            if len(by_cam) < 2:
                continue
            corners3d = np.array([
                triangulate({s: tuple(c[j]) for s, c in by_cam.items()}, projections)
                for j in range(4)])
            centres[tag_id] = corners3d.mean(axis=0)
            edges.extend(float(np.linalg.norm(corners3d[k] - corners3d[(k + 1) % 4]))
                         for k in range(4))
        if len(centres) < 2:
            continue
        used += 1
        for a, b in itertools.combinations(sorted(centres), 2):
            pair = (a, b) if (a, b) in dists else (b, a)
            if pair in dists:
                dists[pair].append(float(np.linalg.norm(centres[a] - centres[b])))

    label = args.label or os.path.basename(args.session.rstrip('/'))
    print(f'\n=== {label} ===')
    print(f'frames used: {used}')
    print(f"\n{'pair':>9} {'n':>5} {'nominal mm':>11} {'measured mm':>12} {'ratio k':>9}")
    ks = []
    out = {'session': args.session, 'frames_used': used, 'pairs': {}}
    for pair in sorted(dists):
        vals = np.array(dists[pair])
        if len(vals) < 3:
            continue
        nominal = NOMINAL_CENTRE_DIST_M[pair] * 1000
        measured = float(np.median(vals)) * 1000
        k = measured / nominal
        ks.append(k)
        print(f'{str(pair):>9} {len(vals):>5} {nominal:11.2f} {measured:12.2f} {k:9.4f}')
        out['pairs'][f'{pair[0]}-{pair[1]}'] = {
            'n': len(vals), 'nominal_mm': nominal, 'measured_mm': measured, 'k': k}
    if ks:
        k = float(np.median(ks))
        out['k_median'] = k
        out['k_spread'] = float(np.ptp(ks))
        print(f'\n  world scale k (median over pairs): {k:.4f}   '
              f'=> reconstruction is {100 * (1 - k):+.2f} % short')
        print(f'  implied effective lever  = 143.861 * k = {143.861 * k:.1f} mm')
        print(f'  implied tip misplacement = 143.861 * (1-k) = {143.861 * (1 - k):.1f} mm')
    if edges:
        e = np.array(edges) * 1000
        out['tag_edge_mm_median'] = float(np.median(e))
        print(f'\n  (per-tag edge, biased small-target read: median {np.median(e):.2f} mm '
              f'vs 64.00 nominal, ratio {np.median(e) / 64:.4f})')
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    json.dump(out, open(args.output, 'w'), indent=2)
    print(f'\n-> {args.output}')


if __name__ == '__main__':
    main()
