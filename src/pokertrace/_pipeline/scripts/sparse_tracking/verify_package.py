"""Verify an assembled package by reading **only** the package.

The point is the "only": `build_package.py` can be internally consistent and
still ship something a collaborator cannot use -- a K that does not match the
rectification the videos were encoded with, a camera axis dropped out of step
with `camera_serials`, CSV rows that stopped meaning frame indices. Every check
below therefore re-derives its expectation from the package's own files and
never imports the pipeline that produced them.

The load-bearing check is `check_reprojection`: it takes `xyz_triangulated`
from `tracking/`, projects it with `T_world_from_cam` and `K_undistorted` from
`calibration/cameras.json`, and compares against the packaged `uv`. That single
number exercises the extrinsics, the intrinsics, the camera-axis ordering after
the excluded camera was dropped, and the world-frame claim all at once.

It is *not* a check that the tracks are correct -- the same trap Step 10
documented applies here (a self-consistent wrong camera reprojects beautifully).
It checks that the package describes the tracks it ships.

    ~/.sam2_venv/bin/python scripts/sparse_tracking/verify_package.py
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_PACKAGE = os.path.join(REPO_ROOT, 'data', 'packages', 'c9_poke_v1')

EXPECTED_FILES = [
    'README.md',
    'calibration/cameras.json', 'calibration/world_frame.json',
    'scene/plush_template_world.obj', 'scene/observed_surface_mask.npy',
    'scene/anchor_region.json', 'scene/table_plane.json',
    'rig/rig_mesh.stl', 'rig/rig_pose.csv', 'rig/force.csv',
    'videos/timestamps.csv',
    'tracking/sample_points.h5', 'tracking/tracks_all_candidates.h5',
    'tracking/tracks_selected_100.h5', 'tracking/motion_scores.h5',
    'tracking/overlays/selected_100_montage.mp4',
    'tracking/overlays/selected_100_contactsheet_zoom.png',
    'tracking/overlays/selected_100_qc.png',
]


def read_csv_rows(path):
    with open(path) as fh:
        reader = csv.reader(fh)
        header = next(reader)
        return header, [row for row in reader]


def check_files(pkg, report):
    missing = [f for f in EXPECTED_FILES if not os.path.exists(os.path.join(pkg, f))]
    report('files present', not missing, f"missing: {missing}" if missing else
           f"all {len(EXPECTED_FILES)} expected files present")


def check_cameras(pkg, report):
    with open(os.path.join(pkg, 'calibration', 'cameras.json')) as fh:
        cams = json.load(fh)
    entries = cams['cameras']
    report('every camera has a 4x4 world transform',
           all(np.array(e['T_world_from_cam']).shape == (4, 4) for e in entries.values()),
           f"{len(entries)} cameras")

    ok = True
    for e in entries.values():
        T = np.array(e['T_world_from_cam'])
        R = T[:3, :3]
        ok &= np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(R), 1.0)
        ok &= np.allclose(T[3], [0, 0, 0, 1])
    report('extrinsic rotations are proper orthonormal', ok, '')

    world = cams['world_frame']
    T_world = np.array(entries[world]['T_world_from_cam'])
    report('the world camera is the identity pose',
           np.allclose(T_world, np.eye(4), atol=1e-9),
           f"world = {world}")

    n_dist = {len(e['distortion_coefficients']) for e in entries.values()}
    report('8-coefficient rational distortion for every camera', n_dist == {8}, str(n_dist))

    flagged = [s for s, e in entries.items() if e['excluded_from_tracking']]
    # C9 excluded exactly one camera, and this check used to hardcode that,
    # so it could not verify a package with NO exclusion -- i.e. a capture
    # better than C9's. C10 excludes none: its 145522066514 scores best on the
    # seed-saturation test. The real requirement is that any exclusion be
    # explained, not that one exist.
    report('every excluded camera is flagged and explained',
           all(len(entries[s]['note']) > 100 for s in flagged),
           f"flagged: {flagged or 'none (all cameras contribute tracks)'}")
    return cams


def check_tracking(pkg, cams, report):
    import h5py

    path = os.path.join(pkg, 'tracking', 'tracks_selected_100.h5')
    with h5py.File(path) as fh:
        serials = [s.decode() for s in fh['camera_serials'][()]]
        uv = fh['uv'][()]
        xyz = fh['xyz_triangulated'][()]
        valid = fh['triangulation_valid'][()]
        sources = [s.decode() for s in fh['motion_score_source'][()]]

    entries = cams['cameras']
    flagged = [s for s, e in entries.items() if e['excluded_from_tracking']]
    report('the excluded camera is absent from the tracking arrays',
           all(s not in serials for s in flagged),
           f"tracking cameras: {serials}")
    report('the camera axis length matches camera_serials',
           uv.shape[2] == len(serials), f"uv {uv.shape}, {len(serials)} serials")
    report('every tracking camera has a calibration entry',
           all(s in entries for s in serials), '')

    n_image = sum(1 for s in sources if s == 'image')
    all_nan = np.all(~np.isfinite(xyz), axis=(1, 2))
    report('every single-camera point has an all-NaN 3D track (as the README says)',
           int(all_nan.sum()) == n_image,
           f"{n_image} image-sourced, {int(all_nan.sum())} all-NaN rows")
    report('no 3d-sourced point is silently all-NaN',
           all(not all_nan[i] for i, s in enumerate(sources) if s == '3d'), '')
    report('triangulation_valid agrees with finite xyz',
           np.array_equal(valid, np.isfinite(xyz).all(axis=2)), '')
    return serials, uv, xyz, valid


def check_reprojection(cams, serials, uv, xyz, valid, report):
    """Project the packaged 3D tracks with the packaged calibration and compare
    against the packaged 2D tracks. See the module docstring for what this does
    and does not prove."""
    entries = cams['cameras']
    worst = 0.0
    lines = []
    for c, serial in enumerate(serials):
        T = np.array(entries[serial]['T_world_from_cam'])
        K = np.array(entries[serial]['K_undistorted'])
        R_cw = T[:3, :3].T
        t_cw = -R_cw @ T[:3, 3]

        m = valid & np.isfinite(uv[:, :, c, 0])
        pts = xyz[m]
        if len(pts) == 0:
            lines.append(f"    {serial}: no overlapping samples")
            continue
        cam = pts @ R_cw.T + t_cw
        proj = (cam / cam[:, 2:3]) @ K.T
        err = np.linalg.norm(proj[:, :2] - uv[:, :, c][m], axis=1)
        worst = max(worst, float(np.median(err)))
        lines.append(f"    {serial}: {len(err):6d} samples   median {np.median(err):.3f} px"
                     f"   p95 {np.percentile(err, 95):.3f} px   max {err.max():.2f} px")

    report('packaged calibration reprojects the packaged 3D tracks onto the '
           'packaged 2D tracks', worst < 1.0,
           f"worst per-camera median {worst:.3f} px\n" + "\n".join(lines))


def check_numeric_cells(pkg, report):
    """Every non-blank cell outside the frame/flag columns must parse as a float.

    This check exists because its absence let a real defect ship: c10_poke_v1
    was built under numpy 2, whose `np.float64` repr is `np.float64(0.5)`, and
    all 25 checks passed anyway -- `check_csvs` only ever compared cells to the
    empty string. A collaborator's `float(row[2])` would have been the first
    thing to notice.
    """
    bad = []
    for name, path in (('rig/rig_pose.csv', ('rig', 'rig_pose.csv')),
                       ('rig/force.csv', ('rig', 'force.csv')),
                       ('videos/timestamps.csv', ('videos', 'timestamps.csv'))):
        header, rows = read_csv_rows(os.path.join(pkg, *path))
        for i, row in enumerate(rows):
            for col, cell in enumerate(row):
                if col == 0 or cell == '' or header[col] == 'contact_flag':
                    continue
                try:
                    float(cell)
                except ValueError:
                    bad.append(f"    {name} row {i} col '{header[col]}': {cell!r}")
    report('every numeric CSV cell parses as a float', not bad,
           f"{len(bad)} unparseable cells\n" + "\n".join(bad[:5]) if bad
           else "rig_pose.csv, force.csv, timestamps.csv all parse")


def check_csvs(pkg, n_frames, report):
    header, pose = read_csv_rows(os.path.join(pkg, 'rig', 'rig_pose.csv'))
    report('rig_pose.csv has one row per frame and row N is frame N',
           len(pose) == n_frames and [int(r[0]) for r in pose] == list(range(n_frames)),
           f"{len(pose)} rows, {n_frames} frames")
    report('rig_pose.csv leaves untracked frames blank rather than zero',
           any(r[2] == '' for r in pose) and all(
               (r[2] == '') == (r[8] == '') for r in pose),
           f"{sum(1 for r in pose if r[2] == '')} untracked frames")

    header, force = read_csv_rows(os.path.join(pkg, 'rig', 'force.csv'))
    report('force.csv has one row per frame', len(force) == n_frames, f"{len(force)} rows")
    flagged = sum(1 for r in force if r[5] == '1')
    with_point = sum(1 for r in force if r[6] != '')
    report('contact_flag and a solved contact point are independent, as documented',
           with_point <= flagged, f"{flagged} flagged, {with_point} with a point")

    header, ts = read_csv_rows(os.path.join(pkg, 'videos', 'timestamps.csv'))
    times = [float(r[1]) for r in ts]
    report('timestamps.csv is monotonic and one row per frame',
           len(ts) == n_frames and all(times[i] < times[i + 1] for i in range(len(times) - 1)),
           f"{len(ts)} rows, {times[-1] - times[0]:.2f} s")


def check_videos(pkg, cams, n_frames, report):
    import cv2

    entries = cams['cameras']
    ok = True
    lines = []
    for serial, entry in entries.items():
        path = os.path.join(pkg, 'videos', f'{serial}.mp4')
        if not os.path.exists(path):
            ok = False
            lines.append(f"    {serial}: MISSING")
            continue
        cap = cv2.VideoCapture(path)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        good = count == n_frames and [w, h] == list(entry['image_size'])
        ok &= good
        lines.append(f"    {serial}: {count} frames, {w}x{h}"
                     f"{'' if good else '  <-- MISMATCH'}")
    report('every camera has a video of the right length and size', ok, "\n".join(lines))


def check_uv_lands_on_the_object(pkg, cams, serials, uv, report):
    """Read the shipped video's actual pixels under the shipped `uv`.

    Everything else in this file compares numbers against other numbers, so all
    of it would still pass if the videos had been encoded from *raw* frames
    while `uv` refers to rectified ones -- a silent few-pixel offset with no
    error anywhere. This check opens the mp4 and looks.

    The measure is HSV saturation, reused from Step 10: the plush is a
    saturated brown and the table is pale wood, so tracked pixels sitting on the
    object read far more saturated than the frame as a whole. It is also the
    one measurement that cannot be fooled by a self-consistently wrong camera
    model, since it reads image content rather than reprojecting through the
    same model that produced the coordinates."""
    import cv2

    lines = []
    ok = True
    for c, serial in enumerate(serials):
        # CoTracker already detects the settled exposure start. Use its first
        # populated row rather than an assumed frame20 (this take starts at21).
        tracked_frames = np.flatnonzero(np.isfinite(uv[:, :, c, :]).all(axis=-1).any(axis=0))
        if not len(tracked_frames):
            ok = False
            lines.append(f"    {serial}: no tracked frame available for video/uv check")
            continue
        frame_idx = int(tracked_frames[0])
        cap = cv2.VideoCapture(os.path.join(pkg, 'videos', f'{serial}.mp4'))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        got, img = cap.read()
        cap.release()
        if not got:
            ok = False
            lines.append(f"    {serial}: could not read frame {frame_idx}")
            continue

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = img.shape[:2]
        pts = uv[:, frame_idx, c, :]
        pts = pts[np.isfinite(pts).all(axis=1)]
        xs = np.clip(pts[:, 0].astype(int), 0, w - 1)
        ys = np.clip(pts[:, 1].astype(int), 0, h - 1)
        s_pts = float(np.median(hsv[ys, xs, 1]))
        s_frame = float(np.median(hsv[:, :, 1]))
        good = s_pts > 1.5 * s_frame
        ok &= good
        lines.append(f"    {serial}: {len(pts):3d} points at frame {frame_idx}   "
                     f"saturation under the points {s_pts:.0f} vs {s_frame:.0f} "
                     f"frame-wide ({s_pts / max(s_frame, 1e-6):.1f}x)"
                     f"{'' if good else '  <-- below saturation heuristic threshold'}")

    report('the shipped video pixels agree with the shipped uv (tracked points '
           'land on the saturated plush, not the pale table)', ok, "\n".join(lines))


def check_scene(pkg, report):
    mask = np.load(os.path.join(pkg, 'scene', 'observed_surface_mask.npy'))
    with open(os.path.join(pkg, 'scene', 'anchor_region.json')) as fh:
        anchor = json.load(fh)
    n_total = int(anchor['n_vertices_total'])
    report('the observed-surface mask is indexed against the documented vertex count',
           mask.shape == (n_total,),
           f"mask {mask.shape}, n_vertices_total {n_total}, {int(mask.sum())} observed")
    ids = anchor['anchor_vertex_ids']
    report('every anchor vertex id is in range',
           max(ids) < n_total and min(ids) >= 0, f"{len(ids)} anchor vertices")

    with open(os.path.join(pkg, 'scene', 'table_plane.json')) as fh:
        plane = json.load(fh)
    n = np.array(plane['normal'])
    p = np.array(plane['point'])
    report('the table plane satisfies its own stated convention',
           np.isclose(np.linalg.norm(n), 1.0) and np.isclose(n @ p + plane['d'], 0.0,
                                                             atol=1e-9),
           f"|n| = {np.linalg.norm(n):.6f}, n.p + d = {n @ p + plane['d']:.2e}")


def check_readme(pkg, cams, serials, report):
    with open(os.path.join(pkg, 'README.md')) as fh:
        text = fh.read()
    flagged = [s for s, e in cams['cameras'].items() if e['excluded_from_tracking']]
    needed = ['T_A_from_B', 'meters', 'Newtons', 'seconds', 'xyz_triangulated',
              'motion_score_source', 'hollow ring', 'filled disc', 'contact_point_raw']
    needed += flagged
    missing = [n for n in needed if n not in text]
    report('README documents the conventions, caveats and the overlay legend',
           not missing, f"missing: {missing}" if missing else f"{len(text)} chars")

    for s in serials:
        assert s in text
    report('README names every tracking camera', True, ', '.join(serials))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--package', default=DEFAULT_PACKAGE)
    args = parser.parse_args()

    results = []

    def report(name, ok, detail=''):
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        if detail:
            for line in str(detail).splitlines():
                print(f"        {line}")

    print(f"verifying {args.package}\n")
    check_files(args.package, report)
    cams = check_cameras(args.package, report)
    serials, uv, xyz, valid = check_tracking(args.package, cams, report)
    check_reprojection(cams, serials, uv, xyz, valid, report)
    n_frames = uv.shape[1]
    check_csvs(args.package, n_frames, report)
    check_numeric_cells(args.package, report)
    check_videos(args.package, cams, n_frames, report)
    check_uv_lands_on_the_object(args.package, cams, serials, uv, report)
    check_scene(args.package, report)
    check_readme(args.package, cams, serials, report)

    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} checks passed")
    return 0 if n_ok == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
