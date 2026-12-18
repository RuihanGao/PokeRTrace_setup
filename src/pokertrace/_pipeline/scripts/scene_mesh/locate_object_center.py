"""Locate the object's centre in world coordinates, for `segment_plush.py --center`.

PIPELINE Stage 4 warns that blob-hunting the whole registered scan picks up the aluminium
frame rails, the camera poles and whatever else is on the desk. So this restricts to a band
**above the table plane** and within a radius of the board origin, then takes DBSCAN clusters
rather than a global centroid -- a centroid of "everything above the table" sits between the
object and whatever else survived the cut, which is a point in empty space.

Clustering usually yields several plausible blobs (BrownSandwich gave three with credible
heights). **Do not pick by shape.** The decisive test is projection: the right cluster lands
inside the object bbox that `check_aim.py` already found, in every camera, and the others
project off-frame or onto the board. Pass `--check-aim-stills` to run it.

The returned centre is dropped to the table plane and raised by half the object's height, so
`segment_plush`'s sphere covers the whole body rather than its top cap.

Usage:
    ~/.sam2_venv/bin/python scripts/scene_mesh/locate_object_center.py \\
        --world-mesh data/meshes/<DATE>_<Obj>_world.obj \\
        --table-plane logs/<DATE>/<obj>_table_plane.json \\
        --object-height-mm 70 \\
        --output logs/<DATE>/<obj>_locate.json
"""
import argparse
import json
import os
import sys

import numpy as np
import open3d as o3d


def in_plane_axes(normal):
    """Two orthonormal axes spanning the table plane. The seed is whichever world axis is
    least parallel to the normal, so this never degenerates."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    seed = np.eye(3)[int(np.argmin(np.abs(n)))]
    a = np.cross(n, seed)
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    return a, b


def cluster_candidates(vertices, normal, d, board_origin, band_m, radius_m,
                       eps_m=0.008, min_points=30, top_k=6):
    """Candidate object blobs, largest first, each with the measurements needed to judge it
    against the operator's ruler."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    v = np.asarray(vertices, dtype=float)

    height = v @ n + d
    radial = np.linalg.norm(v - np.asarray(board_origin, dtype=float), axis=1)
    keep = (height > band_m[0]) & (height < band_m[1]) & (radial < radius_m)
    pts = v[keep]
    if len(pts) < min_points:
        raise SystemExit(f'only {len(pts)} points in band -- widen --band-mm or --radius-mm')

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    labels = np.asarray(pcd.cluster_dbscan(eps=eps_m, min_points=min_points))
    if labels.max() < 0:
        raise SystemExit('no cluster found -- loosen --eps-mm')

    sizes = sorted(((int((labels == k).sum()), int(k)) for k in range(labels.max() + 1)),
                   reverse=True)
    a, b = in_plane_axes(n)

    out = []
    for size, k in sizes[:top_k]:
        cp = pts[labels == k]
        centre = cp.mean(axis=0)
        h = cp @ n + d
        local = np.stack([(cp - centre) @ a, (cp - centre) @ b], axis=1)
        out.append({
            'cluster': k,
            'n_points': size,
            'centre_world_m': centre.tolist(),
            'height_above_table_mm': [round(float(h.min()) * 1e3, 1),
                                      round(float(h.max()) * 1e3, 1)],
            'in_plane_extent_mm': [round(float(np.ptp(local[:, 0])) * 1e3, 1),
                                   round(float(np.ptp(local[:, 1])) * 1e3, 1)],
            'dist_from_board_origin_mm': round(
                float(np.linalg.norm(centre - np.asarray(board_origin, dtype=float))) * 1e3, 1),
        })
    return out, len(pts)


def segment_center(centre_world, normal, d, object_height_m):
    """Drop the cluster centroid onto the table plane, then raise half the object height.

    The centroid of a scanned shell is biased toward whichever faces the scan saw best, which
    is rarely the body centre. Dropping and re-raising uses the one dimension we actually
    know -- the operator's ruler -- instead of trusting the scan's own vertical balance.
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    c = np.asarray(centre_world, dtype=float)
    dropped = c - n * float(c @ n + d)
    return dropped + n * (object_height_m / 2.0)


def project_to_cameras(point_world, session_dir):
    """Pixel coordinates of a world point in every camera, with each camera's image size.

    The world frame is the first serial's camera frame (that is what
    `rig_fusion.build_world_transforms` sets up), so world->cam is the inverse of the stored
    cam->world rigid transform. Distortion is applied -- these are real lenses and the object
    sits well off-axis in at least one view.
    """
    import sys
    import cv2
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 '..', 'rig_tracking'))
    import rig_fusion as rf

    meta = json.load(open(os.path.join(session_dir, 'camera_meta.json')))
    serials = [k for k in meta if k not in
               ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]
    transforms = rf.build_world_transforms(
        rf.parse_fitted_extrinsics(meta['fitted_extrinsics']), serials[0], serials)

    X = np.asarray(point_world, dtype=float).reshape(3)
    out = {}
    for serial in serials:
        R, t = transforms[serial]
        cam = np.asarray(R).T @ (X - np.asarray(t).ravel())
        if cam[2] <= 0:
            out[serial] = {'uv': None, 'behind_camera': True,
                           'image_size': meta[serial]['image_size']}
            continue
        # `color_intrinsics` is stored as a 3x3 matrix (not an fx/fy/ppx/ppy dict -- that is
        # the shape `depth_intrinsics` uses, and mixing them up is a silent TypeError).
        K = np.asarray(meta[serial]['color_intrinsics'], dtype=float).reshape(3, 3)
        dist = np.asarray(meta[serial]['dist_coeffs'], dtype=float).ravel()
        uv, _ = cv2.projectPoints(cam.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
        out[serial] = {'uv': [round(float(uv[0, 0, 0]), 1), round(float(uv[0, 0, 1]), 1)],
                       'behind_camera': False,
                       'image_size': meta[serial]['image_size']}
    return out


def bbox_contains(bbox, uv, pad_px=0.0):
    if bbox is None or uv is None:
        return False
    x, y, w, h = bbox
    return (x - pad_px <= uv[0] <= x + w + pad_px) and (y - pad_px <= uv[1] <= y + h + pad_px)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world-mesh', required=True)
    ap.add_argument('--table-plane', required=True)
    ap.add_argument('--from-depth-session', default=None,
                    help='Cluster the session DEPTH cloud instead of the scan vertices. '
                         'Depth is ~5x denser than a Polycam mesh around a small object, so '
                         'DBSCAN can use an eps tight enough to separate the object from '
                         'nearby rails -- on CheeseBlock the scan needed 8 mm to connect at '
                         'all, which also bridged the block into a 124x242 mm rail. Depth '
                         'also takes no part in the board-corner fit, so it is independent.')
    ap.add_argument('--depth-stride', type=int, default=10)
    ap.add_argument('--object-height-mm', type=float, required=True,
                    help="Operator's rulered height; sets the band and the raise.")
    ap.add_argument('--band-mm', type=float, nargs=2, default=None,
                    help='Height band above the table. Default: 10 mm to 1.3x the object.')
    ap.add_argument('--radius-mm', type=float, default=300.0)
    ap.add_argument('--eps-mm', type=float, default=8.0)
    ap.add_argument('--min-points', type=int, default=30)
    ap.add_argument('--check-aim-stills', nargs=2, metavar=('DIR', 'LABEL'), default=None,
                    help='Resolve the cluster by PROJECTION against the object bboxes '
                         'check_aim.py already found. This is the decisive test -- the '
                         'largest cluster is NOT reliable (on CheeseBlock it was the frame '
                         'rails, 481x504 mm).')
    ap.add_argument('--projection-session', default=None,
                    help='Session supplying intrinsics/extrinsics for --check-aim-stills. '
                         'Defaults to --from-depth-session.')
    ap.add_argument('--obj-min-saturation', type=int, default=None,
                    help='Object-blob threshold for the bboxes; match what check_aim used.')
    ap.add_argument('--bbox-pad-px', type=float, default=0.0)
    ap.add_argument('--cluster', type=int, default=None,
                    help='Force a specific cluster id instead of taking the largest.')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    if args.projection_session is None:
        args.projection_session = args.from_depth_session
    if args.check_aim_stills and args.projection_session is None:
        ap.error('--check-aim-stills needs --projection-session (or --from-depth-session)')

    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 '..', 'rig_tracking'))
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 '..', 'capture_gates'))
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

    plane = json.load(open(args.table_plane))
    n = np.asarray(plane['normal'], dtype=float)
    d = float(plane['d'])
    board_origin = np.asarray(plane['point'], dtype=float)

    band = (0.010, args.object_height_mm * 1.3e-3) if args.band_mm is None else \
        (args.band_mm[0] * 1e-3, args.band_mm[1] * 1e-3)

    if args.from_depth_session:
        import _common as c
        v = c.depth_cloud(args.from_depth_session, stride=args.depth_stride)
        print(f'depth points: {len(v)}  (independent of the board-corner fit)')
    else:
        mesh = o3d.io.read_triangle_mesh(args.world_mesh)
        v = np.asarray(mesh.vertices)
        print(f'scan vertices: {len(v)}')

    results, n_band = cluster_candidates(
        v, n, d, board_origin, band, args.radius_mm * 1e-3,
        eps_m=args.eps_mm * 1e-3, min_points=args.min_points)
    print(f'in band {band[0]*1e3:.0f}-{band[1]*1e3:.0f} mm above table, '
          f'within {args.radius_mm:.0f} mm of board: {n_band} pts')

    print()
    print(f'{"cl":>3} {"pts":>7} {"height mm":>16} {"in-plane mm":>18} {"from board mm":>14}')
    for r in results:
        hh = f'{r["height_above_table_mm"][0]}..{r["height_above_table_mm"][1]}'
        ee = f'{r["in_plane_extent_mm"][0]} x {r["in_plane_extent_mm"][1]}'
        print(f'{r["cluster"]:>3} {r["n_points"]:>7} {hh:>16} {ee:>18} '
              f'{r["dist_from_board_origin_mm"]:>14}')

    if args.check_aim_stills:
        import cv2
        from check_aim import object_coverage
        stills_dir, label = args.check_aim_stills
        meta = json.load(open(os.path.join(args.projection_session, 'camera_meta.json')))
        serials = [k for k in meta if k not in
                   ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]

        bboxes = {}
        for serial in serials:
            bgr = cv2.imread(os.path.join(stills_dir, f'{label}_{serial}.png'))
            if bgr is None:
                raise SystemExit(f'missing still for {serial} in {stills_dir} ({label})')
            kw = {} if args.obj_min_saturation is None else \
                {'min_saturation': args.obj_min_saturation}
            bboxes[serial] = object_coverage(bgr, **kw).get('bbox')
            if bboxes[serial] is None:
                raise SystemExit(
                    f'no object blob in {label}_{serial}.png -- lower --obj-min-saturation '
                    'and confirm the box lands on the object in the overlay PNG')

        print('\nprojection test -- the right cluster lands inside the object bbox that '
              "check_aim already found, in EVERY view (bboxes: "
              + ', '.join(f'{s[-6:]}={bboxes[s]}' for s in serials) + ')')
        print(f'{"cl":>3} {"in bbox":>9}   per-camera projected uv')
        for r in results:
            probe = segment_center(r['centre_world_m'], n, d, args.object_height_mm * 1e-3)
            proj = project_to_cameras(probe, args.projection_session)
            hits, n_in = [], 0
            for serial in serials:
                uv = proj[serial]['uv']
                ok = bbox_contains(bboxes[serial], uv, pad_px=args.bbox_pad_px)
                n_in += int(ok)
                shown = '--' if uv is None else f'({uv[0]:.0f},{uv[1]:.0f})'
                hits.append(f'{serial[-6:]}:{"IN " if ok else "out"}{shown}')
            r['n_cameras_in_bbox'] = n_in
            r['projected_uv'] = {s: proj[s]['uv'] for s in serials}
            print(f'{r["cluster"]:>3} {n_in:>6}/{len(serials)}   ' + '  '.join(hits))

        winners = [r for r in results if r.get('n_cameras_in_bbox', 0) == len(bboxes)]
        if len(winners) == 1:
            print(f'\nresolved by projection: cluster {winners[0]["cluster"]}')
            results = winners + [r for r in results if r is not winners[0]]
        elif not winners:
            print('\nNO cluster projects into every bbox -- widen --bbox-pad-px or re-check '
                  'the band; do NOT fall back to the largest cluster')
        else:
            print(f'\n{len(winners)} clusters project into every bbox -- ambiguous, pick by '
                  'extent against the operator ruler')

    if args.cluster is not None:
        picked = [r for r in results if r['cluster'] == args.cluster]
        if not picked:
            raise SystemExit(f'--cluster {args.cluster} not among {[r["cluster"] for r in results]}')
        results = picked + [r for r in results if r is not picked[0]]

    best = results[0]
    centre = segment_center(best['centre_world_m'], n, d, args.object_height_mm * 1e-3)
    out = {
        'center_world_m': centre.tolist(),
        'largest_cluster': best,
        'all_clusters': results,
        '_method': (f'largest DBSCAN cluster of registered-scan vertices '
                    f'{band[0]*1e3:.0f}-{band[1]*1e3:.0f} mm above the table plane and within '
                    f'{args.radius_mm:.0f} mm of the board origin, dropped to the table plane '
                    f'and raised {args.object_height_mm/2:.1f} mm (half the rulered height)'),
        '_operator_ruler_height_mm': args.object_height_mm,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    json.dump(out, open(args.output, 'w'), indent=2)
    print(f'\ncenter for segment_plush: {centre[0]:.6f} {centre[1]:.6f} {centre[2]:.6f}')
    print('check the chosen cluster against the operator ruler before using it; if two '
          'clusters are both credible, resolve by projecting into the cameras')
    print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
