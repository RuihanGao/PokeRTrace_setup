"""Phase 8.6: the mirror-flip acceptance check for a scan->world registration.

**Nothing else in the pipeline can catch this.** `mesh_align.match_tag_groups_to_world`
matches hand-picked corner groups to world tag poses using pairwise centroid
distances only, and a rectangle's four corner labellings (identity, 180 deg
in-plane rotation, and the *two reflections*) preserve every pairwise distance
exactly. On 2026-08-25 the mirrored labelling scored slightly *better* on
residuals and produced a registration that Step 6A/6B both reported as
excellent while the scene was reflected through the table plane. Those metrics
are structurally blind to it: a reflection maps the board onto itself, so board
corner alignment and board reprojection are unchanged.

The only signal that distinguishes them is an **off-plane landmark** -- the
cameras are above the table, and a reflection through the table plane puts them
below it. Hence the standing requirement that the Polycam scan include at least
one camera-on-a-pole.

Two checks are run, weakest-but-sufficient first:

1. **Signed distance** of the scan's tall structures from the fitted table
   plane, signed toward the real camera positions. Must be positive. (C9:
   +0.33 m after the fix, -0.38 m before.)
2. **Landmark proximity**: each real camera's world position should have some
   registered scan geometry near it, because the scan contains the physical
   cameras and poles. This is strictly stronger than the sign test -- it would
   also catch a 180 deg in-plane rotation, which the sign test cannot, since
   that keeps every camera above the table.

The camera positions are read from the session's own frozen `camera_meta.json`,
not from the live extrinsics file, matching every other consumer.

Usage:
    python3 scripts/scene_mesh/check_registration_flip.py \\
        --session scripts/rig_tracking/data/<session> \\
        --mesh-alignment mesh_alignment_coarse_<tag>.json \\
        --mesh data/meshes/<scan>/<scan>.obj \\
        --output logs/<date>/registration_flip_check.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                                'rig_tracking'))


def fit_plane(points):
    """Least-squares plane through >=3 points: returns (unit normal, centroid).

    The normal's *sign* is arbitrary here by construction (an SVD null vector
    is defined only up to sign) -- an unsigned normal silently picked backwards
    is a bug this project has already hit once, in `segment_plush`. Callers
    must orient it explicitly; `orient_normal_toward` exists for that.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError(f"need >= 3 points to fit a plane, got {len(points)}")
    centroid = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - centroid)
    normal = vh[-1]
    return normal / np.linalg.norm(normal), centroid


def orient_normal_toward(normal, centroid, reference_points):
    """Flip `normal` so the reference points lie on its positive side."""
    offsets = np.asarray(reference_points, dtype=np.float64) - centroid
    if float(np.sum(offsets @ normal)) < 0.0:
        return -normal
    return normal


def signed_distances(points, normal, centroid):
    return (np.asarray(points, dtype=np.float64) - centroid) @ normal


def camera_world_positions(camera_meta, world_serial=None):
    """{serial: world position} from a session's frozen fitted_extrinsics.

    World frame is the `world_serial` camera's optical frame, so that camera
    sits at the origin by definition -- which is why it alone is useless as a
    flip landmark and the others matter.
    """
    from rig_fusion import build_world_transforms

    edges = {}
    for key, value in camera_meta['fitted_extrinsics'].items():
        src, dst = key.split('->')
        edges[(src, dst)] = (np.asarray(value['R'], dtype=np.float64),
                             np.asarray(value['t'], dtype=np.float64))
    serials = sorted({s for pair in edges for s in pair})
    if world_serial is None:
        world_serial = serials[0]
    transforms = build_world_transforms(edges, world_serial, serials)
    return {serial: np.asarray(t, dtype=np.float64).reshape(3)
            for serial, (_, t) in transforms.items()}


def apply_similarity(points, s, R, t):
    """s * R @ p + t, i.e. mesh coords -> world coords (mesh_align's convention)."""
    points = np.asarray(points, dtype=np.float64)
    return (s * (np.asarray(R, dtype=np.float64) @ points.T)).T + np.asarray(t)


def off_plane_split(points_world, normal, centroid, min_height=0.25):
    """Split the scan into geometry well above vs well below the table plane.

    The sign test deliberately compares *populations*, not a single extreme
    point. A lone extreme is fragile in both directions: after a reflection the
    tabletop itself still sits at exactly 0, so "the highest point" degenerates
    to 0 rather than going negative; and a single stray reconstruction spike
    would decide the verdict on its own.

    **Caveat worth knowing:** this assumes the scan captured much more
    structure above the table (poles, cameras) than below it. That holds for
    this project's Polycam captures, which stop at the tabletop and contain
    essentially no floor (measured 2026-10-11: 1 858 vertices below the plane,
    spanning 1.5 cm, against ~18 000 above 0.25 m). A scan that swept the floor
    too could make this test report a conservative false FAIL -- in which case
    the landmark-proximity check below is the one to trust, since it is
    decisive on its own.
    """
    heights = signed_distances(points_world, normal, centroid)
    above = points_world[heights >= min_height]
    below = points_world[heights <= -min_height]
    return above, below, heights


def nearest_scan_distance(points_world, targets):
    """For each target, the distance to the closest registered scan point."""
    points_world = np.asarray(points_world, dtype=np.float64)
    out = {}
    for name, target in targets.items():
        d = np.linalg.norm(points_world - np.asarray(target, dtype=np.float64), axis=1)
        out[name] = float(d.min())
    return out


def registration_agreement(points_world, reference_points_world, max_points=20000):
    """One-sided nearest-neighbour distances from `points_world` to a reference.

    Used when a scan does not contain a camera landmark, so the proximity check
    cannot run: register a *second*, already-verified scan of the same static
    scene and ask whether the two registrations put the shared geometry in the
    same place.

    **The reference must itself have passed the landmark check** -- this test
    inherits its verification, it does not create any.

    Feed it the *above-table* points only. Comparing board geometry would be
    worthless here: a reflection through the table plane maps the board onto
    itself, so the board agrees perfectly in both the right and the mirrored
    registration. The plush and poles are what move.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points_world, dtype=np.float64)
    reference = np.asarray(reference_points_world, dtype=np.float64)
    if len(points) == 0 or len(reference) == 0:
        return None
    if len(points) > max_points:  # deterministic stride, never random
        points = points[::int(np.ceil(len(points) / max_points))]
    distances, _ = cKDTree(reference).query(points)
    return {
        'n_points': int(len(points)),
        'n_reference_points': int(len(reference)),
        'median_m': float(np.median(distances)),
        'mean_m': float(np.mean(distances)),
        'p90_m': float(np.percentile(distances, 90)),
        'max_m': float(np.max(distances)),
    }


def evaluate(points_world, board_corners_world, camera_positions,
             min_height=0.25, landmark_tol_m=0.15,
             reference_points_world=None, agreement_tol_m=0.01):
    """Run the checks; returns a verdict dict. Pure, so it is directly testable.

    Overall pass needs the sign check **and** at least one independent
    off-plane check: either camera-landmark proximity, or agreement with a
    previously verified registration of the same scene. Either alone rules out
    both a reflection and an in-plane rotation; requiring both would reject a
    perfectly good scan that simply did not frame a camera."""
    normal, centroid = fit_plane(board_corners_world)
    normal = orient_normal_toward(normal, centroid,
                                  np.array(list(camera_positions.values())))

    camera_heights = {s: float(signed_distances(p[None, :], normal, centroid)[0])
                      for s, p in camera_positions.items()}

    above, below, heights = off_plane_split(points_world, normal, centroid, min_height)

    # Camera at the world origin is trivially "in" the scan region; exclude it
    # from the proximity test, where it carries no information.
    informative = {s: p for s, p in camera_positions.items()
                   if np.linalg.norm(p) > 1e-9}
    proximity = (nearest_scan_distance(above, informative)
                 if len(above) and informative else {})

    agreement = None
    if reference_points_world is not None:
        reference_above, _, _ = off_plane_split(
            np.asarray(reference_points_world, dtype=np.float64),
            normal, centroid, min_height)
        agreement = registration_agreement(above, reference_above)

    sign_ok = len(above) > 0 and len(above) > len(below)
    proximity_ok = bool(proximity) and all(d <= landmark_tol_m
                                           for d in proximity.values())
    agreement_ok = agreement is not None and agreement['median_m'] <= agreement_tol_m
    return {
        'table_plane_normal': normal.tolist(),
        'table_plane_centroid': centroid.tolist(),
        'camera_heights_above_table_m': camera_heights,
        'min_height_m': min_height,
        'points_above_plane': int(len(above)),
        'points_below_plane': int(len(below)),
        'scan_extent_above_m': float(heights.max()),
        'scan_extent_below_m': float(heights.min()),
        'nearest_scan_point_to_camera_m': proximity,
        'landmark_tolerance_m': landmark_tol_m,
        'sign_check_pass': bool(sign_ok),
        'landmark_check_pass': proximity_ok,
        'reference_agreement': agreement,
        'agreement_tolerance_m': agreement_tol_m,
        'agreement_check_pass': bool(agreement_ok),
        'agreement_check_available': agreement is not None,
        'pass': bool(sign_ok and (proximity_ok or agreement_ok)),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--session', required=True)
    parser.add_argument('--mesh-alignment', required=True)
    parser.add_argument('--mesh', required=True)
    parser.add_argument('--world-serial', default=None,
                        help='Camera whose optical frame is the world frame. '
                             'Defaults to the lowest serial, matching rig_fusion.')
    parser.add_argument('--min-height', type=float, default=0.25,
                        help='Metres above the table plane that counts as a '
                             'pole/camera landmark rather than clutter.')
    parser.add_argument('--landmark-tol', type=float, default=0.15,
                        help='How close registered scan geometry must come to '
                             'each real camera position.')
    parser.add_argument('--reference-mesh', default=None,
                        help='A second scan of the same static scene whose own '
                             'registration already PASSED the landmark check. Use '
                             'when this scan contains no camera to point at. '
                             'Requires --reference-alignment.')
    parser.add_argument('--reference-alignment', default=None,
                        help="The reference scan's mesh_alignment JSON.")
    parser.add_argument('--agreement-tol', type=float, default=0.01,
                        help='Median nearest-neighbour distance (m) allowed between '
                             "this registration's above-table geometry and the "
                             "reference's.")
    parser.add_argument('--output', default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    import open3d as o3d

    with open(args.mesh_alignment) as f:
        alignment = json.load(f)
    with open(os.path.join(args.session, 'camera_meta.json')) as f:
        camera_meta = json.load(f)

    cameras = camera_world_positions(camera_meta, args.world_serial)

    mesh = o3d.io.read_triangle_mesh(args.mesh)
    verts = np.asarray(mesh.vertices)
    if len(verts) == 0:
        raise SystemExit(f"No vertices read from {args.mesh}")
    points_world = apply_similarity(verts, alignment['s'], alignment['R'],
                                    alignment['t'])

    board = np.vstack([apply_similarity(np.asarray(c), alignment['s'],
                                        alignment['R'], alignment['t'])
                       for c in alignment['matched_corners_P'].values()])

    reference_points = None
    if bool(args.reference_mesh) != bool(args.reference_alignment):
        raise SystemExit("--reference-mesh and --reference-alignment go together.")
    if args.reference_mesh:
        with open(args.reference_alignment) as f:
            reference_alignment = json.load(f)
        reference_mesh = o3d.io.read_triangle_mesh(args.reference_mesh)
        reference_points = apply_similarity(np.asarray(reference_mesh.vertices),
                                            reference_alignment['s'],
                                            reference_alignment['R'],
                                            reference_alignment['t'])
        print(f"Reference scan: {args.reference_mesh} "
              f"({len(reference_points)} vertices)\n"
              "  NOTE: this check inherits the reference's verification -- it is "
              "only meaningful if that\n        registration itself passed the "
              "camera-landmark check.")

    result = evaluate(points_world, board, cameras,
                      min_height=args.min_height, landmark_tol_m=args.landmark_tol,
                      reference_points_world=reference_points,
                      agreement_tol_m=args.agreement_tol)
    result['mesh'] = args.mesh
    result['session'] = args.session
    result['mesh_alignment'] = args.mesh_alignment

    print("Table plane fitted from the 16 registered board corners.")
    print("Camera height above the table plane (must be positive -- these "
          "define the plane's positive side):")
    for serial, h in sorted(result['camera_heights_above_table_m'].items()):
        print(f"  {serial}: {h:+.3f} m")
    print(f"\n[1] Signed-distance check: registered scan geometry beyond "
          f"{args.min_height:.2f} m from the table plane")
    print(f"    above (camera side): {result['points_above_plane']} points, "
          f"reaching {result['scan_extent_above_m']:+.3f} m")
    print(f"    below:               {result['points_below_plane']} points, "
          f"reaching {result['scan_extent_below_m']:+.3f} m")
    print(f"    -> {'PASS' if result['sign_check_pass'] else 'FAIL (MIRRORED)'}")
    print("\n[2] Landmark-proximity check: distance from each real camera "
          "position to the nearest registered scan point above the table")
    for serial, d in sorted(result['nearest_scan_point_to_camera_m'].items()):
        verdict = 'ok' if d <= args.landmark_tol else 'TOO FAR'
        print(f"  {serial}: {d:.3f} m  {verdict}")
    if not result['nearest_scan_point_to_camera_m']:
        print("  (no informative cameras -- only the world-origin camera)")
    print(f"    -> {'PASS' if result['landmark_check_pass'] else 'FAIL'}")

    if result['agreement_check_available']:
        a = result['reference_agreement']
        print("\n[3] Reference-agreement check: nearest-neighbour distance from this "
              "registration's\n    above-table geometry to a previously verified "
              "registration of the same scene")
        print(f"  {a['n_points']} points vs {a['n_reference_points']} reference: "
              f"median {a['median_m'] * 1000:.1f} mm, mean {a['mean_m'] * 1000:.1f}, "
              f"p90 {a['p90_m'] * 1000:.1f}, max {a['max_m'] * 1000:.1f}")
        print(f"    -> {'PASS' if result['agreement_check_pass'] else 'FAIL'} "
              f"(tolerance {args.agreement_tol * 1000:.0f} mm median)")

    print(f"\nOVERALL: {'PASS' if result['pass'] else 'FAIL'}"
          "   [sign AND (landmark OR reference-agreement)]")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Saved to {args.output}")
    raise SystemExit(0 if result['pass'] else 1)


if __name__ == '__main__':
    main()
