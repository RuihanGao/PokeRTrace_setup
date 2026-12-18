"""Phase 3's three acceptance checks for a `mesh_alignment.json` produced by
`mesh_align.py fine` (plan Track C8): scale ~= 1.00 +/- 0.02; median
point-to-mesh distance of the cropped fused depth cloud < 5mm, reported per
camera; silhouette overlap in all 3 camera views (rendered + saved for visual
inspection, not itself a numeric pass/fail -- the plan asks for an overlay a
human looks at, not a metric).

Reuses mesh_align.py's already-tested pieces (fused_world_depth_cloud_by_camera,
crop_to_object, fit_table_plane, apply_similarity) rather than new fitting/
cropping code -- this module only adds the acceptance-check math itself
(scale/distance thresholds) and the silhouette render/overlay, neither of
which existed before C8.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import open3d as o3d

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_fusion as rf

import mesh_align as ma
import mesh_scene as ms


def check_scale(s, tolerance=0.02):
    """Phase 3 check 1: recovered scale ~= 1.00 +/- `tolerance`."""
    delta = abs(float(s) - 1.0)
    return {'scale': float(s), 'tolerance': float(tolerance), 'delta': delta,
            'passed': delta <= tolerance}


def median_point_to_mesh_distance(query_points, mesh_points):
    """Median nearest-neighbor distance from `query_points` to `mesh_points`
    (a dense point sample of the mesh -- its own vertices are dense enough on
    this PolyCam scan, ~300k of them, to stand in for true point-to-surface
    distance without needing a separate closest-point-on-triangle routine).
    Uses Open3D's legacy `PointCloud.compute_point_cloud_distance` (KDTree-
    backed nearest neighbor, not the ray-triangle code in mesh_align.py --
    that's for a single ray's mesh hit, this is nearest-point for a whole
    cloud) rather than an O(N*M) numpy loop. Raises ValueError on an empty
    query set."""
    query_points = np.asarray(query_points, dtype=np.float64)
    mesh_points = np.asarray(mesh_points, dtype=np.float64)
    if len(query_points) == 0:
        raise ValueError("median_point_to_mesh_distance: query_points is empty")
    if len(mesh_points) == 0:
        raise ValueError("median_point_to_mesh_distance: mesh_points is empty")

    query_pc = o3d.geometry.PointCloud()
    query_pc.points = o3d.utility.Vector3dVector(query_points)
    mesh_pc = o3d.geometry.PointCloud()
    mesh_pc.points = o3d.utility.Vector3dVector(mesh_points)

    distances = np.asarray(query_pc.compute_point_cloud_distance(mesh_pc))
    return float(np.median(distances))


def check_median_distance(median_m, threshold_m=0.005):
    """Phase 3 check 2's pass/fail against an already-computed median
    distance (kept separate from `median_point_to_mesh_distance` so the
    per-camera breakdown and the overall figure share one threshold check
    without recomputing the (slow, KDTree-backed) distance twice)."""
    return {'median_m': float(median_m), 'threshold_m': float(threshold_m),
            'passed': float(median_m) <= float(threshold_m)}


def render_mesh_silhouette(mesh_points_world, triangles, camera_matrix, dist_coeffs,
                            R_cam_world, t_cam_world, image_shape):
    """Rasterize a closed mesh's silhouette into a binary mask by filling
    every triangle's 2D projection (`cv2.fillPoly`, one call for all
    triangles at once). Correct for an opaque closed mesh regardless of
    triangle winding/front-vs-back-facing: any triangle's projected
    footprint, front or back, already lies within the true silhouette, so
    unioning all of them (rather than doing real z-buffered rendering) gives
    the same outline. Triangles with any vertex behind the camera (z <= 0 in
    the camera frame) are dropped rather than projected through the
    singularity at the image plane."""
    mesh_points_world = np.asarray(mesh_points_world, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    R_cam_world = np.asarray(R_cam_world, dtype=np.float64)
    t_cam_world = np.asarray(t_cam_world, dtype=np.float64)

    points_cam = (R_cam_world @ mesh_points_world.T).T + t_cam_world
    in_front = points_cam[:, 2] > 1e-6

    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    valid_tris = in_front[triangles].all(axis=1)
    if not np.any(valid_tris):
        return mask

    rvec, _ = cv2.Rodrigues(R_cam_world)
    projected, _ = cv2.projectPoints(mesh_points_world, rvec, t_cam_world,
                                      camera_matrix, dist_coeffs)
    projected = projected.reshape(-1, 2)

    polys = [np.round(projected[tri]).astype(np.int32) for tri in triangles[valid_tris]]
    cv2.fillPoly(mask, polys, 255)
    return mask


def overlay_silhouette_on_image(image_bgr, mask, color=(0, 255, 0), thickness=2):
    """Draw `mask`'s outer contour(s) onto a copy of `image_bgr` -- Phase 3
    check 3's visual overlay (mesh outline should sit on the real object),
    left for a human to judge rather than scored numerically."""
    overlaid = np.array(image_bgr, copy=True)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlaid, contours, -1, color, thickness)
    return overlaid


def run_checks(session_dir, mesh_path, alignment, scale_tolerance=0.02,
                median_threshold_m=0.005, crop_radius=0.4, output_dir=None):
    """End-to-end C8: load the mesh + session, apply `alignment`'s (s, R, t)
    to place the mesh in world frame, then run all three Phase 3 checks.
    Not unit-tested directly (file I/O + Open3D orchestration of already-
    tested pieces) -- same convention as mesh_align.py's
    `fine_align_from_session`/`board_tag_world_corners`, exercised against
    the real C4 capture instead."""
    s, R, t = float(alignment['s']), np.array(alignment['R']), np.array(alignment['t'])
    verts, tris = ms.load_mesh_m(mesh_path)
    mesh_points_world = ma.apply_similarity(verts, s, R, t)

    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    serials = [k for k in camera_meta.keys()
               if k not in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]
    edges = rf.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world_transforms = rf.build_world_transforms(edges, serials[0], serials)

    plane_point = np.array(alignment.get('plane_point')) if alignment.get('plane_point') else None
    plane_normal = np.array(alignment.get('plane_normal')) if alignment.get('plane_normal') else None
    if plane_point is None or plane_normal is None:
        # `fit_table_plane` picks an arbitrary sign without a `reference_normal` (SVD
        # normals have no canonical direction) -- use the joint grid pose's own Z axis,
        # the same convention `fine_align_from_session` already uses/validates, instead
        # of the unsigned `board_tag_world_corners(robust=True)` fit this used to call.
        # Confirmed 2026-08-28 against the real c4_static_registration_final_20260824
        # session: the unsigned fit came out backwards (selected a board-like sheet
        # instead of the object side) until pinned down this way.
        world_corners_by_tag, joint_pose = ma.board_tag_world_corners_from_joint_pose(session_dir)
        plane_point, plane_normal = ma.fit_table_plane(
            world_corners_by_tag, reference_normal=joint_pose['R'][:, 2])

    mesh_centroid_world = mesh_points_world.mean(axis=0)

    scale_check = check_scale(s, tolerance=scale_tolerance)

    points_by_camera = ma.fused_world_depth_cloud_by_camera(
        session_dir, camera_meta, world_transforms)
    cropped_by_camera = {
        serial: ma.crop_to_object(points, plane_point, plane_normal,
                                   mesh_centroid_world, crop_radius)
        for serial, points in points_by_camera.items()}

    per_camera_distance = {}
    for serial, points in cropped_by_camera.items():
        if len(points) == 0:
            per_camera_distance[serial] = None
            continue
        median_m = median_point_to_mesh_distance(points, mesh_points_world)
        per_camera_distance[serial] = check_median_distance(median_m, median_threshold_m)

    all_cropped = np.concatenate([p for p in cropped_by_camera.values() if len(p) > 0], axis=0)
    overall_median_m = median_point_to_mesh_distance(all_cropped, mesh_points_world)
    overall_distance_check = check_median_distance(overall_median_m, median_threshold_m)

    manifest_path = os.path.join(session_dir, 'manifest.jsonl')
    with open(manifest_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]

    silhouette_paths = {}
    for serial in serials:
        image = None
        for row in rows:
            rel_path = row['image_paths'].get(serial)
            if not rel_path:
                continue
            candidate = cv2.imread(os.path.join(session_dir, rel_path))
            # Skip near-black frames (camera exposure/warm-up ramp-up at session
            # start, e.g. C4's first ~3-4 frames per camera) rather than overlay
            # a silhouette onto an unusable black image.
            if candidate is not None and candidate.mean() > 5.0:
                image = candidate
                break
        if image is None:
            continue
        calib = camera_meta[serial]
        camera_matrix = np.array(calib['color_intrinsics'])
        dist_coeffs = np.array(calib['dist_coeffs'])
        R_world_cam, t_world_cam = world_transforms[serial]
        _, R_cam_world, t_cam_world = ma.invert_similarity(1.0, R_world_cam, t_world_cam)
        height, width = calib['image_size'][1], calib['image_size'][0]

        mask = render_mesh_silhouette(mesh_points_world, tris, camera_matrix, dist_coeffs,
                                       R_cam_world, t_cam_world, (height, width))
        overlaid = overlay_silhouette_on_image(image, mask)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            out_path = os.path.join(output_dir, f'c8_silhouette_{serial}.png')
            cv2.imwrite(out_path, overlaid)
            silhouette_paths[serial] = out_path

    return {
        'scale_check': scale_check,
        'median_distance_check_overall': overall_distance_check,
        'median_distance_check_per_camera': per_camera_distance,
        'silhouette_paths': silhouette_paths,
        'crop_radius_m': crop_radius,
        'num_points_per_camera': {s: int(len(p)) for s, p in cropped_by_camera.items()},
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="C8: Phase 3's three acceptance checks against a mesh_alignment.json "
                    "written by `mesh_align.py fine`.")
    parser.add_argument('--session', required=True, type=str)
    parser.add_argument('--mesh', required=True, type=str)
    parser.add_argument('--alignment', required=True, type=str,
                         help='mesh_alignment.json written by `mesh_align.py fine`.')
    parser.add_argument('--scale-tolerance', default=0.02, type=float)
    parser.add_argument('--median-threshold-mm', default=5.0, type=float)
    parser.add_argument('--crop-radius', default=0.4, type=float,
                         help='Metres from the aligned mesh centroid to keep of the fused '
                              'depth cloud (default matches mesh_align.py fine\'s own default).')
    parser.add_argument('--output-dir', default=None, type=str,
                         help='Where to save silhouette-overlay renders (one per camera).')
    parser.add_argument('--output', default=None, type=str,
                         help='Optional path to save the full check result as JSON.')
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.alignment) as f:
        alignment = json.load(f)

    result = run_checks(args.session, args.mesh, alignment,
                         scale_tolerance=args.scale_tolerance,
                         median_threshold_m=args.median_threshold_mm / 1000.0,
                         crop_radius=args.crop_radius, output_dir=args.output_dir)

    sc = result['scale_check']
    print(f"Check 1 (scale): s={sc['scale']:.4f}, |s-1|={sc['delta']:.4f} "
          f"vs tolerance {sc['tolerance']:.4f} -> {'PASS' if sc['passed'] else 'FAIL'}")

    dc = result['median_distance_check_overall']
    print(f"Check 2 (median point-to-mesh distance, overall): "
          f"{dc['median_m']*1000:.2f}mm vs threshold {dc['threshold_m']*1000:.2f}mm "
          f"-> {'PASS' if dc['passed'] else 'FAIL'}")
    for serial, per_cam in result['median_distance_check_per_camera'].items():
        n = result['num_points_per_camera'][serial]
        if per_cam is None:
            print(f"  {serial}: no cropped points (n={n})")
        else:
            print(f"  {serial}: {per_cam['median_m']*1000:.2f}mm (n={n}) "
                  f"-> {'PASS' if per_cam['passed'] else 'FAIL'}")

    if result['silhouette_paths']:
        print("Check 3 (silhouette overlap, visual -- inspect the renders):")
        for serial, path in result['silhouette_paths'].items():
            print(f"  {serial}: {path}")
    else:
        print("Check 3 (silhouette overlap): no renders saved (pass --output-dir)")

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
