"""Phase 8 -- integrated validation: does the tracked contact point land on the
aligned mesh? (_plans/2026-08-19_deformation_capture_pose_refinement_cad.md,
"Phase 8 -- Integrated validation: does the contact point land on the object?")

At every contact-flagged frame, dataset_export.py already logs both
`contact_point_raw` (the tracked tactile point) and `contact_point_snapped`
(that point's nearest neighbor on the registered mesh). The distance between
them is exactly Phase 8's validation metric -- closes CAD accuracy (Phase 1),
mesh alignment (Phase 3), and pose smoothing (Phase 6/7) into one physically-
grounded number, per the plan's own framing.

Sign interpretation: a per-frame signed distance (positive = raw point sits
outside the mesh along the local surface normal, negative = inside) with a
consistent sign and small spread relative to its mean looks like a fixed
axial offset error -- Phase 1's rig_center->tactile_point distance -- and can
be corrected directly in rig_geometry.py's DEFAULT_TACTILE_OFFSET_M. A bias
whose sign/magnitude varies frame-to-frame instead points at R_rig_tactile
(F6, still an unverified identity) or the tag geometry, per the plan's own
"interpret a systematic bias rather than just reporting it" instruction.
"""
import json

import numpy as np
import open3d as o3d


def contact_frames(dataset):
    """[(raw(3,), snapped(3,)), ...] for every frame with contact_flag=True and
    both contact_point_raw/contact_point_snapped present (a contact-flagged
    frame can still have neither, e.g. no mesh_points given to dataset_export,
    or no fused tactile_pose that tick)."""
    pairs = []
    for frame in dataset['frames']:
        if not frame.get('contact_flag'):
            continue
        raw = frame.get('contact_point_raw')
        snapped = frame.get('contact_point_snapped')
        if raw is None or snapped is None:
            continue
        pairs.append((np.asarray(raw, dtype=np.float64), np.asarray(snapped, dtype=np.float64)))
    return pairs


def contact_point_distances_mm(pairs):
    return [1000.0 * float(np.linalg.norm(raw - snapped)) for raw, snapped in pairs]


def summarize_distances(distances_mm, threshold_mm=10.0):
    """Phase 8's acceptance check: median < threshold_mm (default 10mm, the
    plan's own number)."""
    arr = np.asarray(distances_mm, dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("summarize_distances: no contact-flagged frames with both points")
    return {
        'n': int(len(arr)),
        'median_mm': float(np.median(arr)),
        'mean_mm': float(np.mean(arr)),
        'std_mm': float(np.std(arr)),
        'max_mm': float(np.max(arr)),
        'threshold_mm': float(threshold_mm),
        'pass': bool(np.median(arr) < threshold_mm),
    }


def nearest_vertex_normals(points, mesh_verts, mesh_normals):
    """For each row of `points` (N,3), the nearest row of `mesh_verts` (M,3)
    and that vertex's own normal (M,3) -- via Open3D's KDTree, same backend
    dataset_export.snap_point_to_mesh/alignment_check use for their own
    nearest-neighbor queries. Returns (nearest (N,3), normals (N,3))."""
    mesh_verts = np.asarray(mesh_verts, dtype=np.float64)
    mesh_normals = np.asarray(mesh_normals, dtype=np.float64)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(mesh_verts)
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    points = np.asarray(points, dtype=np.float64)
    nearest = np.zeros_like(points)
    normals = np.zeros_like(points)
    for i, p in enumerate(points):
        _, idx, _ = kdtree.search_knn_vector_3d(p, 1)
        nearest[i] = mesh_verts[idx[0]]
        normals[i] = mesh_normals[idx[0]]
    return nearest, normals


def signed_distances_mm(pairs, mesh_verts, mesh_normals):
    """Signed version of contact_point_distances_mm: positive when the raw
    tracked point sits outside the mesh surface along its nearest vertex's
    outward normal, negative when inside. Re-does its own nearest-vertex
    search (rather than reusing contact_point_snapped) so it has the matching
    normal available, not just the matched position."""
    raws = np.array([raw for raw, _snapped in pairs])
    nearest, normals = nearest_vertex_normals(raws, mesh_verts, mesh_normals)
    diffs = raws - nearest
    signed = np.einsum('ij,ij->i', diffs, normals)
    return (1000.0 * signed).tolist()


def interpret_bias(signed_distances_mm, sign_consistency_threshold=0.7):
    """Phase 8's own instruction: interpret a systematic bias, don't just
    report it. `consistent_sign`: at least `sign_consistency_threshold`
    fraction of frames share the same sign -- looks like a fixed axial offset
    (Phase 1's rig_center->tactile_point distance) rather than an orientation-
    varying effect (R_rig_tactile/tag geometry). `suggests_axial_offset_fix`
    additionally requires the mean to dominate over the spread (|mean| >
    std), i.e. a real, fixable constant, not noise that happens to lean one
    way this session."""
    signed = np.asarray(signed_distances_mm, dtype=np.float64)
    frac_positive = float(np.mean(signed > 0))
    consistent_sign = (frac_positive >= sign_consistency_threshold
                        or frac_positive <= 1.0 - sign_consistency_threshold)
    mean_signed = float(np.mean(signed))
    std_signed = float(np.std(signed))
    return {
        'frac_positive': frac_positive,
        'consistent_sign': consistent_sign,
        'mean_signed_mm': mean_signed,
        'std_signed_mm': std_signed,
        'suggests_axial_offset_fix': bool(consistent_sign and abs(mean_signed) > std_signed),
    }


def load_mesh_verts_and_normals(mesh_path, s, R, t):
    """World-frame mesh vertices + per-vertex normals (Open3D-computed,
    triangle-area-weighted) for a mesh transformed by mesh_align.py's (s, R,
    t) similarity -- normals only need the rotation, not scale/translation."""
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    world_verts = (float(s) * (R @ verts.T)).T + np.asarray(t, dtype=np.float64)
    world_normals = (R @ normals.T).T
    return world_verts, world_normals


def run_phase8_check(dataset_path, mesh_path, mesh_alignment_path, threshold_mm=10.0):
    with open(dataset_path) as f:
        dataset = json.load(f)
    with open(mesh_alignment_path) as f:
        alignment = json.load(f)

    pairs = contact_frames(dataset)
    if not pairs:
        raise ValueError(f"run_phase8_check: no contact-flagged frames with both "
                          f"contact_point_raw/snapped in {dataset_path}")

    distances = contact_point_distances_mm(pairs)
    summary = summarize_distances(distances, threshold_mm=threshold_mm)

    world_verts, world_normals = load_mesh_verts_and_normals(
        mesh_path, alignment['s'], alignment['R'], alignment['t'])
    signed = signed_distances_mm(pairs, world_verts, world_normals)
    bias = interpret_bias(signed)

    return {'summary': summary, 'bias': bias, 'distances_mm': distances,
            'signed_distances_mm': signed}


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=str,
                         help='dataset.json written by dataset_export.py, with --mesh given '
                              'so contact_point_snapped is populated.')
    parser.add_argument('--mesh', required=True, type=str)
    parser.add_argument('--mesh-alignment', required=True, type=str)
    parser.add_argument('--threshold-mm', default=10.0, type=float)
    parser.add_argument('--output', default=None, type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    result = run_phase8_check(args.dataset, args.mesh, args.mesh_alignment,
                               threshold_mm=args.threshold_mm)
    summary, bias = result['summary'], result['bias']
    print(f"n={summary['n']} median={summary['median_mm']:.2f}mm "
          f"mean={summary['mean_mm']:.2f}mm std={summary['std_mm']:.2f}mm "
          f"max={summary['max_mm']:.2f}mm vs threshold={summary['threshold_mm']:.1f}mm "
          f"-> {'PASS' if summary['pass'] else 'FAIL'}")
    print(f"signed bias: mean={bias['mean_signed_mm']:.2f}mm std={bias['std_signed_mm']:.2f}mm "
          f"frac_positive={bias['frac_positive']:.2f} "
          f"consistent_sign={bias['consistent_sign']} "
          f"suggests_axial_offset_fix={bias['suggests_axial_offset_fix']}")
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
