"""Segment the plush out of the registered world-frame scan mesh (plan Step 1):
crop a 3D ROI (table plane + radius around the object) out of
`8_19_2026_world.obj`, then keep the largest connected component above that
plane. Reuses `mesh_align.py`'s already-tested table-plane fit/crop pieces
(`fit_table_plane`, `board_tag_world_corners`) rather than re-deriving plane
math, following `alignment_check.py`'s existing fallback pattern for alignment
JSONs (like the `coarse` stage's) that don't carry a `plane_point`/
`plane_normal` of their own.

Manually correcting the table-contact boundary (per the plan) is a follow-up
visual-inspection step on the written output, not automated here.
"""
import argparse
import json
import os
import sys

import numpy as np
import open3d as o3d

sys.path.append(os.path.dirname(__file__))
import mesh_align as ma


def crop_mask(points, plane_point, plane_normal, center, radius):
    """Boolean mask of `points` strictly above the plane (plane_point,
    plane_normal) and within `radius` of `center` -- same formula as
    `mesh_align.crop_to_object`, but returns the mask (not the filtered
    points) so callers can also drop triangles/faces that reference the
    surviving vertices."""
    points = np.asarray(points, dtype=np.float64)
    plane_point = np.asarray(plane_point, dtype=np.float64)
    plane_normal = np.asarray(plane_normal, dtype=np.float64)
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    center = np.asarray(center, dtype=np.float64)

    signed_dist = (points - plane_point) @ plane_normal
    dist_from_center = np.linalg.norm(points - center, axis=1)
    return (signed_dist > 0) & (dist_from_center <= radius)


def _drop_triangles(mesh, triangles_to_remove):
    """`mesh.remove_triangles_by_mask` (Open3D legacy TriangleMesh) doesn't
    touch `triangle_uvs` at all, silently leaving it the wrong length once
    the triangle count changes -- verified against the real
    `8_19_2026_world.obj`: `has_triangle_uvs()` flips to False right after,
    and the texture is lost on write. `triangle_uvs` is packed 3-per-triangle
    in the same order as `triangles`, so filter it by the same mask first."""
    triangles_to_remove = np.asarray(triangles_to_remove)
    keep = ~triangles_to_remove
    has_uvs = len(mesh.triangle_uvs) == 3 * len(mesh.triangles)
    if has_uvs:
        kept_uvs = np.asarray(mesh.triangle_uvs).reshape(-1, 3, 2)[keep].reshape(-1, 2)
    mesh.remove_triangles_by_mask(triangles_to_remove)
    if has_uvs:
        mesh.triangle_uvs = o3d.utility.Vector2dVector(kept_uvs)


def crop_mesh_to_roi(mesh, plane_point, plane_normal, center, radius):
    """Drop every triangle that references a vertex outside the ROI (below
    the table plane, or beyond `radius` of `center`), then drop the
    now-unreferenced vertices. Mutates and returns `mesh`."""
    vertices = np.asarray(mesh.vertices)
    vertex_mask = crop_mask(vertices, plane_point, plane_normal, center, radius)
    triangles = np.asarray(mesh.triangles)
    triangles_to_remove = ~vertex_mask[triangles].all(axis=1)
    _drop_triangles(mesh, triangles_to_remove)
    mesh.remove_unreferenced_vertices()
    return mesh


def weld_duplicate_vertices(mesh, eps=1e-6):
    """Merge vertices closer than `eps`. Mutates and returns `mesh`.

    Needed because `8_19_2026_world.obj`'s OBJ export round-trip (PolyCam ->
    Open3D writer) splits some vertices into exact-duplicate-position copies
    at texture-chart seams, which otherwise makes `cluster_connected_triangles`
    see a single continuous surface as hundreds of spuriously separate
    components: measured 604 components on the real ROI-cropped plush region
    before welding, collapsing to 11 (one covering 96.6% of triangles) at
    eps=1e-6 -- i.e. this is fixing an export artifact, not merging genuinely
    distinct geometry (verified by eps=1e-9, true bit-for-bit duplicates,
    already recovering the same 96.6%-in-one-component result). Deliberately
    doesn't also call `remove_duplicated_triangles`/`remove_degenerate_triangles`
    -- Open3D warns those don't handle `triangle_uvs` either, and on the real
    mesh they have nothing to remove anyway (`merge_close_vertices` alone
    already collapses the seam split, without changing triangle count so
    `triangle_uvs` never goes stale)."""
    mesh.merge_close_vertices(eps)
    return mesh


def keep_largest_connected_component(mesh):
    """Drop every triangle not in the largest connected component (by
    triangle count). Mutates and returns `mesh`. Raises ValueError if `mesh`
    has no triangles."""
    triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    if len(cluster_n_triangles) == 0:
        raise ValueError("keep_largest_connected_component: mesh has no triangles")
    triangle_clusters = np.asarray(triangle_clusters)
    largest_cluster_idx = cluster_n_triangles.argmax()
    triangles_to_remove = triangle_clusters != largest_cluster_idx
    _drop_triangles(mesh, triangles_to_remove)
    mesh.remove_unreferenced_vertices()
    return mesh


def resolve_table_plane(alignment, session_dir):
    """(plane_point, plane_normal) -- from `alignment` (a loaded
    mesh_alignment*.json dict) if it already carries them (the `fine` stage's
    output does), else fit them from `session_dir`'s board-tag detections
    (the `coarse` stage's output, e.g.
    `mesh_alignment_coarse_4tag_20260825.json`, does not carry a plane fit).

    The fallback uses the *joint* grid pose (`board_tag_world_corners_from_joint_pose`)
    with `reference_normal=joint_pose['R'][:, 2]` -- the same convention
    `fine_align_from_session` already uses and has validated against a real
    capture. This matters, not just for consistency: `fit_table_plane` without
    a `reference_normal` picks an arbitrary sign (SVD normals have no
    canonical direction), and on the real `c4_static_registration_final_20260824`
    session that arbitrary sign came out backwards -- confirmed 2026-08-28 by
    rendering both signs (one selected a flat board-like sheet, the other a
    thin rig-pole shape; neither the plush) and by the user visually
    confirming the correct orientation from a plane-fit diagnostic render.
    (`alignment_check.py`'s equivalent fallback has this same latent
    sign-ambiguity bug -- not fixed here since fixing it isn't in this
    script's scope, but worth knowing about.)"""
    plane_point = np.array(alignment['plane_point']) if alignment.get('plane_point') else None
    plane_normal = np.array(alignment['plane_normal']) if alignment.get('plane_normal') else None
    if plane_point is None or plane_normal is None:
        world_corners_by_tag, joint_pose = ma.board_tag_world_corners_from_joint_pose(session_dir)
        reference_normal = joint_pose['R'][:, 2]
        plane_point, plane_normal = ma.fit_table_plane(world_corners_by_tag,
                                                         reference_normal=reference_normal)
    return plane_point, plane_normal


def compute_auto_center(mesh_path, plane_point, plane_normal):
    """Centroid of every vertex of `mesh_path` that lies above the fitted table
    plane -- the default ROI center when the caller doesn't supply --center.
    Factored out of `main()` so other entry points (e.g. the SAM2 multi-view
    pipeline, which needs this same world-frame point as a SAM prompt) don't
    have to duplicate or re-derive it."""
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if len(mesh.vertices) == 0:
        raise ValueError(f"failed to load any geometry from {mesh_path}")
    vertices = np.asarray(mesh.vertices)
    above_plane = crop_mask(vertices, plane_point, plane_normal,
                             center=vertices.mean(axis=0), radius=np.inf)
    if not np.any(above_plane):
        raise ValueError("no vertices found above the fitted table plane -- check "
                          "--center/--radius/the table-plane fit")
    return vertices[above_plane].mean(axis=0)


def compute_apex_point(mesh_path, plane_point, plane_normal):
    """The mesh vertex with the greatest signed distance above the table
    plane -- a far more reliable "definitely on the object, not the table"
    reference point than `compute_auto_center`'s centroid-of-all-above-plane-
    vertices for prompting an external detector (e.g. SAM2): the centroid is
    skewed toward whatever fraction of the ROI crop is actually leftover
    tabletop (confirmed 2026-08-28 -- projecting the centroid into one of 3
    real camera views landed right on the plush/table boundary edge and SAM2
    picked the table instead), whereas the single highest point above the
    plane is, for a roughly dome-shaped object resting on a flat table,
    almost always somewhere on the object's own top surface."""
    plane_point = np.asarray(plane_point, dtype=np.float64)
    plane_normal = np.asarray(plane_normal, dtype=np.float64)
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if len(mesh.vertices) == 0:
        raise ValueError(f"failed to load any geometry from {mesh_path}")
    vertices = np.asarray(mesh.vertices)
    signed_dist = (vertices - plane_point) @ plane_normal
    return vertices[np.argmax(signed_dist)]


# Minimum height, in metres above the fitted table plane, that a plausible
# segmented *object* must reach.
#
# **Why this guard exists (2026-10-11).** Step 1 can return a confident, clean,
# completely wrong answer: on the UIUC scan the automatic ROI center landed
# 0.315 m away from the plush -- `compute_auto_center` averages *every* vertex
# above the table, and this scan contains all four camera poles (~115 000
# vertices reaching 0.58 m), which drag the centroid off the object. The crop
# then produced a tidy 2 754-vertex mesh that was a flat patch of tabletop
# 11.6 mm tall, not the 85 mm plush dome. Nothing raised, and every downstream
# step would have accepted it.
#
# A height cap on the centroid does *not* fix this -- a pole passes straight
# through any plausible object-height band, so it keeps dominating both the
# centroid and the "highest point". The reliable fix is to pass --center
# explicitly; this guard exists so that forgetting to is a loud failure
# instead of a silent one.
MIN_OBJECT_HEIGHT_M = 0.02


def describe_segment(mesh, plane_point, plane_normal):
    """Shape diagnostics for a segmented mesh: height band above the table and
    horizontal footprint. Cheap, and the thing that makes a wrong ROI obvious
    at a glance instead of only showing up three steps later."""
    plane_point = np.asarray(plane_point, dtype=np.float64)
    plane_normal = np.asarray(plane_normal, dtype=np.float64)
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    vertices = np.asarray(mesh.vertices)
    if len(vertices) == 0:
        raise ValueError("describe_segment: mesh has no vertices")
    heights = (vertices - plane_point) @ plane_normal
    centroid = vertices.mean(axis=0)
    offsets = vertices - centroid
    in_plane = offsets - np.outer(offsets @ plane_normal, plane_normal)
    return {
        'num_vertices': int(len(vertices)),
        'num_triangles': int(len(np.asarray(mesh.triangles))),
        'min_height_m': float(heights.min()),
        'max_height_m': float(heights.max()),
        'footprint_diameter_m': float(2.0 * np.linalg.norm(in_plane, axis=1).max()),
        'centroid': centroid.tolist(),
    }


def segment_plush(mesh_path, plane_point, plane_normal, center, radius, output_path=None,
                   weld_epsilon=1e-6, min_object_height=MIN_OBJECT_HEIGHT_M):
    """End-to-end Step 1: load `mesh_path` (already registered into world
    frame), crop to the ROI around `center`, weld duplicate-position vertices
    (see `weld_duplicate_vertices` -- otherwise a single continuous surface
    can spuriously look like hundreds of disconnected components), keep the
    largest connected component, optionally write the result to
    `output_path`. Loads via `o3d.io.read_triangle_mesh` (not
    `mesh_scene.load_mesh_m`, which strips UVs/materials) so the segmented
    mesh keeps its texture reference. Returns the segmented
    `o3d.geometry.TriangleMesh`."""
    mesh = o3d.io.read_triangle_mesh(mesh_path, enable_post_processing=True)
    if len(mesh.vertices) == 0:
        raise ValueError(f"segment_plush: failed to load any geometry from {mesh_path}")

    crop_mesh_to_roi(mesh, plane_point, plane_normal, center, radius)
    if len(mesh.triangles) == 0:
        raise ValueError("segment_plush: ROI crop left zero triangles -- check "
                          "--center/--radius/the table-plane fit")
    weld_duplicate_vertices(mesh, eps=weld_epsilon)
    keep_largest_connected_component(mesh)

    stats = describe_segment(mesh, plane_point, plane_normal)
    if min_object_height is not None and stats['max_height_m'] < min_object_height:
        raise ValueError(
            "segment_plush: the segmented component reaches only "
            f"{stats['max_height_m'] * 1000:.1f} mm above the table plane "
            f"(minimum expected {min_object_height * 1000:.1f} mm) over a "
            f"{stats['footprint_diameter_m'] * 100:.1f} cm footprint -- that is a "
            "patch of tabletop, not an object. The usual cause is the automatic "
            "ROI center: it averages every vertex above the table, so a scan that "
            "includes the camera poles pulls it off the object. Pass --center "
            "explicitly (or --min-object-height 0 to override this check).")

    if output_path:
        o3d.io.write_triangle_mesh(output_path, mesh)
    return mesh


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 1: segment the plush out of the registered world-frame scan "
                    "mesh via a 3D ROI crop (table plane + radius) + largest connected "
                    "component.")
    parser.add_argument('--mesh', default=os.path.join(
        'data', 'meshes', '20260819_GingerBreadOctopus_01', '8_19_2026_world.obj'))
    parser.add_argument('--mesh-alignment', default='mesh_alignment_coarse_4tag_20260825.json',
                         help="Used only for its plane_point/plane_normal, if present "
                              "(the `fine` stage's output has them; the `coarse` stage's, "
                              "the current best alignment, doesn't -- falls back to "
                              "--session in that case).")
    parser.add_argument('--session', default=os.path.join(
        'scripts', 'rig_tracking', 'data', 'c4_static_registration_final_20260824'),
        help="Session used to fit the table plane when --mesh-alignment lacks one "
             "(must match the session the alignment was actually registered against).")
    parser.add_argument('--center', type=float, nargs=3, default=None,
                         help="World-frame ROI center (x y z). Default: centroid of "
                              "all mesh vertices above the fitted table plane.")
    parser.add_argument('--radius', type=float, default=0.15,
                         help="ROI radius in metres from --center (default 0.15 -- "
                              "picked 2026-08-28 against the real plush scan: with the "
                              "corrected table-plane sign, 0.4 pulls in a rig-pole/tripod "
                              "shape connected to the plush in the raw scan, while 0.15 "
                              "isolates a clean plush blob with only a short residual "
                              "spike artifact, left for Step 3's manual anchor-region "
                              "pass to clean up).")
    parser.add_argument('--output', default=os.path.join(
        'data', 'meshes', '20260819_GingerBreadOctopus_01', 'plush_segment_raw.obj'))
    parser.add_argument('--min-object-height', type=float,
                         default=MIN_OBJECT_HEIGHT_M,
                         help="Reject the segment if it reaches less than this many "
                              f"metres above the table (default {MIN_OBJECT_HEIGHT_M}); "
                              "0 disables. Catches the case where the automatic ROI "
                              "center drifted onto bare tabletop -- see "
                              "MIN_OBJECT_HEIGHT_M.")
    parser.add_argument('--weld-epsilon', type=float, default=1e-6,
                         help="Merge vertices closer than this (metres) before taking the "
                              "largest connected component, to undo OBJ-export vertex "
                              "splitting at texture-chart seams (default 1e-6; see "
                              "weld_duplicate_vertices docstring).")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.mesh_alignment) as f:
        alignment = json.load(f)
    plane_point, plane_normal = resolve_table_plane(alignment, args.session)
    print(f"Table plane: point={plane_point}, normal={plane_normal}")

    if args.center is not None:
        center = np.array(args.center, dtype=np.float64)
    else:
        center = compute_auto_center(args.mesh, plane_point, plane_normal)
        print(f"Auto ROI center (centroid of above-plane vertices): {center}")

    mesh = segment_plush(args.mesh, plane_point, plane_normal, center, args.radius,
                          output_path=args.output, weld_epsilon=args.weld_epsilon,
                          min_object_height=(args.min_object_height
                                             if args.min_object_height > 0 else None))
    stats = describe_segment(mesh, plane_point, plane_normal)
    print(f"Segmented mesh: {stats['num_vertices']} vertices, "
          f"{stats['num_triangles']} triangles -> {args.output}")
    print(f"  height above table: {stats['min_height_m'] * 1000:.1f} .. "
          f"{stats['max_height_m'] * 1000:.1f} mm")
    print(f"  footprint diameter: {stats['footprint_diameter_m'] * 100:.1f} cm")
    print(f"  centroid: {np.round(stats['centroid'], 4).tolist()}")


if __name__ == '__main__':
    main()
