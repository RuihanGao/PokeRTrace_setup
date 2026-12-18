"""Fuse the two Step-1 segmentations of `plush_segment_raw.obj` (per
`_plans/2026-08-28_mask_fusion_segmentation.md`): SAM2 multi-view mask-lifting
(`sam2_multiview_segment.py`, better surface coverage, messier table-contact
boundary) and the texture-color k-means "quick hack"
(`_plans/2026-08-27_plush_tracking_dataset_pipeline.md` Step 1 addendum, cleaner
table-contact boundary, worse coverage elsewhere).

Both segmentations are per-triangle boolean labels over the SAME base mesh,
`plush_segment_raw.obj` -- SAM2's labels are already persisted
(`sam2_work/face_plush_confidence.npy`, one entry per `plush_segment_raw.obj`
triangle); the color-hack's per-triangle mask was never persisted (only its
already-extracted output mesh, `plush_color_segmented.obj`), so it's recomputed
here from scratch against the same base mesh/triangle indexing. Fusing at the
mask level (rather than trying to stitch/register the two independently
welded+connected-component-filtered *extracted* meshes, which have no shared
vertex indexing) avoids ICP/boundary-correspondence problems entirely.

Method C (the user's choice from the brainstorm): union of the two masks over
the mesh body (maximizes coverage -- SAM2's advantage), intersection of the two
masks in a band near the table plane (only keep triangles both methods agree on
-- color-hack's advantage, a cleaner cut).
"""
import argparse
import json
import os
import sys

import numpy as np
import open3d as o3d
from sklearn.cluster import KMeans

sys.path.append(os.path.dirname(__file__))
import segment_plush as sp
import mesh_align as ma


def sample_triangle_colors(mesh):
    """Per-triangle RGB in [0, 1] -- (T, 3) -- sampled from `mesh`'s baked UV
    texture at each triangle's UV *centroid* (mean of its 3 corner UVs, one
    texture lookup), not per-corner averaging (`pick_board_corners.py`'s
    `bake_texture_to_vertex_colors` does that instead, for per-vertex color,
    which is a different use case).

    Reuses the `py = v * h` sampling convention already found and fixed in
    `pick_board_corners.py` -- `o3d.io.read_triangle_mesh` decodes an OBJ's
    texture already row-flipped (row 0 = bottom), so `py = v * h` is correct
    and `py = (1 - v) * h` double-flips (see that module's docstring for how
    this was diagnosed on the real scan texture)."""
    if not mesh.has_triangle_uvs() or len(mesh.textures) == 0:
        raise ValueError("sample_triangle_colors: mesh has no triangle_uvs/texture to sample")
    texture = np.asarray(mesh.textures[0])
    h, w = texture.shape[0], texture.shape[1]
    uvs = np.asarray(mesh.triangle_uvs).reshape(-1, 3, 2)  # (T, 3, 2)
    centroid_uv = uvs.mean(axis=1)  # (T, 2)

    px = np.clip((centroid_uv[:, 0] * w).astype(np.int64), 0, w - 1)
    py = np.clip((centroid_uv[:, 1] * h).astype(np.int64), 0, h - 1)
    return texture[py, px].astype(np.float64) / 255.0


def compute_color_plush_mask(mesh, plane_point, plane_normal, triangle_colors=None,
                              random_state=0):
    """Per-triangle boolean mask (True = plush), via k-means(2) on triangle
    color (`sample_triangle_colors(mesh)`, unless `triangle_colors` is passed
    in directly -- lets tests exercise the clustering/height logic without
    needing a real texture). The "plush" cluster is whichever of the 2 cluster
    labels has the higher mean height above the table plane -- a geometric tie-
    breaker (reusing this pipeline's existing apex-above-plane reasoning, see
    `segment_plush.compute_apex_point`) rather than a hardcoded color
    assumption, so this doesn't just special-case "orange plush on wood table"."""
    if triangle_colors is None:
        triangle_colors = sample_triangle_colors(mesh)

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    centroids = vertices[triangles].mean(axis=1)  # (T, 3)
    plane_point = np.asarray(plane_point, dtype=np.float64)
    plane_normal = np.asarray(plane_normal, dtype=np.float64)
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    heights = (centroids - plane_point) @ plane_normal

    labels = KMeans(n_clusters=2, n_init=10, random_state=random_state).fit_predict(triangle_colors)
    mean_height_0 = heights[labels == 0].mean()
    mean_height_1 = heights[labels == 1].mean()
    plush_label = 0 if mean_height_0 > mean_height_1 else 1
    return labels == plush_label


def fuse_masks_method_c(sam2_mask, color_mask, triangle_heights, rim_height):
    """Method C: union of `sam2_mask`/`color_mask` for triangles above
    `rim_height` (the mesh body -- maximize coverage, SAM2's advantage),
    intersection for triangles at/below it (the table-contact rim -- only keep
    triangles both methods agree are plush, color-hack's cleaner-cut
    advantage). All arrays are (T,) and must share `plush_segment_raw.obj`'s
    triangle indexing."""
    sam2_mask = np.asarray(sam2_mask, dtype=bool)
    color_mask = np.asarray(color_mask, dtype=bool)
    triangle_heights = np.asarray(triangle_heights, dtype=np.float64)

    is_rim = triangle_heights <= rim_height
    union = sam2_mask | color_mask
    intersection = sam2_mask & color_mask
    return np.where(is_rim, intersection, union)


def load_sam2_mask(mesh, face_confidence, plush_threshold=0.5):
    """Same `is_table` convention as `sam2_multiview_segment.extract_labeled_mesh`
    -- a face is plush if its confidence is >= threshold OR it was never seen
    by any camera (NaN)."""
    face_confidence = np.asarray(face_confidence)
    if len(face_confidence) != len(mesh.triangles):
        raise ValueError(f"face_confidence has {len(face_confidence)} entries but mesh has "
                          f"{len(mesh.triangles)} triangles")
    is_table = (face_confidence < plush_threshold) & ~np.isnan(face_confidence)
    return ~is_table


def triangle_heights_above_plane(mesh, plane_point, plane_normal):
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    centroids = vertices[triangles].mean(axis=1)
    plane_point = np.asarray(plane_point, dtype=np.float64)
    plane_normal = np.asarray(plane_normal, dtype=np.float64)
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    return (centroids - plane_point) @ plane_normal


def extract_fused_mesh(mesh_path, fused_mask, output_path=None):
    """Same extraction recipe as `segment_plush.py`/`sam2_multiview_segment.py`:
    drop non-plush triangles (keeping `triangle_uvs` in sync), weld duplicate-
    position vertices (undoes OBJ-export vertex splitting at texture-chart
    seams), keep the largest connected component."""
    mesh = o3d.io.read_triangle_mesh(mesh_path, enable_post_processing=True)
    if len(fused_mask) != len(mesh.triangles):
        raise ValueError(f"fused_mask has {len(fused_mask)} entries but mesh has "
                          f"{len(mesh.triangles)} triangles -- mesh_path must be "
                          f"the same mesh the mask was computed against")
    is_table = ~np.asarray(fused_mask, dtype=bool)
    sp._drop_triangles(mesh, is_table)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        raise ValueError("extract_fused_mesh: fusion left zero triangles")
    sp.weld_duplicate_vertices(mesh)
    sp.keep_largest_connected_component(mesh)

    if output_path:
        o3d.io.write_triangle_mesh(output_path, mesh)
    return mesh


def _flat_shaded_category_mesh(mesh, categories, category_colors):
    """Build a new mesh where every triangle gets its own 3 duplicated-position
    vertices, colored uniformly per `categories[triangle]` -- gives crisp
    per-triangle boundaries in a render (vertex-color averaging at shared
    vertices would blur the boundary between differently-labeled neighbors)."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    flat_vertices = vertices[triangles].reshape(-1, 3)  # (T*3, 3)
    flat_triangles = np.arange(len(flat_vertices)).reshape(-1, 3)
    colors = np.asarray([category_colors[c] for c in categories], dtype=np.float64)
    flat_colors = np.repeat(colors, 3, axis=0)  # (T*3, 3)

    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(flat_vertices)
    out.triangles = o3d.utility.Vector3iVector(flat_triangles)
    out.vertex_colors = o3d.utility.Vector3dVector(flat_colors)
    out.compute_vertex_normals()
    return out


def render_mask_comparison(mesh, sam2_mask, color_mask, fused_mask, output_dir, prefix):
    """Render 4 top-down QC images (reusing `mesh_align.render_top_down`'s
    offscreen-render/camera setup): sam2 mask, color-hack mask, an agreement
    map (both/sam2-only/color-only/neither), and the final Method-C fused
    mask. Saved as PNGs under `output_dir` -- per this repo's convention,
    comparison renders belong in the repo (logs/<date>/), not /tmp."""
    os.makedirs(output_dir, exist_ok=True)
    plush_color = {True: [0.9, 0.1, 0.1], False: [0.6, 0.6, 0.6]}
    paths = {}

    for name, mask in (('sam2', sam2_mask), ('color_hack', color_mask), ('fused', fused_mask)):
        cat_mesh = _flat_shaded_category_mesh(mesh, mask, plush_color)
        rgb, _, _, _ = ma.render_top_down(cat_mesh)
        path = os.path.join(output_dir, f'{prefix}_{name}_mask.png')
        o3d.io.write_image(path, o3d.geometry.Image(rgb))
        paths[name] = path

    agreement_colors = {
        'both': [0.1, 0.8, 0.1],       # green: both agree plush
        'sam2_only': [0.2, 0.4, 0.9],  # blue: sam2 plush, color-hack table
        'color_only': [0.9, 0.8, 0.1], # yellow: color-hack plush, sam2 table
        'neither': [0.5, 0.5, 0.5],    # grey: both agree table
    }
    sam2_mask = np.asarray(sam2_mask, dtype=bool)
    color_mask = np.asarray(color_mask, dtype=bool)
    agreement = np.where(sam2_mask & color_mask, 'both',
                 np.where(sam2_mask & ~color_mask, 'sam2_only',
                 np.where(~sam2_mask & color_mask, 'color_only', 'neither')))
    cat_mesh = _flat_shaded_category_mesh(mesh, agreement, agreement_colors)
    rgb, _, _, _ = ma.render_top_down(cat_mesh)
    path = os.path.join(output_dir, f'{prefix}_agreement_map.png')
    o3d.io.write_image(path, o3d.geometry.Image(rgb))
    paths['agreement'] = path

    return paths


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fuse SAM2 and texture-color-k-means segmentations of "
                    "plush_segment_raw.obj via Method C (union in the mesh body, "
                    "intersection near the table-contact rim).")
    default_dir = os.path.join('data', 'meshes', '20260819_GingerBreadOctopus_01')
    parser.add_argument('--mesh', default=os.path.join(default_dir, 'plush_segment_raw.obj'))
    parser.add_argument('--sam2-confidence', default=os.path.join(
        'scripts', 'scene_mesh', 'sam2_work', 'face_plush_confidence.npy'))
    parser.add_argument('--mesh-alignment', default='mesh_alignment_coarse_4tag_20260825.json')
    parser.add_argument('--session', default=os.path.join(
        'scripts', 'rig_tracking', 'data', 'c4_static_registration_final_20260824'))
    parser.add_argument('--rim-height', type=float, default=0.005,
                         help="Triangles at/below this height above the fitted table "
                              "plane (metres) use mask intersection instead of union. "
                              "Default 0.005 (5mm) picked 2026-08-28 against the real "
                              "scan: 0.02 swallowed most of the sam2/color-hack "
                              "disagreement zone (76%% of the whole raw mesh sits within "
                              "2cm of the fitted plane, mostly leftover tabletop both "
                              "masks already agree on, but also a good chunk of real "
                              "low-body plush coverage) and left the fused mesh with "
                              "fewer triangles (3850) than either single method's final "
                              "output; 0.005 keeps a thin, physically-plausible contact "
                              "band while recovering coverage close to "
                              "plush_color_segmented.obj's 4632 (4646 here).")
    parser.add_argument('--plush-threshold', type=float, default=0.5)
    parser.add_argument('--output', default=os.path.join(default_dir, 'plush_fused.obj'))
    parser.add_argument('--render-dir', default=None,
                         help="If set, write mask-comparison QC renders here.")
    parser.add_argument('--render-prefix', default='mask_fusion')
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.mesh_alignment) as f:
        alignment = json.load(f)
    plane_point, plane_normal = sp.resolve_table_plane(alignment, args.session)
    print(f"Table plane: point={plane_point}, normal={plane_normal}")

    mesh = o3d.io.read_triangle_mesh(args.mesh, enable_post_processing=True)
    if len(mesh.vertices) == 0:
        raise ValueError(f"failed to load any geometry from {args.mesh}")
    print(f"Base mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    face_confidence = np.load(args.sam2_confidence)
    sam2_mask = load_sam2_mask(mesh, face_confidence, plush_threshold=args.plush_threshold)
    print(f"SAM2 mask: {sam2_mask.sum()}/{len(sam2_mask)} triangles plush")

    color_mask = compute_color_plush_mask(mesh, plane_point, plane_normal)
    print(f"Color-hack mask: {color_mask.sum()}/{len(color_mask)} triangles plush")

    heights = triangle_heights_above_plane(mesh, plane_point, plane_normal)
    fused_mask = fuse_masks_method_c(sam2_mask, color_mask, heights, args.rim_height)
    print(f"Fused mask (rim_height={args.rim_height}): {fused_mask.sum()}/{len(fused_mask)} "
          f"triangles plush")

    if args.render_dir:
        paths = render_mask_comparison(mesh, sam2_mask, color_mask, fused_mask,
                                        args.render_dir, args.render_prefix)
        print(f"Wrote QC renders: {paths}")

    fused = extract_fused_mesh(args.mesh, fused_mask, output_path=args.output)
    print(f"Fused mesh: {len(fused.vertices)} vertices, {len(fused.triangles)} triangles "
          f"-> {args.output}")


if __name__ == '__main__':
    main()
