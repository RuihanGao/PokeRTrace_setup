"""Interactive point-picking helper for mesh_align.py's coarse stage (plan Phase 3
/ Track C6). Run this yourself (needs a mouse/GUI -- clicking points in a 3D
viewer isn't something the agent can do) after the render-and-detect route was
confirmed not to work on this scan (see mesh_align.py's module docstring).

For each board tag you can see clearly in the mesh, click its 4 corners in any
order and any winding direction -- mesh_align.match_tag_groups_to_world and
coarse_align_from_picked_corners figure out which tag id each group is and which
physical corner is which, from the tags' relative arrangement and
board_pose.py's already-measured world poses. You don't need to know which tag ID
is which, or click in any particular order -- just group each tag's 4 corners
together (that tag's 4 clicks in a row before moving to the next tag). Skip any
tag that's too fragmented/torn to click confidently; more visible tags = a more
accurate final fit, but even 1 works (with a residual 90-degree single-tag
ambiguity noted in resolve_tag_correspondence's docstring).

Usage:
    python3 pick_board_corners.py --mesh path/to/scan.obj --num-tags 2 \\
        --output picked_corners.json

In the viewer: shift+left-click each corner; shift+right-click to undo the last
click; close the window (or press 'Q') when done.

**2026-08-19 root-cause fix:** every earlier attempt at this failed not because of
HiDPI/display-scaling (that was the working theory going into this session) but
because `o3d.visualization.VisualizerWithEditing.PickPoint` (Open3D 0.13) always
constructs a `PointCloudPickingRenderer` and its picking readback only ever
succeeds against `geometry::PointCloud` geometry -- confirmed by reading Open3D
0.13's C++ source (`VisualizerWithEditing.cpp`): `PickPoint()` unconditionally
does `renderer_ptr = PointCloudPickingRenderer(); if (!renderer_ptr->AddGeometry
(editing_geometry_ptr_)) return -1;`, and `PointCloudPickingRenderer::AddGeometry`
rejects non-PointCloud input. `AddGeometry` on the *visualizer* itself does
accept a `TriangleMesh` and renders it fine (via a separate `TriangleMeshRenderer`)
-- which is why the mesh always displayed correctly and the window itself was
never broken -- but every single shift+click pick on a mesh returns -1
unconditionally, for every click location, on every zoom level, regardless of
display scaling. Verified two ways: (1) reading the source, (2) an automated
harness that drives a real Open3D window with synthetic XTest clicks (see
`_plans/2026-08-19_deformation_capture_pose_refinement_cad.md`'s C6 log) --
picking a `TriangleMesh` fails at every tested location including dead-center
on an unambiguous face, while picking a `PointCloud` built from the exact same
mesh's vertices succeeds at the *same coordinates*, near an actual vertex.
Xft.dpi overrides made no difference either way, confirming this was never a
HiDPI bug. Fix: pick against a `PointCloud` of the mesh's own vertices (still
the mesh's real geometry, just via a renderer Open3D 0.13 can actually pick
from), not the `TriangleMesh` itself.
"""
import argparse
import json

import numpy as np
import open3d as o3d


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mesh', required=True, type=str)
    parser.add_argument('--num-tags', required=True, type=int,
                         help='How many board tags you will pick corners for -- '
                              'used only to validate you clicked num_tags*4 points.')
    parser.add_argument('--output', required=True, type=str)
    parser.add_argument('--point-size', type=float, default=6.0,
                         help='Render point size in the picker window -- bump this up '
                              'if individual vertices are hard to click precisely.')
    return parser.parse_args()


def bake_texture_to_vertex_colors(mesh):
    """Some scans (e.g. this project's photogrammetry OBJs) keep their
    appearance in a UV texture image (mesh.textures[0] + per-triangle-corner
    mesh.triangle_uvs) rather than per-vertex colors -- has_vertex_colors() is
    False even though the mesh looks fully colored in a normal viewer, which
    used to make mesh_to_pickable_point_cloud fall back to flat gray and left
    the picker window with no visual landmarks (2026-08-20). Bake an
    approximate per-vertex color by averaging the texture color sampled at
    every triangle corner touching that vertex -- UV mapping is per corner,
    not per vertex, so this is an approximation good enough for a picking aid,
    not for a downstream render. Returns None if the mesh has no texture to
    bake from.

    **UV row convention (found 2026-08-20 after the first version of this
    function scrambled the bake into speckled noise):** `o3d.io.read_triangle_mesh`
    decodes the OBJ's JPEG texture into `mesh.textures[0]` already flipped so
    row 0 is the *bottom* of the image as normally displayed -- confirmed via
    `np.array_equal(np.asarray(mesh.textures[0]), np.asarray(PIL.Image.open(path))[::-1])`
    on the real scan texture. That means row 0 already lines up with v=0 (the
    standard OBJ/OpenGL convention), so sampling must use `py = v * h`
    directly -- flipping again with `py = (1 - v) * h` (the fix's first,
    wrong, version) double-flips: on this scan's texture atlas, which packs
    many small unrelated charts at different heights, that quietly remaps
    each vertex to a *different atlas chart* rather than just mirroring the
    image, which is what actually produced the speckled/wrong-region colors
    (e.g. octopus-orange bleeding onto the silver table) rather than a merely
    upside-down but still-coherent image."""
    if not mesh.has_triangle_uvs() or len(mesh.textures) == 0:
        return None
    texture = np.asarray(mesh.textures[0])
    h, w = texture.shape[0], texture.shape[1]
    uvs = np.asarray(mesh.triangle_uvs)  # (T*3, 2), one per triangle corner
    corner_vertex_ids = np.asarray(mesh.triangles).reshape(-1)  # (T*3,), same order as uvs

    px = np.clip((uvs[:, 0] * w).astype(np.int64), 0, w - 1)
    py = np.clip((uvs[:, 1] * h).astype(np.int64), 0, h - 1)
    corner_colors = texture[py, px].astype(np.float64) / 255.0  # (T*3, 3)

    n = len(mesh.vertices)
    color_sum = np.zeros((n, 3), dtype=np.float64)
    color_count = np.zeros(n, dtype=np.float64)
    np.add.at(color_sum, corner_vertex_ids, corner_colors)
    np.add.at(color_count, corner_vertex_ids, 1.0)

    unseen = color_count == 0
    color_count[unseen] = 1.0  # avoid div-by-zero; overwritten with gray below
    colors = color_sum / color_count[:, None]
    colors[unseen] = [0.7, 0.7, 0.7]
    return colors


def mesh_to_pickable_point_cloud(mesh):
    """VisualizerWithEditing.PickPoint (Open3D 0.13) only ever picks against a
    PointCloud -- see this module's docstring for the confirmed root cause.
    Build one from the mesh's own vertices (not a resample) so a pick is an
    exact mesh vertex, carrying over vertex colors (or a texture bake, or
    a uniform gray, in that preference order) so the picker window still
    shows the scan's appearance."""
    pc = o3d.geometry.PointCloud()
    pc.points = mesh.vertices
    if mesh.has_vertex_colors():
        pc.colors = mesh.vertex_colors
    else:
        baked = bake_texture_to_vertex_colors(mesh)
        if baked is not None:
            pc.colors = o3d.utility.Vector3dVector(baked)
        else:
            pc.paint_uniform_color([0.7, 0.7, 0.7])
    return pc


def main():
    args = parse_args()
    mesh = o3d.io.read_triangle_mesh(args.mesh, enable_post_processing=True)
    mesh.compute_vertex_normals()
    pc = mesh_to_pickable_point_cloud(mesh)

    expected = args.num_tags * 4
    print(f"Pick {args.num_tags} tag(s) x 4 corners = {expected} points total.")
    print("Shift+left-click each corner (one tag's 4 corners in a row before the "
          "next tag). Shift+right-click to undo. Close the window when done.")
    print("Note: this shows the mesh's vertices as colored points (texture baked "
          "onto each vertex), not the smooth textured surface -- picking only "
          "works against a point cloud in this Open3D version (see module "
          "docstring). Zoom in for precise corner clicks; color should still be "
          "enough to spot each board tag.")

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window()
    vis.add_geometry(pc)
    vis.get_render_option().point_size = args.point_size
    vis.run()
    vis.destroy_window()

    indices = vis.get_picked_points()
    if len(indices) != expected:
        raise SystemExit(f"Expected {expected} picked points ({args.num_tags} tags x "
                          f"4 corners), got {len(indices)}. Re-run and pick exactly "
                          f"that many, in groups of 4 per tag.")

    verts = np.asarray(pc.points)
    points = verts[indices].tolist()
    groups = [points[i:i + 4] for i in range(0, expected, 4)]
    with open(args.output, 'w') as f:
        json.dump({'mesh': args.mesh, 'groups': groups}, f, indent=2)
    print(f"Saved {args.num_tags} group(s) of 4 points to {args.output}")


if __name__ == '__main__':
    main()
