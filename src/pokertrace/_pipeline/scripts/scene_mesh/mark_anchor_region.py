"""Step 3: mark the table-attached (anchor) region of `plush_template_world.obj`
-- the glued/contact region that's poorly observed geometrically, mechanically
constrained, and expected to stay ~fixed during poking.

Two complementary sources, combined:

1. **Automatic default (always applied, no GUI needed).** Every vertex Step 2
   synthesized while capping the missing bottom (`observed_surface == False`)
   is definitionally part of the table-attached region -- it was built by
   projecting the boundary rim down onto the fitted table plane. Dilated a
   few mesh-edge hops into the *observed* rim too (`--dilation-hops`, default
   2), since the real ragged boundary immediately next to the synthesized cap
   is also mechanically part of the glued interface, not just the flat
   synthetic patch Step 2 added.
2. **Optional interactive refinement (`--interactive`).** Reuses
   `pick_board_corners.py`'s PointCloud-picking workaround (Open3D 0.13's
   `VisualizerWithEditing` only ever picks a `PointCloud`, never a
   `TriangleMesh` -- see `feedback_open3d_picking_hidpi.md`) to let a human
   ADD more vertices on top of the automatic default (shown pre-highlighted
   in red so it's clear what's already included). This is additive only --
   there's no click-to-deselect in Open3D's picker, so removing an
   incorrectly-automatic vertex means hand-editing the output JSON. Needs a
   real mouse/GUI session; skip it to just take the automatic default
   non-interactively (the default -- this script does not require a human at
   the keyboard to produce a usable output).

Output: `anchor_region.json` with `anchor_vertex_ids` (sorted list, indices
into `plush_template_world.obj`'s vertex array) + provenance metadata.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import open3d as o3d

sys.path.append(os.path.dirname(__file__))
import pick_board_corners as pbc
import segment_plush as sp


def build_vertex_adjacency(triangles):
    """vertex id -> set of its directly edge-connected neighbor vertex ids."""
    triangles = np.asarray(triangles)
    adjacency = defaultdict(set)
    for a, b, c in triangles:
        a, b, c = int(a), int(b), int(c)
        adjacency[a].update((b, c))
        adjacency[b].update((a, c))
        adjacency[c].update((a, b))
    return adjacency


def build_edge_normal_dots(triangles, triangle_normals):
    """Map each mesh edge with exactly 2 adjacent faces to the dot product of
    those 2 faces' normals. A strongly negative value at an otherwise short,
    ordinary-looking mesh edge is the signature of an outer/inner "double-
    wall" seam -- confirmed on the real `plush_template_world.obj`
    (2026-09-02): its thin tentacles reconstruct as two near-coincident
    sheets (an outer skin and an inner skin) rather than one continuous
    surface, stitched together at scattered edges where the two sheets'
    faces locally point opposite ways (763/8196 well-formed 2-face edges on
    that mesh have normal dot < 0, some as low as -0.99). Edges with only 1
    or 3+ adjacent faces (open boundary / non-manifold) are omitted -- there
    is no well-defined face pair to compare."""
    triangles = np.asarray(triangles)
    edge_faces = defaultdict(list)
    for fi, (a, b, c) in enumerate(triangles):
        a, b, c = int(a), int(b), int(c)
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append(fi)
    edge_normal_dots = {}
    for key, faces in edge_faces.items():
        if len(faces) == 2:
            edge_normal_dots[key] = float(np.dot(triangle_normals[faces[0]],
                                                  triangle_normals[faces[1]]))
    return edge_normal_dots


def dilate_by_hops(adjacency, seed_vertex_ids, hops, vertices=None, max_edge_length=None,
                    vertex_normals=None, plane_normal=None, max_up_dot=None,
                    plane_point=None, max_height=None,
                    edge_normal_dots=None, min_face_normal_dot=None):
    """BFS outward from `seed_vertex_ids` by up to `hops` mesh edges (0 =
    just the seeds themselves). Returns the seeds plus every vertex reached
    within that many hops, as a set of ints.

    If both `vertices` and `max_edge_length` are given (not None), an edge
    longer than
    `max_edge_length` is never traversed -- needed on this pipeline's mesh:
    its known self-intersecting-triangle defect (see `complete_bottom.py`'s
    notes) creates a handful of degenerate triangles that connect a
    table-height vertex directly to one 5-7cm away (near the object's full
    ~9cm height) despite being only 1 mesh-edge hop apart -- confirmed
    empirically on the real `plush_template_world.obj` (median edge length
    ~4.5mm, 99th percentile ~33mm, vs these specific edges at 55-74mm).
    Without a length bound, "N mesh hops" silently stops meaning "N mesh
    hops" and lets the anchor region balloon up into the object's main body
    through these degenerate long edges.

    If `vertex_normals`, `plane_normal`, and `max_up_dot` are all given (not
    None), a neighbor is never traversed into if its vertex normal's dot
    product with the table plane's (upward, away-from-table) unit normal
    exceeds `max_up_dot` -- i.e. the BFS is not allowed to climb onto a
    clearly upward/outward-facing surface (e.g. the top of a curled tentacle
    right next to its table-contact base). Without this bound, dilation
    happily crosses from the true glued underside onto the visible top
    surface of the object wherever the two are only a couple mesh-edge hops
    apart, which real data shows happens (see mark_anchor_region.py's
    Step 3 addendum in the plan).

    If `plane_point`, `plane_normal`, and `max_height` are all given (not
    None), a neighbor is never traversed into if its height above the table
    plane (signed distance from `plane_point` along the plane's unit normal)
    exceeds `max_height` -- a direct, orientation-independent "stay within a
    thin band near the table" bound, for the case an upward-facing-normal
    check alone still isn't tight enough (e.g. a saddle-shaped patch at the
    outside of a curl can face sideways/down yet already be well above the
    table). `plane_normal` is shared with the orientation bound above if both
    are supplied.

    If `edge_normal_dots` and `min_face_normal_dot` are both given (not
    None), an edge is never traversed if it's in `edge_normal_dots` (i.e. has
    exactly 2 adjacent faces) and its recorded normal dot product is below
    `min_face_normal_dot` -- see `build_edge_normal_dots`. Unlike the other
    bounds, this checks the *edge itself*, not the target vertex's position
    or orientation, so it catches a case those bounds can't: an inner
    "double-wall" sheet that locally mirrors the outer sheet's height and
    orientation closely enough to pass both, and can only be told apart by
    the seam between them."""
    bound_length = vertices is not None and max_edge_length is not None
    bound_orientation = (vertex_normals is not None and plane_normal is not None
                          and max_up_dot is not None)
    bound_height = (vertices is not None and plane_point is not None
                     and plane_normal is not None and max_height is not None)
    bound_face_normal = edge_normal_dots is not None and min_face_normal_dot is not None
    if bound_orientation or bound_height:
        plane_normal_unit = np.asarray(plane_normal, dtype=np.float64)
        plane_normal_unit = plane_normal_unit / np.linalg.norm(plane_normal_unit)
    if bound_height:
        plane_point = np.asarray(plane_point, dtype=np.float64)
    frontier = set(int(v) for v in seed_vertex_ids)
    visited = set(frontier)
    for _ in range(hops):
        next_frontier = set()
        for v in frontier:
            for neighbor in adjacency.get(v, ()):
                if neighbor in visited:
                    continue
                if bound_length:
                    edge_length = np.linalg.norm(vertices[v] - vertices[neighbor])
                    if edge_length > max_edge_length:
                        continue
                if bound_orientation:
                    up_dot = np.dot(vertex_normals[neighbor], plane_normal_unit)
                    if up_dot > max_up_dot:
                        continue
                if bound_height:
                    height = np.dot(vertices[neighbor] - plane_point, plane_normal_unit)
                    if height > max_height:
                        continue
                if bound_face_normal:
                    key = (v, neighbor) if v < neighbor else (neighbor, v)
                    dot = edge_normal_dots.get(key)
                    if dot is not None and dot < min_face_normal_dot:
                        continue
                next_frontier.add(neighbor)
        visited |= next_frontier
        frontier = next_frontier
        if not frontier:
            break
    return visited


def automatic_anchor_region(triangles, observed_surface, dilation_hops=2,
                             vertices=None, max_edge_length=0.02,
                             vertex_normals=None, plane_normal=None, max_up_dot=None,
                             plane_point=None, max_height=None,
                             triangle_normals=None, min_face_normal_dot=None):
    """Union of every synthesized (`observed_surface == False`) vertex and
    every observed vertex within `dilation_hops` *length-bounded* mesh edges
    of one -- see module docstring for why the rim right next to the
    synthesized cap also counts as anchor, and `dilate_by_hops` for why the
    length bound (default 2cm -- comfortably above this mesh's 95th
    percentile edge length of ~16mm, well below its degenerate long edges at
    50mm+) is necessary on this specific mesh. Pass `vertices=None` to
    disable the length bound (e.g. for synthetic test meshes with a
    deliberately uniform, trusted grid).

    The synthesized seed vertices are always kept regardless of orientation
    (they *are* the table-attached region, by construction from Step 2). If
    `vertex_normals`, `plane_normal`, and `max_up_dot` are all given, the
    *dilation* is additionally restricted to the bottom/side surface only --
    see `dilate_by_hops` -- so it cannot climb from the true glued underside
    onto a clearly upward-facing surface (e.g. the top of a tentacle) just
    because the two happen to be mesh-adjacent. If `plane_point` and
    `max_height` are also given, dilation is further restricted to a thin
    band near the table (see `dilate_by_hops`) -- a direct, orientation-
    independent backstop for saddle-shaped patches that face sideways/down
    yet sit well above the table. If `triangle_normals` and
    `min_face_normal_dot` are also given, an edge is never traversed if its 2
    adjacent faces' normals disagree below that threshold (see
    `build_edge_normal_dots`/`dilate_by_hops`) -- confirmed necessary on the
    real mesh (2026-09-02): its tentacles reconstruct as two near-coincident
    "double-wall" sheets, and dilation can hop from the true glued underside
    onto the *inner* sheet (which can locally mirror the outer sheet's height
    and orientation closely enough to pass both bounds above) and re-emerge
    near the surface elsewhere, which looks like a disconnected island on the
    visible exterior. Returns a set of ints."""
    observed_surface = np.asarray(observed_surface, dtype=bool)
    seed = np.where(~observed_surface)[0]
    adjacency = build_vertex_adjacency(triangles)
    edge_normal_dots = None
    if triangle_normals is not None and min_face_normal_dot is not None:
        edge_normal_dots = build_edge_normal_dots(triangles, triangle_normals)
    return dilate_by_hops(adjacency, seed, dilation_hops,
                           vertices=vertices, max_edge_length=max_edge_length,
                           vertex_normals=vertex_normals, plane_normal=plane_normal,
                           max_up_dot=max_up_dot, plane_point=plane_point,
                           max_height=max_height, edge_normal_dots=edge_normal_dots,
                           min_face_normal_dot=min_face_normal_dot)


def interactive_add_anchor_vertices(mesh, anchor_ids, point_size=6.0):
    """Show `mesh` as a pickable point cloud (see `pick_board_corners`'s
    PointCloud-picking workaround) with the current `anchor_ids` pre-painted
    red, and let the user shift+left-click more vertices to add. Returns the
    union of `anchor_ids` and whatever was newly picked."""
    pc = pbc.mesh_to_pickable_point_cloud(mesh)
    colors = np.asarray(pc.colors).copy()
    colors[list(anchor_ids)] = [0.9, 0.1, 0.1]
    pc.colors = o3d.utility.Vector3dVector(colors)

    print(f"{len(anchor_ids)} vertices already marked anchor (shown in red). "
          "Shift+left-click to add more; shift+right-click to undo the last click; "
          "close the window (or press 'Q') when done.")
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window()
    vis.add_geometry(pc)
    vis.get_render_option().point_size = point_size
    vis.run()
    vis.destroy_window()

    picked = vis.get_picked_points()
    return anchor_ids | set(int(i) for i in picked)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 3: mark the table-attached (anchor) region of "
                    "plush_template_world.obj.")
    default_dir = os.path.join('data', 'meshes', '20260819_GingerBreadOctopus_01')
    parser.add_argument('--mesh', default=os.path.join(default_dir, 'plush_template_world.obj'))
    parser.add_argument('--observed-surface', default=None,
                         help="Defaults to <mesh without extension>_observed_surface.npy "
                              "(Step 2's sidecar mask).")
    parser.add_argument('--dilation-hops', type=int, default=2,
                         help="How many mesh-edge hops into the observed rim to grow the "
                              "automatic anchor region from the synthesized bottom cap. "
                              "Default 2 is a first-cut guess, not yet tuned against the "
                              "real mesh.")
    parser.add_argument('--max-edge-length', type=float, default=0.02,
                         help="Never traverse a mesh edge longer than this (metres) during "
                              "dilation. Default 0.02 (2cm), picked 2026-09-02 against the "
                              "real plush_template_world.obj: median edge length is ~4.5mm "
                              "and the 99th percentile ~33mm, but a handful of degenerate "
                              "edges from this mesh's known self-intersecting-triangle "
                              "defect run 55-74mm and, left unbounded, let a single mesh hop "
                              "jump straight from the table-height cap to the object's main "
                              "body. Pass 0 (or a negative number) to disable the bound.")
    parser.add_argument('--mesh-alignment', default='mesh_alignment_coarse_4tag_20260825.json',
                         help="Used to resolve the fitted table plane (same file/pattern as "
                              "complete_bottom.py's Step 2) so dilation can be restricted to "
                              "the bottom/side surface only -- see --max-up-dot.")
    parser.add_argument('--session', default=os.path.join(
        'scripts', 'rig_tracking', 'data', 'c4_static_registration_final_20260824'),
        help="Session used to fit the table plane when --mesh-alignment lacks one "
             "(see segment_plush.resolve_table_plane).")
    parser.add_argument('--max-up-dot', type=float, default=0.0,
                         help="Never dilate onto a vertex whose normal's dot product with the "
                              "table plane's upward normal exceeds this -- i.e. restrict the "
                              "anchor region to the bottom/side surface, never a clearly "
                              "upward-facing one (e.g. the top of a tentacle right next to its "
                              "table-contact base). Default 0.0 (strict: no upward-facing "
                              "component at all) is the literal 'bottom surface only' reading, "
                              "picked 2026-09-02 after real data showed unrestricted dilation "
                              "reaching the top of a tentacle within 2 hops; not yet tuned "
                              "against how much real anchor coverage it costs. Pass a negative "
                              "number to disable this bound entirely (old behavior).")
    parser.add_argument('--max-height', type=float, default=0.01,
                         help="Never dilate onto a vertex more than this height (metres) above "
                              "the fitted table plane -- a direct, orientation-independent "
                              "backstop on top of --max-up-dot, for saddle-shaped patches (e.g. "
                              "the outside of a curl where a tentacle flares into the body) "
                              "that face sideways/down and so pass the orientation check, yet "
                              "already sit well above the table. Default 0.01 (1cm) picked "
                              "2026-09-02 against the real plush_template_world.obj (whole "
                              "object is ~9cm tall; the orientation-only dilation's own real "
                              "additions ranged 0.25-1.57cm above the plane, so 1cm trims the "
                              "highest tail of those, not all of them) -- a small threshold, "
                              "not yet tuned beyond that. Pass a negative number to disable.")
    parser.add_argument('--min-face-normal-dot', type=float, default=0.0,
                         help="Never dilate across a mesh edge whose 2 adjacent faces' normals "
                              "have a dot product below this. Catches what --max-up-dot/"
                              "--max-height can't: the real mesh's tentacles reconstruct as two "
                              "near-coincident 'double-wall' sheets (outer + inner) rather than "
                              "one continuous surface, stitched together at scattered edges "
                              "where the two sheets' faces locally oppose each other (confirmed "
                              "2026-09-02: 763/8196 well-formed 2-face edges on the real mesh "
                              "have normal dot < 0). The inner sheet can locally mirror the "
                              "outer sheet's height and orientation closely enough to pass both "
                              "of those bounds, then dilation re-emerges near the surface "
                              "elsewhere, looking like a disconnected island next to (not "
                              "touching) the true anchor rim. Default 0.0 (strict: no edge "
                              "crossing is allowed once the two faces disagree at all) -- not "
                              "yet tuned beyond that. Pass -1.0 (or lower) to disable, since a "
                              "dot product can never go below -1.0.")
    parser.add_argument('--interactive', action='store_true',
                         help="Open a 3D picker to add more anchor vertices on top of the "
                              "automatic default. Needs a real mouse/GUI session.")
    parser.add_argument('--output', default=os.path.join(default_dir, 'anchor_region.json'))
    return parser.parse_args()


def main():
    args = parse_args()
    observed_surface_path = args.observed_surface or (
        os.path.splitext(args.mesh)[0] + '_observed_surface.npy')

    with open(args.mesh_alignment) as f:
        alignment = json.load(f)
    plane_point, plane_normal = sp.resolve_table_plane(alignment, args.session)
    print(f"Table plane: point={plane_point}, normal={plane_normal}")

    mesh = o3d.io.read_triangle_mesh(args.mesh, enable_post_processing=True)
    if len(mesh.vertices) == 0:
        raise ValueError(f"failed to load any geometry from {args.mesh}")
    observed_surface = np.load(observed_surface_path)
    if len(observed_surface) != len(mesh.vertices):
        raise ValueError(f"observed_surface has {len(observed_surface)} entries but {args.mesh} "
                          f"has {len(mesh.vertices)} vertices -- mismatched files?")

    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    max_edge_length = args.max_edge_length if args.max_edge_length > 0 else None
    max_up_dot = args.max_up_dot if args.max_up_dot >= 0 else None
    max_height = args.max_height if args.max_height >= 0 else None
    min_face_normal_dot = args.min_face_normal_dot if args.min_face_normal_dot > -1.0 else None
    anchor_ids = automatic_anchor_region(mesh.triangles, observed_surface,
                                          dilation_hops=args.dilation_hops,
                                          vertices=np.asarray(mesh.vertices),
                                          max_edge_length=max_edge_length,
                                          vertex_normals=np.asarray(mesh.vertex_normals),
                                          plane_normal=plane_normal,
                                          max_up_dot=max_up_dot,
                                          plane_point=plane_point,
                                          max_height=max_height,
                                          triangle_normals=np.asarray(mesh.triangle_normals),
                                          min_face_normal_dot=min_face_normal_dot)
    print(f"Automatic anchor region: {len(anchor_ids)}/{len(mesh.vertices)} vertices "
          f"({int((~np.asarray(observed_surface, dtype=bool)).sum())} synthesized + "
          f"{args.dilation_hops}-hop dilation into the observed rim, "
          f"max_edge_length={max_edge_length}, max_up_dot={max_up_dot}, "
          f"max_height={max_height}, min_face_normal_dot={min_face_normal_dot}).")

    method = 'automatic'
    if args.interactive:
        anchor_ids = interactive_add_anchor_vertices(mesh, anchor_ids)
        method = 'automatic+interactive'
        print(f"After interactive refinement: {len(anchor_ids)}/{len(mesh.vertices)} vertices.")

    with open(args.output, 'w') as f:
        json.dump({
            'mesh': args.mesh,
            'observed_surface': observed_surface_path,
            'dilation_hops': args.dilation_hops,
            'max_edge_length': max_edge_length,
            'max_up_dot': max_up_dot,
            'max_height': max_height,
            'min_face_normal_dot': min_face_normal_dot,
            'plane_point': np.asarray(plane_point).tolist(),
            'plane_normal': np.asarray(plane_normal).tolist(),
            'method': method,
            'n_vertices_total': len(mesh.vertices),
            'anchor_vertex_ids': sorted(int(i) for i in anchor_ids),
        }, f, indent=2)
    print(f"Wrote {args.output}")


if __name__ == '__main__':
    main()
