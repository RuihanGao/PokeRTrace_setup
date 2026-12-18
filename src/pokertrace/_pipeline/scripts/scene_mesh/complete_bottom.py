"""Complete the missing bottom surface of the segmented plush mesh (plan Step 2):
detect the open boundary loop(s) left where the plush meets the table (Step 1's
`plush_fused.obj` is segmented above the table plane and has no geometry below
it), project each loop down onto the fitted table plane, triangulate a flat cap
there, and connect the cap back to the observed rim with a triangulated
"skirt" -- a mild, deliberately un-fancy transition, per the plan's "do not
over-smooth the observed surface".

Output is `plush_template_world.obj` -- vertex-colored, not textured (see
`bake_vertex_colors` docstring for why) -- plus a sidecar
`*_observed_surface.npy` bool mask (True = carried over from Step 1, False =
synthesized here), since OBJ has no native per-vertex boolean attribute slot.

**Why an Eulerian decomposition, not just a boundary walk:** a real, messy
scan's open-boundary graph isn't always a clean simple cycle -- this
pipeline's mesh inherits a large fraction of self-intersecting triangles from
Step 1 (see `plush_fused.obj`'s notes), and on the real mesh 37 of its ~98
boundary-edge connected components have at least one vertex touching 4 or 6
boundary edges instead of 2 (a "branch point" where multiple would-be loops
meet). Every vertex nonetheless has *even* boundary-edge degree, without
exception: for any triangle mesh this is a general topological fact (the
mod-2 boundary of a mod-2 boundary is always zero), not a property special to
this scan. An even-degree connected graph always has an Eulerian circuit, and
any closed walk decomposes exactly into edge-disjoint simple cycles (see
`eulerian_circuit` / `decompose_into_simple_cycles`) -- so every boundary
component, branching or not, can always be split into genuine simple cycles
first, each of which is then closed with the same reliable ordered-ring
skirt + `triangulate_ring` cap.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import open3d as o3d
from scipy.spatial import Delaunay, cKDTree

sys.path.append(os.path.dirname(__file__))
import segment_plush as sp
import pick_board_corners as pbc


def compute_edge_triangle_counts(triangles):
    """(unique_edges, counts) -- one row per undirected edge referenced by
    `triangles` (T,3), `unique_edges` sorted (lo, hi) vertex-id pairs."""
    triangles = np.asarray(triangles)
    edges = np.concatenate([
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
    ], axis=0)
    edges = np.sort(edges, axis=1)
    return np.unique(edges, axis=0, return_counts=True)


def boundary_edges(triangles):
    """Edges referenced by exactly one triangle -- the mesh's open-boundary
    edges (a watertight mesh has none)."""
    unique_edges, counts = compute_edge_triangle_counts(triangles)
    return unique_edges[counts == 1]


def group_boundary_loops(edges):
    """Connected components of the boundary-edge graph, as a list of
    vertex-id arrays. Grouped by connectivity only -- a component need not be
    a single simple cycle (see module docstring); `eulerian_circuit` +
    `decompose_into_simple_cycles` split it into genuine simple cycles."""
    if len(edges) == 0:
        return []
    adjacency = defaultdict(set)
    for a, b in edges:
        adjacency[int(a)].add(int(b))
        adjacency[int(b)].add(int(a))

    visited = set()
    loops = []
    for start in adjacency:
        if start in visited:
            continue
        stack = [start]
        component = []
        visited.add(start)
        while stack:
            v = stack.pop()
            component.append(v)
            for nb in adjacency[v]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        loops.append(np.array(sorted(component)))
    return loops


def edges_within(edges, vertex_ids):
    """Rows of `edges` (E,2) whose both endpoints are in `vertex_ids` --
    recovers one connected component's own edges out of the full boundary
    edge list (exact, since `group_boundary_loops` partitions edges by
    exactly this adjacency)."""
    vertex_set = set(int(v) for v in vertex_ids)
    return np.array([e for e in edges if int(e[0]) in vertex_set and int(e[1]) in vertex_set])


def eulerian_circuit(edges, start):
    """A closed walk visiting every edge of `edges` (a connected, undirected,
    all-even-degree graph -- e.g. one `group_boundary_loops` component)
    exactly once, as a list of vertex ids starting and ending at `start`.
    Standard iterative Hierholzer's algorithm (recursive version blows the
    stack on this scan's larger components)."""
    adjacency = defaultdict(list)
    for a, b in edges:
        adjacency[int(a)].append(int(b))
        adjacency[int(b)].append(int(a))

    stack = [int(start)]
    circuit = []
    while stack:
        v = stack[-1]
        if adjacency[v]:
            u = adjacency[v].pop()
            adjacency[u].remove(v)
            stack.append(u)
        else:
            circuit.append(stack.pop())
    return circuit[::-1]


def decompose_into_simple_cycles(circuit):
    """Split a closed walk `circuit` (list of vertex ids, `circuit[0] ==
    circuit[-1]`) into edge-disjoint simple cycles, each returned as a list
    of distinct vertex ids in cyclic order. Standard stack-based extraction:
    push vertices as they're walked; whenever the next vertex is already on
    the stack, the stack segment from that earlier occurrence to the top is
    a simple cycle -- pop it off and continue. Applied to an Eulerian
    circuit, the union of the extracted cycles' edges is exactly the
    original graph's edge set."""
    stack = []
    position = {}
    cycles = []
    for v in circuit:
        if v in position:
            start = position[v]
            cycle = stack[start:]
            cycles.append(cycle)
            for u in cycle:
                del position[u]
            del stack[start:]
        stack.append(v)
        position[v] = len(stack) - 1
    return cycles


def plane_basis(plane_normal):
    """An arbitrary orthonormal (u_axis, v_axis) spanning the plane
    perpendicular to `plane_normal` -- used to get 2D coordinates for
    Delaunay triangulation of points that lie on (or are projected onto) the
    table plane."""
    plane_normal = np.asarray(plane_normal, dtype=np.float64)
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    arbitrary = np.array([1.0, 0.0, 0.0]) if abs(plane_normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_axis = np.cross(plane_normal, arbitrary)
    u_axis /= np.linalg.norm(u_axis)
    v_axis = np.cross(plane_normal, u_axis)
    return u_axis, v_axis


def project_to_plane(points, plane_point, plane_normal):
    plane_point = np.asarray(plane_point, dtype=np.float64)
    plane_normal = np.asarray(plane_normal, dtype=np.float64)
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    points = np.asarray(points, dtype=np.float64)
    signed_dist = (points - plane_point) @ plane_normal
    return points - signed_dist[:, None] * plane_normal


def points_in_polygon(query_2d, polygon_2d):
    """Ray-casting point-in-polygon test. `query_2d` (Q,2), `polygon_2d`
    (N,2) an ordered ring (need not be convex). Returns (Q,) bool."""
    query_2d = np.asarray(query_2d, dtype=np.float64)
    polygon_2d = np.asarray(polygon_2d, dtype=np.float64)
    x, y = query_2d[:, 0], query_2d[:, 1]
    n = len(polygon_2d)
    inside = np.zeros(len(query_2d), dtype=bool)
    for i in range(n):
        x1, y1 = polygon_2d[i]
        x2, y2 = polygon_2d[(i + 1) % n]
        crosses_scanline = (y1 > y) != (y2 > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            x_intersect = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        inside ^= crosses_scanline & (x < x_intersect)
    return inside


def smooth_graph(points_2d, edges, iterations=2, alpha=0.3):
    """Mild Laplacian smoothing of `points_2d` (N,2) using the actual graph
    adjacency `edges` (local index pairs) -- each point moves toward the mean
    of its real graph neighbors (for a plain ring, where every vertex has
    exactly 2 neighbors, this is the usual prev/next-average smoothing).
    Deliberately applied only to synthesized ring points (never the observed
    rim itself) -- per the plan's "do not over-smooth the observed surface" --
    to soften jitter the ragged real boundary would otherwise carry straight
    down onto the flat table-plane cap. A vertex with no recorded neighbor is
    left unchanged."""
    pts = np.asarray(points_2d, dtype=np.float64).copy()
    n = len(pts)
    neighbor_lists = [[] for _ in range(n)]
    for a, b in edges:
        neighbor_lists[int(a)].append(int(b))
        neighbor_lists[int(b)].append(int(a))
    for _ in range(iterations):
        new_pts = pts.copy()
        for i in range(n):
            neighbors = neighbor_lists[i]
            if neighbors:
                new_pts[i] = (1 - alpha) * pts[i] + alpha * pts[neighbors].mean(axis=0)
        pts = new_pts
    return pts


def triangulate_ring(ring_2d):
    """Fill the polygon bounded by ordered ring points `ring_2d` (N,2).
    scipy has no constrained-Delaunay/ear-clipping routine, and this repo has
    neither `shapely` nor `triangle` installed, so this triangulates
    [ring points + one centroid Steiner point] with a plain 2D Delaunay and
    keeps only the simplices whose centroid falls inside the ring polygon --
    handles the mild concavity a real organic table-contact rim has (a bare
    fan from the centroid alone produces geometrically wrong/inverted
    triangles on concave rims).

    Every sequential ring edge (i, i+1) is then guaranteed to be covered by
    at least one returned triangle -- falling back to an explicit
    (i, i+1, centroid) triangle for any edge the Delaunay+filter step
    happened to skip (a real, irregular, possibly-concave rim isn't
    guaranteed to have one; without this, `complete_bottom`'s skirt (which
    always uses every sequential ring edge) would have no matching cap
    triangle on that edge, leaving a topologically-open sliver rather than
    a closed seam). This is a correctness guarantee, not a quality one -- a
    fallback triangle can be geometrically degenerate/overlapping on a
    strongly concave rim, but per this project's "mild, not over-smoothed"
    V1 scope that's an acceptable trade-off against leaving the mesh open.

    `ring_2d` must trace a genuine simple cycle (no repeated vertex, no
    self-intersection when connected in order) -- `complete_bottom` only
    ever calls this on cycles produced by `decompose_into_simple_cycles`.

    Returns triangle index triples into `np.vstack([ring_2d, centroid])`
    (index `len(ring_2d)` is the centroid)."""
    n = len(ring_2d)
    centroid = ring_2d.mean(axis=0)
    all_pts = np.vstack([ring_2d, centroid[None, :]])
    simplices = Delaunay(all_pts).simplices
    tri_centroids = all_pts[simplices].mean(axis=1)
    kept = simplices[points_in_polygon(tri_centroids, ring_2d)]

    covered = set()
    for tri in kept:
        ring_members = set(v for v in tri if v != n)
        for i in range(n):
            j = (i + 1) % n
            if i in ring_members and j in ring_members:
                covered.add(i)

    fallback = [[i, (i + 1) % n, n] for i in range(n) if i not in covered]
    if fallback:
        kept = np.concatenate([kept, np.array(fallback)], axis=0)
    return kept


def remap_observed_surface(source_vertices, observed_surface, target_vertices, tol=1e-5):
    """Carry `observed_surface` (aligned to `source_vertices`) over to
    `target_vertices` by position match, returning a bool array of
    `len(target_vertices)`.

    Needed because the sidecar `.npy` mask must be aligned to the mesh as
    *downstream scripts read it back*, not as it was built in memory, and the
    OBJ round-trip is not vertex-count-preserving: Open3D's writer emits one
    vertex per triangle corner and formats positions with 6 decimals, and its
    reader (`enable_post_processing=True`, which every consumer of
    `plush_template_world.obj` uses) then re-merges them by position+normal.
    On the real mesh 2026-09-03 that turned 3248 written vertices into 3235
    read-back ones and broke the mask alignment outright; before the Step 2
    arc fix the two counts happened to agree, so this was a latent bug, not a
    new one.

    A target vertex that matches several source vertices is marked
    **synthesized** if any of them was (`observed=False` wins): such a
    collision only happens between coincident positions, which on this mesh
    means a table-plane cap vertex, and it should keep seeding Step 3's anchor
    region. Raises if a target vertex matches no source vertex at all."""
    source_vertices = np.asarray(source_vertices, dtype=np.float64)
    target_vertices = np.asarray(target_vertices, dtype=np.float64)
    observed_surface = np.asarray(observed_surface, dtype=bool)
    tree = cKDTree(source_vertices)
    out = np.ones(len(target_vertices), dtype=bool)
    for i, matches in enumerate(tree.query_ball_point(target_vertices, tol)):
        if not matches:
            raise ValueError(f"remap_observed_surface: target vertex {i} "
                              f"{target_vertices[i]} has no source vertex within {tol}")
        out[i] = observed_surface[matches].all()
    return out


def near_table_arcs(cycle_heights, max_rim_height):
    """Split one boundary cycle into the contiguous stretches that actually lie
    near the table plane. Returns a list of `(indices_into_the_cycle, closed)`
    pairs, where `closed` is True only when the *entire* cycle is inside the
    band (so it can be capped as a full ring, exactly as before this bound
    existed) and False for a partial arc.

    **Why this exists (root-caused 2026-09-03).** `complete_bottom` originally
    gated a cycle on its *mean* height above the table (`cap_height`), then
    projected every one of its vertices down onto the table plane. On the real
    `plush_fused.obj` that is badly wrong: its largest qualifying cycle has 106
    vertices whose heights run from 0.2mm up to **74mm** on an object only
    89mm tall (mean 21mm, so it sails through a 30mm mean gate). That cycle is
    not a table-contact rim -- it hugs the table over one long stretch and then
    climbs continuously up the side of a tentacle (verified: consecutive edge
    lengths along it are an ordinary 2-17mm, so it is one well-formed boundary,
    not a degenerate jump). Skirting all of it down to the table built a ~74mm
    vertical curtain of synthesized geometry *inside and above* the object, and
    since every skirt triangle touches a synthesized (`observed_surface ==
    False`) vertex, Step 3's anchor seed -- and any face-level rendering of it
    -- reached from the table all the way up above the tentacles. That is the
    "double-wall anchor region" symptom reported by the user; the earlier
    opposing-face-normal seam theory (see `mark_anchor_region.build_edge_normal_dots`)
    was a real property of this mesh but not the cause of it.

    `max_rim_height=None` disables the split (whole cycle, closed) -- the old
    behavior, kept for synthetic meshes whose rim is trusted to be flat."""
    heights = np.asarray(cycle_heights, dtype=np.float64)
    n = len(heights)
    if n == 0:
        return []
    if max_rim_height is None:
        return [(list(range(n)), True)]
    low = heights <= max_rim_height
    if low.all():
        return [(list(range(n)), True)]
    if not low.any():
        return []
    # Start the circular scan at a vertex that is *out* of the band, so a low
    # run wrapping across index 0 comes back as one arc rather than two.
    start = int(np.flatnonzero(~low)[0])
    arcs, current = [], []
    for k in range(n):
        i = (start + k) % n
        if low[i]:
            current.append(i)
        elif current:
            arcs.append((current, False))
            current = []
    if current:
        arcs.append((current, False))
    return arcs


def bake_vertex_colors(mesh):
    """Per-vertex RGB in [0,1] for `mesh`: its own vertex colors if present,
    else baked down from its UV texture (`pick_board_corners`'s existing,
    already-fixed corner-average bake). Raises if neither is available.

    Deliberately produces per-vertex color rather than re-extending the UV
    texture atlas for the new bottom-cap geometry: the synthesized cap/skirt
    vertices have no natural place in the existing multi-chart atlas, and
    hand-editing that atlas (new UV islands + new painted texels) is a lot of
    fragile machinery for geometry whose appearance downstream tracking never
    looks at (only the 2D camera pixels are tracked, not the mesh texture).
    `plush_template_world.obj` is therefore vertex-colored, not textured --
    a deliberate deviation from the plan's "(+ texture/mtl)" output note,
    logged in `_plans/2026-08-27_plush_tracking_dataset_pipeline.md`."""
    if mesh.has_vertex_colors():
        return np.asarray(mesh.vertex_colors)
    baked = pbc.bake_texture_to_vertex_colors(mesh)
    if baked is None:
        raise ValueError("bake_vertex_colors: mesh has neither vertex colors nor a "
                          "texture to bake colors from")
    return baked


def complete_bottom(mesh, plane_point, plane_normal, cap_height=0.03,
                     min_loop_vertices=3, smoothing_iterations=2, smoothing_alpha=0.3,
                     max_rim_height=None):
    """Step 2 end-to-end. Every open-boundary connected component of `mesh`
    is first decomposed into genuine simple cycles (see module docstring --
    always possible, since boundary-edge degree is provably even everywhere),
    then each cycle is split into its near-table arcs (`near_table_arcs`,
    `max_rim_height`; pass None to keep the whole cycle as one closed ring).
    For every resulting arc with at least `min_loop_vertices`
    vertices AND a mean height above the table plane at/below `cap_height`,
    synthesize:

    - a "skirt" of triangles connecting the observed rim down to a new ring
      of vertices projected onto the table plane (mildly smoothed, per
      `smooth_graph`)
    - a flat triangulated cap filling that ring (`triangulate_ring`)

    An arc that is only part of its cycle is capped with the ring still closed
    (the chord between the arc's two endpoints, both of which are near the
    table by construction, gets a cap triangle) but the *skirt* is not wrapped
    across that chord -- so the climbing part of the cycle is simply left open
    rather than dragged down to the table. See `near_table_arcs` for the real-
    data measurements that make this necessary.

    Both thresholds matter on real (messy) scans: this pipeline's mesh
    inherits a large fraction of self-intersecting triangles from Step 1
    (see `plush_fused.obj`'s notes) that fragment into many small spurious
    boundary loops scattered across the body, not just at the true
    table-contact rim -- on the real `plush_fused.obj`, most of its ~100+
    decomposed simple cycles are a single degenerate 3-vertex sliver.
    `cap_height` alone can't filter those out when the whole segmented
    object is short (every vertex within ~9cm of the table plane here), so
    `min_loop_vertices` (default 3, i.e. a no-op, since the CLI raises it
    for real data -- see parse_args) is needed alongside it.

    New-vertex colors come from a KDTree nearest-neighbor lookup against the
    original (observed) vertex colors -- never a flat fill.

    Returns (new_mesh, observed_surface) where `observed_surface` is a
    `(len(new_mesh.vertices),)` bool array, True for the first
    `len(mesh.vertices)` entries (carried over unchanged) and False for every
    vertex synthesized here. Raises ValueError if no cycle qualifies
    (nothing to cap)."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.triangles)
    n_observed = len(vertices)

    observed_colors = bake_vertex_colors(mesh)
    kdtree = cKDTree(vertices)

    plane_point = np.asarray(plane_point, dtype=np.float64)
    plane_normal_unit = np.asarray(plane_normal, dtype=np.float64)
    plane_normal_unit = plane_normal_unit / np.linalg.norm(plane_normal_unit)
    heights_all = (vertices - plane_point) @ plane_normal_unit
    u_axis, v_axis = plane_basis(plane_normal_unit)

    all_boundary_edges = boundary_edges(triangles)
    components = group_boundary_loops(all_boundary_edges)

    simple_cycles = []
    for component in components:
        component_edges = edges_within(all_boundary_edges, component)
        circuit = eulerian_circuit(component_edges, start=int(component[0]))
        for cycle in decompose_into_simple_cycles(circuit):
            simple_cycles.append(np.array(cycle))

    out_vertices = [vertices]
    out_colors = [observed_colors]
    out_triangles = [triangles]
    out_observed = [np.ones(n_observed, dtype=bool)]

    next_index = n_observed
    n_capped = 0
    n_arcs_split = 0
    for cycle_ids in simple_cycles:
        arcs = near_table_arcs(heights_all[cycle_ids], max_rim_height)
        if len(arcs) != 1 or not arcs[0][1]:
            n_arcs_split += 1
        for arc_indices, closed in arcs:
            ordered_ids = cycle_ids[arc_indices]
            if len(ordered_ids) < min_loop_vertices or heights_all[ordered_ids].mean() > cap_height:
                continue
            n_capped += 1

            rim_points = vertices[ordered_ids]
            table_points = project_to_plane(rim_points, plane_point, plane_normal_unit)

            centroid = table_points.mean(axis=0)
            rel = table_points - centroid
            ring_2d = np.stack([rel @ u_axis, rel @ v_axis], axis=1)
            n_ring = len(ordered_ids)
            # Smooth along the arc's real adjacency only: on an open arc the
            # two endpoints are not neighbors, so wrapping here would pull them
            # toward each other across the (possibly long) chord.
            n_smoothing_edges = n_ring if closed else n_ring - 1
            ring_edges = np.array([[i, (i + 1) % n_ring] for i in range(n_smoothing_edges)])
            ring_2d = smooth_graph(ring_2d, ring_edges, iterations=smoothing_iterations,
                                    alpha=smoothing_alpha)
            ring_points_smoothed = (centroid + ring_2d[:, 0:1] * u_axis
                                     + ring_2d[:, 1:2] * v_axis)

            ring_vertex_indices = next_index + np.arange(n_ring)
            next_index += n_ring

            skirt_triangles = []
            for i in range(n_ring if closed else n_ring - 1):
                j = (i + 1) % n_ring
                rim_a, rim_b = ordered_ids[i], ordered_ids[j]
                ring_a, ring_b = ring_vertex_indices[i], ring_vertex_indices[j]
                skirt_triangles.append([rim_a, rim_b, ring_b])
                skirt_triangles.append([rim_a, ring_b, ring_a])
            skirt_triangles = np.array(skirt_triangles)

            cap_local_tris = triangulate_ring(ring_2d)
            centroid_index = next_index
            next_index += 1
            local_to_global = np.append(ring_vertex_indices, centroid_index)
            cap_triangles = local_to_global[cap_local_tris]

            ring_colors = observed_colors[kdtree.query(ring_points_smoothed)[1]]
            centroid_color = observed_colors[kdtree.query(centroid[None, :])[1]]

            out_vertices.append(ring_points_smoothed)
            out_vertices.append(centroid[None, :])
            out_colors.append(ring_colors)
            out_colors.append(centroid_color)
            out_triangles.append(skirt_triangles)
            out_triangles.append(cap_triangles)
            out_observed.append(np.zeros(n_ring + 1, dtype=bool))

    if n_capped == 0:
        raise ValueError(f"complete_bottom: no near-table boundary arc found with >= "
                          f"{min_loop_vertices} vertices and mean height <= "
                          f"cap_height={cap_height} above the table plane "
                          f"(max_rim_height={max_rim_height}) -- nothing to cap")
    print(f"complete_bottom: capped {n_capped} near-table arc(s) from "
          f"{len(simple_cycles)} simple cycle(s); {n_arcs_split} cycle(s) were split by "
          f"max_rim_height={max_rim_height}")

    new_mesh = o3d.geometry.TriangleMesh()
    new_mesh.vertices = o3d.utility.Vector3dVector(np.concatenate(out_vertices, axis=0))
    new_mesh.triangles = o3d.utility.Vector3iVector(np.concatenate(out_triangles, axis=0))
    new_mesh.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(out_colors, axis=0))
    new_mesh.compute_vertex_normals()
    observed_surface = np.concatenate(out_observed, axis=0)
    return new_mesh, observed_surface


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 2: close the missing bottom of the segmented plush mesh by "
                    "capping the table-contact boundary loop(s) with a flat cap on the "
                    "fitted table plane.")
    default_dir = os.path.join('data', 'meshes', '20260819_GingerBreadOctopus_01')
    parser.add_argument('--mesh', default=os.path.join(default_dir, 'plush_fused.obj'),
                         help="Step 1's final segmented mesh (fused SAM2 + color-hack).")
    parser.add_argument('--mesh-alignment', default='mesh_alignment_coarse_4tag_20260825.json')
    parser.add_argument('--session', default=os.path.join(
        'scripts', 'rig_tracking', 'data', 'c4_static_registration_final_20260824'),
        help="Session used to fit the table plane when --mesh-alignment lacks one "
             "(see segment_plush.resolve_table_plane).")
    parser.add_argument('--cap-height', type=float, default=0.03,
                         help="Only cap boundary cycles whose mean height above the fitted "
                              "table plane is at/below this (metres). Default 0.03 is a "
                              "first-cut guess (not yet tuned against the real "
                              "plush_fused.obj) meant to catch the true table-contact "
                              "opening while excluding any unrelated boundary cycle caused "
                              "by this pipeline's known self-intersecting-triangle "
                              "artifact elsewhere in the mesh.")
    parser.add_argument('--max-rim-height', type=float, default=0.01,
                         help="Never project a boundary vertex more than this height (metres) "
                              "above the fitted table plane down onto the table -- each "
                              "boundary cycle is split into its contiguous near-table arcs "
                              "first and only those are capped (see near_table_arcs). "
                              "Default 0.01 (1cm), matching mark_anchor_region.py's own "
                              "--max-height band. **This is the discriminator that matters**: "
                              "--cap-height only looks at a cycle's *mean* height, and on the "
                              "real plush_fused.obj (measured 2026-09-03) the largest "
                              "qualifying cycle spans 0.2mm-74mm on an 89mm-tall object with a "
                              "mean of just 21mm, so it passed the 30mm mean gate and got "
                              "skirted into a 74mm vertical curtain of fake 'table-attached' "
                              "geometry reaching above the tentacles. Pass a negative number "
                              "to disable (restores the pre-2026-09-03 behavior).")
    parser.add_argument('--min-loop-vertices', type=int, default=8,
                         help="Only cap near-table boundary arcs with at least this many "
                              "vertices. Rejects the degenerate 3-vertex slivers that this "
                              "mesh's known self-intersecting-triangle artifact fragments into "
                              "(most of plush_fused.obj's ~130 decomposed simple cycles are "
                              "one such sliver, not the table-contact rim) -- cap_height alone "
                              "can't separate those since the whole segmented object sits "
                              "within ~9cm of the table plane, so this size floor is needed "
                              "too. Default lowered from 20 to 8 on 2026-09-03 because the "
                              "floor now applies to the *arc* rather than the whole cycle, and "
                              "the real mesh's near-table arcs run 8-25 vertices (a floor of "
                              "20 would keep only 1 of 18).")
    parser.add_argument('--smoothing-iterations', type=int, default=2)
    parser.add_argument('--smoothing-alpha', type=float, default=0.3)
    parser.add_argument('--output', default=os.path.join(default_dir, 'plush_template_world.obj'))
    parser.add_argument('--observed-surface-output', default=None,
                         help="Defaults to <output without extension>_observed_surface.npy")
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
    print(f"Input mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    new_mesh, observed_surface = complete_bottom(
        mesh, plane_point, plane_normal, cap_height=args.cap_height,
        min_loop_vertices=args.min_loop_vertices,
        smoothing_iterations=args.smoothing_iterations, smoothing_alpha=args.smoothing_alpha,
        max_rim_height=(args.max_rim_height if args.max_rim_height >= 0 else None))
    print(f"Completed mesh: {len(new_mesh.vertices)} vertices, {len(new_mesh.triangles)} "
          f"triangles ({int(observed_surface.sum())} observed, "
          f"{int((~observed_surface).sum())} synthesized)")

    o3d.io.write_triangle_mesh(args.output, new_mesh)

    # Align the sidecar mask to the mesh as downstream scripts read it back --
    # the OBJ round-trip is not vertex-count-preserving (see
    # remap_observed_surface).
    reread = o3d.io.read_triangle_mesh(args.output, enable_post_processing=True)
    reread_vertices = np.asarray(reread.vertices)
    if len(reread_vertices) != len(new_mesh.vertices):
        print(f"Note: OBJ round-trip merged {len(new_mesh.vertices) - len(reread_vertices)} "
              f"vertices ({len(new_mesh.vertices)} written -> {len(reread_vertices)} read "
              f"back); remapping the observed_surface mask onto the read-back vertex order.")
    observed_surface = remap_observed_surface(
        np.asarray(new_mesh.vertices), observed_surface, reread_vertices)
    print(f"Sidecar mask aligned to the written mesh: {len(observed_surface)} entries, "
          f"{int(observed_surface.sum())} observed, {int((~observed_surface).sum())} synthesized")

    observed_output = args.observed_surface_output or (
        os.path.splitext(args.output)[0] + '_observed_surface.npy')
    np.save(observed_output, observed_surface)
    print(f"Wrote {args.output} and {observed_output}")


if __name__ == '__main__':
    main()
