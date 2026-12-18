"""Assert-based tests for mark_anchor_region.py (no pytest in this env -- run
directly: `python3 scripts/scene_mesh/test_mark_anchor_region.py`)."""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
import mark_anchor_region as mar


def _grid_mesh(nx, ny):
    """An `nx` x `ny` grid of vertices (unit spacing, z=0), triangulated into
    a flat plane -- vertex `(i, j)` is index `i * ny + j`. Mesh-edge hop
    distance between grid-adjacent vertices is exactly 1, which makes BFS
    dilation distances easy to reason about."""
    vertices = np.array([[i, j, 0.0] for i in range(nx) for j in range(ny)])
    triangles = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            triangles.append([a, b, c])
            triangles.append([a, c, d])
    return vertices, np.array(triangles)


def _idx(i, j, ny):
    return i * ny + j


def test_build_vertex_adjacency_on_a_grid():
    _, triangles = _grid_mesh(3, 3)
    adjacency = mar.build_vertex_adjacency(triangles)
    # center vertex (1,1) of a 3x3 grid touches its 4 edge-neighbors plus 2 of
    # the 4 diagonal corners -- only one diagonal per cell is an edge in this
    # triangulation ((i,j)-(i+1,j+1)), so (0,2) and (2,0) are never connected
    # to (1,1) even though they're diagonally adjacent in the grid.
    center = _idx(1, 1, 3)
    assert adjacency[center] == {
        _idx(0, 0, 3), _idx(1, 0, 3), _idx(0, 1, 3),
        _idx(1, 2, 3), _idx(2, 1, 3), _idx(2, 2, 3),
    }
    # a corner vertex (0,0) only touches its immediate triangle-mates.
    corner = _idx(0, 0, 3)
    assert adjacency[corner] == {_idx(1, 0, 3), _idx(0, 1, 3), _idx(1, 1, 3)}


def test_dilate_by_hops_zero_returns_just_the_seed():
    _, triangles = _grid_mesh(5, 5)
    adjacency = mar.build_vertex_adjacency(triangles)
    seed = [_idx(2, 2, 5)]
    assert mar.dilate_by_hops(adjacency, seed, hops=0) == {_idx(2, 2, 5)}


def test_dilate_by_hops_grows_outward_by_exactly_n_hops():
    _, triangles = _grid_mesh(7, 7)
    adjacency = mar.build_vertex_adjacency(triangles)
    seed = [_idx(3, 3, 7)]  # center of the grid, away from any boundary effects

    one_hop = mar.dilate_by_hops(adjacency, seed, hops=1)
    two_hop = mar.dilate_by_hops(adjacency, seed, hops=2)

    assert one_hop == {_idx(3, 3, 7)} | adjacency[_idx(3, 3, 7)]
    assert one_hop <= two_hop  # monotonically growing
    assert len(two_hop) > len(one_hop)
    # a vertex 3 grid-steps away (straight line, definitely >2 mesh-edge hops
    # given the diagonal-splitting triangulation only shortens some paths)
    # so it must not be swept in.
    far_vertex = _idx(3, 6, 7)
    assert far_vertex not in two_hop


def test_dilate_by_hops_stops_early_when_frontier_exhausted():
    # A tiny 2x2 grid (4 vertices, fully connected within 1 hop of any seed) --
    # asking for 100 hops must not infinite-loop or error.
    _, triangles = _grid_mesh(2, 2)
    adjacency = mar.build_vertex_adjacency(triangles)
    result = mar.dilate_by_hops(adjacency, [0], hops=100)
    assert result == {0, 1, 2, 3}


def test_automatic_anchor_region_includes_all_synthesized_vertices():
    vertices, triangles = _grid_mesh(9, 9)
    observed_surface = np.ones(len(vertices), dtype=bool)
    # mark one corner region (a single vertex) as synthesized
    synthesized_seed = _idx(0, 0, 9)
    observed_surface[synthesized_seed] = False

    anchor_ids = mar.automatic_anchor_region(triangles, observed_surface, dilation_hops=0)
    assert anchor_ids == {synthesized_seed}


def test_automatic_anchor_region_dilates_into_the_observed_rim():
    vertices, triangles = _grid_mesh(9, 9)
    observed_surface = np.ones(len(vertices), dtype=bool)
    synthesized_seed = _idx(4, 4, 9)  # center, symmetric neighborhood
    observed_surface[synthesized_seed] = False

    anchor_0 = mar.automatic_anchor_region(triangles, observed_surface, dilation_hops=0)
    anchor_2 = mar.automatic_anchor_region(triangles, observed_surface, dilation_hops=2)

    assert anchor_0 == {synthesized_seed}
    assert anchor_0 <= anchor_2
    assert len(anchor_2) > len(anchor_0)
    # every anchor vertex is still observed=True except the one true seed --
    # dilation only ever *adds* observed vertices, never removes the seed.
    assert synthesized_seed in anchor_2


def test_dilate_by_hops_does_not_cross_a_degenerate_long_edge():
    # A small grid plus one extra "wormhole" vertex far away, connected
    # straight into the grid by a single degenerate long triangle (this
    # pipeline's real mesh has exactly this defect: a handful of
    # self-intersecting triangles connect table-height vertices directly to
    # ones 5-7cm away despite being only 1 mesh hop apart).
    vertices, triangles = _grid_mesh(5, 5)
    seed = _idx(2, 2, 5)
    far_vertex_id = len(vertices)
    vertices = np.vstack([vertices, [[100.0, 100.0, 100.0]]])
    triangles = np.vstack([triangles, [[seed, seed + 1, far_vertex_id]]])

    adjacency = mar.build_vertex_adjacency(triangles)
    assert far_vertex_id in adjacency[seed]  # sanity: they are graph-adjacent

    unbounded = mar.dilate_by_hops(adjacency, [seed], hops=1)
    bounded = mar.dilate_by_hops(adjacency, [seed], hops=1,
                                  vertices=vertices, max_edge_length=1.0)

    assert far_vertex_id in unbounded  # without a bound, the wormhole is crossed
    assert far_vertex_id not in bounded  # with a bound, it's correctly excluded


def test_automatic_anchor_region_max_edge_length_excludes_a_wormhole_neighbor():
    vertices, triangles = _grid_mesh(5, 5)
    seed = _idx(2, 2, 5)
    far_vertex_id = len(vertices)
    vertices = np.vstack([vertices, [[100.0, 100.0, 100.0]]])
    triangles = np.vstack([triangles, [[seed, seed + 1, far_vertex_id]]])
    observed_surface = np.ones(len(vertices), dtype=bool)
    observed_surface[seed] = False  # seed is the synthesized vertex

    anchor_ids = mar.automatic_anchor_region(triangles, observed_surface, dilation_hops=1,
                                              vertices=vertices, max_edge_length=1.0)
    assert far_vertex_id not in anchor_ids


def test_dilate_by_hops_orientation_bound_blocks_an_upward_facing_neighbor():
    # A flat grid (all normals pointing +z) plus one extra vertex, mesh-adjacent
    # to the seed, whose normal is overridden to point straight up (+z) -- the
    # "top of a tentacle right next to its table-contact base" scenario. The
    # table plane's own normal is also +z, so an upward-facing neighbor should
    # never be reachable once the orientation bound is active.
    vertices, triangles = _grid_mesh(5, 5)
    seed = _idx(2, 2, 5)
    plane_normal = np.array([0.0, 0.0, 1.0])
    vertex_normals = np.tile(plane_normal, (len(vertices), 1))  # everyone faces "up" here

    adjacency = mar.build_vertex_adjacency(triangles)
    unbound = mar.dilate_by_hops(adjacency, [seed], hops=1)
    bound = mar.dilate_by_hops(adjacency, [seed], hops=1, vertex_normals=vertex_normals,
                                plane_normal=plane_normal, max_up_dot=0.0)

    assert len(unbound) > 1  # sanity: normally dilation does grow
    assert bound == {seed}  # every neighbor faces straight up (dot=1.0 > 0.0) -- none traversed


def test_dilate_by_hops_orientation_bound_allows_a_downward_facing_neighbor():
    vertices, triangles = _grid_mesh(5, 5)
    seed = _idx(2, 2, 5)
    plane_normal = np.array([0.0, 0.0, 1.0])
    # everyone faces straight down (dot=-1.0 <= 0.0) -- should all be traversable.
    vertex_normals = np.tile(np.array([0.0, 0.0, -1.0]), (len(vertices), 1))
    adjacency = mar.build_vertex_adjacency(triangles)

    bound = mar.dilate_by_hops(adjacency, [seed], hops=1, vertex_normals=vertex_normals,
                                plane_normal=plane_normal, max_up_dot=0.0)
    unbound = mar.dilate_by_hops(adjacency, [seed], hops=1)
    assert bound == unbound


def test_automatic_anchor_region_orientation_bound_keeps_seed_regardless_of_its_own_normal():
    vertices, triangles = _grid_mesh(9, 9)
    observed_surface = np.ones(len(vertices), dtype=bool)
    synthesized_seed = _idx(4, 4, 9)
    observed_surface[synthesized_seed] = False
    plane_normal = np.array([0.0, 0.0, 1.0])
    # every vertex (including the seed) faces straight up -- a hostile case
    # that would exclude even the seed if the seed weren't unconditionally kept.
    vertex_normals = np.tile(plane_normal, (len(vertices), 1))

    anchor_ids = mar.automatic_anchor_region(
        triangles, observed_surface, dilation_hops=2,
        vertex_normals=vertex_normals, plane_normal=plane_normal, max_up_dot=0.0)
    assert anchor_ids == {synthesized_seed}  # seed kept, but no dilation could occur


def test_dilate_by_hops_height_bound_blocks_a_high_neighbor():
    # Same flat grid, but bump one neighbor of the seed up in z -- a
    # "saddle-shaped patch that faces sideways/down yet sits well above the
    # table" stand-in: give it a normal that still passes the orientation
    # check (facing straight down) even though its height is high.
    vertices, triangles = _grid_mesh(5, 5)
    seed = _idx(2, 2, 5)
    high_neighbor = _idx(2, 3, 5)  # a direct grid-neighbor of the seed
    vertices = vertices.copy()
    vertices[high_neighbor, 2] = 10.0  # far above the table plane (z=0)
    plane_point = np.array([0.0, 0.0, 0.0])
    plane_normal = np.array([0.0, 0.0, 1.0])
    vertex_normals = np.tile(np.array([0.0, 0.0, -1.0]), (len(vertices), 1))  # all face "down"
    adjacency = mar.build_vertex_adjacency(triangles)

    unbound = mar.dilate_by_hops(adjacency, [seed], hops=1)
    bound = mar.dilate_by_hops(adjacency, [seed], hops=1, vertices=vertices,
                                plane_point=plane_point, plane_normal=plane_normal,
                                max_height=1.0)

    assert high_neighbor in unbound  # sanity: normally reachable in 1 hop
    assert high_neighbor not in bound  # height bound excludes it despite a "down"-facing normal


def test_dilate_by_hops_height_bound_allows_a_low_neighbor():
    vertices, triangles = _grid_mesh(5, 5)
    seed = _idx(2, 2, 5)
    plane_point = np.array([0.0, 0.0, 0.0])
    plane_normal = np.array([0.0, 0.0, 1.0])
    adjacency = mar.build_vertex_adjacency(triangles)

    bound = mar.dilate_by_hops(adjacency, [seed], hops=1, vertices=vertices,
                                plane_point=plane_point, plane_normal=plane_normal,
                                max_height=1.0)
    unbound = mar.dilate_by_hops(adjacency, [seed], hops=1)
    assert bound == unbound  # everyone is at z=0 already, well under the 1.0 bound


def test_automatic_anchor_region_height_bound_keeps_seed_regardless_of_its_own_height():
    vertices, triangles = _grid_mesh(9, 9)
    observed_surface = np.ones(len(vertices), dtype=bool)
    synthesized_seed = _idx(4, 4, 9)
    observed_surface[synthesized_seed] = False
    # every vertex (including the seed) sits high above the table -- a
    # hostile case that would exclude even the seed if it weren't
    # unconditionally kept; every potential dilation target also fails the
    # height check, so no dilation can occur either.
    vertices = vertices.copy()
    vertices[:, 2] = 100.0
    plane_point = np.array([0.0, 0.0, 0.0])
    plane_normal = np.array([0.0, 0.0, 1.0])

    anchor_ids = mar.automatic_anchor_region(
        triangles, observed_surface, dilation_hops=2, vertices=vertices,
        max_edge_length=None, plane_point=plane_point, plane_normal=plane_normal,
        max_height=0.01)
    assert anchor_ids == {synthesized_seed}  # seed kept, but no dilation could occur


def _cell_triangle_indices(i, j, ny):
    """Index into `_grid_mesh`'s triangle array of the 2 triangles built for
    grid cell (i, j) -- see `_grid_mesh`'s nested-loop construction order."""
    idx = i * (ny - 1) + j
    return 2 * idx, 2 * idx + 1


def test_build_edge_normal_dots_reports_dot_for_a_shared_diagonal():
    vertices, triangles = _grid_mesh(5, 5)
    triangle_normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(triangles), 1))
    edge_normal_dots = mar.build_edge_normal_dots(triangles, triangle_normals)

    a, c = _idx(2, 2, 5), _idx(3, 3, 5)  # the diagonal shared by cell (2,2)'s 2 triangles
    key = (min(a, c), max(a, c))
    assert key in edge_normal_dots
    assert np.isclose(edge_normal_dots[key], 1.0)


def test_build_edge_normal_dots_negative_for_opposing_normals():
    vertices, triangles = _grid_mesh(5, 5)
    triangle_normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(triangles), 1))
    _, t1 = _cell_triangle_indices(2, 2, 5)
    triangle_normals = triangle_normals.copy()
    triangle_normals[t1] = [0.0, 0.0, -1.0]  # flip one of the 2 triangles sharing the diagonal
    edge_normal_dots = mar.build_edge_normal_dots(triangles, triangle_normals)

    a, c = _idx(2, 2, 5), _idx(3, 3, 5)
    key = (min(a, c), max(a, c))
    assert np.isclose(edge_normal_dots[key], -1.0)


def test_build_edge_normal_dots_omits_boundary_edges():
    vertices, triangles = _grid_mesh(5, 5)
    triangle_normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(triangles), 1))
    edge_normal_dots = mar.build_edge_normal_dots(triangles, triangle_normals)
    # the mesh's outer border edge (0,0)-(1,0) is used by only 1 triangle --
    # no well-defined face pair to compare, so it must be omitted.
    a, b = _idx(0, 0, 5), _idx(1, 0, 5)
    key = (min(a, b), max(a, b))
    assert key not in edge_normal_dots


def test_dilate_by_hops_face_normal_bound_blocks_crossing_a_flipped_seam():
    # This is the real-data failure mode (2026-09-02 user report): the mesh's
    # thin tentacles reconstruct as two near-coincident sheets (outer + inner)
    # stitched together at scattered edges where the two sheets' face normals
    # locally oppose each other. Dilation must not cross such a seam even
    # when it's only 1 mesh-edge hop and well within the length/height/
    # orientation bounds -- those bounds check the *target* vertex in
    # isolation and can't tell it's on the wrong sheet.
    vertices, triangles = _grid_mesh(5, 5)
    seed = _idx(2, 2, 5)
    neighbor = _idx(3, 3, 5)  # reached via the diagonal edge, 1 hop
    triangle_normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(triangles), 1))
    _, t1 = _cell_triangle_indices(2, 2, 5)
    triangle_normals = triangle_normals.copy()
    triangle_normals[t1] = [0.0, 0.0, -1.0]
    edge_normal_dots = mar.build_edge_normal_dots(triangles, triangle_normals)
    adjacency = mar.build_vertex_adjacency(triangles)

    unbound = mar.dilate_by_hops(adjacency, [seed], hops=1)
    bound = mar.dilate_by_hops(adjacency, [seed], hops=1,
                                edge_normal_dots=edge_normal_dots, min_face_normal_dot=0.0)

    assert neighbor in unbound  # sanity: normally reachable in 1 hop
    assert neighbor not in bound  # the seam crossing is blocked


def test_dilate_by_hops_face_normal_bound_allows_a_consistent_neighbor():
    vertices, triangles = _grid_mesh(5, 5)
    seed = _idx(2, 2, 5)
    triangle_normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(triangles), 1))
    edge_normal_dots = mar.build_edge_normal_dots(triangles, triangle_normals)
    adjacency = mar.build_vertex_adjacency(triangles)

    bound = mar.dilate_by_hops(adjacency, [seed], hops=1,
                                edge_normal_dots=edge_normal_dots, min_face_normal_dot=0.0)
    unbound = mar.dilate_by_hops(adjacency, [seed], hops=1)
    assert bound == unbound  # every edge here is normal-consistent (dot=1.0) -- nothing blocked


def test_automatic_anchor_region_face_normal_bound_keeps_seed_regardless_of_its_own_normal():
    vertices, triangles = _grid_mesh(9, 9)
    observed_surface = np.ones(len(vertices), dtype=bool)
    synthesized_seed = _idx(4, 4, 9)
    observed_surface[synthesized_seed] = False
    triangle_normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(triangles), 1))
    # the seed sits right at a seam -- a hostile case that would exclude even
    # the seed if it weren't unconditionally kept.
    _, t1 = _cell_triangle_indices(4, 4, 9)
    triangle_normals = triangle_normals.copy()
    triangle_normals[t1] = [0.0, 0.0, -1.0]

    anchor_ids = mar.automatic_anchor_region(
        triangles, observed_surface, dilation_hops=2,
        triangle_normals=triangle_normals, min_face_normal_dot=0.0)
    assert synthesized_seed in anchor_ids


def test_automatic_anchor_region_face_normal_bound_blocks_a_flipped_diagonal_neighbor():
    vertices, triangles = _grid_mesh(9, 9)
    observed_surface = np.ones(len(vertices), dtype=bool)
    synthesized_seed = _idx(4, 4, 9)
    observed_surface[synthesized_seed] = False
    triangle_normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(triangles), 1))
    _, t1 = _cell_triangle_indices(4, 4, 9)
    triangle_normals = triangle_normals.copy()
    triangle_normals[t1] = [0.0, 0.0, -1.0]
    diagonal_neighbor = _idx(5, 5, 9)

    anchor_bound = mar.automatic_anchor_region(
        triangles, observed_surface, dilation_hops=1,
        triangle_normals=triangle_normals, min_face_normal_dot=0.0)
    anchor_unbound = mar.automatic_anchor_region(
        triangles, observed_surface, dilation_hops=1)

    assert diagonal_neighbor in anchor_unbound
    assert diagonal_neighbor not in anchor_bound


def test_automatic_anchor_region_with_no_synthesized_vertices_is_empty():
    vertices, triangles = _grid_mesh(4, 4)
    observed_surface = np.ones(len(vertices), dtype=bool)
    anchor_ids = mar.automatic_anchor_region(triangles, observed_surface, dilation_hops=3)
    assert anchor_ids == set()


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
