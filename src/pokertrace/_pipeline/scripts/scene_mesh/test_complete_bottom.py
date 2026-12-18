"""Assert-based tests for complete_bottom.py (no pytest in this env -- run directly:
`python3 scripts/scene_mesh/test_complete_bottom.py`)."""
import os
import sys

import numpy as np
import open3d as o3d

sys.path.append(os.path.dirname(__file__))
import complete_bottom as cb


def _box_missing_bottom(half=0.5, z0=0.0, z1=1.0):
    """An axis-aligned box with the bottom face (z=z0) left open -- 8 corners,
    5 faces (top + 4 sides) as 10 triangles. The bottom's 4 edges are the only
    open boundary. `z0` is meant to sit on the table plane (z=0 by default)."""
    v = np.array([
        [-half, -half, z0], [half, -half, z0], [half, half, z0], [-half, half, z0],  # 0-3 bottom ring
        [-half, -half, z1], [half, -half, z1], [half, half, z1], [-half, half, z1],  # 4-7 top ring
    ])
    triangles = np.array([
        [4, 5, 6], [4, 6, 7],              # top
        [0, 5, 4], [0, 1, 5],              # front (y=-half)
        [1, 6, 5], [1, 2, 6],              # right (x=half)
        [2, 7, 6], [2, 3, 7],              # back (y=half)
        [3, 4, 7], [3, 0, 4],              # left (x=-half)
    ])
    return v, triangles


def _combine(*parts):
    all_v, all_t, offset = [], [], 0
    for v, t in parts:
        all_v.append(v)
        all_t.append(t + offset)
        offset += len(v)
    return np.concatenate(all_v), np.concatenate(all_t)


def _make_mesh(vertices, triangles, colors=None):
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    if colors is not None:
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    return mesh


def _polygon_area(points_2d):
    """Shoelace formula."""
    x, y = points_2d[:, 0], points_2d[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def test_boundary_edges_finds_the_open_bottom_of_a_box():
    _, triangles = _box_missing_bottom()
    edges = cb.boundary_edges(triangles)
    edge_set = {tuple(sorted(e)) for e in edges}
    assert edge_set == {(0, 1), (1, 2), (2, 3), (0, 3)}


def test_boundary_edges_empty_for_a_closed_box():
    v, triangles = _box_missing_bottom()
    bottom_cap = np.array([[0, 1, 2], [0, 2, 3]])
    triangles = np.concatenate([triangles, bottom_cap])
    assert len(cb.boundary_edges(triangles)) == 0


def test_group_boundary_loops_finds_a_single_loop():
    _, triangles = _box_missing_bottom()
    edges = cb.boundary_edges(triangles)
    loops = cb.group_boundary_loops(edges)
    assert len(loops) == 1
    assert sorted(loops[0].tolist()) == [0, 1, 2, 3]


def test_group_boundary_loops_returns_empty_for_no_edges():
    assert cb.group_boundary_loops(np.zeros((0, 2), dtype=int)) == []


def test_plane_basis_is_orthonormal_and_perpendicular_to_normal():
    for normal in ([0, 0, 1], [1, 0, 0], [0.3, -0.5, 0.8]):
        u_axis, v_axis = cb.plane_basis(normal)
        normal_unit = np.asarray(normal, dtype=np.float64)
        normal_unit /= np.linalg.norm(normal_unit)
        assert abs(np.linalg.norm(u_axis) - 1.0) < 1e-9
        assert abs(np.linalg.norm(v_axis) - 1.0) < 1e-9
        assert abs(np.dot(u_axis, v_axis)) < 1e-9
        assert abs(np.dot(u_axis, normal_unit)) < 1e-9
        assert abs(np.dot(v_axis, normal_unit)) < 1e-9


def test_eulerian_circuit_visits_every_edge_of_a_simple_square_exactly_once():
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    circuit = cb.eulerian_circuit(edges, start=0)
    assert circuit[0] == circuit[-1] == 0
    walked_edges = {frozenset((circuit[i], circuit[i + 1])) for i in range(len(circuit) - 1)}
    assert walked_edges == {frozenset(e) for e in edges}
    assert len(circuit) == len(edges) + 1


def test_eulerian_circuit_visits_every_edge_of_a_branching_bowtie_exactly_once():
    edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 0]])
    circuit = cb.eulerian_circuit(edges, start=0)
    assert circuit[0] == circuit[-1] == 0
    walked_edge_list = [frozenset((circuit[i], circuit[i + 1])) for i in range(len(circuit) - 1)]
    assert sorted(walked_edge_list, key=str) == sorted([frozenset(e) for e in edges], key=str)


def test_decompose_into_simple_cycles_returns_the_ring_itself_for_a_simple_square():
    circuit = [0, 1, 2, 3, 0]
    cycles = cb.decompose_into_simple_cycles(circuit)
    assert len(cycles) == 1
    assert set(cycles[0]) == {0, 1, 2, 3}
    assert len(cycles[0]) == len(set(cycles[0]))  # no repeated vertex


def test_decompose_into_simple_cycles_splits_a_bowtie_into_two_triangles():
    # An Eulerian circuit of the 0-1-2-0-3-4-0 bowtie visits the shared vertex
    # 0 three times -- decomposition must split it back into the two original
    # triangles, not one figure-eight "cycle" with a repeated vertex.
    circuit = [0, 1, 2, 0, 3, 4, 0]
    cycles = cb.decompose_into_simple_cycles(circuit)
    assert len(cycles) == 2
    cycle_sets = {frozenset(c) for c in cycles}
    assert cycle_sets == {frozenset({0, 1, 2}), frozenset({0, 3, 4})}
    for cycle in cycles:
        assert len(cycle) == len(set(cycle))  # each piece is a genuine simple cycle


def test_points_in_polygon_basic_square():
    polygon = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
    query = np.array([[0.0, 0.0], [5.0, 5.0], [0.99, 0.0]])
    inside = cb.points_in_polygon(query, polygon)
    assert inside.tolist() == [True, False, True]


def _ring_edges(n):
    return np.array([[i, (i + 1) % n] for i in range(n)])


def test_smooth_graph_on_a_ring_keeps_centroid_and_reduces_jitter():
    theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    clean = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    rng = np.random.RandomState(0)
    jittered = clean + rng.normal(scale=0.2, size=clean.shape)

    smoothed = cb.smooth_graph(jittered, _ring_edges(len(jittered)), iterations=3, alpha=0.5)

    assert np.allclose(smoothed.mean(axis=0), jittered.mean(axis=0), atol=0.05)
    radius_jittered = np.linalg.norm(jittered - jittered.mean(axis=0), axis=1)
    radius_smoothed = np.linalg.norm(smoothed - smoothed.mean(axis=0), axis=1)
    assert radius_smoothed.std() < radius_jittered.std()


def test_smooth_graph_leaves_a_vertex_with_no_neighbors_unchanged():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]])
    edges = np.array([[0, 1]])  # vertex 2 has no recorded neighbor
    smoothed = cb.smooth_graph(points, edges, iterations=2, alpha=0.5)
    assert np.allclose(smoothed[2], [5.0, 5.0])


def test_triangulate_ring_covers_a_square_exactly():
    ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
    tris = cb.triangulate_ring(ring)
    all_pts = np.vstack([ring, ring.mean(axis=0)[None, :]])
    area = sum(_polygon_area(all_pts[t]) for t in tris)
    assert abs(area - 4.0) < 1e-9


def test_triangulate_ring_covers_most_of_a_mildly_concave_pentagon():
    # A square with one edge's midpoint dented inward -- mild concavity.
    ring = np.array([[-1, -1], [0, -0.3], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
    true_area = _polygon_area(ring)
    tris = cb.triangulate_ring(ring)
    all_pts = np.vstack([ring, ring.mean(axis=0)[None, :]])
    area = sum(_polygon_area(all_pts[t]) for t in tris)
    assert area > 0.9 * true_area
    assert area <= true_area + 1e-9


def _sequential_ring_edges_all_covered(ring_2d, tris):
    n = len(ring_2d)
    covered = set()
    for tri in tris:
        ring_members = set(v for v in tri if v != n)
        for i in range(n):
            j = (i + 1) % n
            if i in ring_members and j in ring_members:
                covered.add(i)
    return covered == set(range(n))


def test_triangulate_ring_covers_every_sequential_edge_on_a_convex_ring():
    ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
    tris = cb.triangulate_ring(ring)
    assert _sequential_ring_edges_all_covered(ring, tris)


def test_triangulate_ring_covers_every_sequential_edge_on_a_concave_star():
    # A 6-pointed star -- alternating far/near points around the centroid, a
    # strongly concave ring where a naive fan-from-centroid would put some
    # spoke triangles outside the polygon and a plain Delaunay+filter can
    # skip a boundary edge near the inward notches.
    n_points = 12
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    radii = np.where(np.arange(n_points) % 2 == 0, 1.0, 0.4)
    ring = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)

    tris = cb.triangulate_ring(ring)
    assert _sequential_ring_edges_all_covered(ring, tris)


def test_bake_vertex_colors_returns_existing_vertex_colors():
    v, triangles = _box_missing_bottom()
    colors = np.tile([0.2, 0.4, 0.6], (len(v), 1))
    mesh = _make_mesh(v, triangles, colors=colors)
    baked = cb.bake_vertex_colors(mesh)
    assert np.allclose(baked, colors)


def test_bake_vertex_colors_raises_without_colors_or_texture():
    v, triangles = _box_missing_bottom()
    mesh = _make_mesh(v, triangles)
    try:
        cb.bake_vertex_colors(mesh)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_complete_bottom_closes_the_box_and_marks_observed_surface():
    v, triangles = _box_missing_bottom(z0=0.0, z1=1.0)
    # color-code by ring so nearest-neighbor assignment is verifiable: bottom
    # ring (touches the open boundary) red, top ring blue.
    colors = np.zeros((len(v), 3))
    colors[0:4] = [1.0, 0.0, 0.0]
    colors[4:8] = [0.0, 0.0, 1.0]
    mesh = _make_mesh(v, triangles, colors=colors)

    new_mesh, observed_surface = cb.complete_bottom(
        mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1], cap_height=0.03)

    assert len(new_mesh.triangles) > len(triangles)
    assert len(cb.boundary_edges(np.asarray(new_mesh.triangles))) == 0

    assert observed_surface.sum() == len(v)
    assert observed_surface[:len(v)].all()
    assert not observed_surface[len(v):].any()

    new_colors = np.asarray(new_mesh.vertex_colors)
    new_vertex_positions = np.asarray(new_mesh.vertices)
    # every synthesized vertex sits at/near z=0 (the table plane) and got the
    # bottom ring's red, its nearest observed neighbor -- not a flat/uniform
    # fill and not blue (the far top ring's color).
    for i in range(len(v), len(new_mesh.vertices)):
        assert abs(new_vertex_positions[i, 2]) < 1e-9
        assert new_colors[i].tolist() == [1.0, 0.0, 0.0]


def _star_prism_missing_bottom(z0=0.0, z1=1.0, n_points=12):
    """A vertical prism over a 12-point star footprint (concave), closed on
    top and the sides, open at the bottom (z0, meant to sit on the table
    plane) -- exercises `complete_bottom` end-to-end against a genuinely
    concave rim, unlike `_box_missing_bottom`'s convex square."""
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    radii = np.where(np.arange(n_points) % 2 == 0, 1.0, 0.4)
    ring_2d = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    bottom = np.column_stack([ring_2d, np.full(n_points, z0)])
    top = np.column_stack([ring_2d, np.full(n_points, z1)])
    vertices = np.vstack([bottom, top])

    side_triangles = []
    for i in range(n_points):
        j = (i + 1) % n_points
        side_triangles.append([i, j, n_points + j])
        side_triangles.append([i, n_points + j, n_points + i])
    side_triangles = np.array(side_triangles)

    top_local_tris = cb.triangulate_ring(ring_2d)  # index n_points == centroid
    top_centroid = np.append(ring_2d.mean(axis=0), z1)
    top_global_map = np.append(n_points + np.arange(n_points), len(vertices))
    top_triangles = top_global_map[top_local_tris]
    vertices = np.vstack([vertices, top_centroid[None, :]])

    triangles = np.vstack([side_triangles, top_triangles])
    return vertices, triangles


def test_complete_bottom_closes_a_concave_star_shaped_bottom():
    v, triangles = _star_prism_missing_bottom()
    assert len(cb.boundary_edges(triangles)) == 12  # sanity: only the bottom ring is open
    colors = np.tile([0.4, 0.4, 0.4], (len(v), 1))
    mesh = _make_mesh(v, triangles, colors=colors)

    new_mesh, observed_surface = cb.complete_bottom(
        mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1], cap_height=0.03)

    assert len(cb.boundary_edges(np.asarray(new_mesh.triangles))) == 0
    assert observed_surface.sum() == len(v)


def test_complete_bottom_fully_closes_a_branching_boundary_component():
    box_v, box_t = _box_missing_bottom(z0=0.0, z1=1.0)
    # A free-floating "bowtie" pair of triangles elsewhere: low near the table
    # plane and passes min_loop_vertices, and its 5-vertex boundary graph
    # branches at the shared vertex (not a simple cycle) -- `complete_bottom`
    # must decompose it into its two constituent triangles and close each
    # one, not skip it or leave a partial gap.
    bowtie_v = np.array([
        [5.0, 5.0, 0.01], [6.0, 5.0, 0.01], [6.0, 6.0, 0.01],
        [4.0, 5.0, 0.01], [4.0, 4.0, 0.01],
    ])
    bowtie_t = np.array([[0, 1, 2], [0, 3, 4]])
    vertices, triangles = _combine((box_v, box_t), (bowtie_v, bowtie_t))
    colors = np.tile([0.3, 0.3, 0.3], (len(vertices), 1))
    mesh = _make_mesh(vertices, triangles, colors=colors)

    new_mesh, observed_surface = cb.complete_bottom(
        mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1], cap_height=1.0,
        min_loop_vertices=3)

    assert len(cb.boundary_edges(np.asarray(new_mesh.triangles))) == 0
    assert observed_surface.sum() == len(vertices)


def test_complete_bottom_skips_loops_below_min_loop_vertices():
    v, triangles = _box_missing_bottom(z0=0.0, z1=1.0)
    colors = np.tile([0.3, 0.3, 0.3], (len(v), 1))
    mesh = _make_mesh(v, triangles, colors=colors)

    try:
        cb.complete_bottom(mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1],
                            cap_height=0.03, min_loop_vertices=5)
        assert False, "expected ValueError: the box's 4-vertex loop should be skipped"
    except ValueError:
        pass


def test_near_table_arcs_returns_the_whole_cycle_closed_when_every_vertex_is_low():
    arcs = cb.near_table_arcs([0.001, 0.002, 0.001, 0.003], max_rim_height=0.01)
    assert arcs == [([0, 1, 2, 3], True)]


def test_near_table_arcs_returns_nothing_when_no_vertex_is_low():
    assert cb.near_table_arcs([0.05, 0.06, 0.07], max_rim_height=0.01) == []


def test_near_table_arcs_disabled_by_none_returns_the_whole_cycle():
    arcs = cb.near_table_arcs([0.05, 0.001, 0.9], max_rim_height=None)
    assert arcs == [([0, 1, 2], True)]


def test_near_table_arcs_splits_out_the_part_of_a_cycle_that_climbs_away():
    # The real failure mode this guards: one boundary cycle that hugs the table
    # over part of its length and climbs far up the object over the rest. The
    # low part must come back as a single *open* arc (wrapping across index 0),
    # never as a closed ring that would be skirted straight down to the table.
    heights = [0.001, 0.002, 0.05, 0.07, 0.06, 0.003, 0.001]
    arcs = cb.near_table_arcs(heights, max_rim_height=0.01)
    assert arcs == [([5, 6, 0, 1], False)]


def test_near_table_arcs_returns_each_low_run_separately():
    heights = [0.001, 0.002, 0.05, 0.001, 0.002, 0.05]
    arcs = cb.near_table_arcs(heights, max_rim_height=0.01)
    assert arcs == [([3, 4], False), ([0, 1], False)]


def _star_prism_with_a_climbing_rim(z0=0.0, z1=1.0, n_points=12,
                                     climbing=(4, 5, 6, 7), climb_z=0.5):
    """`_star_prism_missing_bottom`, but with part of the open bottom rim lifted
    to `climb_z` -- a stand-in for the real `plush_fused.obj`'s big boundary
    cycle, which hugs the table over most of its length and then climbs up to
    7.4cm on a ~9cm-tall object (measured 2026-09-03). Topology is unchanged;
    only those rim vertices' heights move."""
    v, triangles = _star_prism_missing_bottom(z0=z0, z1=z1, n_points=n_points)
    v = v.copy()
    v[list(climbing), 2] = climb_z
    return v, triangles


def _synthesized_triangle_partners(triangles, n_observed):
    """Every observed vertex id that shares a triangle with a synthesized one."""
    triangles = np.asarray(triangles)
    touches = (triangles >= n_observed).any(axis=1)
    partners = triangles[touches].reshape(-1)
    return set(int(i) for i in partners if i < n_observed)


def test_complete_bottom_never_skirts_a_rim_vertex_above_max_rim_height():
    v, triangles = _star_prism_with_a_climbing_rim()
    n_observed = len(v)
    colors = np.tile([0.4, 0.4, 0.4], (n_observed, 1))
    mesh = _make_mesh(v, triangles, colors=colors)
    max_rim_height = 0.01

    new_mesh, observed_surface = cb.complete_bottom(
        mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1], cap_height=1.0,
        min_loop_vertices=4, max_rim_height=max_rim_height)

    new_v = np.asarray(new_mesh.vertices)
    new_t = np.asarray(new_mesh.triangles)
    assert not observed_surface[n_observed:].any()
    # every synthesized vertex landed on the table plane
    assert np.abs(new_v[n_observed:, 2]).max() < 1e-9
    # ...and no synthesized triangle reaches up to a rim vertex above the band,
    # which is exactly the "anchor region climbs above the tentacles" symptom.
    partners = _synthesized_triangle_partners(new_t, n_observed)
    assert partners, "expected the low part of the rim to still be skirted"
    assert max(new_v[i, 2] for i in partners) <= max_rim_height + 1e-9
    assert partners.isdisjoint({4, 5, 6, 7})


def test_complete_bottom_without_max_rim_height_does_skirt_the_climbing_rim():
    # Documents the pre-2026-09-03 behavior the bound above fixes: with no
    # per-vertex bound, the whole cycle passes the *mean*-height `cap_height`
    # gate and its 0.5m-high vertices get projected straight down to the table.
    v, triangles = _star_prism_with_a_climbing_rim()
    n_observed = len(v)
    colors = np.tile([0.4, 0.4, 0.4], (n_observed, 1))
    mesh = _make_mesh(v, triangles, colors=colors)

    new_mesh, _ = cb.complete_bottom(
        mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1], cap_height=1.0,
        min_loop_vertices=4, max_rim_height=None)

    new_v = np.asarray(new_mesh.vertices)
    partners = _synthesized_triangle_partners(np.asarray(new_mesh.triangles), n_observed)
    assert not partners.isdisjoint({4, 5, 6, 7})
    assert max(new_v[i, 2] for i in partners) > 0.4


def test_complete_bottom_min_loop_vertices_applies_to_the_arc_not_the_whole_cycle():
    # Only 8 of the 12 rim vertices are within the band, so a floor of 10
    # rejects this cycle even though the cycle itself has 12 vertices.
    v, triangles = _star_prism_with_a_climbing_rim()
    colors = np.tile([0.4, 0.4, 0.4], (len(v), 1))
    mesh = _make_mesh(v, triangles, colors=colors)
    try:
        cb.complete_bottom(mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1],
                            cap_height=1.0, min_loop_vertices=10, max_rim_height=0.01)
        assert False, "expected ValueError: the 8-vertex near-table arc is below the floor"
    except ValueError:
        pass


def test_complete_bottom_max_rim_height_still_fully_closes_an_all_low_rim():
    # Regression: when the whole cycle is inside the band the arc is closed, so
    # the max_rim_height path must reproduce the old watertight result exactly.
    v, triangles = _box_missing_bottom(z0=0.0, z1=1.0)
    colors = np.tile([0.3, 0.3, 0.3], (len(v), 1))
    mesh = _make_mesh(v, triangles, colors=colors)

    new_mesh, _ = cb.complete_bottom(
        mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1], cap_height=0.03,
        min_loop_vertices=3, max_rim_height=0.01)

    assert len(cb.boundary_edges(np.asarray(new_mesh.triangles))) == 0


def test_remap_observed_surface_is_identity_when_nothing_merged():
    src = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    observed = np.array([True, False, True])
    out = cb.remap_observed_surface(src, observed, src[::-1])
    assert out.tolist() == [True, False, True][::-1]


def test_remap_observed_surface_marks_a_merged_vertex_synthesized():
    # The real failure this guards (2026-09-03): Open3D's OBJ writer emits one
    # vertex per triangle corner and quantizes positions to 6 decimals, so
    # reading back with enable_post_processing=True (what every downstream
    # script does) can merge two distinct in-memory vertices into one -- on the
    # real mesh, 3248 written vertices came back as 3235. Whenever a synthesized
    # cap vertex is one of the merged sources the survivor must stay
    # synthesized, so it keeps seeding Step 3's anchor region.
    src = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    observed = np.array([True, False, True])
    out = cb.remap_observed_surface(src, observed, np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert out.tolist() == [False, True]


def test_remap_observed_surface_tolerates_obj_six_decimal_rounding():
    src = np.array([[0.1234567, 0.0, 0.0], [5.0, 0.0, 0.0]])
    observed = np.array([False, True])
    target = np.array([[0.123457, 0.0, 0.0], [5.0, 0.0, 0.0]])  # written as %.6f
    assert cb.remap_observed_surface(src, observed, target).tolist() == [False, True]


def test_remap_observed_surface_raises_on_an_unmatched_target_vertex():
    src = np.array([[0.0, 0.0, 0.0]])
    try:
        cb.remap_observed_surface(src, np.array([True]), np.array([[9.0, 9.0, 9.0]]))
        assert False, "expected ValueError for a target vertex with no source match"
    except ValueError:
        pass


def test_complete_bottom_raises_when_mesh_already_watertight():
    v, triangles = _box_missing_bottom()
    bottom_cap = np.array([[0, 1, 2], [0, 2, 3]])
    triangles = np.concatenate([triangles, bottom_cap])
    colors = np.tile([0.5, 0.5, 0.5], (len(v), 1))
    mesh = _make_mesh(v, triangles, colors=colors)

    try:
        cb.complete_bottom(mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1])
        assert False, "expected ValueError"
    except ValueError:
        pass


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
