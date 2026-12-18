"""Assert-based tests for sample_candidates.py (no pytest in this env -- run
directly: `python3 scripts/sparse_tracking/test_sample_candidates.py`)."""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
import sample_candidates as sc


def _grid_mesh(nx, ny):
    """Same fixture as test_mark_anchor_region.py: an `nx` x `ny` grid of
    vertices (unit spacing, z=0), vertex `(i, j)` at index `i * ny + j`."""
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


def test_compute_face_areas_matches_known_triangle():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    triangles = np.array([[0, 1, 2]])
    areas = sc.compute_face_areas(vertices, triangles)
    assert np.allclose(areas, [0.5])


def test_eligible_faces_excludes_faces_touching_synthesized_vertex():
    vertices, triangles = _grid_mesh(4, 4)
    observed_surface = np.ones(len(vertices), dtype=bool)
    observed_surface[_idx(1, 1, 4)] = False

    mask = sc.eligible_faces(triangles, observed_surface)
    touching = np.isin(triangles, [_idx(1, 1, 4)]).any(axis=1)
    assert np.all(~mask[touching])  # every face touching it is excluded
    assert np.any(mask[~touching])  # every other face is still eligible
    assert np.all(mask[~touching])


def test_sample_points_on_faces_reconstructs_and_uses_only_given_faces():
    vertices, triangles = _grid_mesh(5, 5)
    rng = np.random.default_rng(0)
    face_ids = np.array([0, 2, 4, 6])  # arbitrary subset

    sampled_face_ids, barycentric, xyz = sc.sample_points_on_faces(
        vertices, triangles, face_ids, rng, n=200)

    assert set(np.unique(sampled_face_ids)) <= set(face_ids)
    assert np.allclose(barycentric.sum(axis=1), 1.0)
    assert np.all(barycentric >= 0.0)

    tri = triangles[sampled_face_ids]
    a, b, c = vertices[tri[:, 0]], vertices[tri[:, 1]], vertices[tri[:, 2]]
    recon = (barycentric[:, 0:1] * a + barycentric[:, 1:2] * b + barycentric[:, 2:3] * c)
    assert np.allclose(recon, xyz, atol=1e-9)


def test_farthest_point_sampling_returns_requested_count_no_duplicates():
    rng = np.random.default_rng(1)
    points = rng.uniform(0, 1, size=(500, 3))
    picked = sc.farthest_point_sampling(points, 50, rng)
    assert len(picked) == 50
    assert len(set(picked)) == 50


def test_farthest_point_sampling_finds_the_two_extreme_ends_of_a_line():
    points = np.array([[float(i), 0.0, 0.0] for i in range(20)])
    rng = np.random.default_rng(0)
    picked = sc.farthest_point_sampling(points, 2, rng, start_index=0)
    # starting from one end, the 2nd pick must be the far end (max distance).
    assert set(picked) == {0, 19}


def test_farthest_point_sampling_caps_at_available_points():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    rng = np.random.default_rng(0)
    picked = sc.farthest_point_sampling(points, 100, rng)
    assert len(picked) == 3
    assert set(picked) == {0, 1, 2}


def test_sample_candidates_reconstructs_and_all_observed_and_avoids_synthesized():
    vertices, triangles = _grid_mesh(9, 9)
    observed_surface = np.ones(len(vertices), dtype=bool)
    synthesized_seed = _idx(4, 4, 9)
    observed_surface[synthesized_seed] = False

    rng = np.random.default_rng(0)
    result = sc.sample_candidates(vertices, triangles, observed_surface,
                                   n_points=30, oversample_factor=50, rng=rng)

    assert len(result['point_id']) == 30
    assert np.array_equal(result['point_id'], np.arange(30))
    assert np.all(result['observed_surface'])

    tri = triangles[result['face_id']]
    assert not np.any(np.isin(tri, [synthesized_seed]))  # never touches the synthesized vertex

    a = vertices[tri[:, 0]]
    b = vertices[tri[:, 1]]
    c = vertices[tri[:, 2]]
    bc = result['barycentric']
    recon = bc[:, 0:1] * a + bc[:, 1:2] * b + bc[:, 2:3] * c
    assert np.allclose(recon, result['xyz_rest_world'], atol=1e-9)


def test_sample_candidates_tiny_oversample_pool_still_no_duplicates():
    vertices, triangles = _grid_mesh(3, 3)
    observed_surface = np.ones(len(vertices), dtype=bool)
    rng = np.random.default_rng(0)
    # oversample_factor=1 -> pool size equals n_points exactly, no slack for FPS to discard.
    result = sc.sample_candidates(vertices, triangles, observed_surface,
                                   n_points=50, oversample_factor=1, rng=rng)
    assert len(result['point_id']) == 50
    xyz = result['xyz_rest_world']
    assert len(np.unique(xyz, axis=0)) == len(xyz)


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
