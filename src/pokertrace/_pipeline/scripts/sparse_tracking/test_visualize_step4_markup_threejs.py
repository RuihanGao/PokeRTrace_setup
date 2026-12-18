"""Assert-based tests for the pure `build_face_colors` logic in
visualize_step4_markup_threejs.py (no pytest in this env -- run directly:
`python3 scripts/sparse_tracking/test_visualize_step4_markup_threejs.py`).
Only the pure coloring function is tested; HTML/Open3D assembly is not (same
tested/untested split as scene_export_threejs.py)."""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
import visualize_step4_markup_threejs as vis


def _triangle_strip():
    # 4 vertices, 2 triangles sharing an edge: tri0=(0,1,2), tri1=(1,3,2).
    triangles = np.array([[0, 1, 2], [1, 3, 2]])
    return triangles


def test_no_anchor_no_candidate_all_base():
    triangles = _triangle_strip()
    colors = vis.build_face_colors(triangles, anchor_vertex_ids=[], candidate_face_ids=[])
    assert colors.shape == (2, 3)
    assert np.allclose(colors, vis.BASE_COLOR)


def test_face_with_all_three_vertices_anchor_colored_red():
    triangles = _triangle_strip()
    colors = vis.build_face_colors(triangles, anchor_vertex_ids=[0, 1, 2],
                                    candidate_face_ids=[])
    # tri0=(0,1,2) is fully anchor; tri1=(1,3,2) only partly (vertex 3 isn't).
    assert np.allclose(colors[0], vis.ANCHOR_COLOR)
    assert np.allclose(colors[1], vis.PARTIAL_ANCHOR_COLOR)


def test_face_touching_a_single_anchor_vertex_is_partial_not_full_anchor():
    # The 2026-09-03 fix: an "any of 3 vertices" rule painted every skirt
    # triangle full anchor-red, including ones whose other 2 corners sit far up
    # the object -- which is what made the anchor region *look* like it climbed
    # above the tentacles even when every anchor vertex was within 2.5mm of the
    # table plane. Partial faces now get their own colour instead of being
    # silently promoted to (or hidden from) the anchor set.
    triangles = _triangle_strip()
    colors = vis.build_face_colors(triangles, anchor_vertex_ids=[3], candidate_face_ids=[])
    assert np.allclose(colors[0], vis.BASE_COLOR)
    assert np.allclose(colors[1], vis.PARTIAL_ANCHOR_COLOR)


def test_partial_anchor_face_can_still_be_shown_as_candidate():
    # A partially-anchor face that Step 4 also sampled is a real, expected
    # overlap; candidate green must not be hidden behind partial-anchor.
    triangles = _triangle_strip()
    colors = vis.build_face_colors(triangles, anchor_vertex_ids=[3], candidate_face_ids=[1])
    assert np.allclose(colors[1], vis.CANDIDATE_COLOR)


def test_face_in_candidate_set_colored_green():
    triangles = _triangle_strip()
    colors = vis.build_face_colors(triangles, anchor_vertex_ids=[], candidate_face_ids=[0])
    assert np.allclose(colors[0], vis.CANDIDATE_COLOR)
    assert np.allclose(colors[1], vis.BASE_COLOR)


def test_full_anchor_takes_precedence_on_overlap():
    triangles = _triangle_strip()
    # triangle 0 is fully anchor AND in the candidate set -- anchor wins.
    colors = vis.build_face_colors(triangles, anchor_vertex_ids=[0, 1, 2],
                                    candidate_face_ids=[0])
    assert np.allclose(colors[0], vis.ANCHOR_COLOR)


def test_custom_colors_are_respected():
    triangles = _triangle_strip()
    colors = vis.build_face_colors(triangles, anchor_vertex_ids=[0, 1, 2],
                                    candidate_face_ids=[1],
                                    base_color=(1, 1, 1), anchor_color=(2, 2, 2),
                                    candidate_color=(3, 3, 3), partial_anchor_color=(4, 4, 4))
    assert np.allclose(colors[0], (2, 2, 2))
    assert np.allclose(colors[1], (3, 3, 3))


def test_to_threejs_is_orthonormal_proper_rotation():
    R = vis.C_YUP
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
