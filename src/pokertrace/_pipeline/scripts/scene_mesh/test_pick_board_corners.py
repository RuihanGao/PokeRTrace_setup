"""Assert-based tests for pick_board_corners.py's mesh_to_pickable_point_cloud
(no pytest in this env -- run directly:
`python3 scripts/scene_mesh/test_pick_board_corners.py`).

Regression guard for the 2026-08-19 root-cause fix: Open3D 0.13's
VisualizerWithEditing.PickPoint only ever picks against a PointCloud (confirmed
by reading its C++ source -- see pick_board_corners.py's module docstring), so
picking against a raw TriangleMesh silently fails on every click, at every
location, regardless of display scaling. These tests cover the pure conversion
logic; the actual picking fix was verified end-to-end with a synthetic-XTest-click
harness against both a synthetic box and the real scan mesh (see this session's
log in _plans/2026-08-19_deformation_capture_pose_refinement_cad.md, Track C6).
"""
import os
import sys

import numpy as np
import open3d as o3d

sys.path.append(os.path.dirname(__file__))
import pick_board_corners as pbc


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def _box_mesh():
    return o3d.geometry.TriangleMesh.create_box(width=2.0, height=3.0, depth=4.0)


def test_mesh_to_pickable_point_cloud_returns_a_point_cloud():
    pc = pbc.mesh_to_pickable_point_cloud(_box_mesh())
    assert isinstance(pc, o3d.geometry.PointCloud), \
        "must be a PointCloud -- Open3D 0.13's picker never picks a TriangleMesh"


def test_mesh_to_pickable_point_cloud_uses_exact_mesh_vertices():
    mesh = _box_mesh()
    pc = pbc.mesh_to_pickable_point_cloud(mesh)
    assert_close(np.asarray(pc.points), np.asarray(mesh.vertices),
                 msg="picked points must be the mesh's own vertices, not a resample")


def test_mesh_to_pickable_point_cloud_preserves_vertex_colors_if_present():
    mesh = _box_mesh()
    n = len(mesh.vertices)
    colors = np.tile([0.1, 0.2, 0.3], (n, 1))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    pc = pbc.mesh_to_pickable_point_cloud(mesh)
    assert_close(np.asarray(pc.colors), colors, msg="vertex colors should carry over")


def test_mesh_to_pickable_point_cloud_paints_uniform_gray_without_vertex_colors():
    mesh = _box_mesh()
    assert not mesh.has_vertex_colors()
    pc = pbc.mesh_to_pickable_point_cloud(mesh)
    colors = np.asarray(pc.colors)
    assert colors.shape == (len(mesh.vertices), 3)
    assert_close(colors, np.tile([0.7, 0.7, 0.7], (len(mesh.vertices), 1)),
                 msg="should fall back to a uniform gray, not leave colors empty")


def _textured_triangle_mesh():
    """One triangle, 3 vertices, a 2x2 texture, and triangle_uvs chosen so each
    corner samples a distinct known texel. Uses the convention confirmed
    against the real scan in this module's docstring: row 0 of mesh.textures[0]
    is v=0 (bottom of the displayed image), so px=uv_x*w, py=uv_y*h -- no flip."""
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    mesh.triangles = o3d.utility.Vector3iVector([[0, 1, 2]])
    texture = np.zeros((2, 2, 3), dtype=np.uint8)
    texture[0, 0] = [255, 0, 0]    # red   -> corner uv (0.25, 0.25)
    texture[0, 1] = [0, 255, 0]    # green -> corner uv (0.75, 0.25)
    texture[1, 0] = [0, 0, 255]    # blue  -> corner uv (0.25, 0.75)
    mesh.textures = [o3d.geometry.Image(texture)]
    mesh.triangle_uvs = o3d.utility.Vector2dVector(
        [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75]])
    return mesh


def test_bake_texture_to_vertex_colors_returns_none_without_texture():
    assert pbc.bake_texture_to_vertex_colors(_box_mesh()) is None


def test_bake_texture_to_vertex_colors_samples_the_texture_per_vertex():
    mesh = _textured_triangle_mesh()
    colors = pbc.bake_texture_to_vertex_colors(mesh)
    assert_close(colors, [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                 msg="each vertex is touched by exactly one triangle corner here, "
                     "so its baked color should exactly match that corner's texel")


def test_mesh_to_pickable_point_cloud_uses_baked_texture_when_no_vertex_colors():
    mesh = _textured_triangle_mesh()
    pc = pbc.mesh_to_pickable_point_cloud(mesh)
    assert_close(np.asarray(pc.colors), [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                 msg="picker point cloud should show baked texture colors, not gray")


def run_all():
    tests = [obj for name, obj in list(globals().items())
             if name.startswith("test_") and callable(obj)]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
