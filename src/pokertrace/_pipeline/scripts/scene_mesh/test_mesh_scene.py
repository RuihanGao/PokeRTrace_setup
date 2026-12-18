"""Assert-based tests for mesh_scene.py (no pytest in this env -- run directly:
`python3 scripts/scene_mesh/test_mesh_scene.py`)."""
import os
import sys
import tempfile

import numpy as np

sys.path.append(os.path.dirname(__file__))
import mesh_scene as ms

REPO_ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
CAP_STL = os.path.join(REPO_ROOT, '3Dprinting', 'force_sensor_cap.stl')


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def test_load_mesh_m_converts_stl_mm_to_m():
    # Procedural fixture tests the unit conversion without redistributing unknown CAD.
    import tempfile
    import open3d as o3d
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'box.stl'
        box = o3d.geometry.TriangleMesh.create_box(width=18.5, height=18.5, depth=13.0)
        box.compute_triangle_normals()
        assert o3d.io.write_triangle_mesh(str(path), box)
        verts, tris = ms.load_mesh_m(str(path))
        assert len(tris) == 12
        assert_close(verts.max(axis=0)-verts.min(axis=0), [0.0185,0.0185,0.013], tol=1e-8)


def test_load_mesh_m_obj_not_rescaled():
    # OBJ/PLY exports (PolyCam scan convention) are already metric -- unlike STL,
    # must NOT be divided by 1000.
    obj_text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    with tempfile.NamedTemporaryFile(mode='w', suffix='.obj', delete=False) as f:
        f.write(obj_text)
        path = f.name
    try:
        verts, tris = ms.load_mesh_m(path)
        assert_close(verts, [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                     msg="OBJ vertices should pass through unscaled")
        assert_close(tris, [[0, 1, 2]], msg="OBJ single triangle indices")
    finally:
        os.remove(path)


def test_load_mesh_m_raises_on_empty_geometry():
    obj_text = "# empty file, no vertices or faces\n"
    with tempfile.NamedTemporaryFile(mode='w', suffix='.obj', delete=False) as f:
        f.write(obj_text)
        path = f.name
    try:
        try:
            ms.load_mesh_m(path)
            assert False, "expected ValueError on empty geometry"
        except ValueError:
            pass
    finally:
        os.remove(path)


def _cube_verts_tris():
    box_verts = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=np.float64)
    box_tris = np.array([
        [0, 1, 2], [0, 2, 3],  # bottom
        [4, 6, 5], [4, 7, 6],  # top
        [0, 4, 5], [0, 5, 1],  # front
        [1, 5, 6], [1, 6, 2],  # right
        [2, 6, 7], [2, 7, 3],  # back
        [3, 7, 4], [3, 4, 0],  # left
    ], dtype=np.int64)
    return box_verts, box_tris


def test_decimate_reduces_triangle_count():
    verts, tris = _cube_verts_tris()
    dec_verts, dec_tris = ms.decimate(verts, tris, max_tris=6)
    assert len(dec_tris) <= 6, f"expected <=6 triangles, got {len(dec_tris)}"


def test_decimate_preserves_bounding_box():
    verts, tris = _cube_verts_tris()
    dec_verts, dec_tris = ms.decimate(verts, tris, max_tris=6)
    orig_extent = verts.max(axis=0) - verts.min(axis=0)
    dec_extent = dec_verts.max(axis=0) - dec_verts.min(axis=0)
    assert_close(dec_extent, orig_extent, tol=1e-6,
                 msg="decimation should preserve the bounding box")


def test_decimate_is_noop_when_already_under_budget():
    verts, tris = _cube_verts_tris()
    dec_verts, dec_tris = ms.decimate(verts, tris, max_tris=1000)
    assert len(dec_tris) == len(tris), "decimate should not increase triangle count"
    assert_close(dec_verts, verts, msg="no-op decimate should not perturb vertices")


def test_transform_mesh_moves_known_vertex_exactly():
    # 90 deg rotation about Z, plus translation.
    verts = np.array([[1.0, 0.0, 0.0]])
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    t = np.array([0.0, 0.0, 1.0])
    result = ms.transform_mesh(verts, R, t)
    assert_close(result, [[0.0, 1.0, 1.0]], msg="known rotation+translation")


def test_transform_mesh_identity_is_passthrough():
    verts, _ = _cube_verts_tris()
    result = ms.transform_mesh(verts, np.eye(3), np.zeros(3))
    assert_close(result, verts, msg="identity transform should not change vertices")


def test_transform_mesh_roundtrip_with_inverse_is_identity():
    rng = np.random.default_rng(0)
    verts = rng.normal(size=(20, 3))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = 0.9
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    t = np.array([0.3, -0.4, 0.5])

    forward = ms.transform_mesh(verts, R, t)
    R_inv, t_inv = R.T, -R.T @ t
    back = ms.transform_mesh(forward, R_inv, t_inv)
    assert_close(back, verts, tol=1e-9, msg="transform + inverse should round-trip to identity")


def test_mesh_to_poly3d_shape_and_values():
    verts, tris = _cube_verts_tris()
    polys = ms.mesh_to_poly3d(verts, tris)
    assert polys.shape == (len(tris), 3, 3), f"expected (M,3,3), got {polys.shape}"
    assert_close(polys[0], verts[tris[0]], msg="first triangle's vertex coords")
    assert_close(polys[-1], verts[tris[-1]], msg="last triangle's vertex coords")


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
