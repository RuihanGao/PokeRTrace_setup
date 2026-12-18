"""Assert-based tests for segment_plush.py (no pytest in this env -- run directly:
`python3 scripts/scene_mesh/test_segment_plush.py`)."""
import os
import sys
import tempfile

import numpy as np
import open3d as o3d

sys.path.append(os.path.dirname(__file__))
import segment_plush as sp


def _quad(cx, cy, cz, half=0.02):
    """4 vertices + 2 triangles: a small flat square centered at (cx, cy, cz)."""
    vertices = np.array([
        [cx - half, cy - half, cz], [cx + half, cy - half, cz],
        [cx + half, cy + half, cz], [cx - half, cy + half, cz],
    ])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    return vertices, triangles


def _triangle(cx, cy, cz, half=0.01):
    """3 vertices + 1 triangle -- deliberately fewer triangles than `_quad`, for
    testing that the largest-connected-component step picks the bigger cluster."""
    vertices = np.array([
        [cx - half, cy - half, cz], [cx + half, cy - half, cz], [cx, cy + half, cz],
    ])
    triangles = np.array([[0, 1, 2]])
    return vertices, triangles


def _combine(*parts):
    all_v, all_t, offset = [], [], 0
    for v, t in parts:
        all_v.append(v)
        all_t.append(t + offset)
        offset += len(v)
    return np.concatenate(all_v), np.concatenate(all_t)


def _write_obj(path, vertices, triangles):
    lines = [f"v {x} {y} {z}" for x, y, z in vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in triangles]
    with open(path, 'w') as f:
        f.write("\n".join(lines) + "\n")


def _make_mesh(vertices, triangles):
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    return mesh


def test_crop_mask_keeps_only_above_plane_within_radius():
    points = np.array([
        [0.0, 0.0, 0.5],    # above plane, near center -> kept
        [0.0, 0.0, -0.5],   # below plane -> dropped
        [5.0, 5.0, 0.5],    # above plane but far from center -> dropped
        [0.05, 0.0, 0.3],   # above plane, near center -> kept
    ])
    mask = sp.crop_mask(points, plane_point=[0, 0, 0], plane_normal=[0, 0, 1],
                         center=[0, 0, 0.5], radius=1.0)
    assert mask.tolist() == [True, False, False, True]


def test_crop_mesh_to_roi_drops_triangles_outside_roi():
    inside, _ = _quad(0.0, 0.0, 0.15)
    below, _ = _quad(0.0, 0.0, -0.15)
    vertices, triangles = _combine((inside, np.array([[0, 1, 2], [0, 2, 3]])),
                                    (below, np.array([[0, 1, 2], [0, 2, 3]])))
    mesh = _make_mesh(vertices, triangles)

    sp.crop_mesh_to_roi(mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1],
                         center=[0, 0, 0.15], radius=1.0)

    assert len(mesh.vertices) == 4
    assert len(mesh.triangles) == 2
    assert np.allclose(np.asarray(mesh.vertices)[:, 2], 0.15)


def test_keep_largest_connected_component_drops_the_smaller_cluster():
    big, big_t = _quad(0.0, 0.0, 0.15)          # 4 verts, 2 tris
    small, small_t = _triangle(0.25, 0.25, 0.15)  # 3 verts, 1 tri
    vertices, triangles = _combine((big, big_t), (small, small_t))
    mesh = _make_mesh(vertices, triangles)

    sp.keep_largest_connected_component(mesh)

    assert len(mesh.triangles) == 2
    assert len(mesh.vertices) == 4
    assert np.allclose(np.asarray(mesh.vertices)[:, :2], 0.0, atol=0.03)


def test_crop_mesh_to_roi_keeps_triangle_uvs_in_sync():
    inside, _ = _quad(0.0, 0.0, 0.15)
    below, _ = _quad(0.0, 0.0, -0.15)
    vertices, triangles = _combine((inside, np.array([[0, 1, 2], [0, 2, 3]])),
                                    (below, np.array([[0, 1, 2], [0, 2, 3]])))
    mesh = _make_mesh(vertices, triangles)
    # One arbitrary (u, v) per triangle corner -- distinguishable per triangle so a
    # misaligned filter (e.g. truncating instead of masking) would be detectable.
    mesh.triangle_uvs = o3d.utility.Vector2dVector(
        np.arange(len(triangles) * 3 * 2, dtype=np.float64).reshape(-1, 2) / 100.0)
    expected_kept_uvs = np.asarray(mesh.triangle_uvs)[:6]  # the "inside" quad's 2 tris

    sp.crop_mesh_to_roi(mesh, plane_point=[0, 0, 0], plane_normal=[0, 0, 1],
                         center=[0, 0, 0.15], radius=1.0)

    assert mesh.has_triangle_uvs()
    assert len(mesh.triangle_uvs) == 3 * len(mesh.triangles) == 6
    assert np.allclose(np.asarray(mesh.triangle_uvs), expected_kept_uvs)


def test_keep_largest_connected_component_keeps_triangle_uvs_in_sync():
    big, big_t = _quad(0.0, 0.0, 0.15)
    small, small_t = _triangle(0.25, 0.25, 0.15)
    vertices, triangles = _combine((big, big_t), (small, small_t))
    mesh = _make_mesh(vertices, triangles)
    mesh.triangle_uvs = o3d.utility.Vector2dVector(
        np.arange(len(triangles) * 3 * 2, dtype=np.float64).reshape(-1, 2) / 100.0)
    expected_kept_uvs = np.asarray(mesh.triangle_uvs)[:6]  # the "big" quad's 2 tris

    sp.keep_largest_connected_component(mesh)

    assert mesh.has_triangle_uvs()
    assert len(mesh.triangle_uvs) == 3 * len(mesh.triangles) == 6
    assert np.allclose(np.asarray(mesh.triangle_uvs), expected_kept_uvs)


def test_weld_duplicate_vertices_reunites_a_seam_split_surface():
    # Two quads sharing an edge in *position* (like a texture-chart seam in an OBJ
    # export) but not in *vertex index* -- indistinguishable from two separate
    # objects to cluster_connected_triangles until welded.
    left = np.array([[0.0, 0.0, 0.1], [0.1, 0.0, 0.1], [0.1, 0.1, 0.1], [0.0, 0.1, 0.1]])
    left_t = np.array([[0, 1, 2], [0, 2, 3]])
    right = np.array([[0.1, 0.0, 0.1], [0.2, 0.0, 0.1], [0.2, 0.1, 0.1], [0.1, 0.1, 0.1]])
    right_t = np.array([[0, 1, 2], [0, 2, 3]])
    vertices, triangles = _combine((left, left_t), (right, right_t))
    mesh = _make_mesh(vertices, triangles)

    clusters_before, _, _ = mesh.cluster_connected_triangles()
    assert len(set(np.asarray(clusters_before))) == 2  # split, before welding

    sp.weld_duplicate_vertices(mesh, eps=1e-6)
    clusters_after, n_tris_after, _ = mesh.cluster_connected_triangles()
    assert len(set(np.asarray(clusters_after))) == 1
    assert int(np.asarray(n_tris_after).sum()) == 4


def test_keep_largest_connected_component_raises_on_empty_mesh():
    mesh = o3d.geometry.TriangleMesh()
    try:
        sp.keep_largest_connected_component(mesh)
        assert False, "expected ValueError on an empty mesh"
    except ValueError:
        pass


def test_resolve_table_plane_uses_alignment_fields_when_present():
    alignment = {'plane_point': [0.0, 0.0, 0.7], 'plane_normal': [0.0, 0.0, 1.0]}
    plane_point, plane_normal = sp.resolve_table_plane(alignment, session_dir=None)
    assert np.allclose(plane_point, [0.0, 0.0, 0.7])
    assert np.allclose(plane_normal, [0.0, 0.0, 1.0])


def test_segment_plush_end_to_end_on_synthetic_scan():
    plane_point, plane_normal, center, radius = [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], \
        [0.0, 0.0, 0.15], 0.4

    plush = _quad(0.0, 0.0, 0.15)                    # above plane, near center -> kept
    debris_in_roi = _triangle(0.25, 0.25, 0.15)      # above plane, in-radius, but a
                                                      # separate (smaller) component -> dropped by CC
    far_outside_roi = _quad(2.0, 2.0, 0.15)          # above plane, far from center -> dropped by ROI
    below_plane = _quad(0.0, 0.0, -0.15)             # below plane -> dropped by ROI

    vertices, triangles = _combine(plush, debris_in_roi, far_outside_roi, below_plane)
    assert len(vertices) == 15 and len(triangles) == 7  # sanity on the fixture itself

    with tempfile.TemporaryDirectory() as tmpdir:
        mesh_path = os.path.join(tmpdir, 'scan.obj')
        _write_obj(mesh_path, vertices, triangles)

        output = sp.segment_plush(mesh_path, plane_point, plane_normal, center, radius)

    out_vertices = np.asarray(output.vertices)
    assert len(out_vertices) < len(vertices)
    assert len(out_vertices) == 4
    assert len(output.triangles) == 2

    # every surviving vertex is within the cropped ROI...
    mask = sp.crop_mask(out_vertices, plane_point, plane_normal, center, radius)
    assert mask.all()
    # ...and specifically none of it sits far below the fitted table plane.
    signed_dist = (out_vertices - np.array(plane_point)) @ np.array(plane_normal)
    assert (signed_dist > 0).all()



# ---- 2026-10-11 regression: Step 1 silently returned a patch of tabletop ----
#
# On the UIUC scan the automatic ROI center landed 0.315 m from the plush --
# `compute_auto_center` averages every vertex above the table, and that scan
# contains all four camera poles (~115 000 vertices up to 0.58 m). The crop
# produced a tidy 2 754-vertex mesh that was flat tabletop 11.6 mm tall rather
# than the 85 mm plush dome, and nothing raised.
#
# Note a height *cap* on the centroid does not fix this -- a pole passes
# straight through any plausible object-height band -- which is why the guard
# is on the *output* shape instead.

_PP = np.zeros(3)
_PN = np.array([0.0, 0.0, 1.0])


def _dome_mesh(cx=0.0, cy=0.0, height=0.085, radius=0.05, n=12):
    """A cone-ish dome resting on z=0: apex at `height`, circular base."""
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    rim = np.stack([cx + radius * np.cos(angles),
                    cy + radius * np.sin(angles),
                    np.full(n, 1e-4)], axis=1)
    apex = np.array([[cx, cy, height]])
    vertices = np.vstack([rim, apex])
    triangles = np.array([[i, (i + 1) % n, n] for i in range(n)])
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    return mesh


def _flat_patch_mesh(cx=0.6, cy=0.4, half=0.07):
    v, t = _quad(cx, cy, 1e-4, half=half)
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(v)
    mesh.triangles = o3d.utility.Vector3iVector(t)
    return mesh


def test_describe_segment_reports_height_and_footprint():
    stats = sp.describe_segment(_dome_mesh(height=0.085, radius=0.05), _PP, _PN)
    assert abs(stats['max_height_m'] - 0.085) < 1e-6, stats
    assert stats['min_height_m'] < 0.001, stats
    # Footprint is measured in the table plane, so the dome's height must not
    # leak into it: diameter should be ~2*radius, not ~2*sqrt(r^2+h^2).
    assert abs(stats['footprint_diameter_m'] - 0.10) < 0.005, stats
    assert stats['num_vertices'] == 13 and stats['num_triangles'] == 12, stats


def test_describe_segment_footprint_ignores_the_plane_normal_direction():
    tall = sp.describe_segment(_dome_mesh(height=0.5, radius=0.05), _PP, _PN)
    short = sp.describe_segment(_dome_mesh(height=0.01, radius=0.05), _PP, _PN)
    assert abs(tall['footprint_diameter_m'] - short['footprint_diameter_m']) < 1e-6


def test_segment_plush_rejects_a_flat_tabletop_patch():
    """The actual 2026-10-11 failure, reproduced end to end."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'scan.obj')
        combined = _dome_mesh() + _flat_patch_mesh()
        o3d.io.write_triangle_mesh(path, combined)
        # ROI centered on the bare patch, exactly as a pole-dragged auto center
        # would have put it.
        try:
            sp.segment_plush(path, _PP, _PN, center=np.array([0.6, 0.4, 0.0]),
                             radius=0.1)
        except ValueError as exc:
            assert 'tabletop' in str(exc), str(exc)
            assert '--center' in str(exc), "the error must say how to fix it"
        else:
            raise AssertionError("segment_plush accepted a flat tabletop patch")


def test_segment_plush_accepts_the_real_object():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'scan.obj')
        o3d.io.write_triangle_mesh(path, _dome_mesh() + _flat_patch_mesh())
        mesh = sp.segment_plush(path, _PP, _PN, center=np.zeros(3), radius=0.1)
        stats = sp.describe_segment(mesh, _PP, _PN)
        assert stats['max_height_m'] > 0.08, stats


def test_min_object_height_none_disables_the_guard():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'scan.obj')
        o3d.io.write_triangle_mesh(path, _dome_mesh() + _flat_patch_mesh())
        mesh = sp.segment_plush(path, _PP, _PN, center=np.array([0.6, 0.4, 0.0]),
                                radius=0.1, min_object_height=None)
        assert len(mesh.vertices) > 0


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
