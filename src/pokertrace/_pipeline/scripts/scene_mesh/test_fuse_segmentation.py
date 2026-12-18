"""Assert-based tests for fuse_segmentation.py (no pytest in this env -- run directly:
`python3 scripts/scene_mesh/test_fuse_segmentation.py`)."""
import os
import sys

import numpy as np
import open3d as o3d

sys.path.append(os.path.dirname(__file__))
import fuse_segmentation as fs


def _make_mesh(vertices, triangles, triangle_uvs=None, texture=None):
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32))
    if triangle_uvs is not None:
        mesh.triangle_uvs = o3d.utility.Vector2dVector(np.asarray(triangle_uvs, dtype=np.float64))
    if texture is not None:
        mesh.textures = [o3d.geometry.Image(np.asarray(texture, dtype=np.uint8))]
    return mesh


def _quad(cx, cy, cz, half=0.02):
    vertices = np.array([
        [cx - half, cy - half, cz], [cx + half, cy - half, cz],
        [cx + half, cy + half, cz], [cx - half, cy + half, cz],
    ])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    return vertices, triangles


def test_sample_triangle_colors_uses_uv_centroid_with_py_equals_v_times_h():
    # 4x4 texture, 4 distinct-colored quadrants. Each triangle's 3 corners share the
    # SAME uv (so the "centroid" is unambiguous) landing in a different quadrant.
    texture = np.zeros((4, 4, 3), dtype=np.uint8)
    texture[0:2, 0:2] = [255, 0, 0]     # py in [0,2), px in [0,2) -> v in [0,0.5), u in [0,0.5)
    texture[2:4, 2:4] = [0, 255, 0]     # py in [2,4), px in [2,4) -> v in [0.5,1), u in [0.5,1)

    vertices, triangles = _quad(0, 0, 0)  # 4 verts, 2 tris, only used for triangle count/shape
    # triangle 0 -> uv (0.25, 0.25) at all 3 corners -> px=1, py=1 -> red quadrant
    # triangle 1 -> uv (0.75, 0.75) at all 3 corners -> px=3, py=3 -> green quadrant
    triangle_uvs = np.array([
        [0.25, 0.25], [0.25, 0.25], [0.25, 0.25],
        [0.75, 0.75], [0.75, 0.75], [0.75, 0.75],
    ])
    mesh = _make_mesh(vertices, triangles, triangle_uvs=triangle_uvs, texture=texture)

    colors = fs.sample_triangle_colors(mesh)

    assert colors.shape == (2, 3)
    assert np.allclose(colors[0], [1.0, 0.0, 0.0])
    assert np.allclose(colors[1], [0.0, 1.0, 0.0])


def test_compute_color_plush_mask_picks_the_higher_cluster_as_plush():
    plane_point, plane_normal = [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]

    # 3 "plush" triangles: high above the plane, reddish color.
    # 3 "table" triangles: barely above the plane, blueish color.
    plush_heights = [0.30, 0.32, 0.29]
    table_heights = [0.01, 0.015, 0.012]
    all_vertices, all_triangles = [], []
    offset = 0
    for h in plush_heights + table_heights:
        v, t = _quad(np.random.RandomState(0).uniform(-1, 1), 0.0, h)
        all_vertices.append(v)
        all_triangles.append(t + offset)
        offset += len(v)
    vertices = np.concatenate(all_vertices)
    triangles = np.concatenate(all_triangles)

    n_tris = len(triangles)
    # 6 quads -> 12 triangles total (2 per quad); first 6 triangles are "plush" (red),
    # last 6 are "table" (blue). Texture/uvs aren't touched by this test -- feed colors
    # directly via a monkeypatched sampler to isolate compute_color_plush_mask's own
    # clustering/height logic from sample_triangle_colors.
    colors = np.zeros((n_tris, 3))
    colors[:6] = np.array([0.9, 0.1, 0.1]) + np.random.RandomState(1).normal(0, 0.01, (6, 3))
    colors[6:] = np.array([0.1, 0.1, 0.9]) + np.random.RandomState(2).normal(0, 0.01, (6, 3))

    mesh = _make_mesh(vertices, triangles)
    mask = fs.compute_color_plush_mask(mesh, plane_point, plane_normal, triangle_colors=colors)

    assert mask.shape == (n_tris,)
    assert mask[:6].all()
    assert not mask[6:].any()


def test_fuse_masks_method_c_unions_above_rim_and_intersects_at_or_below():
    # 4 triangles: body (above rim) with sam2/color disagreement, and rim (at/below)
    # with disagreement -- union should keep the body disagreement, intersection
    # should drop the rim disagreement.
    heights = np.array([0.10, 0.10, 0.01, 0.01])
    sam2_mask = np.array([True, False, True, False])
    color_mask = np.array([False, True, False, True])
    rim_height = 0.02

    fused = fs.fuse_masks_method_c(sam2_mask, color_mask, heights, rim_height)

    assert fused.tolist() == [True, True, False, False]


def test_fuse_masks_method_c_agrees_trivially_regardless_of_rim():
    heights = np.array([0.10, 0.01])
    sam2_mask = np.array([True, False])
    color_mask = np.array([True, False])
    fused = fs.fuse_masks_method_c(sam2_mask, color_mask, heights, rim_height=0.02)
    assert fused.tolist() == [True, False]


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
