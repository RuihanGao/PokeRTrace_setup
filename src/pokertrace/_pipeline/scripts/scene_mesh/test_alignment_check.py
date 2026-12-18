"""Assert-based tests for alignment_check.py's pure functions (no pytest in this
env -- run directly: `python3 scripts/scene_mesh/test_alignment_check.py`). Per
this repo's convention (test_mesh_align.py, test_board_pose.py), these exercise
only plain numpy/cv2/Open3D-PointCloud pure functions -- no file I/O, no
hardware, no interactive viewer. Confirm red first."""
import numpy as np

import alignment_check as ac


def test_check_scale_passes_within_tolerance():
    result = ac.check_scale(0.9914, tolerance=0.02)
    assert result['passed'] is True
    assert abs(result['delta'] - 0.0086) < 1e-6


def test_check_scale_fails_outside_tolerance():
    result = ac.check_scale(1.34, tolerance=0.02)
    assert result['passed'] is False
    assert abs(result['delta'] - 0.34) < 1e-6


def test_median_point_to_mesh_distance_zero_when_query_equals_mesh():
    rng = np.random.RandomState(0)
    points = rng.uniform(-1, 1, size=(200, 3))
    median = ac.median_point_to_mesh_distance(points, points)
    assert median < 1e-9


def test_median_point_to_mesh_distance_recovers_known_offset():
    xs, ys = np.meshgrid(np.linspace(-1, 1, 40), np.linspace(-1, 1, 40))
    mesh_points = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    query_points = mesh_points + np.array([0.0, 0.0, 0.01])
    median = ac.median_point_to_mesh_distance(query_points, mesh_points)
    assert abs(median - 0.01) < 1e-6


def test_median_point_to_mesh_distance_raises_on_empty_query():
    mesh_points = np.zeros((10, 3))
    try:
        ac.median_point_to_mesh_distance(np.zeros((0, 3)), mesh_points)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_check_median_distance_pass_and_fail():
    passing = ac.check_median_distance(0.003, threshold_m=0.005)
    assert passing['passed'] is True
    failing = ac.check_median_distance(0.0165, threshold_m=0.005)
    assert failing['passed'] is False


def _box_mesh(center, half_extent):
    center = np.asarray(center, dtype=np.float64)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    verts = center + signs * half_extent
    # 12 triangles covering all 6 faces of the box (vertex order from `signs` above).
    tris = np.array([
        [0, 1, 3], [0, 3, 2],  # x = -1 face
        [4, 6, 7], [4, 7, 5],  # x = +1 face
        [0, 4, 5], [0, 5, 1],  # y = -1 face
        [2, 3, 7], [2, 7, 6],  # y = +1 face
        [0, 2, 6], [0, 6, 4],  # z = -1 face
        [1, 5, 7], [1, 7, 3],  # z = +1 face
    ])
    return verts, tris


_CAMERA_MATRIX = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
_DIST_COEFFS = np.zeros(5)
_R_CAM_WORLD = np.eye(3)
_T_CAM_WORLD = np.zeros(3)
_IMAGE_SHAPE = (100, 100)


def test_render_mesh_silhouette_box_in_front_of_camera_produces_centered_mask():
    verts, tris = _box_mesh(center=[0.0, 0.0, 2.0], half_extent=0.3)
    mask = ac.render_mesh_silhouette(verts, tris, _CAMERA_MATRIX, _DIST_COEFFS,
                                      _R_CAM_WORLD, _T_CAM_WORLD, _IMAGE_SHAPE)
    assert mask.shape == _IMAGE_SHAPE
    ys, xs = np.nonzero(mask)
    assert len(xs) > 100  # a real filled silhouette, not a handful of stray pixels
    assert abs(xs.mean() - 50) < 3
    assert abs(ys.mean() - 50) < 3


def test_render_mesh_silhouette_empty_when_object_outside_fov():
    verts, tris = _box_mesh(center=[10.0, 0.0, 2.0], half_extent=0.3)
    mask = ac.render_mesh_silhouette(verts, tris, _CAMERA_MATRIX, _DIST_COEFFS,
                                      _R_CAM_WORLD, _T_CAM_WORLD, _IMAGE_SHAPE)
    assert not np.any(mask)


def test_render_mesh_silhouette_empty_when_object_behind_camera():
    verts, tris = _box_mesh(center=[0.0, 0.0, -2.0], half_extent=0.3)
    mask = ac.render_mesh_silhouette(verts, tris, _CAMERA_MATRIX, _DIST_COEFFS,
                                      _R_CAM_WORLD, _T_CAM_WORLD, _IMAGE_SHAPE)
    assert not np.any(mask)


def test_overlay_silhouette_on_image_marks_contour_pixels():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[30:70, 30:70] = 255
    overlaid = ac.overlay_silhouette_on_image(image, mask, color=(0, 255, 0))
    assert overlaid.shape == image.shape
    assert np.any(overlaid[:, :, 1] > 0)  # green contour drawn somewhere
    assert not np.array_equal(overlaid, image)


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
