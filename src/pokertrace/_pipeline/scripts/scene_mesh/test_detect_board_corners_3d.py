"""Tests for detect_board_corners_3d.py.

The emphasis is on the pixel<->world mapping and the ray grid, because those are
where a silent mirror/transpose would hide -- and a mirrored registration is
precisely the failure this script exists to make impossible (2026-08-25 cost a
day to it). The end-to-end detection path is covered by an integration test that
renders a synthetic tag36h11 board into a real mesh and asks the script's own
functions to recover its corners in world coordinates.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detect_board_corners_3d as dbc  # noqa: E402

WINDOW = (-0.4, 0.5, -0.3, 0.35)
W, H = 180, 130


class TestPixelWorldMapping(unittest.TestCase):
    def test_round_trip_is_exact(self):
        px = np.array([0.0, 17.3, 99.9, W - 1.0])
        py = np.array([0.0, 5.5, 64.25, H - 1.0])
        a, b = dbc.pixel_to_world(px, py, WINDOW, W, H)
        rpx, rpy = dbc.world_to_pixel(a, b, WINDOW, W, H)
        np.testing.assert_allclose(rpx, px, atol=1e-12)
        np.testing.assert_allclose(rpy, py, atol=1e-12)

    def test_pixel_zero_is_half_a_pixel_inside_the_window(self):
        a, b = dbc.pixel_to_world(0.0, 0.0, WINDOW, W, H)
        self.assertAlmostEqual(a, WINDOW[0] + 0.5 * (WINDOW[1] - WINDOW[0]) / W)
        self.assertAlmostEqual(b, WINDOW[2] + 0.5 * (WINDOW[3] - WINDOW[2]) / H)

    def test_mapping_is_monotonic_not_flipped(self):
        # A flipped axis here is exactly the mirror bug this module must not
        # have: increasing column must mean increasing world a, and increasing
        # row must mean increasing world b.
        a, b = dbc.pixel_to_world(np.array([10.0, 20.0]), np.array([10.0, 20.0]),
                                  WINDOW, W, H)
        self.assertLess(a[0], a[1])
        self.assertLess(b[0], b[1])

    def test_scale_is_window_span_over_pixels(self):
        a0, _ = dbc.pixel_to_world(0.0, 0.0, WINDOW, W, H)
        a1, _ = dbc.pixel_to_world(1.0, 0.0, WINDOW, W, H)
        self.assertAlmostEqual(a1 - a0, (WINDOW[1] - WINDOW[0]) / W)


class TestBuildRayGrid(unittest.TestCase):
    def setUp(self):
        self.rays = dbc.build_ray_grid(WINDOW, W, H, 'y', 1.0, 5.0)

    def test_shape_and_row_major_order(self):
        self.assertEqual(self.rays.shape, (H * W, 6))
        # Row-major: the first W rows share one world b (the image's first row).
        first_row = self.rays[:W]
        self.assertEqual(len(np.unique(np.round(first_row[:, 2], 9))), 1)
        self.assertEqual(len(np.unique(np.round(first_row[:, 0], 9))), W)

    def test_directions_point_against_up(self):
        np.testing.assert_allclose(self.rays[:, 3:], np.tile([0, -1, 0], (H * W, 1)),
                                   atol=1e-7)

    def test_origins_sit_above_on_the_up_axis(self):
        np.testing.assert_allclose(self.rays[:, 1], 5.0, atol=1e-6)

    def test_negative_up_sign_inverts_both(self):
        rays = dbc.build_ray_grid(WINDOW, W, H, 'y', -1.0, 5.0)
        np.testing.assert_allclose(rays[:, 1], -5.0, atol=1e-6)
        np.testing.assert_allclose(rays[:, 4], 1.0, atol=1e-7)

    def test_z_up_uses_x_and_y_as_the_image_axes(self):
        rays = dbc.build_ray_grid(WINDOW, W, H, 'z', 1.0, 3.0)
        np.testing.assert_allclose(rays[:, 2], 3.0, atol=1e-6)
        np.testing.assert_allclose(rays[:, 5], -1.0, atol=1e-7)
        self.assertGreater(rays[:, 0].max(), rays[:, 0].min())
        self.assertGreater(rays[:, 1].max(), rays[:, 1].min())

    def test_grid_matches_pixel_to_world_for_a_sampled_pixel(self):
        row, col = 37, 91
        a, b = dbc.pixel_to_world(float(col), float(row), WINDOW, W, H)
        ray = self.rays[row * W + col]
        self.assertAlmostEqual(ray[0], a, places=6)
        self.assertAlmostEqual(ray[2], b, places=6)


class TestSampleTriangleTexture(unittest.TestCase):
    def setUp(self):
        # 4x4 texture whose red channel encodes the column, green the row.
        self.texture = np.zeros((4, 4, 3), dtype=np.uint8)
        for r in range(4):
            for c in range(4):
                self.texture[r, c] = (c * 10, r * 10, 0)
        self.triangles = np.array([[0, 1, 2]])
        # Triangle corner UVs: c0 -> (0.1,0.1), c1 -> (0.9,0.1), c2 -> (0.1,0.9)
        self.uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]])

    def test_barycentric_corner_weights(self):
        # bary (0,0) is corner 0, (1,0) is corner 1, (0,1) is corner 2.
        bary = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        out = dbc.sample_triangle_texture(self.texture, self.uvs, self.triangles,
                                          np.zeros(3, dtype=np.int64), bary)
        # corner 0 -> uv (0.1,0.1) -> col 0, row 0
        np.testing.assert_array_equal(out[0], [0, 0, 0])
        # corner 1 -> uv (0.9,0.1) -> col 3, row 0
        np.testing.assert_array_equal(out[1], [30, 0, 0])
        # corner 2 -> uv (0.1,0.9) -> col 0, row 3
        np.testing.assert_array_equal(out[2], [0, 30, 0])

    def test_row_is_v_times_height_not_flipped(self):
        # Guards the 2026-08-20 double-flip bug: v=0.9 must land on the LAST
        # texture row, not the first.
        bary = np.array([[0.0, 1.0]])
        out = dbc.sample_triangle_texture(self.texture, self.uvs, self.triangles,
                                          np.zeros(1, dtype=np.int64), bary)
        self.assertEqual(int(out[0, 1]), 30)

    def test_interpolates_interior_points(self):
        bary = np.array([[0.5, 0.5]])  # midpoint of the c1-c2 edge
        out = dbc.sample_triangle_texture(self.texture, self.uvs, self.triangles,
                                          np.zeros(1, dtype=np.int64), bary)
        # uv = 0.5*(0.9,0.1) + 0.5*(0.1,0.9) = (0.5, 0.5) -> col 2, row 2
        np.testing.assert_array_equal(out[0], [20, 20, 0])

    def test_indexes_the_right_triangle(self):
        triangles = np.array([[0, 1, 2], [2, 1, 3]])
        uvs = np.vstack([self.uvs, np.array([[0.9, 0.9], [0.9, 0.1], [0.1, 0.9]])])
        out = dbc.sample_triangle_texture(self.texture, uvs, triangles,
                                          np.array([1], dtype=np.int64),
                                          np.array([[0.0, 0.0]]))
        # Triangle 1's corner 0 has uv (0.9, 0.9) -> col 3, row 3
        np.testing.assert_array_equal(out[0], [30, 30, 0])


class TestAdaptiveThreshLadder(unittest.TestCase):
    def test_all_candidates_odd_and_ascending(self):
        for shape in [(100, 100), (201, 333), (2012, 2400), (37, 41)]:
            ladder = dbc.adaptive_thresh_ladder(shape)
            self.assertTrue(all(w % 2 == 1 for w in ladder), ladder)
            self.assertEqual(ladder, sorted(ladder))
            self.assertEqual(len(ladder), len(set(ladder)))

    def test_always_includes_the_opencv_default(self):
        for shape in [(50, 50), (400, 400), (2400, 2400)]:
            self.assertIn(23, dbc.adaptive_thresh_ladder(shape))

    def test_small_image_tries_only_small_windows(self):
        # The whole-tabletop coarse pass: tags are ~110 px, and the big
        # windows are what lose them -- so they must not be in the ladder at
        # a resolution where they would win on count by accident.
        self.assertEqual(dbc.adaptive_thresh_ladder((150, 200)), [23])
        self.assertEqual(max(dbc.adaptive_thresh_ladder((600, 900))), 75)

    def test_large_image_reaches_the_window_the_real_scan_needed(self):
        # 2026-10-11: a 2012x2400 orthophoto needed >= ~201 px or tag 10 was lost.
        self.assertGreaterEqual(max(dbc.adaptive_thresh_ladder((2012, 2400))), 201)

    def test_uses_the_short_side_so_a_wide_strip_is_not_over_windowed(self):
        self.assertEqual(dbc.adaptive_thresh_ladder((240, 4000)),
                         dbc.adaptive_thresh_ladder((240, 240)))


class TestDetectTagsLadder(unittest.TestCase):
    def test_selection_keeps_the_pass_that_found_the_most_tags(self):
        a = {10: 'x'}
        b = {10: 'y', 11: 'y', 12: 'y'}
        self.assertEqual(dbc.select_best_detection([{}, a, b, {}]), b)
        self.assertEqual(dbc.select_best_detection([b, a]), b)

    def test_selection_breaks_ties_toward_the_earlier_pass(self):
        first = {10: 'first'}
        second = {10: 'second'}
        self.assertEqual(dbc.select_best_detection([first, second]), first)

    def test_selection_of_nothing_is_empty(self):
        self.assertEqual(dbc.select_best_detection([]), {})
        self.assertEqual(dbc.select_best_detection([{}, {}]), {})

    def test_ladder_detection_matches_a_single_good_window(self):
        import cv2
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        canvas = np.full((1600, 1600), 255, dtype=np.uint8)
        canvas[200:1400, 200:1400] = cv2.aruco.generateImageMarker(dictionary, 12, 1200)
        rgb = np.dstack([canvas] * 3)
        self.assertEqual(sorted(dbc.detect_tags(rgb)), [12])

    def test_returns_empty_when_nothing_detects(self):
        blank = np.full((300, 300, 3), 128, dtype=np.uint8)
        self.assertEqual(dbc.detect_tags(blank), {})


class TestTagWindow(unittest.TestCase):
    def test_bounds_all_detections_plus_margin(self):
        detections = {10: np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]]),
                      11: np.array([[50.0, 60.0], [60.0, 60.0], [60.0, 70.0], [50.0, 70.0]])}
        win = dbc.tag_window(detections, WINDOW, W, H, margin_m=0.01)
        a_lo, b_lo = dbc.pixel_to_world(10.0, 10.0, WINDOW, W, H)
        a_hi, b_hi = dbc.pixel_to_world(60.0, 70.0, WINDOW, W, H)
        self.assertAlmostEqual(win[0], a_lo - 0.01)
        self.assertAlmostEqual(win[1], a_hi + 0.01)
        self.assertAlmostEqual(win[2], b_lo - 0.01)
        self.assertAlmostEqual(win[3], b_hi + 0.01)

    def test_window_is_tighter_than_the_source_window(self):
        detections = {10: np.array([[40.0, 40.0], [60.0, 40.0], [60.0, 60.0], [40.0, 60.0]])}
        win = dbc.tag_window(detections, WINDOW, W, H, margin_m=0.005)
        self.assertGreater(win[0], WINDOW[0])
        self.assertLess(win[1], WINDOW[1])
        self.assertGreater(win[2], WINDOW[2])
        self.assertLess(win[3], WINDOW[3])


class TestMeasureBoard(unittest.TestCase):
    def test_edges_and_center_distances(self):
        # Two 64 mm squares in the y=0 plane, centres 84 mm apart along x.
        s = 0.064
        sq = np.array([[0, 0, 0], [s, 0, 0], [s, 0, s], [0, 0, s]], dtype=float)
        pts = {10: sq, 11: sq + np.array([0.084, 0, 0])}
        stats = dbc.measure_board(pts)
        for tag in (10, 11):
            np.testing.assert_allclose(stats['tag_edge_mm'][tag], [64.0] * 4, atol=1e-6)
        self.assertAlmostEqual(stats['center_distances_mm']['10-11'], 84.0, places=6)

    def test_centers_are_the_corner_means(self):
        sq = np.array([[0, 1, 0], [2, 1, 0], [2, 1, 2], [0, 1, 2]], dtype=float)
        stats = dbc.measure_board({7: sq})
        np.testing.assert_allclose(stats['tag_centers'][7], [1.0, 1.0, 1.0])


class TestIntegrationSyntheticBoard(unittest.TestCase):
    """Render a real tag36h11 board as a textured mesh, then recover it.

    This is the test that actually proves the whole chain -- ray grid, texture
    sampling, detection, and the lift back to 3D -- composes without a mirror
    or a transpose, because it checks the *recovered world coordinates* of
    known tags against where they were placed.
    """

    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
            import open3d as o3d  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise unittest.SkipTest(f"needs cv2 + open3d: {exc}")
        if not hasattr(o3d.t.geometry, 'RaycastingScene'):  # pragma: no cover
            raise unittest.SkipTest("needs Open3D >= 0.14 RaycastingScene")

    def test_recovers_tag_ids_and_world_geometry(self):
        import cv2
        import open3d as o3d

        tag_m = 0.064
        pitch_a, pitch_b = 0.084, 0.124
        tag_ids = [10, 11, 12, 13]
        # Tag centres on a plane at y = 0.25, laid out in (x, z).
        centers = {10: (0.0, 0.0), 11: (pitch_a, 0.0),
                   12: (0.0, pitch_b), 13: (pitch_a, pitch_b)}

        # --- build the texture: a white sheet carrying the four tags ---
        px_per_m = 4000
        sheet = (-0.05, pitch_a + 0.05, -0.05, pitch_b + 0.05)
        tw = int(round((sheet[1] - sheet[0]) * px_per_m))
        th = int(round((sheet[3] - sheet[2]) * px_per_m))
        texture = np.full((th, tw, 3), 255, dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        tag_px = int(round(tag_m * px_per_m))
        for tag_id, (ca, cb) in centers.items():
            img = cv2.aruco.generateImageMarker(dictionary, tag_id, tag_px)
            a0 = int(round((ca - tag_m / 2 - sheet[0]) * px_per_m))
            b0 = int(round((cb - tag_m / 2 - sheet[2]) * px_per_m))
            texture[b0:b0 + tag_px, a0:a0 + tag_px] = img[:, :, None]

        # --- build the mesh: one textured quad coplanar with the sheet ---
        y = 0.25
        verts = np.array([[sheet[0], y, sheet[2]],
                          [sheet[1], y, sheet[2]],
                          [sheet[1], y, sheet[3]],
                          [sheet[0], y, sheet[3]]], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        # UV u follows world x, v follows world z -- so texture row 0 (v=0) is
        # the sheet's low-z edge, matching render_orthophoto's row convention.
        uv = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (1.0, 1.0), 3: (0.0, 1.0)}
        triangle_uvs = np.array([uv[i] for t in tris for i in t], dtype=np.float64)

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        mesh.triangles = o3d.utility.Vector3iVector(tris)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        mesh_data = {'texture': texture, 'triangle_uvs': triangle_uvs,
                     'triangles': tris}

        window = sheet
        width = 1400
        height = int(round(width * (sheet[3] - sheet[2]) / (sheet[1] - sheet[0])))
        image, heights = dbc.render_orthophoto(scene, mesh_data, window, width, height,
                                               'y', 1.0, 5.0)

        # The ray hits must report the plane's true height.
        valid = np.isfinite(heights)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(heights[valid], y, atol=1e-4)

        detections = dbc.detect_tags(image)
        self.assertEqual(sorted(detections), tag_ids)

        for tag_id in tag_ids:
            pts, ok = dbc.corners_to_world(detections[tag_id], window, width, height,
                                           'y', 1.0, scene, 5.0)
            self.assertTrue(ok.all())
            np.testing.assert_allclose(pts[:, 1], y, atol=1e-4)
            # Recovered centre must land where the tag was placed, to well
            # under a millimetre. A mirror or transpose would blow this up.
            ca, cb = centers[tag_id]
            np.testing.assert_allclose(pts[:, 0].mean(), ca, atol=5e-4)
            np.testing.assert_allclose(pts[:, 2].mean(), cb, atol=5e-4)
            edges = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
            np.testing.assert_allclose(edges, tag_m, atol=1e-3)

    def test_a_mirrored_texture_fails_to_decode(self):
        """The anti-mirror guard the script's docstring claims, actually tested."""
        import cv2
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        tag = cv2.aruco.generateImageMarker(dictionary, 10, 400)
        canvas = np.full((600, 600), 255, dtype=np.uint8)
        canvas[100:500, 100:500] = tag
        rgb = np.dstack([canvas] * 3)
        self.assertEqual(sorted(dbc.detect_tags(rgb)), [10])
        mirrored = np.ascontiguousarray(rgb[:, ::-1])
        self.assertNotIn(10, dbc.detect_tags(mirrored))


if __name__ == '__main__':
    unittest.main(verbosity=2)


class MarkerSizedLadder(unittest.TestCase):
    """The second detection stage (2026-11-02): once a first pass has measured the marker,
    the threshold window should track the MARKER, not the image. `adaptive_thresh_ladder`
    caps at min(side)//8, which on the YellowToast `_02` refine pass (1200x996, tag ~305 px)
    topped out at 125 px and found 2 of 3 tags; 251-401 px found all 3."""

    def test_candidates_are_odd_ascending_and_unique(self):
        for edge in (40.0, 128.0, 305.0, 901.0):
            ladder = dbc.marker_sized_ladder(edge)
            self.assertTrue(all(w % 2 == 1 for w in ladder), ladder)
            self.assertEqual(ladder, sorted(ladder))
            self.assertEqual(len(ladder), len(set(ladder)))

    def test_spans_the_window_range_the_real_scan_needed(self):
        # tag measured at ~305 px -> must reach into the 251-401 px band that worked
        ladder = dbc.marker_sized_ladder(305.0)
        self.assertTrue(any(251 <= w <= 401 for w in ladder), ladder)

    def test_reaches_about_one_marker_width(self):
        ladder = dbc.marker_sized_ladder(200.0)
        self.assertGreaterEqual(max(ladder), 200)

    def test_tiny_marker_does_not_produce_degenerate_windows(self):
        self.assertTrue(all(w >= 3 for w in dbc.marker_sized_ladder(4.0)))

    def test_median_tag_edge_px_measures_a_square(self):
        square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
        self.assertAlmostEqual(dbc.median_tag_edge_px({7: square}), 10.0)

    def test_median_tag_edge_px_is_none_when_nothing_was_found(self):
        self.assertIsNone(dbc.median_tag_edge_px({}))

    def test_median_is_robust_to_one_bad_tag(self):
        good = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
        bad = np.array([[0.0, 0.0], [90.0, 0.0], [90.0, 90.0], [0.0, 90.0]])
        self.assertAlmostEqual(dbc.median_tag_edge_px({1: good, 2: good, 3: bad}), 10.0)
