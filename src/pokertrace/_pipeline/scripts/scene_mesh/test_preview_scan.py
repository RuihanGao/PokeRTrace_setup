"""Tests for preview_scan.py's projection math.

Only the geometry is tested; the matplotlib rendering is left untested, matching
the precedent set by `generate_apriltag_board.py` / `generate_checkerboard.py`
in this repo. What matters for the Phase 8.1 landmark check is that (a) the
painter's-algorithm depth ordering really is "larger = nearer the viewer", or
the scan renders inside-out and a pole hidden behind the table would appear in
front of it, and (b) a top-down view actually collapses the up axis.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preview_scan import AXES, crop_bbox, project_orthographic, view_basis  # noqa: E402


class TestCropBbox(unittest.TestCase):
    def setUp(self):
        self.pts = np.array([[0.0, 0.0, 0.0],
                             [1.0, 1.0, 1.0],
                             [-1.0, 0.5, 0.2],
                             [0.2, 5.0, 0.1]])
        self.cols = np.tile(np.arange(4.0)[:, None], (1, 3)) / 4.0

    def test_keeps_only_inside_points(self):
        pts, cols, keep = crop_bbox(self.pts, self.cols, [-0.5, 0.5, -0.5, 0.5, -0.5, 0.5])
        self.assertEqual(len(pts), 1)
        np.testing.assert_allclose(pts[0], [0.0, 0.0, 0.0])
        self.assertEqual(len(cols), 1)
        self.assertEqual(keep.tolist(), [True, False, False, False])

    def test_nan_bound_is_unbounded(self):
        # Crop in x and z only; leave height free. Point 3 is far up in y but
        # inside the horizontal window, so it must survive.
        pts, _, keep = crop_bbox(self.pts, self.cols,
                                 [-0.5, 0.5, float('nan'), float('nan'), -0.5, 0.5])
        self.assertEqual(keep.tolist(), [True, False, False, True])
        self.assertEqual(len(pts), 2)

    def test_colors_stay_aligned_with_points(self):
        pts, cols, _ = crop_bbox(self.pts, self.cols, [-2.0, 2.0, 0.4, 2.0, -2.0, 2.0])
        self.assertEqual(len(pts), len(cols))
        np.testing.assert_allclose(cols[:, 0], [0.25, 0.5])  # points 1 and 2

    def test_empty_result_is_allowed(self):
        pts, cols, keep = crop_bbox(self.pts, self.cols, [10.0, 11.0, 10.0, 11.0, 10.0, 11.0])
        self.assertEqual(len(pts), 0)
        self.assertEqual(len(cols), 0)
        self.assertFalse(keep.any())


class TestViewBasis(unittest.TestCase):
    def test_basis_is_orthonormal_right_handed(self):
        for up_key in ('x', 'y', 'z'):
            for az in (0, 37, 90, 180, 300):
                for el in (0, 30, 89):
                    right, screen_up, view_dir = view_basis(AXES[up_key], az, el)
                    for v in (right, screen_up, view_dir):
                        self.assertAlmostEqual(np.linalg.norm(v), 1.0, places=9)
                    self.assertAlmostEqual(right @ screen_up, 0.0, places=9)
                    self.assertAlmostEqual(right @ view_dir, 0.0, places=9)
                    self.assertAlmostEqual(screen_up @ view_dir, 0.0, places=9)
                    np.testing.assert_allclose(np.cross(right, screen_up), view_dir,
                                               atol=1e-9)

    def test_elevation_90_looks_down_the_up_axis(self):
        _, _, view_dir = view_basis(AXES['z'], azimuth_deg=0, elevation_deg=90)
        np.testing.assert_allclose(view_dir, AXES['z'], atol=1e-9)

    def test_elevation_0_view_dir_is_horizontal(self):
        _, _, view_dir = view_basis(AXES['y'], azimuth_deg=123, elevation_deg=0)
        self.assertAlmostEqual(view_dir @ AXES['y'], 0.0, places=9)

    def test_negative_up_axis_flips_the_screen_vertical(self):
        _, up_pos, _ = view_basis(AXES['y'], 0, 40)
        _, up_neg, _ = view_basis(-AXES['y'], 0, 40)
        # Same scene, opposite notion of "up" -> the screen vertical must have
        # an opposite component along the world y axis.
        self.assertLess((up_pos @ AXES['y']) * (up_neg @ AXES['y']), 0.0)


class TestProjectOrthographic(unittest.TestCase):
    def test_depth_larger_means_nearer_the_viewer(self):
        # Camera sits along +z looking down at the scene.
        up = AXES['z']
        near = np.array([[0.0, 0.0, 1.0]])
        far = np.array([[0.0, 0.0, -1.0]])
        _, d_near = project_orthographic(near, up, 0, 90)
        _, d_far = project_orthographic(far, up, 0, 90)
        self.assertGreater(d_near[0], d_far[0])
        # ...so argsort(depth) is back-to-front draw order.
        pts = np.vstack([near, far])
        _, depth = project_orthographic(pts, up, 0, 90)
        self.assertEqual(list(np.argsort(depth)), [1, 0])

    def test_top_down_collapses_the_up_axis(self):
        up = AXES['z']
        pts = np.array([[0.3, -0.2, 0.0],
                        [0.3, -0.2, 5.0]])  # same horizontal spot, different height
        xy, _ = project_orthographic(pts, up, azimuth_deg=0, elevation_deg=90)
        np.testing.assert_allclose(xy[0], xy[1], atol=1e-9)

    def test_projection_preserves_distance_within_the_view_plane(self):
        up = AXES['y']
        a = np.array([[0.0, 0.0, 0.0]])
        right, _, _ = view_basis(up, 55, 25)
        b = a + 0.37 * right
        xy, _ = project_orthographic(np.vstack([a, b]), up, 55, 25)
        self.assertAlmostEqual(np.linalg.norm(xy[1] - xy[0]), 0.37, places=9)

    def test_rotating_azimuth_180_mirrors_the_screen_x_axis(self):
        up = AXES['y']
        pts = np.random.RandomState(0).randn(20, 3)
        xy_a, _ = project_orthographic(pts, up, 10, 40)
        xy_b, _ = project_orthographic(pts, up, 190, 40)
        np.testing.assert_allclose(xy_a[:, 0], -xy_b[:, 0], atol=1e-9)

    def test_shape_contract(self):
        pts = np.zeros((7, 3))
        xy, depth = project_orthographic(pts, AXES['y'], 0, 45)
        self.assertEqual(xy.shape, (7, 2))
        self.assertEqual(depth.shape, (7,))


if __name__ == '__main__':
    unittest.main(verbosity=2)
