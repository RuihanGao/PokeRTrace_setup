import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from export_mesh_frame_template import transform_obj_lines
from mesh_align import apply_similarity, invert_similarity


def _rot(ax, ang):
    ax = np.asarray(ax, dtype=float)
    ax = ax / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


class TransformObjLines(unittest.TestCase):
    def setUp(self):
        self.s, self.R, self.t = 1.0554, _rot([0.3, -0.7, 0.6], 0.9), np.array([0.1, -0.2, 0.47])
        self.inv = invert_similarity(self.s, self.R, self.t)

    def test_round_trip_returns_original_vertices(self):
        lines = ['v 0.1 0.2 0.3\n', 'v -0.4 0.05 1.2\n']
        out = list(transform_obj_lines(lines, *self.inv))
        back = apply_similarity(
            np.array([[float(x) for x in l.split()[1:4]] for l in out]), self.s, self.R, self.t)
        np.testing.assert_allclose(back, [[0.1, 0.2, 0.3], [-0.4, 0.05, 1.2]], atol=1e-9)

    def test_non_vertex_lines_pass_through_byte_identical(self):
        lines = ['# comment\n', 'mtllib plush.mtl\n', 'usemtl Material\n',
                 'vt 0.25 0.75\n', 'f 1/1/1 2/2/2 3/3/3\n', 's off\n']
        self.assertEqual(list(transform_obj_lines(lines, *self.inv)), lines)

    def test_normals_are_rotated_not_translated_and_stay_unit(self):
        out = list(transform_obj_lines(['vn 0 0 1\n'], *self.inv))
        d = np.array([float(x) for x in out[0].split()[1:4]])
        # rotated by R_inv only -- translation and scale must not appear
        np.testing.assert_allclose(d, self.inv[1] @ np.array([0.0, 0.0, 1.0]), atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.0, places=9)

    def test_vertex_colour_suffix_is_preserved(self):
        out = list(transform_obj_lines(['v 0.1 0.2 0.3 0.5 0.6 0.7\n'], *self.inv))
        self.assertTrue(out[0].rstrip().endswith('0.5 0.6 0.7'))


if __name__ == '__main__':
    unittest.main()
