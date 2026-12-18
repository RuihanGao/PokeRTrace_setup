"""Tests for check_registration_flip.py.

The load-bearing test is `test_mirrored_scene_fails`: build a correct synthetic
registration, reflect it through the table plane, and require the checker to
reject the reflection while accepting the original. That is the exact failure
mode of 2026-08-25, and the reason this module exists -- a checker that passes
both is worse than useless, because it would launder a flip as verified.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_registration_flip as crf  # noqa: E402


def board_corners(z=0.0):
    """16 corners of a 4-tag board lying in the z = `z` plane."""
    pts = []
    for cx, cy in [(0.0, 0.0), (0.084, 0.0), (0.0, 0.124), (0.084, 0.124)]:
        h = 0.032
        pts += [[cx - h, cy - h, z], [cx + h, cy - h, z],
                [cx + h, cy + h, z], [cx - h, cy + h, z]]
    return np.array(pts)


class TestFitPlane(unittest.TestCase):
    def test_recovers_an_axis_aligned_plane(self):
        normal, centroid = crf.fit_plane(board_corners(z=0.37))
        self.assertAlmostEqual(abs(float(normal[2])), 1.0, places=9)
        self.assertAlmostEqual(float(centroid[2]), 0.37, places=9)

    def test_recovers_a_tilted_plane(self):
        pts = board_corners()
        angle = np.radians(20.0)
        rot = np.array([[1, 0, 0],
                        [0, np.cos(angle), -np.sin(angle)],
                        [0, np.sin(angle), np.cos(angle)]])
        normal, _ = crf.fit_plane(pts @ rot.T)
        expected = rot @ np.array([0.0, 0.0, 1.0])
        self.assertAlmostEqual(abs(float(normal @ expected)), 1.0, places=9)

    def test_rejects_too_few_points(self):
        with self.assertRaises(ValueError):
            crf.fit_plane(np.zeros((2, 3)))


class TestOrientNormal(unittest.TestCase):
    def test_flips_when_reference_is_on_the_negative_side(self):
        normal = np.array([0.0, 0.0, 1.0])
        centroid = np.zeros(3)
        out = crf.orient_normal_toward(normal, centroid, np.array([[0.0, 0.0, -1.0]]))
        np.testing.assert_allclose(out, [0.0, 0.0, -1.0])

    def test_leaves_an_already_correct_normal_alone(self):
        normal = np.array([0.0, 0.0, 1.0])
        out = crf.orient_normal_toward(normal, np.zeros(3), np.array([[0.0, 0.0, 2.0]]))
        np.testing.assert_allclose(out, normal)

    def test_uses_the_sum_over_all_references(self):
        # Two references above, one slightly below -> net above, no flip.
        refs = np.array([[0, 0, 1.0], [0, 0, 1.0], [0, 0, -0.5]])
        out = crf.orient_normal_toward(np.array([0.0, 0.0, 1.0]), np.zeros(3), refs)
        np.testing.assert_allclose(out, [0.0, 0.0, 1.0])


class TestSignedDistances(unittest.TestCase):
    def test_sign_and_magnitude(self):
        d = crf.signed_distances(np.array([[0, 0, 2.0], [0, 0, -3.0]]),
                                 np.array([0.0, 0.0, 1.0]), np.zeros(3))
        np.testing.assert_allclose(d, [2.0, -3.0])

    def test_is_offset_from_the_centroid_not_the_origin(self):
        d = crf.signed_distances(np.array([[0, 0, 2.0]]),
                                 np.array([0.0, 0.0, 1.0]),
                                 np.array([0.0, 0.0, 0.5]))
        np.testing.assert_allclose(d, [1.5])


class TestApplySimilarity(unittest.TestCase):
    def test_matches_mesh_aligns_convention(self):
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        out = crf.apply_similarity(np.array([[1.0, 0.0, 0.0]]), 2.0, R, [0.0, 0.0, 5.0])
        np.testing.assert_allclose(out, [[0.0, 2.0, 5.0]], atol=1e-12)


class TestCameraWorldPositions(unittest.TestCase):
    def test_world_camera_is_at_the_origin_and_others_are_not(self):
        meta = {'fitted_extrinsics': {
            'A->B': {'R': np.eye(3).tolist(), 't': [0.1, 0.2, 0.3]},
            'A->C': {'R': np.eye(3).tolist(), 't': [-0.4, 0.0, 0.5]},
            'B->C': {'R': np.eye(3).tolist(), 't': [-0.5, -0.2, 0.2]},
        }}
        positions = crf.camera_world_positions(meta, world_serial='A')
        np.testing.assert_allclose(positions['A'], np.zeros(3), atol=1e-12)
        self.assertEqual(sorted(positions), ['A', 'B', 'C'])
        self.assertGreater(np.linalg.norm(positions['B']), 0.0)

    def test_defaults_to_the_lowest_serial(self):
        meta = {'fitted_extrinsics': {
            'A->B': {'R': np.eye(3).tolist(), 't': [0.1, 0.2, 0.3]}}}
        positions = crf.camera_world_positions(meta)
        np.testing.assert_allclose(positions['A'], np.zeros(3), atol=1e-12)


class TestNearestScanDistance(unittest.TestCase):
    def test_picks_the_closest_point(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
        out = crf.nearest_scan_distance(pts, {'cam': np.array([1.2, 0.0, 0.0])})
        self.assertAlmostEqual(out['cam'], 0.2, places=9)


class TestEvaluate(unittest.TestCase):
    """The whole point: accept a correct registration, reject its reflection."""

    def setUp(self):
        self.board = board_corners(z=0.0)
        # Three cameras 0.5-0.6 m above the board plane. Deliberately NOT
        # symmetric about the origin: a symmetric layout would map onto itself
        # under a 180 deg in-plane rotation and hide that failure mode.
        self.cameras = {
            '104122064031': np.array([0.0, 0.0, 0.0]),      # world origin
            '104122064169': np.array([-0.45, 0.30, 0.55]),
            '145522066514': np.array([-0.38, -0.34, 0.50]),
        }
        # A "scan": the tabletop, plus a pole of points rising to each
        # non-origin camera.
        table = np.random.RandomState(0).uniform(-0.3, 0.3, size=(300, 3))
        table[:, 2] = 0.0
        poles = []
        for cam in list(self.cameras.values())[1:]:
            for frac in np.linspace(0.3, 1.0, 40):
                poles.append(cam * frac)
        self.scan = np.vstack([table, np.array(poles)])

    def test_correct_registration_passes_both_checks(self):
        result = crf.evaluate(self.scan, self.board, self.cameras)
        self.assertTrue(result['sign_check_pass'])
        self.assertTrue(result['landmark_check_pass'])
        self.assertTrue(result['pass'])
        self.assertGreater(result['scan_extent_above_m'], 0.4)
        self.assertGreater(result['points_above_plane'], result['points_below_plane'])

    def test_mirrored_scene_fails(self):
        mirrored = self.scan.copy()
        mirrored[:, 2] *= -1.0  # reflect through the board plane at z = 0
        result = crf.evaluate(mirrored, self.board, self.cameras)
        self.assertFalse(result['sign_check_pass'])
        self.assertFalse(result['pass'])
        self.assertEqual(result['points_above_plane'], 0)
        self.assertGreater(result['points_below_plane'], 0)
        self.assertLess(result['scan_extent_below_m'], -0.4)

    def test_sign_test_is_not_decided_by_one_stray_point(self):
        """A lone spike above the plane must not rescue a mirrored scene."""
        mirrored = np.vstack([self.scan * np.array([1.0, 1.0, -1.0]),
                              np.array([[0.0, 0.0, 0.9]])])
        result = crf.evaluate(mirrored, self.board, self.cameras)
        self.assertEqual(result['points_above_plane'], 1)
        self.assertFalse(result['sign_check_pass'])

    def test_board_metrics_are_unchanged_by_the_mirror(self):
        """Demonstrates *why* Step 6A/6B cannot see this.

        Reflecting through the board's own plane maps the board exactly onto
        itself, so any metric computed from board corners alone is identical
        for the flipped and unflipped scenes -- which is what made the
        2026-08-25 flip pass every check that was run.
        """
        mirrored = self.board.copy()
        mirrored[:, 2] *= -1.0
        np.testing.assert_allclose(np.sort(mirrored, axis=0),
                                   np.sort(self.board, axis=0), atol=1e-12)

    def test_in_plane_180_rotation_passes_the_sign_test_but_fails_landmarks(self):
        """The stronger check earns its keep here.

        A 180 deg in-plane rotation keeps every camera above the table, so the
        signed-distance test cannot see it; only landmark proximity can.
        """
        rotated = self.scan.copy()
        rotated[:, 0] *= -1.0
        rotated[:, 1] *= -1.0
        result = crf.evaluate(rotated, self.board, self.cameras)
        self.assertTrue(result['sign_check_pass'])
        self.assertFalse(result['landmark_check_pass'])
        self.assertFalse(result['pass'])

    def test_world_origin_camera_is_excluded_from_proximity(self):
        result = crf.evaluate(self.scan, self.board, self.cameras)
        self.assertNotIn('104122064031', result['nearest_scan_point_to_camera_m'])
        self.assertEqual(sorted(result['nearest_scan_point_to_camera_m']),
                         ['104122064169', '145522066514'])

    def test_no_tall_geometry_fails_rather_than_silently_passing(self):
        """A scan with no pole in frame must not be reported as verified."""
        table_only = self.scan[self.scan[:, 2] < 0.01]
        result = crf.evaluate(table_only, self.board, self.cameras)
        self.assertFalse(result['pass'])
        self.assertEqual(result["points_above_plane"], 0)

    def test_plane_normal_is_oriented_toward_the_cameras(self):
        result = crf.evaluate(self.scan, self.board, self.cameras)
        for height in result['camera_heights_above_table_m'].values():
            self.assertGreaterEqual(height, 0.0)


class TestRegistrationAgreement(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(1)
        self.ref = rng.uniform(-0.2, 0.2, size=(500, 3))

    def test_identical_sets_agree_exactly(self):
        out = crf.registration_agreement(self.ref, self.ref)
        self.assertAlmostEqual(out['median_m'], 0.0, places=12)
        self.assertAlmostEqual(out['max_m'], 0.0, places=12)

    def test_a_rigid_offset_shows_up_as_that_offset(self):
        out = crf.registration_agreement(self.ref + np.array([0.0, 0.0, 0.05]), self.ref)
        # Nearest neighbour is not exactly the shifted twin in a random cloud,
        # but the median must be the same order as the shift, not ~0.
        self.assertGreater(out['median_m'], 0.01)

    def test_empty_input_returns_none(self):
        self.assertIsNone(crf.registration_agreement(np.zeros((0, 3)), self.ref))
        self.assertIsNone(crf.registration_agreement(self.ref, np.zeros((0, 3))))

    def test_subsampling_is_deterministic_and_bounded(self):
        big = np.random.RandomState(2).uniform(-0.2, 0.2, size=(5000, 3))
        a = crf.registration_agreement(big, self.ref, max_points=100)
        b = crf.registration_agreement(big, self.ref, max_points=100)
        self.assertEqual(a, b)
        self.assertLessEqual(a['n_points'], 100)


class TestEvaluateWithReference(unittest.TestCase):
    """A scan with no camera in frame, verified against one that had.

    This is the 2026-10-11 scan-03 situation: the tighter re-scan improved the
    plush but lost the camera poles, so the landmark check cannot run. The
    substitute must still reject a flip and a rotation, or it is not a check.
    """

    def setUp(self):
        self.board = board_corners(z=0.0)
        self.cameras = {
            '104122064031': np.array([0.0, 0.0, 0.0]),
            '104122064169': np.array([-0.45, 0.30, 0.55]),
            '145522066514': np.array([-0.38, -0.34, 0.50]),
        }
        rng = np.random.RandomState(0)
        table = rng.uniform(-0.3, 0.3, size=(300, 3))
        table[:, 2] = 0.0
        # Reference scan: table + poles all the way up to the cameras.
        poles = [cam * frac for cam in list(self.cameras.values())[1:]
                 for frac in np.linspace(0.3, 1.0, 40)]
        self.reference = np.vstack([table, np.array(poles)])
        # New scan: same scene, but the poles are cut off at 45% -- no camera.
        stubs = [cam * frac for cam in list(self.cameras.values())[1:]
                 for frac in np.linspace(0.3, 0.45, 40)]
        self.scan = np.vstack([table, np.array(stubs)])

    def test_landmark_fails_but_reference_agreement_rescues_it(self):
        bare = crf.evaluate(self.scan, self.board, self.cameras, min_height=0.1)
        self.assertTrue(bare['sign_check_pass'])
        self.assertFalse(bare['landmark_check_pass'])
        self.assertFalse(bare['agreement_check_available'])
        self.assertFalse(bare['pass'])

        checked = crf.evaluate(self.scan, self.board, self.cameras, min_height=0.1,
                               reference_points_world=self.reference)
        self.assertTrue(checked['agreement_check_available'])
        self.assertTrue(checked['agreement_check_pass'])
        self.assertFalse(checked['landmark_check_pass'])
        self.assertTrue(checked['pass'])

    def test_reference_agreement_still_rejects_a_mirror(self):
        mirrored = self.scan * np.array([1.0, 1.0, -1.0])
        out = crf.evaluate(mirrored, self.board, self.cameras, min_height=0.1,
                           reference_points_world=self.reference)
        self.assertFalse(out['agreement_check_pass'])
        self.assertFalse(out['sign_check_pass'])
        self.assertFalse(out['pass'])

    def test_reference_agreement_still_rejects_an_in_plane_rotation(self):
        rotated = self.scan * np.array([-1.0, -1.0, 1.0])
        out = crf.evaluate(rotated, self.board, self.cameras, min_height=0.1,
                           reference_points_world=self.reference)
        self.assertTrue(out['sign_check_pass'])      # rotation keeps it above
        self.assertFalse(out['agreement_check_pass'])
        self.assertFalse(out['pass'])

    def test_a_good_landmark_still_passes_without_a_reference(self):
        out = crf.evaluate(self.reference, self.board, self.cameras, min_height=0.1)
        self.assertTrue(out['landmark_check_pass'])
        self.assertTrue(out['pass'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
