"""Tests for adopt_factory_intrinsics.

This script rewrites production calibration files, so the pure transformation is
pinned here before it is let near them.
"""
import json
import os
import shutil
import tempfile
import unittest

from adopt_factory_intrinsics import backup_path, build_calib_param, write_calib


class TestBuildCalibParam(unittest.TestCase):
    def setUp(self):
        self.p = build_calib_param(fx=607.8526, fy=607.5327, cx=324.0559, cy=236.9251,
                                   width=640, height=480)

    def test_has_exactly_the_keys_the_loaders_expect(self):
        self.assertEqual(set(self.p), {'intrinsics', 'distortion', 'optimal_intrinsics',
                                       'roi', 'provenance'})
        self.assertEqual(set(self.p['intrinsics']), {'fx', 'fy', 'cx', 'cy'})
        self.assertEqual(set(self.p['optimal_intrinsics']), {'fx', 'fy', 'cx', 'cy'})
        self.assertEqual(set(self.p['roi']), {'x', 'y', 'w', 'h'})

    def test_distortion_is_all_zero_in_the_eight_coefficient_layout(self):
        """The loaders read k1,k2,p1,p2,k3,k4,k5,k6; the colour stream is
        delivered rectified, so every one of them must be zero."""
        d = self.p['distortion']
        self.assertEqual(set(d), {'k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6'})
        for k, v in d.items():
            self.assertEqual(v, 0.0, f'{k} must be zero')

    def test_optimal_equals_raw(self):
        """With zero distortion, cv2.undistort is a no-op, so the K that matches
        a rectified image is the raw K. Keeping these equal is what stops the
        rig-PnP path and the triangulation path using different camera models --
        under the old files they differed by up to 4.8 %.
        """
        self.assertEqual(self.p['optimal_intrinsics'], self.p['intrinsics'])

    def test_roi_is_the_full_frame(self):
        self.assertEqual(self.p['roi'], {'x': 0, 'y': 0, 'w': 640, 'h': 480})

    def test_values_are_carried_through_exactly(self):
        i = self.p['intrinsics']
        self.assertEqual(i['fx'], 607.8526)
        self.assertEqual(i['fy'], 607.5327)
        self.assertEqual(i['cx'], 324.0559)
        self.assertEqual(i['cy'], 236.9251)

    def test_provenance_is_recorded(self):
        prov = self.p['provenance']
        self.assertIn('rs-enumerate-devices', prov['source'])
        self.assertEqual(prov['resolution'], [640, 480])

    def test_rejects_implausible_focal_length(self):
        """A D415 at 640x480 is ~608 px. Guard against writing a value read at
        the wrong resolution, which would silently scale every solve."""
        with self.assertRaises(ValueError):
            build_calib_param(fx=1380.0, fy=1380.0, cx=640.0, cy=360.0,
                              width=640, height=480)

    def test_rejects_principal_point_outside_the_frame(self):
        with self.assertRaises(ValueError):
            build_calib_param(fx=608.0, fy=608.0, cx=900.0, cy=240.0,
                              width=640, height=480)


class TestWriteAndBackup(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.serial = '104122064031'
        self.path = os.path.join(self.dir, f'calib_param_{self.serial}.json')
        with open(self.path, 'w') as fh:
            json.dump({'intrinsics': {'fx': 1.0}}, fh)

    def test_backup_path_is_dated_and_distinct(self):
        b = backup_path(self.path, '20261026')
        self.assertNotEqual(b, self.path)
        self.assertIn('pre_factory_20261026', b)
        self.assertTrue(b.endswith('.json'))

    def test_write_preserves_the_original_under_the_backup_name(self):
        p = build_calib_param(608.0, 608.0, 320.0, 240.0, 640, 480)
        b = write_calib(self.path, p, '20261026')
        self.assertTrue(os.path.exists(b))
        self.assertEqual(json.load(open(b)), {'intrinsics': {'fx': 1.0}})
        self.assertEqual(json.load(open(self.path))['intrinsics']['fx'], 608.0)

    def test_refuses_to_clobber_an_existing_backup(self):
        p = build_calib_param(608.0, 608.0, 320.0, 240.0, 640, 480)
        write_calib(self.path, p, '20261026')
        with self.assertRaises(FileExistsError):
            write_calib(self.path, p, '20261026')


if __name__ == '__main__':
    unittest.main()
