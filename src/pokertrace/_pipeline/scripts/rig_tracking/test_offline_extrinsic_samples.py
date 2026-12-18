"""Tests for offline_extrinsic_samples.

The point of this module is to regenerate camera-pair extrinsic samples from a
session's ALREADY-RECORDED corner detections, so extrinsics can be re-fitted
under corrected intrinsics without re-waving the rig in front of the cameras.
These tests check that the recovered pair pose is the true one.
"""
import json
import os
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import rig_geometry as rg
from intrinsics_lever_arm_probe import project_rig
from offline_extrinsic_samples import build_parser, samples_from_row, write_samples

TAG_SIZE = 0.018


def _K(f=608.0, cx=320.0, cy=240.0):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=float)


def _row_from_poses(poses_by_serial, K_by_serial):
    """A manifest row whose stored corners are the exact projections of a rig at
    the given per-camera poses."""
    detections = {}
    for serial, (R, t) in poses_by_serial.items():
        corners = project_rig(R, t, TAG_SIZE, K_by_serial[serial])
        detections[serial] = {
            'tags': {str(k): {'corners': v.tolist(), 'reproj_err_px': 0.0}
                     for k, v in corners.items()},
            'num_tags': len(corners),
        }
    return {'index': 0, 't': 123.0, 'detections': detections}


class TestSamplesFromRow(unittest.TestCase):
    def setUp(self):
        self.serials = ['camA', 'camB']
        # Rig seen by camA; camB sits at a known offset/rotation from camA.
        self.R_a = Rotation.from_euler('xyz', [0.1, -0.2, 0.05]).as_matrix()
        self.t_a = np.array([0.02, -0.01, 0.55])
        # True extrinsic T_a_b: maps camB-frame points into camA's frame.
        self.R_ab = Rotation.from_euler('xyz', [0.0, 0.5, 0.0]).as_matrix()
        self.t_ab = np.array([0.30, 0.0, 0.10])
        R_ba, t_ba = rg.invert_pose(self.R_ab, self.t_ab)
        self.R_b = R_ba @ self.R_a
        self.t_b = R_ba @ self.t_a + t_ba
        self.K = {'camA': _K(608.0), 'camB': _K(609.0)}

    def test_recovers_the_true_pair_pose(self):
        row = _row_from_poses({'camA': (self.R_a, self.t_a),
                               'camB': (self.R_b, self.t_b)}, self.K)
        out = samples_from_row(row, self.serials, TAG_SIZE, self.K,
                               {s: np.zeros(5) for s in self.serials}, frame_index=7)
        self.assertEqual(len(out), 1)
        s = out[0]
        self.assertEqual((s['cam_a'], s['cam_b']), ('camA', 'camB'))
        np.testing.assert_allclose(np.array(s['pose_a_b']['R']), self.R_ab, atol=1e-6)
        np.testing.assert_allclose(np.array(s['pose_a_b']['t']), self.t_ab, atol=1e-6)

    def test_emits_the_fields_compute_extrinsics_reads(self):
        row = _row_from_poses({'camA': (self.R_a, self.t_a),
                               'camB': (self.R_b, self.t_b)}, self.K)
        s = samples_from_row(row, self.serials, TAG_SIZE, self.K,
                             {s: np.zeros(5) for s in self.serials}, frame_index=7)[0]
        for key in ('timestamp', 'frame_index', 'cam_a', 'cam_b', 'pose_a_b',
                    'tag_id_a', 'tag_id_b', 'reproj_err_px_a', 'reproj_err_px_b',
                    'ambiguous_a', 'ambiguous_b'):
            self.assertIn(key, s)
        # Joint multi-tag solves are unambiguous by construction.
        self.assertFalse(s['ambiguous_a'])
        self.assertFalse(s['ambiguous_b'])
        self.assertEqual(s['frame_index'], 7)

    def test_skips_a_camera_that_sees_fewer_than_two_tags(self):
        """A single tag's four coplanar points carry the planar two-fold
        ambiguity -- exactly the defect that contaminated the shipped c10 pose.
        Such a camera must not contribute an extrinsic sample."""
        row = _row_from_poses({'camA': (self.R_a, self.t_a),
                               'camB': (self.R_b, self.t_b)}, self.K)
        tags = row['detections']['camB']['tags']
        row['detections']['camB']['tags'] = {k: tags[k] for k in list(tags)[:1]}
        out = samples_from_row(row, self.serials, TAG_SIZE, self.K,
                               {s: np.zeros(5) for s in self.serials}, frame_index=0)
        self.assertEqual(out, [])

    def test_no_sample_when_only_one_camera_sees_the_rig(self):
        row = _row_from_poses({'camA': (self.R_a, self.t_a)}, self.K)
        out = samples_from_row(row, ['camA', 'camB'], TAG_SIZE, self.K,
                               {s: np.zeros(5) for s in ['camA', 'camB']}, frame_index=0)
        self.assertEqual(out, [])

    def test_wrong_intrinsics_still_produce_a_sample_but_a_biased_one(self):
        """Guards the premise of the whole re-fit: the recovered pair pose does
        depend on the assumed intrinsics, so re-fitting under corrected
        intrinsics is a real change, not a no-op."""
        row = _row_from_poses({'camA': (self.R_a, self.t_a),
                               'camB': (self.R_b, self.t_b)}, self.K)
        wrong = {'camA': _K(588.0), 'camB': _K(589.0)}
        s = samples_from_row(row, self.serials, TAG_SIZE, wrong,
                             {s: np.zeros(5) for s in self.serials}, frame_index=0)[0]
        t = np.array(s['pose_a_b']['t'])
        self.assertGreater(np.linalg.norm(t - self.t_ab), 0.005)


class TestWriteSamples(unittest.TestCase):
    def test_writes_one_json_object_per_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'samples.jsonl')
            n = write_samples(path, [{'a': 1}, {'a': 2}])
            self.assertEqual(n, 2)
            lines = [json.loads(l) for l in open(path) if l.strip()]
            self.assertEqual(lines, [{'a': 1}, {'a': 2}])

    def test_refuses_to_append_to_an_existing_file(self):
        """Recording scripts in this repo append, which silently blended two
        rigs' samples twice before. This one refuses."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'samples.jsonl')
            write_samples(path, [{'a': 1}])
            with self.assertRaises(FileExistsError):
                write_samples(path, [{'a': 2}])


class TestRigModelDefaults(unittest.TestCase):
    """The rig model used to FIT extrinsics must be the one used to SOLVE poses.

    Regression test for 2026-11-20. `--tangential-offset-mm` was hardcoded to 0.0 while
    rig_fusion_live.py stamped rig_geometry's 2.4 mm into every recording and
    offline_refusion.py solved poses with it -- so extrinsics were fitted under a
    different rig than they were used with. When 2.4 mm was adopted as the default on
    2026-11-02 this script's own argparse default was missed.

    It was not a silent discrepancy in effect: on the BrownBird_Sitting wave, fitting at
    0.0 gave a loop closure of 6.2 mm (over the ~6 mm gate) against 0.7 mm at 2.4 mm, and
    depth agreement -- evidence neither fit used -- went 7.5 mm/68.1% to 3.9 mm/88.5%.

    Asserting against rig_geometry rather than against literals is the point: a future
    change to the settled geometry propagates here instead of leaving this script behind.
    """

    def setUp(self):
        self.defaults = {a.dest: a.default for a in build_parser()._actions}

    def test_tangential_offset_default_tracks_rig_geometry(self):
        self.assertEqual(self.defaults['tangential_offset_mm'],
                         rg.DEFAULT_TANGENTIAL_OFFSET_M * 1000.0)

    def test_tilt_default_tracks_rig_geometry(self):
        self.assertEqual(self.defaults['tilt_deg'], rg.DEFAULT_TILT_DEG)

    def test_radius_default_defers_to_rig_geometry(self):
        """--radius-mm uses None-means-default; the resolved value is what matters."""
        self.assertIsNone(self.defaults['radius_mm'])

    def test_parsed_defaults_build_the_settled_rig(self):
        """End to end: parsing with no rig flags reproduces build_tag_to_rig_transforms
        at the settled geometry, which is the property the fit actually depends on."""
        args = build_parser().parse_args(['--session', 's', '--output', 'o'])
        from_args = rg.build_tag_to_rig_transforms(
            radius_m=(args.radius_mm / 1000.0) if args.radius_mm is not None
            else rg.DEFAULT_RADIUS_M,
            tilt_deg=args.tilt_deg,
            tangential_offset_m=args.tangential_offset_mm / 1000.0)
        settled = rg.build_tag_to_rig_transforms(
            radius_m=rg.DEFAULT_RADIUS_M, tilt_deg=rg.DEFAULT_TILT_DEG,
            tangential_offset_m=rg.DEFAULT_TANGENTIAL_OFFSET_M)
        self.assertEqual(sorted(from_args), sorted(settled))
        for tag_id in settled:
            R_a, t_a = from_args[tag_id]
            R_s, t_s = settled[tag_id]
            np.testing.assert_allclose(R_a, R_s, atol=1e-12)
            np.testing.assert_allclose(t_a, t_s, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
