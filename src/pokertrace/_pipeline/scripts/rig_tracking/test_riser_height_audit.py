"""Independent synthetic controls for the differential riser experiment."""
import copy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import riser_height_audit as audit


def holds(scale=1.0, offset=-0.014, lever=0.14486):
    result = []
    for rise in (0.0, 0.050, 0.0):
        centres = np.tile([0.1, -0.2, offset + scale * (lever + rise)], (60, 1))
        result.append({'centres': centres, 'rotations': np.tile(np.eye(3), (60, 1, 1))})
    return result


class TestRiserComparison(unittest.TestCase):
    def analyze(self, samples=None, **kwargs):
        return audit.compare_holds(samples or holds(), [0, 0, 1], 50.0, **kwargs)

    def test_constant_bias_and_arbitrary_lever_cancel(self):
        for lever in (0.080, 0.131, 0.14486, 0.220):
            for offset in (-0.038, -0.014, 0.0, 0.050):
                report = self.analyze(holds(lever=lever, offset=offset))
                self.assertTrue(report['usable'])
                self.assertAlmostEqual(report['rise_mm'], 50.0)
                self.assertAlmostEqual(report['scale_ratio'], 1.0)
                self.assertEqual(report['interpretation'], 'consistent_with_unit_local_scale')

    def test_detects_ten_percent_scale_error_despite_constant_bias(self):
        report = self.analyze(holds(scale=0.9))
        self.assertTrue(report['usable'])
        self.assertAlmostEqual(report['rise_mm'], 45.0)
        self.assertEqual(report['interpretation'], 'local_scale_discrepancy')

    def test_arbitrary_world_frame_and_translation(self):
        samples = holds()
        rotation = Rotation.from_euler('xyz', [20, -40, 83], degrees=True).as_matrix()
        for sample in samples:
            sample['centres'] = sample['centres'] @ rotation.T + [2, -1, 8]
            sample['rotations'] = rotation @ sample['rotations']
        report = audit.compare_holds(samples, rotation[:, 2], 50.0)
        self.assertAlmostEqual(report['rise_mm'], 50.0)
        self.assertTrue(report['usable'])

    def test_orientation_change_cannot_be_called_scale_error(self):
        samples = holds()
        rot = Rotation.from_euler('y', 20, degrees=True).as_matrix()
        samples[1]['rotations'][:] = rot
        samples[1]['centres'][:, 2] -= 0.14486 * (1 - rot[2, 2])
        report = self.analyze(samples)
        self.assertFalse(report['usable'])
        self.assertIsNone(report['scale_ratio'])
        self.assertEqual(report['interpretation'], 'inconclusive')

    def test_yaw_change_is_visible_even_with_vertical_axis(self):
        samples = holds()
        samples[1]['rotations'][:] = Rotation.from_euler('z', 25, degrees=True).as_matrix()
        self.assertFalse(self.analyze(samples)['usable'])

    def test_return_drift_blocks_scale_claim(self):
        samples = holds()
        samples[2]['centres'][:, 2] += 0.006
        report = self.analyze(samples)
        self.assertAlmostEqual(report['return_delta_mm'], 6)
        self.assertFalse(report['usable'])

    def test_unstable_hold_is_not_repaired_by_more_samples(self):
        samples = holds()
        samples[1]['centres'][:, 2] += np.linspace(-0.007, 0.007, 60)
        self.assertFalse(self.analyze(samples)['usable'])

    def test_horizontal_move_blocks_local_comparison(self):
        samples = holds()
        samples[1]['centres'][:, 0] += 0.030
        self.assertFalse(self.analyze(samples)['usable'])

    def test_insufficient_data_and_bad_thickness_fail_loudly(self):
        samples = holds()
        samples[1] = {key: value[:2] for key, value in samples[1].items()}
        with self.assertRaises(ValueError):
            self.analyze(samples)
        for thickness in (0, -5, float('nan')):
            with self.assertRaises(ValueError):
                audit.compare_holds(holds(), [0, 0, 1], thickness)

    def test_nonfinite_and_nonrotation_inputs_rejected(self):
        samples = holds()
        samples[0]['centres'][0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.analyze(samples)
        samples = holds()
        samples[0]['rotations'][0] *= 2
        with self.assertRaises(ValueError):
            self.analyze(samples)


class TestWindowSelection(unittest.TestCase):
    def rows_and_poses(self):
        rows = [{'index': i, 't': 100 + i,
                 'detections': {'a': {'tags': {'0': {}, '1': {}}},
                                'b': {'tags': {'0': {}, '1': {}}}}} for i in range(8)]
        poses = [{'t': [0, 0, i / 100], 'R': np.eye(3),
                  'info': {'final_rms_px': 1.0}} for i in range(8)]
        return rows, poses

    def test_window_uses_time_and_reports_dropped_rows(self):
        rows, poses = self.rows_and_poses()
        poses[2] = None
        rows[3]['detections'] = {'a': {'tags': {'0': {}}}}
        poses[4]['info']['final_rms_px'] = 10.0
        samples = audit.select_holds(rows, poses, [(1, 6)])
        self.assertEqual(samples[0]['indices'], [1, 5])
        self.assertEqual(samples[0]['selected_rows'], 5)
        self.assertEqual(samples[0]['rejected_rows'], 3)

    def test_duplicates_bad_times_and_overlapping_windows_rejected(self):
        rows, poses = self.rows_and_poses()
        with self.assertRaises(ValueError):
            audit.select_holds(rows, poses, [(1, 4), (3, 6)])
        bad = copy.deepcopy(rows)
        bad[2]['index'] = bad[1]['index']
        with self.assertRaises(ValueError):
            audit.select_holds(bad, poses, [(1, 4)])
        bad = copy.deepcopy(rows)
        bad[2]['t'] = bad[1]['t'] - 1
        with self.assertRaises(ValueError):
            audit.select_holds(bad, poses, [(1, 4)])


if __name__ == '__main__':
    unittest.main()
