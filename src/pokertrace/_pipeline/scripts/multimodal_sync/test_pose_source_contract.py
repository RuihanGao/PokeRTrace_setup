"""Pose provenance regressions: run with unittest, without cameras or a mesh."""
import copy
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rig_tracking'))
import dataset_export as de
import playback_session as ps
import rig_geometry as rg


def pose(R, t):
    return {'R': np.asarray(R).tolist(), 't': np.asarray(t).tolist()}


class PoseContract(unittest.TestCase):
    def setUp(self):
        self.R = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        self.offset = rg.tactile_point_in_rig_frame(.14486)
        self.row = {'index': 37, 't': 1234.567, 'image_paths': {'a': 'original.png'},
                    'rig_pose': pose(np.eye(3), [9, 9, 9]),
                    'tactile_pose': pose(np.eye(3), [8, 8, 8]),
                    'rig_pose_joint': pose(self.R, [1, 2, 3]),
                    'forces': [[.1, .2, 1.3]] * 4}
        self.baseline = [[.1, .2, .3]] * 4

    def build(self, **kwargs):
        return de.build_frame_record(self.row, self.offset, 0., .1,
                    per_taxel_baseline_mean=self.baseline, **kwargs)

    def test_joint_selection_never_uses_stale_raw_tactile(self):
        f = self.build(pose_field='rig_pose_joint', tactile_field='derive')
        np.testing.assert_allclose(f['contact_point_raw'], [.85514, 2, 3])
        np.testing.assert_allclose(f['force_on_object_world_calibrated'], [-4, 0, 0])
        self.assertEqual(f['t'], self.row['t'])
        self.assertEqual(f['index'], 37)
        self.assertEqual(f['rgb_paths'], self.row['image_paths'])
        np.testing.assert_allclose(f['force_xyz_sensor_calibrated'], [0, 0, 4])
        self.assertTrue(f['contact_flag'])

    def test_pose_field_alone_selects_matching_stored_tactile(self):
        self.row['tactile_pose_joint'] = pose(self.R, [.85514, 2, 3])
        np.testing.assert_allclose(self.build(pose_field='rig_pose_joint')['contact_point_raw'],
                                   [.85514, 2, 3])

    def test_incomplete_corrected_selection_requires_explicit_derivation(self):
        with self.assertRaisesRegex(ValueError, 'derive|missing'):
            self.build(pose_field='rig_pose_joint')

    def test_mismatched_field_names_rejected(self):
        with self.assertRaisesRegex(ValueError, 'provenance|match'):
            self.build(pose_field='rig_pose_joint', tactile_field='tactile_pose')

    def test_stale_pose_under_matching_name_rejected(self):
        self.row['tactile_pose_joint'] = self.row['tactile_pose']
        with self.assertRaisesRegex(ValueError, 'transform|geometry'):
            self.build(pose_field='rig_pose_joint')

    def test_null_corrected_rig_suppresses_all_world_geometry(self):
        self.row['rig_pose_joint'] = None
        self.row['tactile_pose_joint'] = self.row['tactile_pose']
        f = self.build(pose_field='rig_pose_joint')
        for k in ('T_world_rig', 'T_world_tactile', 'contact_point_raw',
                  'force_xyz_world', 'force_on_object_world_calibrated'):
            self.assertIsNone(f[k], k)
        self.assertTrue(f['contact_flag'])
        np.testing.assert_allclose(f['force_xyz_sensor_calibrated'], [0, 0, 4])

    def test_null_selected_tactile_remains_null(self):
        self.row['tactile_pose_joint'] = None
        self.assertIsNone(self.build(pose_field='rig_pose_joint')['T_world_tactile'])

    def test_missing_rig_key_is_not_a_null_measurement(self):
        del self.row['rig_pose_joint']
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.build(pose_field='rig_pose_joint', tactile_field='derive')

    def test_derive_requires_explicit_geometry(self):
        with self.assertRaisesRegex(ValueError, 'geometry|offset'):
            de.build_frame_record(self.row, None, 0., .1,
                                  pose_field='rig_pose_joint', tactile_field='derive')

    def test_no_input_mutation(self):
        original = copy.deepcopy(self.row)
        self.build(pose_field='rig_pose_joint', tactile_field='derive')
        self.assertEqual(self.row, original)

    @unittest.skipUnless(__import__("os").environ.get("POKERTRACE_ARCHIVE_TESTS"), "private historical C9 fixture; synthetic pose contracts run offline")
    def test_c9_stored_preview_transform_and_nulls(self):
        root = Path(__file__).resolve().parents[2]
        path = root / 'scripts/rig_tracking/data/c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed/manifest.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        covered = 0
        for row in rows:
            got = ps.tactile_pose_for_row(row, rg.tactile_point_in_rig_frame(.1422),
                                           pose_field='rig_pose_smoothed')
            expected = row['tactile_pose_smoothed']
            if expected is None:
                self.assertIsNone(got)
                continue
            covered += 1
            np.testing.assert_array_equal(got[0], expected['R'])
            np.testing.assert_array_equal(got[1], expected['t'])
            r = row['rig_pose_smoothed']
            np.testing.assert_allclose(np.array(r['R']).T @ (got[1] - r['t']),
                                       [0, 0, -.1422], atol=1e-12)
        self.assertEqual(covered, 221)


class ExportGeometryContract(unittest.TestCase):
    def test_stored_corrected_export_records_and_checks_relative_geometry(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            R=np.eye(3)
            rows=[{'t':float(i),'index':i,'forces':[[0,0,0]]*4,
                   'rig_pose_smoothed':pose(R,[0,0,1]),
                   'tactile_pose_smoothed':pose(R,[0,0,.8578])} for i in range(2)]
            (path/'camera_meta.json').write_text('{}')
            def write(): (path/'manifest.jsonl').write_text('\n'.join(map(json.dumps,rows)))
            write()
            d=de.export_dataset(tmp,pose_field='rig_pose_smoothed')
            np.testing.assert_allclose(d['pose_provenance']['T_rig_from_tactile']['t'],[0,0,-.1422])
            rows[1]['tactile_pose_smoothed']['t'][2]+=.01;write()
            with self.assertRaisesRegex(ValueError,'transform|geometry'):
                de.export_dataset(tmp,pose_field='rig_pose_smoothed')

if __name__ == '__main__': unittest.main()
