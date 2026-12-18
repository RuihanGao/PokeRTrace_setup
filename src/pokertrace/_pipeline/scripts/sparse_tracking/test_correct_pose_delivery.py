import copy
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import correct_pose_delivery as cp

class CorrectDelivery(unittest.TestCase):
    def fixture(self):
        R = [[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]
        row = {'index': 17, 't': 111.234, 'rig_pose_smoothed': {'R': R, 't': [1,2,3]},
               'tactile_pose_smoothed': {'R': R, 't': [.8578,2,3]},
               'forces': [[.1,.2,1.3]]*4}
        frame = {'t': row['t'], 'contact_flag': False, 'rgb_paths': {'a':'keep.png'},
                 'force_xyz_sensor': [.4,.8,5.2],
                 'force_xyz_sensor_calibrated': [0.,0.,4.],
                 'force_on_object_sensor': [-.4,-.8,-5.2],
                 'force_on_object_sensor_calibrated': [0.,0.,-4.],
                 'contact_point_snapped': [9,9,9]}
        dataset = {'baseline_force_offset': [[.1,.2,.3]]*4, 'baseline_mean': .02,
                   'baseline_std': .03, 'metadata': {'keep': 'verbatim'}, 'frames':[frame]}
        return dataset, [row]

    def test_repair_preserves_measurements_flags_and_input(self):
        d, rows = self.fixture(); before = copy.deepcopy((d, rows))
        got = cp.reproject_dataset(d, rows, 'rig_pose_smoothed', .1422)
        self.assertEqual((d,rows), before)
        f = got['frames'][0]
        self.assertFalse(f['contact_flag']) # not reclassified from forces
        self.assertIsNone(f['contact_point_raw'])
        self.assertIsNone(f['contact_point_snapped'])
        self.assertEqual(f['t'], rows[0]['t'])
        self.assertEqual(f['rgb_paths'], d['frames'][0]['rgb_paths'])
        np.testing.assert_allclose(f['force_on_object_world_calibrated'], [-4,0,0])
        for key in ('baseline_force_offset','baseline_mean','baseline_std','metadata'):
            self.assertEqual(got[key],d[key])
        for key in ('force_xyz_sensor','force_xyz_sensor_calibrated',
                    'force_on_object_sensor','force_on_object_sensor_calibrated'):
            self.assertEqual(f[key],d['frames'][0][key])

    def test_flagged_contact_uses_selected_tactile(self):
        d,rows=self.fixture();d['frames'][0]['contact_flag']=True
        f=cp.reproject_dataset(d,rows,'rig_pose_smoothed',.1422)['frames'][0]
        self.assertEqual(f['contact_point_raw'],rows[0]['tactile_pose_smoothed']['t'])

    def test_null_pose_preserves_contact_flag_and_sensor_force(self):
        d,rows=self.fixture();d['frames'][0]['contact_flag']=True
        rows[0]['rig_pose_smoothed']=rows[0]['tactile_pose_smoothed']=None
        f=cp.reproject_dataset(d,rows,'rig_pose_smoothed',.1422)['frames'][0]
        self.assertTrue(f['contact_flag']);self.assertIsNone(f['contact_point_raw'])
        self.assertIsNone(f['force_on_object_world_calibrated'])
        self.assertEqual(f['force_xyz_sensor_calibrated'],[0.,0.,4.])

    def test_reject_misaligned_timestamps_and_sensor_readings(self):
        d,rows=self.fixture();rows[0]['t']+=1
        with self.assertRaisesRegex(ValueError,'timestamp'):
            cp.reproject_dataset(d,rows,'rig_pose_smoothed',.1422)
        d,rows=self.fixture();rows[0]['forces'][0][0]+=1
        with self.assertRaisesRegex(ValueError,'sensor'):
            cp.reproject_dataset(d,rows,'rig_pose_smoothed',.1422)

if __name__ == '__main__': unittest.main()
