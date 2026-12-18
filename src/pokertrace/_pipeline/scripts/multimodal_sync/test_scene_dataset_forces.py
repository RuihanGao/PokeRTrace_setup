"""The review HTML must carry the exported calibrated force, not raw reaction data."""
import copy
import unittest
import numpy as np
import scene_export_threejs as se

class DatasetTimeline(unittest.TestCase):
    def setUp(self):
        self.pose={'R':np.eye(3).tolist(),'t':[1.,2.,3.]}
        self.row={'index':7,'t':12.3,'rig_pose_smoothed':self.pose,
                  'tactile_pose_smoothed':self.pose,'forces':[[9.,9.,9.]]*4}
        self.frame={'index':7,'t':12.3,'T_world_rig':copy.deepcopy(self.pose),
                    'T_world_tactile':copy.deepcopy(self.pose),
                    'force_on_object_world_calibrated':[-1.,-2.,-3.], 'contact_flag':True}
    def timeline(self):
        return se.build_timeline([self.row],(np.eye(3),np.zeros(3)),force_scale=.05,
                R_viz=np.eye(3),pose_field='rig_pose_smoothed',dataset={'frames':[self.frame]})
    def test_uses_exported_calibrated_force_and_retains_contact_flag(self):
        before=copy.deepcopy((self.row,self.frame));entry=self.timeline()[0]
        np.testing.assert_allclose(entry['force_vector'],[-.05,-.15,.1])
        self.assertTrue(entry['contact_flag']);self.assertEqual(before,(self.row,self.frame))
    def test_rejects_timestamp_or_index_mismatch(self):
        self.frame['t']+=1
        with self.assertRaisesRegex(ValueError,'timestamp|alignment'):self.timeline()
        self.frame['t']=12.3;self.frame['index']=8
        with self.assertRaisesRegex(ValueError,'index|alignment'):self.timeline()
    def test_rejects_stale_dataset_geometry(self):
        self.frame['T_world_tactile']['t'][0]=8
        with self.assertRaisesRegex(ValueError,'pose|geometry'):self.timeline()
    def test_null_pose_has_no_force_arrow(self):
        self.row['rig_pose_smoothed']=self.row['tactile_pose_smoothed']=None
        self.frame['T_world_rig']=self.frame['T_world_tactile']=None
        self.frame['force_on_object_world_calibrated']=None
        entry=self.timeline()[0]
        self.assertFalse(entry['valid']);self.assertIsNone(entry['force_vector'])
        self.assertTrue(entry['contact_flag'])
    def test_rejects_different_row_counts(self):
        with self.assertRaisesRegex(ValueError,'count|length'):
            se.build_timeline([self.row],(np.eye(3),np.zeros(3)),dataset={'frames':[]})

if __name__=='__main__':unittest.main()
