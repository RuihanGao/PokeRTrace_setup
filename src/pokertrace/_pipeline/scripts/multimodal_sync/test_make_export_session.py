import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from make_export_session import export_row


class ExportRow(unittest.TestCase):
    def test_tactile_pose_is_deleted_not_nulled(self):
        """Known Issue 13: a present-but-null tactile_pose silently removes the tactile
        point, the tactile trail and the force arrows from the visualisation, because
        playback_session.tactile_pose_for_row branches on `field in row`."""
        out = export_row({'tactile_pose': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                          'rig_pose_joint': 'J', 'rig_pose': 'S'})
        self.assertNotIn('tactile_pose', out)

    def test_absent_tactile_pose_stays_absent(self):
        self.assertNotIn('tactile_pose', export_row({'rig_pose_joint': 'J'}))

    def test_rig_pose_takes_the_joint_solution(self):
        out = export_row({'rig_pose': 'single_tag', 'rig_pose_joint': 'joint'})
        self.assertEqual(out['rig_pose'], 'joint')

    def test_rig_pose_is_none_when_joint_is_missing_for_that_frame(self):
        """A frame the joint solver could not solve must come out as None, not silently
        fall back to the ambiguous single-tag pose."""
        out = export_row({'rig_pose': 'single_tag', 'rig_pose_joint': None})
        self.assertIsNone(out['rig_pose'])

    def test_other_fields_are_preserved_and_input_not_mutated(self):
        row = {'t': 1.5, 'forces': [[1, 2, 3]], 'image_paths': {'a': 'b'},
               'rig_pose_joint': 'J', 'tactile_pose': 'T'}
        out = export_row(row)
        self.assertEqual(out['t'], 1.5)
        self.assertEqual(out['forces'], [[1, 2, 3]])
        self.assertEqual(out['image_paths'], {'a': 'b'})
        self.assertIn('tactile_pose', row)      # caller's dict untouched


if __name__ == '__main__':
    unittest.main()
