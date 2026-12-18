"""Guard corrected contact exports against reuse of the recorded tactile pose."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multimodal_sync'))
from playback_session import tactile_pose_for_row
from contact_review import attach_joint_tactile_pose


class TestJointTactilePose(unittest.TestCase):
    def row(self):
        return {'rig_pose_joint': {'R': [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
                                   't': [0.2, 0.3, 0.4]},
                'tactile_pose': {'R': np.eye(3).tolist(), 't': [9, 8, 7]}}

    def test_recomputes_from_joint_pose_and_preserves_recorded_pose(self):
        row = self.row()
        original = copy.deepcopy(row)
        result = attach_joint_tactile_pose(row, 0.14486)
        np.testing.assert_allclose(result['tactile_pose_joint']['t'], [0.05514, 0.3, 0.4])
        self.assertEqual(result['tactile_pose_joint']['R'], row['rig_pose_joint']['R'])
        self.assertEqual(row, original)
        self.assertEqual(result['tactile_pose'], row['tactile_pose'])

    def test_exporter_pose_selection_uses_new_point_and_force_rotation(self):
        row = attach_joint_tactile_pose(self.row(), 0.14486)
        rotation, point = tactile_pose_for_row(
            row, (np.eye(3), np.array([0, 0, -.14486])),
            pose_field='rig_pose_joint', tactile_field='tactile_pose_joint')
        np.testing.assert_allclose(point, [0.05514, 0.3, 0.4])
        # Known sensor-frame axial force must rotate into world X, not stale Z.
        np.testing.assert_allclose(rotation @ [0, 0, 2], [2, 0, 0])

    def test_missing_joint_pose_cannot_fall_back_to_recorded_tactile_pose(self):
        row = self.row()
        row['rig_pose_joint'] = None
        result = attach_joint_tactile_pose(row, 0.14486)
        self.assertIsNone(tactile_pose_for_row(
            result, (np.eye(3), np.array([0, 0, -.14486])),
            pose_field='rig_pose_joint', tactile_field='tactile_pose_joint'))

    def test_missing_joint_field_is_not_silently_treated_as_an_unsolved_frame(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            attach_joint_tactile_pose({'tactile_pose': {'R': np.eye(3).tolist(), 't': [9,8,7]}}, .14486)


if __name__ == '__main__':
    unittest.main()
