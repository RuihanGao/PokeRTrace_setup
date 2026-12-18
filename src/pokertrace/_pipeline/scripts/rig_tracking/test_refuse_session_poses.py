"""Tests for refuse_session_poses.py -- the offline joint multi-camera re-solve
of a recorded session's rig poses.

Written before the implementation (project TDD convention). The first tests are
the contract of the new tool; `TestC10RigPoseDefect` is the regression test for
the defect itself.

As of 2026-10-26 that regression PASSES against the corrected package. The joint
re-solve here was necessary but never sufficient -- the remaining error was a rig
MODEL error (markers glued corner-aligned rather than centred on their pads), not
a pose-fusion error. `test_the_historical_package_is_still_defective` keeps the
old delivery's failure pinned so the two cannot be confused.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SESSION = os.path.join(HERE, 'data', 'c10_poke_session_uiuc_20261011_v2')
PACKAGE = os.path.join(REPO, 'data', 'packages', 'c10_poke_v1')
# The corrected delivery (2026-10-26). `c10_poke_v1` and
# `c10_poke_v2_secured_20261012` remain defective ON DISK and are superseded --
# they are not rebuilt, so the acceptance criterion is asserted against the
# package actually being shipped. Root cause and evidence:
# _plans/2026-10-26_recalibration_and_height_validation.md, Addenda 4-6.
CORRECTED_PACKAGE = os.path.join(REPO, 'data', 'packages', 'c10_poke_v3_corrected')
POSE_FIELD = 'rig_pose_joint'


def _have_session():
    return os.path.isdir(SESSION) and os.path.isfile(os.path.join(SESSION, 'manifest.jsonl'))


@unittest.skipUnless(_have_session(), 'c10 session not present')
class TestRefuseSessionPoses(unittest.TestCase):
    """The re-solve must add a pose field and change nothing else."""

    @classmethod
    def setUpClass(cls):
        import refuse_session_poses as rsp
        cls.rsp = rsp
        cls.original = [json.loads(line) for line in
                        open(os.path.join(SESSION, 'manifest.jsonl'))]

    def test_adds_pose_field_and_leaves_raw_detections_untouched(self):
        rows = self.rsp.refuse_rows(SESSION, world_serial='104122064031',
                                    pose_field=POSE_FIELD)
        self.assertEqual(len(rows), len(self.original))
        for new, old in zip(rows, self.original):
            self.assertEqual(new['index'], old['index'])
            self.assertEqual(new['detections'], old['detections'],
                             'raw corner detections must not be modified')
            self.assertEqual(new['rig_pose'], old['rig_pose'],
                             'the original single-tag pose must be preserved')
            self.assertIn(POSE_FIELD, new)

    def test_solves_at_least_as_many_frames_as_the_single_tag_path(self):
        rows = self.rsp.refuse_rows(SESSION, world_serial='104122064031',
                                    pose_field=POSE_FIELD)
        n_old = sum(1 for r in rows if r['rig_pose'] is not None)
        n_new = sum(1 for r in rows if r[POSE_FIELD] is not None)
        self.assertGreaterEqual(n_new, n_old,
                                'the joint solve must not lose frame coverage')

    def test_joint_pose_axis_is_more_stable_than_single_tag(self):
        """The defect's mechanism: a single tag's 4 coplanar corners cannot
        resolve the planar-pose ambiguity, so the recovered tube axis wobbles.
        The joint solve must be materially tighter about the median."""
        rows = self.rsp.refuse_rows(SESSION, world_serial='104122064031',
                                    pose_field=POSE_FIELD)

        def axis_spread(field):
            axes = [np.asarray(r[field]['R'])[:, 2] for r in rows
                    if r.get(field) is not None]
            axes = np.asarray(axes)
            mean = axes.mean(axis=0)
            mean /= np.linalg.norm(mean)
            ang = np.degrees(np.arccos(np.clip(axes @ mean, -1, 1)))
            return float(np.percentile(ang, 90))

        self.assertLess(axis_spread(POSE_FIELD), 0.5 * axis_spread('rig_pose'))


@unittest.skipUnless(_have_session() and os.path.isdir(PACKAGE),
                     'c10 session/package not present')
class TestC10RigPoseDefect(unittest.TestCase):
    """The defect, stated as the acceptance criterion from the handoff.

    Asserted against the CORRECTED package. The cause was the rig's AprilTag
    markers being glued corner-aligned rather than centred on their pads, which
    widened the modelled tag ring ~9 % and shrank the whole reconstructed world
    5-7 %; the lever arm, entering in true millimetres, then misplaced the tip
    ~10 mm downward. See marker_placement.py.
    """

    def _fraction_above_table(self, package):
        import csv
        from rig_height_audit import table_height_fn

        height, _verts = table_height_fn(package)
        rows = list(csv.DictReader(open(os.path.join(package, 'rig', 'force.csv'))))
        tips = []
        for row in rows:
            flagged = row['contact_flag'] not in ('', '0', '0.0', 'False')
            if not flagged or row['cx'] in ('', 'nan'):
                continue
            tips.append([float(row['cx']), float(row['cy']), float(row['cz'])])
        self.assertGreater(len(tips), 0, 'no solved contact points to check')
        h = height(np.asarray(tips))
        return float(np.mean(h > 0.0)), float(np.median(h))

    @unittest.skipUnless(os.path.isdir(CORRECTED_PACKAGE),
                         'corrected package not built')
    def test_corrected_c10_tip_is_above_the_table(self):
        frac, median = self._fraction_above_table(CORRECTED_PACKAGE)
        self.assertGreaterEqual(
            frac, 0.99,
            f'only {frac * 100:.1f}% of solved contact points are above the '
            f'table (median height {median:.1f} mm)')

    @unittest.skipUnless(os.path.isdir(PACKAGE), 'historical package absent')
    def test_the_historical_package_is_still_defective(self):
        """Pins what was wrong, so the corrected result cannot be confused with
        the shipped one. c10_poke_v1 is deliberately NOT rebuilt."""
        frac, _median = self._fraction_above_table(PACKAGE)
        self.assertLess(frac, 0.99)


if __name__ == '__main__':
    unittest.main()
