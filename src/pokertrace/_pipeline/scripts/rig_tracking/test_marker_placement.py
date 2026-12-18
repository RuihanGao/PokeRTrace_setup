"""Tests for the printed-marker placement on the tag mount's pads.

Operator account (2026-10-26): the AprilTags are printed on paper (negligible
thickness) as 18 mm black squares centred on 30 mm sheets. Each sheet was glued
to a ~25.2 mm 3D-printed pad by aligning their UPPER-LEFT CORNERS, not their
centres. So each tag centre sits 15 mm from that corner in both in-plane
directions, while the pad centre sits at 12.6 mm -- an in-plane displacement of
2.4 mm down-slope and 2.4 mm tangentially.

This matters because `cad_geometry.py` reports the PAD centre, and
`rig_geometry.tag_pose_in_rig_frame` placed the tag there. The displacement is
in-plane, so it moves the tag centre outward and *downward* along the 45 deg pad
while leaving the tag's normal untouched -- which is why a pure radius change
could never represent it.
"""
import unittest

import numpy as np

import rig_geometry as rg
from marker_placement import (PAD_SIDE_M, SHEET_SIDE_M, pad_top_edge_from_cad,
                              tag_centre_from_marker_placement)

CAD_PAD_RADIUS_M = 0.019350
CAD_PAD_AXIAL_M = 0.008161
TILT_DEG = 45.0


class TestPadTopEdge(unittest.TestCase):
    def test_top_edge_sits_at_the_mount_top_face(self):
        """CAD cross-check: the 25 mm pad's upper edge coincides with the mount's
        top face at z = 17.0 mm, which is what makes the upper-left corner a
        usable alignment datum in the first place."""
        r, z = pad_top_edge_from_cad(CAD_PAD_RADIUS_M, CAD_PAD_AXIAL_M, TILT_DEG,
                                     pad_side_m=0.025)
        self.assertAlmostEqual(z, 0.017, places=5)
        self.assertAlmostEqual(r, 0.010511, places=5)


class TestTagCentre(unittest.TestCase):
    def setUp(self):
        self.r_inplane, self.v, self.z = tag_centre_from_marker_placement(
            CAD_PAD_RADIUS_M, CAD_PAD_AXIAL_M, TILT_DEG)

    def test_effective_radius_matches_both_measurements(self):
        """Board calibration said 21.21 mm; the operator's caliper of the tag
        centre-to-centre spacing (36.7 mm) implies 21.19 mm. Predicted here from
        the marker placement with NO free parameter."""
        r_eff = float(np.hypot(self.r_inplane, self.v))
        self.assertAlmostEqual(r_eff, 0.021183, places=5)
        self.assertLess(abs(r_eff - 0.02121), 0.0001)   # vs board calibration
        self.assertLess(abs(r_eff - 0.021189), 0.0001)  # vs operator caliper

    def test_tag_centre_is_lower_than_the_pad_centre_not_higher(self):
        """The displacement runs DOWN the slope, toward the cap. An earlier
        (wrong) model had the tag standing off the pad normal, which would have
        raised it. The sign is what decides the lever arm."""
        self.assertLess(self.z, CAD_PAD_AXIAL_M)
        self.assertAlmostEqual(self.z, 0.006464, places=5)

    def test_predicted_lever_matches_the_end_to_end_measurement(self):
        """Ring-gap chain: tag centre -> lower ring (= its axial height) + 120 mm
        ring gap + 11 mm cap ring to broad face + 4.7 mm to contact. The c10
        contact-onset test measured 142.2 mm independently."""
        lever_mm = self.z * 1000 + 120.0 + 11.0 + 4.7
        self.assertAlmostEqual(lever_mm, 142.164, places=2)
        self.assertLess(abs(lever_mm - 142.2), 0.1)

    def test_centre_to_centre_matches_the_caliper(self):
        r_eff = float(np.hypot(self.r_inplane, self.v))
        self.assertAlmostEqual(r_eff * np.sqrt(3) * 1000, 36.7, delta=0.1)

    def test_cad_pad_size_shifts_the_answer_only_marginally(self):
        """The pad is 25.2 mm measured, 25.000 mm in CAD. Using the CAD value
        instead moves the tag centre by under 0.1 mm, so the conclusion does not
        hinge on which is used."""
        r2, v2, z2 = tag_centre_from_marker_placement(
            CAD_PAD_RADIUS_M, CAD_PAD_AXIAL_M, TILT_DEG, pad_side_m=0.025)
        self.assertLess(abs(z2 - self.z), 0.0001)
        self.assertLess(abs(np.hypot(r2, v2) - np.hypot(self.r_inplane, self.v)), 0.0001)


class TestTangentialOffsetInRigGeometry(unittest.TestCase):
    def test_zero_offset_reproduces_the_pre_2026_11_02_behaviour(self):
        """The offset is now the DEFAULT (0.0024 m, adopted 2026-11-02), so this
        pins that passing 0.0 explicitly still gives the historical purely-radial
        placement -- which is what pinned historical sessions rely on."""
        for i in range(3):
            R, t = rg.tag_pose_in_rig_frame(i, 3, radius_m=0.02, tilt_deg=45.0,
                                            tangential_offset_m=0.0)
            # purely radial: no axial component, and |t| is exactly the radius
            self.assertAlmostEqual(float(t[2]), 0.0, places=15)
            self.assertAlmostEqual(float(np.linalg.norm(t)), 0.02, places=15)
            # and the centre lies along the tag normal's own azimuth
            self.assertAlmostEqual(
                float(np.degrees(np.arctan2(t[1], t[0])) % 360.0),
                float(np.degrees(np.arctan2(R[1, 2], R[0, 2])) % 360.0), places=9)

    def test_the_shipped_default_is_the_corrected_marker_placement(self):
        """Guards the 2026-11-02 adoption: a caller that passes nothing must get
        the corrected geometry, since the live recorders rely on the defaults."""
        self.assertAlmostEqual(rg.DEFAULT_RADIUS_M, 0.020848, places=9)
        self.assertAlmostEqual(rg.DEFAULT_TANGENTIAL_OFFSET_M, 0.0024, places=9)
        _R, t = rg.tag_pose_in_rig_frame(0, 3)
        self.assertAlmostEqual(float(np.linalg.norm(t[:2])),
                               float(np.hypot(0.020848, 0.0024)), places=9)

    def test_offset_moves_the_centre_without_rotating_the_tag(self):
        """An in-plane translation cannot change the tag's normal. This is the
        property that makes the offset unrepresentable as a radius change."""
        R0, t0 = rg.tag_pose_in_rig_frame(0, 3, radius_m=0.021118, tilt_deg=45.0,
                                          tangential_offset_m=0.0)
        R1, t1 = rg.tag_pose_in_rig_frame(0, 3, radius_m=0.021118, tilt_deg=45.0,
                                          tangential_offset_m=0.0024)
        np.testing.assert_allclose(R0, R1, atol=1e-15)
        self.assertGreater(np.linalg.norm(t1 - t0), 0.002)

    def test_offset_is_perpendicular_to_the_radial_direction(self):
        R, t0 = rg.tag_pose_in_rig_frame(1, 3, radius_m=0.021118, tilt_deg=45.0,
                                         tangential_offset_m=0.0)
        _R, t1 = rg.tag_pose_in_rig_frame(1, 3, radius_m=0.021118, tilt_deg=45.0,
                                          tangential_offset_m=0.0024)
        delta = t1 - t0
        self.assertAlmostEqual(float(delta @ t0) / np.linalg.norm(t0), 0.0, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(delta)), 0.0024, places=9)

    def test_offset_raises_the_distance_from_the_axis_by_pythagoras(self):
        _R, t = rg.tag_pose_in_rig_frame(0, 3, radius_m=0.021118, tilt_deg=45.0,
                                         tangential_offset_m=0.0024)
        self.assertAlmostEqual(float(np.linalg.norm(t[:2])),
                               float(np.hypot(0.021118, 0.0024)), places=9)

    def test_the_offset_shifts_position_azimuth_but_not_normal_azimuth(self):
        """This asymmetry is the whole reason a radius cannot stand in for the
        offset. Note the normals' AZIMUTHS stay 120 deg apart -- the 3D angle
        between two 45 deg-tilted normals is arccos(cos^2(45)cos(120) +
        sin^2(45)) = 75.52 deg, not 120 deg."""
        def azim(v):
            return np.degrees(np.arctan2(v[1], v[0])) % 360.0

        for i in range(3):
            R, t_off = rg.tag_pose_in_rig_frame(i, 3, radius_m=0.021047, tilt_deg=45.0,
                                                tangential_offset_m=0.0024)
            _R0, t_pure = rg.tag_pose_in_rig_frame(i, 3, radius_m=0.021047, tilt_deg=45.0,
                                                   tangential_offset_m=0.0)
            shift = (azim(t_off) - azim(t_pure) + 180) % 360 - 180
            self.assertAlmostEqual(abs(shift), np.degrees(np.arctan2(0.0024, 0.021047)),
                                   places=6)
            # the normal's azimuth is untouched by an in-plane translation
            self.assertAlmostEqual(azim(R[:, 2]), azim(t_pure), places=9)

    def test_normal_azimuths_stay_120_apart(self):
        normals = [rg.tag_pose_in_rig_frame(i, 3, radius_m=0.021047, tilt_deg=45.0,
                                            tangential_offset_m=0.0024)[0][:, 2]
                   for i in range(3)]
        az = [np.degrees(np.arctan2(n[1], n[0])) % 360.0 for n in normals]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            gap = (az[a] - az[b]) % 360.0
            self.assertAlmostEqual(min(gap, 360 - gap), 120.0, places=9)

    def test_build_tag_to_rig_transforms_threads_the_offset_through(self):
        a = rg.build_tag_to_rig_transforms(radius_m=0.021118, tilt_deg=45.0,
                                           tangential_offset_m=0.0)
        b = rg.build_tag_to_rig_transforms(radius_m=0.021118, tilt_deg=45.0,
                                           tangential_offset_m=0.0024)
        self.assertEqual(set(a), set(b))
        moved = [np.linalg.norm(a[k][1] - b[k][1]) for k in a]
        for m in moved:
            self.assertGreater(m, 0.002)


if __name__ == '__main__':
    unittest.main()
