"""Tests for intrinsics_lever_arm_probe.

These pin down what an intrinsics error can and cannot do to the rig-pose chain,
so the probe's reading on real data is interpreted correctly rather than
confirming whatever was hoped for.

The first draft of these tests asserted that a focal length k times too small
would make the fitted lever arm k times too small. That is FALSE, and the tests
below record why: a focal error is not a scene scaling. Interpreting the same
pixel u with focal f' = k*f gives lateral X' = (u - cx) * Z'/f' = X while the
range goes to Z' = k*Z -- an anisotropic stretch along each camera's optical
axis, not a similarity. The rig's lever arm, meanwhile, is recovered from the
trajectory of a rigid model whose size is pinned by the tag geometry, so it
barely moves. That distinction is the whole interpretive content of the probe.
"""
import unittest

import numpy as np

from intrinsics_lever_arm_probe import (
    fit_lever_arm_from_corners,
    project_rig,
    synthetic_pivot_sweep,
)

TAG_SIZE = 0.018
TRUE_LEVER_M = 0.14486  # the calipered rig_center -> contact distance


def _K(f, cx=320.0, cy=240.0):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=float)


def _sweep(pivot, tilt_deg=28.0, n=80, seed=0):
    return synthetic_pivot_sweep(np.asarray(pivot, float), TRUE_LEVER_M,
                                 tilt_deg=tilt_deg, n=n, seed=seed)


class TestSyntheticSweep(unittest.TestCase):
    def test_sweep_places_centres_one_lever_arm_from_the_pivot(self):
        """The generator itself must honour rig_center = pivot + L * axis."""
        pivot = np.array([0.05, -0.02, 0.60])
        for R, t in _sweep(pivot):
            np.testing.assert_allclose(t, pivot + TRUE_LEVER_M * R[:, 2], atol=1e-12)

    def test_sweep_spans_a_cone_wide_enough_to_condition_the_fit(self):
        axes = np.array([R[:, 2] for R, _ in _sweep([0.0, 0.0, 0.6])])
        mean = axes.mean(axis=0)
        mean /= np.linalg.norm(mean)
        tilts = np.degrees(np.arccos(np.clip(axes @ mean, -1, 1)))
        spread = np.percentile(tilts, 95) - np.percentile(tilts, 5)
        self.assertGreaterEqual(spread, 12.0)  # fit_lever_arm_pivot.MIN_TILT_RANGE_DEG


class TestMatchedIntrinsics(unittest.TestCase):
    def test_matched_intrinsics_recover_the_true_lever_arm(self):
        """Project at focal f, solve at focal f -> the true lever arm, to microns."""
        f = 608.0
        poses = _sweep([0.03, 0.01, 0.62])
        frames = [project_rig(R, t, TAG_SIZE, _K(f)) for R, t in poses]
        d, _p, info = fit_lever_arm_from_corners(frames, TAG_SIZE, _K(f))
        self.assertAlmostEqual(d, TRUE_LEVER_M, places=5)
        self.assertTrue(info['well_conditioned'])

    def test_matched_intrinsics_recover_the_true_pivot(self):
        f = 608.0
        pivot = np.array([0.03, 0.01, 0.62])
        frames = [project_rig(R, t, TAG_SIZE, _K(f)) for R, t in _sweep(pivot)]
        _d, p, _info = fit_lever_arm_from_corners(frames, TAG_SIZE, _K(f))
        np.testing.assert_allclose(p, pivot, atol=2e-5)


class TestWhatAFocalErrorDoes(unittest.TestCase):
    """The repo's stored intrinsics sit 1.8-4.1 % below the D415 factory values.
    These tests establish what that can and cannot account for."""

    F_FACTORY = 607.853
    F_STORED = 588.969  # 104122064031, the world-frame camera: -3.11 %

    def _solve(self, pivot):
        poses = _sweep(pivot)
        frames = [project_rig(R, t, TAG_SIZE, _K(self.F_FACTORY)) for R, t in poses]
        return fit_lever_arm_from_corners(frames, TAG_SIZE, _K(self.F_STORED))

    def test_it_pulls_the_solved_range_toward_the_camera_by_about_the_focal_ratio(self):
        """THIS is the mechanism by which bad intrinsics bias absolute height:
        everything is reconstructed too close to the camera."""
        pivot = np.array([0.0, 0.0, 0.62])
        _d, p, _info = self._solve(pivot)
        observed = p[2] / pivot[2]
        expected = self.F_STORED / self.F_FACTORY
        self.assertLess(observed, 1.0)
        self.assertAlmostEqual(observed, expected, delta=0.01)

    def test_it_leaves_the_lever_arm_essentially_alone(self):
        """THIS is why the intrinsics error cannot be the lever-arm contradiction.

        The handoff's gap is 144.86 mm vs ~131 mm -- about 10 %. A 3.11 % focal
        error moves the fitted lever arm by well under 1.5 %, because the lever
        arm is recovered from a rigid model whose scale is set by the tag
        geometry, not by the focal length.
        """
        d, _p, _info = self._solve(np.array([0.03, 0.01, 0.62]))
        self.assertLess(abs(d - TRUE_LEVER_M) / TRUE_LEVER_M, 0.015)

    def test_the_range_effect_is_far_larger_than_the_lever_arm_effect(self):
        """Stated as a comparison so the asymmetry itself is regression-tested."""
        pivot = np.array([0.0, 0.0, 0.62])
        d, p, _info = self._solve(pivot)
        range_effect = abs(p[2] / pivot[2] - 1.0)
        lever_effect = abs(d / TRUE_LEVER_M - 1.0)
        self.assertGreater(range_effect, 3 * lever_effect)


class TestImageSpaceErrorsCannotExplainTheContradiction(unittest.TestCase):
    """Narrows down where the handoff's ~14 mm gap can possibly live.

    The lever arm turns out to be robust to every image-space error channel
    tried here, which is a substantive negative result: it means the gap is NOT
    in the camera model, and must instead be in the rig model (where rig_center
    sits relative to the tags), in the contact model (where the cap actually
    touches the table), or in the caliper chain itself.
    """

    def test_a_smooth_corner_warp_barely_moves_the_lever_arm(self):
        """A radial warp of ~3 px at the frame corner -- comparable to the stored
        distortion model's displacement on a stream the SDK reports as already
        undistorted -- moves the fitted lever arm by well under 1 mm.

        It is smooth, so across a single ~20 px tag it is nearly affine, and the
        rigid-model fit absorbs it.
        """
        f = 608.0
        poses = _sweep([0.03, 0.01, 0.62])
        clean = [project_rig(R, t, TAG_SIZE, _K(f)) for R, t in poses]
        centre = np.array([320.0, 240.0])
        warped = []
        for tags in clean:
            w = {}
            for tag_id, pts in tags.items():
                r = np.linalg.norm(pts - centre, axis=1, keepdims=True) / 320.0
                w[tag_id] = pts + (pts - centre) * (0.01 * r ** 2)
            warped.append(w)
        d_clean, _, _ = fit_lever_arm_from_corners(clean, TAG_SIZE, _K(f))
        d_warp, _, _ = fit_lever_arm_from_corners(warped, TAG_SIZE, _K(f))
        self.assertAlmostEqual(d_clean, TRUE_LEVER_M, places=5)
        self.assertLess(abs(d_warp - TRUE_LEVER_M), 0.001)

    def test_an_axial_seating_error_moves_the_lever_arm_one_for_one(self):
        """What DOES move it: rig_center being in the wrong place along the tube.

        The rig model puts rig_center in the tag-centre plane by construction
        (t_rig_tag is purely radial). If the printed tags are seated delta
        further along the axis than CAD assumes, every solved rig_center shifts
        by delta and the fitted lever arm absorbs it one-for-one -- while the
        caliper chain, measured from the markers' top lines, does not. That is
        the exact signature of the handoff's contradiction, and it is the one
        link never checked against the physical part (handoff section 6.3).
        """
        f = 608.0
        delta = 0.013
        poses = _sweep([0.03, 0.01, 0.62])
        # Shift each rig_center delta along its own axis, as a seating error would.
        shifted = [(R, t + delta * R[:, 2]) for R, t in poses]
        frames = [project_rig(R, t, TAG_SIZE, _K(f)) for R, t in shifted]
        d, _p, _info = fit_lever_arm_from_corners(frames, TAG_SIZE, _K(f))
        self.assertAlmostEqual(d, TRUE_LEVER_M + delta, places=4)


if __name__ == '__main__':
    unittest.main()
