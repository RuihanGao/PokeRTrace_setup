"""Tests for fit_lever_arm_pivot.py -- recovering the rig_center -> contact-face
lever arm from a pivot recording (tip pinned on the tabletop, tube swept
through a range of tilts).

Synthetic throughout: a known lever arm d and a known pivot point p generate
rig_center samples C_i = p + d * Z_i, and the estimators must recover both.
That keeps the maths honest independently of any real recording.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fit_lever_arm_pivot as flap


def make_pivot_samples(d, pivot, n=200, max_tilt_deg=35.0, noise_m=0.0, seed=0):
    """Rig poses with the tip pinned at `pivot`: C = pivot + d * Z, with Z
    swept over a cone of half-angle `max_tilt_deg` about +up."""
    rng = np.random.default_rng(seed)
    up = np.array([0.0, 0.0, 1.0])
    centres, axes = [], []
    for i in range(n):
        tilt = np.radians(max_tilt_deg) * rng.uniform(0.2, 1.0)
        azim = rng.uniform(0, 2 * np.pi)
        z = np.array([np.sin(tilt) * np.cos(azim), np.sin(tilt) * np.sin(azim),
                      np.cos(tilt)])
        c = np.asarray(pivot) + d * z + rng.normal(0, noise_m, 3)
        centres.append(c)
        axes.append(z)
    return np.asarray(centres), np.asarray(axes), up


class TestAxisLeverArmFit(unittest.TestCase):
    """The orientation-aware estimator: C_i = p + d * Z_i, linear in (d, p)."""

    def test_recovers_exact_lever_arm_and_pivot(self):
        d, pivot = 0.1422, np.array([0.1, -0.2, 0.3])
        C, Z, _ = make_pivot_samples(d, pivot)
        got_d, got_p, _info = flap.fit_axis_lever_arm(C, Z)
        self.assertAlmostEqual(got_d, d, places=9)
        np.testing.assert_allclose(got_p, pivot, atol=1e-9)

    def test_recovers_a_shorter_lever_arm_too(self):
        d, pivot = 0.1162, np.array([0.0, 0.0, 0.5])
        C, Z, _ = make_pivot_samples(d, pivot, seed=3)
        got_d, _p, _info = flap.fit_axis_lever_arm(C, Z)
        self.assertAlmostEqual(got_d, d, places=9)

    def test_is_robust_to_realistic_noise(self):
        d, pivot = 0.1422, np.array([0.1, -0.2, 0.3])
        C, Z, _ = make_pivot_samples(d, pivot, noise_m=0.003, seed=7)
        got_d, got_p, _info = flap.fit_axis_lever_arm(C, Z)
        self.assertLess(abs(got_d - d), 0.002)
        self.assertLess(np.linalg.norm(got_p - pivot), 0.002)

    def test_flags_an_ill_conditioned_sweep(self):
        """A sweep with almost no tilt variation cannot separate d from p."""
        d, pivot = 0.1422, np.array([0.0, 0.0, 0.3])
        C, Z, _ = make_pivot_samples(d, pivot, max_tilt_deg=1.0, seed=11)
        _d, _p, info = flap.fit_axis_lever_arm(C, Z)
        self.assertFalse(info['well_conditioned'])

    def test_accepts_a_wide_sweep(self):
        d, pivot = 0.1422, np.array([0.0, 0.0, 0.3])
        C, Z, _ = make_pivot_samples(d, pivot, max_tilt_deg=35.0, seed=12)
        _d, _p, info = flap.fit_axis_lever_arm(C, Z)
        self.assertTrue(info['well_conditioned'])
        self.assertGreater(info['tilt_range_deg'], 15.0)


class TestSphereFit(unittest.TestCase):
    """The orientation-free estimator: a constant bias in rig_center moves the
    sphere centre but leaves its radius alone."""

    def test_recovers_radius_and_centre(self):
        d, pivot = 0.1422, np.array([0.1, -0.2, 0.3])
        C, _Z, _ = make_pivot_samples(d, pivot)
        r, c, _info = flap.fit_sphere(C)
        self.assertAlmostEqual(r, d, places=6)
        np.testing.assert_allclose(c, pivot, atol=1e-6)

    def test_constant_bias_moves_the_centre_not_the_radius(self):
        d, pivot = 0.1422, np.array([0.0, 0.0, 0.3])
        bias = np.array([0.0, 0.0, -0.030])
        C, _Z, _ = make_pivot_samples(d, pivot)
        r, c, _info = flap.fit_sphere(C + bias)
        self.assertAlmostEqual(r, d, places=6)
        np.testing.assert_allclose(c, pivot + bias, atol=1e-6)


class TestInterpretation(unittest.TestCase):
    """The decision the recording is meant to settle."""

    def test_lever_arm_error_shows_up_as_a_short_radius_with_the_pivot_on_the_table(self):
        true_d, pivot = 0.1162, np.array([0.0, 0.0, 0.0])
        C, Z, up = make_pivot_samples(true_d, pivot)
        d, p, _ = flap.fit_axis_lever_arm(C, Z)
        verdict = flap.interpret(d, p @ up, coded_offset=0.1422)
        self.assertEqual(verdict['diagnosis'], 'lever_arm_too_long')

    def test_rig_center_bias_shows_up_as_a_correct_radius_with_a_sunken_pivot(self):
        true_d, pivot = 0.1422, np.array([0.0, 0.0, -0.030])
        C, Z, up = make_pivot_samples(true_d, pivot)
        d, p, _ = flap.fit_axis_lever_arm(C, Z)
        verdict = flap.interpret(d, p @ up, coded_offset=0.1422)
        self.assertEqual(verdict['diagnosis'], 'rig_center_biased')

    def test_all_clear(self):
        true_d, pivot = 0.1422, np.array([0.0, 0.0, 0.0])
        C, Z, up = make_pivot_samples(true_d, pivot)
        d, p, _ = flap.fit_axis_lever_arm(C, Z)
        verdict = flap.interpret(d, p @ up, coded_offset=0.1422)
        self.assertEqual(verdict['diagnosis'], 'consistent')



def make_rim_contact_samples(d, pivot, a, n=250, max_tilt_deg=35.0, noise_m=0.0, seed=0):
    """Pivot samples where the cap touches on its RIM, not on the tube axis.

    The cap's contact face is a flat pad reaching `a` from the axis
    (force_sensor_cap.stl: 6.5mm at an edge midpoint, 10.3mm at a corner), so a
    tilted tube touches the table at the lowest rim point:
        C = Q + a * w_hat + d * Z,   w_hat = normalize(up - (up.Z) Z)
    """
    rng = np.random.default_rng(seed)
    up = np.array([0.0, 0.0, 1.0])
    centres, axes = [], []
    for _ in range(n):
        tilt = np.radians(max_tilt_deg) * rng.uniform(0.15, 1.0)
        azim = rng.uniform(0, 2 * np.pi)
        z = np.array([np.sin(tilt) * np.cos(azim), np.sin(tilt) * np.sin(azim),
                      np.cos(tilt)])
        w = up - (up @ z) * z
        w_hat = w / np.linalg.norm(w)
        centres.append(np.asarray(pivot) + a * w_hat + d * z + rng.normal(0, noise_m, 3))
        axes.append(z)
    return np.asarray(centres), np.asarray(axes), up


class TestRimAwareLeverArmFit(unittest.TestCase):
    """Estimator C: solves for the contact half-width `a` alongside the lever arm."""

    def test_recovers_lever_arm_and_contact_radius(self):
        d, pivot, a = 0.1422, np.array([0.1, -0.2, 0.3]), 0.00925
        C, Z, up = make_rim_contact_samples(d, pivot, a)
        got_d, got_a, got_p, _info = flap.fit_rim_aware_lever_arm(C, Z, up)
        self.assertAlmostEqual(got_d, d, places=7)
        self.assertAlmostEqual(got_a, a, places=7)
        np.testing.assert_allclose(got_p, pivot, atol=1e-7)

    def test_naive_axis_fit_underestimates_on_rim_contact_data(self):
        """This is the bias being corrected: ignoring rim contact pulls the
        lever arm DOWN and pushes the fitted pivot UP above the table."""
        d, pivot, a = 0.1422, np.array([0.0, 0.0, 0.0]), 0.00925
        C, Z, up = make_rim_contact_samples(d, pivot, a)
        naive_d, naive_p, _ = flap.fit_axis_lever_arm(C, Z)
        self.assertLess(naive_d, d - 0.005)
        self.assertGreater(naive_p @ up, 0.001)

        exact_d, _a, exact_p, _ = flap.fit_rim_aware_lever_arm(C, Z, up)
        self.assertAlmostEqual(exact_d, d, places=7)
        self.assertLess(abs(exact_p @ up), 1e-7)

    def test_robust_to_noise(self):
        d, pivot, a = 0.1422, np.array([0.0, 0.0, 0.0]), 0.00925
        C, Z, up = make_rim_contact_samples(d, pivot, a, noise_m=0.003, seed=5)
        got_d, got_a, _p, _info = flap.fit_rim_aware_lever_arm(C, Z, up)
        self.assertLess(abs(got_d - d), 0.003)
        self.assertLess(abs(got_a - a), 0.004)


class TestSegmentedLeverArmFit(unittest.TestCase):
    """Estimator D: one shared lever arm, a separate pivot per time window.

    The real recordings drift: the operator reported minor tip movement, and
    windowed fits show the pivot wandering 10-15mm. A single fixed Q is then the
    wrong model and trades against d. Letting each window own its pivot, while
    every window shares one lever arm, is the right structure.
    """

    def _drifting(self, d, a, n_win=6, per=80, drift_mm=15.0, noise_m=0.0,
                  max_tilt_deg=35.0, seed=0, rim=True):
        rng = np.random.default_rng(seed)
        C, Z = [], []
        up = np.array([0.0, 0.0, 1.0])
        for w in range(n_win):
            pivot = np.array([drift_mm / 1000.0 * w, -drift_mm / 2000.0 * w, 0.0])
            maker = make_rim_contact_samples if rim else make_pivot_samples
            args = (d, pivot, a) if rim else (d, pivot)
            c, z, _ = maker(*args, n=per, max_tilt_deg=max_tilt_deg,
                            noise_m=noise_m, seed=seed * 100 + w)
            C.append(c)
            Z.append(z)
        return np.concatenate(C), np.concatenate(Z), up

    def test_recovers_shared_lever_arm_despite_pivot_drift(self):
        d, a = 0.1422, 0.00925
        C, Z, up = self._drifting(d, a)
        got_d, got_a, _Qs, _info = flap.fit_segmented_lever_arm(
            C, Z, up, window=80)
        self.assertAlmostEqual(got_d, d, places=6)
        self.assertAlmostEqual(got_a, a, places=6)

    def test_fixed_pivot_model_is_biased_by_drift(self):
        """Why the segmented model is needed at all."""
        d, a = 0.1422, 0.00925
        C, Z, up = self._drifting(d, a, drift_mm=15.0)
        naive_d, _a, _Q, _i = flap.fit_rim_aware_lever_arm(C, Z, up)
        seg_d, _a2, _Qs, _i2 = flap.fit_segmented_lever_arm(C, Z, up, window=80)
        self.assertLess(abs(seg_d - d), abs(naive_d - d))

    def test_robust_to_noise(self):
        d, a = 0.1422, 0.00925
        C, Z, up = self._drifting(d, a, noise_m=0.003, seed=4)
        got_d, _a, _Qs, _info = flap.fit_segmented_lever_arm(C, Z, up, window=80)
        self.assertLess(abs(got_d - d), 0.003)

    def test_reports_per_window_pivot_drift(self):
        d, a = 0.1422, 0.00925
        C, Z, up = self._drifting(d, a, drift_mm=15.0)
        _d, _a, Qs, info = flap.fit_segmented_lever_arm(C, Z, up, window=80)
        self.assertEqual(len(Qs), 6)
        self.assertGreater(info['pivot_drift_mm'], 10.0)


class TestPlaneConstrainedFit(unittest.TestCase):
    """Estimator E: per-window pivot CONSTRAINED to the table plane.

    The tip was resting on the tabletop, so every pivot lies in that plane by
    construction. Imposing it removes the lever-arm/pivot-height trade-off that
    a low-tilt sweep cannot otherwise break -- which is exactly what corrupts
    the p1 recording (pivot fitted 8-12mm below a table it was resting on).
    """

    def _plane(self):
        return np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])

    def test_recovers_lever_arm_on_a_low_tilt_sweep_that_defeats_the_free_fit(self):
        d, a = 0.1422, 0.00925
        point, normal = self._plane()
        C, Z, up = [], [], np.array([0.0, 0.0, 1.0])
        for w in range(6):
            pivot = np.array([0.012 * w, -0.006 * w, 0.0])
            c, z, _ = make_rim_contact_samples(d, pivot, a, n=80,
                                               max_tilt_deg=8.0,
                                               noise_m=0.003, seed=w)
            C.append(c)
            Z.append(z)
        C, Z = np.concatenate(C), np.concatenate(Z)

        free_d, _a, _Qs, _i = flap.fit_segmented_lever_arm(C, Z, up, window=80)
        con_d, _a2, Qs, _i2 = flap.fit_segmented_lever_arm(
            C, Z, up, window=80, plane=(point, normal))

        self.assertLess(abs(con_d - d), abs(free_d - d))
        self.assertLess(abs(con_d - d), 0.002)
        np.testing.assert_allclose(Qs @ normal, 0.0, atol=1e-9)

    def test_matches_the_free_fit_when_the_sweep_is_wide(self):
        d, a = 0.1422, 0.00925
        point, normal = self._plane()
        C, Z, up = [], [], np.array([0.0, 0.0, 1.0])
        for w in range(5):
            pivot = np.array([0.010 * w, 0.0, 0.0])
            c, z, _ = make_rim_contact_samples(d, pivot, a, n=80,
                                               max_tilt_deg=40.0, seed=10 + w)
            C.append(c)
            Z.append(z)
        C, Z = np.concatenate(C), np.concatenate(Z)
        con_d, _a, _Qs, _i = flap.fit_segmented_lever_arm(
            C, Z, up, window=80, plane=(point, normal))
        self.assertAlmostEqual(con_d, d, places=6)


if __name__ == '__main__':
    unittest.main()
