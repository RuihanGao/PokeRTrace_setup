"""Assert-based tests for validate_tracks.py (no pytest in this env -- run
directly: `~/.sam2_venv/bin/python scripts/sparse_tracking/test_validate_tracks.py`;
needs scipy, only present in ~/.sam2_venv).

Covers the pure-logic metric helpers. `main`/`load_*` (real .h5 + dataset.json
I/O) are exercised by actually running the tool against the real session
rather than unit-tested, same precedent as `render_overlays.py`."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.append(os.path.dirname(__file__))
import validate_tracks as vt


def test_displacement_from_reference_is_nan_where_either_frame_is_invalid():
    xyz = np.zeros((2, 3, 3))
    xyz[0, 1] = [0.003, 0.004, 0.0]      # 5mm from the reference frame
    xyz[1, 2] = [1.0, 0.0, 0.0]
    valid = np.array([[True, True, False], [False, True, True]])

    disp = vt.displacement_from_reference(xyz, valid, ref_frame=0)

    assert disp.shape == (2, 3)
    assert disp[0, 0] == 0.0
    assert abs(disp[0, 1] - 0.005) < 1e-12
    assert np.isnan(disp[0, 2])            # frame invalid
    assert np.all(np.isnan(disp[1]))       # reference frame invalid for this point


def test_summarize_window_reports_stats_over_finite_entries_only():
    disp = np.array([[0.001, 0.002, np.nan],
                     [np.nan, np.nan, np.nan],
                     [0.003, 0.010, 0.004]])
    stats = vt.summarize_window(disp, frames=range(3))
    assert stats['n'] == 5
    assert abs(stats['max_mm'] - 10.0) < 1e-9
    assert abs(stats['median_mm'] - 3.0) < 1e-9
    # an all-NaN window reports n == 0 rather than crashing on nanmedian.
    empty = vt.summarize_window(disp, frames=[])
    assert empty['n'] == 0 and np.isnan(empty['median_mm'])


def test_summarize_window_reports_p99_separately_from_max():
    """p99 exists precisely so one worst-of-N sample can't decide the
    verdict: the real pre-poke window is 17.6k samples with p99 0.70mm but a
    1.23mm max, and the max is the wrong summary of a noise floor."""
    vals = np.concatenate([np.full(900, 0.0002), np.full(95, 0.0007),
                           np.full(5, 0.0012)])
    stats = vt.summarize_window(vals[None, :], frames=range(1000))
    assert stats['n'] == 1000
    assert abs(stats['max_mm'] - 1.2) < 1e-6
    assert abs(stats['median_mm'] - 0.2) < 1e-6
    # p99 sits in the bulk's upper tail (0.7), not on the 5 worst samples.
    assert abs(stats['p99_mm'] - 0.7) < 0.05
    assert stats['p99_mm'] < stats['max_mm']


def test_load_force_reads_magnitudes_and_nans_missing_rows():
    frames = [{'force_on_object_world_calibrated': None},
              {'force_on_object_world_calibrated': [3.0, 4.0, 0.0]},
              {}]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'dataset.json')
        with open(path, 'w') as f:
            json.dump({'frames': frames}, f)
        force = vt.load_force(path)
    assert force.shape == (3,)
    assert np.isnan(force[0]) and np.isnan(force[2])
    assert abs(force[1] - 5.0) < 1e-12


def test_spearman_is_strongly_negative_for_a_monotonically_decaying_relation():
    dist = np.linspace(0.0, 0.1, 40)
    motion = 1.0 / (1.0 + 50.0 * dist)          # decays with distance
    rho = vt.spearman(dist, motion)
    assert rho < -0.99
    # and ~0 for an unrelated pairing.
    rng = np.random.default_rng(0)
    assert abs(vt.spearman(dist, rng.permutation(motion))) < 0.5
    # degenerate input (constant) is reported as NaN, not a divide warning.
    assert np.isnan(vt.spearman(dist, np.ones_like(dist)))


def test_binned_profile_recovers_a_decaying_profile_and_is_monotone():
    rng = np.random.default_rng(1)
    dist = rng.uniform(0.0, 0.08, 500)
    motion = np.exp(-dist / 0.02)
    centers, means, counts = vt.binned_profile(dist, motion, n_bins=4)
    assert len(centers) == len(means) == len(counts) == 4
    assert counts.sum() == 500
    assert np.all(np.diff(means) < 0)          # strictly decreasing
    assert np.all(np.diff(centers) > 0)


def test_binned_profile_reports_nan_for_an_empty_bin():
    dist = np.array([0.0, 0.0, 1.0])
    motion = np.array([1.0, 1.0, 0.0])
    centers, means, counts = vt.binned_profile(dist, motion, n_bins=4)
    assert counts[0] == 2 and counts[-1] == 1
    assert np.isnan(means[1]) and np.isnan(means[2])
    assert len(centers) == 4


def test_neighbor_roughness_is_zero_for_a_spatially_constant_field():
    rng = np.random.default_rng(2)
    points = rng.uniform(0, 1, (60, 3))
    vectors = np.tile([0.01, -0.02, 0.005], (60, 1))
    rough = vt.neighbor_roughness(points, vectors, k=5)
    assert rough.shape == (60,)
    assert np.nanmax(rough) < 1e-12


def test_neighbor_roughness_is_large_for_a_spatially_random_field():
    rng = np.random.default_rng(3)
    points = rng.uniform(0, 1, (200, 3))
    smooth = np.stack([points[:, 0], np.zeros(200), np.zeros(200)], axis=1) * 0.01
    noisy = rng.normal(0, 0.01, (200, 3))
    assert np.median(vt.neighbor_roughness(points, smooth, k=6)) < \
        np.median(vt.neighbor_roughness(points, noisy, k=6))


def test_smoothness_ratio_separates_a_smooth_field_from_a_shuffled_one():
    """The metric is roughness-relative-to-chance: shuffling which point owns
    which displacement vector destroys spatial structure while preserving the
    displacement *distribution*, so a ratio well below 1 means the field is
    genuinely spatially coherent and not just small in magnitude."""
    rng = np.random.default_rng(4)
    points = rng.uniform(0, 1, (300, 3))
    # a smooth bump field: displacement decays with distance from a source.
    source = np.array([0.5, 0.5, 0.5])
    d = np.linalg.norm(points - source, axis=1)
    smooth = (np.exp(-d / 0.2)[:, None] * np.array([0.0, 0.0, 0.01]))
    ratio_smooth = vt.smoothness_ratio(points, smooth, k=6, n_shuffles=5,
                                        rng=np.random.default_rng(5))
    assert ratio_smooth < 0.3

    noisy = rng.normal(0, 0.01, (300, 3))
    ratio_noisy = vt.smoothness_ratio(points, noisy, k=6, n_shuffles=5,
                                       rng=np.random.default_rng(5))
    assert 0.7 < ratio_noisy < 1.3


def test_load_contact_reads_flags_and_points_in_frame_order():
    frames = [
        {'contact_flag': False, 'contact_point_raw': None, 'contact_point_snapped': None},
        {'contact_flag': True, 'contact_point_raw': [0.1, 0.2, 0.3],
         'contact_point_snapped': [0.11, 0.21, 0.31]},
        {'contact_flag': True, 'contact_point_raw': None,
         'contact_point_snapped': [0.12, 0.22, 0.32]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'dataset.json')
        with open(path, 'w') as f:
            json.dump({'frames': frames}, f)
        flags, points = vt.load_contact(path, key='contact_point_snapped')
    assert flags.tolist() == [False, True, True]
    assert np.isnan(points[0]).all()
    assert np.allclose(points[1], [0.11, 0.21, 0.31])
    assert np.allclose(points[2], [0.12, 0.22, 0.32])


def test_load_contact_missing_point_key_leaves_nan_without_dropping_the_flag():
    frames = [{'contact_flag': True, 'contact_point_raw': None,
                'contact_point_snapped': None}]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'dataset.json')
        with open(path, 'w') as f:
            json.dump({'frames': frames}, f)
        flags, points = vt.load_contact(path, key='contact_point_raw')
    assert flags.tolist() == [True]
    assert np.isnan(points[0]).all()


def test_first_contact_frame_ignores_a_transient_single_frame_blip():
    """The V1 session's contact_flag fires for 2 frames at 72-73, drops, then
    stays on from 91. Criterion 1 ("static before poking") has to be measured
    against the *first* rise, not the sustained one -- but a 1-frame blip from
    force noise should not shrink the window."""
    flags = np.zeros(120, dtype=bool)
    flags[30] = True                 # 1-frame blip -> ignored at min_run=2
    flags[72:74] = True              # real 2-frame touch
    flags[91:] = True
    assert vt.first_contact_frame(flags, min_run=2) == 72
    assert vt.first_contact_frame(flags, min_run=1) == 30
    assert vt.first_contact_frame(np.zeros(10, dtype=bool), min_run=2) is None


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
