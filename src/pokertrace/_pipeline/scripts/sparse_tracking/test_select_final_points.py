"""Assert-based tests for select_final_points.py (no pytest in this env -- run
directly: `~/.sam2_venv/bin/python scripts/sparse_tracking/test_select_final_points.py`;
needs scipy, only present in ~/.sam2_venv).

Covers the pure scoring/selection logic. `main`'s real `.h5` I/O is exercised
by running the tool against the real session, same precedent as
`score_motion.py` / `validate_tracks.py`."""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
import select_final_points as sfp


# --- rank within source ----------------------------------------------------

def test_rank_within_source_ranks_each_source_group_separately():
    values = np.array([10.0, 20.0, 30.0, 1.0, 2.0])
    source = np.array(['3d', '3d', '3d', 'image', 'image'])
    r = sfp.rank_within_source(values, source)
    # 3 points in the '3d' group -> (1,2,3 - 0.5)/3
    assert np.allclose(r[:3], [1 / 6, 0.5, 5 / 6])
    # 2 points in the 'image' group -> (1,2 - 0.5)/2, on their own scale
    assert np.allclose(r[3:], [0.25, 0.75])


def test_rank_within_source_is_invariant_to_the_fallbacks_constant_underreporting():
    """The whole reason Step 9 ranks *within* source. Step 8 measured the
    image-space fallback at median 0.57x the 3D score (and, separately, its
    pre-contact noise floor at ~0.50x -- the same bias applies to signal and
    noise alike). Rescaling one group must not move anything."""
    values = np.array([10.0, 20.0, 30.0, 4.0, 8.0, 12.0])
    source = np.array(['3d'] * 3 + ['image'] * 3)
    before = sfp.rank_within_source(values, source)
    damped = values.copy()
    damped[3:] *= 0.57
    assert np.allclose(sfp.rank_within_source(damped, source), before)
    # and a *global* rank would not survive it: the image group would move.
    global_rank = sfp.rank_within_source(values, np.array(['all'] * 6))
    global_damped = sfp.rank_within_source(damped, np.array(['all'] * 6))
    assert not np.allclose(global_rank, global_damped)


def test_rank_within_source_can_invert_so_that_smaller_is_better():
    values = np.array([0.001, 0.002, 0.003])
    source = np.array(['3d'] * 3)
    r = sfp.rank_within_source(values, source, higher_is_better=False)
    assert r[0] > r[1] > r[2]
    assert np.allclose(r, sfp.rank_within_source(values, source)[::-1])


def test_rank_within_source_leaves_unscored_points_as_nan():
    values = np.array([10.0, np.nan, 30.0])
    source = np.array(['3d', 'none', '3d'])
    r = sfp.rank_within_source(values, source)
    assert np.isnan(r[1])
    assert np.isfinite(r[0]) and np.isfinite(r[2])


def test_rank_within_source_gives_a_lone_point_a_neutral_score():
    """A group of one carries no ranking information, so it must not be handed
    the best (or worst) possible rank by construction."""
    r = sfp.rank_within_source(np.array([5.0]), np.array(['image']))
    assert abs(r[0] - 0.5) < 1e-12


# --- eligibility gates -----------------------------------------------------

def test_eligible_points_drops_unscored_and_short_tracks():
    source = np.array(['3d', 'none', '3d'])
    n_valid = np.array([200, 200, 10])
    score = np.array([0.01, np.nan, 0.01])
    ok = sfp.eligible_points(source, n_valid, score, min_valid_frames=50,
                             noise_floor_m=0.0007, fallback_ratio=0.57)
    assert ok.tolist() == [True, False, False]


def test_eligible_points_scales_the_noise_floor_for_the_fallback_source():
    """An `image`-sourced point at 0.5mm is *not* the same evidence as a
    `3d`-sourced point at 0.5mm -- the fallback under-reports by ~0.57x, so
    holding both to one absolute millimetre floor would silently cull real
    motion from the single-camera points."""
    source = np.array(['3d', 'image'])
    n_valid = np.array([200, 200])
    score = np.array([0.0005, 0.0005])          # both 0.5mm
    ok = sfp.eligible_points(source, n_valid, score, min_valid_frames=50,
                             noise_floor_m=0.0007, fallback_ratio=0.57)
    assert ok.tolist() == [False, True]         # 3d floor 0.70mm, image floor 0.40mm


# --- multi-view support ----------------------------------------------------

def test_multiview_support_ignores_an_excluded_camera_entirely():
    """`145522066514` tracks a static table region, so a point 'supported'
    only by it has no multi-view support at all -- not 1/3 of a vote."""
    visibility = np.zeros((1, 4, 3), dtype=bool)
    visibility[0, :, 2] = True                  # only the excluded camera
    s = sfp.multiview_support(visibility, ['a', 'b', 'bad'],
                              {'a': 1.0, 'b': 1.0, 'bad': 0.2}, excluded=['bad'])
    assert s[0] == 0.0


def test_multiview_support_is_half_for_a_point_seen_by_one_of_two_good_cameras():
    visibility = np.zeros((1, 4, 2), dtype=bool)
    visibility[0, :, 0] = True
    s = sfp.multiview_support(visibility, ['a', 'b'], {'a': 1.0, 'b': 1.0},
                              excluded=[])
    assert abs(s[0] - 0.5) < 1e-12
    visibility[0, :, 1] = True
    assert abs(sfp.multiview_support(visibility, ['a', 'b'],
                                     {'a': 1.0, 'b': 1.0}, excluded=[])[0] - 1.0) < 1e-12


def test_multiview_support_weights_by_camera_reliability():
    visibility = np.zeros((1, 4, 2), dtype=bool)
    visibility[0, :, 1] = True                  # only the unreliable camera
    s = sfp.multiview_support(visibility, ['good', 'meh'],
                              {'good': 1.0, 'meh': 0.2}, excluded=[])
    assert abs(s[0] - 0.2 / 1.2) < 1e-12


def test_multiview_support_counts_partial_frame_coverage():
    visibility = np.zeros((1, 4, 2), dtype=bool)
    visibility[0, :, 0] = True
    visibility[0, :2, 1] = True                 # second camera only half the time
    s = sfp.multiview_support(visibility, ['a', 'b'], {'a': 1.0, 'b': 1.0},
                              excluded=[])
    assert abs(s[0] - 0.75) < 1e-12


# --- coverage --------------------------------------------------------------

def test_coverage_gain_is_one_for_the_first_pick_and_saturates_beyond_the_radius():
    xyz = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.5, 0, 0]])
    first = sfp.coverage_gain(xyz, selected_idx=[], radius=0.02)
    assert np.allclose(first, 1.0)
    gain = sfp.coverage_gain(xyz, selected_idx=[0], radius=0.02)
    assert gain[0] == 0.0                       # already selected
    assert abs(gain[1] - 0.5) < 1e-12           # 10mm away, radius 20mm
    assert gain[2] == 1.0                       # far beyond the radius -> saturated


def test_coverage_gap_measures_the_worst_unsampled_region():
    """`gapMax` is the metric that actually set the default coverage weight:
    nearest-neighbour spacing says how tight the chosen points are, but only
    the distance from every *candidate* to the nearest chosen point says
    whether a whole region of the plush went unsampled."""
    xyz = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.05, 0, 0]])
    gap = sfp.coverage_gap(xyz, pool_idx=[0, 1, 2], selected_idx=[0])
    assert np.allclose(gap, [0.0, 0.01, 0.05])
    assert abs(gap.max() - 0.05) < 1e-12


def test_coverage_gap_is_zero_when_every_candidate_is_selected():
    xyz = np.array([[0.0, 0, 0], [0.01, 0, 0]])
    assert np.allclose(sfp.coverage_gap(xyz, [0, 1], [0, 1]), 0.0)


def test_a_larger_coverage_weight_shrinks_the_worst_unsampled_gap():
    """The relationship the delta sweep relies on, asserted rather than
    assumed: leaning on coverage must close the biggest hole in the sampling."""
    g = np.linspace(0, 0.1, 10)
    xx, yy = np.meshgrid(g, g)
    xyz = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    pool = np.arange(len(xyz))
    quality = 0.1 * np.exp(-np.linalg.norm(xyz, axis=1) / 0.02)

    clumped = sfp.greedy_select(quality, xyz, np.ones(len(xyz), bool), n_select=12,
                                coverage_weight=0.0, radius=0.03)
    spread = sfp.greedy_select(quality, xyz, np.ones(len(xyz), bool), n_select=12,
                               coverage_weight=1.0, radius=0.03)
    assert (sfp.coverage_gap(xyz, pool, spread).max()
            < sfp.coverage_gap(xyz, pool, clumped).max())


def test_nearest_neighbor_distance_matches_a_hand_computed_case():
    xyz = np.array([[0.0, 0, 0], [0.03, 0, 0], [0.07, 0, 0]])
    d = sfp.nearest_neighbor_distance(xyz, [0, 1, 2])
    assert np.allclose(d, [0.03, 0.03, 0.04])
    assert np.isnan(sfp.nearest_neighbor_distance(xyz, [0])).all()


# --- greedy selection ------------------------------------------------------

def _line(n, spacing=0.01):
    return np.stack([np.arange(n) * spacing, np.zeros(n), np.zeros(n)], axis=1)


def test_greedy_select_takes_the_best_quality_point_first():
    xyz = _line(5)
    quality = np.array([0.1, 0.2, 0.9, 0.3, 0.4])
    idx = sfp.greedy_select(quality, xyz, np.ones(5, bool), n_select=3,
                            coverage_weight=0.0, radius=0.02)
    assert idx[0] == 2


def test_greedy_select_returns_the_requested_count_without_duplicates():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 0.1, (50, 3))
    quality = rng.uniform(0, 1, 50)
    idx = sfp.greedy_select(quality, xyz, np.ones(50, bool), n_select=17,
                            coverage_weight=0.25, radius=0.02)
    assert len(idx) == 17
    assert len(set(idx.tolist())) == 17


def test_greedy_select_stops_at_the_number_of_eligible_points():
    xyz = _line(5)
    eligible = np.array([True, True, False, False, False])
    idx = sfp.greedy_select(np.ones(5), xyz, eligible, n_select=100,
                            coverage_weight=0.25, radius=0.02)
    assert sorted(idx.tolist()) == [0, 1]


def test_greedy_select_never_picks_an_ineligible_point():
    xyz = _line(6)
    quality = np.array([9.0, 0.1, 0.2, 0.3, 0.4, 0.5])   # best point is ineligible
    eligible = np.array([False, True, True, True, True, True])
    idx = sfp.greedy_select(quality, xyz, eligible, n_select=4,
                            coverage_weight=0.25, radius=0.02)
    assert 0 not in idx.tolist()


def test_greedy_select_spreads_out_when_coverage_dominates():
    """Ten tightly-clustered high-quality points plus one isolated mediocre
    one: with a real coverage weight the isolated point must be taken early,
    otherwise the 'avoid excessive clustering' requirement is decorative."""
    cluster = np.stack([np.linspace(0, 0.004, 10), np.zeros(10), np.zeros(10)], axis=1)
    isolated = np.array([[0.5, 0.0, 0.0]])
    xyz = np.vstack([cluster, isolated])
    quality = np.concatenate([np.full(10, 0.9), [0.4]])

    spread = sfp.greedy_select(quality, xyz, np.ones(11, bool), n_select=3,
                               coverage_weight=1.0, radius=0.02)
    assert spread[1] == 10                       # isolated point taken second

    clustered = sfp.greedy_select(quality, xyz, np.ones(11, bool), n_select=3,
                                  coverage_weight=0.0, radius=0.02)
    assert 10 not in clustered.tolist()          # pure quality never leaves the cluster


def test_coverage_penalty_raises_the_minimum_nearest_neighbor_spacing():
    """The QC number actually reported for the real selection, asserted on a
    synthetic grid: turning the coverage term on must measurably spread the
    chosen set, not merely reorder it."""
    g = np.linspace(0, 0.1, 12)
    xx, yy = np.meshgrid(g, g)
    xyz = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    # quality decays from one corner, so pure-quality selection clumps there.
    quality = 0.1 * np.exp(-np.linalg.norm(xyz, axis=1) / 0.02)

    clumped = sfp.greedy_select(quality, xyz, np.ones(len(xyz), bool), n_select=20,
                                coverage_weight=0.0, radius=0.03)
    spread = sfp.greedy_select(quality, xyz, np.ones(len(xyz), bool), n_select=20,
                               coverage_weight=1.0, radius=0.03)
    nn_clumped = np.nanmin(sfp.nearest_neighbor_distance(xyz, clumped))
    nn_spread = np.nanmin(sfp.nearest_neighbor_distance(xyz, spread))
    assert nn_spread > nn_clumped


def test_greedy_select_still_favors_quality_inside_a_well_covered_region():
    """The coverage term must not turn into pure farthest-point sampling:
    among points that are equally far from everything already chosen, the
    higher-quality one still wins."""
    xyz = np.array([[0.0, 0, 0], [0.5, 0, 0], [0.5, 0.001, 0]])
    quality = np.array([1.0, 0.2, 0.8])
    idx = sfp.greedy_select(quality, xyz, np.ones(3, bool), n_select=2,
                            coverage_weight=0.5, radius=0.02)
    assert idx.tolist() == [0, 2]


def test_greedy_select_is_deterministic_under_ties():
    xyz = _line(6)
    quality = np.full(6, 0.5)
    a = sfp.greedy_select(quality, xyz, np.ones(6, bool), n_select=3,
                          coverage_weight=0.25, radius=0.02)
    b = sfp.greedy_select(quality, xyz, np.ones(6, bool), n_select=3,
                          coverage_weight=0.25, radius=0.02)
    assert a.tolist() == b.tolist()
    assert a[0] == 0                             # lowest index wins a tie


# --- combined score --------------------------------------------------------

def test_base_quality_is_a_weighted_sum_of_the_three_static_terms():
    q = sfp.base_quality(np.array([1.0, 0.0]), np.array([0.0, 1.0]),
                         np.array([0.5, 0.5]), alpha=0.4, beta=0.2, gamma=0.15)
    assert abs(q[0] - (0.4 + 0.075)) < 1e-12
    assert abs(q[1] - (0.2 + 0.075)) < 1e-12


def test_base_quality_treats_a_missing_term_as_neutral_not_as_zero():
    """`anchor_distance`/reliability inputs can be NaN for a point; dropping
    such a point to quality 0 would silently exclude it rather than scoring it
    on the terms that do exist."""
    q = sfp.base_quality(np.array([1.0]), np.array([np.nan]), np.array([1.0]),
                         alpha=0.4, beta=0.2, gamma=0.15)
    assert abs(q[0] - (0.4 + 0.2 * 0.5 + 0.15)) < 1e-12


def _run_all():
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == '__main__':
    _run_all()
