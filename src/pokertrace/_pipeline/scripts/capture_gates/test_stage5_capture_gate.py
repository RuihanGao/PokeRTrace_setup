"""Assert-based tests for the Stage 5 gate's pure logic (run directly).

The threshold chooser is the part worth testing: two cheaper rules were tried on real data
and both picked the wrong band, so the tests pin the failure modes rather than the happy path.
"""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import stage5_capture_gate as s5


def _sweep(spec):
    """{threshold: [(a,b), ...]} from {threshold: n_runs}, with dummy run bounds."""
    return {thr: [(i, i + 1) for i in range(n)] for thr, n in spec.items()}


def test_runs_above_merges_contiguous_frames_and_drops_short_ones():
    t = np.arange(0, 10, 0.1)
    flag = np.zeros(len(t), bool)
    flag[10:40] = True        # 3.0 s -- a poke
    flag[60:62] = True        # 0.2 s -- a twitch
    runs = s5.runs_above(flag, t, min_run_s=0.8)
    assert len(runs) == 1, runs
    assert runs[0] == (10, 39)


def test_runs_above_keeps_a_run_that_reaches_the_end():
    t = np.arange(0, 5, 0.1)
    flag = np.zeros(len(t), bool)
    flag[20:] = True
    assert s5.runs_above(flag, t, 0.8) == [(20, len(t) - 1)]


def test_runs_above_returns_nothing_when_never_above():
    t = np.arange(0, 5, 0.1)
    assert s5.runs_above(np.zeros(len(t), bool), t, 0.8) == []


def test_contiguous_bands_groups_equal_run_counts():
    thresholds = [0.1, 0.2, 0.3, 0.4]
    sweep = _sweep({0.1: 3, 0.2: 3, 0.3: 1, 0.4: 1})
    assert s5.contiguous_bands(sweep, thresholds) == [(3, 0.1, 0.2), (1, 0.3, 0.4)]


def test_choose_threshold_takes_the_widest_band_matching_the_operator_count():
    thresholds = [round(0.05 + 0.01 * i, 2) for i in range(10)]
    spec = {thresholds[0]: 3, thresholds[1]: 3, thresholds[2]: 3,
            thresholds[3]: 5, thresholds[4]: 3, thresholds[5]: 3,
            thresholds[6]: 3, thresholds[7]: 3, thresholds[8]: 1, thresholds[9]: 1}
    bands = s5.contiguous_bands(_sweep(spec), thresholds)
    chosen, lo, hi = s5.choose_threshold(bands, expect_pokes=3)
    assert (lo, hi) == (0.09, 0.12), (lo, hi)          # the 4-wide band, not the 3-wide one
    assert chosen == 0.1, chosen                       # midpoint, rounded to 2 dp


def test_choose_threshold_does_not_fall_for_the_widest_band_overall():
    """The real failure on YellowToast: above every poke's hold level only the strongest poke
    survives, so run-count 1 occupies the widest band (0.22-0.34 N) without being a plateau
    in any meaningful sense. Selecting on width alone picked it; the operator's count must
    disambiguate."""
    # Mirrors the measured sweep: 3 runs over 0.07-0.14 (width 0.07), then 1 run over
    # 0.22-0.36 (width 0.14) once only the strongest poke clears the bar.
    thresholds = [round(0.07 + 0.01 * i, 2) for i in range(30)]
    spec = {}
    for thr in thresholds:
        spec[thr] = 3 if thr <= 0.14 else (2 if thr <= 0.21 else 1)
    bands = s5.contiguous_bands(_sweep(spec), thresholds)
    widest = max(bands, key=lambda b: b[2] - b[1])
    assert widest[0] == 1, widest                      # width alone would choose this...
    chosen, lo, hi = s5.choose_threshold(bands, expect_pokes=3)
    assert (lo, hi) == (0.07, 0.14)                    # ...the operator's count does not
    assert chosen == 0.11


def test_choose_threshold_reports_nothing_when_the_count_is_unreachable():
    thresholds = [0.1, 0.2]
    bands = s5.contiguous_bands(_sweep({0.1: 2, 0.2: 1}), thresholds)
    assert s5.choose_threshold(bands, expect_pokes=5) == (None, None, None)


def test_resultant_magnitudes_removes_the_per_taxel_baseline():
    """Must match dataset_export's convention or the chosen threshold will not transfer."""
    rows = []
    for i in range(40):
        t = i * 0.1
        taxels = [[0.5, 0.0, 0.0]] * 4                # a constant resting offset
        if t > 2.0:
            taxels = [[0.5, 0.0, 0.25]] * 4           # plus a real 1.0 N push
        rows.append({'t': 1000.0 + t, 'forces': taxels})
    t, mag = s5.resultant_magnitudes(rows, baseline_window_s=2.0)
    assert mag[:20].max() < 1e-9, mag[:20].max()      # the offset is removed entirely
    assert abs(mag[-1] - 1.0) < 1e-9, mag[-1]
    assert abs(t[0]) < 1e-9                           # time is rebased to the first row


def test_axis_scatter_is_zero_for_identical_poses_and_grows_with_tilt():
    identical = [{'R': np.eye(3).tolist()}] * 5
    assert s5.axis_scatter_deg(identical).max() < 1e-9
    a = np.deg2rad(10.0)
    tilted = [{'R': np.eye(3).tolist()},
              {'R': [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]}]
    spread = s5.axis_scatter_deg(tilted)
    assert abs(spread.max() - 5.0) < 0.1, spread      # each sits 5 deg from their mean


def test_pose_fraction_in_hold_ignores_baseline_dropouts():
    """CheeseBlock take 1, 2026-11-09: 78.6 % session-wide -- a FAIL -- while every frame of
    all five pokes solved. The 305 missing poses were in the pre-contact force baseline,
    where the rig is parked off the object and whose frames --trim-leading-still discards."""
    t = np.arange(100, dtype=float)
    pokes = [{'start_s': 60.0, 'end_s': 70.0}, {'start_s': 80.0, 'end_s': 90.0}]
    rows = [{'rig_pose_joint': None if ti < 60 else [1]} for ti in t]
    n, solved, frac = s5.pose_fraction_in_hold(rows, t, pokes, 'rig_pose_joint')
    assert n == 22, n                      # 61 + 11 inclusive endpoints
    assert solved == 22, solved
    assert frac == 1.0, frac
    session_wide = sum(1 for r in rows if r['rig_pose_joint']) / len(rows)
    assert session_wide < 0.90, session_wide   # the old arm would have failed this take


def test_pose_fraction_in_hold_still_catches_a_real_dropout():
    """The arm must not become unfailable: losing poses INSIDE a hold is lost data."""
    t = np.arange(100, dtype=float)
    pokes = [{'start_s': 60.0, 'end_s': 70.0}]
    rows = [{'rig_pose_joint': None if 62 <= ti <= 68 else [1]} for ti in t]
    n, solved, frac = s5.pose_fraction_in_hold(rows, t, pokes, 'rig_pose_joint')
    assert n == 11, n
    assert solved == 4, solved
    assert frac < 0.90, frac


def test_pose_fraction_in_hold_is_nan_when_no_pokes_were_found():
    """A failed poke search must not silently yield a perfect score."""
    t = np.arange(10, dtype=float)
    n, solved, frac = s5.pose_fraction_in_hold(
        [{'rig_pose_joint': [1]} for _ in t], t, [], 'rig_pose_joint')
    assert (n, solved) == (0, 0), (n, solved)
    assert np.isnan(frac), frac


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f'PASS: {test.__name__}')
    print(f'\n{len(tests)} tests passed.')
