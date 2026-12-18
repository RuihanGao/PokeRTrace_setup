"""Assert-based tests for run_cotracker.py (no pytest in this env -- run
directly: `~/.sam2_venv/bin/python3 scripts/sparse_tracking/test_run_cotracker.py`;
needs torch (only present in ~/.sam2_venv). Most tests are pure-logic
(calibration/undistort/manifest/query/scatter helpers) and need no model.
`online_step_windows` (the custom window-boundary schedule this script
reimplements from `online_demo.py`) is tested standalone since it's the
trickiest hand-written logic here. `track_camera` itself is smoke-tested
against the real (small, CPU-run) `cotracker3_online` checkpoint rather than
a mock -- CoTracker3's online mode keeps intricate internal recurrent state
(`self.online_ind`, per-window feature caches) that a hand-rolled stub would
risk testing instead of the real interaction; the checkpoint is cached
locally under `~/.cache/torch/hub` from this session's earlier smoke tests,
so re-running this file doesn't require network access."""
import json
import os
import sys
import tempfile

import cv2
import numpy as np
import torch

sys.path.append(os.path.dirname(__file__))
import run_cotracker as rc


def test_load_calibration_reads_raw_and_optimal_intrinsics(tmp_path=None):
    with tempfile.TemporaryDirectory() as tmp:
        calib = {
            'intrinsics': {'fx': 600.0, 'fy': 605.0, 'cx': 320.0, 'cy': 240.0},
            'distortion': {'k1': 0.1, 'k2': -0.05, 'p1': 0.0, 'p2': 0.0,
                            'k3': 0.0, 'k4': 0.0, 'k5': 0.0, 'k6': 0.0},
            'optimal_intrinsics': {'fx': 590.0, 'fy': 595.0, 'cx': 322.0, 'cy': 241.0},
        }
        with open(os.path.join(tmp, 'calib_param_SERIAL.json'), 'w') as f:
            json.dump(calib, f)
        old_dir = rc.CALIB_DIR
        rc.CALIB_DIR = tmp
        try:
            K, dist, K_opt = rc.load_calibration('SERIAL')
        finally:
            rc.CALIB_DIR = old_dir
    assert np.allclose(K, [[600.0, 0, 320.0], [0, 605.0, 240.0], [0, 0, 1.0]])
    assert np.allclose(dist, [0.1, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(K_opt, [[590.0, 0, 322.0], [0, 595.0, 241.0], [0, 0, 1.0]])


def test_undistort_bgr_with_zero_distortion_and_matching_k_is_near_identity():
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    img[20:40, 30:50] = (10, 20, 30)
    K = np.array([[100.0, 0, 40.0], [0, 100.0, 30.0], [0, 0, 1.0]])
    dist = np.zeros(8)
    out = rc.undistort_bgr(img, K, dist, K)
    assert out.shape == img.shape
    assert np.allclose(out, img, atol=1)


def test_frame_paths_from_manifest_sorts_by_index_and_joins_session_dir():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [
            {'index': 1, 'image_paths': {'camA': 'frames/camA/rgb_000001.png'}},
            {'index': 0, 'image_paths': {'camA': 'frames/camA/rgb_000000.png'}},
        ]
        with open(os.path.join(tmp, 'manifest.jsonl'), 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        paths = rc.frame_paths_from_manifest(tmp, 'camA')
    assert paths == [os.path.join(tmp, 'frames/camA/rgb_000000.png'),
                      os.path.join(tmp, 'frames/camA/rgb_000001.png')]


def test_build_video_rgb_converts_bgr_to_rgb_and_stacks_in_order():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        # pure-blue (BGR) frame and pure-green frame, distinguishable after BGR->RGB swap.
        colors_bgr = [(255, 0, 0), (0, 255, 0)]
        for i, color in enumerate(colors_bgr):
            img = np.full((20, 30, 3), color, dtype=np.uint8)
            path = os.path.join(tmp, f'f{i}.png')
            cv2.imwrite(path, img)
            paths.append(path)
        K = np.array([[50.0, 0, 15.0], [0, 50.0, 10.0], [0, 0, 1.0]])
        dist = np.zeros(8)
        video = rc.build_video_rgb(paths, K, dist, K)
    assert video.shape == (2, 20, 30, 3)
    assert video.dtype == np.uint8
    assert np.array_equal(video[0, 0, 0], [0, 0, 255])   # BGR (255,0,0) -> RGB (0,0,255)
    assert np.array_equal(video[1, 0, 0], [0, 255, 0])   # BGR (0,255,0) -> RGB (0,255,0)


def test_build_queries_for_camera_only_includes_visible_points_at_query_frame():
    initial_uv = np.array([
        [[10.0, 20.0], [11.0, 21.0]],
        [[30.0, 40.0], [31.0, 41.0]],
        [[50.0, 60.0], [51.0, 61.0]],
    ])  # (P=3, C=2, 2)
    initial_visibility = np.array([
        [True, False],
        [False, True],
        [True, True],
    ])  # (P=3, C=2)

    point_ids, queries = rc.build_queries_for_camera(initial_uv, initial_visibility,
                                                       camera_index=0, query_frame=5)
    assert point_ids.tolist() == [0, 2]
    assert np.allclose(queries, [[5.0, 10.0, 20.0], [5.0, 50.0, 60.0]])

    point_ids1, queries1 = rc.build_queries_for_camera(initial_uv, initial_visibility,
                                                        camera_index=1, query_frame=0)
    assert point_ids1.tolist() == [1, 2]
    assert np.allclose(queries1, [[0.0, 31.0, 41.0], [0.0, 51.0, 61.0]])


def test_frame_mean_brightness_reads_each_frame_in_order():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, level in enumerate((0, 128, 255)):
            path = os.path.join(tmp, f'f{i}.png')
            cv2.imwrite(path, np.full((8, 10, 3), level, dtype=np.uint8))
            paths.append(path)
        means = rc.frame_mean_brightness(paths)
    assert means.shape == (3,)
    assert np.allclose(means, [0.0, 128.0, 255.0], atol=0.5)


def test_first_exposed_frame_skips_black_and_ramping_leading_frames():
    """The real session's actual leading brightness profile (camera
    104122064031): 4 pure-black frames then a ~5-frame exposure ramp before
    the sensor settles. Seeding CoTracker3 on any of those is what caused
    the pre-poke drift this argument exists to fix."""
    means = np.array([0.0, 0.0, 0.0, 0.0, 71.5, 83.5, 96.4, 111.1, 120.9, 123.8]
                     + [125.0] * 40)
    start = rc.first_exposed_frame(means, margin=0)
    # frame 8 (120.9) is still 3.3 counts below its successor -- not settled;
    # frame 9 (123.8) is within tolerance of the plateau and of frame 10.
    assert start == 9
    assert means[start] >= 0.95 * np.median(means)
    # every skipped frame is genuinely darker than the settled plateau.
    assert np.all(means[:start] < means[start])


def test_first_exposed_frame_applies_the_safety_margin():
    means = np.array([0.0, 0.0, 100.0] + [125.0] * 20)
    assert rc.first_exposed_frame(means, margin=0) == 3
    assert rc.first_exposed_frame(means, margin=2) == 5


def test_first_exposed_frame_returns_zero_for_a_uniformly_exposed_video():
    means = np.full(30, 118.0)
    assert rc.first_exposed_frame(means, margin=0) == 0


def test_first_exposed_frame_never_runs_past_the_last_frame():
    # pathological: brightness never settles (margin would overshoot).
    means = np.array([0.0, 0.0, 10.0, 200.0, 20.0])
    start = rc.first_exposed_frame(means, margin=10)
    assert 0 <= start < len(means)


def test_first_exposed_frame_on_an_all_black_video_does_not_discard_everything():
    means = np.zeros(12)
    assert rc.first_exposed_frame(means, margin=0) == 0


def test_common_start_frame_takes_the_latest_camera_so_all_cameras_are_exposed():
    """Cameras' exposure ramps end on different frames (real session: 4/5/6
    black frames for 104122064031/104122064169/145522066514). A single shared
    start frame keeps the (P,T,C) arrays' valid window aligned across
    cameras, which Step 7's >=2-camera triangulation depends on."""
    per_camera = {'a': 9, 'b': 11, 'c': 10}
    assert rc.common_start_frame(per_camera) == 11


def test_scatter_into_global_fills_queried_points_and_leaves_rest_default():
    point_ids = np.array([0, 2])
    n_points, n_frames = 4, 3
    tracks = np.zeros((n_frames, 2, 2))
    tracks[:, 0, :] = [1.0, 2.0]
    tracks[:, 1, :] = [3.0, 4.0]
    visibility = np.array([[True, False], [True, True], [False, True]])
    confidence = np.full((n_frames, 2), 0.7)

    uv_full, vis_full, conf_full = rc.scatter_into_global(
        point_ids, n_points, n_frames, tracks, visibility, confidence)

    assert uv_full.shape == (4, 3, 2)
    assert vis_full.shape == (4, 3)
    assert conf_full.shape == (4, 3)
    # queried points populated correctly
    assert np.allclose(uv_full[0], np.tile([1.0, 2.0], (3, 1)))
    assert np.allclose(uv_full[2], np.tile([3.0, 4.0], (3, 1)))
    assert vis_full[0].tolist() == [True, True, False]
    assert vis_full[2].tolist() == [False, True, True]
    assert np.allclose(conf_full[0], 0.7)
    # never-queried points (1, 3) left at defaults
    assert np.all(np.isnan(uv_full[1]))
    assert np.all(np.isnan(uv_full[3]))
    assert not vis_full[1].any() and not vis_full[3].any()
    assert np.allclose(conf_full[1], 0.0) and np.allclose(conf_full[3], 0.0)


def test_scatter_into_global_offsets_tracks_by_start_frame():
    """With the leading unexposed frames trimmed off the video, the tracker
    returns only `n_frames - start_frame` rows; they must land at
    `[:, start_frame:]` in the global array, with the trimmed-off frames left
    NaN/not-visible rather than silently shifted to frame 0."""
    point_ids = np.array([1])
    n_points, n_frames, start = 3, 5, 2
    tracks = np.array([[[7.0, 8.0]], [[9.0, 10.0]], [[11.0, 12.0]]])  # (3,1,2)
    visibility = np.array([[True], [True], [False]])
    confidence = np.array([[0.9], [0.8], [0.1]])

    uv_full, vis_full, conf_full = rc.scatter_into_global(
        point_ids, n_points, n_frames, tracks, visibility, confidence,
        start_frame=start)

    assert uv_full.shape == (3, 5, 2)
    assert np.all(np.isnan(uv_full[1, :start]))
    assert not vis_full[1, :start].any()
    assert np.allclose(conf_full[1, :start], 0.0)
    assert np.allclose(uv_full[1, start:], [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    assert vis_full[1, start:].tolist() == [True, True, False]
    assert np.allclose(conf_full[1, start:], [0.9, 0.8, 0.1])
    # never-queried points stay fully default across all frames.
    assert np.all(np.isnan(uv_full[0])) and np.all(np.isnan(uv_full[2]))


def test_scatter_into_global_rejects_a_track_length_start_frame_mismatch():
    tracks = np.zeros((3, 1, 2))
    visibility = np.zeros((3, 1), dtype=bool)
    confidence = np.zeros((3, 1))
    try:
        rc.scatter_into_global(np.array([0]), 2, 5, tracks, visibility,
                                confidence, start_frame=0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on T mismatch")


def test_online_step_windows_covers_every_frame_with_2step_overlap():
    # Real session shape: n_frames=227, step=8 (window_len=16 // 2).
    windows = rc.online_step_windows(227, 8)
    # first window is the priming call -- (0, step).
    assert windows[0] == (0, 8)
    # every non-priming window (except possibly a shorter tail) spans 2*step.
    for start, end in windows[1:-1]:
        assert end - start == 16
    # windows advance by step each time (matches online_ind += step upstream).
    starts = [w[0] for w in windows[1:]]
    assert starts == sorted(starts)
    assert all(b - a == 8 for a, b in zip(starts, starts[1:]))
    # the last window's end reaches exactly n_frames (full coverage, no gap).
    assert windows[-1][1] == 227
    assert windows[-1][0] < windows[-1][1]


def test_online_step_windows_handles_length_exactly_a_multiple_of_step():
    windows = rc.online_step_windows(32, 8)
    assert windows[0] == (0, 8)
    assert windows[-1][1] == 32
    for start, end in windows:
        assert 0 <= start < end <= 32


def test_track_camera_online_smoke_real_model_tiny_video():
    """Integration smoke test against the real (small) cotracker3_online
    checkpoint -- CoTracker3's online recurrent state (self.online_ind,
    per-window feature caches) is intricate enough that faithfully mocking
    it would risk testing the mock instead of the real interaction; the
    checkpoint is cached locally (`~/.cache/torch/hub`) from this session's
    earlier smoke-testing, so this doesn't need network access to re-run.
    Only checks shape/dtype/finiteness -- real trained weights on a random-
    noise video have no hand-computable expected track position."""
    predictor = rc.load_predictor('cpu')
    rng = np.random.default_rng(0)
    T, H, W = 40, 64, 64
    video = rng.integers(0, 255, size=(T, H, W, 3), dtype=np.uint8)
    queries = np.array([[0.0, 20.0, 30.0], [0.0, 40.0, 10.0]])

    tracks, visibility, confidence = rc.track_camera(predictor, video, queries, device='cpu')

    assert tracks.shape == (T, 2, 2)
    assert visibility.shape == (T, 2)
    assert confidence.shape == (T, 2)
    assert visibility.dtype == np.bool_
    assert np.all(np.isfinite(tracks))
    assert np.all((confidence >= 0.0) & (confidence <= 1.0))
    # query-frame position should be in the right ballpark (the online model
    # doesn't hard-overwrite it like the offline path does, but it starts
    # iterative refinement from the exact seed pixel, so large frame-0 drift
    # on a first-iteration real checkpoint would indicate a wiring bug).
    assert np.allclose(tracks[0, 0], [20.0, 30.0], atol=5.0)
    assert np.allclose(tracks[0, 1], [40.0, 10.0], atol=5.0)


def test_filter_excluded_cameras_removes_only_the_named_serials_preserving_order():
    serials = ['104122064031', '104122064169', '145522066514']
    assert rc.filter_excluded_cameras(serials, ['145522066514']) == \
        ['104122064031', '104122064169']
    assert rc.filter_excluded_cameras(serials, []) == serials
    assert rc.filter_excluded_cameras(serials, serials) == []



# --- leading hold-still trim (2026-11-02) -------------------------------------
# The poke protocol opens with a long hold-still window (67 s on the YellowToast take) whose
# only purpose is the tactile force baseline. Tracking it wastes GPU memory and wall-clock,
# and it buries the approach phase. These helpers find where the rig leaves its resting place
# so the video can start a few seconds before that, keeping every between-poke frame.


def _still_then_move(n_still=100, n_move=60, jitter=0.0005, step=0.01, seed=0):
    """A rig trajectory: held still (with hand tremor), then moved away."""
    rng = np.random.default_rng(seed)
    still = np.array([0.1, 0.2, 0.3]) + rng.normal(0, jitter, (n_still, 3))
    move = np.array([0.1, 0.2, 0.3]) + np.outer(np.arange(1, n_move + 1) * step,
                                                np.array([1.0, 0.0, 0.0]))
    return np.concatenate([still, move])


def test_leading_still_end_finds_the_end_of_the_hold():
    pos = _still_then_move()
    valid = np.ones(len(pos), bool)
    end = rc.leading_still_end(pos, valid, fps=10.0)
    assert 90 <= end <= 110, end


def test_leading_still_end_ignores_initial_settling_before_the_hold():
    """The operator picks the rig up and settles into position first; that must not be
    mistaken for the hold, nor truncate it."""
    rng = np.random.default_rng(1)
    settle = np.array([0.5, 0.2, 0.3]) + rng.normal(0, 0.02, (25, 3))
    pos = np.concatenate([settle, _still_then_move()])
    valid = np.ones(len(pos), bool)
    end = rc.leading_still_end(pos, valid, fps=10.0)
    assert 115 <= end <= 135, end


def test_leading_still_end_is_none_when_nothing_is_ever_still():
    rng = np.random.default_rng(2)
    pos = np.cumsum(rng.normal(0, 0.05, (200, 3)), axis=0)
    assert rc.leading_still_end(pos, np.ones(len(pos), bool), fps=10.0) is None


def test_leading_still_end_is_none_when_the_whole_session_is_still():
    """Nothing to trim toward -- refuse rather than cut the session to nothing."""
    rng = np.random.default_rng(3)
    pos = np.array([0.1, 0.2, 0.3]) + rng.normal(0, 0.0005, (200, 3))
    assert rc.leading_still_end(pos, np.ones(len(pos), bool), fps=10.0) is None


def test_leading_still_end_skips_unposed_frames():
    pos = _still_then_move()
    valid = np.ones(len(pos), bool)
    valid[10:20] = False
    pos[10:20] = np.nan
    end = rc.leading_still_end(pos, valid, fps=10.0)
    assert 90 <= end <= 110, end


def test_trimmed_start_frame_keeps_the_requested_lead_in():
    pos = _still_then_move()
    valid = np.ones(len(pos), bool)
    start = rc.trimmed_start_frame(pos, valid, fps=10.0, keep_s=3.0, exposure_start=5)
    end = rc.leading_still_end(pos, valid, fps=10.0)
    assert start == max(5, end - 30), (start, end)


def test_trimmed_start_frame_never_precedes_the_exposure_start():
    """Known Issue 9: seeding on an unexposed frame builds appearance templates from black."""
    pos = _still_then_move()
    valid = np.ones(len(pos), bool)
    assert rc.trimmed_start_frame(pos, valid, fps=10.0, keep_s=3.0, exposure_start=95) == 95


def test_trimmed_start_frame_falls_back_to_exposure_start_when_no_hold_found():
    rng = np.random.default_rng(4)
    pos = np.cumsum(rng.normal(0, 0.05, (200, 3)), axis=0)
    assert rc.trimmed_start_frame(pos, np.ones(len(pos), bool), fps=10.0,
                                  keep_s=3.0, exposure_start=7) == 7


def test_trimmed_start_frame_with_a_huge_keep_window_trims_nothing_extra():
    pos = _still_then_move()
    valid = np.ones(len(pos), bool)
    assert rc.trimmed_start_frame(pos, valid, fps=10.0, keep_s=1000.0,
                                  exposure_start=5) == 5


# --- The YellowPuff 2026-11-09 defect -------------------------------------------------
#
# The operator was told to keep the tip in the AIR for the whole force baseline, so the rig
# was unsupported and never settled within tolerance; each poke hold, with the tip braced on
# the object, was rock steady. The only still runs in the session were the five poke holds,
# so `leading_still_end` selected one of them and the trim would have discarded three pokes.
# PIPELINE's rule is that frames between pokes are never trimmed.

def _unsteady_baseline_then_braced_pokes(n_baseline=200, n_poke=120, n_gap=30,
                                          n_pokes=3, drift=0.004, braced=0.0003, seed=11):
    """A take whose baseline is HAND-HELD (never still) and whose poke holds are braced.

    The inverse of `_still_then_move`: here the steadiest stretches are the pokes, which is
    the real recording this test is derived from.
    """
    rng = np.random.default_rng(seed)
    base = np.array([0.1, 0.2, 0.3])
    # A hand-held baseline: slow wander well beyond the 5 mm stillness tolerance.
    t = np.arange(n_baseline)
    parts = [base + np.column_stack([drift * np.sin(t / 7.0), drift * np.cos(t / 5.0),
                                     drift * np.sin(t / 11.0)]) * 3.0]
    for p in range(n_pokes):
        spot = base + np.array([0.0, -0.05, 0.004 * p])      # pressed down onto the object
        parts.append(spot + rng.normal(0, braced, (n_poke, 3)))
        parts.append(base + rng.normal(0, drift, (n_gap, 3)) * 3.0)
    return np.concatenate(parts), n_baseline


def test_leading_still_end_picks_a_poke_hold_when_the_baseline_was_hand_held():
    """Characterises the defect: unbounded, the heuristic lands inside the pokes."""
    pos, n_baseline = _unsteady_baseline_then_braced_pokes()
    end = rc.leading_still_end(pos, np.ones(len(pos), bool), fps=10.0)
    assert end is not None and end > n_baseline, (end, n_baseline)


def test_max_end_frame_prevents_selecting_a_post_contact_hold():
    """The fix: bounded by first contact, no poke hold is eligible."""
    pos, n_baseline = _unsteady_baseline_then_braced_pokes()
    end = rc.leading_still_end(pos, np.ones(len(pos), bool), fps=10.0,
                               max_end_frame=n_baseline)
    assert end is None, end


def test_max_end_frame_still_finds_a_genuine_leading_hold():
    """The bound must not break the normal case it was added to protect."""
    pos = _still_then_move()
    valid = np.ones(len(pos), bool)
    bounded = rc.leading_still_end(pos, valid, fps=10.0, max_end_frame=len(pos) - 1)
    assert bounded == rc.leading_still_end(pos, valid, fps=10.0)


def test_trim_falls_back_to_the_contact_frame_when_no_baseline_hold_exists():
    """The baseline provably ends at first contact whether or not it was held steady, so
    that is the right cut even with no detectable hold."""
    pos, n_baseline = _unsteady_baseline_then_braced_pokes()
    start = rc.trimmed_start_frame(pos, np.ones(len(pos), bool), fps=10.0, keep_s=3.0,
                                   exposure_start=5, first_contact_frame=n_baseline)
    assert start == n_baseline - 30, start


def test_trim_with_a_contact_frame_never_reaches_first_contact():
    """A lead-in longer than the whole baseline must not push the start past contact."""
    pos, n_baseline = _unsteady_baseline_then_braced_pokes()
    start = rc.trimmed_start_frame(pos, np.ones(len(pos), bool), fps=10.0, keep_s=1000.0,
                                   exposure_start=5, first_contact_frame=n_baseline)
    assert start < n_baseline and start == 5, start


def test_contact_frame_is_optional_and_changes_nothing_when_absent():
    """Backwards compatibility: every existing caller passes no contact frame."""
    pos = _still_then_move()
    valid = np.ones(len(pos), bool)
    assert (rc.trimmed_start_frame(pos, valid, fps=10.0, keep_s=3.0, exposure_start=5) ==
            rc.trimmed_start_frame(pos, valid, fps=10.0, keep_s=3.0, exposure_start=5,
                                   first_contact_frame=None))


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
