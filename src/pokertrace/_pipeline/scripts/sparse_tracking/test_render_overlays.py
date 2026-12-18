"""Assert-based tests for render_overlays.py (no pytest in this env -- run
directly: `~/.sam2_venv/bin/python3 scripts/sparse_tracking/test_render_overlays.py`).
Only the pure-logic/drawing helpers are tested here -- `render_camera_video`/
`render_montage_video`/`main` do real file I/O (reading session frames,
writing an mp4) and are exercised by actually running the script against the
real session instead, same convention as `run_cotracker.py`/
`project_candidates.py`'s own test files."""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
import render_overlays as ro


def test_point_id_color_is_deterministic():
    c1 = ro.point_id_color(7, n_points=50)
    c2 = ro.point_id_color(7, n_points=50)
    assert c1 == c2


def test_point_id_color_differs_across_spread_out_ids():
    n = 50
    colors = {pid: ro.point_id_color(pid, n_points=n) for pid in (0, n // 4, n // 2, 3 * n // 4)}
    assert len(set(colors.values())) == len(colors)


def test_point_id_rgb_matches_the_bgr_drawing_color():
    """The three.js trajectory layer colors points via `point_id_rgb` while
    the 2D overlays draw them via `point_id_color`; the whole value of a
    consistent per-point color is lost if the two ever disagree, so pin
    them to each other rather than trusting two separate hue formulas."""
    for pid in (0, 3, 17, 63, 99):
        b, g, r = ro.point_id_color(pid, n_points=100)
        rgb = ro.point_id_rgb(pid, n_points=100)
        assert np.allclose(rgb, np.array([r, g, b]) / 255.0, atol=1.0 / 255.0), pid


def test_point_id_rgb_is_in_the_unit_range():
    for pid in range(0, 100, 7):
        rgb = ro.point_id_rgb(pid, n_points=100)
        assert len(rgb) == 3
        assert all(0.0 <= c <= 1.0 for c in rgb)


def test_draw_overlay_frame_skips_points_with_nan_uv():
    img = np.zeros((60, 60, 3), dtype=np.uint8)
    uv_row = np.array([[np.nan, np.nan]])
    visibility_row = np.array([True])
    point_ids = np.array([0])
    colors = {0: (0, 255, 0)}
    out = ro.draw_overlay_frame(img, uv_row, visibility_row, point_ids, colors)
    assert np.array_equal(out, img)


def test_draw_overlay_frame_fills_a_visible_point():
    img = np.zeros((60, 60, 3), dtype=np.uint8)
    uv_row = np.array([[30.0, 30.0]])
    visibility_row = np.array([True])
    point_ids = np.array([0])
    color = (0, 255, 0)
    colors = {0: color}
    out = ro.draw_overlay_frame(img, uv_row, visibility_row, point_ids, colors, radius=4)
    assert tuple(out[30, 30]) == color


def test_draw_overlay_frame_draws_a_hollow_ring_for_a_not_visible_point():
    img = np.zeros((60, 60, 3), dtype=np.uint8)
    uv_row = np.array([[30.0, 30.0]])
    visibility_row = np.array([False])
    point_ids = np.array([0])
    color = (0, 255, 0)
    colors = {0: color}
    out = ro.draw_overlay_frame(img, uv_row, visibility_row, point_ids, colors, radius=4)
    # center must stay background (not filled) ...
    assert tuple(out[30, 30]) == (0, 0, 0)
    # ... but the ring itself must be drawn somewhere in its neighborhood.
    patch = out[26:35, 26:35]
    assert np.any(np.all(patch == color, axis=-1))


def test_draw_overlay_frame_marks_invalid_triangulation_with_a_white_outline():
    img = np.zeros((60, 60, 3), dtype=np.uint8)
    uv_row = np.array([[30.0, 30.0]])
    visibility_row = np.array([True])
    point_ids = np.array([0])
    colors = {0: (0, 255, 0)}
    valid_row = np.array([False])
    out = ro.draw_overlay_frame(img, uv_row, visibility_row, point_ids, colors,
                                 valid_row=valid_row, radius=4)
    patch = out[24:37, 24:37]
    assert np.any(np.all(patch == (255, 255, 255), axis=-1))


def test_draw_overlay_frame_draws_the_trail_of_a_point():
    img = np.zeros((60, 60, 3), dtype=np.uint8)
    uv_row = np.array([[30.0, 30.0]])
    visibility_row = np.array([True])
    point_ids = np.array([0])
    color = (0, 255, 0)
    colors = {0: color}
    trails = {0: [np.array([[10.0, 30.0], [30.0, 30.0]])]}
    out = ro.draw_overlay_frame(img, uv_row, visibility_row, point_ids, colors,
                                 trails=trails, radius=2)
    # A pixel along the trail but well outside the marker disc must be
    # predominantly the trail color. Not an exact match: the trail is drawn
    # anti-aliased (LINE_AA), so a 1-px line peaks at ~91% of the color.
    b, g, r = out[30, 15]
    assert g > 128 and b == 0 and r == 0


def test_visibility_counts_over_time_matches_manual_expectation():
    # P=3, T=2, C=2. point0: [T,T] then [T,F]. point1: [T,F] then [T,T].
    # point2: never visible.
    visibility = np.zeros((3, 2, 2), dtype=bool)
    visibility[0, 0] = [True, True]
    visibility[0, 1] = [True, False]
    visibility[1, 0] = [True, False]
    visibility[1, 1] = [True, True]
    counts = ro.visibility_counts_over_time(visibility)
    assert counts[1].tolist() == [2, 2]
    assert counts[2].tolist() == [1, 1]


# ---------------------------------------------------------------- trails ----

def test_trail_polylines_returns_the_requested_window():
    uv = np.stack([np.arange(10.0), np.zeros(10)], axis=1)
    segs = ro.trail_polylines(uv, t=9, trail_len=4)
    assert len(segs) == 1
    assert segs[0].shape == (4, 2)
    assert segs[0][0, 0] == 6.0 and segs[0][-1, 0] == 9.0


def test_trail_polylines_clamps_the_window_at_the_start_of_the_session():
    uv = np.stack([np.arange(10.0), np.zeros(10)], axis=1)
    segs = ro.trail_polylines(uv, t=1, trail_len=30)
    assert len(segs) == 1 and segs[0].shape == (2, 2)


def test_trail_polylines_splits_at_a_gap_instead_of_bridging_it():
    """A NaN run means "not tracked here"; joining across it would draw a
    straight line the point never travelled, which is exactly the artifact
    this QC pass is supposed to detect rather than manufacture."""
    uv = np.stack([np.arange(10.0), np.zeros(10)], axis=1)
    uv[4:6] = np.nan
    segs = ro.trail_polylines(uv, t=9, trail_len=10)
    assert len(segs) == 2
    assert segs[0][-1, 0] == 3.0
    assert segs[1][0, 0] == 6.0


def test_trail_polylines_drops_single_frame_runs_that_cannot_be_drawn():
    uv = np.full((6, 2), np.nan)
    uv[3] = [5.0, 5.0]
    assert ro.trail_polylines(uv, t=5, trail_len=6) == []


# ------------------------------------------------------------- occlusion ----

def test_occlusion_gaps_finds_a_bounded_run_of_invisible_frames():
    vis = np.array([True, True, False, False, True, True])
    assert ro.occlusion_gaps(vis) == [(2, 3)]


def test_occlusion_gaps_ignores_the_lead_in_and_tail_off():
    """Frames before a track starts and after it ends are not occlusion --
    on this session every track is NaN/not-visible before `start_frame`, so
    counting those as gaps would report one spurious gap per point."""
    vis = np.array([False, False, True, True, False, False])
    assert ro.occlusion_gaps(vis) == []


def test_occlusion_gaps_finds_several_gaps():
    vis = np.array([True, False, True, False, False, True])
    assert ro.occlusion_gaps(vis) == [(1, 1), (3, 4)]


def test_gap_jump_ratio_is_about_one_for_a_point_moving_at_its_usual_speed():
    """A point drifting a steady 1 px/frame that is occluded for 4 frames
    should re-appear ~4 px along -- a clean recovery, ratio ~1."""
    uv = np.stack([np.arange(20.0), np.zeros(20)], axis=1)
    vis = np.ones(20, dtype=bool)
    vis[8:12] = False
    ratios = ro.gap_jump_ratio(uv, vis)
    assert len(ratios) == 1
    assert 0.8 < ratios[0] < 1.25


def test_gap_jump_ratio_flags_a_track_that_teleports_across_the_gap():
    uv = np.stack([np.arange(20.0), np.zeros(20)], axis=1)
    uv[12:] += 50.0                      # snapped 50 px sideways during the gap
    vis = np.ones(20, dtype=bool)
    vis[8:12] = False
    ratios = ro.gap_jump_ratio(uv, vis)
    assert ratios[0] > 8.0


def test_gap_jump_ratio_returns_nothing_when_a_point_is_never_occluded():
    uv = np.stack([np.arange(20.0), np.zeros(20)], axis=1)
    assert ro.gap_jump_ratio(uv, np.ones(20, dtype=bool)) == []


def test_gap_jump_ratio_skips_a_perfectly_still_point_instead_of_dividing_by_zero():
    """A point with zero median frame-to-frame step has no speed to compare
    a jump against; the ratio is undefined, not infinite."""
    uv = np.zeros((20, 2))
    vis = np.ones(20, dtype=bool)
    vis[8:12] = False
    assert ro.gap_jump_ratio(uv, vis) == []


# ---------------------------------------------- drift / cross-view motion ----

def test_max_displacement_px_measures_displacement_from_the_reference_frame():
    uv = np.zeros((2, 10, 2))
    uv[0, :, 0] = np.arange(10.0)        # point 0 slides 1 px/frame
    uv[1] = 5.0                          # point 1 never moves
    drift = ro.max_displacement_px(uv, ref_frame=0, end_frame=5)
    assert np.isclose(drift[0], 4.0)     # frames 0..4, so 4 px max
    assert np.isclose(drift[1], 0.0)


def test_max_displacement_px_is_nan_for_a_point_not_tracked_in_this_camera():
    uv = np.full((1, 10, 2), np.nan)
    drift = ro.max_displacement_px(uv, ref_frame=0, end_frame=5)
    assert np.isnan(drift[0])


def test_max_displacement_px_ignores_frames_outside_the_window():
    """The huge post-contact motion must not leak into the "how much does a
    static point wander" number -- that would make every point look drifty."""
    uv = np.zeros((1, 10, 2))
    uv[0, 7:, 0] = 100.0
    assert np.isclose(ro.max_displacement_px(uv, ref_frame=0, end_frame=5)[0], 0.0)
    # ... and over the full window it is the peak motion, not drift.
    assert np.isclose(ro.max_displacement_px(uv, ref_frame=0, end_frame=10)[0], 100.0)


def test_seed_pixels_rounds_and_drops_out_of_frame_points():
    uv = np.array([[[10.4, 20.6]], [[-3.0, 5.0]], [[np.nan, np.nan]], [[700.0, 5.0]]])
    pixels = ro.seed_pixels(uv, frame=0, image_shape=(480, 640))
    assert pixels.tolist() == [[10, 21]]


def test_on_object_fraction_reports_the_hit_rate_and_the_mask_baseline():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:5] = 255                                   # top half is foreground
    pixels = np.array([[1, 1], [2, 2], [3, 7]])      # 2 of 3 inside
    frac, fg = ro.on_object_fraction(mask, pixels)
    assert np.isclose(frac, 2.0 / 3.0)
    assert np.isclose(fg, 0.5)


def test_on_object_fraction_reports_a_mask_that_swallows_the_frame():
    """A near-all-foreground mask scores anything highly, so the hit rate is
    only readable next to the baseline -- which is why both come back."""
    mask = np.full((10, 10), 255, dtype=np.uint8)
    frac, fg = ro.on_object_fraction(mask, np.array([[0, 0], [9, 9]]))
    assert frac == 1.0 and fg == 1.0


def test_seed_hsv_median_reads_the_image_under_the_points():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:, :] = (0, 0, 255)                           # pure red in BGR
    hsv = ro.seed_hsv_median(img, np.array([[1, 1], [5, 5]]))
    assert np.isclose(hsv[0], 0) and np.isclose(hsv[1], 255) and np.isclose(hsv[2], 255)


def test_seed_hsv_median_separates_a_saturated_object_from_a_pale_table():
    """The measurement that decides whether a camera's seeds are on the
    plush: it reads pixels, so a wrong calibration cannot make it agree with
    itself the way reprojection error does."""
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:5] = (20, 80, 200)      # saturated brown -- the plush
    img[5:] = (190, 200, 210)    # pale wood -- the table
    on_object = ro.seed_hsv_median(img, np.array([[1, 1], [2, 3]]))
    off_object = ro.seed_hsv_median(img, np.array([[1, 6], [2, 8]]))
    assert on_object[1] > 3 * off_object[1]


def test_cross_view_motion_ratio_is_one_when_two_views_see_the_same_motion():
    ratio = ro.cross_view_motion_ratio(np.array([10.0, 4.0]),
                                       [np.array([10.0, 4.0])])
    assert np.allclose(ratio, [1.0, 1.0])


def test_cross_view_motion_ratio_flags_a_camera_that_sees_almost_no_motion():
    """The failure mode a drift number is blind to: a seed that landed on the
    static table tracks perfectly stably and reports ~0 motion while the
    other views report real deformation."""
    ratio = ro.cross_view_motion_ratio(np.array([0.3]), [np.array([12.0])])
    assert ratio[0] < 0.05


def test_cross_view_motion_ratio_compares_against_the_largest_other_view():
    ratio = ro.cross_view_motion_ratio(np.array([5.0]),
                                       [np.array([2.0]), np.array([10.0])])
    assert np.isclose(ratio[0], 0.5)


def test_cross_view_motion_ratio_is_nan_when_no_other_view_tracks_the_point():
    ratio = ro.cross_view_motion_ratio(np.array([5.0]), [np.array([np.nan])])
    assert np.isnan(ratio[0])


# ---------------------------------------------------------------- montage ----

def test_montage_concatenates_panels_with_a_separator():
    a = np.zeros((20, 30, 3), dtype=np.uint8)
    b = np.full((20, 30, 3), 255, dtype=np.uint8)
    out = ro.montage([a, b], separator=4)
    assert out.shape == (20, 30 + 4 + 30, 3)
    assert tuple(out[10, 0]) == (0, 0, 0)
    assert tuple(out[10, 34]) == (255, 255, 255)


def test_montage_of_one_panel_adds_no_separator():
    a = np.zeros((20, 30, 3), dtype=np.uint8)
    assert ro.montage([a], separator=4).shape == (20, 30, 3)


def test_montage_rejects_panels_of_different_heights():
    a = np.zeros((20, 30, 3), dtype=np.uint8)
    b = np.zeros((21, 30, 3), dtype=np.uint8)
    try:
        ro.montage([a, b])
    except ValueError:
        return
    raise AssertionError("expected a ValueError for mismatched panel heights")


def test_contact_sheet_lays_frames_out_in_a_grid():
    frames = [np.full((10, 20, 3), i, dtype=np.uint8) for i in range(6)]
    sheet = ro.contact_sheet(frames, n_cols=3, separator=2)
    assert sheet.shape == (10 * 2 + 2, 20 * 3 + 2 * 2, 3)


def test_contact_sheet_pads_a_ragged_last_row():
    frames = [np.full((10, 20, 3), i, dtype=np.uint8) for i in range(4)]
    sheet = ro.contact_sheet(frames, n_cols=3, separator=2)
    assert sheet.shape == (10 * 2 + 2, 20 * 3 + 2 * 2, 3)


def test_crop_box_wraps_every_tracked_point_with_a_margin():
    uv = np.array([[[100.0, 200.0], [140.0, 260.0]]])      # (P=1, T=2, 2)
    assert ro.crop_box(uv, (480, 640), margin=10) == (90, 190, 150, 270)


def test_crop_box_clips_to_the_image():
    uv = np.array([[[5.0, 5.0], [630.0, 470.0]]])
    assert ro.crop_box(uv, (480, 640), margin=50) == (0, 0, 640, 480)


def test_crop_box_falls_back_to_the_whole_image_when_nothing_is_tracked():
    uv = np.full((1, 3, 2), np.nan)
    assert ro.crop_box(uv, (480, 640)) == (0, 0, 640, 480)


def test_resize_to_height_preserves_the_aspect_ratio():
    img = np.zeros((100, 250, 3), dtype=np.uint8)
    out = ro.resize_to_height(img, 50)
    assert out.shape[:2] == (50, 125)


def test_sample_frame_indices_spans_the_session_inclusively():
    idx = ro.sample_frame_indices(n_frames=227, n_samples=6, start_frame=12)
    assert idx[0] == 12 and idx[-1] == 226
    assert len(idx) == 6
    assert all(idx[i] < idx[i + 1] for i in range(len(idx) - 1))



# --- on-object QC frame (2026-11-02) ------------------------------------------
# `--on-object-frame` defaulted to a hardcoded 20. Once `run_cotracker --trim-leading-still`
# could push `start_frame` past that (541 on the YellowToast take), frame 20 held no tracked
# points at all and the HSV readout printed int64-min garbage from an all-NaN median -- i.e.
# the calibration-independent "are the seeds on the object" check silently stopped working.
# Same class of bug as CLAUDE.md gotcha #9: never assume a fixed reference frame index.


def test_on_object_frame_defaults_to_20_when_tracking_starts_early():
    assert ro.resolve_on_object_frame(None, start_frame=15) == 20
    assert ro.resolve_on_object_frame(None, start_frame=0) == 20


def test_on_object_frame_follows_a_trimmed_start():
    assert ro.resolve_on_object_frame(None, start_frame=541) == 541


def test_on_object_frame_honours_an_explicit_request():
    assert ro.resolve_on_object_frame(77, start_frame=541) == 77
    assert ro.resolve_on_object_frame(0, start_frame=541) == 0


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
