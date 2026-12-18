"""Assert-based tests for score_motion.py (no pytest in this env -- run
directly: `~/.sam2_venv/bin/python scripts/sparse_tracking/test_score_motion.py`;
needs h5py/scipy/open3d, only present in ~/.sam2_venv).

All synthetic. `main` (real .h5 + mesh I/O) is exercised by actually running
the tool against the real session rather than unit-tested, same precedent as
`validate_tracks.py`/`render_overlays.py`. Camera convention mirrors
test_project_candidates.py / test_triangulate_and_validate.py (a camera
looking along -z in its own frame maps to world +z "up")."""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
import score_motion as sm


def _K(f=100.0):
    return np.array([[f, 0.0, 50.0], [0.0, f, 50.0], [0.0, 0.0, 1.0]])


def _camera_looking_down_minus_z(t_world_cam):
    R_world_cam = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return R_world_cam, np.array(t_world_cam)


# --- 3D motion score ------------------------------------------------------

def test_motion_score_is_max_3d_displacement_from_the_reference_frame():
    # one point, 4 frames, reference = frame 1; displacements 0, 5mm, 2mm.
    xyz = np.zeros((1, 4, 3))
    xyz[0, 1] = [0.0, 0.0, 0.0]
    xyz[0, 2] = [0.003, 0.004, 0.0]     # 5mm
    xyz[0, 3] = [0.002, 0.0, 0.0]       # 2mm
    valid = np.array([[False, True, True, True]])

    disp = sm.three_d_displacement(xyz, valid, ref_frame=1)
    out = sm.summarize_point_motion(disp, np.full_like(disp, np.nan))

    assert abs(out['motion_score'][0] - 0.005) < 1e-12
    assert out['motion_peak_frame'][0] == 2
    assert out['motion_score_source'][0] == '3d'
    assert out['n_valid_frames'][0] == 3


def test_motion_score_ignores_frames_where_triangulation_is_invalid():
    # the biggest displacement sits on an INVALID frame -- it must not win.
    xyz = np.zeros((1, 3, 3))
    xyz[0, 1] = [1.0, 0.0, 0.0]         # 1m, but invalid
    xyz[0, 2] = [0.004, 0.0, 0.0]       # 4mm, valid
    valid = np.array([[True, False, True]])

    disp = sm.three_d_displacement(xyz, valid, ref_frame=0)
    out = sm.summarize_point_motion(disp, np.full_like(disp, np.nan))

    assert abs(out['motion_score'][0] - 0.004) < 1e-12
    assert out['motion_peak_frame'][0] == 2


def test_motion_score_p95_is_robust_to_a_single_outlier_frame():
    # 100 quiet frames + 1 spike: max follows the spike, p95 does not.
    # This is the drift guard -- a track that peels off the object for one
    # frame reads as huge motion under max_t alone.
    xyz = np.zeros((1, 101, 3))
    xyz[0, 1:100, 0] = 0.001
    xyz[0, 100, 0] = 0.050
    valid = np.ones((1, 101), dtype=bool)

    disp = sm.three_d_displacement(xyz, valid, ref_frame=0)
    out = sm.summarize_point_motion(disp, np.full_like(disp, np.nan))

    assert abs(out['motion_score'][0] - 0.050) < 1e-12
    assert abs(out['motion_score_p95'][0] - 0.001) < 1e-6


# --- image-space fallback -------------------------------------------------

def test_metres_per_pixel_converts_a_pixel_of_image_motion_back_to_metres():
    # A point 2m in front of a f=100px camera: 1px of image motion is
    # 2/100 = 20mm of world motion perpendicular to the viewing ray.
    K = _K(f=100.0)
    R, t = _camera_looking_down_minus_z([0.0, 0.0, 5.0])
    rest = np.array([[0.0, 0.0, 3.0]])     # 2m in front of the camera centre

    depths = sm.rest_depths(rest, [(R, t)])
    mpp = sm.metres_per_pixel(depths, [sm.mean_focal_length(K)])

    assert abs(depths[0, 0] - 2.0) < 1e-12
    assert abs(mpp[0, 0] - 0.02) < 1e-12

    # cross-check against the projection itself: a 20mm world shift really
    # does move the projected pixel by ~1px.
    import project_candidates as pc
    uv0 = np.array(pc.project_point(K, R, t, rest[0]))
    uv1 = np.array(pc.project_point(K, R, t, rest[0] + np.array([0.02, 0.0, 0.0])))
    assert abs(np.linalg.norm(uv1 - uv0) - 1.0) < 1e-9


def test_rest_depth_is_nan_for_a_point_behind_the_camera():
    K = _K()
    R, t = _camera_looking_down_minus_z([0.0, 0.0, 5.0])
    depths = sm.rest_depths(np.array([[0.0, 0.0, 9.0]]), [(R, t)])
    assert np.isnan(depths[0, 0])
    assert np.isnan(sm.metres_per_pixel(depths, [sm.mean_focal_length(K)])[0, 0])


def test_image_space_displacement_is_calibrated_to_metres():
    # 1 point, 3 frames, 1 camera. 3px of image motion at 20mm/px = 60mm.
    uv = np.zeros((1, 3, 1, 2))
    uv[0, 0, 0] = [10.0, 10.0]
    uv[0, 1, 0] = [13.0, 10.0]
    uv[0, 2, 0] = [10.0, 14.0]
    visibility = np.ones((1, 3, 1), dtype=bool)
    mpp = np.array([[0.02]])

    disp = sm.image_space_displacement(uv, visibility, ref_frame=0, mpp=mpp)

    assert disp[0, 0] == 0.0
    assert abs(disp[0, 1] - 0.06) < 1e-12
    assert abs(disp[0, 2] - 0.08) < 1e-12


def test_image_space_displacement_needs_the_reference_frame_visible_in_that_camera():
    uv = np.zeros((1, 2, 1, 2))
    uv[0, 1, 0] = [5.0, 0.0]
    visibility = np.array([[[False], [True]]])   # not visible at the reference

    disp = sm.image_space_displacement(uv, visibility, ref_frame=0, mpp=np.array([[0.02]]))

    assert np.all(np.isnan(disp))


def test_image_space_displacement_takes_the_median_across_available_cameras():
    # 2 cameras disagree (2px vs 6px at the same 10mm/px scale); the median
    # of the two per-camera metric estimates is used, not their max, so one
    # drifting view cannot set the score on its own.
    uv = np.zeros((1, 2, 2, 2))
    uv[0, 1, 0] = [2.0, 0.0]
    uv[0, 1, 1] = [6.0, 0.0]
    visibility = np.ones((1, 2, 2), dtype=bool)
    mpp = np.array([[0.01, 0.01]])

    disp = sm.image_space_displacement(uv, visibility, ref_frame=0, mpp=mpp)

    assert abs(disp[0, 1] - 0.04) < 1e-12


def test_image_space_displacement_skips_a_camera_with_no_finite_scale():
    # camera 1 has NaN metres-per-pixel (rest point behind it) -- camera 0
    # alone must still produce a score rather than NaN-poisoning the median.
    uv = np.zeros((1, 2, 2, 2))
    uv[0, 1, 0] = [3.0, 0.0]
    uv[0, 1, 1] = [99.0, 0.0]
    visibility = np.ones((1, 2, 2), dtype=bool)
    mpp = np.array([[0.01, np.nan]])

    disp = sm.image_space_displacement(uv, visibility, ref_frame=0, mpp=mpp)

    assert abs(disp[0, 1] - 0.03) < 1e-12


def test_kept_camera_indices_drops_the_excluded_serials():
    serials = ['104122064031', '104122064169', '145522066514']
    assert sm.kept_camera_indices(serials, ['145522066514']) == [0, 1]
    assert sm.kept_camera_indices(serials, []) == [0, 1, 2]


def test_excluding_a_static_camera_stops_it_flattening_the_fallback_score():
    # Reproduces the real 145522066514 failure mode at the fallback stage:
    # camera 1's query pixel landed on empty table, so its track never moves.
    # Including it halves the median-across-cameras estimate of a real 40mm
    # motion; dropping its column first recovers the true value.
    uv = np.zeros((1, 2, 2, 2))
    uv[0, 1, 0] = [4.0, 0.0]        # good camera: 4px * 10mm = 40mm
    uv[0, 1, 1] = [0.0, 0.0]        # static table track: 0px
    visibility = np.ones((1, 2, 2), dtype=bool)
    mpp = np.array([[0.01, 0.01]])

    with_bad = sm.image_space_displacement(uv, visibility, ref_frame=0, mpp=mpp)
    keep = sm.kept_camera_indices(['good', 'bad'], ['bad'])
    without_bad = sm.image_space_displacement(
        uv[:, :, keep], visibility[:, :, keep], ref_frame=0, mpp=mpp[:, keep])

    assert abs(with_bad[0, 1] - 0.02) < 1e-12       # damped to half
    assert abs(without_bad[0, 1] - 0.04) < 1e-12    # recovered


# --- combining, and the per-point summary ---------------------------------

def test_summary_prefers_3d_and_falls_back_to_image_space_per_point():
    disp_3d = np.array([[0.0, 0.005, np.nan],
                        [np.nan, np.nan, np.nan]])
    disp_img = np.array([[0.0, 0.020, 0.030],       # ignored: 3D exists
                         [0.0, 0.007, np.nan]])

    out = sm.summarize_point_motion(disp_3d, disp_img)

    assert out['motion_score_source'][0] == '3d'
    assert abs(out['motion_score'][0] - 0.005) < 1e-12
    assert out['motion_score_source'][1] == 'image'
    assert abs(out['motion_score'][1] - 0.007) < 1e-12


def test_summary_marks_a_point_with_no_data_at_all_as_none():
    nan_row = np.full((1, 3), np.nan)

    out = sm.summarize_point_motion(nan_row, nan_row.copy())

    assert out['motion_score_source'][0] == 'none'
    assert np.isnan(out['motion_score'][0])
    assert np.isnan(out['motion_score_p95'][0])
    assert out['motion_peak_frame'][0] == -1
    assert out['n_valid_frames'][0] == 0


def test_fallback_agreement_measures_the_ratio_on_points_where_both_exist():
    # 3 points: two have both series (image = 0.5x and 0.25x of 3D), one is
    # 3D-only and must not enter the comparison.
    disp_3d = np.array([[0.0, 0.010], [0.0, 0.020], [0.0, 0.030]])
    disp_img = np.array([[0.0, 0.005], [0.0, 0.005], [np.nan, np.nan]])

    agree = sm.fallback_agreement(disp_3d, disp_img)

    assert agree['n'] == 2
    assert abs(agree['median_ratio'] - 0.375) < 1e-12   # median of 0.5, 0.25
    assert abs(agree['p10_ratio'] - 0.275) < 1e-12
    assert abs(agree['p90_ratio'] - 0.475) < 1e-12


def test_fallback_agreement_is_empty_when_no_point_has_both_series():
    disp_3d = np.array([[0.0, 0.010], [np.nan, np.nan]])
    disp_img = np.array([[np.nan, np.nan], [0.0, 0.005]])

    agree = sm.fallback_agreement(disp_3d, disp_img)

    assert agree['n'] == 0
    assert np.isnan(agree['median_ratio'])


def test_fallback_agreement_ignores_a_point_whose_3d_score_is_zero():
    # a zero denominator would make the ratio infinite; such a point carries
    # no information about the fallback's scale either way.
    disp_3d = np.array([[0.0, 0.0], [0.0, 0.010]])
    disp_img = np.array([[0.0, 0.005], [0.0, 0.005]])

    agree = sm.fallback_agreement(disp_3d, disp_img)

    assert agree['n'] == 1
    assert abs(agree['median_ratio'] - 0.5) < 1e-12


def test_window_max_uses_only_the_requested_frames():
    disp = np.array([[0.001, 0.002, 0.900, 0.003]])

    assert abs(sm.window_max(disp, range(0, 2))[0] - 0.002) < 1e-12
    assert np.isnan(sm.window_max(disp, range(0, 0))[0])


def test_window_max_is_nan_when_every_requested_frame_is_nan():
    disp = np.array([[np.nan, np.nan, 0.5]])
    assert np.isnan(sm.window_max(disp, range(0, 2))[0])


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == '__main__':
    _run_all()
