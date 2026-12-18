"""Tests for check_aim.py's pure-logic grading and its saturation-blob measurement.

Frame capture and the ArUco call itself are not unit-tested (hardware / the real detector,
same convention as bandwidth_check.py and multi_cam_preview.py in this module).
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_aim as ca


def _tags(ids, edge_px=50.0, margin_px=60.0):
    return {int(i): {'edge_px': edge_px, 'center': [100.0, 100.0],
                     'frame_margin_px': margin_px} for i in ids}


def _coverage(bw, bh, median_saturation=200):
    return {'area_px': bw * bh, 'fraction': (bw * bh) / (640.0 * 480.0),
            'bbox': [10, 10, bw, bh], 'min_side_px': min(bw, bh),
            'centroid': [10.0 + bw / 2, 10.0 + bh / 2],
            'median_saturation': median_saturation}


def test_all_tags_and_big_enough_object_passes():
    v = ca.evaluate_camera(_tags([10, 11, 12, 13]), _coverage(136, 125))
    assert v['ok'], v['reasons']
    assert v['missing_tags'] == []


def test_missing_tag_fails_and_is_named():
    v = ca.evaluate_camera(_tags([10, 11, 12]), _coverage(136, 125))
    assert not v['ok']
    assert v['missing_tags'] == [13]
    assert any('13' in r for r in v['reasons'])


def test_small_object_fails_even_with_every_tag():
    # A camera can see the board perfectly and still be weak for tracking because the
    # object is only a handful of pixels across.
    v = ca.evaluate_camera(_tags([10, 11, 12, 13]), _coverage(60, 48))
    assert not v['ok']
    assert any('48px' in r for r in v['reasons'])


def test_object_is_judged_on_its_short_side_not_its_area():
    # A long thin blob can have a comfortable area while being too narrow to track on.
    v = ca.evaluate_camera(_tags([10, 11, 12, 13]), _coverage(400, 40))
    assert not v['ok'], 'a 400x40 sliver should not pass on area alone'


def test_tag_too_small_is_flagged():
    v = ca.evaluate_camera(_tags([10, 11, 12, 13], edge_px=12.0), _coverage(136, 125))
    assert not v['ok']
    assert any('smaller than' in r for r in v['reasons'])


def test_tag_touching_the_frame_edge_is_flagged():
    found = _tags([10, 11, 12, 13])
    found[13]['frame_margin_px'] = 3.0
    v = ca.evaluate_camera(found, _coverage(136, 125))
    assert not v['ok']
    assert any('frame edge' in r for r in v['reasons'])


def test_thresholds_are_configurable():
    # A deliberately lenient bar must be able to pass what the default bar rejects.
    cov = _coverage(80, 70)
    assert not ca.evaluate_camera(_tags([10, 11, 12, 13]), cov)['ok']
    assert ca.evaluate_camera(_tags([10, 11, 12, 13]), cov, min_object_px=60)['ok']


# ---- cross-camera saturation outlier (the C9 failure mode) ----

def test_saturation_outlier_flags_a_camera_looking_at_the_table():
    # C9's real numbers: 22 vs 148 and 160.
    coverages = {'a': _coverage(120, 100, 160), 'b': _coverage(120, 100, 148),
                 'c': _coverage(120, 100, 22)}
    assert ca.flag_saturation_outlier(coverages) == ['c']


def test_saturation_outlier_silent_when_all_cameras_agree():
    coverages = {'a': _coverage(121, 97, 187), 'b': _coverage(136, 125, 219),
                 'c': _coverage(120, 101, 206)}
    assert ca.flag_saturation_outlier(coverages) == []


def test_saturation_outlier_handles_a_camera_that_found_nothing():
    coverages = {'a': _coverage(120, 100, 200), 'b': _coverage(0, 0, 0)}
    assert ca.flag_saturation_outlier(coverages) == ['b']


def test_object_coverage_finds_a_saturated_patch_on_a_desaturated_background():
    img = np.full((480, 640, 3), 200, np.uint8)  # near-grey "table"
    img[100:260, 200:360] = (20, 120, 230)  # BGR, warm hue, high saturation
    cov = ca.object_coverage(img)
    assert abs(cov['fraction'] - (160 * 160) / (640 * 480)) < 0.005, cov
    assert cov['median_saturation'] > ca.DEFAULT_OBJ_MIN_SATURATION
    x, y, w, h = cov['bbox']
    assert abs(w - 160) <= 4 and abs(h - 160) <= 4
    assert cov['min_side_px'] == min(w, h)


def test_object_coverage_default_threshold_rejects_warm_wood_toned_background():
    """Regression for the real 2026-10-05 mis-measurement.

    At the original S>110 threshold, a large warm-but-moderately-saturated region (wood
    table) outvoted the genuinely saturated object and the reported blob was the table --
    with no sign anything was wrong. The default threshold must prefer the object.
    """
    img = np.full((480, 640, 3), 200, np.uint8)
    # Big "wood table" region: warm hue, saturation ~130 -- comfortably over the old 110,
    # matching the real tables measured at 127-132. Kept clear of the frame edge so that
    # this test isolates the *threshold*; border rejection is covered separately.
    img[20:460, 20:430] = (105, 160, 215)
    # Small, genuinely saturated "object".
    img[180:300, 500:620] = (10, 90, 235)
    sat_table = int(cv2.cvtColor(img[21:22, 21:22], cv2.COLOR_BGR2HSV)[0, 0, 1])
    assert 110 < sat_table < ca.DEFAULT_OBJ_MIN_SATURATION, (
        f'fixture invalid: table saturation {sat_table} must sit between the old and new '
        'thresholds for this test to mean anything')

    lenient = ca.object_coverage(img, min_saturation=110)
    assert lenient['bbox'][2] > 400, 'fixture should reproduce the old table-grabbing bug'

    cov = ca.object_coverage(img)  # default threshold
    assert cov['bbox'][0] >= 500, f'default threshold still grabbed the table: {cov}'
    assert abs(cov['bbox'][2] - 120) <= 4 and abs(cov['bbox'][3] - 120) <= 4


def test_object_coverage_reports_zero_when_nothing_is_saturated():
    img = np.full((480, 640, 3), 180, np.uint8)
    cov = ca.object_coverage(img)
    assert cov['fraction'] == 0.0
    assert cov['bbox'] is None


def test_object_coverage_rejects_a_bigger_blob_that_runs_off_the_frame_edge():
    """Regression for the real 2026-10-05 `145522066514` mis-measurement.

    A large warm region of desk/cable shadow ran off the bottom-right edge and outvoted the
    plush, producing a confident 99x175px reading on something that was not the object. The
    object sits on a table mid-frame and is never clipped; the impostors always are.
    """
    img = np.full((480, 640, 3), 200, np.uint8)
    # Impostor: bigger, and deliberately touching the right and bottom edges.
    img[260:480, 460:640] = (30, 110, 215)
    # The real object: smaller, fully interior.
    img[80:220, 240:380] = (20, 110, 230)

    naive = ca.object_coverage(img, reject_border_blobs=False)
    assert naive['bbox'][0] >= 460, 'fixture should reproduce the border-blob bug'

    cov = ca.object_coverage(img)
    assert cov['bbox'][0] == 240 and cov['bbox'][1] == 80, cov
    assert abs(cov['bbox'][2] - 140) <= 4 and abs(cov['bbox'][3] - 140) <= 4


def test_object_coverage_reports_nothing_when_every_blob_touches_the_border():
    # Better to report nothing and fail loudly than to hand back an impostor.
    img = np.full((480, 640, 3), 200, np.uint8)
    img[300:480, 400:640] = (30, 110, 215)
    cov = ca.object_coverage(img)
    assert cov['bbox'] is None and cov['min_side_px'] == 0


def test_object_coverage_picks_the_largest_blob_not_the_first():
    img = np.full((480, 640, 3), 200, np.uint8)
    img[10:50, 10:50] = (20, 120, 230)      # small decoy, encountered first
    img[200:380, 300:480] = (20, 120, 230)  # the real object
    cov = ca.object_coverage(img)
    assert cov['area_px'] > 180 * 180 * 0.9
    assert cov['centroid'][0] > 300


def test_detect_board_tags_reads_a_rendered_tag():
    """End-to-end against the real detector on a synthetic render -- cheap, and it pins the
    dictionary/ID plumbing that a mock would hide."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    canvas = np.full((480, 640), 255, np.uint8)
    canvas[140:340, 220:420] = cv2.aruco.generateImageMarker(aruco_dict, 12, 200)
    found, _ = ca.detect_board_tags(canvas, (10, 11, 12, 13))
    assert list(found) == [12], found
    assert abs(found[12]['edge_px'] - 200) < 6
    assert found[12]['frame_margin_px'] > 100


def test_detect_board_tags_ignores_ids_outside_the_requested_set():
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    canvas = np.full((480, 640), 255, np.uint8)
    canvas[140:340, 220:420] = cv2.aruco.generateImageMarker(aruco_dict, 7, 200)
    found, (raw_ids, _) = ca.detect_board_tags(canvas, (10, 11, 12, 13))
    assert found == {}
    assert 7 in raw_ids, 'the raw detection should still surface the stray tag'


def run_all():
    tests = [obj for name, obj in list(globals().items())
             if name.startswith("test_") and callable(obj)]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
        except Exception as exc:
            failures += 1
            print(f"ERROR {test.__name__}: {exc!r}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
