"""Tests for compare_aim.py's shift computation and verdict logic.

Image loading / the detector call are not unit-tested (same convention as check_aim.py).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import compare_aim as cmp_aim


def _tags(centers):
    return {int(i): {'edge_px': 50.0, 'center': list(c), 'frame_margin_px': 60.0}
            for i, c in centers.items()}


def test_identical_stills_report_zero_shift():
    tags = _tags({10: (100, 100), 11: (200, 100), 12: (100, 220), 13: (200, 220)})
    c = cmp_aim.tag_center_shifts(tags, tags)
    assert set(c['shifts_px']) == {10, 11, 12, 13}
    assert all(v == 0.0 for v in c['shifts_px'].values())
    assert cmp_aim.summarize_shift(c)['moved'] is False


def test_shift_is_euclidean_distance_between_centers():
    ref = _tags({10: (100.0, 100.0)})
    cur = _tags({10: (103.0, 104.0)})  # 3-4-5 triangle
    c = cmp_aim.tag_center_shifts(ref, cur)
    assert abs(c['shifts_px'][10] - 5.0) < 1e-9


def test_subpixel_jitter_is_not_called_a_move():
    ref = _tags({10: (100.0, 100.0), 11: (200.0, 100.0)})
    cur = _tags({10: (100.3, 100.2), 11: (199.8, 100.1)})
    assert cmp_aim.summarize_shift(cmp_aim.tag_center_shifts(ref, cur))['moved'] is False


def test_a_real_nudge_is_flagged_with_the_worst_tag_named():
    ref = _tags({10: (100.0, 100.0), 11: (200.0, 100.0)})
    cur = _tags({10: (100.2, 100.0), 11: (212.0, 100.0)})
    s = cmp_aim.summarize_shift(cmp_aim.tag_center_shifts(ref, cur))
    assert s['moved'] is True
    assert abs(s['max_px'] - 12.0) < 1e-9
    assert any('tag 11' in r for r in s['reasons'])


def test_verdict_uses_max_not_median_so_one_moved_tag_cannot_hide():
    # Three tags rock-steady, one badly off: the median is ~0 but the camera did move.
    ref = _tags({10: (100, 100), 11: (200, 100), 12: (100, 220), 13: (200, 220)})
    cur = _tags({10: (100, 100), 11: (200, 100), 12: (100, 220), 13: (240, 220)})
    s = cmp_aim.summarize_shift(cmp_aim.tag_center_shifts(ref, cur))
    assert s['median_px'] < 1.0
    assert s['moved'] is True


def test_a_tag_that_stopped_being_detected_is_itself_evidence():
    ref = _tags({10: (100, 100), 11: (200, 100)})
    cur = _tags({10: (100, 100)})
    c = cmp_aim.tag_center_shifts(ref, cur)
    assert c['only_in_reference'] == [11]
    s = cmp_aim.summarize_shift(c)
    assert s['moved'] is True
    assert any('detected before but not now' in r for r in s['reasons'])


def test_a_newly_detected_tag_is_also_reported():
    ref = _tags({10: (100, 100)})
    cur = _tags({10: (100, 100), 13: (200, 220)})
    c = cmp_aim.tag_center_shifts(ref, cur)
    assert c['only_in_current'] == [13]
    assert cmp_aim.summarize_shift(c)['moved'] is True


def test_no_overlap_at_all_is_reported_rather_than_silently_passing():
    s = cmp_aim.summarize_shift(cmp_aim.tag_center_shifts(_tags({10: (1, 1)}),
                                                          _tags({13: (2, 2)})))
    assert s['moved'] is True
    assert s['median_px'] is None
    assert any('cannot compare' in r for r in s['reasons'])


def test_tolerance_is_configurable():
    ref = _tags({10: (100.0, 100.0)})
    cur = _tags({10: (104.0, 100.0)})
    c = cmp_aim.tag_center_shifts(ref, cur)
    assert cmp_aim.summarize_shift(c, max_shift_px=2.0)['moved'] is True
    assert cmp_aim.summarize_shift(c, max_shift_px=6.0)['moved'] is False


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
