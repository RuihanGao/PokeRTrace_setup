"""Tests for place_object_preview.py's pure verdict logic.

Frame capture and the ArUco call itself are not unit-tested (hardware / the real detector,
same convention as check_aim.py and multi_cam_preview.py in this module). The verdict logic
is, because its failure mode is the dangerous one: a check that reads as passing when it was
never actually evaluated.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from place_object_preview import (LEVER_ARM_MM, board_scale_px_per_mm,
                                  camera_placement_verdict, required_object_top_px)

ALL_BOARD = (10, 11, 12, 13)


def _close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def test_required_top_px_scales_with_the_lever_arm():
    # 1 px/mm, no margin -> the line sits exactly one lever arm below the frame top.
    assert _close(required_object_top_px(1.0, margin_mm=0.0), LEVER_ARM_MM)
    assert _close(required_object_top_px(2.0, margin_mm=0.0), 2 * LEVER_ARM_MM)


def test_required_top_px_abstains_without_a_scale():
    assert required_object_top_px(None) is None
    assert required_object_top_px(0.0) is None


def test_board_scale_from_tag_edges():
    tags = {10: {'edge_px': 64.0}, 11: {'edge_px': 32.0}}
    assert _close(board_scale_px_per_mm(tags), 0.75)        # mean 48 px / 64 mm
    assert board_scale_px_per_mm({}) is None


def test_ready_camera_passes():
    v = camera_placement_verdict(ALL_BOARD, (0, 1), object_bbox=(100, 200, 90, 90),
                                 required_top_px=150.0)
    assert v['ok'], v['reasons']
    assert v['reasons'] == [] and v['n_rig_tags'] == 2


def test_one_rig_tag_is_not_enough():
    """One tag is the ~100%-ambiguous planar case -- it must not pass."""
    v = camera_placement_verdict(ALL_BOARD, (0,), (100, 200, 90, 90), 150.0)
    assert not v['ok']
    assert any('rig tag' in r for r in v['reasons']), v['reasons']


def test_missing_board_tag_is_reported():
    v = camera_placement_verdict((10, 11, 12), (0, 1), (100, 200, 90, 90), 150.0)
    assert not v['ok']
    assert '[13]' in v['reasons'][0], v['reasons']


def test_object_high_in_frame_advises_but_does_not_veto_a_measured_pass():
    """The headroom line is modelled from the IN-PLANE board scale, which is not the scale a
    vertical displacement projects at. If the camera demonstrably holds 2 rig tags, the model
    must not overrule it -- it may only warn."""
    v = camera_placement_verdict(ALL_BOARD, (0, 1), object_bbox=(100, 65, 90, 90),
                                 required_top_px=182.0)
    assert v['ok'], v['reasons']
    assert v['reasons'] == []
    assert any('tight above' in a for a in v['advice']), v['advice']
    assert v['object_top_px'] == 65.0


def test_headroom_advice_is_silent_when_unmeasured():
    """No blob or no scale => the headroom arm says nothing, rather than inventing a number."""
    for bbox, req in [(None, 150.0), ((100, 200, 90, 90), None), (None, None)]:
        v = camera_placement_verdict(ALL_BOARD, (0, 1), bbox, req)
        assert v['object_top_px'] is None
        assert v['advice'] == []


def test_rig_tags_outside_the_rig_set_do_not_count():
    """Board tags must never be mistaken for rig tags."""
    v = camera_placement_verdict(ALL_BOARD, (10, 11, 12, 13), (100, 200, 90, 90), 150.0)
    assert v['n_rig_tags'] == 0 and not v['ok']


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
