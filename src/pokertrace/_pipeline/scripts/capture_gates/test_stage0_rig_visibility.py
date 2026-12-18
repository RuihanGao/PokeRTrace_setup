"""Assert-based tests for the Stage 0 rig-visibility gate (repo convention -- no pytest;
run directly: `~/.sam2_venv/bin/python scripts/capture_gates/test_stage0_rig_visibility.py`).

The cases are the ones that actually occurred, not happy paths:

* BrownSandwich (2026-11-09): all three cameras decoded >=2 rig tags, but one pair sat at a
  **3 px** frame margin. The gate must pass it and still surface the margin.
* CheeseBlock (2026-11-09): the saturated-blob object detector returned `bbox: None` with the
  rig held over the object, and the hand-rolled one-off crashed on the unpack. The object
  bbox is incidental here -- the rig tags are the measurement -- so a missing blob must
  degrade to `null`, never raise.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import stage0_rig_visibility as g


def _tag(center, edge=30.0, margin=100.0):
    return {'edge_px': edge, 'center': list(center), 'frame_margin_px': margin}


def test_three_cameras_two_tags_each_passes():
    per_cam = {
        'a': g.score_camera((640, 480), {10: _tag((100, 100))},
                            {0: _tag((300, 200)), 2: _tag((340, 210))}, object_bbox=None),
        'b': g.score_camera((640, 480), {10: _tag((100, 100))},
                            {0: _tag((300, 200)), 1: _tag((340, 210))}, object_bbox=None),
        'c': g.score_camera((640, 480), {10: _tag((100, 100))},
                            {1: _tag((300, 200)), 2: _tag((340, 210))}, object_bbox=None),
    }
    v = g.verdict(per_cam, min_rig_tags=2, min_cameras=2)
    assert v['passed'] is True, v
    assert v['n_cameras_ok'] == 3, v


def test_brownsandwich_three_pixel_margin_passes_but_is_reported():
    """A real accepted case: 2 tags clipping the top edge at 3 px. Usable, zero tolerance."""
    cam = g.score_camera((640, 480), {10: _tag((100, 400))},
                         {1: _tag((300, 19), margin=3.0), 2: _tag((340, 37), margin=21.0)},
                         object_bbox=None)
    assert cam['usable_for_joint_pnp'] is True, cam
    assert cam['min_frame_margin_px'] == 3.0, cam
    assert cam['tight_margin'] is True, cam


def test_one_tag_is_insufficient_for_joint_pnp():
    """One tag is the ~100 %-ambiguous planar case that contaminated every early round."""
    cam = g.score_camera((640, 480), {10: _tag((100, 100))}, {0: _tag((300, 200))},
                         object_bbox=None)
    assert cam['usable_for_joint_pnp'] is False, cam


def test_one_good_camera_fails_overall():
    """Triangulation needs two cameras; one camera with three tags is still not enough."""
    per_cam = {
        'a': g.score_camera((640, 480), {10: _tag((100, 100))},
                            {0: _tag((300, 200)), 1: _tag((320, 205)), 2: _tag((340, 210))},
                            object_bbox=None),
        'b': g.score_camera((640, 480), {10: _tag((100, 100))}, {0: _tag((300, 200))},
                            object_bbox=None),
        'c': g.score_camera((640, 480), {10: _tag((100, 100))}, {}, object_bbox=None),
    }
    v = g.verdict(per_cam, min_rig_tags=2, min_cameras=2)
    assert v['passed'] is False, v
    assert v['n_cameras_ok'] == 1, v


def test_missing_object_blob_does_not_raise():
    """The CheeseBlock crash: object_coverage returns bbox None when the rig occludes the
    object (or the saturation threshold misses the shaded face). Degrade, don't raise."""
    cam = g.score_camera((640, 480), {10: _tag((100, 100), edge=51.2)},
                         {0: _tag((300, 200)), 1: _tag((340, 210))}, object_bbox=None)
    assert cam['object_bbox'] is None, cam
    assert cam['modelled_headroom_mm'] is None, cam
    assert cam['usable_for_joint_pnp'] is True, cam


def test_headroom_uses_board_scale_when_object_is_present():
    """px/mm comes from the board tag edge (calipered 64.0 mm), so headroom is in true mm."""
    cam = g.score_camera((640, 480), {10: _tag((100, 100), edge=64.0)},
                         {0: _tag((300, 200)), 1: _tag((340, 210))},
                         object_bbox=(260, 120, 80, 96))
    assert abs(cam['px_per_mm_at_board'] - 1.0) < 1e-9, cam
    assert abs(cam['modelled_headroom_mm'] - 120.0) < 1e-9, cam


def test_no_board_tags_leaves_scale_unknown_without_raising():
    cam = g.score_camera((640, 480), {}, {0: _tag((300, 200)), 1: _tag((340, 210))},
                         object_bbox=(260, 120, 80, 96))
    assert cam['px_per_mm_at_board'] is None, cam
    assert cam['modelled_headroom_mm'] is None, cam
    assert cam['usable_for_joint_pnp'] is True, cam


def test_zero_rig_tags_reports_no_margin():
    cam = g.score_camera((640, 480), {10: _tag((100, 100))}, {}, object_bbox=None)
    assert cam['n_rig_tags'] == 0, cam
    assert cam['min_frame_margin_px'] is None, cam
    assert cam['tight_margin'] is False, cam


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in fns:
        fn()
        print(f'ok  {fn.__name__}')
    print(f'\n{len(fns)} passed')
