"""Tests for generate_apriltag_board.py's layout/geometry math and metadata.

The matplotlib rendering itself is not unit-tested, matching generate_checkerboard.py's
precedent in this module -- what matters here is that the printed sheet's geometry agrees
*exactly* with the grid frame G that scripts/scene_mesh/grid_pose.py solves against, since
a silent disagreement between the two is a systematic, invisible registration error.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import generate_apriltag_board as gab


def test_default_layout_is_the_documented_2x2_order():
    layout = gab.tag_layout()
    assert layout["tag_ids"] == [10, 11, 12, 13]
    # Sheet coordinates are y-up with tag 10 at the top-left, so 10/11 share the top row
    # and 12/13 the bottom row -- the "10 11 / 12 13" layout grid_pose.py documents.
    tl = layout["tags"]
    assert tl[10]["row"] == 0 and tl[10]["col"] == 0
    assert tl[11]["row"] == 0 and tl[11]["col"] == 1
    assert tl[12]["row"] == 1 and tl[12]["col"] == 0
    assert tl[13]["row"] == 1 and tl[13]["col"] == 1


def test_pitch_is_gap_plus_tag_size():
    layout = gab.tag_layout(tag_mm=64.0, gap_h_mm=20.0, gap_v_mm=60.0)
    assert math.isclose(layout["pitch_h_mm"], 84.0)
    assert math.isclose(layout["pitch_v_mm"], 124.0)


def test_board_extent_spans_the_outer_tag_edges():
    layout = gab.tag_layout(tag_mm=64.0, gap_h_mm=20.0, gap_v_mm=60.0)
    assert math.isclose(layout["board_w_mm"], 84.0 + 64.0)
    assert math.isclose(layout["board_h_mm"], 124.0 + 64.0)


def test_tags_do_not_overlap_on_the_sheet():
    layout = gab.tag_layout(tag_mm=64.0, gap_h_mm=20.0, gap_v_mm=60.0)
    tags = layout["tags"]
    ids = layout["tag_ids"]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            ax0, ay0 = tags[a]["x0_mm"], tags[a]["y0_mm"]
            bx0, by0 = tags[b]["x0_mm"], tags[b]["y0_mm"]
            size = layout["tag_mm"]
            separated = (abs(ax0 - bx0) >= size) or (abs(ay0 - by0) >= size)
            assert separated, f"tags {a} and {b} overlap on the sheet"


def test_rejects_a_nonpositive_gap():
    # A zero gap makes two tags share a border, which destroys the quiet zone every
    # AprilTag detector needs.
    for bad in (0.0, -5.0):
        try:
            gab.tag_layout(gap_h_mm=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"gap_h_mm={bad} should have been rejected")


def test_rejects_a_square_layout():
    # A square board has 8 distance-preserving corner labellings instead of 4, which is the
    # configuration that produced the 2026-08-25 mirror-flip. Equal gaps are always a
    # mistake on this board; refuse to generate one.
    try:
        gab.tag_layout(gap_h_mm=30.0, gap_v_mm=30.0)
    except ValueError:
        pass
    else:
        raise AssertionError("equal horizontal/vertical gaps should have been rejected")


def test_grid_frame_matches_the_measured_board_axes():
    """The whole point of the metadata block: the sheet we print and the geometry
    grid_pose.build_measured_grid_geometry builds must be the same board.

    Measured on the real board 2026-10-05: in tag 10's recovered frame, +X points LEFT
    across the sheet and +Y points DOWN it. So tag 11 (one column right) is at NEGATIVE x,
    and tag 12 (one row down) at POSITIVE y. Pinned here because the opposite convention
    reprojects at 733-801 px while every single-tag PnP stays sub-pixel -- i.e. the error
    is invisible anywhere except this exact check.
    """
    layout = gab.tag_layout(tag_mm=64.0, gap_h_mm=20.0, gap_v_mm=60.0)
    g = layout["tag_centers_grid_frame_m"]
    assert g[10] == [0.0, 0.0, 0.0]
    assert math.isclose(g[11][0], -0.084) and math.isclose(g[11][1], 0.0)
    assert math.isclose(g[12][0], 0.0) and math.isclose(g[12][1], 0.124)
    assert math.isclose(g[13][0], -0.084) and math.isclose(g[13][1], 0.124)
    assert all(abs(v[2]) < 1e-12 for v in g.values()), "board must be planar in G"


def test_grid_frame_agrees_with_grid_pose_itself():
    """Cross-check against the real grid_pose module rather than a restatement of it."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "scene_mesh"))
    try:
        import numpy as np
        import grid_pose as gp
    except Exception as exc:  # pragma: no cover - environment-dependent import
        print(f"  (skipped: could not import grid_pose: {exc!r})")
        return

    tag_mm, gap_h_mm, gap_v_mm = 64.0, 20.0, 60.0
    layout = gab.tag_layout(tag_mm=tag_mm, gap_h_mm=gap_h_mm, gap_v_mm=gap_v_mm)
    corners = gp.build_measured_grid_geometry(gap_h_m=gap_h_mm / 1000.0,
                                              gap_v_m=gap_v_mm / 1000.0,
                                              tag_size_m=tag_mm / 1000.0)
    for tag_id, expected in layout["tag_centers_grid_frame_m"].items():
        got = np.asarray(corners[tag_id]).mean(axis=0)
        assert np.allclose(got, np.asarray(expected), atol=1e-9), (
            f"tag {tag_id}: generator says {expected}, grid_pose says {got.tolist()}")


def test_metadata_records_everything_needed_to_reconstruct_the_board():
    meta = gab.board_metadata(tag_mm=64.0, gap_h_mm=20.0, gap_v_mm=60.0)
    for key in ("dictionary", "tag_ids", "tag_size_m", "gap_h_m", "gap_v_m",
                "pitch_h_m", "pitch_v_m", "tag_centers_grid_frame_m",
                "grid_frame_x_hat", "grid_frame_y_hat",
                "orientation_marker", "measured_after_printing"):
        assert key in meta, f"metadata missing {key!r}"
    assert meta["dictionary"] == "DICT_APRILTAG_36h11"
    assert math.isclose(meta["tag_size_m"], 0.064)
    # Left deliberately unfilled so a sheet that was never caliper-checked is obvious.
    assert meta["measured_after_printing"] is None


def test_orientation_marker_sits_in_the_tag_10_corner():
    layout = gab.tag_layout()
    marker = layout["orientation_marker"]
    tag10 = layout["tags"][10]
    assert marker["marks_tag_id"] == 10
    # The marker is outside the tag's own footprint (it must never intrude on the quiet
    # zone) but on tag 10's side of the board in both axes.
    assert marker["x_mm"] < tag10["x0_mm"]
    assert marker["y_mm"] > tag10["y0_mm"] + layout["tag_mm"]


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
