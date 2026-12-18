"""Tests for workspace_overlap.py's polygon and projection geometry."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import workspace_overlap as wo

K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1.0]])
W, H = 640, 480


def _square(cx, cy, half):
    return wo.ensure_ccw([(cx - half, cy - half), (cx + half, cy - half),
                          (cx + half, cy + half), (cx - half, cy + half)])


# ---- polygon helpers ----

def test_area_of_a_unit_square():
    assert abs(wo.polygon_area(_square(0, 0, 0.5)) - 1.0) < 1e-12


def test_area_is_orientation_independent():
    poly = _square(0, 0, 0.5)
    assert abs(wo.polygon_area(poly) - wo.polygon_area(poly[::-1])) < 1e-12


def test_ensure_ccw_flips_a_clockwise_polygon():
    cw = [(0, 0), (0, 1), (1, 1), (1, 0)]
    out = np.asarray(wo.ensure_ccw(cw))
    x, y = out[:, 0], out[:, 1]
    assert np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) > 0


def test_identical_squares_clip_to_themselves():
    sq = _square(0, 0, 0.5)
    assert abs(wo.polygon_area(wo.clip_convex(sq, sq)) - 1.0) < 1e-9


def test_half_offset_squares_clip_to_half_area():
    a = _square(0.0, 0.0, 0.5)
    b = _square(0.5, 0.0, 0.5)
    assert abs(wo.polygon_area(wo.clip_convex(a, b)) - 0.5) < 1e-9


def test_quarter_overlap():
    a = _square(0.0, 0.0, 0.5)
    b = _square(0.5, 0.5, 0.5)
    assert abs(wo.polygon_area(wo.clip_convex(a, b)) - 0.25) < 1e-9


def test_disjoint_squares_clip_to_nothing():
    a = _square(0.0, 0.0, 0.5)
    b = _square(5.0, 0.0, 0.5)
    assert wo.polygon_area(wo.clip_convex(a, b)) == 0.0


def test_a_smaller_square_inside_a_larger_one_survives_whole():
    big = _square(0, 0, 1.0)
    small = _square(0, 0, 0.25)
    assert abs(wo.polygon_area(wo.clip_convex(small, big)) - 0.25) < 1e-9


# ---- footprint projection ----

def _looking_straight_down(height):
    """Camera `height` above the plane, optical axis along -z of the tag frame."""
    # Camera axes in tag frame: x right, y "down" the table, z toward the table (-z_tag).
    R = np.array([[1.0, 0.0, 0.0],
                  [0.0, -1.0, 0.0],
                  [0.0, 0.0, -1.0]])
    centre = np.array([0.0, 0.0, height])
    t = -R @ centre
    return R, t


def test_nadir_footprint_matches_the_pinhole_prediction():
    """A camera looking straight down from h sees a rectangle of exactly
    (W/fx)*h by (H/fy)*h on the plane."""
    h = 0.6
    R, t = _looking_straight_down(h)
    fp = np.asarray(wo.footprint_on_plane(R, t, K, W, H))
    width = fp[:, 0].max() - fp[:, 0].min()
    height = fp[:, 1].max() - fp[:, 1].min()
    assert abs(width - (W - 1) / K[0, 0] * h) < 1e-6, width
    assert abs(height - (H - 1) / K[1, 1] * h) < 1e-6, height


def test_footprint_area_scales_with_the_square_of_height():
    """The basis for 'raising the cameras enlarges the shared workspace'."""
    a = wo.polygon_area(wo.footprint_on_plane(*_looking_straight_down(0.5), K, W, H))
    b = wo.polygon_area(wo.footprint_on_plane(*_looking_straight_down(1.0), K, W, H))
    assert abs(b / a - 4.0) < 1e-6, b / a


def test_an_oblique_camera_still_yields_a_bounded_footprint():
    """Regression: a tilted camera whose upper rays pass the horizon must still produce a
    footprint. Returning None here previously dropped the most oblique cameras and made a
    three-camera overlap silently report a one-camera area."""
    rot, _ = cv2.Rodrigues(np.array([np.radians(55.0), 0.0, 0.0]))
    R = rot @ np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    centre = np.array([0.0, 0.5, 0.55])
    fp = wo.footprint_on_plane(R, -R @ centre, K, W, H, max_range_m=2.5)
    assert fp is not None and len(fp) >= 3
    pts = np.asarray(fp)
    assert np.all(np.linalg.norm(pts - centre[:2], axis=1) <= 2.6), 'not bounded by range'
    assert wo.polygon_area(fp) > 0.0


def test_max_range_bounds_how_far_the_footprint_can_reach():
    rot, _ = cv2.Rodrigues(np.array([np.radians(60.0), 0.0, 0.0]))
    R = rot @ np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    centre = np.array([0.0, 0.0, 0.55])
    near = wo.polygon_area(wo.footprint_on_plane(R, -R @ centre, K, W, H, max_range_m=1.0))
    far = wo.polygon_area(wo.footprint_on_plane(R, -R @ centre, K, W, H, max_range_m=3.0))
    assert far > near, 'a longer range must admit more table'


def test_camera_metrics_for_a_known_nadir_pose():
    R, t = _looking_straight_down(0.55)
    m = wo.camera_metrics(R, t)
    assert abs(m['height_m'] - 0.55) < 1e-12
    assert m['lateral_m'] < 1e-12
    assert abs(m['standoff_m'] - 0.55) < 1e-12
    assert m['tilt_deg'] < 1e-9


def test_camera_metrics_tilt_for_an_oblique_pose():
    rot, _ = cv2.Rodrigues(np.array([np.radians(30.0), 0.0, 0.0]))
    R = rot @ np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    centre = np.array([0.0, 0.3, 0.55])
    m = wo.camera_metrics(R, -R @ centre)
    assert abs(m['tilt_deg'] - 30.0) < 1e-6, m['tilt_deg']
    assert abs(m['height_m'] - 0.55) < 1e-12


# ---- overlap_of ----

def test_overlap_of_three_identical_footprints_is_one_of_them():
    sq = _square(0, 0, 0.5)
    poly, area = wo.overlap_of({'a': sq, 'b': sq, 'c': sq})
    assert abs(area - 1.0) < 1e-9


def test_overlap_of_three_staggered_footprints_is_the_common_core():
    fps = {'a': _square(0.0, 0.0, 0.5),
           'b': _square(0.25, 0.0, 0.5),
           'c': _square(0.25, 0.25, 0.5)}
    poly, area = wo.overlap_of(fps)
    # Common region is x in [-0.25, 0.5], y in [-0.25, 0.5] -> 0.75 * 0.75
    assert abs(area - 0.5625) < 1e-9


def test_overlap_is_empty_when_one_camera_looks_elsewhere():
    fps = {'a': _square(0, 0, 0.5), 'b': _square(0, 0, 0.5), 'c': _square(9, 9, 0.5)}
    assert wo.overlap_of(fps)[1] == 0.0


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
