"""Tests for validate_extrinsics_depth.py's geometry.

Capture is not unit-tested (hardware). The geometry is, because a sign or convention slip
here produces finite, plausible-looking numbers rather than an error -- which is exactly
how a wrong extrinsic could be declared the winner.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg
import validate_extrinsics_depth as ved

K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1.0]])


def _rot(rx, ry, rz):
    R, _ = cv2.Rodrigues(np.array([rx, ry, rz], float))
    return R


def _plane_depth(h=480, w=640, z=0.8):
    return np.full((h, w), z, dtype=np.float64)


# ---- backproject ----

def test_backproject_recovers_the_pixel_it_came_from():
    depth = _plane_depth()
    pts = ved.backproject(depth, K, stride=40)
    assert pts.shape[1] == 3 and len(pts) > 0
    u = pts[:, 0] * K[0, 0] / pts[:, 2] + K[0, 2]
    v = pts[:, 1] * K[1, 1] / pts[:, 2] + K[1, 2]
    assert np.allclose(u % 40, 0, atol=1e-6)
    assert np.allclose(v % 40, 0, atol=1e-6)
    assert np.allclose(pts[:, 2], 0.8)


def test_backproject_drops_out_of_range_depth():
    depth = _plane_depth()
    depth[:240, :] = 0.0          # no return
    depth[240:, :320] = 9.0       # absurdly far
    pts = ved.backproject(depth, K, stride=10)
    assert len(pts) > 0
    assert np.all((pts[:, 2] > ved.DEPTH_MIN_M) & (pts[:, 2] < ved.DEPTH_MAX_M))


# ---- transform_points ----

def test_transform_points_uses_the_projects_a_to_b_direction():
    """`a->b` in fitted_extrinsics maps points in B into A, so transform_points must apply
    its INVERSE. Pinned because the reversed version is finite and plausible."""
    R_a_b, t_a_b = _rot(0.2, -0.1, 0.05), np.array([-0.3, 0.05, 0.1])
    pts_a = np.array([[0.0, 0.0, 0.7], [0.1, -0.05, 0.9]])
    got = ved.transform_points(pts_a, R_a_b, t_a_b)
    R_b_a, t_b_a = rg.invert_pose(R_a_b, t_a_b)
    assert np.allclose(got, pts_a @ R_b_a.T + t_b_a)
    # Round-tripping through the inverse extrinsic must return the originals.
    back = ved.transform_points(got, *rg.invert_pose(R_a_b, t_a_b))
    assert np.allclose(back, pts_a, atol=1e-12)


def test_identity_extrinsic_is_a_no_op():
    pts = np.array([[0.05, -0.02, 0.6]])
    got = ved.transform_points(pts, np.eye(3), np.zeros(3))
    assert np.allclose(got, pts)


# ---- depth_agreement ----

def test_perfect_extrinsic_gives_near_zero_error_and_full_inliers():
    depth = _plane_depth(z=0.8)
    pts = ved.backproject(depth, K, stride=20)
    stats = ved.depth_agreement(pts, depth, K)   # same camera, no transform
    assert stats['n'] > 0
    assert stats['median_abs_err_mm'] < 1e-6
    assert stats['inlier_frac'] == 1.0


def test_a_translated_extrinsic_shows_up_as_depth_disagreement():
    depth = _plane_depth(z=0.8)
    pts = ved.backproject(depth, K, stride=20)
    # Pretend the extrinsic is wrong by 5 cm along the viewing axis.
    shifted = pts + np.array([0.0, 0.0, 0.05])
    stats = ved.depth_agreement(shifted, depth, K)
    assert abs(stats['median_abs_err_mm'] - 50.0) < 1.0
    assert stats['inlier_frac'] == 0.0


def test_points_behind_the_camera_are_discarded():
    depth = _plane_depth()
    behind = np.array([[0.0, 0.0, -0.5], [0.01, 0.0, -1.0]])
    assert ved.depth_agreement(behind, depth, K)['n'] == 0


def test_points_projecting_outside_the_image_are_discarded():
    depth = _plane_depth()
    far_off = np.array([[50.0, 50.0, 0.8]])
    assert ved.depth_agreement(far_off, depth, K)['n'] == 0


def test_pixels_without_a_depth_return_are_not_counted_as_agreement():
    depth = _plane_depth(z=0.8)
    holed = depth.copy()
    holed[:, :] = 0.0
    pts = ved.backproject(depth, K, stride=20)
    assert ved.depth_agreement(pts, holed, K)['n'] == 0


def test_inlier_threshold_is_respected():
    depth = _plane_depth(z=0.8)
    pts = ved.backproject(depth, K, stride=20) + np.array([0.0, 0.0, 0.008])
    assert ved.depth_agreement(pts, depth, K, inlier_mm=10.0)['inlier_frac'] == 1.0
    assert ved.depth_agreement(pts, depth, K, inlier_mm=5.0)['inlier_frac'] == 0.0


# ---- score_candidate ----

def test_score_candidate_prefers_the_correct_extrinsic():
    """End-to-end on synthetic data: a correct extrinsic must beat a wrong one on both
    statistics, which is the entire claim this tool makes."""
    serials = ('A', 'B')
    depth = _plane_depth(z=0.8)
    frames = [{'A': depth, 'B': depth}]
    intr = {'A': K, 'B': K}

    good = {'A->B': {'R': np.eye(3).tolist(), 't': [0.0, 0.0, 0.0]}}
    bad = {'A->B': {'R': _rot(0.0, 0.25, 0.0).tolist(), 't': [0.05, 0.0, 0.03]}}

    s_good = ved.score_candidate(frames, good, intr, serials, stride=20)
    s_bad = ved.score_candidate(frames, bad, intr, serials, stride=20)
    assert s_good['A->B']['median_abs_err_mm'] < s_bad['A->B']['median_abs_err_mm']
    assert s_good['A->B']['inlier_frac'] > s_bad['A->B']['inlier_frac']


def test_score_candidate_uses_the_reverse_key_when_only_it_exists():
    """fitted_extrinsics only stores one direction per pair; the other must be derived,
    not silently skipped."""
    serials = ('A', 'B')
    depth = _plane_depth(z=0.8)
    frames = [{'A': depth, 'B': depth}]
    intr = {'A': K, 'B': K}
    ext = {'A->B': {'R': np.eye(3).tolist(), 't': [0.0, 0.0, 0.0]}}
    scored = ved.score_candidate(frames, ext, intr, serials, stride=20)
    assert 'A->B' in scored and 'B->A' in scored


def test_score_candidate_skips_a_frame_missing_a_camera():
    serials = ('A', 'B')
    depth = _plane_depth(z=0.8)
    frames = [{'A': depth, 'B': None}]
    ext = {'A->B': {'R': np.eye(3).tolist(), 't': [0.0, 0.0, 0.0]}}
    assert ved.score_candidate(frames, ext, {'A': K, 'B': K}, serials, stride=20) == {}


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
