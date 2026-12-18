"""Tests for board_extrinsics.py.

Camera capture is not unit-tested (hardware, same convention as bandwidth_check.py), but
`solve_board_pose` IS exercised against the real detector on synthetic renders -- a mock
would hide exactly the corner-ordering/axis-convention class of bug this module exists to
avoid.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'scene_mesh'))

import board_extrinsics as be
import grid_pose as gp
import rig_geometry as rg


def _rot(rx, ry, rz):
    R, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
    return R


# A camera must view the board's PRINTED face. In the grid frame the tags lie in z=0 with
# +Z out of the printed side, so a near-identity camera rotation looks at the board's back
# and renders every tag mirrored -- the detector then finds all four quads and decodes none
# of them. `_facing` composes the 180-degree-about-X flip that puts the printed face toward
# the camera; `_SRC_ROLL` is the matching 180-degree roll of the bitmap's corner order.
# Both were determined empirically (a roll sweep scores 2447 / 181 / 0.33 / 181 px), not
# guessed.
_FLIP_X = np.diag([1.0, -1.0, -1.0])
_SRC_ROLL = 2


def _facing(rx, ry, rz):
    """A camera rotation that looks at the board's printed face."""
    return _rot(rx, ry, rz) @ _FLIP_X


def _render_board(R_cam_G, t_cam_G, K, size=(1600, 1600), tag_px=220):
    """Render the real board geometry as seen from a given camera pose, by warping each
    tag's generated bitmap through its own homography.

    Rendered deliberately large (tags land at ~200px) and warped with INTER_NEAREST: at a
    more realistic ~60px the bilinear resampling blurs the 8x8 bit cells enough that the
    detector finds the quads but cannot decode any of them (9 rejected candidates, 0
    detections). That is a property of this synthetic renderer, not of the real pipeline --
    real captures decode fine at 60px because the optics blur is nothing like a 4x
    downsample of hard-edged synthetic pixels.
    """
    grid = gp.build_measured_grid_geometry()
    canvas = np.full((size[1], size[0]), 255, np.uint8)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    dist = np.zeros((1, 8))
    for tag_id, corners_G in grid.items():
        img = cv2.aruco.generateImageMarker(aruco_dict, int(tag_id), tag_px)
        rvec, _ = cv2.Rodrigues(R_cam_G)
        proj, _ = cv2.projectPoints(np.asarray(corners_G, np.float64), rvec,
                                    t_cam_G.reshape(3, 1), K, dist)
        dst = proj.reshape(-1, 2).astype(np.float32)
        # build_object_points order is TL, TR, BR, BL in the tag's own frame.
        src = np.array([[0, 0], [tag_px - 1, 0], [tag_px - 1, tag_px - 1],
                        [0, tag_px - 1]], np.float32)
        src = np.roll(src, _SRC_ROLL, axis=0)
        H = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(img, H, size, flags=cv2.INTER_NEAREST,
                                     borderValue=255)
        mask = cv2.warpPerspective(np.full_like(img, 255), H, size,
                                   flags=cv2.INTER_NEAREST, borderValue=0)
        canvas[mask > 128] = warped[mask > 128]
    return canvas


K_TEST = np.array([[2000.0, 0, 800.0], [0, 2000.0, 800.0], [0, 0, 1.0]])
DIST_TEST = np.zeros((1, 8))


def _detector():
    return cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters())


# ---- solve_board_pose, against the real detector ----

def test_solve_board_pose_recovers_a_known_pose():
    R_true = _facing(0.25, -0.15, 0.05)
    t_true = np.array([0.02, -0.03, 0.62])
    img = _render_board(R_true, t_true, K_TEST)
    grid = gp.build_measured_grid_geometry()

    got = be.solve_board_pose(img, _detector(), grid, K_TEST, DIST_TEST)
    assert got is not None, 'no board pose solved from a clean synthetic render'
    R, t, err, n_tags = got
    assert n_tags == 4, f'expected all 4 tags, got {n_tags}'
    assert err < 2.0, f'reprojection {err:.2f}px on a synthetic render'
    assert np.allclose(t, t_true, atol=2e-3), f'{t} vs {t_true}'
    ang = rg_angle(R, R_true)
    assert ang < 0.5, f'rotation off by {ang:.3f} deg'


def rg_angle(Ra, Rb):
    from extrinsics_fit import rotation_angle_deg
    return rotation_angle_deg(Ra.T @ Rb)


def test_solve_board_pose_returns_none_when_too_few_tags_visible():
    blank = np.full((900, 900), 255, np.uint8)
    assert be.solve_board_pose(blank, _detector(),
                               gp.build_measured_grid_geometry(),
                               K_TEST, DIST_TEST) is None


def test_solve_board_pose_detects_a_wrong_axis_convention():
    """The regression that motivated this module's existence.

    With the board axes flipped, every single tag still solves sub-pixel on its own but the
    joint 16-corner fit explodes. Pinning it here means a future convention change cannot
    pass silently.
    """
    R_true, t_true = _facing(0.25, -0.15, 0.05), np.array([0.02, -0.03, 0.62])
    img = _render_board(R_true, t_true, K_TEST)
    wrong = gp.build_measured_grid_geometry(x_hat=gp.LEGACY_BOARD_X_HAT,
                                            y_hat=gp.LEGACY_BOARD_Y_HAT)
    got = be.solve_board_pose(img, _detector(), wrong, K_TEST, DIST_TEST)
    assert got is not None
    _, _, err, _ = got
    assert err > 50.0, (f'flipped axes should reproject catastrophically, got {err:.2f}px '
                        '-- if this ever passes, the two conventions are not distinguishable')


# ---- relative_pose_from_board ----

def test_relative_pose_matches_the_rig_composition_convention():
    """T_a_b must mean the same thing here as in rig_geometry.relative_camera_pose, or the
    output file is silently incompatible with everything downstream."""
    R_a, t_a = _rot(0.1, 0.2, -0.05), np.array([0.01, 0.02, 0.55])
    R_b, t_b = _rot(-0.2, 0.35, 0.1), np.array([-0.08, 0.04, 0.62])
    got_R, got_t = be.relative_pose_from_board((R_a, t_a), (R_b, t_b))
    exp_R, exp_t = rg.relative_camera_pose(R_a, t_a, R_b, t_b)
    assert np.allclose(got_R, exp_R, atol=1e-12)
    assert np.allclose(got_t, exp_t, atol=1e-12)


def test_relative_pose_of_a_camera_with_itself_is_identity():
    R, t = _rot(0.3, -0.1, 0.2), np.array([0.05, -0.02, 0.6])
    got_R, got_t = be.relative_pose_from_board((R, t), (R, t))
    assert np.allclose(got_R, np.eye(3), atol=1e-12)
    assert np.allclose(got_t, 0.0, atol=1e-12)


# ---- collect_pair_samples ----

SER = ('A', 'B', 'C')


def _entry(R, t, err=0.5, n=4):
    return (R, t, err, n)


def test_collect_pair_samples_keeps_only_frames_where_both_cameras_solved():
    R, t = np.eye(3), np.zeros(3)
    frames = [{'A': _entry(R, t), 'B': _entry(R, t), 'C': None},
              {'A': _entry(R, t), 'B': None, 'C': _entry(R, t)}]
    s = be.collect_pair_samples(frames, SER)
    assert len(s[('A', 'B')]) == 1
    assert len(s[('A', 'C')]) == 1
    assert len(s[('B', 'C')]) == 0


def test_collect_pair_samples_drops_a_camera_whose_board_fit_is_poor():
    R, t = np.eye(3), np.zeros(3)
    frames = [{'A': _entry(R, t, err=0.4), 'B': _entry(R, t, err=99.0), 'C': _entry(R, t)}]
    s = be.collect_pair_samples(frames, SER, max_reproj_px=3.0)
    assert len(s[('A', 'B')]) == 0, 'a 99px board fit must not contribute a sample'
    assert len(s[('A', 'C')]) == 1


def test_collect_pair_samples_recovers_the_true_relative_pose():
    R_a, t_a = _rot(0.1, 0.2, -0.05), np.array([0.01, 0.02, 0.55])
    R_b, t_b = _rot(-0.2, 0.35, 0.1), np.array([-0.08, 0.04, 0.62])
    s = be.collect_pair_samples([{'A': _entry(R_a, t_a), 'B': _entry(R_b, t_b), 'C': None}],
                                SER)
    got_R, got_t = s[('A', 'B')][0]
    exp_R, exp_t = rg.relative_camera_pose(R_a, t_a, R_b, t_b)
    assert np.allclose(got_R, exp_R) and np.allclose(got_t, exp_t)


# ---- fit_pairs ----

def test_fit_pairs_averages_to_the_true_pose_and_reports_counts():
    R_true, t_true = _rot(0.05, -0.1, 0.02), np.array([-0.3, 0.05, 0.1])
    rng = np.random.RandomState(0)
    samples = {('A', 'B'): []}
    for _ in range(60):
        noise = _rot(*(rng.normal(0, 0.002, 3)))
        samples[('A', 'B')].append((R_true @ noise, t_true + rng.normal(0, 0.001, 3)))
    out = be.fit_pairs(samples)
    key = 'A->B'
    assert out[key]['n_total'] == 60
    assert np.allclose(np.asarray(out[key]['t']), t_true, atol=1e-3)
    assert rg_angle(np.asarray(out[key]['R']), R_true) < 0.5


def test_fit_pairs_robustly_rejects_an_injected_outlier():
    R_true, t_true = np.eye(3), np.array([-0.3, 0.0, 0.0])
    samples = {('A', 'B'): [(R_true, t_true) for _ in range(40)]}
    samples[('A', 'B')].append((_rot(1.2, 0.4, -0.9), np.array([0.9, -0.7, 0.5])))
    out = be.fit_pairs(samples)['A->B']
    assert out['n_samples'] < out['n_total'], 'the outlier should have been trimmed'
    assert np.allclose(np.asarray(out['t']), t_true, atol=1e-6)


def test_fit_pairs_skips_a_pair_with_no_samples():
    assert be.fit_pairs({('A', 'B'): []}) == {}


def test_fit_pairs_output_schema_matches_compute_extrinsics():
    """Downstream (rig_fusion.parse_fitted_extrinsics) reads 'R' and 't' keyed 'a->b'."""
    out = be.fit_pairs({('A', 'B'): [(np.eye(3), np.zeros(3))]})
    assert 'A->B' in out
    assert set(('R', 't')).issubset(out['A->B'])
    assert np.asarray(out['A->B']['R']).shape == (3, 3)
    assert len(out['A->B']['t']) == 3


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
