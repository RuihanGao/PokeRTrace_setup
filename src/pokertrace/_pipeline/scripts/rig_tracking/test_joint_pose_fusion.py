"""Assert-based tests for joint_pose_fusion.py (Phase 7, 2026-08-24) -- per
_doc/multicamera_apriltag_pose_fusion_and_smoothing.md Section 1: one SE(3)
reprojection-error solve per timestamp over ALL visible cameras/tags/corners at
once, instead of solving each camera's pose independently and averaging pose
matrices. No pytest in this env: run directly
`python3 scripts/rig_tracking/test_joint_pose_fusion.py`."""
import cv2
import numpy as np

import extrinsics_fit as ef
import rig_geometry as rg
from joint_pose_fusion import (apply_left_perturbation, apply_right_perturbation, se3_exp, se3_log,
                                so3_exp, so3_log, so3_left_jacobian, so3_left_jacobian_inverse,
                                solve_joint_multi_camera_pose)
from multi_tag_pnp import build_rig_frame_object_points

CAMERA_MATRIX = np.array([
    [600.0, 0.0, 320.0],
    [0.0, 600.0, 240.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
DIST_COEFFS = np.zeros(5)
TAG_SIZE = 0.018


def assert_close(a, b, tol=1e-3, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def test_so3_exp_matches_rodrigues():
    phi = np.array([0.3, -0.2, 0.15])
    R_expected, _ = cv2.Rodrigues(phi)
    assert_close(so3_exp(phi), R_expected, tol=1e-8, msg="so3_exp vs cv2.Rodrigues")


def test_se3_exp_pure_translation_is_identity_rotation_plus_rho():
    xi = np.array([0.1, -0.05, 0.2, 0.0, 0.0, 0.0])  # rho, phi=0
    R, t = se3_exp(xi)
    assert_close(R, np.eye(3), tol=1e-12, msg="pure-translation exp should have identity rotation")
    assert_close(t, xi[:3], tol=1e-12, msg="pure-translation exp: t should equal rho when phi=0")


def test_se3_exp_pure_rotation_matches_so3_exp():
    xi = np.array([0.0, 0.0, 0.0, 0.3, -0.2, 0.15])
    R, t = se3_exp(xi)
    assert_close(R, so3_exp(xi[3:]), tol=1e-10, msg="pure-rotation exp rotation part")
    assert_close(t, np.zeros(3), tol=1e-10, msg="pure-rotation exp: t should be 0 when rho=0")


def test_apply_left_perturbation_composes_on_the_left():
    R0, _ = cv2.Rodrigues(np.array([0.2, 0.1, -0.1]))
    t0 = np.array([0.1, 0.2, 0.5])
    xi = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.05])
    R1, t1 = apply_left_perturbation(R0, t0, xi)
    R_delta, t_delta = se3_exp(xi)
    assert_close(R1, R_delta @ R0, tol=1e-10, msg="R composition should be left-multiplication")
    assert_close(t1, R_delta @ t0 + t_delta, tol=1e-10, msg="t composition should match left SE3 action")


def test_so3_log_inverts_so3_exp():
    for phi in [np.array([0.3, -0.2, 0.15]), np.array([1.2, 0.4, -0.9]), np.array([1e-9, 0.0, 0.0])]:
        R = so3_exp(phi)
        recovered = so3_log(R)
        assert_close(so3_exp(recovered), R, tol=1e-8, msg=f"so3_exp(so3_log(R)) should reproduce R for phi={phi}")


def test_so3_left_jacobian_inverse_is_actual_inverse():
    for phi in [np.array([0.3, -0.2, 0.15]), np.array([1.5, -1.0, 0.5]), np.array([1e-9, 0.0, 0.0])]:
        J = so3_left_jacobian(phi)
        J_inv = so3_left_jacobian_inverse(phi)
        assert_close(J @ J_inv, np.eye(3), tol=1e-8, msg=f"J_l @ J_l_inv should be I for phi={phi}")


def test_se3_log_inverts_se3_exp():
    for xi in [np.array([0.1, -0.05, 0.2, 0.3, -0.2, 0.15]),
               np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
               np.array([0.02, 0.0, -0.01, 1e-9, 0.0, 0.0])]:
        R, t = se3_exp(xi)
        recovered = se3_log(R, t)
        R2, t2 = se3_exp(recovered)
        assert_close(R2, R, tol=1e-8, msg=f"se3_exp(se3_log(...)) rotation for xi={xi}")
        assert_close(t2, t, tol=1e-8, msg=f"se3_exp(se3_log(...)) translation for xi={xi}")


def test_apply_right_perturbation_composes_on_the_right():
    R0, _ = cv2.Rodrigues(np.array([0.2, 0.1, -0.1]))
    t0 = np.array([0.1, 0.2, 0.5])
    xi = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.05])
    R1, t1 = apply_right_perturbation(R0, t0, xi)
    R_delta, t_delta = se3_exp(xi)
    assert_close(R1, R0 @ R_delta, tol=1e-10, msg="R composition should be right-multiplication")
    assert_close(t1, t0 + R0 @ t_delta, tol=1e-10, msg="t composition should match right SE3 action")


def test_apply_right_perturbation_rotation_only_does_not_move_far_from_origin_translation():
    # The whole point of the right (body-frame) convention: a pure-rotation
    # correction (rho=0) must leave t completely unchanged, regardless of how
    # far t is from the origin -- unlike the left convention, where
    # R_delta @ t_pred moves a distant point substantially even for a tiny
    # rotation (the "lever-arm" effect this convention exists to avoid).
    R0 = np.eye(3)
    t0 = np.array([0.16, -0.11, 0.68])  # far from the origin, ~0.7m
    xi = np.array([0.0, 0.0, 0.0, np.radians(4.5), 0.0, 0.0])  # rotation only
    _, t1 = apply_right_perturbation(R0, t0, xi)
    assert_close(t1, t0, tol=1e-12, msg="pure rotation correction must not move t at all")


def _make_camera_setup():
    world_transforms = {
        'camA': (np.eye(3), np.zeros(3)),
        'camB': (cv2.Rodrigues(np.array([0.0, 0.3, 0.0]))[0], np.array([0.3, 0.0, 0.1])),
        'camC': (cv2.Rodrigues(np.array([0.1, -0.4, 0.05]))[0], np.array([-0.2, 0.1, 0.05])),
    }
    camera_matrices = {s: CAMERA_MATRIX for s in world_transforms}
    dist_coeffs_by_cam = {s: DIST_COEFFS for s in world_transforms}
    return world_transforms, camera_matrices, dist_coeffs_by_cam


def _project_observation(serial, tag_id, tag_to_rig, R_wf, t_wf, world_transforms, camera_matrix,
                          dist_coeffs):
    rig_pts = build_rig_frame_object_points([tag_id], TAG_SIZE, tag_to_rig)[tag_id]
    world_pts = (R_wf @ rig_pts.T).T + t_wf
    R_world_cam, t_world_cam = world_transforms[serial]
    R_cam_world, t_cam_world = rg.invert_pose(R_world_cam, t_world_cam)
    cam_pts = (R_cam_world @ world_pts.T).T + t_cam_world
    image_pts, _ = cv2.projectPoints(cam_pts, np.zeros(3), np.zeros(3), camera_matrix, dist_coeffs)
    return image_pts.reshape(4, 2).astype(np.float32)


def test_solve_joint_multi_camera_pose_recovers_ground_truth_from_perturbed_init():
    tag_to_rig = rg.build_tag_to_rig_transforms()
    world_transforms, camera_matrices, dist_coeffs_by_cam = _make_camera_setup()

    R_wf_true, _ = cv2.Rodrigues(np.array([0.2, -0.1, 0.3]))
    t_wf_true = np.array([0.05, -0.1, 0.6])

    observations = []
    for serial, tag_ids in [('camA', [0, 1]), ('camB', [1, 2]), ('camC', [0, 2])]:
        for tag_id in tag_ids:
            image_points = _project_observation(serial, tag_id, tag_to_rig, R_wf_true, t_wf_true,
                                                  world_transforms, camera_matrices[serial],
                                                  dist_coeffs_by_cam[serial])
            observations.append({'serial': serial, 'tag_id': tag_id, 'image_points': image_points})

    # Perturbed initial guess, not the ground truth.
    R_init, _ = cv2.Rodrigues(np.array([0.25, -0.05, 0.35]))
    t_init = t_wf_true + np.array([0.02, -0.03, 0.01])

    R_fit, t_fit, info = solve_joint_multi_camera_pose(
        observations, world_transforms, tag_to_rig, TAG_SIZE, camera_matrices, dist_coeffs_by_cam,
        R_init, t_init)

    assert_close(R_fit, R_wf_true, tol=1e-4, msg="recovered rotation")
    assert_close(t_fit, t_wf_true, tol=1e-4, msg="recovered translation")
    assert info['final_rms_px'] < 1e-2, f"noiseless data should fit near-exactly: {info['final_rms_px']}"
    assert info['num_observations'] == 6 * 4


def test_solve_joint_multi_camera_pose_downweights_one_bad_tag_corner_set():
    tag_to_rig = rg.build_tag_to_rig_transforms()
    world_transforms, camera_matrices, dist_coeffs_by_cam = _make_camera_setup()

    R_wf_true, _ = cv2.Rodrigues(np.array([0.1, 0.05, -0.2]))
    t_wf_true = np.array([0.0, 0.0, 0.55])

    observations = []
    for serial, tag_ids in [('camA', [0, 1]), ('camB', [1, 2]), ('camC', [0, 2])]:
        for tag_id in tag_ids:
            image_points = _project_observation(serial, tag_id, tag_to_rig, R_wf_true, t_wf_true,
                                                  world_transforms, camera_matrices[serial],
                                                  dist_coeffs_by_cam[serial])
            observations.append({'serial': serial, 'tag_id': tag_id, 'image_points': image_points})

    # Corrupt one (camera, tag) observation with a large, obviously-wrong corner shift --
    # simulating a bad detection/mismatched correspondence.
    observations[2]['image_points'] = observations[2]['image_points'] + np.array([80.0, -60.0])

    R_fit, t_fit, info = solve_joint_multi_camera_pose(
        observations, world_transforms, tag_to_rig, TAG_SIZE, camera_matrices, dist_coeffs_by_cam,
        R_wf_true, t_wf_true)

    rot_err_deg = ef.rotation_angle_deg(R_fit.T @ R_wf_true)
    trans_err_mm = float(np.linalg.norm(t_fit - t_wf_true)) * 1000.0
    assert rot_err_deg < 2.0, f"robust solve should resist one bad tag observation: {rot_err_deg} deg"
    assert trans_err_mm < 5.0, f"robust solve should resist one bad tag observation: {trans_err_mm} mm"
    assert info['corner_weights'][2] < 0.1, \
        f"the corrupted observation's corners should be heavily downweighted: {info['corner_weights'][2]}"


def test_solve_joint_multi_camera_pose_single_observation_converges_to_nearer_initial_guess():
    # The classic single-tag/single-camera planar-PnP ambiguity: with only one
    # (camera, tag) pair visible, 2 candidate poses fit the corners almost
    # equally well. Warm-starting from a previous frame's pose (the doc's
    # recommended init strategy) should pick out whichever is temporally
    # consistent, replacing the discrete flip-repair logic with the optimizer's
    # own basin of attraction.
    tag_to_rig = rg.build_tag_to_rig_transforms()
    world_transforms, camera_matrices, dist_coeffs_by_cam = _make_camera_setup()

    # Near-fronto-parallel single-tag view -- ambiguous from one observation alone.
    R_wf_true, _ = cv2.Rodrigues(np.array([0.05, 0.02, 0.0]))
    t_wf_true = np.array([0.0, 0.0, 0.5])
    image_points = _project_observation('camA', 0, tag_to_rig, R_wf_true, t_wf_true,
                                         world_transforms, camera_matrices['camA'],
                                         dist_coeffs_by_cam['camA'])
    observations = [{'serial': 'camA', 'tag_id': 0, 'image_points': image_points}]

    # Initial guess close to ground truth -- should converge back to it, not to the
    # ~180-degree-flipped alternate solution.
    R_init, _ = cv2.Rodrigues(np.array([0.08, 0.01, 0.01]))
    t_init = t_wf_true + np.array([0.005, -0.005, 0.0])

    R_fit, t_fit, info = solve_joint_multi_camera_pose(
        observations, world_transforms, tag_to_rig, TAG_SIZE, camera_matrices, dist_coeffs_by_cam,
        R_init, t_init)

    assert_close(R_fit, R_wf_true, tol=1e-3, msg="should converge to the nearby true pose")
    assert_close(t_fit, t_wf_true, tol=1e-3, msg="should converge to the nearby true pose")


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
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
