"""Phase 7 (2026-08-24): joint multi-camera / multi-tag reprojection-error pose
fusion, per _doc/multicamera_apriltag_pose_fusion_and_smoothing.md Section 1.

Supersedes offline_refusion.py's earlier approach of solving each camera's pose
independently (via multi_tag_pnp's joint-tag PnP) and then averaging the
resulting SE(3) pose matrices across cameras -- per the doc, that throws away
information a true joint solve keeps ("use all visible tag corners directly
rather than averaging tag pose matrices"). Instead, at each timestamp, ALL
visible (camera, tag, corner) observations are combined into ONE robust
reprojection-error optimization over a single 6-DOF rig-frame pose
T_{world<-rig}, following the doc's recommended structure:

  - SE(3) pose parameterized via a left Lie-algebra perturbation
    (T <- Exp(xi) . T, xi in R^6), not a raw 4x4 matrix or Euler angles.
  - Robust (Cauchy) loss on a per-corner basis, via iteratively-reweighted least
    squares (IRLS): outlier corners are downweighted, approaching zero weight
    for grossly wrong ones (see `_robust_weights` for why Cauchy, not Huber).
  - Initialize from the previous timestamp's solved pose when available, else
    from a supplied fallback (offline_refusion.py seeds this with the best
    individual per-camera tag-PnP estimate transformed into world coordinates,
    exactly the doc's stated fallback).
"""
import numpy as np


def skew(v):
    v = np.asarray(v, dtype=float)
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def so3_exp(phi):
    """SO(3) exponential map (Rodrigues' formula): rotation vector -> R."""
    phi = np.asarray(phi, dtype=float)
    theta = np.linalg.norm(phi)
    if theta < 1e-8:
        return np.eye(3) + skew(phi)
    axis = phi / theta
    K = skew(axis)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def so3_left_jacobian(phi):
    """SO(3) left Jacobian J_l(phi), used by the SE(3) exponential map to couple
    the translation part of a twist to its rotation part (Barfoot, "State
    Estimation for Robotics", eq. 7.86 in the axis-angle form used here)."""
    phi = np.asarray(phi, dtype=float)
    theta = np.linalg.norm(phi)
    if theta < 1e-8:
        return np.eye(3) + 0.5 * skew(phi)
    axis = phi / theta
    K = skew(axis)
    return (np.eye(3)
            + ((1.0 - np.cos(theta)) / theta) * K
            + (1.0 - np.sin(theta) / theta) * (K @ K))


def vee(M):
    """Inverse of skew(): a skew-symmetric 3x3 matrix -> its generating 3-vector."""
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


def so3_log(R):
    """SO(3) logarithm map: R -> rotation vector phi (inverse of so3_exp)."""
    R = np.asarray(R, dtype=float)
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-8:
        return vee((R - R.T) / 2.0)
    return theta / (2.0 * np.sin(theta)) * vee(R - R.T)


def so3_left_jacobian_inverse(phi):
    """Inverse of so3_left_jacobian (Sola, "A micro Lie theory...", eq. 146, in
    the axis-angle form used throughout this module)."""
    phi = np.asarray(phi, dtype=float)
    theta = np.linalg.norm(phi)
    if theta < 1e-8:
        return np.eye(3) - 0.5 * skew(phi)
    axis = phi / theta
    K = skew(axis)
    coeff = 1.0 - (theta / 2.0) / np.tan(theta / 2.0)
    return np.eye(3) - (theta / 2.0) * K + coeff * (K @ K)


def se3_log(R, t):
    """SE(3) logarithm map (inverse of se3_exp): (R, t) -> twist xi = [rho, phi]."""
    phi = so3_log(R)
    rho = so3_left_jacobian_inverse(phi) @ t
    return np.concatenate([rho, phi])


def se3_exp(xi):
    """SE(3) exponential map: twist xi = [rho(3), phi(3)] -> (R, t), such that
    the resulting 4x4 homogeneous transform is exp(xi^), the standard Lie-group
    exponential (translation coupled to rotation via the left Jacobian, not a
    naive independent [R=Rodrigues(phi), t=rho])."""
    xi = np.asarray(xi, dtype=float)
    rho, phi = xi[:3], xi[3:]
    R = so3_exp(phi)
    t = so3_left_jacobian(phi) @ rho
    return R, t


def apply_left_perturbation(R, t, xi):
    """T <- Exp(xi) . T -- the doc's prescribed SE(3) update rule.

    Note: a LEFT perturbation composes the rotation correction about the
    WORLD origin, so `R_delta @ t` moves `t` by an amount proportional to
    ||t|| for any nonzero rotation correction -- fine for spatial-fusion
    optimization (joint_pose_fusion's own use), but a lever-arm hazard for a
    Kalman filter's error state when t is far from the origin (see
    apply_right_perturbation, used by se3_kalman.py for exactly that reason).
    """
    R_delta, t_delta = se3_exp(xi)
    return R_delta @ R, R_delta @ t + t_delta


def apply_right_perturbation(R, t, xi):
    """T <- T . Exp(xi) -- a body-frame (right) SE(3) perturbation. Unlike
    apply_left_perturbation, a pure-rotation correction (xi's rho part zero)
    leaves t completely unchanged: t_new = t + R @ t_delta, and t_delta =
    so3_left_jacobian(phi) @ rho is exactly zero when rho=0, for any phi. Used
    by se3_kalman.py so that rotation measurement noise cannot leak into the
    translation estimate through the pose-correction step itself, regardless
    of how far the tracked point is from the world origin.
    """
    R_delta, t_delta = se3_exp(xi)
    return R @ R_delta, t + R @ t_delta


def _invert_pose(R, t):
    R_inv = R.T
    return R_inv, -R_inv @ t


def _robust_weights(residual_norms, scale_px):
    """IRLS weight per residual vector (e.g. per 2D corner), Cauchy/Lorentzian
    M-estimator: w(r) = 1 / (1 + (r/scale)^2).

    Chosen over Huber (weight = min(1, scale/r), only ever *bounded*, never
    reaching zero) specifically because Huber's influence saturates rather than
    vanishing: a grossly wrong correspondence (tens of px off) still exerts a
    fixed +-scale_px worth of pull on the gradient forever, which this module's
    own test caught actually dragging the fit ~15deg off truth with a single
    badly-corrupted tag among only 5 good ones (Huber's bounded-not-rejecting
    behavior is standard/expected, not a bug -- see joint_pose_fusion's history
    for the numbers). Cauchy's influence *redescends* toward 0 as the residual
    grows, so a genuine outlier's contribution to the gradient shrinks away
    instead of persisting -- matching the doc's "Huber/Cauchy" robust-loss
    guidance, with Cauchy picked here for its stronger rejection of gross
    corner-correspondence errors specifically.
    """
    residual_norms = np.asarray(residual_norms, dtype=float)
    return 1.0 / (1.0 + (residual_norms / scale_px) ** 2)


def _project(cam_points, camera_matrix, dist_coeffs):
    import cv2
    projected, _ = cv2.projectPoints(cam_points, np.zeros(3), np.zeros(3), camera_matrix,
                                      dist_coeffs)
    return projected.reshape(-1, 2)


def _corner_residuals(R_wf, t_wf, prepared_observations, world_transforms, camera_matrices,
                       dist_coeffs_by_cam):
    """residual[k] (per corner, 2-vector) = image_points - projected, for every
    corner of every (camera, tag) observation, stacked in order."""
    residuals = []
    for serial, rig_frame_points, image_points in prepared_observations:
        world_points = (R_wf @ rig_frame_points.T).T + t_wf
        R_world_cam, t_world_cam = world_transforms[serial]
        R_cam_world, t_cam_world = _invert_pose(R_world_cam, t_world_cam)
        cam_points = (R_cam_world @ world_points.T).T + t_cam_world
        projected = _project(cam_points, camera_matrices[serial], dist_coeffs_by_cam[serial])
        residuals.append(image_points - projected)
    return residuals


def solve_joint_multi_camera_pose(observations, world_transforms, tag_to_rig, tag_size,
                                   camera_matrices, dist_coeffs_by_cam, initial_R, initial_t,
                                   robust_scale_px=5.0, max_iters=20, tol=1e-8,
                                   finite_diff_eps=1e-6):
    """The doc's Section 1 joint solve: one robust reprojection-error
    optimization over every visible (camera, tag) observation at a single
    timestamp, for the single unknown rig-frame pose T_{world<-rig}.

    `observations`: list of {'serial', 'tag_id', 'image_points' (4x2, already
    corner-order-corrected, see single_tag_pose.apply_generator_canonical_correction)}.
    `world_transforms`: {serial: (R_world_cam, t_world_cam)} i.e. T_{world<-cam}.
    `tag_to_rig`: rig_geometry.build_tag_to_rig_transforms() output.

    Returns (R, t, info) where info has 'final_rms_px' (weighted RMS
    reprojection error over all corners), 'num_observations' (total corners),
    'num_iterations', and 'corner_weights' (one Huber weight per (camera, tag)
    observation -- the mean of its 4 corners' weights -- for outlier
    diagnostics; low values flag a mismatched/corrupted detection).
    """
    from multi_tag_pnp import build_rig_frame_object_points

    tag_ids = sorted({obs['tag_id'] for obs in observations})
    rig_frame_points_by_tag = build_rig_frame_object_points(tag_ids, tag_size, tag_to_rig)

    prepared = [(obs['serial'], rig_frame_points_by_tag[obs['tag_id']],
                 np.asarray(obs['image_points'], dtype=np.float64))
                for obs in observations]

    R_cur, t_cur = np.array(initial_R, dtype=float), np.array(initial_t, dtype=float)
    num_corners = sum(len(rp) for _, rp, _ in prepared)
    corner_weights = np.ones(len(prepared))

    if not prepared:
        return R_cur, t_cur, {'final_rms_px': float('nan'), 'num_observations': 0,
                               'num_iterations': 0, 'corner_weights': []}

    def stacked_residual_and_weights(R, t):
        per_obs_residuals = _corner_residuals(R, t, prepared, world_transforms, camera_matrices,
                                               dist_coeffs_by_cam)
        norms = [np.linalg.norm(r, axis=1) for r in per_obs_residuals]
        weights_per_obs = [_robust_weights(n, robust_scale_px) for n in norms]
        flat_residual = np.concatenate([r.ravel() for r in per_obs_residuals])
        flat_weight = np.concatenate([np.repeat(w, 2) for w in weights_per_obs])
        obs_mean_weight = np.array([w.mean() for w in weights_per_obs])
        return flat_residual, flat_weight, obs_mean_weight

    iterations_run = 0
    for iterations_run in range(1, max_iters + 1):
        r0, w0, corner_weights = stacked_residual_and_weights(R_cur, t_cur)
        cost0 = float(np.sum(w0 * r0 ** 2))

        J = np.zeros((r0.size, 6))
        for i in range(6):
            dxi = np.zeros(6)
            dxi[i] = finite_diff_eps
            R_p, t_p = apply_left_perturbation(R_cur, t_cur, dxi)
            r_p, _, _ = stacked_residual_and_weights(R_p, t_p)
            dxi[i] = -finite_diff_eps
            R_m, t_m = apply_left_perturbation(R_cur, t_cur, dxi)
            r_m, _, _ = stacked_residual_and_weights(R_m, t_m)
            J[:, i] = (r_p - r_m) / (2.0 * finite_diff_eps)

        H = J.T @ (w0[:, None] * J)
        g = -J.T @ (w0 * r0)
        H_damped = H + 1e-9 * np.eye(6) * max(np.max(np.diag(H)), 1.0)
        try:
            delta = np.linalg.solve(H_damped, g)
        except np.linalg.LinAlgError:
            break

        # Step-halving safeguard: accept only if weighted cost (at the OLD
        # weights, for a fair comparison) actually decreases.
        step = delta.copy()
        accepted = False
        for _ in range(6):
            R_new, t_new = apply_left_perturbation(R_cur, t_cur, step)
            r_new, _, _ = stacked_residual_and_weights(R_new, t_new)
            cost_new = float(np.sum(w0 * r_new ** 2))
            if cost_new <= cost0:
                accepted = True
                break
            step = step * 0.5

        if not accepted:
            break
        R_cur, t_cur = R_new, t_new
        if np.linalg.norm(step) < tol:
            break

    final_residual, final_weight, corner_weights = stacked_residual_and_weights(R_cur, t_cur)
    final_rms_px = float(np.sqrt(np.mean(final_weight * final_residual ** 2)))

    return R_cur, t_cur, {
        'final_rms_px': final_rms_px,
        'num_observations': num_corners,
        'num_iterations': iterations_run,
        'corner_weights': corner_weights.tolist(),
    }
