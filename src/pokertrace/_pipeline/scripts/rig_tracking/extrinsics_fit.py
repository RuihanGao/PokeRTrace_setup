import numpy as np


def rotation_angle_deg(R):
    """Angle (degrees) of a single rotation matrix, via its axis-angle trace.
    Used on a relative rotation `R_ref.T @ R` to get the angular deviation
    between two poses."""
    trace = np.clip((np.trace(np.asarray(R)) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)))


def average_rotations(rotations, weights=None):
    """Chordal L2 mean of a list of rotation matrices: sum them (optionally
    weighted) and project the result back onto SO(3) via SVD (Markley et al.,
    "Averaging Quaternions" / the matrix-sum equivalent). Works directly on
    rotation matrices, so there's no quaternion double-cover sign ambiguity to
    handle.

    `weights` defaults to uniform (equivalent to the unweighted mean this
    function originally computed); used by plan step 6's per-frame fusion to
    weight each camera's contribution by detection confidence.
    """
    if not rotations:
        raise ValueError("average_rotations: need at least one rotation")
    if weights is None:
        weights = np.ones(len(rotations))
    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(rotations):
        raise ValueError("average_rotations: weights must match rotations length "
                          f"({len(weights)} != {len(rotations)})")
    M = np.sum([w * np.asarray(R) for w, R in zip(weights, rotations)], axis=0)
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.linalg.det(U @ Vt)])
    return U @ D @ Vt


def average_relative_poses(samples, weights=None):
    """Average a list of (R, t) camera_a->camera_b samples -- e.g. repeated
    rig_geometry.relative_camera_pose() outputs from different rig placements/
    instants (plan step 5, method b), or per-camera world-frame rig-pose
    estimates for a single frame (plan step 6's fusion) -- into a single
    best-fit pose.

    Translation: mean, weighted if `weights` is given (both expressed in the
    same fixed reference frame, so a weighted mean is meaningful once rotation
    is close). Rotation: chordal SVD mean, robust to independent per-sample
    noise without needing outlier-specific handling for a first pass.
    `weights` defaults to uniform, matching this function's original behavior.
    """
    if not samples:
        raise ValueError("average_relative_poses: need at least one sample")
    rotations = [R for R, _ in samples]
    translations = [t for _, t in samples]
    if weights is None:
        weights = np.ones(len(samples))
    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(samples):
        raise ValueError("average_relative_poses: weights must match samples length "
                          f"({len(weights)} != {len(samples)})")
    R_avg = average_rotations(rotations, weights)
    t_avg = np.average(translations, axis=0, weights=weights)
    return R_avg, t_avg


def _mad_threshold(deviations, k):
    """Robust cutoff = median + k * scaled-MAD. Median/MAD have a ~50% breakdown
    point, so this stays meaningful even while the outlier-contaminated mean
    (and thus the per-sample deviations computed from it) is still way off --
    unlike a fixed absolute threshold, which can reject everything (or nothing)
    depending on how badly the current fit is contaminated.
    """
    deviations = np.asarray(deviations)
    median = np.median(deviations)
    mad = np.median(np.abs(deviations - median)) * 1.4826  # normal-consistent scale
    return median + k * max(mad, 1e-12)


def average_relative_poses_robust(samples, angle_mad_k=3.0, trans_mad_k=3.0, max_iters=10):
    """Like average_relative_poses, but iteratively trims outliers first -- e.g.
    planar-PnP flip-ambiguity samples (near-180 degree wrong-side solutions) that
    solve_planar_pnp can occasionally accept because their reprojection error is
    close to the correct solution's.

    Each round: fit on the current set, compute every sample's rotation/translation
    deviation from that fit, drop anything beyond a MAD-based adaptive cutoff (see
    `_mad_threshold`), and repeat until the inlier set stops shrinking or
    `max_iters` is hit. Returns (R, t, num_inliers, num_total).
    """
    if not samples:
        raise ValueError("average_relative_poses_robust: need at least one sample")

    current = list(samples)

    for _ in range(max_iters):
        R_fit, t_fit = average_relative_poses(current)
        angle_devs = [rotation_angle_deg(R.T @ R_fit) for R, _ in current]
        trans_devs = [np.linalg.norm(t - t_fit) for _, t in current]
        angle_cutoff = _mad_threshold(angle_devs, angle_mad_k)
        trans_cutoff = _mad_threshold(trans_devs, trans_mad_k)

        inliers = [sample for sample, a, d in zip(current, angle_devs, trans_devs)
                   if a <= angle_cutoff and d <= trans_cutoff]
        if not inliers or len(inliers) == len(current):
            current = inliers if inliers else current
            break
        current = inliers

    R_fit, t_fit = average_relative_poses(current)
    return R_fit, t_fit, len(current), len(samples)
