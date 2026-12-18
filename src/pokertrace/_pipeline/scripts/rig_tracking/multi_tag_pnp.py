"""Phase 6 follow-up: joint multi-tag PnP, to break the planar-pose ambiguity
that single_tag_pose.solve_planar_pnp cannot resolve on its own.

Empirically confirmed 2026-08-24 (logs/20260824): for this rig's 18mm tags at
~0.5m working distance, the 2 SOLVEPNP_IPPE_SQUARE candidates for a *single*
tag are tied to within 0.07-0.16px reprojection error across 3836 static-clip
detections -- two orders of magnitude below normal corner-detection noise, so
no amount of averaging or better lighting can disambiguate a single tag's 4
coplanar points. The fix is to stop solving one tag at a time: the rig's 3
tags sit at different azimuths and tilt angles (rig_geometry.py), so any 2+ of
them together span a genuinely non-planar point set with no such ambiguity.
This module solves one PnP directly for camera->rig_center using all visible
tags' corners at once, instead of solving per-tag poses and fusing afterward.
"""
import cv2
import numpy as np

import rig_geometry as rg
from single_tag_pose import build_object_points


def build_rig_frame_object_points(tag_ids, tag_size, tag_to_rig):
    """{tag_id: 4x3 object points expressed in the rig frame}, for each tag id
    in `tag_ids`. `tag_to_rig` is rig_geometry.build_tag_to_rig_transforms()'s
    output ({tag_id: (R_tag_rig, t_tag_rig)}, mapping rig-frame points into
    tag-frame: p_tag = R_tag_rig @ p_rig + t_tag_rig) -- inverted here since we
    need the opposite direction, tag-local object points expressed in the
    common rig frame."""
    object_points_tag_frame = build_object_points(tag_size)
    result = {}
    for tag_id in tag_ids:
        R_tag_rig, t_tag_rig = tag_to_rig[tag_id]
        R_rig_tag, t_rig_tag = rg.invert_pose(R_tag_rig, t_tag_rig)
        result[tag_id] = (R_rig_tag @ object_points_tag_frame.T).T + t_rig_tag
    return result


def solve_joint_multi_tag_pnp(tag_corners, tag_size, tag_to_rig, camera_matrix, dist_coeffs):
    """tag_corners: {tag_id: 4x2 image points}, already corrected via
    single_tag_pose.apply_generator_canonical_correction. Requires >= 2 tags --
    a single tag's 4 coplanar points can't break the planar ambiguity (use
    single_tag_pose.solve_planar_pnp for that case instead, and expect it to
    be ambiguous).

    Returns (R_cam_rig, t_cam_rig, reproj_error_px) or None if fewer than 2
    tags are given or the solver fails. Uses SOLVEPNP_SQPNP (a general,
    non-planar-safe minimal solver, no initial guess needed) since the
    combined point set across >=2 differently-tilted/azimuthed tags is
    genuinely non-planar, then refines with solvePnPRefineLM.
    """
    if len(tag_corners) < 2:
        return None

    rig_frame_points = build_rig_frame_object_points(tag_corners.keys(), tag_size, tag_to_rig)
    object_points = np.concatenate(
        [rig_frame_points[tag_id] for tag_id in tag_corners], axis=0).astype(np.float64)
    image_points = np.concatenate(
        [np.asarray(tag_corners[tag_id], dtype=np.float64) for tag_id in tag_corners], axis=0)

    ok, rvec, tvec = cv2.solvePnP(
        object_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(
        object_points, image_points, camera_matrix, dist_coeffs, rvec, tvec)

    R_cam_rig, _ = cv2.Rodrigues(rvec)
    t_cam_rig = tvec.flatten()

    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    reproj_error = float(np.sqrt(np.mean(
        np.sum((projected.reshape(-1, 2) - image_points) ** 2, axis=1))))
    return R_cam_rig, t_cam_rig, reproj_error
