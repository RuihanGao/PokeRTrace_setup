"""Doc Step 6A/6B: validate a mesh registration before trusting it for dynamic
reconstruction (`_doc/polycam_to_multicamera_world_registration.md`). Nothing here was
computed before this pass -- Phase 3's existing `alignment_check.py` checks scale/
median-point-to-mesh-distance/silhouette, none of which are the doc's principled
"is the AprilTag-only solve itself right" checks:

- **6A** (`corner_alignment_error_3d`): for every matched board corner, distance (mm)
  between where the registered mesh puts it (`T_{W<-P} Y_j^P`) and where the joint grid
  pose puts it (`T_{W<-G} X_j^G`) -- mean/median/max/rms.
- **6B** (`reprojection_error_registered_corners`): reproject those same registered
  corners into every camera and compare against the real detected pixels (reusing
  `grid_pose.collect_board_corner_observations`'s output for the same session) --
  per-camera RMS px. "The projected grid should visually overlay the physical grid in
  all cameras" is a by-eye check on top of this number, not a replacement for it.

`build_registration_metrics` assembles the doc's exact `registration_metrics.json` shape.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_fusion as rf

import grid_pose as gp
import mesh_align as ma


def corner_alignment_error_3d(T_W_from_P, Y_corners_P_by_tag, T_W_from_G, grid_corners_G):
    """Doc 6A. `T_W_from_P`/`T_W_from_G`: (s, R, t) similarity tuples (scale 1.0 for a
    rigid `T_W_from_G`) such that `X^W = s * R @ X + t`. `Y_corners_P_by_tag`/
    `grid_corners_G`: {tag_id: 4x3}, matched by identical (tag_id, corner_id) -- only
    tags present in BOTH dicts are scored (mirrors `coarse_align_from_picked_corners`'s
    "as many correctly matched corners as possible", whatever subset was actually
    picked/matched this session).

    Returns {mean/median/max/rms_error_mm, num_corners, per_corner_errors_mm}. Raises
    ValueError if no tag is common to both dicts (nothing to validate).
    """
    s_p, R_p, t_p = T_W_from_P
    s_g, R_g, t_g = T_W_from_G

    common_tags = sorted(set(Y_corners_P_by_tag.keys()) & set(grid_corners_G.keys()))
    if not common_tags:
        raise ValueError("corner_alignment_error_3d: no tag id is common to both "
                          "Y_corners_P_by_tag and grid_corners_G -- nothing to validate")

    errors_mm = []
    for tag_id in common_tags:
        Y_P = np.asarray(Y_corners_P_by_tag[tag_id], dtype=np.float64)
        X_G = np.asarray(grid_corners_G[tag_id], dtype=np.float64)
        X_W_from_P = s_p * (R_p @ Y_P.T).T + t_p
        X_W_from_G = s_g * (R_g @ X_G.T).T + t_g
        errors_mm.extend((np.linalg.norm(X_W_from_P - X_W_from_G, axis=1) * 1000.0).tolist())

    errors_mm = np.asarray(errors_mm, dtype=np.float64)
    return {
        'mean_error_mm': float(np.mean(errors_mm)),
        'median_error_mm': float(np.median(errors_mm)),
        'max_error_mm': float(np.max(errors_mm)),
        'rms_error_mm': float(np.sqrt(np.mean(np.square(errors_mm)))),
        'num_corners': int(len(errors_mm)),
        'per_corner_errors_mm': errors_mm.tolist(),
    }


def reprojection_error_registered_corners(T_W_from_P, Y_corners_P_by_tag, camera_params,
                                           world_transforms, observations):
    """Doc 6B. Transforms each registered corner (`T_{W<-P} Y_j^P`) into every camera
    and compares against that same session's real detected pixels (`observations`, see
    `grid_pose.collect_board_corner_observations`) -- per-camera RMS px, only over
    (camera, tag, corner) combinations actually observed. Only tags present in
    `Y_corners_P_by_tag` are scored (the mesh side determines what's "registered").

    Returns {per_camera_rmse_px, overall_rmse_px, num_observations_used}.
    """
    s_p, R_p, t_p = T_W_from_P
    registered_world_by_tag = {
        tag_id: s_p * (R_p @ np.asarray(corners, dtype=np.float64).T).T + t_p
        for tag_id, corners in Y_corners_P_by_tag.items()
    }

    per_camera_sq_errors = {}
    used = 0
    for obs in observations:
        tag_id = obs['tag_id']
        if tag_id not in registered_world_by_tag:
            continue
        serial = obs['camera_serial']
        if serial not in camera_params or serial not in world_transforms:
            continue
        K, dist = camera_params[serial]
        R_world_cam, t_world_cam = world_transforms[serial]
        R_cam_world = R_world_cam.T
        t_cam_world = -R_cam_world @ t_world_cam

        X_W = registered_world_by_tag[tag_id][obs['corner_id']]
        X_C = R_cam_world @ X_W + t_cam_world
        projected, _ = cv2.projectPoints(X_C.reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)
        error = projected.reshape(2) - np.asarray(obs['pixel'], dtype=np.float64)

        per_camera_sq_errors.setdefault(serial, []).append(float(np.sum(error ** 2)))
        used += 1

    if used == 0:
        raise ValueError("reprojection_error_registered_corners: no observations matched "
                          "a registered tag -- nothing to validate")

    per_camera_rmse_px = {serial: float(np.sqrt(np.mean(sq))) for serial, sq in
                           per_camera_sq_errors.items()}
    all_sq = [e for sq in per_camera_sq_errors.values() for e in sq]
    return {
        'per_camera_rmse_px': per_camera_rmse_px,
        'overall_rmse_px': float(np.sqrt(np.mean(all_sq))),
        'num_observations_used': used,
    }


def build_registration_metrics(T_W_from_P, Y_corners_P_by_tag, T_W_from_G, grid_corners_G,
                                camera_params, world_transforms, observations,
                                polycam_scale=None):
    """Assembles the doc's `registration_metrics.json` schema exactly (plus a couple
    extras -- median_3d_error_mm, num_corners -- kept alongside since they're free from
    the same computation and useful for judging the fit, not removed to match the doc
    byte-for-byte)."""
    if polycam_scale is None:
        polycam_scale = T_W_from_P[0]

    error_3d = corner_alignment_error_3d(T_W_from_P, Y_corners_P_by_tag, T_W_from_G,
                                          grid_corners_G)
    reproj = reprojection_error_registered_corners(T_W_from_P, Y_corners_P_by_tag,
                                                    camera_params, world_transforms,
                                                    observations)
    return {
        'polycam_scale': float(polycam_scale),
        'num_correspondences': error_3d['num_corners'],
        'mean_3d_error_mm': error_3d['mean_error_mm'],
        'median_3d_error_mm': error_3d['median_error_mm'],
        'rms_3d_error_mm': error_3d['rms_error_mm'],
        'max_3d_error_mm': error_3d['max_error_mm'],
        'per_camera_reprojection_rmse_px': reproj['per_camera_rmse_px'],
        'overall_reprojection_rmse_px': reproj['overall_rmse_px'],
    }


def validate_session(session_dir, mesh_alignment_path, tag_ids=gp.BOARD_TAG_IDS):
    """End-to-end: reruns the joint grid pose solve + reloads `mesh_alignment.json`'s
    matched mesh-frame corners, and builds `registration_metrics.json`'s contents.
    Not unit-tested directly (file I/O + real detector) -- exercised against the real
    C4 capture, matching this package's existing convention for `board_tag_world_corners`/
    `fine_align_from_session`.
    """
    with open(mesh_alignment_path) as f:
        mesh_alignment = json.load(f)

    Y_corners_P_by_tag = {int(tag_id): np.array(corners)
                           for tag_id, corners in mesh_alignment['matched_corners_P'].items()}
    T_W_from_P = (float(mesh_alignment['s']), np.array(mesh_alignment['R']),
                  np.array(mesh_alignment['t']))

    grid_corners_G = gp.build_measured_grid_geometry()
    world_corners_by_tag, joint_pose = ma.board_tag_world_corners_from_joint_pose(
        session_dir, tag_ids=tag_ids, grid_corners_G=grid_corners_G)
    T_W_from_G = (1.0, joint_pose['R'], joint_pose['t'])

    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    serials = [k for k in camera_meta.keys()
               if k not in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]
    edges = rf.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world_transforms = rf.build_world_transforms(edges, serials[0], serials)
    observations, camera_params = gp.collect_board_corner_observations(
        session_dir, camera_meta, tag_ids=tag_ids)

    metrics = build_registration_metrics(T_W_from_P, Y_corners_P_by_tag, T_W_from_G,
                                          grid_corners_G, camera_params, world_transforms,
                                          observations)
    return metrics, joint_pose


def parse_args():
    parser = argparse.ArgumentParser(
        description='Doc Step 6A/6B: validate a mesh registration against the joint '
                    'multi-camera AprilTag grid pose.')
    parser.add_argument('--session', required=True, type=str)
    parser.add_argument('--mesh-alignment', required=True, type=str,
                         help='mesh_alignment_coarse.json (or mesh_alignment.json) '
                              'written by mesh_align.py -- needs its matched_corners_P.')
    parser.add_argument('--output', default=None, type=str,
                         help='Optional path to save registration_metrics.json. Always '
                              'printed to stdout.')
    return parser.parse_args()


def main():
    args = parse_args()
    metrics, joint_pose = validate_session(args.session, args.mesh_alignment)

    print(f"Joint grid pose reprojection RMS: {joint_pose['rms_reprojection_error_px']:.3f}px "
          f"(rejected {joint_pose['num_outliers_rejected']}/{joint_pose['num_observations']})")
    print(f"6A 3D corner alignment error (mm): mean={metrics['mean_3d_error_mm']:.2f} "
          f"median={metrics['median_3d_error_mm']:.2f} max={metrics['max_3d_error_mm']:.2f} "
          f"rms={metrics['rms_3d_error_mm']:.2f} (n={metrics['num_correspondences']})")
    print(f"6B per-camera reprojection RMSE (px): {metrics['per_camera_reprojection_rmse_px']}")
    print(f"6B overall reprojection RMSE (px): {metrics['overall_reprojection_rmse_px']:.2f}")

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
