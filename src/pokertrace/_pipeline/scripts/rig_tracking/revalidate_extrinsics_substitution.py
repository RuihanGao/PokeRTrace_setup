"""Ceteris-paribus re-validation: same session (c4_static_registration_final_20260824),
same mesh_alignment, same raw observations -- only swap in the new (post-joint-PnP-fix)
fitted_extrinsics.json in place of that session's frozen camera_meta.json snapshot.
"""
import json
import os
import sys

import numpy as np

sys.path.append(os.path.expanduser('~/catkin_ws/scripts/rig_tracking'))
sys.path.append(os.path.expanduser('~/catkin_ws/scripts/scene_mesh'))
import rig_fusion as rf
import grid_pose as gp
import mesh_align as ma
import registration_validation as rv

SESSION_DIR = os.path.expanduser(
    '~/catkin_ws/scripts/rig_tracking/data/c4_static_registration_final_20260824')
MESH_ALIGNMENT = os.path.expanduser('~/catkin_ws/mesh_alignment_coarse_4tag_20260825.json')
NEW_EXTRINSICS = os.path.expanduser(
    '~/catkin_ws/scripts/rig_tracking/data/fitted_extrinsics_joint_pnp_fix_20260828.json')
OLD_EXTRINSICS = os.path.expanduser(
    '~/catkin_ws/scripts/rig_tracking/data/fitted_extrinsics_pre_joint_fix_20260828.json')


def validate_with_extrinsics(extrinsics_path, tag_ids=gp.BOARD_TAG_IDS):
    with open(MESH_ALIGNMENT) as f:
        mesh_alignment = json.load(f)
    Y_corners_P_by_tag = {int(tag_id): np.array(corners)
                           for tag_id, corners in mesh_alignment['matched_corners_P'].items()}
    T_W_from_P = (float(mesh_alignment['s']), np.array(mesh_alignment['R']),
                  np.array(mesh_alignment['t']))

    grid_corners_G = gp.build_measured_grid_geometry()
    world_corners_by_tag, joint_pose = ma.board_tag_world_corners_from_joint_pose(
        SESSION_DIR, tag_ids=tag_ids, grid_corners_G=grid_corners_G)
    T_W_from_G = (1.0, joint_pose['R'], joint_pose['t'])

    with open(os.path.join(SESSION_DIR, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    serials = [k for k in camera_meta.keys()
               if k not in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]

    with open(extrinsics_path) as f:
        fitted_extrinsics_raw = json.load(f)
    edges = rf.parse_fitted_extrinsics(fitted_extrinsics_raw)
    world_transforms = rf.build_world_transforms(edges, serials[0], serials)

    observations, camera_params = gp.collect_board_corner_observations(
        SESSION_DIR, camera_meta, tag_ids=tag_ids)

    metrics = rv.build_registration_metrics(T_W_from_P, Y_corners_P_by_tag, T_W_from_G,
                                             grid_corners_G, camera_params, world_transforms,
                                             observations)
    return metrics


print("=== OLD (pre-joint-fix, 2026-08-25 refit) extrinsics ===")
old_metrics = validate_with_extrinsics(OLD_EXTRINSICS)
print(json.dumps(old_metrics['per_camera_reprojection_rmse_px'], indent=2))
print(f"overall: {old_metrics['overall_reprojection_rmse_px']:.2f}px")

print("\n=== NEW (post-joint-fix, 2026-08-28) extrinsics ===")
new_metrics = validate_with_extrinsics(NEW_EXTRINSICS)
print(json.dumps(new_metrics['per_camera_reprojection_rmse_px'], indent=2))
print(f"overall: {new_metrics['overall_reprojection_rmse_px']:.2f}px")
