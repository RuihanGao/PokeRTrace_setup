"""Step 5: project Step 4's candidate points (`tracking/sample_points.h5`)
into each of the 3 rig cameras.

Reuses the exact camera-pose/undistorted-projection convention already
validated in `scripts/scene_mesh/sam2_multiview_segment.py`
(`resolve_camera_poses`/`project_point`) rather than re-deriving it: camera
poses come from a session's `camera_meta.json` (`fitted_extrinsics` +
`rig_fusion.build_world_transforms`, world frame = `serials[0]`'s frame,
which is also the frame `plush_template_world.obj`/`sample_points.h5` live
in -- see `resolve_camera_poses`'s docstring there), and intrinsics come from
`calib_param_<serial>.json`'s `optimal_intrinsics` (post-`cv2.undistort`
convention -- see plan Decision #2, resolves constraint #3: this project's
`frames/<serial>/rgb_*.png` are raw/distorted, so points must be projected
with the K that matches the rectified image, not the raw K).

True visibility (not just in-frustum) is determined by ray-casting each
candidate point against `plush_template_world.obj` itself
(`o3d.t.geometry.RaycastingScene`, Open3D >=0.19 -- only available in
`~/.sam2_venv`, same reason `sam2_worker.py` runs there instead of the main
py3.8/Open3D-0.13 environment): a point is visible only if a ray from the
camera center toward it hits the mesh at (approximately) that point, not
something nearer. This also correctly handles the still-unresolved
Step-3-adjacent "double-wall" mesh defect (see plan's Step 3 log) without any
special-casing: if a candidate point sits on an inner sheet with an outer
sheet a few mm in front of it, the ray legitimately hits the outer sheet
first and the point is (correctly) marked not visible from that camera.
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np
import open3d as o3d

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_fusion as rf

CALIB_DIR = os.environ.get("POKERTRACE_CALIB_DIR", os.path.join(os.path.dirname(__file__), '..', 'camera_calibration', 'data'))

# Per plan constraint #1: 145522066514's joint grid-BA reprojection RMSE is
# 159.9px vs 2.3-2.6px for the other two cameras, even after its 2026-08-25
# intrinsics recalibration -- down-weight, don't exclude, until Phase 6/7
# lands a real fix. 0.2 is a first-cut guess (not derived from the RMSE
# ratio), flagged for revisiting once Step 9 can see how it actually affects
# point selection.
UNRELIABLE_CAMERA_SERIAL = '145522066514'
DEFAULT_UNRELIABLE_WEIGHT = 0.2


def resolve_camera_poses(session_dir):
    """{serial: (R_world_cam, t_world_cam)}, serials, camera_meta -- same
    convention as sam2_multiview_segment.resolve_camera_poses (duplicated
    locally rather than imported, to avoid pulling that script's SAM2/
    argparse-specific globals into this one)."""
    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    serials = [k for k in camera_meta.keys()
               if k not in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]
    edges = rf.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world_transforms = rf.build_world_transforms(edges, serials[0], serials)
    return world_transforms, serials, camera_meta


def load_optimal_intrinsics(serial):
    """K (3,3) from calib_param_<serial>.json's `optimal_intrinsics` -- the
    K that matches a `cv2.undistort(img, K, dist, newCameraMatrix=K_opt)`
    rectified image (see module docstring)."""
    with open(os.path.join(CALIB_DIR, f'calib_param_{serial}.json')) as f:
        calib = json.load(f)
    opt = calib['optimal_intrinsics']
    return np.array([[opt['fx'], 0.0, opt['cx']],
                      [0.0, opt['fy'], opt['cy']],
                      [0.0, 0.0, 1.0]])


def project_point(K, R_world_cam, t_world_cam, point_world):
    """(u, v) pixel of a world-frame point in this camera's undistorted
    image, or None if the point is behind the camera (p_cam[2] <= 0)."""
    R_cam_world = R_world_cam.T
    t_cam_world = -R_cam_world @ t_world_cam
    p_cam = R_cam_world @ point_world + t_cam_world
    if p_cam[2] <= 0:
        return None
    uv = K @ (p_cam / p_cam[2])
    return float(uv[0]), float(uv[1])


def in_bounds(uv, image_size):
    """`image_size` = (w, h)."""
    u, v = uv
    w, h = image_size
    return 0.0 <= u < w and 0.0 <= v < h


def build_raycasting_scene(mesh):
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)
    return scene


def cast_visibility(scene, camera_world, points_world, tolerance=0.003):
    """Vectorized occlusion test: for each row of `points_world` (N,3),
    True iff a ray from `camera_world` toward it hits `scene` at
    (approximately, within `tolerance` metres) that point's own distance,
    rather than something nearer blocking it. Points exactly at
    `camera_world` (distance ~0) are treated as visible (degenerate case,
    not expected in real data)."""
    points_world = np.asarray(points_world, dtype=np.float64)
    camera_world = np.asarray(camera_world, dtype=np.float64)
    directions = points_world - camera_world[None, :]
    distances = np.linalg.norm(directions, axis=1)
    safe = distances > 1e-9
    directions_unit = np.zeros_like(directions)
    directions_unit[safe] = directions[safe] / distances[safe, None]
    rays = np.concatenate([
        np.tile(camera_world, (len(points_world), 1)),
        directions_unit], axis=1).astype(np.float32)
    result = scene.cast_rays(o3d.core.Tensor(rays))
    hit_t = result['t_hit'].numpy().astype(np.float64)
    # a miss (t_hit == inf) means the ray never reaches the mesh at all --
    # e.g. the queried point isn't actually on the mesh -- not "unoccluded".
    unoccluded = np.isfinite(hit_t) & (hit_t >= (distances - tolerance))
    return np.where(safe, unoccluded, True)


def project_candidates(xyz_world, serials, camera_poses, K_by_serial, image_size_by_serial,
                        scene, occlusion_tolerance=0.003):
    """`initial_uv` (P,C,2) and `initial_visibility` (P,C) for every point in
    `xyz_world` (P,3) against every camera in `serials` (C,), in that order.
    `initial_uv` is NaN wherever the point is behind that camera; visibility
    additionally requires in-bounds + unoccluded."""
    xyz_world = np.asarray(xyz_world, dtype=np.float64)
    n_points = len(xyz_world)
    n_cams = len(serials)
    uv = np.full((n_points, n_cams, 2), np.nan, dtype=np.float64)
    visibility = np.zeros((n_points, n_cams), dtype=bool)

    for ci, serial in enumerate(serials):
        R_world_cam, t_world_cam = camera_poses[serial]
        K = K_by_serial[serial]
        image_size = image_size_by_serial[serial]

        in_front = np.zeros(n_points, dtype=bool)
        projected = np.full((n_points, 2), np.nan)
        for pi, point_world in enumerate(xyz_world):
            result = project_point(K, R_world_cam, t_world_cam, point_world)
            if result is not None:
                in_front[pi] = True
                projected[pi] = result
        uv[:, ci, :] = projected

        bounds_ok = np.array([in_front[pi] and in_bounds(projected[pi], image_size)
                               for pi in range(n_points)])
        if not bounds_ok.any():
            continue
        unoccluded = np.zeros(n_points, dtype=bool)
        unoccluded[bounds_ok] = cast_visibility(scene, t_world_cam, xyz_world[bounds_ok],
                                                 occlusion_tolerance)
        visibility[:, ci] = bounds_ok & unoccluded

    return uv, visibility


def camera_reliability_weights(serials, unreliable_serial=UNRELIABLE_CAMERA_SERIAL,
                                unreliable_weight=DEFAULT_UNRELIABLE_WEIGHT):
    return np.array([unreliable_weight if s == unreliable_serial else 1.0 for s in serials])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 5: project Step 4's candidate points into the 3 rig cameras, "
                    "with true (ray-cast) visibility and per-camera reliability weights.")
    parser.add_argument('--session', default=os.path.join(
        'scripts', 'rig_tracking', 'data',
        'c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed'))
    default_mesh_dir = os.path.join('data', 'meshes', '20260819_GingerBreadOctopus_01')
    parser.add_argument('--mesh', default=os.path.join(default_mesh_dir, 'plush_template_world.obj'))
    parser.add_argument('--sample-points', default=os.path.join('tracking', 'sample_points.h5'))
    parser.add_argument('--occlusion-tolerance', type=float, default=0.003,
                         help="Ray-cast hit distance must be within this many metres of the "
                              "true point distance to count as unoccluded. Default 3mm, picked "
                              "against this mesh's ~4.5mm median edge length -- loose enough for "
                              "float/grazing-angle noise on the point's own triangle, tight "
                              "enough to catch real occluders.")
    parser.add_argument('--unreliable-camera', default=UNRELIABLE_CAMERA_SERIAL)
    parser.add_argument('--unreliable-weight', type=float, default=DEFAULT_UNRELIABLE_WEIGHT,
                         help="Reliability weight for --unreliable-camera (plan constraint #1). "
                              "First-cut guess, not derived from its reprojection RMSE; revisit "
                              "at Step 9 once its effect on point selection is visible.")
    return parser.parse_args()


def main():
    args = parse_args()
    camera_poses, serials, camera_meta = resolve_camera_poses(args.session)
    print(f"Resolved poses for cameras: {serials} (world frame = {serials[0]})")

    K_by_serial = {s: load_optimal_intrinsics(s) for s in serials}
    image_size_by_serial = {s: tuple(camera_meta[s]['image_size']) for s in serials}

    mesh = o3d.io.read_triangle_mesh(args.mesh, enable_post_processing=True)
    if len(mesh.vertices) == 0:
        raise ValueError(f"failed to load any geometry from {args.mesh}")
    scene = build_raycasting_scene(mesh)

    with h5py.File(args.sample_points, 'r') as f:
        xyz_world = f['xyz_rest_world'][:]

    uv, visibility = project_candidates(xyz_world, serials, camera_poses, K_by_serial,
                                         image_size_by_serial, scene,
                                         occlusion_tolerance=args.occlusion_tolerance)
    reliability = camera_reliability_weights(serials, args.unreliable_camera, args.unreliable_weight)

    for ci, serial in enumerate(serials):
        n_visible = int(visibility[:, ci].sum())
        print(f"  {serial}: {n_visible}/{len(xyz_world)} points visible "
              f"(reliability={reliability[ci]})")

    with h5py.File(args.sample_points, 'a') as f:
        for name in ('initial_uv', 'initial_visibility', 'camera_serials', 'camera_reliability'):
            if name in f:
                del f[name]
        f.create_dataset('initial_uv', data=uv)
        f.create_dataset('initial_visibility', data=visibility)
        f.create_dataset('camera_serials', data=np.array(serials, dtype='S'))
        f.create_dataset('camera_reliability', data=reliability)
    print(f"Appended initial_uv/initial_visibility/camera_serials/camera_reliability "
          f"to {args.sample_points}")


if __name__ == '__main__':
    main()
