"""SAM2 multi-view mask lifting (per `_doc/plush_mesh_2d_to_3d_segmentation.md`):
separate the plush from the surrounding tabletop by running SAM2 on each of the
3 real calibrated camera views, lifting each 2D mask onto the coarse candidate
mesh's faces via ray-cast visibility, and aggregating per-face confidence
across cameras -- instead of `segment_plush.py`'s pure-geometry crop (which
can't split plush from table when the scan physically fuses them into one
connected surface) or the quick texture-color k-means hack.

Two-process split, deliberately: SAM2 requires Python >=3.10 (torch>=2.5.1);
this workspace's Python is pinned to 3.8 for ROS Noetic (CLAUDE.md). Rather
than touch the system/ROS Python, this script (py3.8, the existing Open3D
0.13 pipeline) only resolves camera poses/intrinsics and does the final mesh
extraction; `sam2_worker.py` (py3.10, an isolated `uv`-managed venv at
`~/.sam2_venv` with torch 2.5.1 + a separately-installed modern Open3D 0.19
for `o3d.t.geometry.RaycastingScene`, which 0.13 doesn't have) does the
SAM2 inference and ray-cast mask lifting, invoked as a subprocess. The two
Open3D installs never touch each other's site-packages.
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import open3d as o3d

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import segment_plush as sp
import rig_fusion as rf

SAM2_VENV_PYTHON = os.environ.get('POKERTRACE_SAM2_PYTHON', sys.executable)
SAM2_CHECKPOINT = os.environ.get('POKERTRACE_SAM2_CHECKPOINT', '')
SAM2_CONFIG = 'configs/sam2.1/sam2.1_hiera_s.yaml'
CALIB_DIR = os.environ.get("POKERTRACE_CALIB_DIR", os.path.join(os.path.dirname(__file__), '..', 'camera_calibration', 'data'))


def resolve_camera_poses(session_dir):
    """{serial: (R_world_cam, t_world_cam)} for every camera in `session_dir`'s
    camera_meta.json, in the SAME world frame `segment_plush.py`'s mesh lives
    in: world_serial = serials[0], exactly `mesh_align.py`'s
    board_tag_world_corners_from_joint_pose convention (see that function's
    docstring). This assumes the capture rig was not physically moved between
    whatever session the mesh was registered against and `session_dir` -- an
    existing project-wide assumption (dataset_export.py already composes
    T_world_mesh with a poke session's T_world_rig the same way), not a new
    one introduced here.
    """
    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    serials = [k for k in camera_meta.keys()
               if k not in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]
    edges = rf.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world_transforms = rf.build_world_transforms(edges, serials[0], serials)
    return world_transforms, serials, camera_meta


def undistort_frame(session_dir, camera_meta, serial, frame_index, out_dir):
    """Undistort `frames/<serial>/rgb_<frame_index>.png` using this camera's
    calib_param_<serial>.json (raw intrinsics/distortion -> optimal_intrinsics,
    the same "current best" intrinsics file the rest of this project's Step 5
    plans to use -- see plan constraint #3), and write the rectified image to
    `out_dir`. Returns (rectified_image_path, K_optimal (3,3), image_size (w,h)).
    """
    with open(os.path.join(CALIB_DIR, f'calib_param_{serial}.json')) as f:
        calib = json.load(f)
    K = np.array([[calib['intrinsics']['fx'], 0, calib['intrinsics']['cx']],
                  [0, calib['intrinsics']['fy'], calib['intrinsics']['cy']],
                  [0, 0, 1]])
    dist = np.array([calib['distortion'][k] for k in ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')])
    K_opt = np.array([[calib['optimal_intrinsics']['fx'], 0, calib['optimal_intrinsics']['cx']],
                       [0, calib['optimal_intrinsics']['fy'], calib['optimal_intrinsics']['cy']],
                       [0, 0, 1]])

    image_size = tuple(camera_meta[serial]['image_size'])  # (w, h)
    rgb_path = os.path.join(session_dir, 'frames', serial, f'rgb_{frame_index:06d}.png')
    img = cv2.imread(rgb_path)
    if img is None:
        raise FileNotFoundError(rgb_path)
    rectified = cv2.undistort(img, K, dist, newCameraMatrix=K_opt)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{serial}_rectified.png')
    cv2.imwrite(out_path, rectified)
    return out_path, K_opt, image_size


def project_point(K, R_world_cam, t_world_cam, point_world):
    """Pixel (u, v) of a world-frame point in this camera's undistorted image."""
    R_cam_world = R_world_cam.T
    t_cam_world = -R_cam_world @ t_world_cam
    p_cam = R_cam_world @ point_world + t_cam_world
    if p_cam[2] <= 0:
        return None
    uv = K @ (p_cam / p_cam[2])
    return float(uv[0]), float(uv[1])


def build_worker_config(mesh_path, prompt_point, session_dir, frame_index, work_dir):
    """Resolve every camera's rectified image / intrinsics / world pose, plus
    `prompt_point` (world frame, expected to land solidly inside the plush in
    every view -- see compute_apex_point) as each camera's SAM2 point prompt,
    and write it all to `work_dir/worker_config.json` for `sam2_worker.py` to
    consume."""
    world_transforms, serials, camera_meta = resolve_camera_poses(session_dir)
    os.makedirs(work_dir, exist_ok=True)

    cameras = []
    for serial in serials:
        R_world_cam, t_world_cam = world_transforms[serial]
        image_path, K_opt, image_size = undistort_frame(
            session_dir, camera_meta, serial, frame_index, work_dir)
        prompt = project_point(K_opt, R_world_cam, t_world_cam, prompt_point)
        if prompt is None:
            raise ValueError(f"camera {serial}: ROI center is behind the camera -- "
                              f"check world_transforms/frame_index")
        u, v = prompt
        if not (0 <= u < image_size[0] and 0 <= v < image_size[1]):
            raise ValueError(f"camera {serial}: projected prompt ({u:.1f},{v:.1f}) falls "
                              f"outside the {image_size} image -- plush not in frame?")
        cameras.append({
            'serial': serial,
            'image_path': image_path,
            'K': K_opt.tolist(),
            'image_size': list(image_size),
            'R_world_cam': R_world_cam.tolist(),
            't_world_cam': t_world_cam.tolist(),
            'prompt_uv': [u, v],
        })

    config = {
        'mesh_path': os.path.abspath(mesh_path),
        'cameras': cameras,
        'sam2_checkpoint': SAM2_CHECKPOINT,
        'sam2_config': SAM2_CONFIG,
        'output_confidence': os.path.abspath(os.path.join(work_dir, 'face_plush_confidence.npy')),
        'output_visible_count': os.path.abspath(os.path.join(work_dir, 'face_visible_count.npy')),
        'debug_dir': os.path.abspath(work_dir),
    }
    config_path = os.path.join(work_dir, 'worker_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    return config_path, config


def run_sam2_worker(config_path):
    worker_script = os.path.join(os.path.dirname(__file__), 'sam2_worker.py')
    result = subprocess.run([SAM2_VENV_PYTHON, worker_script, '--config', config_path],
                             capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"sam2_worker.py failed with exit code {result.returncode}")
    return result


def extract_labeled_mesh(mesh_path, face_confidence, plush_threshold=0.5, output_path=None):
    """Doc Step 4-5, V1: label a face 'plush' if its P_f >= plush_threshold OR
    it was never visible to any camera (doc: "Do not classify occluded faces
    as background merely because they receive no 2D mask evidence" -- NaN
    entries in `face_confidence` mean unseen). Clean up with the same
    `keep_largest_connected_component`/`_drop_triangles` helpers `segment_plush.py`
    already tests, rather than reimplementing mesh-editing from scratch."""
    mesh = o3d.io.read_triangle_mesh(mesh_path, enable_post_processing=True)
    if len(face_confidence) != len(mesh.triangles):
        raise ValueError(f"face_confidence has {len(face_confidence)} entries but mesh has "
                          f"{len(mesh.triangles)} triangles -- mesh_path must match the mesh "
                          f"sam2_worker.py rendered")

    is_table = (face_confidence < plush_threshold) & ~np.isnan(face_confidence)
    sp._drop_triangles(mesh, is_table)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        raise ValueError("extract_labeled_mesh: SAM2 labeling left zero triangles")
    # Without this, the OBJ export's vertex-splitting at texture-chart seams
    # (see segment_plush.py's weld_duplicate_vertices docstring) makes one
    # continuous plush surface look like hundreds of tiny disconnected
    # components, and keep_largest_connected_component below picks a
    # near-arbitrary fragment instead of the whole labeled region.
    sp.weld_duplicate_vertices(mesh)
    sp.keep_largest_connected_component(mesh)

    if output_path:
        o3d.io.write_triangle_mesh(output_path, mesh)
    return mesh


def parse_args():
    parser = argparse.ArgumentParser(
        description="SAM2 multi-view mask lifting: segment the plush out of the coarse "
                    "candidate mesh using real calibrated camera views instead of geometry "
                    "or texture-color heuristics.")
    parser.add_argument('--mesh', default=os.path.join(
        'data', 'meshes', '20260819_GingerBreadOctopus_01', 'plush_segment_raw.obj'),
        help="Coarse candidate mesh (plush + surrounding tabletop) -- Step 1's output.")
    parser.add_argument('--mesh-alignment', default='mesh_alignment_coarse_4tag_20260825.json')
    parser.add_argument('--alignment-session', default=os.path.join(
        'scripts', 'rig_tracking', 'data', 'c4_static_registration_final_20260824'),
        help="Session used to fit the table plane if --mesh-alignment lacks one (matches "
             "segment_plush.py's --session).")
    parser.add_argument('--camera-session', default=os.path.join(
        'scripts', 'rig_tracking', 'data', 'c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed'),
        help="Session providing the 3 real calibrated RGB views to run SAM2 on.")
    parser.add_argument('--frame-index', type=int, default=20,
                         help="Rest-pose frame index (default 20 -- frame 0 is black on all "
                              "3 cameras, an exposure-ramp artifact; 20 is still well inside "
                              "the ~5s baseline hold and clearly shows the undisturbed plush).")
    parser.add_argument('--work-dir', default=os.path.join('scripts', 'scene_mesh', 'sam2_work'))
    parser.add_argument('--plush-threshold', type=float, default=0.5)
    parser.add_argument('--output', default=os.path.join(
        'data', 'meshes', '20260819_GingerBreadOctopus_01', 'plush_segment_sam2.obj'))
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.mesh_alignment) as f:
        alignment = json.load(f)
    plane_point, plane_normal = sp.resolve_table_plane(alignment, args.alignment_session)
    prompt_point = sp.compute_apex_point(args.mesh, plane_point, plane_normal)
    print(f"SAM2 prompt point (apex above table plane, world frame): {prompt_point}")

    config_path, config = build_worker_config(
        args.mesh, prompt_point, args.camera_session, args.frame_index, args.work_dir)
    print(f"Wrote worker config for {len(config['cameras'])} cameras -> {config_path}")

    run_sam2_worker(config_path)

    face_confidence = np.load(config['output_confidence'])
    n_visible = np.sum(~np.isnan(face_confidence))
    print(f"Face confidence: {n_visible}/{len(face_confidence)} faces seen by >=1 camera")

    mesh = extract_labeled_mesh(args.mesh, face_confidence,
                                 plush_threshold=args.plush_threshold,
                                 output_path=args.output)
    print(f"SAM2-segmented mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} "
          f"triangles -> {args.output}")


if __name__ == '__main__':
    main()
