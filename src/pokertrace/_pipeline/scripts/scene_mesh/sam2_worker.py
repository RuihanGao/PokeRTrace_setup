"""Runs under the isolated `~/.sam2_venv` (Python 3.10, torch 2.5.1, Open3D
0.19) -- NOT the workspace's main Python 3.8. See sam2_multiview_segment.py's
module docstring for why the split exists. Self-contained: takes one --config
JSON (written by sam2_multiview_segment.py's build_worker_config) and does
doc Steps 2-3 of `_doc/plush_mesh_2d_to_3d_segmentation.md`:

  for each camera: run SAM2 on its rectified rest-pose frame (single positive
  point prompt at the projected world-frame ROI center) -> binary plush mask,
  then ray-cast the coarse candidate mesh from that camera's pose/intrinsics
  (`o3d.t.geometry.RaycastingScene`, unavailable in the main env's Open3D
  0.13) to get a per-pixel visible triangle ID, and accumulate a plush/table
  vote per triangle. Writes face_plush_confidence.npy (mean vote per triangle,
  NaN if never visible to any camera) and face_visible_count.npy, plus a
  mask/overlay PNG per camera for visual sanity-checking.
"""
import argparse
import json
import os

import cv2
import numpy as np
import open3d as o3d
import torch

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def run_sam2_on_camera(predictor, image_bgr, prompt_uv):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)
    point_coords = np.array([prompt_uv], dtype=np.float32)
    point_labels = np.array([1], dtype=np.int64)
    masks, scores, _ = predictor.predict(point_coords=point_coords, point_labels=point_labels,
                                          multimask_output=True)
    best = int(np.argmax(scores))
    return masks[best].astype(bool), float(scores[best])


def raycast_triangle_ids(scene, K, R_world_cam, t_world_cam, width, height):
    """Per-pixel visible triangle index (uint32; RaycastingScene.INVALID_ID
    where no triangle is hit) for a pinhole camera at (K, R_world_cam,
    t_world_cam) -- world_transforms' convention (camera pose IN world), so
    invert to the world-to-camera extrinsic RaycastingScene expects."""
    R_world_cam = np.asarray(R_world_cam)
    t_world_cam = np.asarray(t_world_cam)
    R_cam_world = R_world_cam.T
    t_cam_world = -R_cam_world @ t_world_cam
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = R_cam_world
    extrinsic[:3, 3] = t_cam_world

    rays = scene.create_rays_pinhole(intrinsic_matrix=o3d.core.Tensor(np.asarray(K), dtype=o3d.core.Dtype.Float64),
                                      extrinsic_matrix=o3d.core.Tensor(extrinsic, dtype=o3d.core.Dtype.Float64),
                                      width_px=width, height_px=height)
    result = scene.cast_rays(rays)
    return result['primitive_ids'].numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        config = json.load(f)

    print(f"cuda available: {torch.cuda.is_available()}")
    sam2_model = build_sam2(config['sam2_config'], config['sam2_checkpoint'], device='cuda')
    predictor = SAM2ImagePredictor(sam2_model)

    legacy_mesh = o3d.io.read_triangle_mesh(config['mesh_path'])
    n_triangles = len(legacy_mesh.triangles)
    print(f"mesh: {len(legacy_mesh.vertices)} vertices, {n_triangles} triangles")
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(legacy_mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)
    invalid_id = o3d.t.geometry.RaycastingScene.INVALID_ID

    vote_sum = np.zeros(n_triangles, dtype=np.float64)
    vote_count = np.zeros(n_triangles, dtype=np.int64)
    max_area_fraction = config.get('max_mask_area_fraction', 0.2)

    for cam in config['cameras']:
        serial = cam['serial']
        image = cv2.imread(cam['image_path'])
        if image is None:
            raise FileNotFoundError(cam['image_path'])
        width, height = cam['image_size']

        mask, score = run_sam2_on_camera(predictor, image, cam['prompt_uv'])
        area_fraction = mask.sum() / mask.size
        print(f"camera {serial}: SAM2 mask score={score:.3f}, "
              f"{mask.sum()}/{mask.size} px positive ({area_fraction:.1%})")

        # A single point prompt on a badly-calibrated camera (this project's
        # documented 145522066514 extrinsics ceiling, ~160px reprojection RMSE
        # vs 2.3-2.6px for the other two -- see the plan's constraint #1) can
        # land outside the plush entirely; SAM2 then confidently (high score)
        # segments the large uniform tabletop instead of the small object, so
        # `score` alone can't catch it. The plush occupies ~5% of frame in the
        # 2 well-calibrated views, so a mask blowing way past that is a
        # reliable "wrong click" signal regardless of which camera it is --
        # exclude that camera's vote rather than pollute the aggregate with a
        # confidently-wrong table mask.
        if area_fraction > max_area_fraction:
            print(f"camera {serial}: mask covers {area_fraction:.1%} of the frame "
                  f"(> {max_area_fraction:.0%} threshold) -- prompt likely landed "
                  f"outside the plush (known extrinsics issue for some rigs); "
                  f"excluding this camera's vote.")
        else:
            primitive_ids = raycast_triangle_ids(scene, cam['K'], cam['R_world_cam'],
                                                  cam['t_world_cam'], width, height)
            hit = primitive_ids != invalid_id
            hit_tids = primitive_ids[hit].astype(np.int64)
            hit_votes = mask[hit].astype(np.float64)
            np.add.at(vote_sum, hit_tids, hit_votes)
            np.add.at(vote_count, hit_tids, 1)

        overlay = image.copy()
        overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        u, v = cam['prompt_uv']
        cv2.drawMarker(overlay, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.imwrite(os.path.join(config['debug_dir'], f'{serial}_sam2_overlay.png'), overlay)
        cv2.imwrite(os.path.join(config['debug_dir'], f'{serial}_sam2_mask.png'),
                     (mask.astype(np.uint8) * 255))

    face_confidence = np.full(n_triangles, np.nan, dtype=np.float64)
    seen = vote_count > 0
    face_confidence[seen] = vote_sum[seen] / vote_count[seen]

    np.save(config['output_confidence'], face_confidence)
    np.save(config['output_visible_count'], vote_count)
    print(f"faces seen by >=1 camera: {seen.sum()}/{n_triangles}")
    print(f"faces with P_f >= 0.7: {(face_confidence >= 0.7).sum()}")
    print(f"faces with P_f <= 0.3 (and seen): {((face_confidence <= 0.3) & seen).sum()}")
    print("SAM2_WORKER_OK")


if __name__ == '__main__':
    main()
