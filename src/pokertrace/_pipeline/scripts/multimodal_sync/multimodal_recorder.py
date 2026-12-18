"""Buffer-free per-timestep recorder for the synchronized tuple (camera frames, rig pose,
tactile force) -- plan Phase 6.

Unlike tactile_recorder.TactileRecorder (buffers every sample in memory, exports one .npz at the
end), this writes each timestep's images and a manifest.jsonl row immediately -- same precedent
as multi_cam_rig_pose.py's incremental JSONL log -- since a multi-camera recording session can run
long enough that buffering every frame in memory isn't viable, and image write failures should be
visible immediately rather than only surfacing all at once at export time.

Designed to be called from rig_fusion_live.py's own loop (single process, already holds each
camera's latest frame in `cam['last_image']` and computes the fused rig pose there) rather than
subscribing to /camN/color/image_raw from a separate node -- see that script's docstring and the
plan's Phase 5/6 notes on the confirmed camera-ownership conflict with multi_camera.launch.

rig_pose is None whenever the caller has no fused estimate for this tick (e.g. no camera saw a
known tag) -- recorded as such rather than silently carrying forward a stale smoothed pose, so a
"no pose this tick" gap is visible in the recorded data instead of masked.
forces is None until at least one /tactile/sensor_data message has arrived (raw `calibrated`
values, not baseline-corrected -- see record_tactile.py/tactile_recorder.py for offset-corrected
export if that's needed downstream).
tactile_pose (added Phase 7, 2026-08-12) is the world-frame pose of the uSPa22 sensing point --
rig_pose composed with rig_geometry.tactile_point_in_rig_frame()'s rig->tactile offset, computed
by the caller (rig_fusion_live.py) the same way it already computes the on-screen tactile gizmo.
None under the same condition as rig_pose (no fused estimate this tick), for the same
don't-mask-gaps reason.

depth_images/detections (added Phase 2, 2026-08-19) -- depth_images is a per-serial 16-bit raw
(unscaled) depth array or None when no aligned depth frame arrived this tick (same gap
convention as rig_pose/forces, never held-last); written as a lossless 16-bit PNG alongside the
rgb frame. detections is a per-serial dict of {"tags": {tag_id: {"corners", "reproj_err_px"}},
"per_camera_rig_pose": (R, t) | None, "num_tags": int} -- the full per-tag detection picture
best_rig_estimate (multi_cam_rig_pose.py) computes internally but previously discarded down to a
single best pose, kept here so Phase 7's offline re-fusion has the raw data to work from.

camera_meta (constructor-only) is written once, eagerly, at construction -- per-serial
intrinsics/depth_scale, fitted_extrinsics.json contents, --tag-size, rig geometry constants, and
git commit -- so a session is reproducible without guessing which calibration was live.
"""
import json
import os

import cv2
import numpy as np

TAXEL_COUNT = 4
AXES_PER_TAXEL = 3


def _pose_to_json(rig_pose):
    if rig_pose is None:
        return None
    R, t = rig_pose
    return {"R": np.asarray(R).tolist(), "t": np.asarray(t).flatten().tolist()}


def _forces_to_json(forces):
    if forces is None:
        return None
    forces = np.asarray(forces)
    if forces.shape != (TAXEL_COUNT, AXES_PER_TAXEL):
        raise ValueError(f"expected forces shape ({TAXEL_COUNT}, {AXES_PER_TAXEL}), "
                          f"got {forces.shape}")
    return forces.tolist()


def _detections_to_json(detections):
    result = {}
    for serial, det in detections.items():
        result[serial] = {
            "tags": {str(tag_id): {"corners": tag["corners"],
                                    "reproj_err_px": float(tag["reproj_err_px"])}
                      for tag_id, tag in det["tags"].items()},
            "per_camera_rig_pose": _pose_to_json(det["per_camera_rig_pose"]),
            "num_tags": int(det["num_tags"]),
        }
    return result


class MultimodalRecorder:
    def __init__(self, output_dir, camera_serials, image_writer=cv2.imwrite, camera_meta=None):
        if os.path.exists(output_dir) and os.listdir(output_dir):
            raise FileExistsError("Recording directory must be empty: " + str(output_dir))
        self.output_dir = output_dir
        self.camera_serials = list(camera_serials)
        self.image_writer = image_writer
        self._frame_dirs = {}
        for serial in self.camera_serials:
            frame_dir = os.path.join(output_dir, "frames", serial)
            os.makedirs(frame_dir, exist_ok=True)
            self._frame_dirs[serial] = frame_dir
        self._manifest_path = os.path.join(output_dir, "manifest.jsonl")
        self._manifest_file = open(self._manifest_path, "x")
        self._count = 0
        if camera_meta is not None:
            # Written once, eagerly, here -- not per-timestep -- so a session is
            # reproducible even if recording is interrupted after the first frame.
            with open(os.path.join(output_dir, "camera_meta.json"), "w") as f:
                json.dump(camera_meta, f)

    def __len__(self):
        return self._count

    def add_timestep(self, t, images, rig_pose, forces, tactile_pose, depth_images, detections):
        if set(images.keys()) != set(self.camera_serials):
            raise ValueError(f"expected images for {sorted(self.camera_serials)}, "
                              f"got {sorted(images.keys())}")
        forces_json = _forces_to_json(forces)  # validate before writing any images

        index = self._count
        image_paths = {}
        for serial, image in images.items():
            rel_path = os.path.join("frames", serial, f"rgb_{index:06d}.png")
            self.image_writer(os.path.join(self.output_dir, rel_path), image)
            image_paths[serial] = rel_path

        depth_paths = {}
        for serial, depth_image in depth_images.items():
            if depth_image is None:  # no aligned depth frame this tick -- gap, not held-last
                depth_paths[serial] = None
                continue
            rel_path = os.path.join("frames", serial, f"depth_{index:06d}.png")
            self.image_writer(os.path.join(self.output_dir, rel_path), depth_image)
            depth_paths[serial] = rel_path

        record = {
            "index": index,
            "t": t,
            "image_paths": image_paths,
            "depth_paths": depth_paths,
            "rig_pose": _pose_to_json(rig_pose),
            "forces": forces_json,
            "tactile_pose": _pose_to_json(tactile_pose),
            "detections": _detections_to_json(detections),
        }
        self._manifest_file.write(json.dumps(record) + "\n")
        self._manifest_file.flush()
        self._count += 1
        return record

    def close(self):
        self._manifest_file.close()
