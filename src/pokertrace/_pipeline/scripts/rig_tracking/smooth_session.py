"""Phase 7 (2026-08-24): rewrite a recorded session's manifest, adding
`rig_pose_smoothed` / `tactile_pose_smoothed` fields computed via joint
multi-camera spatial fusion (offline_refusion.fuse_session_joint) + SE(3) RTS
temporal smoothing (rig_smoother_offline), WITHOUT touching any raw field --
so playback_session.py / scene_visualizer_3d.py can render either, and a bad
smoothing run is never destructive: the original session directory (and its
manifest.jsonl) is never written to; this always writes a NEW output
directory.

`frames/`/`depth/` (the actual image data, can be large) are symlinked into
the output directory rather than copied, and camera_meta.json is copied
as-is -- so the output directory is immediately usable by
playback_session.py/scene_visualizer_3d.py without any code changes there
(they resolve image_paths relative to the manifest's own directory).

Usage: python3 scripts/rig_tracking/smooth_session.py --session data/<session>
    [--output data/<session>_smoothed] [--world-serial 104122064031]
"""
import argparse
import json
import os

import numpy as np

import offline_refusion as orf
import rig_geometry as rg
from rig_smoother_offline import online_and_smoothed_session

DEFAULT_WORLD_SERIAL = "104122064031"
DEFAULT_FILTER_KWARGS = dict(measurement_noise_pos=(7e-5) ** 2, measurement_noise_rot=np.radians(0.3) ** 2,
                              process_noise_vel_lin=1e-4, process_noise_vel_ang=1e-3)


def pose_to_json(R, t):
    return {"R": np.asarray(R).tolist(), "t": np.asarray(t).flatten().tolist()}


def augment_rows_with_smoothed_poses(rows, smoothed_rig_poses,
                                      tactile_offset_m=rg.DEFAULT_TACTILE_OFFSET_M):
    """rows: already-loaded manifest rows (list of dict). smoothed_rig_poses:
    same-length list of (R, t) world-frame smoothed rig-center pose, or None
    for a row with no smoothed estimate. Returns NEW row dicts (originals
    never mutated) with 'rig_pose_smoothed'/'tactile_pose_smoothed' added --
    every pre-existing key, including the raw 'rig_pose', is carried through
    unchanged. 'tactile_pose_smoothed' is composed the same way
    rig_fusion_live.py's --record branch composes the raw 'tactile_pose'
    field, via rig_geometry.tactile_point_in_rig_frame.
    """
    if len(rows) != len(smoothed_rig_poses):
        raise ValueError(f"augment_rows_with_smoothed_poses: {len(rows)} rows but "
                          f"{len(smoothed_rig_poses)} smoothed poses")

    R_tac_off, t_tac_off = rg.tactile_point_in_rig_frame(tactile_offset_m)

    result = []
    for row, pose in zip(rows, smoothed_rig_poses):
        new_row = dict(row)
        if pose is None:
            new_row["rig_pose_smoothed"] = None
            new_row["tactile_pose_smoothed"] = None
        else:
            R_rig, t_rig = pose
            new_row["rig_pose_smoothed"] = pose_to_json(R_rig, t_rig)
            R_tac, t_tac = rg.compose_poses(R_rig, t_rig, R_tac_off, t_tac_off)
            new_row["tactile_pose_smoothed"] = pose_to_json(R_tac, t_tac)
        result.append(new_row)
    return result


def smooth_session_rows(session_dir, world_serial=DEFAULT_WORLD_SERIAL, filter_kwargs=None,
                         tactile_offset_m=rg.DEFAULT_TACTILE_OFFSET_M):
    """Load a session's manifest, run joint spatial fusion + SE(3) RTS
    smoothing, and return the augmented rows (see
    augment_rows_with_smoothed_poses) -- does not write anything to disk."""
    with open(os.path.join(session_dir, "manifest.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    timestamps = [row["t"] for row in rows]

    fused = orf.fuse_session_joint(session_dir, world_serial=world_serial)
    raw = [None if f is None else (f["R"], f["t"]) for f in fused]
    _, smoothed = online_and_smoothed_session(raw, timestamps,
                                               filter_kwargs=filter_kwargs or DEFAULT_FILTER_KWARGS)

    return augment_rows_with_smoothed_poses(rows, smoothed, tactile_offset_m=tactile_offset_m)


def write_smoothed_session(session_dir, output_dir, world_serial=DEFAULT_WORLD_SERIAL,
                            filter_kwargs=None, tactile_offset_m=rg.DEFAULT_TACTILE_OFFSET_M):
    """Materialize a smoothed session at `output_dir`: symlinks to the
    original frames/depth directories + a copy of camera_meta.json (so
    existing playback tools work unchanged) plus the augmented manifest.jsonl.
    Never writes to `session_dir` itself."""
    os.makedirs(output_dir, exist_ok=True)

    for entry in ("frames", "depth"):
        src = os.path.join(session_dir, entry)
        dst = os.path.join(output_dir, entry)
        if os.path.isdir(src) and not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)

    camera_meta_src = os.path.join(session_dir, "camera_meta.json")
    with open(camera_meta_src) as f:
        camera_meta = json.load(f)
    with open(os.path.join(output_dir, "camera_meta.json"), "w") as f:
        json.dump(camera_meta, f)

    rows = smooth_session_rows(session_dir, world_serial=world_serial, filter_kwargs=filter_kwargs,
                                tactile_offset_m=tactile_offset_m)
    with open(os.path.join(output_dir, "manifest.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=str,
                         help="Recorded session directory (must contain manifest.jsonl + "
                              "camera_meta.json from a Phase-2-enabled recorder run).")
    parser.add_argument("--output", type=str, default=None,
                         help="Output directory for the smoothed session. Defaults to "
                              "'<session>_smoothed'. Never the same as --session.")
    parser.add_argument("--world-serial", default=DEFAULT_WORLD_SERIAL, type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    session_dir = args.session.rstrip("/")
    output_dir = args.output or f"{session_dir}_smoothed"
    if os.path.abspath(output_dir) == os.path.abspath(session_dir):
        raise ValueError("--output must not be the same directory as --session "
                          "(this tool never writes to the original session)")

    write_smoothed_session(session_dir, output_dir, world_serial=args.world_serial)
    print(f"Wrote smoothed session to {output_dir}")


if __name__ == "__main__":
    main()
