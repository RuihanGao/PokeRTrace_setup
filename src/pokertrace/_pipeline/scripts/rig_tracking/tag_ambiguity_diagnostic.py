"""Phase 6 follow-up diagnostic: reprocess a recorded session's raw per-tag corner
detections through solve_planar_pnp + rig_geometry to check whether the huge jitter
pose_jitter_breakpoint.py found in the *fused* rig_pose is continuous noise or the
classic planar-PnP flip ambiguity single_tag_pose.solve_planar_pnp's own docstring
already describes (discovered 2026-08-05 for a different symptom -- rig_pose.py's
tag-to-tag rotation diagnostic swinging 34-156 deg frame to frame).

Two numbers, per session:
  - ambiguous fraction: of every raw tag detection re-solved here, what fraction does
    solve_planar_pnp itself flag as ambiguous (its own 2nd-candidate-within-1px
    uncertainty signal)?
  - same-camera tag-pair disagreement: when a single camera sees >=2 of the rig's 3
    known tags in the same frame, how much do their independently-composed
    camera->rig_center poses disagree? Since all 3 tags are rigid on the same
    physical rig, at the same instant, from the same camera, these should agree to
    within detection noise (a few mm / a few degrees) if the geometry model and pose
    solve are both correct -- a large, systematic disagreement here can't be
    attributed to sensor noise.

Manual diagnostic tool, not unit-tested -- same precedent as quantify_pose_oscillation.py
/ bandwidth_check.py: no new reshape/parsing logic beyond single_tag_pose.solve_planar_pnp
and rig_geometry, both already covered by their own modules' tests. Needs each session's
camera_meta.json (color_intrinsics/dist_coeffs, written once at record time) plus the raw
per-tag corners already stored in manifest.jsonl's `detections` field (Phase 2) -- no
re-detection against original images needed.
"""
import argparse
import json

import cv2
import numpy as np

import extrinsics_fit as ef
import rig_geometry as rg
from single_tag_pose import apply_generator_canonical_correction, build_object_points, solve_planar_pnp

SERIALS = ('104122064031', '104122064169', '145522066514')


def analyze_session(session_dir):
    with open(f"{session_dir}/camera_meta.json") as f:
        meta = json.load(f)
    tag_size = meta.get("tag_size_m", 0.018)
    rig_geom = meta.get("rig_geometry", {"radius_m": rg.DEFAULT_RADIUS_M, "tilt_deg": rg.DEFAULT_TILT_DEG})
    tag_to_rig = rg.build_tag_to_rig_transforms(radius_m=rig_geom["radius_m"], tilt_deg=rig_geom["tilt_deg"])
    object_points = build_object_points(tag_size)

    rows = []
    with open(f"{session_dir}/manifest.jsonl") as f:
        for line in f:
            rows.append(json.loads(line))

    n_tags_total = 0
    n_ambiguous = 0
    disagreements_deg = []

    for serial in SERIALS:
        if serial not in meta:
            continue
        K = np.array(meta[serial]["color_intrinsics"])
        dist = np.array(meta[serial]["dist_coeffs"])
        for row in rows:
            tags = row["detections"].get(serial, {}).get("tags", {})
            estimates = {}
            for tag_id_str, tag_data in tags.items():
                tag_id = int(tag_id_str)
                if tag_id not in tag_to_rig:
                    continue
                corners = np.array(tag_data["corners"], dtype=np.float32)
                corners = apply_generator_canonical_correction(corners)
                result = solve_planar_pnp(object_points, corners, K, dist)
                if result is None:
                    continue
                rvec, tvec, _, ambiguous = result
                n_tags_total += 1
                n_ambiguous += int(ambiguous)
                R_cam_tag, _ = cv2.Rodrigues(rvec)
                R_tag_rig, t_tag_rig = tag_to_rig[tag_id]
                R_cam_rig, t_cam_rig = rg.camera_to_rig_pose(
                    R_cam_tag, tvec.flatten(), R_tag_rig, t_tag_rig)
                estimates[tag_id] = (R_cam_rig, t_cam_rig)

            ids = list(estimates.keys())
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    R_a, _ = estimates[ids[i]]
                    R_b, _ = estimates[ids[j]]
                    disagreements_deg.append(ef.rotation_angle_deg(R_a.T @ R_b))

    return {
        "session_dir": session_dir,
        "n_tags_total": n_tags_total,
        "n_ambiguous": n_ambiguous,
        "ambiguous_fraction": n_ambiguous / n_tags_total if n_tags_total else float("nan"),
        "disagreements_deg": np.array(disagreements_deg),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dirs", nargs="+")
    args = parser.parse_args()

    for session_dir in args.session_dirs:
        result = analyze_session(session_dir)
        d = result["disagreements_deg"]
        print(f"{session_dir}")
        print(f"  ambiguous fraction: {result['n_ambiguous']}/{result['n_tags_total']} "
              f"({100*result['ambiguous_fraction']:.1f}%)")
        if len(d):
            print(f"  same-camera tag-pair disagreement (deg): median={np.median(d):.1f} "
                  f"mean={d.mean():.1f} max={d.max():.1f} (n={len(d)})")
        else:
            print("  no same-camera multi-tag frames to compare")


if __name__ == "__main__":
    main()
