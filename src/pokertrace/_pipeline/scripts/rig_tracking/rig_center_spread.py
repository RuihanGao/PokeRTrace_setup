"""Diagnostic (2026-10-11): how far apart do the three cameras independently
place `rig_center`, and does a different assumed rig tag size shrink that?

Experiment 1 of the rig-pose defect handoff. Each camera solves its own
camera->rig_center pose by joint multi-tag PnP (multi_tag_pnp.py) from only its
own detections; those are then mapped into the world frame with the session's
fitted extrinsics and compared. A tag-size error pushes each camera's estimate
along *its own* viewing ray, so the three estimates must disagree by tens of mm
if that is the bug -- a test that touches neither the table, the plush, nor the
tactile lever arm.

Because PnP translation is exactly linear in the assumed object scale, scaling
the tag size by k scales each camera's t_cam_rig by exactly k, with the rotation
unchanged. So the whole tag-size sweep can be done in closed form from a single
PnP solve per (frame, camera) -- no re-detection, no re-solving per k.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg
import rig_fusion
from single_tag_pose import apply_generator_canonical_correction
from multi_tag_pnp import solve_joint_multi_tag_pnp


def load_session(session_dir):
    meta = json.load(open(os.path.join(session_dir, 'camera_meta.json')))
    records = [json.loads(line) for line in open(os.path.join(session_dir, 'manifest.jsonl'))]
    return meta, records


def world_transforms(meta, world_serial, serials):
    edges = rig_fusion.parse_fitted_extrinsics(meta['fitted_extrinsics'])
    return rig_fusion.build_world_transforms(edges, world_serial, serials)


def per_camera_rig_centers(records, meta, serials, tag_size, tag_to_rig, min_tags=2):
    """For every frame where >=2 cameras each see >=`min_tags` tags, solve each
    camera's own camera->rig pose. Returns a list of dicts:
    {'index', 'per_cam': {serial: (R_cam_rig, t_cam_rig, reproj_px)}}.
    """
    out = []
    for rec in records:
        per_cam = {}
        for serial in serials:
            det = rec['detections'].get(serial) or {}
            tags = det.get('tags') or {}
            if len(tags) < min_tags:
                continue
            # NOTE: manifest corners are stored *already* canonical-corrected --
            # multi_cam_rig_pose.detect_known_tags applies
            # apply_generator_canonical_correction before writing `corners`. Do not
            # re-apply it here: np.roll(.,2) twice on 4 rows is the identity, which
            # silently un-corrects them (cost: a 18px-reproj red herring, 2026-10-11).
            corners = {int(tag_id): np.asarray(tag['corners'], dtype=np.float64)
                       for tag_id, tag in tags.items()}
            K = np.asarray(meta[serial]['color_intrinsics'], dtype=np.float64)
            dist = np.asarray(meta[serial]['dist_coeffs'], dtype=np.float64)
            solved = solve_joint_multi_tag_pnp(corners, tag_size, tag_to_rig, K, dist)
            if solved is None:
                continue
            per_cam[serial] = solved
        if len(per_cam) >= 2:
            out.append({'index': rec['index'], 'per_cam': per_cam})
    return out


def centers_in_world(frame, transforms, scale=1.0):
    """{serial: rig_center in world} at one frame, with the assumed tag size
    scaled by `scale` (exact: PnP translation is linear in object scale)."""
    centers = {}
    for serial, (_R_cam_rig, t_cam_rig, _err) in frame['per_cam'].items():
        R_w_c, t_w_c = transforms[serial]
        centers[serial] = R_w_c @ (scale * np.asarray(t_cam_rig)) + t_w_c
    return centers


def spread(centers):
    """Max pairwise distance between the cameras' rig_center estimates (m)."""
    pts = list(centers.values())
    return max(float(np.linalg.norm(a - b))
               for i, a in enumerate(pts) for b in pts[i + 1:])


def sweep_scale(frames, transforms, scales):
    rows = []
    for scale in scales:
        spreads = [spread(centers_in_world(f, transforms, scale)) for f in frames]
        rows.append((scale, float(np.median(spreads)), float(np.mean(spreads))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--output', default=None, help='Write the report here too.')
    parser.add_argument('--min-tags', type=int, default=2)
    args = parser.parse_args()

    meta, records = load_session(args.session)
    serials = [s for s in meta if len(s) == 12 and s.isdigit()]
    world_serial = serials[0]
    tag_size = meta['tag_size_m']
    geom = meta['rig_geometry']
    tag_to_rig = rg.build_tag_to_rig_transforms(
        radius_m=geom['radius_m'], tilt_deg=geom['tilt_deg'])
    transforms = world_transforms(meta, world_serial, serials)

    frames = per_camera_rig_centers(records, meta, serials, tag_size, tag_to_rig,
                                    min_tags=args.min_tags)

    lines = []
    def emit(s=''):
        print(s)
        lines.append(s)

    emit(f"session: {args.session}")
    emit(f"world frame: {world_serial}   tag_size: {tag_size * 1000:.2f} mm   "
         f"radius: {geom['radius_m'] * 1000:.2f} mm   tilt: {geom['tilt_deg']}deg")
    emit(f"frames with >=2 cameras each seeing >={args.min_tags} tags: {len(frames)}")
    emit()

    three = [f for f in frames if len(f['per_cam']) == 3]
    emit(f"frames with all 3 cameras: {len(three)}")

    spreads = np.array([spread(centers_in_world(f, transforms)) for f in frames])
    emit("per-camera rig_center disagreement at the CURRENT tag size "
         f"({tag_size * 1000:.1f} mm):")
    emit(f"  max pairwise distance: median {np.median(spreads) * 1000:.1f} mm   "
         f"p10 {np.percentile(spreads, 10) * 1000:.1f}   "
         f"p90 {np.percentile(spreads, 90) * 1000:.1f}   "
         f"max {spreads.max() * 1000:.1f}")
    emit()

    errs = {s: [] for s in serials}
    for f in frames:
        for serial, (_R, _t, err) in f['per_cam'].items():
            errs[serial].append(err)
    emit("per-camera joint-PnP reprojection error (px):")
    for serial in serials:
        if errs[serial]:
            e = np.array(errs[serial])
            emit(f"  {serial}: median {np.median(e):.3f}  p90 {np.percentile(e, 90):.3f}  "
                 f"n={len(e)}")
    emit()

    emit("tag-size sweep (assumed size -> median 3-camera disagreement):")
    scales = np.arange(0.70, 1.31, 0.02)
    rows = sweep_scale(frames, transforms, scales)
    best = min(rows, key=lambda r: r[1])
    for scale, med, mean in rows:
        mark = '  <-- min' if scale == best[0] else ''
        emit(f"  {tag_size * scale * 1000:6.2f} mm (k={scale:.2f}): "
             f"median {med * 1000:7.2f} mm   mean {mean * 1000:7.2f} mm{mark}")
    emit()
    emit(f"minimum disagreement at k={best[0]:.3f} -> implied tag size "
         f"{tag_size * best[0] * 1000:.2f} mm (median spread {best[1] * 1000:.2f} mm)")

    if args.output:
        with open(args.output, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"\nwrote {args.output}")


if __name__ == '__main__':
    main()
