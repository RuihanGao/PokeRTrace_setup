"""Offline joint multi-camera re-solve of a recorded session's rig poses
(2026-10-11, c10 rig-pose defect).

`rig_fusion_live.py` records each camera's pose with
`multi_cam_rig_pose.summarize_detections`, which picks the SINGLE
lowest-reprojection-error tag and composes tag->rig through it. That is exactly
the configuration Phase 6 showed to be ~100% ambiguous: a single tag's 4
coplanar corners give two IPPE candidates tied to within 0.07-0.16px, so the
solver picks between them essentially at random, frame to frame. The symptom in
c10 is a tube axis that wobbles to p90 = 30 deg off vertical on a rig the
operator held near-vertical throughout, and a rig_center biased ~34mm low.

`offline_refusion.fuse_session_joint` already implements the fix -- one robust
reprojection-error solve per timestamp over every visible (camera, tag, corner)
observation at once -- but nothing ran it for the c10 export. This module is the
thin wrapper that does, writing the result into the manifest under a NEW field
so the original single-tag pose and all raw detections stay byte-identical and
the re-solve is re-runnable.

Downstream, use `dataset_export.py --pose-source joint --tactile-offset-m <measured>`.
This explicitly derives matching tactile/contact/force geometry; it never reuses raw tactile data.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from offline_refusion import fuse_session_joint

DEFAULT_POSE_FIELD = 'rig_pose_joint'


def _pose_to_json(pose):
    if pose is None:
        return None
    return {'R': np.asarray(pose['R'], dtype=float).tolist(),
            't': np.asarray(pose['t'], dtype=float).tolist()}


def refuse_rows(session_dir, world_serial, pose_field=DEFAULT_POSE_FIELD,
                serials=None, robust_scale_px=5.0):
    """Return the session's manifest rows with `pose_field` added to each.

    Every other field -- crucially `detections` and the original `rig_pose` --
    is passed through untouched, so this is safe to re-run and the single-tag
    pose remains available for comparison.
    """
    manifest_path = os.path.join(session_dir, 'manifest.jsonl')
    rows = [json.loads(line) for line in open(manifest_path)]
    fused = fuse_session_joint(session_dir, world_serial, serials=serials,
                               robust_scale_px=robust_scale_px)
    if len(fused) != len(rows):
        raise ValueError(f"re-solve returned {len(fused)} poses for {len(rows)} manifest rows")

    for row, pose in zip(rows, fused):
        row[pose_field] = _pose_to_json(pose)
    return rows


def write_rows(session_dir, rows, backup=True):
    manifest_path = os.path.join(session_dir, 'manifest.jsonl')
    if backup:
        backup_path = manifest_path + '.pre_joint_refusion'
        if not os.path.exists(backup_path):
            shutil.copy2(manifest_path, backup_path)
    tmp = manifest_path + '.tmp'
    with open(tmp, 'w') as fh:
        for row in rows:
            fh.write(json.dumps(row) + '\n')
    os.replace(tmp, manifest_path)
    return manifest_path


def summarize(rows, pose_field=DEFAULT_POSE_FIELD):
    def axis_stats(field):
        axes = [np.asarray(r[field]['R'])[:, 2] for r in rows if r.get(field) is not None]
        if not axes:
            return None
        axes = np.asarray(axes)
        mean = axes.mean(axis=0)
        mean /= np.linalg.norm(mean)
        ang = np.degrees(np.arccos(np.clip(axes @ mean, -1, 1)))
        return len(axes), float(np.median(ang)), float(np.percentile(ang, 90))

    return {'single_tag': axis_stats('rig_pose'), 'joint': axis_stats(pose_field)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--world-serial', default='104122064031')
    parser.add_argument('--pose-field', default=DEFAULT_POSE_FIELD)
    parser.add_argument('--write', action='store_true',
                        help='Write the field back into the session manifest '
                             '(a .pre_joint_refusion backup is kept).')
    args = parser.parse_args()

    rows = refuse_rows(args.session, args.world_serial, pose_field=args.pose_field)
    stats = summarize(rows, args.pose_field)
    for key, s in stats.items():
        if s is None:
            print(f"{key}: no poses")
            continue
        n, med, p90 = s
        print(f"{key:<12} n={n:5d}   axis scatter about its own mean: "
              f"median {med:5.2f} deg   p90 {p90:5.2f} deg")

    if args.write:
        path = write_rows(args.session, rows)
        print(f"wrote {path} (field '{args.pose_field}')")
    else:
        print("(dry run -- pass --write to update the manifest)")


if __name__ == '__main__':
    main()
