"""Phase 8 "quantify before designing" step: reprocess a recorded session's
rig_pose sequence into a frame-to-frame delta series (translation in meters,
rotation in degrees) to characterize whether the reported oscillation is
translational, rotational, or both, and to get real measurement-noise
estimates instead of guessing constants when rig_kalman.py is tuned.

Manual diagnostic tool, not unit-tested -- same precedent as
tactile_sensor/watch_peak.py (Phase 3): it has no new reshape/parsing logic
beyond plain json + extrinsics_fit.rotation_angle_deg, which are already
covered by their own modules' tests.
"""
import argparse
import json

import numpy as np

import extrinsics_fit as ef


def load_rig_poses(manifest_path):
    """Read {index: (R, t)} for every row in manifest.jsonl with a non-null
    rig_pose, preserving row index (so callers can detect multi-frame gaps
    instead of silently treating them as single-frame deltas)."""
    poses = {}
    with open(manifest_path) as f:
        for line in f:
            row = json.loads(line)
            if row['rig_pose'] is None:
                continue
            poses[row['index']] = (np.array(row['rig_pose']['R']),
                                    np.array(row['rig_pose']['t']))
    return poses


def consecutive_pose_deltas(poses):
    """poses: {index: (R, t)}. Returns (trans_deltas_m, rot_deltas_deg,
    num_gaps_skipped) computed only over index pairs exactly 1 apart --
    a gap (missing rig_pose in between) means the delta spans more than one
    frame of real motion, not pure frame-to-frame noise, so it is excluded
    rather than silently averaged in."""
    indices = sorted(poses)
    trans_deltas = []
    rot_deltas = []
    num_gaps_skipped = 0
    for prev_idx, curr_idx in zip(indices, indices[1:]):
        if curr_idx - prev_idx != 1:
            num_gaps_skipped += 1
            continue
        R_prev, t_prev = poses[prev_idx]
        R_curr, t_curr = poses[curr_idx]
        trans_deltas.append(np.linalg.norm(t_curr - t_prev))
        rot_deltas.append(ef.rotation_angle_deg(R_prev.T @ R_curr))
    return np.array(trans_deltas), np.array(rot_deltas), num_gaps_skipped


def summarize(name, values):
    return (f"{name}: mean={values.mean():.5f} std={values.std():.5f} "
            f"max={values.max():.5f} (n={len(values)})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', nargs='?',
                         default='data/phase6_breakpoint/manifest.jsonl')
    args = parser.parse_args()

    poses = load_rig_poses(args.manifest)
    trans_deltas, rot_deltas, num_gaps_skipped = consecutive_pose_deltas(poses)

    print(f"Loaded {len(poses)} non-null rig_pose rows from {args.manifest}")
    print(f"Consecutive-frame pairs used: {len(trans_deltas)} "
          f"({num_gaps_skipped} multi-frame gap(s) skipped)")
    print(summarize("translation delta (m)", trans_deltas))
    print(summarize("rotation delta (deg)", rot_deltas))

    trans_outliers = trans_deltas[trans_deltas > 5 * np.median(trans_deltas)]
    rot_outliers = rot_deltas[rot_deltas > 90.0]
    print(f"Translation outliers (>5x median): {len(trans_outliers)} "
          f"-> {sorted(trans_outliers, reverse=True)[:5]}")
    print(f"Rotation outliers (>90 deg, likely axis-flip): {len(rot_outliers)} "
          f"-> {sorted(rot_outliers, reverse=True)[:5]}")
