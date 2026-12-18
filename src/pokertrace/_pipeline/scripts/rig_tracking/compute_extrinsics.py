"""Fit averaged camera-pair extrinsics from multi_cam_rig_pose.py-recorded JSONL
samples (plan step 5, method b: reuse the rig itself instead of a separate
ChArUco stereo calibration).

Run this once enough rig placements/orientations have been recorded during a
multi_cam_rig_pose.py session (or several sessions -- records simply accumulate
in the same JSONL file) with >=2 cameras simultaneously seeing known tags.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

import extrinsics_fit as ef


def parse_args():
    parser = argparse.ArgumentParser(
        description='Fit averaged camera-pair extrinsics from recorded pairwise '
                    'rig-pose samples.')
    parser.add_argument('--input', required=True, type=str,
                         help='JSONL file written by multi_cam_rig_pose.py (--output).')
    parser.add_argument('--output', default=None, type=str,
                         help='Optional path to save fitted extrinsics as JSON '
                              '(one entry per camera pair). Always printed to stdout.')
    parser.add_argument('--max-reproj-err-px', default=None, type=float,
                         help='Drop samples where either tag reprojection error '
                              'exceeds this (px). Default: keep all samples.')
    parser.add_argument('--drop-ambiguous', action='store_true',
                         help='Drop samples where either camera flagged its tag pose '
                              'as ambiguous (planar-PnP flip ambiguity). Only affects '
                              'entries recorded with the ambiguous_a/ambiguous_b '
                              'fields; older records without them are always kept.')
    parser.add_argument('--no-robust', action='store_true',
                         help='Use a plain mean/chordal average instead of the default '
                              'MAD-based outlier-rejecting fit. The planar-PnP flip '
                              'ambiguity can otherwise contaminate samples with near-'
                              '180-degree wrong-side poses.')
    return parser.parse_args()


def load_samples(path):
    """Group JSONL records by (cam_a, cam_b) pair, preserving each record's own
    ordering of cam_a/cam_b (set by multi_cam_rig_pose.py from --serials order),
    so all samples for a given pair share the same relative-pose direction.
    """
    samples_by_pair = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            samples_by_pair[(entry['cam_a'], entry['cam_b'])].append(entry)
    return samples_by_pair


def filter_samples(entries, max_reproj_err_px, drop_ambiguous=False):
    filtered = list(entries)
    if max_reproj_err_px is not None:
        filtered = [e for e in filtered
                    if e['reproj_err_px_a'] <= max_reproj_err_px
                    and e['reproj_err_px_b'] <= max_reproj_err_px]
    if drop_ambiguous:
        filtered = [e for e in filtered
                    if not e.get('ambiguous_a', False) and not e.get('ambiguous_b', False)]
    return filtered


def fit_pair(entries, robust=True):
    """Fit one averaged (R, t) camera_a->camera_b extrinsic from a list of
    recorded JSONL entries for a single camera pair. Robust by default: rejects
    planar-PnP flip-ambiguity outliers via MAD-based trimming (see
    extrinsics_fit.average_relative_poses_robust) before averaging.
    """
    poses = [(np.array(e['pose_a_b']['R']), np.array(e['pose_a_b']['t'])) for e in entries]
    if robust:
        R_avg, t_avg, n_inliers, n_total = ef.average_relative_poses_robust(poses)
        if n_inliers < n_total:
            print(f"  (robust fit: rejected {n_total - n_inliers}/{n_total} outlier samples)")
        return R_avg, t_avg
    return ef.average_relative_poses(poses)


def main():
    args = parse_args()
    samples_by_pair = load_samples(args.input)

    if not samples_by_pair:
        print(f"No samples found in {args.input} -- run multi_cam_rig_pose.py with "
              f">=2 cameras seeing the rig simultaneously first.")
        return

    results = {}
    for (serial_a, serial_b), entries in samples_by_pair.items():
        filtered = filter_samples(entries, args.max_reproj_err_px, args.drop_ambiguous)
        if not filtered:
            print(f"{serial_a}->{serial_b}: 0/{len(entries)} samples survive filtering, skipping")
            continue
        R_a_b, t_a_b = fit_pair(filtered, robust=not args.no_robust)
        results[f"{serial_a}->{serial_b}"] = {'R': R_a_b.tolist(), 't': t_a_b.tolist()}
        print(f"{serial_a}->{serial_b}: fit from {len(filtered)}/{len(entries)} samples")
        print(f"  R=\n{R_a_b}")
        print(f"  t={t_a_b} (dist={np.linalg.norm(t_a_b):.4f} m)")

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Saved fitted extrinsics to {args.output}")


if __name__ == '__main__':
    main()
