"""Offline model-vs-empirical tag-to-tag diagnostic (Phase 1's quantitative
breakpoint, 2026-08-19 plan): re-runs rig_pose.py's live rigid-rig diagnostic
against a recorded session's logged raw `detections` instead of a live camera, so
today's CAD-derived rig_geometry.py constants can be scored against the 2.3deg
baseline (recorded 2026-08-05 with the old guessed geometry) without needing
hardware time.

Usage: python3 offline_tag_diagnostic.py --session data/c9_poke_session_20260821_v2
"""
import argparse
import itertools
import json
import os

import cv2
import numpy as np

import rig_geometry as rg
from single_tag_pose import build_object_points, solve_planar_pnp


def rotation_angle_deg(R):
    """Angle of the rotation R, in degrees, via the standard trace formula."""
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def tag_to_tag_empirical(R_cam_a, t_cam_a, R_cam_b, t_cam_b):
    """Empirical tag_a->tag_b transform from two simultaneous camera->tag poses,
    mirroring rig_pose.py's live diagnostic exactly."""
    R_emp_a_b = R_cam_a.T @ R_cam_b
    t_emp_a_b = R_cam_a.T @ (t_cam_b - t_cam_a)
    return R_emp_a_b, t_emp_a_b


def pairwise_diagnostics(poses_by_tag_id, tag_to_rig):
    """Given a dict {tag_id: (R_cam_tag, t_cam_tag)} of simultaneously-observed
    tags (e.g. from one camera in one recorded frame) and the model's tag->rig
    transforms, return a list of {id_a, id_b, rot_diff_deg, trans_diff_cm} for
    every pair of known tags seen together. Empty list if fewer than 2 known tags
    were seen (nothing to compare)."""
    known_ids = sorted(tag_id for tag_id in poses_by_tag_id if tag_id in tag_to_rig)
    results = []
    for id_a, id_b in itertools.combinations(known_ids, 2):
        R_cam_a, t_cam_a = poses_by_tag_id[id_a]
        R_cam_b, t_cam_b = poses_by_tag_id[id_b]
        R_emp, t_emp = tag_to_tag_empirical(R_cam_a, t_cam_a, R_cam_b, t_cam_b)
        R_model, t_model = rg.tag_to_tag_transform(id_a, id_b, tag_to_rig)

        R_diff = R_model.T @ R_emp
        rot_diff_deg = rotation_angle_deg(R_diff)
        trans_diff_cm = float(np.linalg.norm(t_emp - t_model)) * 100.0
        results.append({'id_a': id_a, 'id_b': id_b, 'rot_diff_deg': rot_diff_deg,
                         'trans_diff_cm': trans_diff_cm})
    return results


def solve_all_tags(tags_dict, object_points, camera_matrix, dist_coeffs, exclude_ambiguous=True):
    """Re-solve PnP for every logged tag detection in one camera/row's `tags` dict
    (`{tag_id: {corners, reproj_err_px}}`, as written by MultimodalRecorder/
    multi_cam_rig_pose.detect_known_tags). Corners were logged *after*
    apply_generator_canonical_correction was already applied at record time (see
    multi_cam_rig_pose.detect_known_tags), so it must NOT be re-applied here.

    By default, tags flagged `ambiguous` by solve_planar_pnp (near-fronto-parallel
    poses where the 2-solution PnP ambiguity isn't resolved -- single_tag_pose.py's
    own docstring, and C5's real-data finding of 100% ambiguous overhead-board
    detections) are dropped rather than fed into the diagnostic: an undetected
    ~180deg pose flip on one tag would swamp the rotation-error statistic with a
    detection-quality artifact, not a rig-geometry error.

    Returns {tag_id: (R_cam_tag, t_cam_tag)}, skipping any tag whose PnP fails or
    (by default) is ambiguous.
    """
    poses = {}
    for tag_id_str, info in tags_dict.items():
        image_points = np.array(info['corners'], dtype=np.float32)
        result = solve_planar_pnp(object_points, image_points, camera_matrix, dist_coeffs)
        if result is None:
            continue
        rvec, tvec, _reproj_err_px, ambiguous = result
        if exclude_ambiguous and ambiguous:
            continue
        R_cam_tag, _ = cv2.Rodrigues(rvec)
        poses[int(tag_id_str)] = (R_cam_tag, tvec.flatten())
    return poses


def run_session_diagnostic(session_dir, min_tags=2, exclude_ambiguous=True):
    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    with open(os.path.join(session_dir, 'manifest.jsonl')) as f:
        rows = [json.loads(line) for line in f]

    tag_size_m = camera_meta['tag_size_m']
    object_points = build_object_points(tag_size_m)
    rig_geom = camera_meta.get('rig_geometry', {})
    tag_to_rig = rg.build_tag_to_rig_transforms(
        radius_m=rig_geom.get('radius_m', rg.DEFAULT_RADIUS_M),
        tilt_deg=rig_geom.get('tilt_deg', rg.DEFAULT_TILT_DEG))

    camera_matrices = {}
    dist_coeffs_by_cam = {}
    for serial, meta in camera_meta.items():
        if not isinstance(meta, dict) or 'color_intrinsics' not in meta:
            continue
        camera_matrices[serial] = np.array(meta['color_intrinsics'], dtype=np.float64)
        dist_coeffs_by_cam[serial] = np.array(meta['dist_coeffs'], dtype=np.float64)

    all_results = []
    for row in rows:
        for serial, det in row.get('detections', {}).items():
            if not det or det.get('num_tags', 0) < min_tags or serial not in camera_matrices:
                continue
            poses = solve_all_tags(det['tags'], object_points, camera_matrices[serial],
                                    dist_coeffs_by_cam[serial], exclude_ambiguous=exclude_ambiguous)
            all_results.extend(pairwise_diagnostics(poses, tag_to_rig))

    return all_results, tag_to_rig, rig_geom


def parse_args():
    parser = argparse.ArgumentParser(
        description='Offline model-vs-empirical tag-to-tag diagnostic (Phase 1 breakpoint).')
    parser.add_argument('--session', required=True, type=str,
                         help='Recorded session directory containing manifest.jsonl + '
                              'camera_meta.json (both from a Phase-2-enabled recorder run).')
    parser.add_argument('--min-tags', default=2, type=int,
                         help='Only consider camera/row detections with at least this many '
                              'simultaneously-seen known tags.')
    parser.add_argument('--include-ambiguous', action='store_true',
                         help='Include PnP-ambiguous tag poses (near-fronto-parallel views where '
                              'solve_planar_pnp could not resolve the 2-solution ambiguity). '
                              'Off by default; pass this if excluding them leaves too little data '
                              '(as it does for every session recorded so far -- see Phase 1 plan notes).')
    return parser.parse_args()


def main():
    args = parse_args()
    results, tag_to_rig, rig_geom = run_session_diagnostic(
        args.session, args.min_tags, exclude_ambiguous=not args.include_ambiguous)

    if not results:
        print(f"No rows with >={args.min_tags} simultaneous known-tag detections found in "
              f"{args.session} -- nothing to diagnose.")
        return

    print(f"Session: {args.session}")
    print(f"Model geometry in force: radius={rig_geom.get('radius_m')} tilt_deg={rig_geom.get('tilt_deg')}")
    print(f"{len(results)} tag-pair instances across all rows/cameras.\n")

    by_pair = {}
    for r in results:
        by_pair.setdefault((r['id_a'], r['id_b']), []).append(r)

    for (id_a, id_b), rs in sorted(by_pair.items()):
        rot = np.array([r['rot_diff_deg'] for r in rs])
        trans = np.array([r['trans_diff_cm'] for r in rs])
        print(f"tag{id_a}<->tag{id_b}: n={len(rs)} "
              f"rot_diff_deg median={np.median(rot):.2f} mean={rot.mean():.2f} max={rot.max():.2f} | "
              f"trans_diff_cm median={np.median(trans):.2f} mean={trans.mean():.2f} max={trans.max():.2f}")

    all_rot = np.array([r['rot_diff_deg'] for r in results])
    all_trans = np.array([r['trans_diff_cm'] for r in results])
    print(f"\nOVERALL: n={len(results)} "
          f"rot_diff_deg median={np.median(all_rot):.2f} mean={all_rot.mean():.2f} | "
          f"trans_diff_cm median={np.median(all_trans):.2f} mean={all_trans.mean():.2f}")
    print("Baseline (2026-08-05, guessed geometry): 2.3 deg composed rotation error. Target: <= 1.5 deg.")


if __name__ == '__main__':
    main()
