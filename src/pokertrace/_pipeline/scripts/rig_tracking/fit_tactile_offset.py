"""Diagnostic (2026-10-11): re-fit the rig_center -> contact-face lever arm, per
poke, using the joint multi-tag rig pose.

The earlier attempt (plan, "Open defect: the tactile offset is ~61mm too long")
fitted 81mm but got *inconsistent* per-poke answers (19/43/48/73/77mm), which is
why it was dismissed. That fit ran on the shipped single-tag pose, whose axis
wobbles to p90 = 30 deg off vertical because a single tag's 4 coplanar corners
cannot resolve the planar-pose ambiguity (Phase 6). The joint multi-tag solve
(multi_tag_pnp.py) brings that to p90 = 7 deg.

If the per-poke estimates now agree, the lever arm is a real constant and the
earlier inconsistency was pose noise. If they still scatter, the lever arm is
not the defect.

The fit is: choose the offset d minimising the distance from
rig_center - d * Z_rig to the plush template surface, over the frames of one
dwell. Also fits a free 3-DoF offset vector, whose lateral terms should be ~0
if the direction is right.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg
import rig_fusion
from multi_tag_pnp import solve_joint_multi_tag_pnp
from rig_center_spread import load_session, world_transforms
from rig_height_audit import table_height_fn, load_obj_vertices


def load_template_kdtree(package_dir):
    from scipy.spatial import cKDTree
    verts = load_obj_vertices(os.path.join(package_dir, 'scene', 'plush_template_world.obj'))
    return cKDTree(verts), verts


def solve_joint_poses(meta, records, serials, transforms):
    """{frame_index: (R_world_rig, t_world_rig)} from per-camera joint multi-tag PnP."""
    tag_size = meta['tag_size_m']
    geom = meta['rig_geometry']
    tag_to_rig = rg.build_tag_to_rig_transforms(
        radius_m=geom['radius_m'], tilt_deg=geom['tilt_deg'])
    out = {}
    for rec in records:
        estimates = {}
        for serial in serials:
            det = rec['detections'].get(serial) or {}
            tags = det.get('tags') or {}
            if len(tags) < 2:
                continue
            corners = {int(t): np.asarray(v['corners'], dtype=np.float64)
                       for t, v in tags.items()}
            K = np.asarray(meta[serial]['color_intrinsics'], dtype=np.float64)
            dist = np.asarray(meta[serial]['dist_coeffs'], dtype=np.float64)
            solved = solve_joint_multi_tag_pnp(corners, tag_size, tag_to_rig, K, dist)
            if solved is None:
                continue
            R_cr, t_cr, err = solved
            estimates[serial] = {'R_cam_rig': R_cr, 't_cam_rig': t_cr,
                                 'reproj_err_px': err, 'num_tags_seen': len(corners)}
        if not estimates:
            continue
        fused = rig_fusion.fuse_rig_estimates(estimates, transforms)
        out[rec['index']] = (fused['R'], fused['t'])
    return out


def dwell_intervals(force_csv, min_len=10, gap=3):
    rows = list(csv.DictReader(open(force_csv)))
    flagged = [i for i, r in enumerate(rows)
               if r['contact_flag'] not in ('', '0', '0.0', 'False')]
    groups, cur = [], [flagged[0]]
    for a, b in zip(flagged, flagged[1:]):
        if b - a <= gap:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)
    return [g for g in groups if len(g) >= min_len]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--package', required=True)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    meta, records = load_session(args.session)
    serials = [s for s in meta if len(s) == 12 and s.isdigit()]
    transforms = world_transforms(meta, serials[0], serials)
    poses = solve_joint_poses(meta, records, serials, transforms)
    tree, verts = load_template_kdtree(args.package)
    height, _ = table_height_fn(args.package)

    groups = dwell_intervals(os.path.join(args.package, 'rig', 'force.csv'))

    lines = []
    def emit(s=''):
        print(s)
        lines.append(s)

    emit(f"joint multi-tag poses solved for {len(poses)} frames")
    emit(f"{len(groups)} dwell intervals: {[(g[0], g[-1]) for g in groups]}")
    emit()

    offsets = np.arange(0.0, 0.200, 0.0005)
    emit(f"{'poke':<6}{'frames':>8}{'best offset mm':>17}{'median dist mm':>17}"
         f"{'tip height mm':>16}")

    per_poke = []
    for gi, group in enumerate(groups, 1):
        idxs = [i for i in group if i in poses]
        if not idxs:
            emit(f"{gi:<6}{0:>8}   (no joint pose)")
            continue
        centres = np.array([poses[i][1] for i in idxs])
        zaxes = np.array([poses[i][0][:, 2] for i in idxs])
        best, best_d = None, None
        for d in offsets:
            tips = centres - d * zaxes
            dist, _ = tree.query(tips)
            med = float(np.median(dist))
            if best is None or med < best:
                best, best_d = med, d
        tips = centres - best_d * zaxes
        emit(f"{gi:<6}{len(idxs):>8}{best_d * 1000:17.1f}{best * 1000:17.2f}"
             f"{np.median(height(tips)):16.1f}")
        per_poke.append(best_d * 1000)

    emit()
    if per_poke:
        p = np.asarray(per_poke)
        emit(f"per-poke offsets: {np.round(p, 1).tolist()} mm")
        emit(f"  mean {p.mean():.1f}  std {p.std():.1f}  spread {p.max() - p.min():.1f} mm")
        emit(f"  coded DEFAULT_TACTILE_OFFSET_M = {rg.DEFAULT_TACTILE_OFFSET_M * 1000:.1f} mm")

    # Free 3-DoF offset, fitted jointly over all dwell frames.
    all_idx = [i for g in groups for i in g if i in poses]
    centres = np.array([poses[i][1] for i in all_idx])
    Rs = np.array([poses[i][0] for i in all_idx])
    from scipy.optimize import least_squares

    def residual(v):
        tips = centres + np.einsum('nij,j->ni', Rs, v)
        dist, _ = tree.query(tips)
        return dist

    sol = least_squares(residual, x0=np.array([0.0, 0.0, -0.09]), method='lm')
    emit()
    emit(f"free 3-DoF offset in the rig frame: {np.round(sol.x * 1000, 2).tolist()} mm")
    emit(f"  |offset| {np.linalg.norm(sol.x) * 1000:.1f} mm, "
         f"lateral {np.hypot(*sol.x[:2]) * 1000:.2f} mm, "
         f"median residual {np.median(np.abs(sol.fun)) * 1000:.2f} mm")

    if args.output:
        with open(args.output, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"\nwrote {args.output}")


if __name__ == '__main__':
    main()
