"""Diagnostic (2026-10-11): where does rig_center sit above the table, under
each available way of solving it?

Compares, frame by frame, on the same table plane and the same lever arm:
  * `shipped`     -- the pose in data/packages/<pkg>/rig/rig_pose.csv
  * `live-single` -- the session's recorded per-camera single-tag poses
                     (multi_cam_rig_pose.summarize_detections picks the single
                     lowest-reprojection-error tag, then composes tag->rig)
  * `joint-multi` -- multi_tag_pnp.solve_joint_multi_tag_pnp, one solve per
                     camera using ALL that camera's visible tag corners at once

Heights are signed distance to scene/table_plane.json, sign flipped so the
plush template is positive.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg
import rig_fusion
from multi_tag_pnp import solve_joint_multi_tag_pnp
from rig_center_spread import load_session, world_transforms


def table_height_fn(package_dir):
    """Returns height(points Nx3) -> signed mm above the table, plush positive."""
    plane = json.load(open(os.path.join(package_dir, 'scene', 'table_plane.json')))
    n = np.asarray(plane['normal'], dtype=float)
    d = float(plane['d'])
    n_norm = np.linalg.norm(n)
    n, d = n / n_norm, d / n_norm

    # Fix the sign using the template itself: the plush must be above the table.
    verts = load_obj_vertices(os.path.join(package_dir, 'scene', 'plush_template_world.obj'))
    sign = 1.0 if np.median(verts @ n + d) > 0 else -1.0

    def height(points):
        return sign * (np.atleast_2d(points) @ n + d) * 1000.0

    return height, verts


def load_obj_vertices(path):
    verts = []
    for line in open(path):
        if line.startswith('v '):
            verts.append([float(x) for x in line.split()[1:4]])
    return np.asarray(verts, dtype=float)


def quat_to_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_shipped(package_dir):
    """{frame_index: (R_world_rig, t_world_rig)} from rig/rig_pose.csv."""
    out = {}
    path = os.path.join(package_dir, 'rig', 'rig_pose.csv')
    with open(path) as fh:
        next(fh)
        for line in fh:
            parts = line.strip().split(',')
            if len(parts) < 9 or parts[2] == '':
                continue
            idx = int(parts[0])
            vals = [float(v) for v in parts[2:9]]
            if any(np.isnan(vals)):
                continue
            out[idx] = (quat_to_matrix(vals[3:7]), np.asarray(vals[0:3]))
    return out


def stats(label, values, emit):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        emit(f"  {label:<14} (no data)")
        return
    emit(f"  {label:<14} n={v.size:4d}  median {np.median(v):8.1f}  "
         f"p10 {np.percentile(v, 10):8.1f}  p90 {np.percentile(v, 90):8.1f}  "
         f"below-table {100.0 * np.mean(v < 0):5.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--package', required=True)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    meta, records = load_session(args.session)
    serials = [s for s in meta if len(s) == 12 and s.isdigit()]
    world_serial = serials[0]
    tag_size = meta['tag_size_m']
    geom = meta['rig_geometry']
    tag_to_rig = rg.build_tag_to_rig_transforms(
        radius_m=geom['radius_m'], tilt_deg=geom['tilt_deg'])
    transforms = world_transforms(meta, world_serial, serials)

    height, verts = table_height_fn(args.package)
    shipped = load_shipped(args.package)

    lines = []
    def emit(s=''):
        print(s)
        lines.append(s)

    tmpl_h = height(verts).flatten()
    emit(f"template height span: {tmpl_h.min():.1f} .. {tmpl_h.max():.1f} mm "
         f"(median {np.median(tmpl_h):.1f})")
    emit(f"rig tactile offset: {rg.DEFAULT_TACTILE_OFFSET_M * 1000:.1f} mm")
    emit()

    _R, t_rig_tactile = rg.tactile_point_in_rig_frame()

    series = {k: {'center': [], 'tip': [], 'axis_deg': []}
              for k in ('shipped', 'live-single', 'joint-multi')}

    # Table "up" in world, for the axis-angle column.
    plane = json.load(open(os.path.join(args.package, 'scene', 'table_plane.json')))
    n = np.asarray(plane['normal'], dtype=float)
    n /= np.linalg.norm(n)
    up = n if height(np.array([[0.0, 0.0, 0.0]]) + n * 0.1)[0] > height(np.zeros((1, 3)))[0] else -n

    def record(key, R_w_rig, t_w_rig):
        tip = R_w_rig @ t_rig_tactile + t_w_rig
        series[key]['center'].append(height(t_w_rig)[0])
        series[key]['tip'].append(height(tip)[0])
        z_axis = R_w_rig[:, 2]
        series[key]['axis_deg'].append(np.degrees(np.arccos(np.clip(z_axis @ up, -1, 1))))

    for rec in records:
        idx = rec['index']
        if idx in shipped:
            record('shipped', *shipped[idx])

        # live-single: fuse the recorded per-camera single-tag poses
        live_est = {}
        joint_est = {}
        for serial in serials:
            det = rec['detections'].get(serial) or {}
            pcp = det.get('per_camera_rig_pose')
            if pcp is not None:
                live_est[serial] = {
                    'R_cam_rig': np.asarray(pcp['R']), 't_cam_rig': np.asarray(pcp['t']),
                    'reproj_err_px': 0.2, 'num_tags_seen': det.get('num_tags', 1)}
            tags = det.get('tags') or {}
            if len(tags) >= 2:
                corners = {int(tid): np.asarray(t['corners'], dtype=np.float64)
                           for tid, t in tags.items()}
                K = np.asarray(meta[serial]['color_intrinsics'], dtype=np.float64)
                dist = np.asarray(meta[serial]['dist_coeffs'], dtype=np.float64)
                solved = solve_joint_multi_tag_pnp(corners, tag_size, tag_to_rig, K, dist)
                if solved is not None:
                    R_cr, t_cr, err = solved
                    joint_est[serial] = {'R_cam_rig': R_cr, 't_cam_rig': t_cr,
                                         'reproj_err_px': err, 'num_tags_seen': len(corners)}

        if live_est:
            fused = rig_fusion.fuse_rig_estimates(live_est, transforms)
            record('live-single', fused['R'], fused['t'])
        if joint_est:
            fused = rig_fusion.fuse_rig_estimates(joint_est, transforms)
            record('joint-multi', fused['R'], fused['t'])

    for key in ('shipped', 'live-single', 'joint-multi'):
        emit(f"{key}:")
        stats('rig_center mm', series[key]['center'], emit)
        stats('tip mm', series[key]['tip'], emit)
        stats('axis vs up deg', series[key]['axis_deg'], emit)
        emit()

    if args.output:
        with open(args.output, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"wrote {args.output}")


if __name__ == '__main__':
    main()
