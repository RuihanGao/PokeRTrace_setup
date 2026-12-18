"""Read-only table -> known riser -> table diagnostic, independent of lever length.

Only the unit table normal is used; the plane's location cancels. The measurement
is a LOCAL vertical displacement scale, conditional on equal contact geometry and
orientation. Unity does not establish absolute height accuracy or settle the lever
arm. Hold spread is reported without treating correlated video frames as independent.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def compare_holds(holds, up, thickness_mm, tolerance_mm=2.0):
    """Compare three settled holds, with predeclared conservative quality gates.

    No lever-arm correction is fitted or assumed. Rejected comparisons retain raw
    displacement diagnostics but have no interpretable scale_ratio.
    """
    up = np.asarray(up, dtype=float)
    if (up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0
            or not np.isfinite(thickness_mm) or thickness_mm <= 0
            or not np.isfinite(tolerance_mm) or tolerance_mm <= 0 or len(holds) != 3):
        raise ValueError('Need three holds, a finite normal, and positive thickness/tolerance')
    up = up / np.linalg.norm(up)
    summaries, rotations, points, reasons = [], [], [], []
    names = ('table_before', 'riser', 'table_after')
    for name, hold in zip(names, holds):
        c = np.asarray(hold['centres'], dtype=float)
        r = np.asarray(hold['rotations'], dtype=float)
        if (c.ndim != 2 or c.shape[1] != 3 or len(c) < 20
                or r.shape != (len(c), 3, 3) or not np.isfinite(c).all()
                or not np.isfinite(r).all()):
            raise ValueError(f'{name}: need >=20 finite positions and rotations')
        if (not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-6)
                or not np.allclose(np.linalg.det(r), 1, atol=1e-6)):
            raise ValueError(f'{name}: invalid rotation matrix')
        h = c @ up * 1000
        centre = np.median(c, axis=0)
        mean_r = Rotation.from_matrix(r).mean().as_matrix()
        angle_spread = np.degrees(Rotation.from_matrix(mean_r.T @ r).magnitude())
        tilt = np.degrees(np.arccos(np.clip(r[:, :, 2] @ up, -1, 1)))
        horizontal = (c - centre) - np.outer((c - centre) @ up, up)
        summary = {
            'name': name, 'n': len(c), 'median_projection_mm': float(np.median(h)),
            'height_p05_p95_mm': np.percentile(h, [5, 95]).tolist(),
            'height_span90_mm': float(np.ptp(np.percentile(h, [5, 95]))),
            'tilt_p95_deg': float(np.percentile(tilt, 95)),
            'rotation_spread_p95_deg': float(np.percentile(angle_spread, 95)),
            'horizontal_spread_p95_mm': float(np.percentile(np.linalg.norm(horizontal, axis=1), 95) * 1000),
            'median_centre_m': centre.tolist(), 'mean_rotation': mean_r.tolist(),
        }
        for key in ('indices', 'selected_rows', 'rejected_rows', 'window_s'):
            if key in hold:
                summary[key] = hold[key]
        if summary['height_span90_mm'] > 3:
            reasons.append(f'{name}: vertical spread >3 mm')
        if summary['tilt_p95_deg'] > 5:
            reasons.append(f'{name}: tilt >5 degrees')
        if summary['rotation_spread_p95_deg'] > 3:
            reasons.append(f'{name}: rotation spread >3 degrees')
        if summary['horizontal_spread_p95_mm'] > 5:
            reasons.append(f'{name}: horizontal spread >5 mm')
        if hold.get('rejected_rows', 0) > 0.2 * hold.get('selected_rows', len(c)):
            reasons.append(f'{name}: >20% of selected rows rejected')
        summaries.append(summary)
        rotations.append(mean_r)
        points.append(centre)
    mismatches, horizontal_moves = [], []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        mismatches.append(float(np.degrees(Rotation.from_matrix(rotations[i].T @ rotations[j]).magnitude())))
        diff = points[i] - points[j]
        horizontal_moves.append(float(np.linalg.norm(diff - up * (diff @ up)) * 1000))
    if max(mismatches) > 3:
        reasons.append('between-hold orientation mismatch >3 degrees')
    if max(horizontal_moves) > 5:
        reasons.append('between-hold horizontal displacement >5 mm')
    heights = [s['median_projection_mm'] for s in summaries]
    rise_before, rise_after = heights[1] - heights[0], heights[1] - heights[2]
    return_delta = heights[2] - heights[0]
    rise = (rise_before + rise_after) / 2
    if abs(return_delta) > 2:
        reasons.append('table return differs >2 mm')
    interpretation = 'inconclusive'
    if not reasons:
        interpretation = ('consistent_with_unit_local_scale' if abs(rise - thickness_mm) <= tolerance_mm
                          else 'local_scale_discrepancy')
    return {
        'thickness_mm': float(thickness_mm), 'tolerance_mm': float(tolerance_mm),
        'rise_before_mm': rise_before, 'rise_after_mm': rise_after,
        'rise_mm': rise, 'return_delta_mm': return_delta,
        'rise_minus_thickness_mm': rise - thickness_mm,
        'scale_ratio': rise / thickness_mm if not reasons else None,
        'orientation_mismatches_deg': mismatches,
        'horizontal_displacements_mm': horizontal_moves,
        'usable': not reasons, 'reasons': reasons, 'interpretation': interpretation,
        'holds': summaries,
        'limits': 'Local differential test only. Assumes the same physical contact face, '
                  'contact load and unchanged cameras. A unit ratio cannot exclude a '
                  'constant height bias, nonlinear/spatial bias, or settle the lever arm. '
                  'The 2 mm default tolerance is an engineering threshold, not a confidence interval.',
    }


def select_holds(rows, poses, windows, max_rms_px=3.0):
    """Use half-open elapsed-time windows and exclude underconstrained solves."""
    if not rows or len(rows) != len(poses):
        raise ValueError('Need aligned manifest and pose rows')
    times = np.asarray([r['t'] for r in rows], dtype=float)
    indices = [r['index'] for r in rows]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or len(set(indices)) != len(indices):
        raise ValueError('Manifest has duplicate indices or nonmonotonic/nonfinite timestamps')
    times -= times[0]
    last_end = -np.inf
    result = []
    for start, end in windows:
        if not np.isfinite([start, end]).all() or start < 0 or start >= end or start < last_end:
            raise ValueError('Need ordered nonoverlapping positive-duration windows')
        last_end = end
        chosen = np.flatnonzero((times >= start) & (times < end))
        selected = []
        for i in chosen:
            known = [set(int(tag) for tag in det.get('tags', {}) if int(tag) in (0, 1, 2))
                     for det in rows[i].get('detections', {}).values() if det]
            cameras = sum(bool(tags) for tags in known)
            tags = set().union(*known) if known else set()
            pose = poses[i]
            if (pose is not None and cameras >= 2 and len(tags) >= 2
                    and np.isfinite(pose['info']['final_rms_px'])
                    and pose['info']['final_rms_px'] <= max_rms_px):
                selected.append(i)
        result.append({
            'centres': np.asarray([poses[i]['t'] for i in selected]),
            'rotations': np.asarray([poses[i]['R'] for i in selected]),
            'indices': [int(rows[i]['index']) for i in selected],
            'selected_rows': len(chosen), 'rejected_rows': len(chosen) - len(selected),
            'window_s': [float(start), float(end)],
        })
    return result


def calibration_signature(meta):
    return {k: v if k in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry') else
            {f: v[f] for f in ('color_intrinsics', 'dist_coeffs', 'image_size')}
            for k, v in meta.items() if k in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry')
            or isinstance(v, dict) and 'color_intrinsics' in v}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--reference-session', required=True, help='Calibration provenance only; never re-solved')
    parser.add_argument('--table-plane', required=True, help='Only normal is used; point/d are ignored')
    parser.add_argument('--thickness-mm', required=True, type=float)
    parser.add_argument('--windows', type=float, nargs=6, default=[5, 15, 30, 40, 55, 65])
    parser.add_argument('--output', required=True, help='JSON diagnostic under logs/')
    args = parser.parse_args()
    output = Path(args.output).resolve()
    repo = Path(__file__).resolve().parents[2]
    if repo / 'logs' not in output.parents:
        parser.error('--output must be under the repository logs/ directory')
    session = Path(args.session)
    meta = json.loads((session / 'camera_meta.json').read_text())
    ref = json.loads((Path(args.reference_session) / 'camera_meta.json').read_text())
    if calibration_signature(meta) != calibration_signature(ref):
        parser.error('Calibration/rig model differs from reference; cannot use its world normal')
    plane = json.loads(Path(args.table_plane).read_text())
    up = np.asarray(plane['normal'], dtype=float)
    # C10 world origin is the reference camera, above the table. Use orientation
    # already recorded in this plane, without fitting any plane or registration.
    if plane['d'] < 0:
        up = -up
    rows = [json.loads(line) for line in (session / 'manifest.jsonl').read_text().splitlines()]
    from offline_refusion import fuse_session_joint
    print(f'Joint-solving only riser recording: {session}', flush=True)
    poses = fuse_session_joint(str(session), '104122064031')
    windows = list(zip(args.windows[::2], args.windows[1::2]))
    report = compare_holds(select_holds(rows, poses, windows), up, args.thickness_mm)
    report.update(session=str(session), reference_session=args.reference_session,
                  calibration_matches_reference=True, pose_source='joint multi-camera raw-corner solve')
    # Retain the complete result, including transitions, for explicit window review
    # without re-solving. Indices stay aligned with the source manifest.
    report['pose_series'] = [
        {'index': row['index'], 'elapsed_s': row['t'] - rows[0]['t'],
         'R': np.asarray(pose['R']).tolist(), 't': np.asarray(pose['t']).tolist(),
         'rms_px': pose['info']['final_rms_px']} if pose else
        {'index': row['index'], 'elapsed_s': row['t'] - rows[0]['t'], 'R': None, 't': None}
        for row, pose in zip(rows, poses)]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('pose_series', 'holds')}, indent=2))
    print(f'Diagnostic: {output}')
    return 0 if report['usable'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
