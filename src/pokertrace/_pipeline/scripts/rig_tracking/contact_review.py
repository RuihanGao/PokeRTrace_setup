"""Prepare raw-image contact reviews; write diagnostics only, never a package.

The caliper lever is retained. An optional height-affine overlay is explicitly
hypothetical and is not written into the joint pose cache.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import rig_geometry as rg
from refuse_session_poses import refuse_rows
from rig_center_spread import world_transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multimodal_sync'))
from playback_session import tactile_pose_for_row
from multimodal_recorder import _pose_to_json


def attach_joint_tactile_pose(row, lever_m):
    """Pair the new rig pose with a freshly composed tactile pose, preserving raw data."""
    result = dict(row)
    pose = tactile_pose_for_row(row, rg.tactile_point_in_rig_frame(lever_m),
                                pose_field='rig_pose_joint', tactile_field='derive')
    result['tactile_pose_joint'] = _pose_to_json(pose)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--frames', type=int, nargs='+', required=True)
    parser.add_argument('--lever-mm', type=float, default=144.86)
    parser.add_argument('--table-plane', required=True)
    parser.add_argument('--affine-diagnostic', help='Optional provisional scale/bias JSON')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    out = Path(args.outdir).resolve()
    if repo / 'logs' not in out.parents:
        parser.error('Output must be under repository logs/')
    out.mkdir(parents=True, exist_ok=True)
    source = Path(args.session)
    meta = json.loads((source / 'camera_meta.json').read_text())
    serials = sorted(k for k, v in meta.items() if isinstance(v, dict) and 'color_intrinsics' in v)
    transforms = world_transforms(meta, '104122064031', serials)
    plane = json.loads(Path(args.table_plane).read_text())
    normal = np.asarray(plane['normal'], dtype=float)
    norm = np.linalg.norm(normal)
    normal /= norm
    d = plane['d'] / norm
    affine = json.loads(Path(args.affine_diagnostic).read_text()) if args.affine_diagnostic else None
    print('Computing joint rig poses for diagnostic cache; source manifest stays untouched.', flush=True)
    rows = [attach_joint_tactile_pose(row, args.lever_mm / 1000)
            for row in refuse_rows(str(source), '104122064031')]
    # This is a diagnostic cache, not a replacement session manifest.
    with (out / 'joint_pose_cache.jsonl').open('w') as stream:
        for row in rows:
            stream.write(json.dumps({k: row.get(k) for k in
                                    ('index', 't', 'rig_pose_joint', 'tactile_pose_joint')}) + '\n')
    by_index = {r['index']: r for r in rows}
    report = []
    for idx in args.frames:
        row = by_index[idx]
        if row['rig_pose_joint'] is None:
            raise ValueError(f'No joint pose at frame {idx}')
        centre = np.asarray(row['rig_pose_joint']['t'])
        point = np.asarray(row['tactile_pose_joint']['t'])
        variants = [('joint/caliper', point, (0, 220, 255))]
        if affine:
            height = normal @ centre + d
            corrected_height = (height - affine['additive_bias_mm'] / 1000) / affine['scale']
            variants.append(('affine hypothesis', point + normal * (corrected_height - height), (255, 220, 0)))
        raw_tiles, overlay_tiles = [], []
        frame_report = {'index': idx, 'elapsed_s': row['t'] - rows[0]['t'],
                        'joint_tip_height_mm': float((normal @ point + d) * 1000), 'cameras': {}}
        for serial in serials:
            image_path = source / row['image_paths'][serial]
            img = cv2.imread(str(image_path))
            if img is None:
                raise ValueError(f'Cannot read {image_path}')
            rotation, translation = transforms[serial]
            rvec, _ = cv2.Rodrigues(rotation.T)
            tvec = -rotation.T @ translation
            k = np.asarray(meta[serial]['color_intrinsics'], dtype=float)
            distortion = np.asarray(meta[serial]['dist_coeffs'], dtype=float)
            projected = []
            for label, pt, colour in variants:
                uv, _ = cv2.projectPoints(pt.reshape(1, 3), rvec, tvec, k, distortion)
                projected.append((label, uv.reshape(2), colour))
            u, v = projected[0][1]
            x0 = int(np.clip(round(u) - 90, 0, img.shape[1] - 180))
            y0 = int(np.clip(round(v) - 90, 0, img.shape[0] - 180))
            crop = cv2.resize(img[y0:y0 + 180, x0:x0 + 180], (540, 540), interpolation=cv2.INTER_NEAREST)
            raw = cv2.copyMakeBorder(crop, 42, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(raw, f'{serial}: RAW', (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
            overlay = crop.copy()
            for label, uv, colour in projected:
                pixel = tuple(np.rint((uv - [x0, y0]) * 3).astype(int))
                cv2.drawMarker(overlay, pixel, colour, cv2.MARKER_CROSS, 21, 2)
            overlay = cv2.copyMakeBorder(overlay, 42, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(overlay, 'yellow: joint | cyan: affine HYPOTHESIS', (8, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.53, (255, 255, 255), 1)
            raw_tiles.append(raw)
            overlay_tiles.append(overlay)
            frame_report['cameras'][serial] = {
                'source_image': str(image_path), 'crop_origin_px': [x0, y0],
                'predictions_px': {label: uv.tolist() for label, uv, colour in projected}}
        sheet = np.vstack([np.hstack(raw_tiles), np.hstack(overlay_tiles)])
        sheet = cv2.copyMakeBorder(sheet, 44, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(sheet, f'Frame {idx} | contact-face centre | lever {args.lever_mm:.2f} mm | NOT VALIDATED',
                    (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1)
        path = out / f'review_frame_{idx:06d}.png'
        if not cv2.imwrite(str(path), sheet):
            raise IOError(f'Cannot write {path}')
        report.append(frame_report)
        print(path, flush=True)
    (out / 'review.json').write_text(json.dumps({
        'session': str(source), 'lever_mm': args.lever_mm,
        'note': 'Predicted points only; no manual labels or triangulated physical contact yet. '
                'Affine overlay is a hypothesis, not a delivered correction.',
        'frames': report}, indent=2) + '\n')


if __name__ == '__main__':
    main()
