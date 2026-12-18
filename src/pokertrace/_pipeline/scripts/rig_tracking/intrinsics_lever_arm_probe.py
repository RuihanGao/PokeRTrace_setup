"""Measure the rig's lever arm from ONE camera at a time, under different
assumed intrinsics, on the existing pivot recordings.

Why this probe exists
---------------------
`_plans/2026-10-11_rig_lever_arm_contradiction_handoff.md` leaves a ~14 mm
contradiction: calipers say rig_center -> contact is 144.86 mm, the pivot
geometry says 129.5-131.9 mm. Everything in that investigation that could have
produced a scale error was checked *inside* the repo's own model -- tag size,
ring radius, tilt, extrinsics, registration -- and the intrinsics were never
questioned, because "moving a camera cannot change intrinsics" and nothing had
been recalibrated.

But the stored intrinsics were never checked against an *external* reference.
The D415 reports Intel's per-unit factory calibration for the color stream, and
those numbers disagree with this repo's stored checkerboard fit by 1.8-4.1 %
(see logs/20261026/intrinsics_audit.json). PnP range is proportional to the
assumed focal length, so a focal length that is k times too small puts every
solved point k times too close to the camera.

The pivot recordings turn that into a measurement. A single camera watching the
rig pivot about a stationary tip gives rig_center = pivot + d * axis; solving
for d needs no extrinsics, no table plane, and no registration -- so d is a
clean read of the rig-pose chain's absolute scale, in units set by the assumed
focal length. The true d is known independently: 144.86 mm, by caliper.

Three conditions are solved so the error can be decomposed:
  stored_K_stored_dist  -- exactly what the pipeline did
  stored_K_no_dist      -- isolates the stored 8-coefficient distortion model,
                           which is fitted to a stream the SDK reports as
                           already undistorted and diverges badly off-centre
  factory_K_no_dist     -- the externally-sourced reference

Read-only: consumes stored corner detections, writes only under logs/.
"""
import argparse
import json
import os

import cv2
import numpy as np

import rig_geometry as rg
from fit_lever_arm_pivot import fit_axis_lever_arm
from multi_tag_pnp import build_rig_frame_object_points, solve_joint_multi_tag_pnp
from single_tag_pose import build_object_points

CALIPER_LEVER_M = 0.14486


def synthetic_pivot_sweep(pivot, lever_m, tilt_deg, n, seed=0):
    """Rig poses (R_cam_rig, t_cam_rig) pivoting about `pivot` with the contact
    point fixed, i.e. rig_center = pivot + lever_m * axis.

    The axis sweeps a cone of half-angle `tilt_deg` about -Z_cam (the rig points
    back toward the camera, as it does on a table below the camera). Used by the
    tests to validate the estimator against a known truth.
    """
    rng = np.random.default_rng(seed)
    poses = []
    for i in range(n):
        az = 2 * np.pi * i / n
        tilt = np.radians(tilt_deg) * (0.35 + 0.65 * rng.random())
        # axis near +Z_cam (pointing away from the camera, down the viewing ray)
        axis = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
        axis /= np.linalg.norm(axis)
        # any orthonormal frame whose third column is `axis`
        helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = np.cross(helper, axis)
        x /= np.linalg.norm(x)
        y = np.cross(axis, x)
        R = np.column_stack([x, y, axis])
        poses.append((R, np.asarray(pivot, float) + lever_m * axis))
    return poses


def project_rig(R_cam_rig, t_cam_rig, tag_size, camera_matrix, dist_coeffs=None,
                tag_ids=rg.DEFAULT_TAG_IDS):
    """Noise-free {tag_id: 4x2 corners} for a rig at the given pose."""
    if dist_coeffs is None:
        dist_coeffs = np.zeros(5)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=tag_ids)
    rig_points = build_rig_frame_object_points(tag_ids, tag_size, tag_to_rig)
    rvec, _ = cv2.Rodrigues(R_cam_rig)
    out = {}
    for tag_id in tag_ids:
        pts, _ = cv2.projectPoints(rig_points[tag_id].astype(np.float64), rvec,
                                   np.asarray(t_cam_rig, float), camera_matrix, dist_coeffs)
        out[int(tag_id)] = pts.reshape(4, 2)
    return out


def fit_lever_arm_from_corners(frames, tag_size, camera_matrix, dist_coeffs=None,
                               tag_ids=rg.DEFAULT_TAG_IDS):
    """frames: list of {tag_id: 4x2 corners}, each from ONE camera at one time.

    Only frames where that camera sees >= 2 tags are usable -- a single tag's
    four coplanar points carry the planar two-fold ambiguity, which would inject
    flipped axes into the fit. Returns (lever_m, pivot, info).
    """
    if dist_coeffs is None:
        dist_coeffs = np.zeros(5)
    tag_to_rig = rg.build_tag_to_rig_transforms(tag_ids=tag_ids)
    centres, axes, errs = [], [], []
    for tags in frames:
        known = {int(k): np.asarray(v, dtype=np.float64)
                 for k, v in tags.items() if int(k) in tag_to_rig}
        if len(known) < 2:
            continue
        solved = solve_joint_multi_tag_pnp(known, tag_size, tag_to_rig,
                                           camera_matrix, dist_coeffs)
        if solved is None:
            continue
        R_cam_rig, t_cam_rig, err = solved
        centres.append(t_cam_rig)
        axes.append(R_cam_rig[:, 2])
        errs.append(err)
    if len(centres) < 10:
        return None, None, {'n': len(centres), 'well_conditioned': False,
                            'reason': 'fewer than 10 usable multi-tag frames'}
    d, p, info = fit_axis_lever_arm(centres, axes)
    info['reproj_err_px_median'] = float(np.median(errs))
    return d, p, info


def load_session_frames(session_dir, serial):
    """Stored per-camera corner detections for one camera, in recorded order."""
    frames = []
    with open(os.path.join(session_dir, 'manifest.jsonl')) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            det = (row.get('detections') or {}).get(serial) or {}
            tags = det.get('tags') or {}
            if tags:
                frames.append({int(k): np.asarray(v['corners'], dtype=np.float64)
                               for k, v in tags.items()})
    return frames


def factory_intrinsics(serial, width=640, height=480, fps=30):
    """Intel's per-unit color intrinsics, read live off the device."""
    import pyrealsense2 as rs
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    prof = pipe.start(cfg)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    pipe.stop()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=float)
    return K, np.asarray(intr.coeffs, dtype=float), str(intr.model)


def stored_intrinsics(serial, calib_dir):
    cfg = json.load(open(os.path.join(calib_dir, f'calib_param_{serial}.json')))
    i, d = cfg['intrinsics'], cfg['distortion']
    K = np.array([[i['fx'], 0, i['cx']], [0, i['fy'], i['cy']], [0, 0, 1]], dtype=float)
    dist = np.array([d['k1'], d['k2'], d['p1'], d['p2'], d['k3'],
                     d['k4'], d['k5'], d['k6']], dtype=float)
    return K, dist


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--session', action='append', required=True,
                        help='Pivot session directory; repeatable.')
    parser.add_argument('--serials', nargs='+',
                        default=['104122064031', '104122064169', '145522066514'])
    parser.add_argument('--tag-size', type=float, default=0.018)
    parser.add_argument('--calib-dir', default='scripts/camera_calibration/data')
    parser.add_argument('--output', required=True, help='JSON diagnostic under logs/')
    args = parser.parse_args()

    factory = {}
    for serial in args.serials:
        K, coeffs, model = factory_intrinsics(serial)
        factory[serial] = {'K': K, 'coeffs': coeffs, 'model': model}

    results = {'caliper_lever_mm': CALIPER_LEVER_M * 1000, 'sessions': {}}
    for session in args.session:
        name = os.path.basename(session.rstrip('/'))
        results['sessions'][name] = {}
        print(f'\n=== {name} ===')
        print(f"{'camera':>14} {'condition':>22} {'n':>5} {'lever mm':>9} "
              f"{'vs caliper':>11} {'cond':>7} {'tiltrng':>8} {'reproj px':>9}")
        for serial in args.serials:
            frames = load_session_frames(session, serial)
            Ks, dist_s = stored_intrinsics(serial, args.calib_dir)
            Kf, coeffs_f = factory[serial]['K'], factory[serial]['coeffs']
            conditions = {
                'stored_K_stored_dist': (Ks, dist_s),
                'stored_K_no_dist': (Ks, np.zeros(5)),
                'factory_K_no_dist': (Kf, coeffs_f),
            }
            per_cam = {}
            for label, (K, dist) in conditions.items():
                d, p, info = fit_lever_arm_from_corners(frames, args.tag_size, K, dist)
                if d is None:
                    print(f"{serial:>14} {label:>22} {info['n']:>5}   "
                          f"(insufficient multi-tag frames)")
                    per_cam[label] = {'lever_mm': None, 'info': info}
                    continue
                ratio = d / CALIPER_LEVER_M
                print(f"{serial:>14} {label:>22} {info['n']:>5} {d * 1000:9.2f} "
                      f"{ratio:11.4f} {info['condition_number']:7.1f} "
                      f"{info['tilt_range_deg']:8.1f} {info['reproj_err_px_median']:9.2f}")
                per_cam[label] = {
                    'lever_mm': d * 1000,
                    'ratio_to_caliper': ratio,
                    'pivot_m': np.asarray(p).tolist(),
                    'info': {k: (v if not isinstance(v, np.generic) else v.item())
                             for k, v in info.items()},
                }
            fx_ratio = float(factory[serial]['K'][0, 0] / stored_intrinsics(serial, args.calib_dir)[0][0, 0])
            per_cam['factory_over_stored_fx'] = fx_ratio
            results['sessions'][name][serial] = per_cam

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as fh:
        json.dump(results, fh, indent=2)
    print(f'\n-> {args.output}')


if __name__ == '__main__':
    main()
