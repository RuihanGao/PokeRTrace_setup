"""Investigate `verify_package`'s saturation FAIL instead of accepting or dismissing it.

The check asks whether tracked points sit on the object rather than on the pale table, by
comparing saturation under the points against the **frame-wide** mean. Known Issue 16(a):
that denominator includes the object itself (and every other saturated thing in frame), so
the ratio is depressed even when 100 % of points are on the object. The documented remedy is
to measure against the **table region** instead.

So this measures three things directly:

  1. saturation under the tracked points vs saturation of the TABLE ONLY, where the table
     region is derived geometrically -- an annulus outside the projected object silhouette,
     not a colour threshold (a colour threshold would beg the question);
  2. what fraction of tracked points fall inside the projected object silhouette, which is
     the actual proposition the gate is a proxy for;
  3. the same two numbers for `c11_poke_v1`, which passed this gate, so "good" has a
     reference rather than being asserted.

The silhouette comes from projecting the packaged template mesh through the packaged
calibration. That is not independent of the calibration -- but it does not need to be: the
question here is whether the points are on the object in the IMAGE, and the contact sheet
already confirms that by eye. This puts a number on it.
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
FRAME = None        # resolved per package: its first populated track row,
                    # exactly as verify_package does (v2 starts at 541, not 15)

CASES = {
    'YellowToast_poke_v2': os.path.join(ROOT, 'data/packages/YellowToast_poke_v2'),
    'YellowToast_poke_v1': os.path.join(ROOT, 'data/packages/YellowToast_poke_v1'),
    'c11_poke_v1 (passed)': os.path.join(ROOT, 'data/packages/c11_poke_v1'),
}


def load_obj_verts(path):
    return np.asarray([[float(x) for x in l.split()[1:4]]
                       for l in open(path) if l.startswith('v ')])


def project(verts, cam):
    """World -> pixel, using the package's own calibration entry."""
    T = np.asarray(cam['T_world_from_cam'])
    R_wc, t_wc = T[:3, :3], T[:3, 3]
    R_cw, t_cw = R_wc.T, -R_wc.T @ t_wc
    P = (R_cw @ verts.T).T + t_cw
    front = P[:, 2] > 1e-6
    K = np.asarray(cam.get('K_undistorted', cam.get('K_raw')))
    u = K[0, 0] * P[front, 0] / P[front, 2] + K[0, 2]
    v = K[1, 1] * P[front, 1] / P[front, 2] + K[1, 2]
    return np.stack([u, v], 1)


def main():
    out = {}
    for label, pkg in CASES.items():
        if not os.path.isdir(pkg):
            print(f'{label}: package not found at {pkg}')
            continue
        cams = json.load(open(os.path.join(pkg, 'calibration',
                                     'cameras.json')))['cameras']
        verts = load_obj_verts(os.path.join(pkg, 'scene', 'plush_template_world.obj'))
        import h5py
        with h5py.File(os.path.join(pkg, 'tracking', 'tracks_selected_100.h5'), 'r') as f:
            uv = f['uv'][:]
            serials = [s.decode() if isinstance(s, bytes) else s
                       for s in f['camera_serials'][:]]
        tracked = np.flatnonzero(np.isfinite(uv).all(axis=-1).any(axis=(0, 2)))
        frame = int(tracked[0]) if FRAME is None else FRAME
        print(f'\n=== {label} (frame {frame}) ===')
        out[label] = {}
        for ci, serial in enumerate(serials):
            cam = cams[serial] if serial in cams else cams[str(serial)]
            vid = os.path.join(pkg, 'videos', f'{serial}.mp4')
            cap = cv2.VideoCapture(vid)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = cap.read()
            cap.release()
            if not ok:
                continue
            H, W = bgr.shape[:2]
            sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1].astype(float)

            # object silhouette from the projected template, as a filled convex hull
            px = project(verts, cam)
            px = px[(px[:, 0] > -2000) & (px[:, 0] < 3000)
                    & (px[:, 1] > -2000) & (px[:, 1] < 3000)]
            hull = cv2.convexHull(px.astype(np.int32))
            obj = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(obj, hull, 1)
            # table = a ring just outside the silhouette (geometric, not colour-based)
            ring = cv2.dilate(obj, np.ones((61, 61), np.uint8)) - obj

            pts = uv[:, frame, ci, :]
            good = np.isfinite(pts).all(axis=1)
            pts = pts[good]
            pi = np.clip(np.round(pts).astype(int), [0, 0], [W - 1, H - 1])
            s_pts = sat[pi[:, 1], pi[:, 0]]
            inside = obj[pi[:, 1], pi[:, 0]].astype(bool)

            s_table = sat[ring > 0]
            s_frame = sat.mean()
            entry = {
                'n_points': int(good.sum()),
                'sat_points_median': float(np.median(s_pts)),
                'sat_table_median': float(np.median(s_table)),
                'sat_frame_mean': float(s_frame),
                'ratio_vs_table': float(np.median(s_pts) / np.median(s_table)),
                'ratio_vs_frame': float(np.median(s_pts) / s_frame),
                'pct_points_on_object': float(100 * inside.mean()),
            }
            out[label][serial] = entry
            print(f'  {serial}: {entry["n_points"]:3d} pts   '
                  f'S(points) {entry["sat_points_median"]:5.1f}   '
                  f'S(table) {entry["sat_table_median"]:5.1f}   '
                  f'S(frame) {entry["sat_frame_mean"]:5.1f}')
            print(f'{"":18s} ratio vs TABLE {entry["ratio_vs_table"]:4.2f}x   '
                  f'ratio vs frame {entry["ratio_vs_frame"]:4.2f}x   '
                  f'points inside silhouette {entry["pct_points_on_object"]:5.1f}%')

    json.dump(out, open(os.path.join(HERE, 'saturation_gate_investigation.json'), 'w'),
              indent=2)
    print('\nwrote saturation_gate_investigation.json')


if __name__ == '__main__':
    main()
