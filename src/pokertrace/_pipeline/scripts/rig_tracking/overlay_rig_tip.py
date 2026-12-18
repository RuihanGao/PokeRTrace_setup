"""Diagnostic (2026-10-11): draw the solved rig axis and tactile tip onto the
actual camera images, at the centre of each poke dwell.

Every quantitative check so far runs through the table plane, the template or
the lever arm. This one does not: it projects rig_center and the tip straight
into the raw image with the camera's own intrinsics and asks a question a human
can answer by looking -- does the drawn tip land where the rig visibly touches
the plush?

If the tip lands on the contact patch, the rig pose is right and the error is
downstream (the height reference). If it lands well below the visible contact,
the lever arm or rig_center is wrong, and by how much is readable off the image.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg
from rig_center_spread import load_session, world_transforms
from rig_height_audit import load_shipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--package', required=True)
    parser.add_argument('--frames', required=True,
                        help='Comma-separated frame indices to render.')
    parser.add_argument('--offsets-mm', default='142.2',
                        help='Comma-separated lever-arm lengths to draw, in mm.')
    parser.add_argument('--outdir', required=True)
    args = parser.parse_args()

    meta, records = load_session(args.session)
    serials = [s for s in meta if len(s) == 12 and s.isdigit()]
    tf = world_transforms(meta, serials[0], serials)
    shipped = load_shipped(args.package)
    by_index = {r['index']: r for r in records}
    offsets = [float(v) / 1000.0 for v in args.offsets_mm.split(',')]
    colours = [(0, 0, 255), (0, 215, 255), (0, 255, 0), (255, 128, 0)]

    os.makedirs(args.outdir, exist_ok=True)

    for frame_idx in [int(v) for v in args.frames.split(',')]:
        if frame_idx not in shipped or frame_idx not in by_index:
            print(f"frame {frame_idx}: no pose, skipped")
            continue
        R_w_rig, t_w_rig = shipped[frame_idx]
        rec = by_index[frame_idx]

        for serial in serials:
            path = os.path.join(args.session, rec['image_paths'][serial])
            img = cv2.imread(path)
            if img is None:
                continue
            K = np.asarray(meta[serial]['color_intrinsics'], dtype=np.float64)
            dist = np.asarray(meta[serial]['dist_coeffs'], dtype=np.float64)
            R_w_c, t_w_c = tf[serial]
            R_c_w = R_w_c.T
            t_c_w = -R_c_w @ t_w_c
            rvec, _ = cv2.Rodrigues(R_c_w)

            def project(p_world):
                pt, _ = cv2.projectPoints(np.asarray(p_world, dtype=np.float64).reshape(1, 3),
                                          rvec, t_c_w, K, dist)
                return tuple(np.round(pt.reshape(2)).astype(int))

            vis = img.copy()
            centre_px = project(t_w_rig)
            cv2.circle(vis, centre_px, 5, (255, 255, 255), -1)
            cv2.circle(vis, centre_px, 6, (0, 0, 0), 1)
            cv2.putText(vis, "rig_center", (centre_px[0] + 8, centre_px[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            for i, off in enumerate(offsets):
                tip = R_w_rig @ np.array([0.0, 0.0, -off]) + t_w_rig
                tip_px = project(tip)
                colour = colours[i % len(colours)]
                cv2.line(vis, centre_px, tip_px, colour, 2)
                cv2.circle(vis, tip_px, 5, colour, -1)
                cv2.putText(vis, f"{off * 1000:.0f}mm", (tip_px[0] + 7, tip_px[1] + 4 + 14 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)

            cv2.putText(vis, f"frame {frame_idx}  {serial}", (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            out = os.path.join(args.outdir, f"rigtip_{frame_idx:06d}_{serial}.png")
            cv2.imwrite(out, vis)
            print(f"wrote {out}")


if __name__ == '__main__':
    main()
