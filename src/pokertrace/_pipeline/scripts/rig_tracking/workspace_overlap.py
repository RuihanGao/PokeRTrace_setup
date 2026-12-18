"""Measure the shared workspace: where on the tabletop can all three cameras see at once.

"Is the workspace too constrained?" and "would raising the cameras help?" are geometry
questions with numeric answers, and the answers drive irreversible physical decisions (the
board and object get glued down, and the cameras must not move afterwards). This computes
the table-plane footprint of each camera's field of view, intersects them, and reports the
area and extent of the region all cameras share.

Everything is expressed in the **board tag's own frame**, obtained by solving one board tag's
pose per camera. That deliberately avoids depending on the fitted extrinsics or on the board
grid layout, so the same measurement is comparable across eras in which either changed.

The footprint of one camera is the quadrilateral where its four image-corner rays meet the
table plane. It is a convex quad, so intersecting footprints is exact with Sutherland-Hodgman
clipping -- no polygon library needed and no approximation.

Caveat worth keeping in view: this is the *geometric* overlap of the full image frames. It
ignores occlusion (the rig and your hand will block parts of it) and it says nothing about
viewing angle quality. A point inside the overlap is seen by three cameras; whether it is
seen *well* also depends on the baseline between them, which `--report-angles` summarises.
"""
import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             '..', 'camera_calibration'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             '..', 'scene_mesh'))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import calib_io

import board_pose as bp
from single_tag_pose import apply_generator_canonical_correction, build_object_points

DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')
DEFAULT_CALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 '..', 'camera_calibration', 'data')


def clip_convex(subject, clipper):
    """Sutherland-Hodgman: intersect a convex subject polygon with a convex clipper.

    Both must be given counter-clockwise. Returns [] when they do not overlap.
    """
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

    def intersect(p, q, a, b):
        x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
        x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-15:
            return q
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])

    output = [np.asarray(p, float) for p in subject]
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        if not output:
            return []
        current, output = output, []
        for j in range(len(current)):
            p, q = current[j - 1], current[j]
            if inside(q, a, b):
                if not inside(p, a, b):
                    output.append(intersect(p, q, a, b))
                output.append(q)
            elif inside(p, a, b):
                output.append(intersect(p, q, a, b))
    return output


def polygon_area(poly):
    if len(poly) < 3:
        return 0.0
    p = np.asarray(poly, float)
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def ensure_ccw(poly):
    p = np.asarray(poly, float)
    x, y = p[:, 0], p[:, 1]
    signed = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    return list(p if signed >= 0 else p[::-1])


DEFAULT_MAX_RANGE_M = 2.5


def footprint_on_plane(R_cam_tag, t_cam_tag, K, width, height,
                       max_range_m=DEFAULT_MAX_RANGE_M, samples_per_edge=12):
    """Where the camera's field of view meets the tag's z=0 plane, in tag coordinates.

    **A tilted camera's footprint is not a quadrilateral.** Once the view is oblique enough
    that the upper image edge looks past the horizon, those rays never meet the plane and
    the true footprint is unbounded. An earlier version returned None in that case, which
    silently dropped the most oblique cameras from the comparison and made a three-camera
    overlap quietly report a one-camera area.

    Instead, rays are clamped at `max_range_m` from the camera, so the result means "the
    part of the table this camera sees within 2.5 m" -- bounded, honest, and the same rule
    for every camera. The image border is sampled rather than just its four corners, and
    the convex hull taken, because clamping can round the shape off.
    """
    centre = -R_cam_tag.T @ t_cam_tag
    K_inv = np.linalg.inv(K)

    border = []
    n = max(2, samples_per_edge)
    for i in range(n):
        f = i / (n - 1.0)
        border.append((f * (width - 1), 0.0))
        border.append((f * (width - 1), height - 1.0))
        border.append((0.0, f * (height - 1)))
        border.append((width - 1.0, f * (height - 1)))

    pts = []
    for u, v in border:
        ray = R_cam_tag.T @ (K_inv @ np.array([u, v, 1.0]))
        norm = np.linalg.norm(ray)
        if norm < 1e-12:
            continue
        unit = ray / norm
        if abs(unit[2]) < 1e-9 or (-centre[2] / unit[2]) <= 0:
            s = max_range_m                       # never meets the plane ahead
        else:
            s = min(-centre[2] / unit[2], max_range_m)
        pts.append((centre + s * unit)[:2])

    if len(pts) < 3:
        return None
    hull = cv2.convexHull(np.asarray(pts, np.float32).reshape(-1, 1, 2))
    return ensure_ccw([p[0] for p in hull])


def solve_tag_pose(gray, detector, K, dist, tag_id, tag_size_m):
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    ids = ids.ravel().tolist()
    if tag_id not in ids:
        return None
    ip = apply_generator_canonical_correction(
        np.asarray(corners[ids.index(tag_id)]).reshape(4, 2).astype(np.float64))
    obj = build_object_points(tag_size_m)
    ok, rvec, tvec = cv2.solvePnP(obj, ip, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, ip, K, dist, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.ravel()


def camera_metrics(R, t):
    """Height above the table, in-plane offset, standoff and tilt from vertical."""
    centre = -R.T @ t
    n = np.array([0.0, 0.0, 1.0])
    axis_tag = R.T @ np.array([0.0, 0.0, 1.0])
    return {
        'height_m': float(abs(centre @ n)),
        'lateral_m': float(np.linalg.norm(centre - (centre @ n) * n)),
        'standoff_m': float(np.linalg.norm(centre)),
        'tilt_deg': float(np.degrees(np.arccos(min(1.0, abs(axis_tag @ n))))),
        'centre': centre,
        'axis': axis_tag,
    }


def analyse(session, serials, calib_dir, tag_id, frame_frac, width, height,
            scale_height=None):
    rows = [json.loads(l) for l in open(os.path.join(session, 'manifest.jsonl'))]
    row = rows[min(len(rows) - 1, int(len(rows) * frame_frac))]
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters())

    per_cam, footprints = {}, {}
    for serial in serials:
        rel = row['image_paths'].get(serial)
        if rel is None:
            continue
        path = rel if os.path.exists(rel) else os.path.join(session, rel)
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        cfg = json.load(open(os.path.join(calib_dir, f'calib_param_{serial}.json')))
        K = calib_io.get_camera_params(cfg, 'intrinsics')
        dist = calib_io.get_camera_params(cfg, 'distortion').reshape(1, -1)
        pose = solve_tag_pose(gray, detector, K, dist, tag_id, bp.BOARD_TAG_SIZE_M)
        if pose is None:
            continue
        R, t = pose
        if scale_height is not None:
            # Hypothetical: move the camera along the table normal, keeping it aimed at the
            # same point on the table, and see what the footprint would become.
            centre = -R.T @ t
            aim = centre + (R.T @ np.array([0.0, 0.0, 1.0])) * (centre[2] / max(
                1e-9, -(R.T @ np.array([0.0, 0.0, 1.0]))[2]))
            new_centre = centre.copy()
            new_centre[2] = centre[2] + scale_height
            forward = aim - new_centre
            forward /= np.linalg.norm(forward)
            up_hint = np.array([0.0, 0.0, 1.0])
            right = np.cross(up_hint, forward)
            if np.linalg.norm(right) < 1e-6:
                right = np.array([1.0, 0.0, 0.0])
            right /= np.linalg.norm(right)
            down = np.cross(forward, right)
            R = np.stack([right, down, forward])          # rows = cam axes in tag frame
            t = -R @ new_centre
        per_cam[serial] = camera_metrics(R, t)
        fp = footprint_on_plane(R, t, K, width, height)
        if fp is not None:
            footprints[serial] = fp
    return per_cam, footprints


def overlap_of(footprints):
    polys = list(footprints.values())
    if not polys:
        return [], 0.0
    current = polys[0]
    for poly in polys[1:]:
        current = clip_convex(current, poly)
        if not current:
            return [], 0.0
    return current, polygon_area(current)


def describe(poly):
    if len(poly) < 3:
        return 'empty'
    p = np.asarray(poly, float)
    w = p[:, 0].max() - p[:, 0].min()
    h = p[:, 1].max() - p[:, 1].min()
    return f'{polygon_area(poly) * 1e4:7.1f} cm^2   bbox {w * 100:5.1f} x {h * 100:5.1f} cm'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Measure the tabletop region all cameras can see at once.')
    parser.add_argument('--session', action='append', required=True,
                        help='name=path/to/session (repeatable, for comparing eras).')
    parser.add_argument('--serials', nargs='+', default=list(DEFAULT_SERIALS))
    parser.add_argument('--calib-dir', default=DEFAULT_CALIB_DIR, type=str)
    parser.add_argument('--tag-id', default=10, type=int)
    parser.add_argument('--frame-frac', default=0.5, type=float)
    parser.add_argument('--width', default=640, type=int)
    parser.add_argument('--height', default=480, type=int)
    parser.add_argument('--raise-by', nargs='*', type=float, default=[],
                        help='Hypothetical extra camera height in metres, e.g. 0.10 0.20. '
                             'Re-aims each camera at the same table point from higher up.')
    return parser.parse_args()


def main():
    args = parse_args()
    for spec in args.session:
        name, _, path = spec.partition('=')
        per_cam, footprints = analyse(path, args.serials, args.calib_dir, args.tag_id,
                                      args.frame_frac, args.width, args.height)
        print(f'=== {name} ===')
        for serial, m in per_cam.items():
            print(f'   {serial}: height {m["height_m"] * 100:5.1f} cm  '
                  f'lateral {m["lateral_m"] * 100:5.1f} cm  '
                  f'standoff {m["standoff_m"] * 100:5.1f} cm  '
                  f'tilt {m["tilt_deg"]:4.1f} deg  '
                  f'FOV footprint {describe(footprints.get(serial, []))}')
        if len(per_cam) > 1:
            print('   pairwise optical-axis angle (triangulation baseline quality):')
            for a, b in itertools.combinations(per_cam, 2):
                ang = np.degrees(np.arccos(np.clip(
                    per_cam[a]['axis'] @ per_cam[b]['axis'], -1, 1)))
                print(f'      {a[-6:]} vs {b[-6:]}: {ang:5.1f} deg')
        poly, area = overlap_of(footprints)
        print(f'   >>> ALL-CAMERA OVERLAP: {describe(poly)}')

        for extra in args.raise_by:
            _, fps = analyse(path, args.serials, args.calib_dir, args.tag_id,
                             args.frame_frac, args.width, args.height, scale_height=extra)
            p2, a2 = overlap_of(fps)
            gain = (a2 / area) if area > 0 else float('inf')
            print(f'   >>> if raised {extra * 100:.0f} cm: {describe(p2)}'
                  f'   ({gain:.2f}x area)')
        print()


if __name__ == '__main__':
    main()
