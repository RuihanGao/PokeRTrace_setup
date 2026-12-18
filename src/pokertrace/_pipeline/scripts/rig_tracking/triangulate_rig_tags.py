"""Diagnostic (2026-10-11): measure the rig's tag geometry WITHOUT the rig model.

Every rig-geometry constant (tag size, pocket radius, tilt, azimuth spacing) is
currently taken on faith from CAD + calipers, and every rig pose is solved by
PnP *through* those constants -- so a reprojection or PnP residual can never
falsify them ([[feedback_self_consistent_wrong_camera]]).

This script breaks that loop: when >=2 cameras see the same tag in the same
frame, its 4 corners are triangulated directly from the calibrated
intrinsics + fitted extrinsics. The resulting world-frame corner positions
depend on NO rig-geometry assumption whatsoever. From them we measure, as
observables:

  * the black-square edge length           (model says 18.00 mm)
  * the tag-centre-to-tag-centre distance  (model says 2*19.35*sin60 = 33.52 mm)
  * each tag centre's radius about the fitted 3-tag axis (model says 19.35 mm)
  * each tag normal's tilt from radial     (model says 45.0 deg)

A disagreement localizes which constant is wrong. Agreement rules the whole
geometry block out and forces the defect upstream into the frame definition.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2

import rig_geometry as rg
import rig_fusion
from rig_center_spread import load_session, world_transforms


def projection_matrices(meta, transforms, serials):
    """{serial: (P 3x4, K, dist)} with P mapping WORLD -> that camera's pixels."""
    out = {}
    for serial in serials:
        K = np.asarray(meta[serial]['color_intrinsics'], dtype=np.float64)
        dist = np.asarray(meta[serial]['dist_coeffs'], dtype=np.float64)
        R_w_c, t_w_c = transforms[serial]
        # world -> cam is the inverse of cam -> world
        R_c_w = R_w_c.T
        t_c_w = -R_c_w @ t_w_c
        P = np.hstack([R_c_w, t_c_w.reshape(3, 1)])  # normalized coords, K applied later
        out[serial] = (P, K, dist)
    return out


def triangulate(observations):
    """observations: list of (P 3x4 world->normalized-cam, xy_normalized).
    Linear DLT triangulation in world coordinates. Returns (3,)."""
    rows = []
    for P, xy in observations:
        x, y = xy
        rows.append(x * P[2] - P[0])
        rows.append(y * P[2] - P[1])
    A = np.asarray(rows)
    _u, _s, vt = np.linalg.svd(A[:, :3].T @ A[:, :3])
    # Solve A[:, :3] @ X = -A[:, 3] in least squares (inhomogeneous form is stable here)
    X, *_ = np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)
    return X


def undistort_to_normalized(points_px, K, dist):
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.undistortPoints(pts, K, dist)
    return out.reshape(-1, 2)


def fit_axis_through_tag_centres(centres, normals):
    """Axis direction from the summed tag normals (CLAUDE.md's working
    assumption, CAD-confirmed to 0.19 deg by cad_geometry), axis point from the
    centroid of the 3 tag centres."""
    axis = np.sum(normals, axis=0)
    axis /= np.linalg.norm(axis)
    return np.mean(centres, axis=0), axis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--output', default=None)
    parser.add_argument('--min-cams', type=int, default=2)
    parser.add_argument('--package', default=None,
                        help='Package dir, to report heights above scene/table_plane.json.')
    args = parser.parse_args()

    meta, records = load_session(args.session)
    serials = [s for s in meta if len(s) == 12 and s.isdigit()]
    world_serial = serials[0]
    transforms = world_transforms(meta, world_serial, serials)
    cams = projection_matrices(meta, transforms, serials)

    lines = []
    def emit(s=''):
        print(s)
        lines.append(s)

    edge_lens, centre_dists, radii, tilts, axial_spread = [], [], [], [], []
    rig_centres, rig_tips = [], []
    n_frames_used = 0

    up = None
    if args.package:
        from rig_height_audit import table_height_fn as _thf
        _h, _v = _thf(args.package)
        plane = json.load(open(os.path.join(args.package, 'scene', 'table_plane.json')))
        nrm = np.asarray(plane['normal'], dtype=float)
        nrm /= np.linalg.norm(nrm)
        up = nrm if _h(nrm * 0.1)[0] > _h(np.zeros(3))[0] else -nrm

    for rec in records:
        # Gather, per tag id, the cameras that saw it.
        by_tag = {}
        for serial in serials:
            det = rec['detections'].get(serial) or {}
            for tag_id, tag in (det.get('tags') or {}).items():
                by_tag.setdefault(int(tag_id), []).append((serial, np.asarray(tag['corners'],
                                                                              dtype=np.float64)))

        tag_corners_world = {}
        for tag_id, obs in by_tag.items():
            if len(obs) < args.min_cams:
                continue
            corners_world = []
            for corner_idx in range(4):
                views = []
                for serial, corners in obs:
                    P, K, dist = cams[serial]
                    xy = undistort_to_normalized(corners[corner_idx], K, dist)[0]
                    views.append((P, xy))
                corners_world.append(triangulate(views))
            tag_corners_world[tag_id] = np.asarray(corners_world)

        if not tag_corners_world:
            continue
        n_frames_used += 1

        # Observable 1: black-square edge length.
        for tag_id, cw in tag_corners_world.items():
            for i in range(4):
                edge_lens.append(np.linalg.norm(cw[i] - cw[(i + 1) % 4]) * 1000.0)

        # Observables 2-4 need all three tags triangulated in the same frame.
        if len(tag_corners_world) == 3:
            ids = sorted(tag_corners_world)
            centres, normals = [], []
            for tag_id in ids:
                cw = tag_corners_world[tag_id]
                centres.append(cw.mean(axis=0))
                n = np.cross(cw[1] - cw[0], cw[3] - cw[0])
                normals.append(n / np.linalg.norm(n))
            centres = np.asarray(centres)
            normals = np.asarray(normals)

            for i in range(3):
                centre_dists.append(np.linalg.norm(centres[i] - centres[(i + 1) % 3]) * 1000.0)

            axis_point, axis_dir = fit_axis_through_tag_centres(centres, normals)

            if up is not None:
                # Orient the tube axis to point away from the table. This is the
                # physical setup, not an inference: the operator holds the rig with
                # the tag mount up and the tactile cap down onto the plush. The
                # triangulated normals' own sign depends on corner winding, so the
                # summed-normal axis has an arbitrary sign that must be pinned here.
                axis_up = axis_dir if axis_dir @ up > 0 else -axis_dir
                rig_centres.append(axis_point)
                rig_tips.append(axis_point - rg.DEFAULT_TACTILE_OFFSET_M * axis_up)

            axials = []
            for centre, normal in zip(centres, normals):
                rel = centre - axis_point
                axial = float(rel @ axis_dir)
                radial_vec = rel - axial * axis_dir
                radius = np.linalg.norm(radial_vec)
                radii.append(radius * 1000.0)
                axials.append(axial * 1000.0)
                radial_unit = radial_vec / radius
                tilts.append(np.degrees(np.arctan2(normal @ axis_dir, normal @ radial_unit)))
            axial_spread.append(max(axials) - min(axials))

    if args.package:
        from rig_height_audit import table_height_fn
        height, verts = table_height_fn(args.package)
        tmpl = height(verts).flatten()
        emit()
        emit(f"template height span: {tmpl.min():.1f} .. {tmpl.max():.1f} mm")
        up_probe = height(np.zeros((1, 3)))[0]
        centre_h = height(np.asarray(rig_centres))
        emit()
        emit("MODEL-FREE rig_center (centroid of the 3 triangulated tag centres --")
        emit("t_rig_tag is purely radial, so this centroid IS rig_center by definition):")
        emit(f"  n={centre_h.size}  median {np.median(centre_h):.1f} mm  "
             f"p10 {np.percentile(centre_h, 10):.1f}  p90 {np.percentile(centre_h, 90):.1f}")
        tip_h = height(np.asarray(rig_tips))
        emit(f"  tip at -{rg.DEFAULT_TACTILE_OFFSET_M * 1000:.1f} mm along the axis: "
             f"median {np.median(tip_h):.1f} mm  "
             f"p10 {np.percentile(tip_h, 10):.1f}  p90 {np.percentile(tip_h, 90):.1f}  "
             f"below-table {100.0 * np.mean(tip_h < 0):.1f}%")
        _ = up_probe

    def report(label, values, model):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        emit(f"  {label:<34} n={v.size:5d}  median {np.median(v):8.2f}  "
             f"p10 {np.percentile(v, 10):8.2f}  p90 {np.percentile(v, 90):8.2f}   "
             f"model says {model}")

    emit(f"session: {args.session}")
    emit(f"frames with >=1 tag seen by >={args.min_cams} cameras: {n_frames_used}")
    emit()
    emit("Model-free triangulated rig geometry (no rig_geometry constants used):")
    report("black-square edge (mm)", edge_lens, "18.00")
    report("tag-centre spacing (mm)", centre_dists,
           f"{2 * rg.DEFAULT_RADIUS_M * 1000 * np.sin(np.radians(60)):.2f}")
    report("tag-centre radius about axis (mm)", radii, f"{rg.DEFAULT_RADIUS_M * 1000:.2f}")
    report("tag normal tilt from radial (deg)", tilts, f"{rg.DEFAULT_TILT_DEG:.1f}")
    report("axial spread across the 3 tags (mm)", axial_spread, "0.00 (coplanar)")

    if args.output:
        with open(args.output, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"\nwrote {args.output}")


if __name__ == '__main__':
    main()
