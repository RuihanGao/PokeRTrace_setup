"""Stage 7 physical audit: the acceptance test, read from the PACKAGE's own files.

`verify_package.py` is structural -- it checks that the shipped files are consistent with each
other and with the README. It cannot tell whether the result is physically possible, and
`c10_poke_v1` passed it 26/26 while being unusable. **A passing check count is not
acceptance. This is.**

Four measurements:

1. **Contact points above the table** (gate >= 99 %). The headline, but weak on its own -- a
   tip resting on the TABLETOP is also above the table, which is how a force-only
   `contact_flag` let a set-down event through on YellowToast v1.

2. **Contact points near the object.** The check that catches what (1) cannot. A contact event
   far from the template is not an object contact whatever the force says.

3. **Contact points inside the object's envelope** (gate >= 95 %), measured from height above
   the table and radius from the object's own axis. This is the **sign-free** penetration
   measure, and it is the one to believe -- see (4).

4. **Indentation at each contact onset**, corrected for the template's own local error. The
   template surface is itself a reconstruction, so a tip resting on the real surface already
   reads as "inside" a template that sits proud of it. Depth measured the real surface during
   the static-registration capture, so the correction is a measurement rather than a fudge.
   PIPELINE expects indentation to order by *compliance*, not by force -- pokes at different
   spots SHOULD give more depth at less force on a softer region.

   **Its SIGN is only meaningful on a watertight template** (Known Issue 25), and no template
   this project has shipped is watertight. The audit now checks `is_watertight()` and says so
   on every run rather than leaving the reader to remember. Where it is False the magnitudes
   still carry information but "into" vs "out of" does not -- use (3) instead.

4. **Saturation against the TABLE, not the frame.** `verify_package`'s own saturation check
   divides by the frame-wide mean, which includes the object (Known Issue 16a), and fails on
   good data -- the accepted reference delivery `c11_poke_v1` fails it too, also at 25/26.
   Measured against a geometric ring outside the object's projected silhouette instead, plus
   the fraction of points actually inside that silhouette, which is the proposition the check
   is a proxy for.

Usage:
    ~/.sam2_venv/bin/python scripts/capture_gates/stage7_audit.py \\
        --package data/packages/<OBJ>_poke_v1 \\
        [--session <static registration session>]   # enables the indentation correction
        [--pokes logs/<DATE>/stage5_gate.json]      # enables per-poke indentation
        --output logs/<DATE>/stage7_audit.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import _common as c

ABOVE_TABLE_MIN = 0.99          # PIPELINE's gate; c11 and YellowToast both 100 %
NEAR_OBJECT_MAX_MM = 60.0       # genuine pokes scored 13-27 mm; a tabletop set-down, 129-131
NEAR_OBJECT_MIN = 0.99
SATURATION_VS_TABLE_MIN = 1.3   # c11 scored 1.39-1.70 on this measure
SILHOUETTE_MIN = 0.95           # c11 scored 98.8-100 %
NEIGH_M = 0.008                 # radius for reading a surface height at a contact spot
# BrownSandwich take1/take2 scored 97.5 % / 98.2 % on the envelope measure. The gate sits
# below that because the envelope is deliberately a loose outer bound -- a deformable object
# pressed at its rim legitimately puts a tip slightly outside the static footprint.
ENVELOPE_MIN = 0.95


def contact_points(pkg):
    """(points, times) for every contact-flagged frame with a solved contact point."""
    rows = list(csv.DictReader(open(os.path.join(pkg, 'rig', 'force.csv'))))
    times = np.array([float(r['timestamp']) for r in rows])
    times -= times[0]
    pts, keep = [], []
    for i, r in enumerate(rows):
        if r.get('contact_flag', '').strip().lower() not in ('1', 'true'):
            continue
        if not r.get('cx', '').strip():
            continue
        pts.append([float(r[a]) for a in ('cx', 'cy', 'cz')])
        keep.append(i)
    return np.asarray(pts), times[keep]


def project(points, cam):
    """World -> pixel through a package calibration entry."""
    T = np.asarray(cam['T_world_from_cam'])
    R_cw, t_cw = T[:3, :3].T, -T[:3, :3].T @ T[:3, 3]
    P = (R_cw @ np.asarray(points).T).T + t_cw
    front = P[:, 2] > 1e-6
    K = np.asarray(cam.get('K_undistorted', cam.get('K_raw')))
    return np.stack([K[0, 0] * P[front, 0] / P[front, 2] + K[0, 2],
                     K[1, 1] * P[front, 1] / P[front, 2] + K[1, 2]], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--package', required=True)
    ap.add_argument('--session', default=None,
                    help='Static-registration session, for the local template-error '
                         'correction on indentation.')
    ap.add_argument('--pokes', default=None,
                    help="stage5_capture_gate.py's output JSON, for per-poke indentation.")
    ap.add_argument('--output', default=None)
    args = ap.parse_args()

    pkg = args.package
    import open3d as o3d
    normal, d = c.table_plane(os.path.join(pkg, 'scene', 'table_plane.json'))
    template_path = os.path.join(pkg, 'scene', 'plush_template_world.obj')
    verts = c.load_obj_verts(template_path)
    sign = 1.0 if np.median(c.heights_mm(verts, normal, d)) > 0 else -1.0

    gate = c.Gate('Stage 7 -- physical audit')
    results = {'package': pkg, 'table_plane_sign': sign}

    cp, ct = contact_points(pkg)
    if not len(cp):
        gate.check(False, 'the package has solved contact points', 'none found in force.csv')
        return gate.report()

    # ---- 1. above the table ----
    h = sign * c.heights_mm(cp, normal, d)
    frac_above = float((h > 0).mean())
    results['contact_above_table'] = {'n': int(len(cp)), 'fraction': frac_above,
                                      'median_mm': float(np.median(h))}
    gate.check(frac_above >= ABOVE_TABLE_MIN,
               f'at least {ABOVE_TABLE_MIN:.0%} of contact points are above the table',
               f'{frac_above*100:.1f}% of {len(cp)} points\n'
               f'height p05 {np.percentile(h,5):+.1f}  median {np.median(h):+.1f}  '
               f'p95 {np.percentile(h,95):+.1f} mm')

    # ---- 2. near the object ----
    dist = np.linalg.norm(verts[None, :, :] - cp[:, None, :], axis=2).min(axis=1) * 1000
    frac_near = float((dist <= NEAR_OBJECT_MAX_MM).mean())
    results['contact_near_object'] = {'fraction': frac_near,
                                      'median_mm': float(np.median(dist)),
                                      'max_mm': float(dist.max())}
    far = ct[dist > NEAR_OBJECT_MAX_MM]
    gate.check(frac_near >= NEAR_OBJECT_MIN,
               f'at least {NEAR_OBJECT_MIN:.0%} of contact points are within '
               f'{NEAR_OBJECT_MAX_MM:.0f} mm of the template',
               f'{frac_near*100:.1f}%; distance median {np.median(dist):.1f}  '
               f'max {dist.max():.1f} mm\n'
               + (f'frames outside at t = '
                  f'{", ".join(f"{x:.1f}" for x in far[:8])} s -- a set-down on the table '
                  f'reads as contact if contact_flag is force-only' if len(far) else
                  'no stray contact events'))

    # ---- 3. inside the object's envelope: the SIGN-FREE penetration measure ----
    frac_env, env = c.envelope_containment(cp, verts, normal * sign, d * sign)
    results['contact_inside_envelope'] = env
    gate.check(frac_env >= ENVELOPE_MIN,
               f'at least {ENVELOPE_MIN:.0%} of contact points are inside the object envelope '
               f'(height AND radius -- no signed distance)',
               f'{frac_env*100:.1f}% of {env["n"]} points\n'
               f'tip height   p05 {env["height_mm"]["p05"]:+.1f}  '
               f'median {env["height_mm"]["median"]:+.1f}  '
               f'p95 {env["height_mm"]["p95"]:+.1f} mm   '
               f'(object spans {env["object"]["height_mm"][0]:.1f}..'
               f'{env["object"]["height_mm"][1]:.1f})\n'
               f'tip radius   p05 {env["radius_mm"]["p05"]:.1f}  '
               f'median {env["radius_mm"]["median"]:.1f}  '
               f'p95 {env["radius_mm"]["p95"]:.1f} mm   '
               f'(object p95 radius {env["object"]["radius_p95_mm"]:.1f})\n'
               'height and radius have no inside/outside blind spot, unlike a signed distance '
               'or a nearest-neighbour to a depth surface (Known Issue 25)')

    # ---- 4. indentation, corrected for the template's own local error ----
    watertight = c.mesh_is_watertight(template_path)
    results['template_is_watertight'] = watertight
    gate.note(f'template is_watertight = {watertight}',
              ('the signed-distance sign below is meaningful' if watertight else
               'so the signed-distance SIGN below is UNDEFINED (Known Issue 25) -- magnitudes '
               'still inform, "into" vs "out of" does not. Judge penetration from check 3 '
               'above. No template this project has shipped is watertight.'))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.io.read_triangle_mesh(template_path)))
    pokes = (c.load_json(args.pokes)['results']['pokes'] if args.pokes else [])
    if pokes:
        e1, e2 = c.table_axes(normal)
        plan = lambda P: np.stack([P @ e1, P @ e2], 1)             # noqa: E731
        dep = c.depth_cloud(args.session) if args.session else None
        lines, results['indentation'] = [], []
        for i, pk in enumerate(pokes, 1):
            sel = (ct >= pk['start_s']) & (ct <= pk['start_s'] + 0.6)
            if sel.sum() < 2:
                continue
            onset = cp[sel]
            sd = float(np.median(scene.compute_signed_distance(
                o3d.core.Tensor(onset.astype(np.float32))).numpy())) * 1000
            row = {'poke': i, 'hold_N': pk['hold_N'], 'into_template_mm': -sd}
            msg = (f'P{i} (hold {pk["hold_N"]:.3f} N): {-sd:6.2f} mm into the template')
            if dep is not None:
                xy = plan(onset.mean(axis=0)[None])[0]
                tsel = np.linalg.norm(plan(verts) - xy, axis=1) < NEIGH_M
                dsel = np.linalg.norm(plan(dep) - xy, axis=1) < NEIGH_M
                if tsel.sum() >= 3 and dsel.sum() >= 20:
                    t_surf = np.percentile(c.heights_mm(verts[tsel], normal, d), 95)
                    d_surf = np.percentile(
                        c.heights_mm(dep[dsel], normal, d) - c.DEPTH_BIAS_MM, 95)
                    row['local_template_error_mm'] = float(t_surf - d_surf)
                    row['corrected_mm'] = float(-sd - (t_surf - d_surf))
                    msg += (f'   local template error {t_surf - d_surf:+5.2f} mm'
                            f'   -> {row["corrected_mm"]:6.2f} mm into the real object')
            results['indentation'].append(row)
            lines.append(msg)
        if lines:
            depths = [r.get('corrected_mm', r['into_template_mm'])
                      for r in results['indentation']]
            forces = [r['hold_N'] for r in results['indentation']]
            lines.append(f'forces {np.round(forces, 3)} N -> depth {np.round(depths, 2)} mm')
            lines.append('pokes at different spots should order by COMPLIANCE, not by force: '
                         'more depth at less force means a softer region, not an error')
            if not watertight:
                lines.append('SIGN UNRELIABLE: the template is not watertight, so read these '
                             'as magnitudes only and take penetration from check 3.')
            gate.note('indentation at contact onset (c11 reference: 0.4-8.7 mm)',
                      '\n'.join(lines))
    else:
        gate.note('indentation not measured', 'pass --pokes (stage5 output) to enable')

    # ---- 4. saturation against the table ----
    import cv2
    import h5py
    cams = c.load_json(os.path.join(pkg, 'calibration', 'cameras.json'))['cameras']
    with h5py.File(os.path.join(pkg, 'tracking', 'tracks_selected_100.h5'), 'r') as f:
        uv = f['uv'][:]
        serials = [s.decode() if isinstance(s, bytes) else s for s in f['camera_serials'][:]]
    tracked = np.flatnonzero(np.isfinite(uv).all(axis=-1).any(axis=(0, 2)))
    frame = int(tracked[0])
    lines, ratios, insides = [], [], []
    for ci, serial in enumerate(serials):
        cap = cv2.VideoCapture(os.path.join(pkg, 'videos', f'{serial}.mp4'))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        got, img = cap.read()
        cap.release()
        if not got:
            continue
        H, W = img.shape[:2]
        sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1].astype(float)
        hull = cv2.convexHull(project(verts, cams[serial]).astype(np.int32))
        obj = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(obj, hull, 1)
        ring = cv2.dilate(obj, np.ones((61, 61), np.uint8)) - obj
        pts = uv[:, frame, ci, :]
        pts = pts[np.isfinite(pts).all(axis=1)]
        pi = np.clip(np.round(pts).astype(int), [0, 0], [W - 1, H - 1])
        s_pts = float(np.median(sat[pi[:, 1], pi[:, 0]]))
        s_table = float(np.median(sat[ring > 0]))
        inside = float(obj[pi[:, 1], pi[:, 0]].astype(bool).mean())
        ratios.append(s_pts / max(s_table, 1e-6))
        insides.append(inside)
        lines.append(f'{serial}: {len(pts):3d} pts  S(points) {s_pts:5.1f}  '
                     f'S(table) {s_table:5.1f}  ratio {ratios[-1]:4.2f}x  '
                     f'inside silhouette {inside*100:5.1f}%')
    results['saturation'] = {'frame': frame, 'ratio_vs_table': ratios,
                             'fraction_inside_silhouette': insides}
    gate.check(min(ratios) >= SATURATION_VS_TABLE_MIN and min(insides) >= SILHOUETTE_MIN,
               'tracked points are on the object, measured against the TABLE',
               '\n'.join(lines) +
               f'\nmeasured at frame {frame} (the first tracked frame).\n'
               "verify_package's own version of this check divides by the FRAME-WIDE mean "
               '(Known Issue 16a) and fails on good data -- c11_poke_v1 fails it too, at 25/26.\n'
               'absolute saturation is not comparable across frames: the camera white '
               'balance drifts over the opening seconds. Compare ratios within a frame.')

    code = gate.report()
    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        with open(args.output, 'w') as fh:
            json.dump({'passed': not gate.failed, 'results': results}, fh, indent=2)
        print(f'  wrote {args.output}')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
