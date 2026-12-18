"""Calibrate the ONE physical parameter the marker placement leaves free.

Nominally the marker centre sits 15.0 mm down-slope from the pad's upper edge,
because a 30 mm sheet corner-aligned to the pad puts its centre at half its own
width. But that is a hand-gluing operation, so the true down-slope distance `u`
carries a tolerance of a few tenths of a millimetre.

`u` is load-bearing twice over, which is what makes it worth calibrating rather
than assuming:

    r_inplane = r_pad_top + u*sin(tilt)      -> sets the reconstructed world scale
    z_marker  = z_pad_top - u*cos(tilt)      -> sets the lever arm

Those pull in OPPOSITE directions: pushing the marker further down-slope widens
the ring (raising k) and lowers the marker plane (shortening the lever). So the
two observables -- the board's known 84/124 mm pitch, and the tip landing on the
plush at contact onset -- are not redundant. They constrain `u` from different
sides, and agreeing on one value is a real check rather than a fit.

This sweeps `u` against the board alone. The lever implied at the chosen `u` is
then reported so it can be compared against the onset measurement, which this
never sees.
"""
import argparse
import json
import os

import numpy as np

import rig_geometry as rg
from board_scale_check import collect
from calibrate_rig_radius import board_scale, fit_extrinsics, samples_for_model
from marker_placement import PAD_SIDE_M, SHEET_SIDE_M, pad_top_edge_from_cad
from offline_extrinsic_samples import load_intrinsics

CAD_PAD_RADIUS_M = 0.019350
CAD_PAD_AXIAL_M = 0.008161
TILT_DEG = 45.0
# Ring-gap chain beyond the marker plane: 120 mm ring gap + 11 mm cap ring to
# broad face + 4.7 mm broad face to contact.
CHAIN_BEYOND_MARKER_MM = 135.7
# Caliper route: marker sheet top edge -> contact, operator 2026-10-11.
SHEET_TOP_TO_CONTACT_MM = 153.7


def geometry_for_u(u_m, pad_side_m=PAD_SIDE_M, sheet_side_m=SHEET_SIDE_M):
    """(in-plane radius, tangential offset, marker-plane axial height) for a given
    down-slope distance from the pad's upper edge."""
    theta = np.radians(TILT_DEG)
    r_top, z_top = pad_top_edge_from_cad(CAD_PAD_RADIUS_M, CAD_PAD_AXIAL_M, TILT_DEG,
                                         pad_side_m)
    return (r_top + u_m * np.sin(theta),
            (sheet_side_m - pad_side_m) / 2.0,
            z_top - u_m * np.cos(theta))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rig-session', action='append', required=True)
    ap.add_argument('--board-session', required=True)
    ap.add_argument('--serials', nargs='+',
                    default=['104122064031', '104122064169', '145522066514'])
    ap.add_argument('--world-serial', default='104122064031')
    ap.add_argument('--calib-dir',
                    default=os.path.join(os.environ.get("POKERTRACE_WORKSPACE", os.getcwd()), 'scripts/camera_calibration/data'))
    ap.add_argument('--u-mm', nargs='+', type=float,
                    default=[13.5, 14.0, 14.5, 15.0, 15.5, 16.0])
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    import cv2
    matrices, dists = load_intrinsics(args.serials, args.calib_dir)
    meta = json.load(open(os.path.join(args.board_session, 'camera_meta.json')))
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters())
    print('detecting board tags ...', flush=True)
    frames = collect(args.board_session, args.serials, detector)
    print(f'  {len(frames)} frames\n')

    print(f"{'u mm':>7} {'radius mm':>10} {'z mm':>8} {'k':>9} {'spread':>8} "
          f"{'lever(chain)':>13} {'lever(caliper)':>15}")
    rows = []
    for u_mm in args.u_mm:
        r, v, z = geometry_for_u(u_mm / 1000.0)
        tag_to_rig = rg.build_tag_to_rig_transforms(radius_m=r, tilt_deg=TILT_DEG,
                                                    tangential_offset_m=v)
        by_pair = samples_for_model(args.rig_session, args.serials, matrices, dists,
                                    0.018, tag_to_rig, args.stride)
        ext = fit_extrinsics(by_pair)
        k, spread = board_scale(frames, meta, args.serials, args.world_serial, ext)
        lever_chain = z * 1000 + CHAIN_BEYOND_MARKER_MM
        _rt, z_top = pad_top_edge_from_cad(CAD_PAD_RADIUS_M, CAD_PAD_AXIAL_M, TILT_DEG)
        lever_cal = SHEET_TOP_TO_CONTACT_MM - (z_top - z) * 1000
        print(f'{u_mm:7.2f} {r*1000:10.3f} {z*1000:8.3f} {k:9.4f} {spread:8.4f} '
              f'{lever_chain:13.2f} {lever_cal:15.2f}')
        rows.append({'u_mm': u_mm, 'radius_mm': r * 1000, 'tangential_mm': v * 1000,
                     'z_marker_mm': z * 1000, 'k': k, 'k_spread': spread,
                     'lever_ring_gap_mm': lever_chain, 'lever_caliper_mm': lever_cal})

    out = {'tilt_deg': TILT_DEG, 'pad_side_mm': PAD_SIDE_M * 1000,
           'sheet_side_mm': SHEET_SIDE_M * 1000, 'nominal_u_mm': SHEET_SIDE_M * 500,
           'sweep': rows}
    if len(rows) >= 2:
        u = np.array([r['u_mm'] for r in rows])
        k = np.array([r['k'] for r in rows])
        order = np.argsort(k)
        u_star = float(np.interp(1.0, k[order], u[order]))
        r, v, z = geometry_for_u(u_star / 1000.0)
        _rt, z_top = pad_top_edge_from_cad(CAD_PAD_RADIUS_M, CAD_PAD_AXIAL_M, TILT_DEG)
        out['u_for_unit_scale_mm'] = u_star
        out['radius_at_u_star_mm'] = r * 1000
        out['z_marker_at_u_star_mm'] = z * 1000
        out['lever_ring_gap_at_u_star_mm'] = z * 1000 + CHAIN_BEYOND_MARKER_MM
        out['lever_caliper_at_u_star_mm'] = SHEET_TOP_TO_CONTACT_MM - (z_top - z) * 1000
        print(f'\n  u giving k = 1.000 : {u_star:.2f} mm  '
              f'(nominal from a corner-aligned 30 mm sheet: 15.00 mm)')
        print(f'  -> in-plane radius  : {r*1000:.3f} mm  (+ {v*1000:.3f} mm tangential)')
        print(f'  -> marker plane z   : {z*1000:.3f} mm')
        print(f'  -> lever, ring-gap  : {out["lever_ring_gap_at_u_star_mm"]:.2f} mm')
        print(f'  -> lever, caliper   : {out["lever_caliper_at_u_star_mm"]:.2f} mm')

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    json.dump(out, open(args.output, 'w'), indent=2)
    print(f'\n-> {args.output}')


if __name__ == '__main__':
    main()
