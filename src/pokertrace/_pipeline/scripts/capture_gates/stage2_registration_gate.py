"""Stage 2 gate: is the registered scan in the right place, at the right size, and not
mirrored?

Four measurements, deliberately of different kinds, because the self-consistent ones cannot
catch the errors that have actually shipped:

1. **Tabletop vs the board plane** -- the registered scan's tabletop should land on the plane
   fitted from the board corners. Measured by dominant mode, not by averaging a box: the
   first attempt at this during the YellowToast session read +1.87 mm with a 4.6-8.5 mm std
   because the aluminium frame rails were inside the selection.

2. **The same, from depth** -- depth takes no part in the board-corner similarity fit, so its
   agreement with the fitted plane bounds the plane itself rather than restating it.

3. **Mirror check** -- `det(R)` must be exactly +1, and the object's location per depth must
   agree with its location in the registered scan. A mirror flip leaves the table plane
   coincident (so no planar metric can see it) while relocating the object by hundreds of mm.
   This is the substitute for `check_registration_flip.py`'s landmark arm, which fails
   benignly whenever the scan did not reach camera height -- see the note it prints.

4. **World scale `k`** -- read from `board_scale_check.py`'s output if given. The single most
   valuable number in the pipeline: it compares the reconstruction against a calipered
   physical ruler and is the only thing that catches a uniformly mis-scaled world, which
   every self-consistent check passes happily.

Usage:
    ~/.sam2_venv/bin/python scripts/capture_gates/stage2_registration_gate.py \\
        --session scripts/rig_tracking/data/static_registration_<DATE> \\
        --world-mesh data/meshes/<DATE>_world.obj \\
        --mesh-alignment mesh_alignment_<DATE>.json \\
        --table-plane logs/<DATE>/table_plane.json \\
        [--board-scale logs/<DATE>/board_scale.json] \\
        [--object-center X Y Z] \\
        --output logs/<DATE>/stage2_gate.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import _common as c

# Reference bands. The tabletop limit is PIPELINE's "within ~1 mm of the board plane";
# c11 scored +0.06 mm and YellowToast scan_02 -0.25 mm.
TABLETOP_LIMIT_MM = 1.0
# Depth's own agreement with the plane on bare wood. Looser because depth is noisier and
# carries a known small bias (see _common.DEPTH_BIAS_MM).
DEPTH_TABLETOP_LIMIT_MM = 3.0
# A mirror flip moves the object by hundreds of mm. 40 mm is far above the 13-25 mm that
# depth-vs-scan centroid comparison actually scored, and far below any flip.
MIRROR_LIMIT_MM = 40.0
SCALE_LIMIT = 0.02          # |k - 1|; c11 0.0056, YellowToast 0.0043


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True)
    ap.add_argument('--world-mesh', required=True,
                    help='The REGISTERED (world-frame) scan, i.e. mesh_align --output-mesh.')
    ap.add_argument('--mesh-alignment', required=True)
    ap.add_argument('--table-plane', required=True)
    ap.add_argument('--board-scale', default=None,
                    help="board_scale_check.py's output JSON, for the k check.")
    ap.add_argument('--object-center', type=float, nargs=3, default=None,
                    metavar=('X', 'Y', 'Z'),
                    help='Approximate object centre in world metres. Enables the '
                         'depth-vs-scan mirror check; without it only det(R) is checked.')
    ap.add_argument('--object-radius', type=float, default=0.085)
    ap.add_argument('--output', default=None)
    args = ap.parse_args()

    normal, d = c.table_plane(args.table_plane)
    align = c.load_json(args.mesh_alignment)
    scan = c.load_obj_verts(args.world_mesh)
    grid = align['joint_grid_pose']
    Rb, tb = np.asarray(grid['R']), np.asarray(grid['t']).ravel()

    gate = c.Gate('Stage 2 -- registration')
    results = {}

    # ---- 1/2. tabletop residual, scan and depth, at several radii about the board ----
    dep = c.depth_cloud(args.session)
    for label, pts, limit in (('registered scan', scan, TABLETOP_LIMIT_MM),
                              ('depth (independent)', dep, DEPTH_TABLETOP_LIMIT_MM)):
        board_xy = ((Rb.T @ (pts - tb).T).T)[:, :2]
        h = c.heights_mm(pts, normal, d)
        if label.startswith('depth'):
            h = h - c.DEPTH_BIAS_MM
        detail, worst = [], 0.0
        for radius in (0.20, 0.30):
            sel = np.linalg.norm(board_xy, axis=1) < radius
            med, n, std, _ = c.modal_surface(h[sel])
            if med is None:
                detail.append(f'{radius*1000:.0f} mm radius: too few points')
                continue
            worst = max(worst, abs(med))
            detail.append(f'{radius*1000:.0f} mm radius: {med:+6.3f} mm '
                          f'(n={n}, spread {std:.2f} mm)')
            results[f'tabletop_{label.split()[0]}_{int(radius*1000)}mm'] = {
                'median_mm': med, 'n': n, 'std_mm': std}
        # A large spread means the selection is not actually a flat surface -- the tell that
        # caught the frame-rail contamination. Surface it rather than only the median.
        gate.check(worst <= limit,
                   f'tabletop from the {label} sits within {limit:.0f} mm of the board plane',
                   '\n'.join(detail) + f'\nworst |median| {worst:.3f} mm')

    # ---- 3. mirror ----
    det = float(np.linalg.det(np.asarray(align['R'])))
    results['det_R'] = det
    gate.check(abs(det - 1.0) < 1e-6, 'det(R) = +1 (the fit is a rotation, not a reflection)',
               f'det(R) = {det:.9f}')

    if args.object_center is not None:
        centre = np.asarray(args.object_center, dtype=float)
        e1, e2 = c.table_axes(normal)
        plan = lambda P: np.stack([P @ e1, P @ e2], 1)            # noqa: E731
        ref = plan(centre[None])[0]
        hs, hd = c.heights_mm(scan, normal, d), c.heights_mm(dep, normal, d) - c.DEPTH_BIAS_MM
        near_s = (np.linalg.norm(plan(scan) - ref, axis=1) < args.object_radius) & (hs > 8)
        near_d = (np.linalg.norm(plan(dep) - ref, axis=1) < args.object_radius) & (hd > 8)
        if near_s.sum() >= 20 and near_d.sum() >= 50:
            offset = float(np.linalg.norm(scan[near_s].mean(0) - dep[near_d].mean(0)) * 1000)
            results['object_scan_vs_depth_mm'] = offset
            gate.check(offset <= MIRROR_LIMIT_MM,
                       'the object is in the same place per depth and per the registered scan',
                       f'centroid offset {offset:.1f} mm '
                       f'(limit {MIRROR_LIMIT_MM:.0f}; a mirror flip moves it hundreds of mm)\n'
                       f'scan verts {int(near_s.sum())}, depth points {int(near_d.sum())}')
        else:
            gate.note('object scan-vs-depth check skipped',
                      f'too few points near --object-center '
                      f'(scan {int(near_s.sum())}, depth {int(near_d.sum())})')
    else:
        gate.note('object scan-vs-depth mirror check skipped', 'pass --object-center to enable')

    # ---- 4. world scale ----
    if args.board_scale:
        k = float(c.load_json(args.board_scale)['k_median'])
        results['world_scale_k'] = k
        gate.check(abs(k - 1.0) <= SCALE_LIMIT,
                   f'world scale k is within {SCALE_LIMIT:.0%} of 1.000',
                   f'k = {k:.4f}  (c11 1.0056, YellowToast 1.0043)\n'
                   'measured against the calipered 84/124 mm board pitch -- the only check '
                   'that catches a uniformly mis-scaled world')
    else:
        gate.note('world scale k not checked',
                  'run board_scale_check.py and pass --board-scale; this is the single most '
                  'valuable number in the pipeline')

    code = gate.report()
    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        with open(args.output, 'w') as fh:
            json.dump({'passed': not gate.failed, 'results': results}, fh, indent=2)
        print(f'  wrote {args.output}')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
