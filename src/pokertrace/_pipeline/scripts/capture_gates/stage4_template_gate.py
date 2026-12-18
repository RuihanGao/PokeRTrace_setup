"""Stage 4 gate: does the template mesh match the physical object?

This is the gate `c10_poke_v1` never had. It shipped 26/26 structural checks and was
physically unusable because its template was 11 mm short, and nothing self-consistent could
see it -- the registration fits a *similarity*, so a scale error is absorbed into `s` and
every structural check still passes.

Two independent references, both of which played no part in building the template:

* **the operator's ruler** -- the only truly external measurement;
* **depth** -- metric, from the cameras' own stereo, and absent from the board-corner fit.

### The convention, calibrated rather than chosen

PIPELINE quotes the c11 reference as "99.5 mm vs ~99 mm measured" without saying how 99.5 was
computed, and the candidate estimators differ by 5.6 mm on a ragged mesh -- enough to flip the
verdict. Running all of them on c11's template, the **raw max** reproduces 99.5 exactly, so
that is the published convention and the one this gate scores. The others are printed beside
it because the SPREAD between them measures how ragged the reconstruction is: c11 reads
99.5 / 97.6 / 98.1 (crisp top), YellowToast scan_01 read 88.3 / 86.6 / 82.7 (noisy top).

Choosing the estimator after seeing the answer is how a bad package gets accepted and a good
one rejected. Do not add an estimator here without re-checking it against c11's 99.5.

### Reading a lateral disagreement

A ruler reading smaller than *both* reconstructions usually means the ruler measured a
different thing -- the base footprint rather than the widest cross-section, for an object that
bulges above the table. On YellowToast both scans and depth agreed on ~102 mm against a ruler
"about 94", and the ruler's definition was the discrepancy. State which you measured.

Usage:
    ~/.sam2_venv/bin/python scripts/capture_gates/stage4_template_gate.py \\
        --template data/meshes/<DIR>/plush_template_world.obj \\
        --table-plane logs/<DATE>/table_plane.json \\
        --ruler-height-mm 80.2 [--ruler-length-mm 94 --ruler-width-mm 55.5] \\
        [--session <static registration session>   # enables the depth comparison] \\
        [--object-center X Y Z] \\
        --output logs/<DATE>/stage4_gate.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import _common as c

# c11 passed at max/ruler = 1.005. 1.08 admits a mesh whose extreme top vertex is a few mm
# proud of the bulk on an ~80-100 mm object, which a photogrammetric scan of a pale,
# low-texture surface will be, while still catching the c10-class 11 mm error (0.88).
HEIGHT_RATIO_BAND = (0.92, 1.08)
# Template vs depth is the tighter and more trustworthy comparison -- both are
# reconstructions of the same surface, so a real disagreement means one of them is wrong.
TEMPLATE_VS_DEPTH_LIMIT_MM = 3.0
BODY_SLAB_MM = (15.0, 65.0)     # excludes the melt skirt at the table contact
TRIM_PCT = 1.0                  # applied identically to every source -- see _common


def describe_heights(h_mm):
    return {'max': float(h_mm.max()), 'p99': float(np.percentile(h_mm, 99)),
            'p95': float(np.percentile(h_mm, 95)), 'modal_top': c.modal_top(h_mm)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--template', required=True)
    ap.add_argument('--table-plane', required=True)
    ap.add_argument('--ruler-height-mm', type=float, required=True)
    ap.add_argument('--ruler-length-mm', type=float, default=None)
    ap.add_argument('--ruler-width-mm', type=float, default=None)
    ap.add_argument('--session', default=None,
                    help='Static-registration session; enables the depth comparison, which '
                         'is the more trustworthy of the two references.')
    ap.add_argument('--object-center', type=float, nargs=3, default=None,
                    metavar=('X', 'Y', 'Z'), help='Defaults to the template body centroid.')
    ap.add_argument('--object-radius', type=float, default=0.085)
    ap.add_argument('--output', default=None)
    args = ap.parse_args()

    normal, d = c.table_plane(args.table_plane)
    e1, e2 = c.table_axes(normal)
    plan = lambda P: np.stack([P @ e1, P @ e2], 1)                 # noqa: E731

    tmpl = c.load_obj_verts(args.template)
    h_t = c.heights_mm(tmpl, normal, d)
    body = tmpl[(h_t >= BODY_SLAB_MM[0]) & (h_t < BODY_SLAB_MM[1])]
    if len(body) < 20:
        raise SystemExit(f'only {len(body)} template vertices in the '
                         f'{BODY_SLAB_MM[0]:.0f}-{BODY_SLAB_MM[1]:.0f} mm body slab -- '
                         'is --table-plane the one this template was built against?')
    centre = np.asarray(args.object_center) if args.object_center is not None \
        else body.mean(axis=0)

    gate = c.Gate('Stage 4 -- template vs the physical object')
    results = {'template': args.template}

    # ---- height, every estimator, scored on the published convention (max) ----
    est = describe_heights(h_t)
    results['template_height_mm'] = est
    ratio = est['max'] / args.ruler_height_mm
    results['height_ratio_max_over_ruler'] = ratio
    spread = est['max'] - est['modal_top']
    gate.check(
        HEIGHT_RATIO_BAND[0] <= ratio <= HEIGHT_RATIO_BAND[1],
        f'template height / ruler is within {HEIGHT_RATIO_BAND}',
        f'ruler {args.ruler_height_mm:.1f} mm\n'
        f'template max {est["max"]:.1f}  p99 {est["p99"]:.1f}  p95 {est["p95"]:.1f}  '
        f'modal top {est["modal_top"]:.1f} mm\n'
        f'ratio (max/ruler) = {ratio:.3f}   [c11 passed at 1.005]\n'
        f'estimator spread max-modal = {spread:.1f} mm '
        f'({"crisp top" if spread < 3 else "ragged top -- a low-texture surface scans badly"})')

    # ---- lateral, same trim on every source ----
    tl, tw = c.trimmed_extent(plan(body), TRIM_PCT)
    rl, rw, rang = c.min_area_extent(plan(body) * 1000.0)
    results['template_body_mm'] = {'long': tl * 1000, 'short': tw * 1000}
    results['template_body_rect_mm'] = ({'long': rl, 'short': rw, 'angle_deg': rang}
                                        if rl is not None else None)
    lateral_note = (f'template body slab ({BODY_SLAB_MM[0]:.0f}-{BODY_SLAB_MM[1]:.0f} mm): '
                    f'{tl*1000:.1f} x {tw*1000:.1f} mm   [principal axes, trim {TRIM_PCT}%]')
    if rl is not None:
        lateral_note += (f'\nmin-area rect: {rl:.1f} x {rw:.1f} mm at {rang:.1f} deg   '
                         '[rotation invariant; use THIS against a ruler laid on the faces]')
    if args.ruler_length_mm and args.ruler_width_mm:
        lateral_note += (f'\nruler: {args.ruler_length_mm:.1f} x {args.ruler_width_mm:.1f} mm'
                         f'   principal ratios {tl*1000/args.ruler_length_mm:.3f} / '
                         f'{tw*1000/args.ruler_width_mm:.3f}')
        if rl is not None:
            lateral_note += (f'   rect ratios {rl/args.ruler_length_mm:.3f} / '
                             f'{rw/args.ruler_width_mm:.3f}')
    gate.note('lateral dimensions', lateral_note)

    # ---- depth, the independent reconstruction ----
    if args.session:
        dep = c.depth_cloud(args.session)
        near = np.linalg.norm(plan(dep) - plan(centre[None])[0], axis=1) < args.object_radius
        h_d = c.heights_mm(dep[near], normal, d) - c.DEPTH_BIAS_MM
        h_d = h_d[(h_d > 3) & (h_d < 200)]
        if h_d.size < 200:
            gate.note('depth comparison skipped', f'only {h_d.size} depth points on the object')
        else:
            dest = describe_heights(h_d)
            results['depth_height_mm'] = dest
            gap = abs(est['max'] - dest['max'])
            results['template_vs_depth_max_mm'] = gap
            gate.check(
                gap <= TEMPLATE_VS_DEPTH_LIMIT_MM,
                f'template agrees with depth to {TEMPLATE_VS_DEPTH_LIMIT_MM:.0f} mm in height',
                f'template max {est["max"]:.1f} vs depth max {dest["max"]:.1f} mm  '
                f'(gap {gap:.1f})\n'
                f'template p99 {est["p99"]:.1f} vs depth p99 {dest["p99"]:.1f} mm\n'
                'depth took no part in building the template, so this is independent '
                'evidence about the mesh rather than a restatement of the fit')
            # Same body slab as the template, or this measures the crop disc rather than
            # the object -- a 85 mm radius crop trivially reports ~158 mm in every direction.
            dep_near = dep[near]
            h_near = c.heights_mm(dep_near, normal, d) - c.DEPTH_BIAS_MM
            dep_body = dep_near[(h_near >= BODY_SLAB_MM[0]) & (h_near < BODY_SLAB_MM[1])]
            dl, dw = c.trimmed_extent(plan(dep_body), TRIM_PCT)
            drl, drw, _ = c.min_area_extent(plan(dep_body) * 1000.0)
            results['depth_body_mm'] = ({'long': dl * 1000, 'short': dw * 1000}
                                        if dl is not None else None)
            results['depth_body_rect_mm'] = ({'long': drl, 'short': drw}
                                             if drl is not None else None)
            gate.note('depth lateral (stereo over-reads edges; compare trends, not absolutes)',
                      f'{dl*1000:.1f} x {dw*1000:.1f} mm principal, '
                      f'{drl:.1f} x {drw:.1f} mm min-area rect   '
                      f'(n={len(dep_body)}, same body slab)'
                      if dl is not None else 'too few depth points in the body slab')
            # Judge the "reads longer than the ruler" hint on the ROTATION-INVARIANT measure.
            # On a square footprint the principal-axis extent is degenerate and over-reads by
            # up to sqrt(2), which fired this hint on CheeseBlock's correct 70 mm template and
            # sent the reader after the ruler's definition instead of the estimator's.
            cmp_t = rl if rl is not None else tl * 1000
            cmp_d = drl if drl is not None else (dl * 1000 if dl is not None else None)
            if (args.ruler_length_mm and cmp_d is not None
                    and cmp_t > args.ruler_length_mm * 1.03
                    and cmp_d > args.ruler_length_mm * 1.03):
                gate.note('both reconstructions read longer than the ruler',
                          'When template AND depth exceed the ruler in the same direction, '
                          'suspect the ruler measured the base footprint rather than the '
                          'widest cross-section. Record which you measured.')
    else:
        gate.note('depth comparison skipped',
                  'pass --session to enable; it is the more trustworthy of the two references')

    code = gate.report()
    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        with open(args.output, 'w') as fh:
            json.dump({'passed': not gate.failed, 'results': results}, fh, indent=2)
        print(f'  wrote {args.output}')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
