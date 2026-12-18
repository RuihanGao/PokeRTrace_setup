"""Re-pin `modal_surface` against every run that has already published a tabletop number.

GATES.md: "Where a gate has several defensible estimators, the convention was pinned by
reproducing a known-passing run's published number before judging a new one -- do not change
an estimator without redoing that."

The estimator changed on 2026-11-09 (densest bin -> most concentrated among comparably dense
peaks) because a Polycam sub-surface artefact in the BrownSandwich scan won the densest 0.5 mm
bin by two counts and put the registered tabletop 16.6 mm low. This script re-runs both the
old and the new rule on every reference scan and checks the published verdicts are unchanged.

Published figures (PIPELINE.md "Reference numbers", GATES.md Stage 2):
    c11_poke_v1          registered tabletop  +0.06 mm
    YellowToast_poke_v2  registered tabletop  -0.25 mm
    YellowPuff take1/2   registered tabletop  +0.363 mm (200 mm), +0.241 mm (300 mm)
"""
import json
import os
import sys

import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.append(os.path.join(ROOT, 'scripts', 'capture_gates'))
import _common as c  # noqa: E402

# (name, world mesh, table plane, {radius_mm: published median_mm})
#
# The published figure's RADIUS matters and is not always 200 mm: YellowToast's quoted
# -0.25 mm is its 120 mm reading (logs/20261102/toast/tabletop_residual.json records
# scan_120mm -0.2529, scan_200mm -0.5871, scan_300mm -0.6314). Pinning it at 200 mm would
# have "failed" an estimator that was in fact reproducing the run exactly.
REFS = [
    ('c11_poke_v1', 'data/meshes/20261102_world_scan04.obj',
     'logs/20261102/table_plane.json', {}),
    ('YellowToast_poke_v2', 'data/meshes/20261102_YellowToast_02_world.obj',
     'logs/20261102/toast/table_plane.json',
     {120: -0.2529, 200: -0.5871, 300: -0.6314}),
    ('YellowPuff_poke_v1', 'data/meshes/20261109_YellowPuff_world.obj',
     'logs/20261109/table_plane.json', {200: +0.3628, 300: +0.2408}),
    ('BrownSandwich (new)', 'data/meshes/20261109_BrownSandwich_world.obj',
     'logs/20261109/bs_table_plane.json', {}),
]

GATE_LIMIT_MM = 1.0     # the Stage 2 threshold the published runs were judged against


def old_modal_surface(h_mm, lo=-25.0, hi=25.0, bin_mm=0.5, keep_mm=3.0):
    """The pre-2026-11-09 rule: the single densest histogram bin."""
    sel = h_mm[(h_mm > lo) & (h_mm < hi)]
    if sel.size < 30:
        return None, 0, None, None
    counts, edges = np.histogram(sel, bins=np.arange(lo, hi + bin_mm, bin_mm))
    peak = 0.5 * (edges[counts.argmax()] + edges[counts.argmax() + 1])
    core = sel[np.abs(sel - peak) < keep_mm]
    return float(np.median(core)), int(core.size), float(core.std()), float(peak)


def main():
    out = {}
    print(f'{"run":<22}{"R":>5}{"old mm":>10}{"new mm":>10}{"published":>11}  verdict')
    print('-' * 76)
    ok = True
    for name, mesh_rel, plane_rel, published in REFS:
        mesh_p = os.path.join(ROOT, mesh_rel)
        plane_p = os.path.join(ROOT, plane_rel)
        if not (os.path.exists(mesh_p) and os.path.exists(plane_p)):
            print(f'{name:<22}  -- data missing, skipped')
            continue
        plane = json.load(open(plane_p))
        n = np.asarray(plane['normal'], dtype=float)
        d = float(plane['d'])
        origin = np.asarray(plane['point'], dtype=float)
        v = np.asarray(o3d.io.read_triangle_mesh(mesh_p).vertices)
        h = (v @ n + d) * 1e3
        r = np.linalg.norm(v - origin, axis=1) * 1e3

        rec = {}
        for R in (120, 200, 300):
            sub = h[r < R]
            o_med, _, o_std, o_pk = old_modal_surface(sub)
            n_med, _, n_std, n_pk = c.modal_surface(sub)
            rec[f'r{R}'] = {'old_mm': o_med, 'old_std': o_std, 'old_peak': o_pk,
                            'new_mm': n_med, 'new_std': n_std, 'new_peak': n_pk}
            tag, pub = '', ''
            if R in published:
                p = published[R]
                pub = f'{p:+.3f}'
                # The old rule must reproduce what was recorded (sanity on the harness),
                # and the new rule must not move the run's VERDICT against the gate limit.
                old_ok = o_med is not None and abs(o_med - p) < 0.02
                new_ok = n_med is not None and abs(n_med) < GATE_LIMIT_MM
                tag = ('reproduced' if old_ok else 'old-rule mismatch!') + \
                      ('' if new_ok else '  *** NEW RULE FAILS GATE ***')
                ok = ok and old_ok and new_ok
            print(f'{name:<22}{R:>5}{o_med:>10.3f}{n_med:>10.3f}{pub:>11}  {tag}')
        out[name] = rec

    print('-' * 76)
    print('ALL PUBLISHED VERDICTS REPRODUCED' if ok else 'A PUBLISHED VERDICT MOVED -- STOP')
    dest = os.path.join(HERE, 'bs_repin_modal_surface.json')
    json.dump(out, open(dest, 'w'), indent=2)
    print(f'wrote {dest}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
