"""Make a set of independently-fitted pairwise extrinsics mutually consistent.

`compute_extrinsics.py` fits each camera pair on its own, from whichever rig samples that
pair happened to share. Nothing couples the three fits, so they need not compose: measured
on the real UIUC rig 2026-10-05, going `031 -> 169 -> 6514` lands **13.6 mm / 2.08 deg**
away from the directly-fitted `031 -> 6514`.

That inconsistency is not cosmetic. `rig_fusion.build_world_transforms` reaches each camera
from the reference along *one* path through the graph, so the loop error lands entirely on
whichever cameras sit on the longer path -- and anything that asks all three cameras to
agree on one world-frame quantity (the joint board-grid solve, triangulation, mesh
registration) inherits it. On the Phase 7 session the three cameras each fit the board to
better than 1 px *individually*, yet the shared-pose joint solve sat at 5.6 px; that gap is
this loop error.

The fix is standard pose-graph averaging: instead of three independent pairwise poses, solve
for one world pose per camera (reference pinned to identity) that best explains **all** the
pairwise measurements at once, then re-emit the pairwise poses from those. The result
composes exactly by construction, because every pair is now derived from a common set of
per-camera poses.

This does not invent accuracy -- it redistributes a measured inconsistency rather than
hiding it, and the residuals it reports are how far each original pairwise fit had to move.
Whether it actually helps must be checked against evidence the extrinsics were not fitted to
(`validate_extrinsics_depth.py`), not assumed.

Usage:
    python3 scripts/rig_tracking/pose_graph_extrinsics.py \
        --input scripts/rig_tracking/data/fitted_extrinsics_uiuc_20261005.json \
        --output scripts/rig_tracking/data/fitted_extrinsics_uiuc_20261005_loopfix.json
"""
import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg
from extrinsics_fit import rotation_angle_deg


def parse_pairwise(data):
    """{'a->b': {'R','t'}} -> {(a, b): (R, t)}, with R/t as arrays."""
    out = {}
    for key, val in data.items():
        a, _, b = key.partition('->')
        out[(a, b)] = (np.asarray(val['R'], float), np.asarray(val['t'], float))
    return out


def camera_order(pairwise, reference=None):
    serials = sorted({s for pair in pairwise for s in pair})
    if reference is None:
        reference = serials[0]
    if reference not in serials:
        raise ValueError(f'reference {reference} not among {serials}')
    return [reference] + [s for s in serials if s != reference]


def loop_closure_error(pairwise, triple):
    """(translation mm, rotation deg) of composing a->b->c against the direct a->c."""
    a, b, c = triple
    R_ab, t_ab = pairwise[(a, b)]
    R_bc, t_bc = pairwise[(b, c)]
    R_ac, t_ac = pairwise[(a, c)]
    R_comp, t_comp = rg.compose_poses(R_ab, t_ab, R_bc, t_bc)
    return (float(np.linalg.norm(t_comp - t_ac) * 1000.0),
            float(rotation_angle_deg(R_ac.T @ R_comp)))


def _unpack(params, serials):
    """Per-camera world poses X_s (maps points in camera s into the reference frame).
    The reference camera is pinned to identity and carries no parameters."""
    poses = {serials[0]: (np.eye(3), np.zeros(3))}
    for i, serial in enumerate(serials[1:]):
        rvec = params[6 * i:6 * i + 3]
        t = params[6 * i + 3:6 * i + 6]
        R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
        poses[serial] = (R, np.asarray(t, float))
    return poses


def _residuals(params, serials, pairwise, rotation_weight):
    poses = _unpack(params, serials)
    res = []
    for (a, b), (R_meas, t_meas) in pairwise.items():
        R_a, t_a = poses[a]
        R_b, t_b = poses[b]
        # T_a_b = X_a^-1 . X_b   (X maps camera-frame points into the reference frame)
        R_a_inv, t_a_inv = rg.invert_pose(R_a, t_a)
        R_pred, t_pred = rg.compose_poses(R_a_inv, t_a_inv, R_b, t_b)
        R_err = R_meas.T @ R_pred
        rvec, _ = cv2.Rodrigues(R_err)
        res.extend((rvec.ravel() * rotation_weight).tolist())
        res.extend((t_pred - t_meas).tolist())
    return np.asarray(res)


def solve_consistent_poses(pairwise, reference=None, rotation_weight=1.0):
    """One world pose per camera that best explains every pairwise measurement.

    `rotation_weight` scales the rotation residual (radians) against the translation
    residual (metres). The default of 1.0 means a 1 mrad rotation error trades against a
    1 mm translation error, which is roughly how they couple at this rig's ~0.5 m baselines
    -- a 1 mrad error over 0.5 m is 0.5 mm.
    """
    serials = camera_order(pairwise, reference)
    x0 = []
    for serial in serials[1:]:
        if (serials[0], serial) in pairwise:
            R, t = pairwise[(serials[0], serial)]
        elif (serial, serials[0]) in pairwise:
            R, t = rg.invert_pose(*pairwise[(serial, serials[0])])
        else:  # not directly connected to the reference; start from identity
            R, t = np.eye(3), np.zeros(3)
        rvec, _ = cv2.Rodrigues(R)
        x0.extend(rvec.ravel().tolist())
        x0.extend(np.asarray(t, float).tolist())

    sol = least_squares(_residuals, np.asarray(x0, float), method='lm',
                        args=(serials, pairwise, rotation_weight))
    return _unpack(sol.x, serials), serials, sol


def pairwise_from_poses(poses, serials):
    """Re-emit every pair from the solved per-camera poses. Composes exactly.

    Pairs are keyed in sorted serial order, not in `serials` order, so the emitted file is
    identical no matter which camera was chosen as the optimisation reference -- the
    reference is an internal gauge choice and should not leak into the output schema.
    """
    out = {}
    for a, b in itertools.combinations(sorted(serials), 2):
        R_a, t_a = poses[a]
        R_b, t_b = poses[b]
        R_a_inv, t_a_inv = rg.invert_pose(R_a, t_a)
        out[(a, b)] = rg.compose_poses(R_a_inv, t_a_inv, R_b, t_b)
    return out


def adjustment_report(original, adjusted):
    """How far each original pairwise fit had to move -- the cost of consistency, stated
    rather than hidden."""
    rows = {}
    for pair, (R_new, t_new) in adjusted.items():
        if pair not in original:
            continue
        R_old, t_old = original[pair]
        rows[pair] = (float(np.linalg.norm(t_new - t_old) * 1000.0),
                      float(rotation_angle_deg(R_old.T @ R_new)))
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description='Make independently-fitted pairwise extrinsics mutually consistent.')
    parser.add_argument('--input', required=True, type=str)
    parser.add_argument('--output', required=True, type=str)
    parser.add_argument('--reference', default=None, type=str)
    parser.add_argument('--rotation-weight', default=1.0, type=float)
    return parser.parse_args()


def main():
    args = parse_args()
    data = json.load(open(args.input))
    pairwise = parse_pairwise(data)
    serials = camera_order(pairwise, args.reference)

    triples = [t for t in itertools.combinations(serials, 3)
               if all((a, b) in pairwise for a, b in itertools.combinations(t, 2))]
    print('Loop closure BEFORE:')
    for triple in triples:
        mm, deg = loop_closure_error(pairwise, triple)
        print(f'  {" -> ".join(s[-6:] for s in triple)}: {mm:.1f} mm, {deg:.2f} deg')

    poses, serials, sol = solve_consistent_poses(pairwise, args.reference,
                                                 args.rotation_weight)
    adjusted = pairwise_from_poses(poses, serials)

    print(f'\noptimizer: success={sol.success}, cost={sol.cost:.6e}')
    print('\nEach pairwise fit moved by:')
    for pair, (mm, deg) in sorted(adjustment_report(pairwise, adjusted).items()):
        print(f'  {pair[0][-6:]}->{pair[1][-6:]}: {mm:.1f} mm, {deg:.2f} deg')

    print('\nLoop closure AFTER:')
    for triple in triples:
        mm, deg = loop_closure_error(adjusted, triple)
        print(f'  {" -> ".join(s[-6:] for s in triple)}: {mm:.3f} mm, {deg:.4f} deg')

    payload = {f'{a}->{b}': {'R': R.tolist(), 't': t.tolist()}
               for (a, b), (R, t) in adjusted.items()}
    with open(args.output, 'w') as fh:
        json.dump(payload, fh, indent=2)
    print(f'\nSaved {args.output}')
    print('Verify with validate_extrinsics_depth.py before promoting -- consistency is '
          'necessary, not sufficient.')


if __name__ == '__main__':
    main()
