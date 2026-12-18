"""Measure the rig_center -> contact-face lever arm from a PIVOT recording
(2026-10-11, user's proposal for settling the c10 rig-pose defect).

Protocol: rest the tactile cap lightly on the bare tabletop at ONE spot, then
tilt the tube around that spot -- leaning it in different directions like a
joystick -- while all three cameras watch the tag mount. The tip stays put, so
rig_center sweeps a spherical cap centred on the contact point.

Two estimators, deliberately different in what they assume:

  fit_axis_lever_arm  C_i = p + d * Z_i, using the solved rig ORIENTATION.
                      Linear in (d, p). Gives the lever arm directly.
  fit_sphere          |C_i - c| = r, orientation-free. A constant world-frame
                      bias in rig_center moves c but leaves r alone.

Agreement between them is a real cross-check: they share the rig_center track
but not the orientation.

What makes this test worth running is that it SEPARATES the two candidate
defects, which no amount of poke-session analysis can:

  * lever arm too long  -> fitted d < coded 142.2mm, pivot ON the table (h~0)
  * rig_center biased   -> fitted d ~ 142.2mm,       pivot BELOW the table

because the pivot is known a priori to lie on the tabletop (h = 0).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rig_geometry as rg

# A sweep flatter than this cannot separate the lever arm from the pivot point.
MIN_TILT_RANGE_DEG = 12.0
MAX_CONDITION_NUMBER = 200.0


def fit_axis_lever_arm(centres, axes):
    """Least-squares solve of C_i = p + d * Z_i for the scalar lever arm d and
    the common pivot p.

    Stacked per sample as [Z_i | I_3] @ [d, p]^T = C_i -- 3 rows each, 4
    unknowns. Returns (d, p, info).
    """
    centres = np.asarray(centres, dtype=float)
    axes = np.asarray(axes, dtype=float)
    n = len(centres)
    A = np.zeros((3 * n, 4))
    b = np.zeros(3 * n)
    for i in range(n):
        A[3 * i:3 * i + 3, 0] = axes[i]
        A[3 * i:3 * i + 3, 1:4] = np.eye(3)
        b[3 * i:3 * i + 3] = centres[i]
    sol, _res, _rank, sv = np.linalg.lstsq(A, b, rcond=None)
    d = float(sol[0])
    p = sol[1:4]

    mean_axis = axes.mean(axis=0)
    mean_axis /= np.linalg.norm(mean_axis)
    tilts = np.degrees(np.arccos(np.clip(axes @ mean_axis, -1, 1)))
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf
    tilt_range = float(np.percentile(tilts, 95) - np.percentile(tilts, 5))

    residual = A @ sol - b
    info = {
        'n': n,
        'condition_number': cond,
        'tilt_range_deg': tilt_range,
        'tilt_p95_deg': float(np.percentile(tilts, 95)),
        'residual_rms_m': float(np.sqrt(np.mean(residual ** 2))),
        'well_conditioned': bool(tilt_range >= MIN_TILT_RANGE_DEG
                                 and cond <= MAX_CONDITION_NUMBER),
    }
    return d, p, info


def fit_rim_aware_lever_arm(centres, axes, up, min_tilt_deg=3.0):
    """Like fit_axis_lever_arm, but models the cap touching the table on its
    RIM rather than on the tube axis.

    The sensor cap's contact face is a flat pad reaching 6.5mm (edge midpoint)
    to 10.3mm (corner) from the axis -- `force_sensor_cap.stl`. A tube tilted by
    theta therefore touches the table at the lowest rim point, not at the point
    where the axis pierces the face, so

        C_i = Q + a * w_hat_i + d * Z_i,     w_hat_i = normalize(up - (up.Z_i) Z_i)

    with Q the fixed table contact point and `a` the contact half-width. This is
    still linear, now in (d, a, Q) -- 5 unknowns.

    Ignoring the rim term biases the lever arm LOW and the fitted pivot HIGH
    (w_hat has a +sin(theta) component along `up`, correlated with tilt and
    hence with cos(theta)), which is exactly the +2-3mm pivot height the naive
    fit reports on the real recordings.

    `a` is fitted rather than fixed, so the recovered value is a free check: it
    should land in the CAD's 6.5-10.3mm range. Near-vertical frames carry no rim
    information (w_hat is undefined at theta=0) and are dropped via
    `min_tilt_deg`.
    """
    centres = np.asarray(centres, dtype=float)
    axes = np.asarray(axes, dtype=float)
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)

    w = up[None, :] - (axes @ up)[:, None] * axes
    w_norm = np.linalg.norm(w, axis=1)
    keep = w_norm > np.sin(np.radians(min_tilt_deg))
    centres, axes = centres[keep], axes[keep]
    w_hat = w[keep] / w_norm[keep][:, None]

    n = len(centres)
    A = np.zeros((3 * n, 5))
    b = np.zeros(3 * n)
    for i in range(n):
        A[3 * i:3 * i + 3, 0] = axes[i]
        A[3 * i:3 * i + 3, 1] = w_hat[i]
        A[3 * i:3 * i + 3, 2:5] = np.eye(3)
        b[3 * i:3 * i + 3] = centres[i]
    sol, _res, _rank, sv = np.linalg.lstsq(A, b, rcond=None)
    d, a, Q = float(sol[0]), float(sol[1]), sol[2:5]

    residual = A @ sol - b
    info = {
        'n': n,
        'n_dropped_near_vertical': int((~keep).sum()),
        'condition_number': float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf,
        'residual_rms_m': float(np.sqrt(np.mean(residual ** 2))),
    }
    return d, a, Q, info


def fit_segmented_lever_arm(centres, axes, up, window=80, min_tilt_deg=3.0,
                            plane=None):
    """One shared lever arm `d` and contact half-width `a`, with a SEPARATE
    pivot point per time window.

    The fixed-pivot models assume the tip never moves. On the real p1/p2
    recordings it does -- windowed fits show the pivot wandering 10-15mm, which
    matches the operator's note about minor tip movement -- and a drifting pivot
    trades directly against the lever arm. Giving each window its own Q absorbs
    the drift while every window still constrains the same d, which also fixes
    the conditioning: near-vertical stretches that are hopeless on their own
    (condition number 20-65, see logs/20261011) contribute harmlessly here
    because d is pinned by the well-tilted windows.

        C_i = Q_{w(i)} + a * w_hat_i + d * Z_i

    Linear in (d, a, Q_1..Q_W). Returns (d, a, Qs, info).
    """
    centres = np.asarray(centres, dtype=float)
    axes = np.asarray(axes, dtype=float)
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)

    w_vec = up[None, :] - (axes @ up)[:, None] * axes
    w_norm = np.linalg.norm(w_vec, axis=1)
    keep = w_norm > np.sin(np.radians(min_tilt_deg))
    idx = np.nonzero(keep)[0]
    centres, axes = centres[keep], axes[keep]
    w_hat = w_vec[keep] / w_norm[keep][:, None]

    seg = idx // window
    labels = np.unique(seg)
    seg_index = {s: k for k, s in enumerate(labels)}
    n_seg = len(labels)

    # With `plane` given, each window's pivot is constrained to lie IN that
    # plane (2 DoF instead of 3). The tip was resting on the tabletop, so this
    # is a physical fact, not a regularizer -- and it removes the
    # lever-arm/pivot-height trade-off that a low-tilt sweep cannot break.
    if plane is not None:
        plane_point = np.asarray(plane[0], dtype=float)
        plane_normal = np.asarray(plane[1], dtype=float)
        plane_normal = plane_normal / np.linalg.norm(plane_normal)
        basis = np.linalg.svd(plane_normal.reshape(3, 1))[0][:, 1:]  # 3x2
        per_seg = 2
    else:
        plane_point = np.zeros(3)
        basis = np.eye(3)
        per_seg = 3

    n = len(centres)
    A = np.zeros((3 * n, 2 + per_seg * n_seg))
    b = np.zeros(3 * n)
    for i in range(n):
        r = slice(3 * i, 3 * i + 3)
        A[r, 0] = axes[i]
        A[r, 1] = w_hat[i]
        k = seg_index[seg[i]]
        A[r, 2 + per_seg * k:2 + per_seg * (k + 1)] = basis
        b[r] = centres[i] - plane_point
    sol, _res, _rank, sv = np.linalg.lstsq(A, b, rcond=None)
    d, a = float(sol[0]), float(sol[1])
    Qs = (sol[2:].reshape(-1, per_seg) @ basis.T) + plane_point

    residual = A @ sol - b
    drift = float(np.max(np.linalg.norm(Qs - Qs[0], axis=1)) * 1000.0) if n_seg > 1 else 0.0
    info = {
        'n': n,
        'n_windows': n_seg,
        'condition_number': float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf,
        'residual_rms_m': float(np.sqrt(np.mean(residual ** 2))),
        'pivot_drift_mm': drift,
    }
    return d, a, Qs, info


def fit_sphere(centres):
    """Algebraic sphere fit: |C - c|^2 = r^2 linearised as
    2 C.c + (r^2 - |c|^2) = |C|^2. Returns (r, c, info)."""
    C = np.asarray(centres, dtype=float)
    A = np.hstack([2.0 * C, np.ones((len(C), 1))])
    b = np.sum(C ** 2, axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    r = float(np.sqrt(max(sol[3] + c @ c, 0.0)))
    radial = np.linalg.norm(C - c, axis=1)
    info = {'radius_rms_m': float(np.std(radial))}
    return r, c, info


def interpret(fitted_offset_m, pivot_height_m, coded_offset=rg.DEFAULT_TACTILE_OFFSET_M,
              offset_tol_m=0.008, height_tol_m=0.008):
    """Turn (fitted lever arm, pivot height above the table) into the verdict
    the recording was made to produce."""
    d_err = fitted_offset_m - coded_offset
    offset_ok = abs(d_err) <= offset_tol_m
    height_ok = abs(pivot_height_m) <= height_tol_m

    if offset_ok and height_ok:
        diagnosis = 'consistent'
    elif offset_ok and not height_ok:
        diagnosis = 'rig_center_biased'
    elif not offset_ok and height_ok:
        diagnosis = 'lever_arm_too_long' if d_err < 0 else 'lever_arm_too_short'
    else:
        diagnosis = 'both'
    return {
        'diagnosis': diagnosis,
        'fitted_offset_mm': fitted_offset_m * 1000.0,
        'coded_offset_mm': coded_offset * 1000.0,
        'offset_error_mm': d_err * 1000.0,
        'pivot_height_mm': pivot_height_m * 1000.0,
    }


# ----------------------------------------------------------------- session IO

def load_pivot_poses(session_dir, world_serial='104122064031', pose_field=None):
    """(centres, axes) for every frame of a pivot recording, solved with the
    joint multi-camera/multi-tag solve (never the single-tag live pose)."""
    from offline_refusion import fuse_session_joint
    fused = fuse_session_joint(session_dir, world_serial)
    centres, axes, rms = [], [], []
    for pose in fused:
        if pose is None:
            continue
        R = np.asarray(pose['R'], dtype=float)
        centres.append(np.asarray(pose['t'], dtype=float))
        axes.append(R[:, 2])
        rms.append(pose['info']['final_rms_px'])
    return np.asarray(centres), np.asarray(axes), np.asarray(rms)


def table_up_and_height(package_dir):
    from rig_height_audit import table_height_fn
    height, _verts = table_height_fn(package_dir)
    plane = json.load(open(os.path.join(package_dir, 'scene', 'table_plane.json')))
    n = np.asarray(plane['normal'], dtype=float)
    n /= np.linalg.norm(n)
    up = n if height(n * 0.1)[0] > height(np.zeros(3))[0] else -n
    return up, height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True,
                        help='Pivot recording (rig_fusion_live.py --record).')
    parser.add_argument('--package', required=True,
                        help='Package dir, for scene/table_plane.json.')
    parser.add_argument('--world-serial', default='104122064031')
    parser.add_argument('--min-tags', type=int, default=2)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    centres, axes, rms = load_pivot_poses(args.session, args.world_serial)
    up, height = table_up_and_height(args.package)

    lines = []
    def emit(s=''):
        print(s)
        lines.append(s)

    emit(f"pivot recording: {args.session}")
    emit(f"frames solved: {len(centres)}   joint-solve RMS px: "
         f"median {np.median(rms):.2f}")
    emit()

    d, p, info = fit_axis_lever_arm(centres, axes)
    r, c, sinfo = fit_sphere(centres)

    emit(f"sweep diversity: tilt range {info['tilt_range_deg']:.1f} deg "
         f"(p95 {info['tilt_p95_deg']:.1f}), condition number "
         f"{info['condition_number']:.1f}")
    if not info['well_conditioned']:
        emit("  *** SWEEP TOO FLAT -- the lever arm and the pivot point are not")
        emit("      separable from this data. Re-record with more tilt.")
    emit()

    emit("Estimator A -- axis fit (uses rig orientation):")
    emit(f"  lever arm      {d * 1000:8.2f} mm      (coded "
         f"{rg.DEFAULT_TACTILE_OFFSET_M * 1000:.1f} mm)")
    emit(f"  pivot height   {height(p)[0]:8.2f} mm above the table")
    emit(f"  residual RMS   {info['residual_rms_m'] * 1000:8.2f} mm")
    emit()
    emit("Estimator B -- sphere fit (orientation-free):")
    emit(f"  radius         {r * 1000:8.2f} mm")
    emit(f"  centre height  {height(c)[0]:8.2f} mm above the table")
    emit(f"  radial scatter {sinfo['radius_rms_m'] * 1000:8.2f} mm")
    emit()
    emit(f"A vs B lever arm disagreement: {abs(d - r) * 1000:.2f} mm")
    emit()

    verdict = interpret(d, height(p)[0] / 1000.0)
    emit(f"VERDICT: {verdict['diagnosis']}")
    emit(f"  fitted lever arm {verdict['fitted_offset_mm']:.1f} mm vs coded "
         f"{verdict['coded_offset_mm']:.1f} mm  "
         f"(error {verdict['offset_error_mm']:+.1f} mm)")
    emit(f"  pivot sits {verdict['pivot_height_mm']:+.1f} mm above the table "
         f"(it must be ~0 -- the tip was resting on it)")
    emit()
    emit("  lever_arm_too_long -> set rig_geometry.DEFAULT_TACTILE_OFFSET_M to the fitted value")
    emit("  rig_center_biased  -> the lever arm is fine; the bias is upstream in rig_center")

    if args.output:
        with open(args.output, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"\nwrote {args.output}")


if __name__ == '__main__':
    main()
