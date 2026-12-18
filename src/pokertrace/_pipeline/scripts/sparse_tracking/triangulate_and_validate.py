"""Step 7: multi-view triangulation + reprojection QC.

For each `(point, frame)` visible in >=2 cameras (per Step 6's CoTracker3
`visibility`, `tracking/tracks_all_candidates.h5`), triangulate the 3D
position via a Huber-weighted iteratively-reweighted linear DLT across
whichever cameras are visible that frame, then record each of those
cameras' own reprojection error against the triangulated point.

Reuses Step 5's camera-pose/intrinsics resolution
(`project_candidates.resolve_camera_poses`/`load_optimal_intrinsics`/
`project_point`) rather than re-deriving it -- same world frame
(`serials[0]`) that `sample_points.h5`/`tracks_all_candidates.h5` already
live in.

Per plan constraint #1, camera `145522066514`'s known ~160px joint-BA
reprojection RMSE means its reprojection-error column here is *expected* to
run systematically higher -- that's camera-model error, not tracker error.
It is down-weighted (Step 5's `camera_reliability`, folded in as an IRLS
prior alongside the Huber weight) rather than excluded, and
`triangulation_valid` deliberately does NOT threshold on reprojection error
at all (only on camera count + the solved point landing in front of every
camera used) -- so the two failure modes (bad triangulation vs. a
known-bad camera reprojecting poorly) stay distinguishable downstream,
per the plan.
"""
import argparse
import os
import sys

import h5py
import numpy as np

sys.path.append(os.path.dirname(__file__))
import project_candidates as pc

DEFAULT_HUBER_DELTA_PX = 5.0
DEFAULT_MIN_CAMERAS = 2
DEFAULT_IRLS_ITERS = 5


def build_projection_matrix(K, R_world_cam, t_world_cam):
    """3x4 camera projection matrix `K [R_cam_world | t_cam_world]` -- same
    world->camera convention `project_candidates.project_point` uses."""
    R_cam_world = R_world_cam.T
    t_cam_world = -R_cam_world @ t_world_cam
    return K @ np.hstack([R_cam_world, t_cam_world.reshape(3, 1)])


def project_with_matrix(P, xyz_world):
    """`(u, v, depth)` of a world point through projection matrix `P`
    (3,4). `depth` is the camera-frame Z used for the homogeneous divide
    -- `depth <= 0` means the point is behind this camera. `u`/`v` are
    still returned (not NaN) in that case so callers needing the raw
    algebraic reprojection (e.g. a behind-camera guard check) can use
    them; visibility-affecting callers should check `depth` themselves."""
    homog = P @ np.append(np.asarray(xyz_world, dtype=np.float64), 1.0)
    depth = homog[2]
    if depth == 0:
        return np.nan, np.nan, depth
    return homog[0] / depth, homog[1] / depth, depth


def triangulate_linear(P_list, uv_list, weights):
    """Weighted linear multi-view DLT: stacks each camera's 2 homogeneous
    constraint rows (scaled by `sqrt(weight)`, standard weighted-DLT
    practice) and takes the smallest-singular-vector null-space solution."""
    rows = []
    for P, (u, v), w in zip(P_list, uv_list, weights):
        sw = np.sqrt(max(float(w), 0.0))
        rows.append(sw * (u * P[2] - P[0]))
        rows.append(sw * (v * P[2] - P[1]))
    A = np.stack(rows, axis=0)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X[:3] / X[3]


def huber_weights(residuals, delta):
    """Huber IRLS weight: 1.0 within `delta` px, `delta/residual` beyond it
    -- down-weights a large residual's influence on the next solve without
    ever zeroing it out entirely."""
    residuals = np.asarray(residuals, dtype=np.float64)
    weights = np.ones_like(residuals)
    over = residuals > delta
    weights[over] = delta / residuals[over]
    return weights


def triangulate_robust(P_list, uv_list, prior_weights, huber_delta=DEFAULT_HUBER_DELTA_PX,
                        n_iters=DEFAULT_IRLS_ITERS):
    """IRLS triangulation: start from `prior_weights` (Step 5's per-camera
    reliability), then refine over `n_iters` rounds by Huber-weighting each
    camera's own reprojection residual against the current estimate.
    Returns `(xyz (3,), final_weights (len(P_list),))`."""
    prior_weights = np.asarray(prior_weights, dtype=np.float64)
    weights = prior_weights.copy()
    xyz = triangulate_linear(P_list, uv_list, weights)
    for _ in range(n_iters):
        residuals = np.array([
            np.hypot(project_with_matrix(P, xyz)[0] - uv[0],
                     project_with_matrix(P, xyz)[1] - uv[1])
            for P, uv in zip(P_list, uv_list)])
        weights = prior_weights * huber_weights(residuals, huber_delta)
        xyz = triangulate_linear(P_list, uv_list, weights)
    return xyz, weights


def is_in_front_of_all(P_list, xyz):
    return all(project_with_matrix(P, xyz)[2] > 0 for P in P_list)


def triangulate_frame_point(P_by_index, uv_row, visible_indices, prior_weight_by_index,
                             huber_delta=DEFAULT_HUBER_DELTA_PX, n_iters=DEFAULT_IRLS_ITERS):
    """One `(point, frame)`'s robust triangulation across exactly its
    visible cameras (`visible_indices`, indices into `P_by_index`/
    `prior_weight_by_index`/`uv_row`). Returns
    `(xyz (3,) or None, {camera_index: reprojection_error_px})` -- `xyz` is
    `None` (not triangulated) if fewer than 2 cameras are visible, the
    solve is non-finite, or the solved point lands behind any camera used
    (degenerate configuration)."""
    if len(visible_indices) < 2:
        return None, {}
    P_list = [P_by_index[i] for i in visible_indices]
    uv_list = [uv_row[i] for i in visible_indices]
    prior_weights = [prior_weight_by_index[i] for i in visible_indices]
    xyz, _ = triangulate_robust(P_list, uv_list, prior_weights, huber_delta, n_iters)
    if not np.all(np.isfinite(xyz)) or not is_in_front_of_all(P_list, xyz):
        return None, {}
    errors = {}
    for i in visible_indices:
        u, v, _ = project_with_matrix(P_by_index[i], xyz)
        errors[i] = float(np.hypot(u - uv_row[i][0], v - uv_row[i][1]))
    return xyz, errors


def mask_excluded_cameras(visibility, camera_serials, exclude):
    """`visibility` (P,T,C) with every excluded camera's column forced False,
    so `run_triangulation` never uses it -- returns a copy plus the list of
    column indices that were zeroed.

    Excluding a camera is a stronger action than Step 5's
    `camera_reliability` down-weighting and is reserved for a camera whose
    2D tracks don't correspond to the object at all. `145522066514` is such
    a case, confirmed visually 2026-09-02
    (`logs/20260902/step6_seedframe_check_20260902.png`): its `initial_uv`
    query pixels land entirely on empty tabletop, ~100px off the plush,
    because of its known calibration error (constraint #1). Crucially those
    tracks are *not* noisy-but-informative -- they are a faithful track of a
    **static** table region, and because `initial_uv` was itself produced by
    projecting `xyz_rest_world` through this same (wrong) camera model, the
    ray through that wrong pixel still passes through the correct rest-pose
    3D point. So the camera reprojects sub-pixel and looks perfectly
    consistent while contributing a rigid "this point never moves"
    constraint that damps the real deformation. Down-weighting alone cannot
    fix that -- the observation is confidently wrong, not merely imprecise.
    """
    exclude = set(exclude)
    excluded_indices = [i for i, s in enumerate(camera_serials) if s in exclude]
    out = visibility.copy()
    for i in excluded_indices:
        out[:, :, i] = False
    return out, excluded_indices


def run_triangulation(uv, visibility, P_by_index, prior_weight_by_index,
                       huber_delta=DEFAULT_HUBER_DELTA_PX, n_iters=DEFAULT_IRLS_ITERS,
                       min_cameras=DEFAULT_MIN_CAMERAS):
    """Runs `triangulate_frame_point` over every `(point, frame)` in
    `uv`/`visibility` (P,T,C,2)/(P,T,C). Returns
    `(xyz_triangulated (P,T,3), triangulation_valid (P,T) bool,
    reprojection_error (P,T,C))`, NaN/False-filled wherever untriangulated."""
    n_points, n_frames, n_cams, _ = uv.shape
    xyz_out = np.full((n_points, n_frames, 3), np.nan)
    valid_out = np.zeros((n_points, n_frames), dtype=bool)
    err_out = np.full((n_points, n_frames, n_cams), np.nan)
    for j in range(n_points):
        for t in range(n_frames):
            visible_indices = np.where(visibility[j, t])[0]
            if len(visible_indices) < min_cameras:
                continue
            xyz, errors = triangulate_frame_point(
                P_by_index, uv[j, t], visible_indices, prior_weight_by_index,
                huber_delta, n_iters)
            if xyz is None:
                continue
            xyz_out[j, t] = xyz
            valid_out[j, t] = True
            for i, e in errors.items():
                err_out[j, t, i] = e
    return xyz_out, valid_out, err_out


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 7: multi-view triangulation + reprojection QC for Step 6's "
                    "per-camera CoTracker3 tracks.")
    parser.add_argument('--session', default=os.path.join(
        'scripts', 'rig_tracking', 'data',
        'c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed'))
    parser.add_argument('--tracks', default=os.path.join('tracking', 'tracks_all_candidates.h5'))
    parser.add_argument('--sample-points', default=os.path.join('tracking', 'sample_points.h5'),
                         help="Source of Step 5's camera_reliability IRLS prior weights.")
    parser.add_argument('--huber-delta', type=float, default=DEFAULT_HUBER_DELTA_PX)
    parser.add_argument('--irls-iters', type=int, default=DEFAULT_IRLS_ITERS)
    parser.add_argument('--min-cameras', type=int, default=DEFAULT_MIN_CAMERAS)
    parser.add_argument('--exclude-cameras', nargs='*', default=[],
                         help="Camera serial(s) whose 2D tracks must not contribute to "
                              "triangulation at all (stronger than Step 5's "
                              "camera_reliability down-weighting). See "
                              "mask_excluded_cameras() for why 145522066514 needs this and "
                              "why down-weighting is not enough for it.")
    parser.add_argument('--output', default=None,
                         help="Write to a different .h5 instead of appending in place to "
                              "--tracks (diagnostic use, e.g. comparing an exclude-camera "
                              "run against the in-place result).")
    return parser.parse_args()


def main():
    args = parse_args()

    with h5py.File(args.tracks, 'r') as f:
        uv = f['uv'][:]
        visibility = f['visibility'][:]
        camera_serials = [s.decode() for s in f['camera_serials'][:]]
        track_attrs = dict(f.attrs)

    if args.exclude_cameras:
        visibility, excluded = mask_excluded_cameras(
            visibility, camera_serials, args.exclude_cameras)
        print(f"Excluding {args.exclude_cameras} from triangulation "
              f"(camera columns {excluded}) -- their reprojection_error columns "
              f"stay NaN rather than being reported against a point they didn't inform")

    prior_weight_by_index = {i: 1.0 for i in range(len(camera_serials))}
    if os.path.exists(args.sample_points):
        with h5py.File(args.sample_points, 'r') as f:
            if 'camera_reliability' in f:
                sp_serials = [s.decode() for s in f['camera_serials'][:]]
                reliability_by_serial = dict(zip(sp_serials, f['camera_reliability'][:]))
                prior_weight_by_index = {i: float(reliability_by_serial[s])
                                          for i, s in enumerate(camera_serials)}

    camera_poses, serials, camera_meta = pc.resolve_camera_poses(args.session)
    K_by_serial = {s: pc.load_optimal_intrinsics(s) for s in serials}
    P_by_index = {}
    for i, serial in enumerate(camera_serials):
        R_world_cam, t_world_cam = camera_poses[serial]
        P_by_index[i] = build_projection_matrix(K_by_serial[serial], R_world_cam, t_world_cam)

    print(f"Triangulating {uv.shape[0]} points x {uv.shape[1]} frames "
          f"(huber_delta={args.huber_delta}px, min_cameras={args.min_cameras})...")
    xyz, valid, errors = run_triangulation(
        uv, visibility, P_by_index, prior_weight_by_index,
        huber_delta=args.huber_delta, n_iters=args.irls_iters, min_cameras=args.min_cameras)

    n_valid = int(valid.sum())
    n_total = valid.size
    print(f"  {n_valid}/{n_total} (point,frame) pairs triangulated ({100 * n_valid / n_total:.1f}%)")
    for i, serial in enumerate(camera_serials):
        col = errors[:, :, i]
        col = col[np.isfinite(col)]
        if len(col):
            print(f"  {serial}: reprojection error mean={col.mean():.2f}px "
                  f"median={np.median(col):.2f}px n={len(col)}")

    out_path = args.output or args.tracks
    if args.output:
        # standalone copy: carry over Step 6's arrays/attrs so the output is
        # self-contained (a downstream step shouldn't have to know it came
        # from a diagnostic --output run to find `uv`/`start_frame`).
        with h5py.File(args.tracks, 'r') as src, h5py.File(out_path, 'w') as dst:
            for name in src:
                src.copy(name, dst)
            dst.attrs.update(track_attrs)
    with h5py.File(out_path, 'a') as f:
        for name in ('xyz_triangulated', 'triangulation_valid', 'reprojection_error'):
            if name in f:
                del f[name]
        f.create_dataset('xyz_triangulated', data=xyz)
        f.create_dataset('triangulation_valid', data=valid)
        f.create_dataset('reprojection_error', data=errors)
        f.attrs['huber_delta_px'] = args.huber_delta
        f.attrs['irls_iters'] = args.irls_iters
        f.attrs['min_cameras'] = args.min_cameras
        f.attrs['excluded_cameras'] = np.array(args.exclude_cameras, dtype='S')
    print(f"Wrote xyz_triangulated/triangulation_valid/reprojection_error to {out_path}")


if __name__ == '__main__':
    main()
