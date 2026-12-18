"""Step 8: per-point motion score.

    motion_score[j] = max_t || X_j^t - X_j^0 ||

over the frames where Step 7's `triangulation_valid` holds, with a
**calibrated image-space fallback** for the candidates that never get a
2-camera triangulation (per the source spec's "otherwise use calibrated
image-space displacement"). On this session that fallback is not a formality:
with the recommended 2-camera input (`tracking/tracks_excl1455.h5`) only
211/400 candidates triangulate at all, 142 more have a single usable camera
track, and 47 have nothing.

`X_j^0` is the track file's `start_frame` attr (frame **12** on this
session, not frame 0 -- frames before it are deliberately NaN, see the
plan's black-seed-frame fix), read from the file rather than assumed.

**What the fallback is and is not.** For a point with one usable camera, the
pixel displacement `||uv^t - uv^0||` is converted to metres with that
camera's own calibration as `pixels * Z_rest / f`, where `Z_rest` is the
candidate's rest-pose depth in that camera and `f` its `optimal_intrinsics`
mean focal length. That makes the number *dimensionally comparable* to the
triangulated scores, but it is a **lower bound**, for two reasons that no
single-view method can avoid: it sees only the component of motion
perpendicular to the viewing ray (a point moving straight along the ray
scores 0), and it holds the depth fixed at the rest value. Both arrays are
written with a `motion_score_source` label per point so Step 9 can weight or
threshold them separately rather than silently mixing two different
measurements.

**Excluded cameras are honoured in the fallback too.** `145522066514`'s
tracks are a faithful track of a *static* table region (its `initial_uv`
lands ~100px off the plush -- plan constraint #1), so including it in the
fallback median damps real motion exactly as it damps triangulation. The
input file's own `excluded_cameras` attr drives this; `--exclude-cameras`
can add more.

Also computed here, because the plan's physics note makes it the variable
worth reporting against: each candidate's distance to Step 3's glued anchor
footprint. On this session that -- not distance-to-contact -- is the
dominant predictor of how much a point moves, so it is stored alongside the
score for Step 9 and its rank correlation with the score is printed as a
sanity check on the whole chain.

Runs under `~/.sam2_venv` (needs h5py/scipy/open3d>=0.19, via
`project_candidates`/`validate_tracks`).
"""
import argparse
import os
import sys
import warnings

import h5py
import numpy as np

sys.path.append(os.path.dirname(__file__))
import project_candidates as pc
import validate_tracks as vt

# Reported (not gated): the pre-poke triangulation noise floor measured by
# validate_tracks.py on this session -- median 0.185mm / p99 0.703mm. A
# motion score at or below this is indistinguishable from noise.
DEFAULT_NOISE_FLOOR_MM = 0.7


def three_d_displacement(xyz, valid, ref_frame):
    """(P,T) Euclidean displacement from each point's own `ref_frame`
    position, NaN wherever that frame or the reference frame is not
    `triangulation_valid`.

    Thin alias for `validate_tracks.displacement_from_reference` -- the same
    definition the acceptance check already validated against, reused rather
    than reimplemented."""
    return vt.displacement_from_reference(xyz, valid, ref_frame)


def mean_focal_length(K):
    """`0.5 * (fx + fy)` -- the isotropic focal length used to turn pixels
    into metres. These cameras' fx/fy differ by <1%, so a single scale is
    enough and avoids implying the fallback is more precise than it is."""
    return 0.5 * (float(K[0, 0]) + float(K[1, 1]))


def rest_depths(xyz_rest, camera_poses):
    """(P,C) camera-frame Z of each rest-pose point, NaN where the point is
    behind that camera. `camera_poses` is a list of
    `(R_world_cam, t_world_cam)` in column order -- same convention as
    `project_candidates.project_point`."""
    xyz_rest = np.asarray(xyz_rest, dtype=np.float64)
    out = np.full((len(xyz_rest), len(camera_poses)), np.nan)
    for c, (R_world_cam, t_world_cam) in enumerate(camera_poses):
        R_cam_world = np.asarray(R_world_cam).T
        t_cam_world = -R_cam_world @ np.asarray(t_world_cam)
        depth = (xyz_rest @ R_cam_world[2] + t_cam_world[2])
        out[:, c] = np.where(depth > 0, depth, np.nan)
    return out


def metres_per_pixel(depths, focal_lengths):
    """(P,C) metres of world motion per pixel of image motion at the rest
    depth: `Z / f` (the small-displacement linearisation of the perspective
    projection, valid perpendicular to the viewing ray)."""
    return np.asarray(depths, dtype=np.float64) / np.asarray(focal_lengths, dtype=np.float64)[None, :]


def kept_camera_indices(camera_serials, excluded):
    """Column indices of `camera_serials` that are not in `excluded`."""
    excluded = set(excluded)
    return [i for i, s in enumerate(camera_serials) if s not in excluded]


def image_space_displacement(uv, visibility, ref_frame, mpp):
    """(P,T) calibrated image-space displacement fallback.

    Per camera: `||uv[j,t,c] - uv[j,ref,c]|| * mpp[j,c]`, kept only where
    that camera reports the point visible at *both* `t` and `ref_frame` and
    has a finite scale. Cameras are then combined by **median**, not max, so
    one drifting view cannot set a point's score by itself; with a single
    usable camera the median is just that camera's estimate."""
    uv = np.asarray(uv, dtype=np.float64)
    visibility = np.asarray(visibility, dtype=bool)
    mpp = np.asarray(mpp, dtype=np.float64)

    pixels = np.linalg.norm(uv - uv[:, ref_frame, :, :][:, None, :, :], axis=-1)
    metric = pixels * mpp[:, None, :]
    usable = (visibility & visibility[:, ref_frame, :][:, None, :]
              & np.isfinite(metric) & np.isfinite(mpp)[:, None, :])
    metric = np.where(usable, metric, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN rows -> NaN
        return np.nanmedian(metric, axis=2)


def window_max(displacement, frames):
    """(P,) max of `displacement` over `frames` only, NaN where that window
    holds no finite sample for a point."""
    frames = list(frames)
    if not frames:
        return np.full(displacement.shape[0], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmax(displacement[:, frames], axis=1)


def summarize_point_motion(disp_3d, disp_img):
    """Per-point summary of whichever displacement series is available.

    3D is preferred wherever it exists at all; the image-space series is
    used only for points with no valid triangulation, and `motion_score_source`
    records which -- the two are not the same measurement (see the module
    docstring) and Step 9 should not average over them blindly.

    Returns a dict of `(P,)` arrays (`motion_score`, `motion_score_p95`,
    `motion_score_source`, `motion_peak_frame`, `n_valid_frames`) plus the
    `(P,T)` `displacement` series actually used.

    `motion_score_p95` is the spec's `max_t` computed at the 95th percentile
    instead. It is reported alongside, not instead of, the max: a single
    frame where a track briefly peels off the object reads as large real
    motion under a max, which is the exact failure mode this pipeline already
    hit once."""
    disp_3d = np.asarray(disp_3d, dtype=np.float64)
    disp_img = np.asarray(disp_img, dtype=np.float64)
    has_3d = np.isfinite(disp_3d).any(axis=1)
    chosen = np.where(has_3d[:, None], disp_3d, disp_img)
    finite = np.isfinite(chosen)
    has_any = finite.any(axis=1)

    source = np.where(has_3d, '3d', np.where(has_any, 'image', 'none'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        score = np.nanmax(chosen, axis=1)
        p95 = np.nanpercentile(chosen, 95, axis=1)
    peak = np.full(len(chosen), -1, dtype=np.int64)
    for j in np.where(has_any)[0]:
        peak[j] = int(np.nanargmax(chosen[j]))
    return {'motion_score': score,
            'motion_score_p95': p95,
            'motion_score_source': source,
            'motion_peak_frame': peak,
            'n_valid_frames': finite.sum(axis=1).astype(np.int64),
            'displacement': chosen}


def fallback_agreement(disp_3d, disp_img):
    """How well the image-space fallback reproduces the 3D score, measured on
    the points where *both* series exist.

    This is the calibration Step 9 needs before it puts `3d`- and
    `image`-sourced scores on one axis: the fallback is a lower bound by
    construction (see the module docstring), so the question is not whether
    it is biased low but *how much*, and whether it still ranks points
    correctly. Returns `{n, median_ratio, p10_ratio, p90_ratio,
    spearman_rank}` of `image_score / 3d_score`.

    Points whose 3D score is exactly 0 are skipped -- an infinite ratio says
    nothing about the fallback's scale."""
    s3 = summarize_point_motion(disp_3d, np.full_like(np.asarray(disp_3d, float), np.nan))
    si = summarize_point_motion(np.full_like(np.asarray(disp_img, float), np.nan), disp_img)
    a, b = s3['motion_score'], si['motion_score']
    both = np.isfinite(a) & np.isfinite(b) & (a > 0)
    if not both.any():
        return {'n': 0, 'median_ratio': np.nan, 'p10_ratio': np.nan,
                'p90_ratio': np.nan, 'spearman_rank': np.nan}
    ratio = b[both] / a[both]
    return {'n': int(both.sum()),
            'median_ratio': float(np.median(ratio)),
            'p10_ratio': float(np.percentile(ratio, 10)),
            'p90_ratio': float(np.percentile(ratio, 90)),
            'spearman_rank': vt.spearman(a[both], b[both])}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 8: per-point motion score (max 3D displacement from the "
                    "reference frame, calibrated image-space fallback where "
                    "triangulation is unavailable).")
    parser.add_argument('--tracks', default=os.path.join('tracking', 'tracks_excl1455.h5'),
                        help="Default is the 2-camera file, per the plan's Step 8 "
                             "carry-over: the 3-camera file's motion is damped ~34%% at "
                             "the poke peak by 145522066514's static-table tracks.")
    parser.add_argument('--sample-points', default=os.path.join('tracking', 'sample_points.h5'))
    parser.add_argument('--session', default=os.path.join(
        'scripts', 'rig_tracking', 'data',
        'c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed'))
    parser.add_argument('--mesh', default=os.path.join(
        'data', 'meshes', '20260819_GingerBreadOctopus_01', 'plush_template_world.obj'))
    parser.add_argument('--anchor-region', default=os.path.join(
        'data', 'meshes', '20260819_GingerBreadOctopus_01', 'anchor_region.json'))
    parser.add_argument('--exclude-cameras', nargs='*', default=[],
                        help="Extra camera serial(s) to keep out of the image-space "
                             "fallback, on top of whatever --tracks already records in "
                             "its `excluded_cameras` attr.")
    parser.add_argument('--noise-floor-mm', type=float, default=DEFAULT_NOISE_FLOOR_MM,
                        help="Reported, not gated: validate_tracks.py's measured pre-poke "
                             "p99 displacement on this session. Scores at or below it are "
                             "indistinguishable from triangulation noise.")
    parser.add_argument('--output', default=os.path.join('tracking', 'motion_scores.h5'))
    parser.add_argument('--plot', default=os.path.join(
        'logs', '20260903', 'step8_motion_scores_20260903.png'))
    return parser.parse_args()


def main():
    args = parse_args()

    with h5py.File(args.tracks, 'r') as f:
        xyz = f['xyz_triangulated'][:]
        valid = f['triangulation_valid'][:]
        uv = f['uv'][:]
        visibility = f['visibility'][:]
        point_id = f['point_id'][:]
        camera_serials = [s.decode() for s in f['camera_serials'][:]]
        ref_frame = int(f.attrs.get('start_frame', 0))
        excluded = [s.decode() for s in
                    f.attrs.get('excluded_cameras', np.array([], dtype='S'))]
    with h5py.File(args.sample_points, 'r') as f:
        rest = f['xyz_rest_world'][:]

    excluded = sorted(set(excluded) | set(args.exclude_cameras))
    keep = kept_camera_indices(camera_serials, excluded)
    n_frames = xyz.shape[1]

    print(f"tracks         : {args.tracks}")
    print(f"reference frame: {ref_frame} (from the file's start_frame attr)")
    print(f"cameras        : {camera_serials}")
    print(f"excluded       : {excluded or 'none'} -> fallback uses columns {keep}")

    # --- 3D score, where Step 7 triangulated ------------------------------
    disp_3d = three_d_displacement(xyz, valid, ref_frame)

    # --- calibrated image-space fallback, for the rest --------------------
    camera_poses_by_serial, _, _ = pc.resolve_camera_poses(args.session)
    K_by_serial = {s: pc.load_optimal_intrinsics(s) for s in camera_serials}
    poses = [camera_poses_by_serial[camera_serials[i]] for i in keep]
    focals = [mean_focal_length(K_by_serial[camera_serials[i]]) for i in keep]
    depths = rest_depths(rest, poses)
    mpp = metres_per_pixel(depths, focals)
    for n, i in enumerate(keep):
        col = mpp[:, n][np.isfinite(mpp[:, n])]
        print(f"  {camera_serials[i]}: f={focals[n]:.1f}px, rest depth "
              f"{np.nanmin(depths[:, n]):.3f}-{np.nanmax(depths[:, n]):.3f}m "
              f"-> {1000 * col.min():.3f}-{1000 * col.max():.3f} mm/px")
    disp_img = image_space_displacement(
        uv[:, :, keep], visibility[:, :, keep], ref_frame, mpp)

    out = summarize_point_motion(disp_3d, disp_img)
    source = out['motion_score_source']
    score = out['motion_score']

    for label in ('3d', 'image', 'none'):
        sel = source == label
        if not sel.any():
            print(f"\n{label:>5}: 0 points")
            continue
        vals = score[sel]
        vals = vals[np.isfinite(vals)]
        print(f"\n{label:>5}: {int(sel.sum())}/{len(score)} points"
              + (f"  motion_score median={1000 * np.median(vals):.2f}mm "
                 f"p90={1000 * np.percentile(vals, 90):.2f}mm "
                 f"max={1000 * vals.max():.2f}mm" if len(vals) else ""))
    agree = fallback_agreement(disp_3d, disp_img)
    if agree['n']:
        print(f"\nfallback calibration, on the {agree['n']} points where both series "
              f"exist: image/3d score ratio median={agree['median_ratio']:.2f} "
              f"(p10={agree['p10_ratio']:.2f}, p90={agree['p90_ratio']:.2f}), "
              f"Spearman rank={agree['spearman_rank']:+.3f}")
        print("  i.e. the fallback under-reports magnitude (it is blind to motion along "
              "the viewing ray) but ranks points well -- Step 9 should not put the two "
              "sources on one absolute-magnitude threshold.")

    scored = np.isfinite(score)
    above = scored & (score > args.noise_floor_mm / 1000.0)
    print(f"\nscored: {int(scored.sum())}/{len(score)}; "
          f"above the {args.noise_floor_mm}mm noise floor: {int(above.sum())} "
          f"({100 * above.sum() / max(int(scored.sum()), 1):.0f}% of scored)")
    print(f"median frames contributing per scored point: "
          f"{np.median(out['n_valid_frames'][scored]):.0f}/{n_frames}")

    # --- when does each point peak, and how much moved before contact? ----
    flags, _ = vt.load_contact(os.path.join(args.session, 'dataset.json'),
                               key='contact_point_raw')
    onset = vt.first_contact_frame(flags)
    pre_contact = window_max(out['displacement'], range(ref_frame, onset or n_frames))
    print(f"\ncontact onset frame {onset}; per-point max displacement BEFORE it "
          f"(this is each point's own noise/drift level, for Step 9's track-reliability "
          f"term): median={1000 * np.nanmedian(pre_contact):.3f}mm "
          f"p99={1000 * np.nanpercentile(pre_contact, 99):.3f}mm")
    peaks = out['motion_peak_frame']
    early = scored & (peaks >= 0) & (peaks < (onset if onset is not None else 0))
    print(f"points whose peak displacement lands BEFORE contact onset: "
          f"{int(early.sum())}/{int(scored.sum())} (suspect tracks -- nothing had "
          f"touched the object yet)")

    # --- distance to the glued anchor footprint ---------------------------
    d_anchor = vt.anchor_distance(rest, args.mesh, args.anchor_region)
    rho_anchor = np.nan
    if d_anchor is not None:
        rho_anchor = vt.spearman(d_anchor[scored], score[scored])
        print(f"\ndistance to Step 3 anchor footprint: "
              f"{100 * d_anchor.min():.2f}-{100 * d_anchor.max():.2f}cm; "
              f"Spearman(distance-to-anchor, motion_score) = {rho_anchor:+.3f}")
        print("  (positive is expected -- the plush is glued down, so distance from "
              "the fixed boundary sets how much a point can move at all)")

    # --- write -------------------------------------------------------------
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with h5py.File(args.output, 'w') as f:
        f.create_dataset('point_id', data=point_id)
        f.create_dataset('xyz_rest_world', data=rest)
        f.create_dataset('motion_score', data=score)
        f.create_dataset('motion_score_p95', data=out['motion_score_p95'])
        f.create_dataset('motion_score_source',
                         data=np.array([s.encode() for s in source]))
        f.create_dataset('motion_peak_frame', data=peaks)
        f.create_dataset('n_valid_frames', data=out['n_valid_frames'])
        f.create_dataset('pre_contact_motion', data=pre_contact)
        f.create_dataset('displacement', data=out['displacement'])
        if d_anchor is not None:
            f.create_dataset('anchor_distance', data=d_anchor)
        f.attrs['tracks'] = args.tracks
        f.attrs['sample_points'] = args.sample_points
        f.attrs['session'] = args.session
        f.attrs['reference_frame'] = ref_frame
        f.attrs['contact_onset_frame'] = -1 if onset is None else onset
        f.attrs['excluded_cameras'] = np.array(excluded, dtype='S')
        f.attrs['fallback_cameras'] = np.array(
            [camera_serials[i] for i in keep], dtype='S')
        f.attrs['noise_floor_mm'] = args.noise_floor_mm
        f.attrs['spearman_anchor_distance_vs_score'] = rho_anchor
        f.attrs['fallback_is_lower_bound'] = True
        for k, v in agree.items():
            f.attrs[f'fallback_{k}'] = v
    print(f"\nWrote {args.output}")

    _write_plot(args.plot, score, source, out['motion_score_p95'], pre_contact,
                d_anchor, rest, args.noise_floor_mm, rho_anchor, args.tracks)
    print(f"Wrote {args.plot}")
    return 0


def _write_plot(path, score, source, p95, pre_contact, d_anchor, rest,
                noise_floor_mm, rho_anchor, tracks_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    mm = score * 1000.0
    scored = np.isfinite(mm)
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.4))

    ax = axes[0]
    bins = np.linspace(0, np.nanmax(mm[scored]) if scored.any() else 1.0, 30)
    for label, color in (('3d', 'C0'), ('image', 'C1')):
        sel = scored & (source == label)
        if sel.any():
            ax.hist(mm[sel], bins=bins, alpha=0.65, color=color,
                    label=f'{label} (n={int(sel.sum())})')
    ax.axvline(noise_floor_mm, color='k', ls=':', lw=1,
               label=f'noise floor {noise_floor_mm}mm')
    ax.set_xlabel('motion_score (mm)'); ax.set_ylabel('points')
    ax.set_title(f'[a] motion score by source\n{int((source == "none").sum())} points '
                 f'unscored (no usable camera)')
    ax.legend(fontsize=7)

    ax = axes[1]
    sc = ax.scatter(rest[scored, 0] * 100, rest[scored, 1] * 100, c=mm[scored],
                    s=26, cmap='viridis')
    unscored = ~scored
    if unscored.any():
        ax.scatter(rest[unscored, 0] * 100, rest[unscored, 1] * 100, s=18,
                   facecolors='none', edgecolors='r', linewidths=0.8,
                   label=f'unscored ({int(unscored.sum())})')
        ax.legend(fontsize=7)
    fig.colorbar(sc, ax=ax, label='motion_score (mm)')
    ax.set_aspect('equal')
    ax.set_xlabel('world X (cm)'); ax.set_ylabel('world Y (cm)')
    ax.set_title('[b] where the motion is (top-down, rest pose)')

    ax = axes[2]
    if d_anchor is not None:
        for label, color in (('3d', 'C0'), ('image', 'C1')):
            sel = scored & (source == label)
            if sel.any():
                ax.scatter(d_anchor[sel] * 100, mm[sel], s=14, alpha=0.55,
                           color=color, label=label)
        ax.set_xlabel('distance to glued anchor footprint (cm)')
        ax.set_ylabel('motion_score (mm)')
        ax.set_title(f'[c] score vs distance-to-anchor\nSpearman = {rho_anchor:+.3f} '
                     f'(the dominant predictor on this session)')
        ax.legend(fontsize=7)
    else:
        ax.axis('off')

    ax = axes[3]
    for label, color in (('3d', 'C0'), ('image', 'C1')):
        sel = scored & (source == label) & np.isfinite(pre_contact)
        if sel.any():
            ax.scatter(pre_contact[sel] * 1000, mm[sel], s=14, alpha=0.55,
                       color=color, label=label)
    lim = max(np.nanmax(mm[scored]) if scored.any() else 1.0, 1.0)
    ax.plot([0, lim], [0, lim], 'k:', lw=1, label='y = x (all motion is pre-contact)')
    ax.set_xlabel('max displacement BEFORE contact onset (mm)')
    ax.set_ylabel('motion_score (mm)')
    ax.set_title('[d] signal vs each point\'s own noise\n(points near y=x moved before '
                 'anything touched them)')
    ax.legend(fontsize=7)

    fig.suptitle(f'Step 8 motion scores -- {tracks_path}', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    sys.exit(main())
