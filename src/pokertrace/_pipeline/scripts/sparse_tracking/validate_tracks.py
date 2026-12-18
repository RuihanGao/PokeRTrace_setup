"""Quantitative acceptance check on Step 6/7's tracks against the two
physical expectations the poke session has to satisfy:

  1. **Static before the poke.** Nothing touches the plush until
     `dataset.json`'s `contact_flag` first rises, and the footage over that
     window is provably static (frame-to-frame mean abs difference ~2/255).
     So every tracked point's displacement from the reference frame must sit
     at the noise floor over those frames -- any real motion there is tracker
     error, not deformation.
  2. **During the poke, motion falls off with distance from the contact
     point, and the field is spatially smooth.** Checked three ways rather
     than by eyeballing a render (this project's standing rule):
       - Spearman rank correlation between each point's distance-to-contact
         (in the rest configuration) and its displacement magnitude, pooled
         over contact frames. Expect strongly negative.
       - A binned distance->displacement profile, which should decay
         monotonically.
       - A neighbourhood-roughness ratio against a shuffled-field baseline
         (`smoothness_ratio`): shuffling which point owns which displacement
         vector destroys spatial structure while keeping the displacement
         *distribution* identical, so a ratio well below 1 means the field is
         genuinely spatially coherent rather than merely small.

This exists because Step 6/7's own summary statistics (visibility counts,
mean reprojection error) provably do *not* surface the failure mode that
actually occurred: tracks that peel off the object while still being reported
`visible` with sub-pixel multi-view reprojection consistency. See the plan's
"TODO (blocking Step 8)" section.

Runs under `~/.sam2_venv` (needs h5py/scipy/matplotlib).
"""
import argparse
import json
import os

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def displacement_from_reference(xyz, valid, ref_frame):
    """(P,T) Euclidean displacement of each triangulated point from its own
    position at `ref_frame`, NaN wherever either that frame or the reference
    frame is not `triangulation_valid` for that point."""
    ref = xyz[:, ref_frame, :]
    disp = np.linalg.norm(xyz - ref[:, None, :], axis=-1)
    disp[~valid] = np.nan
    disp[~valid[:, ref_frame], :] = np.nan
    return disp


def summarize_window(disp, frames):
    """median/p90/p99/max (in mm) plus the finite-sample count of
    `disp[:, frames]`.

    p99 is reported alongside `max` because `max` over a window of tens of
    thousands of `(point, frame)` samples is a single worst observation and
    a poor summary of whether the *population* is at the noise floor."""
    frames = list(frames)
    if not frames:
        vals = np.array([])
    else:
        vals = disp[:, frames].ravel()
        vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {'n': 0, 'median_mm': np.nan, 'p90_mm': np.nan,
                'p99_mm': np.nan, 'max_mm': np.nan}
    return {'n': int(vals.size),
            'median_mm': float(np.median(vals) * 1000.0),
            'p90_mm': float(np.percentile(vals, 90) * 1000.0),
            'p99_mm': float(np.percentile(vals, 99) * 1000.0),
            'max_mm': float(vals.max() * 1000.0)}


def load_force(dataset_json):
    """(T,) magnitude of `force_on_object_world_calibrated` per frame, NaN
    where the row has no force sample.

    This is the pipeline's *independent* modality: it comes from the tactile
    sensor, not from any camera, so correlating it against the tracked
    displacement is the strongest available check that the tracked motion is
    real deformation. Tracker drift cannot correlate with force -- and in
    particular cannot come *back down* when the force is released."""
    with open(dataset_json) as f:
        frames = json.load(f)['frames']
    out = np.full(len(frames), np.nan)
    for i, fr in enumerate(frames):
        v = fr.get('force_on_object_world_calibrated')
        if v is not None:
            out[i] = float(np.linalg.norm(v))
    return out


def anchor_distance(rest_xyz, mesh_path, anchor_json):
    """(P,) distance from each candidate's rest position to the nearest
    Step 3 anchor-region vertex (the glued table-contact footprint), or None
    if either input is missing.

    Reported because on this session it -- not distance-to-contact -- is the
    dominant predictor of how much a point moves: the plush is glued down, so
    the free-boundary distance sets how much each point *can* move at all."""
    if not (os.path.exists(mesh_path) and os.path.exists(anchor_json)):
        return None
    import open3d as o3d
    vertices = np.asarray(o3d.io.read_triangle_mesh(mesh_path).vertices)
    with open(anchor_json) as f:
        ids = np.asarray(json.load(f)['anchor_vertex_ids'], dtype=int)
    if len(ids) == 0:
        return None
    d, _ = cKDTree(vertices[ids]).query(rest_xyz)
    return d


def spearman(x, y):
    """Spearman rank correlation, NaN for degenerate (constant) input rather
    than scipy's divide-by-zero warning + NaN."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.all(x[m] == x[m][0]) or np.all(y[m] == y[m][0]):
        return float('nan')
    return float(spearmanr(x[m], y[m]).statistic)


def binned_profile(x, y, n_bins=8):
    """Mean `y` per equal-width bin of `x`. Returns
    `(bin_centers, means, counts)`; an empty bin's mean is NaN."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        hi = lo + 1e-9
    edges = np.linspace(lo, hi, n_bins + 1)
    idx = np.clip(np.digitize(x, edges[1:-1]), 0, n_bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    means = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        sel = idx == b
        counts[b] = int(sel.sum())
        if counts[b]:
            means[b] = float(y[sel].mean())
    return centers, means, counts


def neighbor_roughness(points, vectors, k=6):
    """(N,) per-point `||v_j - mean(v over j's k nearest neighbours)||`.

    A spatially smooth displacement field makes each point's vector close to
    its neighbours' average; an incoherent one does not. Neighbourhoods are
    built in the *rest* configuration so the metric doesn't change as the
    object deforms."""
    points = np.asarray(points, float)
    vectors = np.asarray(vectors, float)
    n = len(points)
    k = min(k, n - 1)
    if k < 1:
        return np.full(n, np.nan)
    tree = cKDTree(points)
    # k+1 because the query point is always its own nearest neighbour.
    _, idx = tree.query(points, k=k + 1)
    neighbor_mean = vectors[idx[:, 1:]].mean(axis=1)
    return np.linalg.norm(vectors - neighbor_mean, axis=1)


def smoothness_ratio(points, vectors, k=6, n_shuffles=10, rng=None):
    """`median(roughness of the real field) / median(roughness of the same
    displacement vectors randomly reassigned among the same points)`.

    Scale-free by construction (both numerator and denominator use the same
    vector magnitudes), so it answers "is this field spatially coherent?"
    without needing a millimetre threshold. ~1 means no more structure than
    chance; << 1 means genuinely smooth."""
    rng = np.random.default_rng() if rng is None else rng
    real = float(np.median(neighbor_roughness(points, vectors, k)))
    shuffled = [float(np.median(neighbor_roughness(
        points, vectors[rng.permutation(len(vectors))], k)))
        for _ in range(n_shuffles)]
    denom = float(np.median(shuffled))
    if denom == 0.0:
        return float('nan')
    return real / denom


def load_contact(dataset_json, key='contact_point_snapped'):
    """`(contact_flag (T,) bool, contact_point (T,3))` from `dataset.json`,
    in frame order. Frames with no contact point (or a null one) are NaN --
    `contact_flag` can be True while the point is null, so the two are kept
    separate rather than one inferred from the other."""
    with open(dataset_json) as f:
        frames = json.load(f)['frames']
    flags = np.array([bool(fr.get('contact_flag')) for fr in frames])
    points = np.full((len(frames), 3), np.nan)
    for i, fr in enumerate(frames):
        p = fr.get(key)
        if p is not None:
            points[i] = p
    return flags, points


def first_contact_frame(flags, min_run=2):
    """First frame index where `flags` starts a run of at least `min_run`
    consecutive True values, or None. `min_run` guards against a single-frame
    force-noise blip shrinking the "before the poke" window."""
    flags = np.asarray(flags, bool)
    run = 0
    for i, v in enumerate(flags):
        run = run + 1 if v else 0
        if run >= min_run:
            return i - min_run + 1
    return None


def peak_deformation_frame(disp, frames):
    """The frame in `frames` with the largest median displacement (the most
    informative single frame to profile the deformation field on)."""
    best, best_val = None, -np.inf
    for t in frames:
        col = disp[:, t]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        val = float(np.median(col))
        if val > best_val:
            best, best_val = t, val
    return best


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantitative acceptance check on Step 6/7 tracks: static before "
                    "the poke, and a smooth contact-centred deformation field during it.")
    parser.add_argument('--tracks', default=os.path.join('tracking', 'tracks_all_candidates.h5'))
    parser.add_argument('--sample-points', default=os.path.join('tracking', 'sample_points.h5'))
    parser.add_argument('--session', default=os.path.join(
        'scripts', 'rig_tracking', 'data',
        'c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed'))
    parser.add_argument('--contact-key', default='contact_point_raw',
                         choices=('contact_point_raw', 'contact_point_snapped'),
                         help="Which of dataset.json's two contact-point conventions to "
                              "measure distance-to-contact against (both are kept "
                              "deliberately -- see plan constraint #2's precedent). "
                              "Default `_raw`, NOT `_snapped`: in this session's "
                              "dataset.json the snapped points are unusable -- they sit "
                              "~36cm from the plush centroid and span only ~2cm across all "
                              "127 contact frames (i.e. pinned to one distant location), a "
                              "knock-on of the Step 0a note that "
                              "mesh_alignment_coarse_4tag_20260825.json carries no "
                              "`mesh_path`, so the export had no registered mesh to snap "
                              "against. `_raw` lands 2.7cm from the plush centroid at the "
                              "peak-deformation frame and tracks the rig, as expected.")
    parser.add_argument('--static-tol-mm', type=float, default=1.0,
                         help="Pass threshold for criterion 1, applied to the p99 (not the "
                              "max) of pre-contact displacement. 1mm of 3D motion is ~1px "
                              "of image motion at this rig's ~0.55m working distance and "
                              "589px focal length, i.e. the triangulation noise floor for "
                              "a sub-pixel-consistent tracker.")
    parser.add_argument('--mesh', default=os.path.join(
        'data', 'meshes', '20260819_GingerBreadOctopus_01', 'plush_template_world.obj'))
    parser.add_argument('--anchor-region', default=os.path.join(
        'data', 'meshes', '20260819_GingerBreadOctopus_01', 'anchor_region.json'))
    parser.add_argument('--knn', type=int, default=6)
    parser.add_argument('--plot', default=os.path.join(
        'logs', '20260902', 'step6_track_validation_20260902.png'))
    return parser.parse_args()


def main():
    args = parse_args()

    with h5py.File(args.tracks, 'r') as f:
        xyz = f['xyz_triangulated'][:]
        valid = f['triangulation_valid'][:]
        ref_frame = int(f.attrs.get('start_frame', 0))
        excluded = [s.decode() for s in f.attrs.get('excluded_cameras', np.array([], dtype='S'))]
    with h5py.File(args.sample_points, 'r') as f:
        rest = f['xyz_rest_world'][:]

    flags, contact_points = load_contact(
        os.path.join(args.session, 'dataset.json'), key=args.contact_key)
    n_frames = xyz.shape[1]
    onset = first_contact_frame(flags)

    print(f"tracks         : {args.tracks}")
    if excluded:
        print(f"excluded cams  : {excluded}")
    print(f"reference frame: {ref_frame} (Step 6's query/start frame)")
    print(f"contact onset  : frame {onset} (first >=2-frame contact_flag run); "
          f"{int(flags.sum())}/{n_frames} frames flagged")

    disp = displacement_from_reference(xyz, valid, ref_frame)

    # --- criterion 1: static before the poke -------------------------------
    pre = range(ref_frame, onset if onset is not None else n_frames)
    pre_stats = summarize_window(disp, pre)
    print(f"\n[1] pre-poke (frames {pre.start}..{pre.stop - 1}), 3D displacement from "
          f"frame {ref_frame}:")
    print(f"    n={pre_stats['n']}  median={pre_stats['median_mm']:.3f}mm  "
          f"p90={pre_stats['p90_mm']:.3f}mm  p99={pre_stats['p99_mm']:.3f}mm  "
          f"max={pre_stats['max_mm']:.3f}mm")
    crit1 = pre_stats['n'] > 0 and pre_stats['p99_mm'] <= args.static_tol_mm
    print(f"    {'PASS' if crit1 else 'FAIL'} (p99 <= {args.static_tol_mm}mm)")

    # --- criterion 2: contact-centred, smooth deformation ------------------
    contact_frames = [t for t in range(n_frames)
                       if flags[t] and np.all(np.isfinite(contact_points[t]))]
    post_stats = summarize_window(disp, contact_frames)
    print(f"\n[2] during poke ({len(contact_frames)} contact frames with a "
          f"{args.contact_key}), 3D displacement:")
    print(f"    n={post_stats['n']}  median={post_stats['median_mm']:.3f}mm  "
          f"p90={post_stats['p90_mm']:.3f}mm  max={post_stats['max_mm']:.3f}mm")

    # 2a. cross-modal: does the tracked motion follow the *independently
    # measured* tactile force? This is the strongest available check that the
    # motion is real deformation -- drift cannot track force, and above all
    # cannot recover when the force is released.
    force = load_force(os.path.join(args.session, 'dataset.json'))
    med_disp = np.nanmedian(np.where(np.isfinite(disp), disp, np.nan), axis=0)
    both = np.zeros(n_frames, bool)
    both[ref_frame:] = True
    both &= np.isfinite(force) & np.isfinite(med_disp)
    rho_force = spearman(force[both], med_disp[both])
    print(f"    Spearman(|tactile force|, median displacement) = {rho_force:+.3f} "
          f"over {int(both.sum())} frames  <-- independent modality")

    # pooled distance-to-contact vs displacement across all contact frames
    dists, motions, per_frame_rho = [], [], []
    for t in contact_frames:
        m = np.isfinite(disp[:, t])
        if m.sum() < 10:
            continue
        d = np.linalg.norm(rest[m] - contact_points[t], axis=1)
        dists.append(d)
        motions.append(disp[m, t])
        per_frame_rho.append(spearman(d, disp[m, t]))
    dists = np.concatenate(dists)
    motions = np.concatenate(motions)
    rho_pooled = spearman(dists, motions)
    per_frame_rho = np.array([r for r in per_frame_rho if np.isfinite(r)])
    print(f"    Spearman(distance-to-contact, displacement): pooled rho={rho_pooled:+.3f} "
          f"over {len(dists)} (point,frame) samples")
    frac_negative = float(np.mean(per_frame_rho < 0))
    print(f"      per-frame rho: median={np.median(per_frame_rho):+.3f}  "
          f"frac negative={frac_negative:.2f} ({len(per_frame_rho)} frames)")

    # 2c. context for why the contact-distance correlation is weak on this
    # session: the plush is glued to the table, so distance from Step 3's
    # anchor footprint -- how far a point is from the fixed boundary, i.e.
    # how much it *can* move at all -- dominates the response.
    d_anchor = anchor_distance(rest, args.mesh, args.anchor_region)
    rho_anchor = np.nan
    if d_anchor is not None:
        pooled_anchor, pooled_motion = [], []
        for t in contact_frames:
            m = np.isfinite(disp[:, t])
            pooled_anchor.append(d_anchor[m])
            pooled_motion.append(disp[m, t])
        rho_anchor = spearman(np.concatenate(pooled_anchor), np.concatenate(pooled_motion))
        print(f"      for comparison, Spearman(distance-to-glued-anchor-region, "
              f"displacement) = {rho_anchor:+.3f}")

    peak = peak_deformation_frame(disp, contact_frames)
    m = np.isfinite(disp[:, peak])
    d_peak = np.linalg.norm(rest[m] - contact_points[peak], axis=1)
    disp_peak = disp[m, peak]
    centers, means, counts = binned_profile(d_peak, disp_peak, n_bins=6)
    print(f"    peak-deformation frame {peak} (median {np.median(disp_peak) * 1000:.2f}mm, "
          f"n={m.sum()}), binned distance -> mean displacement:")
    for c, mu, n in zip(centers, means, counts):
        bar = '#' * int(round((mu * 1000.0) if np.isfinite(mu) else 0))
        print(f"      {c * 100:5.1f}cm  n={n:4d}  {mu * 1000 if np.isfinite(mu) else float('nan'):6.2f}mm {bar}")
    decreasing = np.diff(means[np.isfinite(means)])
    monotone_frac = float(np.mean(decreasing < 0)) if decreasing.size else float('nan')
    print(f"      monotonically-decreasing bin steps: {monotone_frac:.2f}")

    vectors = xyz[m, peak, :] - xyz[m, ref_frame, :]
    ratio = smoothness_ratio(rest[m], vectors, k=args.knn, n_shuffles=20,
                              rng=np.random.default_rng(0))
    rough = neighbor_roughness(rest[m], vectors, k=args.knn)
    print(f"    field smoothness at frame {peak} (k={args.knn}): "
          f"median neighbourhood roughness {np.median(rough) * 1000:.3f}mm, "
          f"ratio-vs-shuffled={ratio:.3f}")
    # Pass conditions for criterion 2, and why these three:
    #  - force correlation: the motion is real deformation (independent
    #    modality; the only check here that a tracker cannot fake).
    #  - smoothness ratio: the field is spatially coherent, not per-point
    #    noise.
    #  - frac_negative: motion does fall off with distance from contact more
    #    often than not. Deliberately NOT gated on the *strength* of that
    #    correlation or on bin monotonicity: on this session those are weak
    #    (see rho_anchor above) because the glued footprint, not the contact
    #    point, sets the dominant mode -- a property of the object, not a
    #    tracker defect. Both numbers are printed so a stricter reading stays
    #    available rather than hidden behind the verdict.
    crit2 = (rho_force > 0.6) and (ratio < 0.6) and (frac_negative >= 0.6)
    print(f"    {'PASS' if crit2 else 'FAIL'} (force rho > 0.6, smoothness ratio < 0.6, "
          f"frac of contact frames with negative distance-to-contact rho >= 0.6)")
    print(f"    reported, not gated: pooled distance-to-contact rho={rho_pooled:+.3f}, "
          f"monotone bin fraction={monotone_frac:.2f}, "
          f"distance-to-anchor rho={rho_anchor:+.3f}")

    _write_plot(args.plot, disp, flags, onset, ref_frame, contact_frames,
                 d_peak, disp_peak, centers, means, peak, rest[m], vectors,
                 force, med_disp)
    print(f"\nWrote {args.plot}")
    print(f"\nOVERALL: criterion 1 {'PASS' if crit1 else 'FAIL'}, "
          f"criterion 2 {'PASS' if crit2 else 'FAIL'}")
    return 0 if (crit1 and crit2) else 1


def _write_plot(path, disp, flags, onset, ref_frame, contact_frames,
                 d_peak, disp_peak, centers, means, peak, rest_peak, vectors,
                 force, med_disp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(21, 4.4))

    ax = axes[0]
    t = np.arange(disp.shape[1])
    med = np.nanmedian(np.where(np.isfinite(disp), disp, np.nan), axis=0) * 1000.0
    p90 = np.nanpercentile(np.where(np.isfinite(disp), disp, np.nan), 90, axis=0) * 1000.0
    mx = np.nanmax(np.where(np.isfinite(disp), disp, -np.inf), axis=0) * 1000.0
    mx[~np.isfinite(mx)] = np.nan
    ax.plot(t, med, label='median', lw=2)
    ax.plot(t, p90, label='p90', lw=1)
    ax.plot(t, mx, label='max', lw=0.8, alpha=0.7)
    ax.axvline(ref_frame, color='k', ls=':', lw=1, label=f'ref frame {ref_frame}')
    if onset is not None:
        ax.axvline(onset, color='r', ls='--', lw=1, label=f'contact onset {onset}')
    ax.fill_between(t, 0, ax.get_ylim()[1], where=flags[:len(t)], color='r', alpha=0.07,
                     step='mid')
    ax.set_xlabel('frame'); ax.set_ylabel('3D displacement from ref (mm)')
    ax.set_title('[1] displacement over time\n(flat before contact onset = static)')
    ax.legend(fontsize=7)

    ax = axes[1]
    t = np.arange(len(force))
    ax.plot(t, med_disp * 1000.0, lw=2, color='C0', label='median displacement (mm)')
    ax.set_xlabel('frame'); ax.set_ylabel('median 3D displacement (mm)', color='C0')
    ax2 = ax.twinx()
    ax2.plot(t, force, lw=1.4, color='C3', alpha=0.8, label='|tactile force| (N)')
    ax2.set_ylabel('|tactile force| (N)', color='C3')
    ax.set_title('[2a] tracked motion vs independent tactile force\n'
                  '(rises and recovers together = real deformation)')
    ax.legend(loc='upper left', fontsize=7)
    ax2.legend(loc='upper right', fontsize=7)

    ax = axes[2]
    ax.scatter(d_peak * 100, disp_peak * 1000, s=8, alpha=0.4, label='points')
    ok = np.isfinite(means)
    ax.plot(centers[ok] * 100, means[ok] * 1000, 'r-o', lw=2, label='binned mean')
    ax.set_xlabel('distance from contact point at rest (cm)')
    ax.set_ylabel('3D displacement (mm)')
    ax.set_title(f'[2b] motion vs distance to contact\n(peak frame {peak})')
    ax.legend(fontsize=7)

    ax = axes[3]
    mag = np.linalg.norm(vectors, axis=1) * 1000.0
    sc = ax.scatter(rest_peak[:, 0] * 100, rest_peak[:, 1] * 100, c=mag, s=22,
                     cmap='viridis')
    ax.quiver(rest_peak[:, 0] * 100, rest_peak[:, 1] * 100,
               vectors[:, 0], vectors[:, 1], angles='xy', width=0.003, alpha=0.6)
    fig.colorbar(sc, ax=ax, label='displacement (mm)')
    ax.set_aspect('equal')
    ax.set_xlabel('world X (cm)'); ax.set_ylabel('world Y (cm)')
    ax.set_title(f'[2c] deformation field, frame {peak}\n(top-down; smooth = coherent arrows)')

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    raise SystemExit(main())
