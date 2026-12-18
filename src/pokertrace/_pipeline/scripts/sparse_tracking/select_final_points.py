"""Step 9: select the final ~100 points from Step 5's candidate set.

    S_j = alpha*S_motion + beta*S_track + gamma*S_multiview + delta*S_coverage

per the source spec, whose first instruction is "do not simply keep the 100
highest-motion points". The first three terms are static per-point scores; the
fourth is not -- coverage is a property of the *set*, so it is evaluated
greedily against whatever has already been chosen rather than precomputed.

**Every per-point term is ranked within `motion_score_source`, not globally.**
Step 8 measured the image-space fallback at median 0.57x the triangulated
score, and separately its pre-contact noise floor comes out at 0.220mm vs
0.442mm for the 3D points -- a ratio of 0.50. The fallback under-reports
signal and noise by the same factor, because both are the same projection
being truncated. So an absolute millimetre threshold applied across both
sources would cull single-camera points for being quiet when they are only
being measured with a shorter ruler. Ranking within source removes the bias
exactly (a monotone rescale of one group cannot move ranks) and keeps the
comparison the fallback *is* good at -- Step 8 measured its rank agreement
with the 3D score at Spearman +0.844.

**`n_valid_frames` is a gate, not a graded reward.** The obvious second
reliability term is "prefer points tracked in more frames", and it is wrong on
this session: measured, `n_valid_frames` correlates with `motion_score` at
**-0.55** within the 3D-sourced points (-0.29 within the image-sourced ones)
and with distance-to-anchor at -0.45. The points that lose frames are the
ones near the poke, occluded by the rig as it comes in -- that is the
capture's geometry, not a track defect, and rewarding frame count would
systematically deselect the deformation region the collaborator wants sampled
densely. It is enforced as a floor (`--min-valid-frames`) and otherwise
ignored.

**Track reliability comes from `pre_contact_motion`** -- each point's own
measured displacement before anything touched the object (Step 8), which is a
direct per-point noise floor. Within source it is near-independent of the
motion score (Spearman -0.12 for 3D, -0.03 for image), so it adds information
instead of re-weighting the motion term. Reprojection error is deliberately
*not* used: `145522066514` reprojects at 0.53px precisely because its
`initial_uv` was projected through its own wrong camera model, so the error is
self-cancelling (plan Step 9's second bullet).

**`145522066514` is excluded, not down-weighted**, following the 2026-09-02
revision: its tracks are a confidently-wrong *static* constraint, so any
nonzero weight damps real motion. It contributes 0 to `S_multiview`.

Runs under `~/.sam2_venv` (needs h5py/scipy, via `validate_tracks`).
"""
import argparse
import os
import sys

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

sys.path.append(os.path.dirname(__file__))
import validate_tracks as vt

DEFAULT_N_SELECT = 100
# Weights on the four terms of the source spec's S_j. All four terms live in
# [0,1]; only the *ratios* between these weights matter, since an argmax is
# invariant to a global rescale, so they are not normalised to sum to 1.
DEFAULT_ALPHA = 0.40      # motion
DEFAULT_BETA = 0.20       # track reliability
DEFAULT_GAMMA = 0.15      # multi-view support
# delta was measured, not guessed -- `--sweep-delta` reproduces the table.
# The two requirements pull against each other: "global sparse coverage over
# the entire visible plush" wants delta high, "denser sampling near the
# poking region" wants it low. Measured on this session at n=100, worst
# unsampled gap vs the selection's median motion as a multiple of the
# eligible pool's:
#     delta   0    0.25   0.5   0.75   1.0   coverage-only
#     gapMax  63.8  40.3  27.6  18.7  16.7    14.8 mm
#     motion  2.70x 2.35x 2.18x 1.56x 1.37x   0.97x
# 0.75 is the knee: it gets within 1.3x of the achievable coverage floor
# while still sampling the deformation region 1.6x denser than uniform.
# Below it the sampling leaves 3-6cm holes; above it coverage barely improves
# and the density gradient the collaborator asked for washes out.
DEFAULT_DELTA = 0.75      # spatial coverage
# Saturation distance for the coverage term. The 400 candidates sit ~8.5mm
# apart (median NN); 100 of them spread over the same surface implies ~17mm,
# so 20mm is the scale at which "far enough from everything already chosen"
# stops earning more credit. Measured better than 30mm at every delta -- the
# smaller radius puts a steeper gradient exactly across the 8-16mm range
# where these candidates actually need separating.
DEFAULT_COVERAGE_RADIUS_M = 0.02
DEFAULT_MIN_VALID_FRAMES = 50
DEFAULT_SWEEP_DELTAS = (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5)


def rank_within_source(values, source, higher_is_better=True):
    """(P,) rank of each point *within its own `motion_score_source` group*,
    mapped to (0,1) as `(rank - 0.5) / n`.

    Ranking within source is what makes `3d`- and `image`-sourced points
    comparable at all (see the module docstring): the fallback's ~0.57x
    under-reporting is a monotone rescale of one group, which ranks are
    invariant to. Points with a non-finite value, or in the `none` group, come
    back NaN. A group of one gets 0.5 -- neutral, since a lone point carries
    no ranking information."""
    values = np.asarray(values, dtype=np.float64)
    source = np.asarray(source)
    out = np.full(len(values), np.nan)
    for group in np.unique(source):
        if group == 'none':
            continue
        sel = (source == group) & np.isfinite(values)
        n = int(sel.sum())
        if n == 0:
            continue
        v = values[sel] if higher_is_better else -values[sel]
        out[sel] = (rankdata(v) - 0.5) / n
    return out


def eligible_points(source, n_valid_frames, motion_score, min_valid_frames,
                    noise_floor_m, fallback_ratio):
    """(P,) bool: which candidates may be selected at all.

    Three gates, all hard: the point has a motion score at all, it was tracked
    for at least `min_valid_frames` frames, and its score clears the
    triangulation noise floor. The floor is **scaled by `fallback_ratio` for
    `image`-sourced points** -- Step 8 measured the fallback at ~0.57x the 3D
    score, so holding both sources to one absolute millimetre threshold would
    cull real single-camera motion for being measured with a shorter ruler."""
    source = np.asarray(source)
    motion_score = np.asarray(motion_score, dtype=np.float64)
    floor = np.where(source == 'image', noise_floor_m * fallback_ratio, noise_floor_m)
    return (np.isfinite(motion_score)
            & (source != 'none')
            & (np.asarray(n_valid_frames) >= min_valid_frames)
            & (motion_score > floor))


def multiview_support(visibility, camera_serials, reliability_by_serial, excluded):
    """(P,) reliability-weighted fraction of frames the point is tracked in,
    averaged over the non-excluded cameras.

    `sum_c w_c * frac_visible_c / sum_c w_c`, with the sum taken over kept
    cameras only. A point seen by one of two equally-reliable cameras scores
    0.5; a point seen only by an excluded camera scores 0, not a fraction of a
    vote -- `145522066514` tracks a static table region, so its support is
    worth nothing rather than a little (plan Step 9, 2026-09-02 revision)."""
    visibility = np.asarray(visibility, dtype=bool)
    excluded = set(excluded)
    weights = np.array([0.0 if s in excluded else float(reliability_by_serial.get(s, 1.0))
                        for s in camera_serials])
    total = weights.sum()
    if total <= 0:
        return np.zeros(visibility.shape[0])
    frac = visibility.mean(axis=1)                      # (P,C)
    return (frac * weights[None, :]).sum(axis=1) / total


def base_quality(s_motion, s_track, s_multiview, alpha, beta, gamma):
    """The three static terms of `S_j`, weighted and summed.

    A NaN term is treated as **neutral (0.5)**, not as 0: a missing
    reliability measurement should score the point on the terms that do exist,
    not silently push it to the bottom of the list."""
    def neutral(x):
        x = np.asarray(x, dtype=np.float64)
        return np.where(np.isfinite(x), x, 0.5)
    return (alpha * neutral(s_motion) + beta * neutral(s_track)
            + gamma * neutral(s_multiview))


def coverage_gain(xyz, selected_idx, radius):
    """(P,) coverage credit for each point given what is already selected:
    `min(distance_to_nearest_selected / radius, 1)`, and 1.0 for every point
    when nothing is selected yet.

    Saturating rather than linear so that, once a point is comfortably clear
    of the chosen set, being even further away stops buying anything -- the
    goal is "avoid excessive clustering", not "maximise spread", which would
    degenerate into pure farthest-point sampling and throw the quality terms
    away."""
    xyz = np.asarray(xyz, dtype=np.float64)
    selected_idx = list(selected_idx)
    if not selected_idx:
        return np.ones(len(xyz))
    d, _ = cKDTree(xyz[selected_idx]).query(xyz)
    return np.minimum(d / radius, 1.0)


def coverage_gap(xyz, pool_idx, selected_idx):
    """(len(pool_idx),) distance from every *candidate* to the nearest
    selected point -- i.e. how far the nearest sample is from each part of the
    surface, whose max is the biggest unsampled hole in the selection.

    This, not nearest-neighbour spacing, is the metric that set
    `DEFAULT_DELTA`: spacing says how tight the chosen points are to each
    other, which a selection can satisfy while leaving a whole region of the
    plush empty."""
    xyz = np.asarray(xyz, dtype=np.float64)
    d, _ = cKDTree(xyz[list(selected_idx)]).query(xyz[list(pool_idx)])
    return d


def nearest_neighbor_distance(xyz, idx):
    """(len(idx),) distance from each selected point to its nearest *other*
    selected point -- the QC number for how clustered a selection is. NaN when
    fewer than two points are selected."""
    idx = list(idx)
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(idx) < 2:
        return np.full(len(idx), np.nan)
    d, _ = cKDTree(xyz[idx]).query(xyz[idx], k=2)
    return d[:, 1]


def greedy_select(quality, xyz, eligible, n_select, coverage_weight, radius):
    """Greedily take `argmax(quality + coverage_weight * coverage_gain)`,
    recomputing the coverage term after every pick.

    Coverage has to be greedy because it is a property of the selected *set*,
    not of a point: a precomputed "is this point in a crowded region" score
    would penalise the dense poke region uniformly instead of thinning it.
    Ties break on the lowest index, so the result is deterministic. Returns
    fewer than `n_select` indices if fewer are eligible."""
    quality = np.asarray(quality, dtype=np.float64)
    eligible = np.asarray(eligible, dtype=bool).copy()
    selected = []
    n_target = min(int(n_select), int(eligible.sum()))
    while len(selected) < n_target:
        score = quality + coverage_weight * coverage_gain(xyz, selected, radius)
        score = np.where(eligible, score, -np.inf)
        j = int(np.argmax(score))               # argmax returns the lowest index on ties
        selected.append(j)
        eligible[j] = False
    return np.array(selected, dtype=int)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 9: select the final ~100 tracked points from the candidate "
                    "set, combining motion, track reliability, multi-view support and "
                    "spatial coverage.")
    parser.add_argument('--tracks', default=os.path.join('tracking', 'tracks_excl1455.h5'),
                        help="Track file to subset. Default is the 2-camera file, per "
                             "the plan's Step 9 revision on 145522066514.")
    parser.add_argument('--motion-scores', default=os.path.join('tracking', 'motion_scores.h5'),
                        help="Step 8 output matching --tracks.")
    parser.add_argument('--sample-points', default=os.path.join('tracking', 'sample_points.h5'),
                        help="Step 5 output; supplies the per-camera reliability weights.")
    parser.add_argument('--n-select', type=int, default=DEFAULT_N_SELECT)
    parser.add_argument('--alpha', type=float, default=DEFAULT_ALPHA,
                        help="Weight on the motion term (ranked within source).")
    parser.add_argument('--beta', type=float, default=DEFAULT_BETA,
                        help="Weight on track reliability (pre-contact motion, ranked "
                             "within source, smaller is better).")
    parser.add_argument('--gamma', type=float, default=DEFAULT_GAMMA,
                        help="Weight on reliability-weighted multi-view support.")
    parser.add_argument('--delta', type=float, default=DEFAULT_DELTA,
                        help="Weight on the greedy spatial-coverage term.")
    parser.add_argument('--coverage-radius', type=float, default=DEFAULT_COVERAGE_RADIUS_M,
                        help="Metres at which the coverage term saturates.")
    parser.add_argument('--min-valid-frames', type=int, default=DEFAULT_MIN_VALID_FRAMES,
                        help="Hard floor on tracked frames. Deliberately NOT a graded "
                             "reward -- frame count anti-correlates with motion on this "
                             "session (rig occlusion near the poke).")
    parser.add_argument('--noise-floor-mm', type=float, default=None,
                        help="Default: the value recorded in --motion-scores.")
    parser.add_argument('--exclude-cameras', nargs='*', default=[],
                        help="Extra serial(s) to zero out of the multi-view term, on top "
                             "of whatever --tracks records in `excluded_cameras`.")
    parser.add_argument('--sweep-delta', nargs='*', type=float, default=None,
                        metavar='DELTA',
                        help="Instead of selecting, print the coverage-vs-motion trade "
                             "for each coverage weight (bare flag = the default sweep). "
                             "This is how DEFAULT_DELTA was chosen; it writes no .h5.")
    parser.add_argument('--output', default=os.path.join('tracking', 'tracks_selected_100.h5'))
    # Defaults derive from --output's directory, NOT a hardcoded session folder. The old
    # defaults pointed at logs/20260903/ and silently wrote every later session's QC plot
    # into the C9 session's log directory, overwriting it each run -- the same class of
    # latent bug as Known Issue 20 (a hardcoded reference frame). Observed on YellowPuff
    # 2026-11-09, where both takes' plots landed in logs/20260903/.
    parser.add_argument('--plot', default=None,
                        help='Defaults to <dirname of --output>/step9_selection.png')
    parser.add_argument('--sweep-plot', default=None,
                        help='Defaults to <dirname of --output>/step9_delta_sweep.png')
    args = parser.parse_args()
    out_dir = os.path.dirname(os.path.abspath(args.output)) or '.'
    if args.plot is None:
        args.plot = os.path.join(out_dir, 'step9_selection.png')
    if args.sweep_plot is None:
        args.sweep_plot = os.path.join(out_dir, 'step9_delta_sweep.png')
    return args


def _run_sweep(deltas, quality, rest, eligible, score, anchor_d, args):
    """Print (and plot) the coverage-vs-motion trade for each candidate
    coverage weight, plus the coverage-only ceiling for reference. Reported
    here rather than in a throwaway script so the DEFAULT_DELTA choice stays
    reproducible."""
    pool = np.where(eligible)[0]
    rows = []
    print(f"\ncoverage-vs-motion trade at n={args.n_select}, radius="
          f"{1000 * args.coverage_radius:.0f}mm "
          f"(gap = distance from every eligible candidate to its nearest selected point)")
    print(f"{'delta':>6}{'gapMed':>8}{'gapP95':>8}{'gapMax':>8}{'nnMed':>7}"
          f"{'medMot':>8}{'xPool':>7}{'<2cm':>6}")
    for delta in list(deltas) + ['cov-only']:
        if delta == 'cov-only':
            idx = greedy_select(np.zeros(len(rest)), rest, eligible, args.n_select,
                                1.0, args.coverage_radius)
        else:
            idx = greedy_select(quality, rest, eligible, args.n_select, delta,
                                args.coverage_radius)
        gap = coverage_gap(rest, pool, idx)
        nn = nearest_neighbor_distance(rest, idx)
        ratio = np.median(score[idx]) / np.median(score[eligible])
        near = int((anchor_d[idx] < 0.02).sum()) if anchor_d is not None else -1
        rows.append((delta, gap, nn, ratio))
        label = delta if isinstance(delta, str) else f"{delta:g}"
        print(f"{label:>6}{1000 * np.median(gap):>8.1f}{1000 * np.percentile(gap, 95):>8.1f}"
              f"{1000 * gap.max():>8.1f}{1000 * np.nanmedian(nn):>7.1f}"
              f"{1000 * np.median(score[idx]):>8.2f}{ratio:>7.2f}{near:>6}")
    print("\n  gapMax is the metric that matters for 'global sparse coverage over the "
          "entire visible plush';\n  xPool (selection median motion / eligible-pool "
          "median) is the 'denser near the poking region' one.\n  They trade against "
          "each other -- the default sits at the knee.")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    numeric = [r for r in rows if not isinstance(r[0], str)]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    xs = [r[0] for r in numeric]
    ax.plot(xs, [1000 * r[1].max() for r in numeric], 'o-', color='C0',
            label='worst unsampled gap (mm)')
    ax.axhline(1000 * rows[-1][1].max(), color='C0', ls=':', lw=1,
               label=f'coverage-only floor ({1000 * rows[-1][1].max():.1f}mm)')
    ax.set_xlabel('delta (coverage weight)')
    ax.set_ylabel('worst unsampled gap (mm)', color='C0')
    ax.tick_params(axis='y', labelcolor='C0')
    ax2 = ax.twinx()
    ax2.plot(xs, [r[3] for r in numeric], 's-', color='C3',
             label='selection motion / pool motion')
    ax2.axhline(1.0, color='C3', ls=':', lw=1)
    ax2.set_ylabel('motion concentration (x pool median)', color='C3')
    ax2.tick_params(axis='y', labelcolor='C3')
    ax.axvline(DEFAULT_DELTA, color='k', ls='--', lw=1)
    ax.annotate(f'default delta={DEFAULT_DELTA}\n(the knee of both curves)',
                (DEFAULT_DELTA, ax.get_ylim()[0]), xytext=(6, 24),
                textcoords='offset points', fontsize=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper right')
    ax.set_title('Step 9: the two requirements trade against each other\n'
                 '"cover the whole plush" (blue, down is good) vs '
                 '"sample the poke region densely" (red, up is good)', fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.sweep_plot) or '.', exist_ok=True)
    fig.savefig(args.sweep_plot, dpi=130)
    plt.close(fig)
    print(f"\nWrote {args.sweep_plot}")


def main():
    args = parse_args()

    with h5py.File(args.motion_scores, 'r') as f:
        score = f['motion_score'][:]
        source = np.array([s.decode() for s in f['motion_score_source'][:]])
        pre_contact = f['pre_contact_motion'][:]
        n_valid = f['n_valid_frames'][:]
        rest = f['xyz_rest_world'][:]
        anchor_d = f['anchor_distance'][:] if 'anchor_distance' in f else None
        fallback_ratio = float(f.attrs.get('fallback_median_ratio', 1.0))
        noise_floor_mm = (args.noise_floor_mm if args.noise_floor_mm is not None
                          else float(f.attrs.get('noise_floor_mm', 0.7)))
        ms_tracks = f.attrs.get('tracks', '')

    if ms_tracks and ms_tracks != args.tracks:
        print(f"WARNING: --motion-scores was computed from {ms_tracks!r}, not "
              f"{args.tracks!r}. Scores and tracks must come from the same run.")

    with h5py.File(args.tracks, 'r') as f:
        visibility = f['visibility'][:]
        camera_serials = [s.decode() for s in f['camera_serials'][:]]
        excluded = [s.decode() for s in
                    f.attrs.get('excluded_cameras', np.array([], dtype='S'))]
    with h5py.File(args.sample_points, 'r') as f:
        sp_serials = [s.decode() for s in f['camera_serials'][:]]
        reliability = {s: float(w) for s, w in
                       zip(sp_serials, f['camera_reliability'][:])}

    excluded = sorted(set(excluded) | set(args.exclude_cameras))
    n_points = len(score)

    print(f"tracks       : {args.tracks}")
    print(f"motion scores: {args.motion_scores}")
    print(f"cameras      : {camera_serials}  reliability={reliability}")
    print(f"excluded     : {excluded or 'none'} (contributes 0 to the multi-view term)")

    # --- the four terms ---------------------------------------------------
    s_motion = rank_within_source(score, source)
    s_track = rank_within_source(pre_contact, source, higher_is_better=False)
    s_mv = multiview_support(visibility, camera_serials, reliability, excluded)

    eligible = eligible_points(source, n_valid, score, args.min_valid_frames,
                               noise_floor_mm / 1000.0, fallback_ratio)
    print(f"\neligibility (of {n_points} candidates):")
    print(f"  scored at all                    : {int((source != 'none').sum())}")
    print(f"  >= {args.min_valid_frames} tracked frames"
          f"{'':<15}: {int((n_valid >= args.min_valid_frames).sum())}")
    print(f"  > noise floor ({noise_floor_mm}mm 3d / "
          f"{noise_floor_mm * fallback_ratio:.2f}mm image): "
          f"{int((np.isfinite(score) & (score > np.where(source == 'image', noise_floor_mm * fallback_ratio, noise_floor_mm) / 1000.0)).sum())}")
    print(f"  eligible                         : {int(eligible.sum())}")

    quality = base_quality(s_motion, s_track, s_mv, args.alpha, args.beta, args.gamma)

    if args.sweep_delta is not None:
        _run_sweep(args.sweep_delta or DEFAULT_SWEEP_DELTAS, quality, rest,
                   eligible, score, anchor_d, args)
        return 0

    idx = greedy_select(quality, rest, eligible, args.n_select, args.delta,
                        args.coverage_radius)
    print(f"\nselected {len(idx)}/{int(eligible.sum())} eligible "
          f"(alpha={args.alpha} motion, beta={args.beta} reliability, "
          f"gamma={args.gamma} multi-view, delta={args.delta} coverage)")

    # --- what the selection actually looks like ---------------------------
    sel_mask = np.zeros(n_points, dtype=bool)
    sel_mask[idx] = True
    for label in ('3d', 'image'):
        pool = int((eligible & (source == label)).sum())
        got = int((sel_mask & (source == label)).sum())
        print(f"  {label:>5}-sourced: {got}/{len(idx)} selected "
              f"({100 * got / max(len(idx), 1):.0f}%) from a pool of {pool}")

    pool_idx = np.where(eligible)[0]
    nn_sel = nearest_neighbor_distance(rest, idx)
    nn_all = nearest_neighbor_distance(rest, pool_idx)
    quality_only = greedy_select(quality, rest, eligible, args.n_select, 0.0,
                                 args.coverage_radius)
    nn_q = nearest_neighbor_distance(rest, quality_only)
    gap_sel = coverage_gap(rest, pool_idx, idx)
    gap_q = coverage_gap(rest, pool_idx, quality_only)
    print(f"\nspatial spread (nearest-neighbour distance within the set):")
    print(f"  all {int(eligible.sum())} eligible     : min={1000 * np.nanmin(nn_all):.1f}mm "
          f"median={1000 * np.nanmedian(nn_all):.1f}mm")
    print(f"  selected ({len(idx)})        : min={1000 * np.nanmin(nn_sel):.1f}mm "
          f"median={1000 * np.nanmedian(nn_sel):.1f}mm")
    print(f"  same score, delta=0     : min={1000 * np.nanmin(nn_q):.1f}mm "
          f"median={1000 * np.nanmedian(nn_q):.1f}mm  <- what the coverage term buys")
    print(f"coverage (distance from every eligible candidate to its nearest selected "
          f"point -- the max is the biggest unsampled hole):")
    print(f"  selected ({len(idx)})        : median={1000 * np.median(gap_sel):.1f}mm "
          f"p95={1000 * np.percentile(gap_sel, 95):.1f}mm max={1000 * gap_sel.max():.1f}mm")
    print(f"  same score, delta=0     : median={1000 * np.median(gap_q):.1f}mm "
          f"p95={1000 * np.percentile(gap_q, 95):.1f}mm max={1000 * gap_q.max():.1f}mm")

    sel_mm = score[idx] * 1000.0
    pool_mm = score[eligible] * 1000.0
    print(f"\nmotion of the selected set: median={np.median(sel_mm):.2f}mm "
          f"(eligible pool {np.median(pool_mm):.2f}mm), "
          f"max={sel_mm.max():.2f}mm, min={sel_mm.min():.2f}mm")
    top_quartile = np.percentile(pool_mm, 75)
    print(f"  points in the eligible pool's top motion quartile: "
          f"{int((sel_mm >= top_quartile).sum())}/{len(idx)} selected vs "
          f"{int((pool_mm >= top_quartile).sum())} available")

    rho_used = np.nan
    if anchor_d is not None:
        print(f"\ndistance to the glued anchor footprint (cm):")
        for name, m in (('eligible pool', eligible), ('selected', sel_mask)):
            d = anchor_d[m] * 100
            print(f"  {name:<14}: min={d.min():.2f} median={np.median(d):.2f} "
                  f"max={d.max():.2f}  (<2cm: {int((d < 2).sum())})")
        rho_used = vt.spearman(anchor_d[sel_mask], score[sel_mask])
        print(f"  Spearman(distance-to-anchor, motion_score) within the selection: "
              f"{rho_used:+.3f}")

    print(f"\nmulti-view support of the selected set: median={np.median(s_mv[idx]):.2f} "
          f"(eligible pool {np.median(s_mv[eligible]):.2f}); "
          f"pre-contact motion median={1000 * np.nanmedian(pre_contact[idx]):.3f}mm "
          f"(pool {1000 * np.nanmedian(pre_contact[eligible]):.3f}mm)")

    # --- write the subset --------------------------------------------------
    order = np.argsort(idx)                     # store in point_id order, not pick order
    idx_sorted = idx[order]
    rank_of = np.full(n_points, -1, dtype=np.int64)
    rank_of[idx] = np.arange(len(idx))

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with h5py.File(args.tracks, 'r') as src, h5py.File(args.output, 'w') as dst:
        for name, ds in src.items():
            data = ds[:][idx_sorted] if ds.shape[0] == n_points else ds[:]
            dst.create_dataset(name, data=data)
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        dst.create_dataset('xyz_rest_world', data=rest[idx_sorted])
        dst.create_dataset('motion_score', data=score[idx_sorted])
        dst.create_dataset('motion_score_source',
                           data=np.array([s.encode() for s in source[idx_sorted]]))
        dst.create_dataset('pre_contact_motion', data=pre_contact[idx_sorted])
        dst.create_dataset('n_valid_frames', data=n_valid[idx_sorted])
        if anchor_d is not None:
            dst.create_dataset('anchor_distance', data=anchor_d[idx_sorted])
        dst.create_dataset('selection_rank', data=rank_of[idx_sorted])
        dst.create_dataset('selection_quality', data=quality[idx_sorted])
        dst.create_dataset('score_motion', data=s_motion[idx_sorted])
        dst.create_dataset('score_track', data=s_track[idx_sorted])
        dst.create_dataset('score_multiview', data=s_mv[idx_sorted])
        dst.attrs['selected_from'] = args.tracks
        dst.attrs['motion_scores'] = args.motion_scores
        dst.attrs['n_candidates'] = n_points
        dst.attrs['n_eligible'] = int(eligible.sum())
        dst.attrs['n_selected'] = len(idx)
        dst.attrs['alpha_motion'] = args.alpha
        dst.attrs['beta_track'] = args.beta
        dst.attrs['gamma_multiview'] = args.gamma
        dst.attrs['delta_coverage'] = args.delta
        dst.attrs['coverage_radius_m'] = args.coverage_radius
        dst.attrs['min_valid_frames'] = args.min_valid_frames
        dst.attrs['noise_floor_mm'] = noise_floor_mm
        dst.attrs['fallback_ratio_applied'] = fallback_ratio
        dst.attrs['excluded_cameras'] = np.array(excluded, dtype='S')
        dst.attrs['ranked_within_source'] = True
        dst.attrs['nn_distance_min_mm'] = float(1000 * np.nanmin(nn_sel))
        dst.attrs['nn_distance_median_mm'] = float(1000 * np.nanmedian(nn_sel))
        dst.attrs['coverage_gap_median_mm'] = float(1000 * np.median(gap_sel))
        dst.attrs['coverage_gap_max_mm'] = float(1000 * gap_sel.max())
        dst.attrs['spearman_anchor_distance_vs_score'] = rho_used
    print(f"\nWrote {args.output} ({len(idx)} points; "
          f"{args.tracks} kept intact alongside it)")

    _write_plot(args.plot, rest, score, source, eligible, sel_mask, quality_only,
                anchor_d, s_motion, s_track, s_mv, args, nn_sel, nn_q, nn_all)
    print(f"Wrote {args.plot}")
    return 0


def _write_plot(path, rest, score, source, eligible, sel_mask, quality_only,
                anchor_d, s_motion, s_track, s_mv, args, nn_sel, nn_q, nn_all):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    mm = score * 1000.0
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.6))

    ax = axes[0]
    ax.scatter(rest[:, 0] * 100, rest[:, 1] * 100, s=12, c='0.82',
               label=f'candidates ({len(rest)})')
    ineligible = (~eligible) & (source != 'none')
    if ineligible.any():
        ax.scatter(rest[ineligible, 0] * 100, rest[ineligible, 1] * 100, s=14,
                   facecolors='none', edgecolors='r', linewidths=0.7,
                   label=f'gated out ({int(ineligible.sum())})')
    sc = ax.scatter(rest[sel_mask, 0] * 100, rest[sel_mask, 1] * 100,
                    c=mm[sel_mask], s=42, cmap='viridis', edgecolors='k',
                    linewidths=0.4, label=f'selected ({int(sel_mask.sum())})')
    fig.colorbar(sc, ax=ax, label='motion_score (mm)')
    ax.set_aspect('equal')
    ax.set_xlabel('world X (cm)'); ax.set_ylabel('world Y (cm)')
    ax.set_title('[a] the selection (top-down, rest pose)')
    ax.legend(fontsize=7, loc='best')

    ax = axes[1]
    qonly = np.zeros(len(rest), dtype=bool)
    qonly[quality_only] = True
    ax.scatter(rest[:, 0] * 100, rest[:, 1] * 100, s=12, c='0.85')
    ax.scatter(rest[qonly, 0] * 100, rest[qonly, 1] * 100, s=40, c='C3',
               edgecolors='k', linewidths=0.4, label=f'delta=0 ({int(qonly.sum())})')
    ax.set_aspect('equal')
    ax.set_xlabel('world X (cm)'); ax.set_ylabel('world Y (cm)')
    ax.set_title('[b] same score, coverage term OFF\n(what delta is preventing)')
    ax.legend(fontsize=7)

    ax = axes[2]
    bins = np.linspace(0, 1000 * max(np.nanmax(nn_sel), np.nanmax(nn_q)) * 1.05, 26)
    ax.hist(1000 * nn_q, bins=bins, alpha=0.6, color='C3', label='delta=0')
    ax.hist(1000 * nn_sel, bins=bins, alpha=0.6, color='C0',
            label=f'selected (delta={args.delta})')
    ax.axvline(1000 * np.nanmedian(nn_all), color='k', ls=':', lw=1,
               label='all eligible (median)')
    ax.set_xlabel('nearest-neighbour distance within the set (mm)')
    ax.set_ylabel('points')
    ax.set_title('[c] clustering\nhigher + tighter = better spread')
    ax.legend(fontsize=7)

    ax = axes[3]
    if anchor_d is not None:
        for m, color, label, alpha in ((eligible, '0.6', 'eligible pool', 0.5),
                                       (sel_mask, 'C0', 'selected', 0.9)):
            ax.scatter(anchor_d[m] * 100, mm[m], s=(14 if color == '0.6' else 30),
                       c=color, alpha=alpha, label=label,
                       edgecolors='none' if color == '0.6' else 'k', linewidths=0.3)
        ax.set_xlabel('distance to glued anchor footprint (cm)')
        ax.set_ylabel('motion_score (mm)')
        ax.set_title('[d] selection vs the pool it came from\n'
                     '(near-rim points kept by the coverage term)')
        ax.legend(fontsize=7)
    else:
        ax.axis('off')

    fig.suptitle(
        f'Step 9 selection -- {int(sel_mask.sum())} of {int(eligible.sum())} eligible '
        f'({len(rest)} candidates) -- alpha={args.alpha} beta={args.beta} '
        f'gamma={args.gamma} delta={args.delta}, ranked within motion_score_source',
        fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    sys.exit(main())
