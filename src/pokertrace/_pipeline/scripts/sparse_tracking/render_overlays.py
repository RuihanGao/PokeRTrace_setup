"""QC visualization for the sparse-tracking pipeline (Step 10, originally
written during the Step 6/7 drift investigation and extended in place):
per-camera overlay videos of the tracked points drawn onto the session's own
undistorted frames, a 3-up side-by-side montage, a contact sheet of stills,
and a quantitative QC report + figure. The `.h5`'s `uv`/`visibility`/
`confidence` arrays are numeric and fine for downstream code, but give a
human nothing to look at directly -- this turns them into something
inspectable/shareable (mp4s + pngs + printed numbers).

Defaults target Step 9's `tracking/tracks_selected_100.h5` (the 100 final
points). It still renders any file with the same schema -- for the Step 6
candidate-set view use
`--tracks tracking/tracks_all_candidates.h5 --prefix step6_track_overlay
 --trail-len 0`.

What each drawn artifact means:

* **Color** is keyed only by `point_id` (never by camera), so the same
  physical point is the same color in all three views -- that is what makes
  cross-view inconsistency visible at all.
* **Filled disc** = CoTracker3 reports the point visible this frame;
  **hollow ring** = queried in this camera but currently not-visible. This
  makes Step 6's sharp visibility drop-off directly visible to a human
  rather than being a number in a printout.
* **Thin white outline ring** = this `(point, frame)` failed to triangulate
  (Step 7's `triangulation_valid`). Shared across all three videos, since
  triangulation success is a property of the point at that frame, not of one
  camera.
* **Trail** = the point's own last `--trail-len` frames of `uv`, split at
  gaps rather than bridged across them (a bridged gap would draw a straight
  line the point never travelled -- manufacturing exactly the artifact this
  pass exists to detect).
* **White-haloed black cross** = the tactile rig's tracked contact point for this
  frame, projected into this camera. This is what makes "is the deformation
  region actually being tracked" and "what does the rig occlude" answerable
  by looking, instead of by guessing where the poke landed. It comes from
  `dataset.json`'s **`contact_point_raw`**, not `contact_point_snapped` --
  see `--contact-key`; the first render of this pass used the latter (the
  `load_contact` function default) and drew the cross 36 cm off the object,
  which `validate_tracks.py --contact-key`'s own help text already
  documents as unusable on this session. Treat the cross as the rig-tip
  estimate it is: `_raw` lands ~2.7 cm from the plush centroid at the
  peak-deformation frame, so it marks the poke's neighbourhood, not a
  ground-truth contact pixel.

The quantitative half (`--report`) exists because eyeballing a video cannot
settle the questions Step 10 has to answer. Three measures, each a pure
function with unit tests: `static_drift_px` (how far a track wanders while
the object is provably still, i.e. before first contact -- the decisive
number for whether a camera's tracks are usable at all), `gap_jump_ratio`
(does a track come back where it left off after an occlusion, normalized by
its own typical frame-to-frame speed), and per-camera reprojection error.
"""
import argparse
import json
import os
import sys

import cv2
import h5py
import numpy as np

sys.path.append(os.path.dirname(__file__))

DEFAULT_FPS = 10.0
DEFAULT_RADIUS = 4
DEFAULT_TRAIL_LEN = 12
DEFAULT_SESSION = os.path.join(
    'scripts', 'rig_tracking', 'data',
    'c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed')

SEPARATOR_BGR = (40, 40, 40)


def point_id_color(point_id, n_points):
    """Deterministic BGR color for a point id -- evenly spaced hue around
    the HSV wheel keyed only by `point_id % n_points`, so the same
    point_id always gets the same color regardless of which camera/frame
    is being drawn, and colors stay visually well-spread even for ~400
    points."""
    n_points = max(int(n_points), 1)
    hue = int(180.0 * (int(point_id) % n_points) / n_points)
    hsv = np.uint8([[[hue, 255, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def point_id_rgb(point_id, n_points):
    """The same color as `point_id_color`, as an (r, g, b) float triple in
    [0, 1] -- what the three.js trajectory layer
    (`scene_export_threejs.py --tracks`) needs. Computed from the hue
    directly rather than round-tripping through cv2, and pinned to
    `point_id_color` by `test_point_id_rgb_matches_the_bgr_drawing_color`
    so the 2D and 3D views cannot silently drift apart in color."""
    n_points = max(int(n_points), 1)
    hue = int(180.0 * (int(point_id) % n_points) / n_points)
    h = (hue * 2.0) / 60.0            # cv2 packs 0..360 degrees into 0..179
    x = 1.0 - abs((h % 2.0) - 1.0)
    sector = int(h) % 6
    rgb = [(1.0, x, 0.0), (x, 1.0, 0.0), (0.0, 1.0, x),
           (0.0, x, 1.0), (x, 0.0, 1.0), (1.0, 0.0, x)][sector]
    return float(rgb[0]), float(rgb[1]), float(rgb[2])


def trail_polylines(uv_series, t, trail_len):
    """`[(N,2) arrays]` -- one polyline per maximal run of consecutive
    finite `uv` inside the window `[t - trail_len + 1, t]` of this point's
    `(T,2)` `uv_series`. Runs shorter than 2 samples are dropped (nothing to
    draw). Splitting at gaps rather than concatenating the finite samples is
    deliberate: bridging a gap draws a straight line the point never
    travelled."""
    uv_series = np.asarray(uv_series, dtype=float)
    start = max(0, int(t) - int(trail_len) + 1)
    window = uv_series[start:int(t) + 1]
    finite = np.isfinite(window).all(axis=1)
    segments, run = [], []
    for i, ok in enumerate(finite):
        if ok:
            run.append(window[i])
        elif run:
            segments.append(np.array(run))
            run = []
    if run:
        segments.append(np.array(run))
    return [s for s in segments if len(s) >= 2]


def draw_overlay_frame(img_bgr, uv_row, visibility_row, point_ids, colors,
                        valid_row=None, radius=DEFAULT_RADIUS, trails=None):
    """Draws one frame's points onto a copy of `img_bgr` (H,W,3 uint8).
    `uv_row`/`visibility_row` are this camera's (K,2)/(K,) slices for the K
    points queried in it; `point_ids` (K,) maps each row back to its global
    point id for color lookup via the `{point_id: BGR}` dict `colors`.
    Points with non-finite `uv_row` (never queried in this camera, per
    `run_cotracker.scatter_into_global`'s NaN-fill) are skipped entirely.
    Visible points draw a filled disc; not-visible points draw a thin
    hollow ring in the same color, so occlusion is visible rather than the
    point just vanishing. If `valid_row` (this `(point,frame)`'s Step 7
    `triangulation_valid`) is given, points where it's False get an extra
    thin white outline ring. `trails`, if given, is `{point_id: [polyline]}`
    from `trail_polylines` and is drawn underneath the markers."""
    out = img_bgr.copy()
    if trails:
        for pid, segments in trails.items():
            color = colors[int(pid)]
            for seg in segments:
                pts = np.round(np.asarray(seg)).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [pts], False, color, thickness=1, lineType=cv2.LINE_AA)
    for k, pid in enumerate(point_ids):
        u, v = uv_row[k]
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        center = (int(round(u)), int(round(v)))
        color = colors[int(pid)]
        thickness = -1 if visibility_row[k] else 1
        cv2.circle(out, center, radius, color, thickness=thickness)
        if valid_row is not None and not valid_row[k]:
            cv2.circle(out, center, radius + 2, (255, 255, 255), thickness=1)
    return out


def draw_contact_marker(img_bgr, uv, size=12):
    """Marks the rig's projected contact point with a white-haloed black
    cross (on a copy). No-op for a non-finite `uv` (no contact this frame,
    or the point projected behind the camera).

    Deliberately achromatic and larger than any point marker: the point
    markers span the entire hue wheel, so *no* single color distinguishes
    the contact cross from them -- the first version drew it in magenta and
    was unfindable among the magenta-hued points."""
    out = img_bgr.copy()
    if uv is None or not np.all(np.isfinite(uv)):
        return out
    u, v = int(round(uv[0])), int(round(uv[1]))
    for color, thickness in (((255, 255, 255), 5), ((0, 0, 0), 2)):
        cv2.line(out, (u - size, v), (u + size, v), color, thickness, cv2.LINE_AA)
        cv2.line(out, (u, v - size), (u, v + size), color, thickness, cv2.LINE_AA)
    return out


def visibility_counts_over_time(visibility):
    """`{k: (n_frames,) counts}` for k=1..n_cams -- how many points are
    visible in >=k cameras at each frame, from `visibility` (P,T,C). Same
    ">=k cameras" metric Step 5's projection log and Step 6's decay finding
    both used, computed here from Step 6's own tracked visibility (not
    Step 5's rest-pose raycast) so the plot reflects what CoTracker3
    actually reported over the whole session."""
    n_cams_visible = visibility.sum(axis=2)  # (P,T)
    max_k = visibility.shape[2]
    return {k: (n_cams_visible >= k).sum(axis=0) for k in range(1, max_k + 1)}


# ------------------------------------------------------- QC measurements ----

def occlusion_gaps(visibility_row):
    """`[(first, last)]` inclusive index pairs of every maximal run of
    not-visible frames that is bounded by a visible frame on *both* sides.
    The lead-in and tail-off are deliberately excluded: on this session
    every track is not-visible before the shared `start_frame`, so counting
    those would report one spurious "gap" per point and swamp the real
    occlusions."""
    vis = np.asarray(visibility_row, dtype=bool)
    seen_true = False
    gaps, run_start = [], None
    for i, v in enumerate(vis):
        if v:
            if run_start is not None and seen_true:
                gaps.append((run_start, i - 1))
            run_start = None
            seen_true = True
        elif run_start is None:
            run_start = i
    return gaps


def gap_jump_ratio(uv_series, visibility_series):
    """One ratio per bounded occlusion gap in this point's `(T,2)`
    `uv_series`: how far the track moved across the gap, per frame,
    divided by the point's own median frame-to-frame step outside gaps.

    ~1 means the track came back where its own motion says it should
    (clean recovery); >>1 means it snapped somewhere else while it could
    not be seen. Normalizing by the point's own speed is what makes the
    number comparable across a static rim point and one being poked --
    a raw jump distance conflates real motion during the gap with track
    failure. Points whose median step is 0 (perfectly still) are skipped:
    the ratio is undefined there, not infinite."""
    uv = np.asarray(uv_series, dtype=float)
    steps = np.linalg.norm(np.diff(uv, axis=0), axis=1)
    steps = steps[np.isfinite(steps)]
    if steps.size == 0:
        return []
    median_step = float(np.median(steps))
    if median_step <= 0.0:
        return []
    ratios = []
    for first, last in occlusion_gaps(visibility_series):
        before, after = first - 1, last + 1
        if not (np.isfinite(uv[before]).all() and np.isfinite(uv[after]).all()):
            continue
        jump = float(np.linalg.norm(uv[after] - uv[before]))
        ratios.append(jump / (after - before) / median_step)
    return ratios


def max_displacement_px(uv_cam, ref_frame, end_frame):
    """`(P,)` -- for each point, the largest pixel distance it travels from
    its own position at `ref_frame` over the window `[ref_frame,
    end_frame)`. NaN for points not tracked in this camera.

    Two uses, and the window is what distinguishes them. Over the
    pre-first-contact window the object is provably still, so the number is
    pure tracker drift: any nonzero value is error, with no real motion to
    confound it. Over the whole session it is instead the point's peak
    apparent motion -- which is what `cross_view_motion_ratio` compares
    across cameras."""
    uv_cam = np.asarray(uv_cam, dtype=float)
    ref = uv_cam[:, int(ref_frame), :]                        # (P,2)
    window = uv_cam[:, int(ref_frame):int(end_frame), :]      # (P,W,2)
    d = np.linalg.norm(window - ref[:, None, :], axis=2)      # (P,W)
    # -inf rather than np.nanmax: a point tracked in no frame of the window is
    # an all-NaN row, and nanmax warns on those instead of just returning NaN.
    largest = np.where(np.isfinite(d), d, -np.inf).max(axis=1)
    return np.where(np.isneginf(largest), np.nan, largest)


def seed_pixels(uv_cam, frame, image_shape):
    """`(N,2) int` -- this camera's in-bounds tracked pixel coordinates at
    `frame`, rounded. The sampling grid every "what is actually under the
    tracked points" check needs."""
    h, w = image_shape[:2]
    uv = np.asarray(uv_cam, dtype=float)[:, int(frame), :]
    uv = uv[np.isfinite(uv).all(axis=1)]
    ij = np.round(uv).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
    return ij[ok]


def on_object_fraction(mask, pixels):
    """`(fraction of `pixels` inside `mask`, mask's own foreground
    fraction)`. Both numbers, always: a mask that covers half the frame
    scores a random point cloud at ~0.5, so the hit rate is only
    interpretable next to the baseline it should be beaten against."""
    mask = np.asarray(mask) > 127 if np.asarray(mask).dtype != bool else np.asarray(mask)
    if len(pixels) == 0:
        return float('nan'), float(mask.mean())
    hits = mask[pixels[:, 1], pixels[:, 0]]
    return float(hits.mean()), float(mask.mean())


def seed_hsv_median(img_bgr, pixels):
    """Median HSV of the image content directly under `pixels`.

    This is the one on-object check that is immune to the trap this
    pipeline already fell into once: anything derived from a camera's own
    calibration (reprojection error, a projected mesh silhouette) agrees
    with that camera's seeds *by construction* when the calibration is what
    is wrong. Reading the pixels themselves does not. On this session the
    plush is a saturated brown against a pale wood table, so the saturation
    channel alone separates "seeded on the object" from "seeded beside
    it"."""
    if len(pixels) == 0:
        return np.array([np.nan, np.nan, np.nan])
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return np.median(hsv[pixels[:, 1], pixels[:, 0]], axis=0)


def cross_view_motion_ratio(peak_this, peak_others):
    """`(P,)` -- each point's peak apparent motion in one camera divided by
    the largest peak the *other* cameras report for the same point.
    `peak_others` is a list of `(P,)` peak arrays. NaN where the point is
    not tracked in this camera or in any other.

    This is the measure that separates the two ways a camera can be wrong,
    which a drift number cannot: a track sitting on the static table beside
    the object is perfectly *stable* (near-zero drift) yet reports ~0 motion
    while the other views report millimetres of real deformation. A ratio
    near 1 means the views agree about how much this point moved; near 0
    means this camera's seed never landed on the moving object at all."""
    peak_this = np.asarray(peak_this, dtype=float)
    others = np.vstack([np.asarray(p, dtype=float) for p in peak_others])
    best_other = np.where(np.isfinite(others), others, -np.inf).max(axis=0)
    best_other = np.where(np.isneginf(best_other) | (best_other <= 0), np.nan, best_other)
    return peak_this / best_other


# ------------------------------------------------------------- compositing --

def montage(images, labels=None, separator=4, scale=1.0):
    """Horizontally concatenate equal-height BGR panels, separated by a
    `separator`-px column, optionally captioning each panel in its own top
    strip. `scale` resizes every panel first (montaging three 640x480 views
    at full scale gives a 1932x480 frame, which is what the 3-up QC video
    uses)."""
    if not images:
        raise ValueError('montage needs at least one image')
    panels = []
    for i, img in enumerate(images):
        panel = img if scale == 1.0 else cv2.resize(
            img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if labels is not None:
            panel = panel.copy()
            cv2.rectangle(panel, (0, 0), (panel.shape[1], 20), (0, 0, 0), -1)
            cv2.putText(panel, str(labels[i]), (6, 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    heights = {p.shape[0] for p in panels}
    if len(heights) != 1:
        raise ValueError(f'montage panels must share one height, got {sorted(heights)}')
    h = panels[0].shape[0]
    gap = np.full((h, separator, 3), SEPARATOR_BGR, dtype=panels[0].dtype)
    out = [panels[0]]
    for panel in panels[1:]:
        out.extend([gap, panel])
    return np.hstack(out)


def contact_sheet(frames, n_cols=3, separator=4):
    """Grid of stills. A ragged last row is padded with black so the sheet
    stays rectangular (rather than the last row silently being narrower,
    which reads as a missing frame)."""
    if not frames:
        raise ValueError('contact_sheet needs at least one frame')
    h, w = frames[0].shape[:2]
    blank = np.zeros((h, w, 3), dtype=frames[0].dtype)
    n_rows = int(np.ceil(len(frames) / n_cols))
    rows = []
    for r in range(n_rows):
        cells = [frames[i] if i < len(frames) else blank
                 for i in range(r * n_cols, (r + 1) * n_cols)]
        rows.append(montage(cells, separator=separator))
    gap = np.full((separator, rows[0].shape[1], 3), SEPARATOR_BGR, dtype=rows[0].dtype)
    stacked = [rows[0]]
    for row in rows[1:]:
        stacked.extend([gap, row])
    return np.vstack(stacked)


def crop_box(uv_cam, image_shape, margin=40):
    """`(x0, y0, x1, y1)` -- the axis-aligned box containing every finite
    `uv` this camera ever reports, grown by `margin` px and clipped to the
    image. The plush covers well under a fifth of a 640x480 frame, so a
    full-frame still is mostly table: cropping here is what makes "is this
    point actually on the object" answerable from a static sheet. Returns
    the whole image when the camera has no finite `uv` at all."""
    h, w = image_shape[:2]
    uv = np.asarray(uv_cam, dtype=float).reshape(-1, 2)
    uv = uv[np.isfinite(uv).all(axis=1)]
    if uv.size == 0:
        return 0, 0, w, h
    x0 = int(max(0, np.floor(uv[:, 0].min()) - margin))
    y0 = int(max(0, np.floor(uv[:, 1].min()) - margin))
    x1 = int(min(w, np.ceil(uv[:, 0].max()) + margin))
    y1 = int(min(h, np.ceil(uv[:, 1].max()) + margin))
    return x0, y0, x1, y1


def resize_to_height(img, height):
    """Uniform rescale to a fixed height -- what lets differently-shaped
    per-camera crops still be montaged side by side."""
    scale = height / float(img.shape[0])
    return cv2.resize(img, (max(1, int(round(img.shape[1] * scale))), int(height)),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def sample_frame_indices(n_frames, n_samples, start_frame=0):
    """`n_samples` frame indices spread evenly from `start_frame` to the
    last frame, inclusive at both ends -- the stills a contact sheet shows.
    Starts at `start_frame` rather than 0 because the first frames of every
    recorded session are black/exposure-ramping (CLAUDE.md gotcha #9) and
    would waste a cell of the sheet."""
    idx = np.unique(np.round(np.linspace(int(start_frame), int(n_frames) - 1,
                                          int(n_samples))).astype(int))
    return idx.tolist()


# ---------------------------------------------------------- session inputs --

def contact_pixels(session_dir, serial, contact_points):
    """`(T,2)` -- the rig's per-frame contact point projected into this
    camera's *undistorted* image (NaN where there is no contact that frame,
    or the point falls behind the camera). Uses the same
    `optimal_intrinsics` + fitted-extrinsics chain Step 5 seeded the tracks
    through, so the cross lands in the same frame the tracks live in."""
    import project_candidates as pc
    world_transforms, _, _ = pc.resolve_camera_poses(session_dir)
    K = pc.load_optimal_intrinsics(serial)
    R, t = world_transforms[serial]
    out = np.full((len(contact_points), 2), np.nan)
    for i, p in enumerate(contact_points):
        if not np.all(np.isfinite(p)):
            continue
        uv = pc.project_point(K, R, t, np.asarray(p, dtype=float))
        if uv is not None:
            out[i] = uv
    return out


def overlay_frames(session_dir, serial, point_ids, uv_cam, visibility_cam, valid_all,
                    colors, trail_len=0, contact_uv=None, note=''):
    """Generator of `(t, frame_bgr)` -- this camera's undistorted RGB with
    every queried point (and optionally its trail and the projected contact
    cross) drawn on, plus a one-line HUD. Yielded rather than returned as a
    list so the 3-up montage can zip three cameras together without holding
    3 x 227 x 640 x 480 x 3 bytes in memory at once."""
    import run_cotracker as rc
    frame_paths = rc.frame_paths_from_manifest(session_dir, serial)
    K, dist, K_opt = rc.load_calibration(serial)
    for t, path in enumerate(frame_paths):
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            raise FileNotFoundError(path)
        frame = rc.undistort_bgr(img_bgr, K, dist, K_opt)
        trails = None
        if trail_len > 0:
            trails = {int(pid): trail_polylines(uv_cam[k], t, trail_len)
                      for k, pid in enumerate(point_ids)}
            trails = {pid: segs for pid, segs in trails.items() if segs}
        valid_row = valid_all[:, t] if valid_all is not None else None
        frame = draw_overlay_frame(frame, uv_cam[:, t], visibility_cam[:, t],
                                    point_ids, colors, valid_row, trails=trails)
        if contact_uv is not None:
            frame = draw_contact_marker(frame, contact_uv[t])
        n_visible = int(visibility_cam[:, t].sum())
        hud = f"{serial} f={t} vis={n_visible}/{len(point_ids)}"
        if note:
            hud += f"  [{note}]"
        cv2.putText(frame, hud, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        yield t, frame


def write_video(frame_iter, output_path, fps=DEFAULT_FPS):
    """Writes an mp4 from an iterable of BGR frames; returns the count."""
    writer, n = None, 0
    for frame in frame_iter:
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                      fps, (w, h))
        writer.write(frame)
        n += 1
    if writer is not None:
        writer.release()
    return n


# ------------------------------------------------------------------ report --

def plot_qc(drift_by_serial, ratios, peak_by_serial, counts, contact_flags,
             excluded, camera_serials, output_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    ax = axes[0, 0]
    for k in sorted(counts.keys()):
        ax.plot(counts[k], label=f">= {k} camera{'s' if k > 1 else ''}")
    contact_idx = np.flatnonzero(contact_flags)
    if contact_idx.size:
        ax.axvspan(contact_idx[0], contact_idx[-1], color='m', alpha=0.10,
                   label='contact window')
    ax.set_xlabel('frame')
    ax.set_ylabel('# points')
    ax.set_title('[a] tracked-point visibility over the session')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for serial, drift in drift_by_serial.items():
        d = np.sort(drift[np.isfinite(drift)])
        if d.size == 0:
            continue
        label = f"{serial}{' (excluded)' if serial in excluded else ''}"
        ax.plot(d, np.arange(1, d.size + 1) / d.size, label=label)
    ax.set_xlabel('max drift before first contact (px)')
    ax.set_ylabel('fraction of points')
    ax.set_title('[b] tracker drift while the object is provably still')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    if len(ratios):
        ax.hist(np.clip(ratios, 0, 20), bins=40, color='tab:blue')
        ax.axvline(1.0, color='k', ls='--', lw=1, label='clean recovery (=1)')
        ax.legend(fontsize=8)
    ax.set_xlabel('post-occlusion jump / the point\'s own median step')
    ax.set_ylabel('# occlusion gaps')
    ax.set_title(f'[c] post-occlusion recovery ({len(ratios)} gaps)')
    ax.grid(alpha=0.3)

    # [d] answers the question a drift number cannot: does this camera see the
    # same motion the others do? A track parked on the static table beside the
    # object has near-zero drift and near-zero motion -- stable, and wrong.
    ax = axes[1, 1]
    focus = excluded[0] if excluded else camera_serials[-1]
    others = [peak_by_serial[s] for s in camera_serials if s != focus]
    best_other = np.where(np.isfinite(np.vstack(others)), np.vstack(others),
                          -np.inf).max(axis=0)
    mine = peak_by_serial[focus]
    ok = np.isfinite(mine) & np.isfinite(best_other)
    ax.scatter(best_other[ok], mine[ok], s=14, alpha=0.7)
    lim = max(1.0, float(np.nanmax(np.concatenate([best_other[ok], mine[ok]]))) * 1.05)
    ax.plot([0, lim], [0, lim], 'k--', lw=1, label='views agree')
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel('peak motion in the best other view (px)')
    ax.set_ylabel(f'peak motion in {focus} (px)')
    ax.set_title(f"[d] cross-view motion agreement for {focus}"
                 f"{' (excluded)' if focus in excluded else ''} -- {int(ok.sum())} points")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _pct(x, q):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else float('nan')


def report(uv, visibility, reprojection_error, camera_serials, excluded,
            start_frame, contact_frame):
    """Prints the numbers Step 10's manual-inspection checklist actually
    turns on, and returns them for plotting."""
    n_frames = uv.shape[1]
    drift_by_serial, peak_by_serial, reproj_by_serial, ratios = {}, {}, {}, []
    print(f"\nStatic window = frames [{start_frame}, {contact_frame}) "
          f"({contact_frame - start_frame} frames before first contact); "
          f"motion window = [{start_frame}, {n_frames})")
    print(f"{'camera':>14} {'tracked':>8} {'drift p50':>10} {'p95':>8} {'max':>8} "
          f"{'motion p50':>11} {'reproj p50':>11} {'p95':>8}")
    for ci, serial in enumerate(camera_serials):
        uv_cam = uv[:, :, ci, :]
        drift = max_displacement_px(uv_cam, start_frame, contact_frame)
        peak = max_displacement_px(uv_cam, start_frame, n_frames)
        drift_by_serial[serial] = drift
        peak_by_serial[serial] = peak
        err = reprojection_error[:, :, ci][visibility[:, :, ci]]
        err = err[np.isfinite(err)]
        reproj_by_serial[serial] = err
        tag = ' *excluded' if serial in excluded else ''
        print(f"{serial:>14} {int(np.isfinite(drift).sum()):>8} "
              f"{_pct(drift, 50):>10.2f} {_pct(drift, 95):>8.2f} {_pct(drift, 100):>8.2f} "
              f"{_pct(peak, 50):>11.2f} {_pct(err, 50):>11.2f} {_pct(err, 95):>8.2f}{tag}")
        for p in range(uv.shape[0]):
            ratios.extend(gap_jump_ratio(uv_cam[p], visibility[p, :, ci]))
    ratios = np.array(ratios, dtype=float)
    if ratios.size:
        print(f"\nPost-occlusion recovery over {ratios.size} bounded gaps "
              f"(1.0 = came back exactly where its own speed predicts):")
        print(f"  median {np.median(ratios):.2f}   p90 {_pct(ratios, 90):.2f}   "
              f"max {ratios.max():.2f}   >3x: {int((ratios > 3).sum())} "
              f"({100.0 * (ratios > 3).mean():.1f}%)")

    # Cross-view agreement on how much each point actually moved. A stable
    # track is not the same as a correct one -- see cross_view_motion_ratio.
    print("\nCross-view peak-motion agreement (this camera / the best other view, "
          "paired per point):")
    motion_ratio_by_serial = {}
    for serial in camera_serials:
        others = [peak_by_serial[s] for s in camera_serials if s != serial]
        r = cross_view_motion_ratio(peak_by_serial[serial], others)
        motion_ratio_by_serial[serial] = r
        finite = r[np.isfinite(r)]
        tag = ' *excluded' if serial in excluded else ''
        print(f"{serial:>14} {finite.size:>4} shared points   median {_pct(r, 50):.2f}   "
              f"p10 {_pct(r, 10):.2f}   p90 {_pct(r, 90):.2f}{tag}")
    return drift_by_serial, ratios, reproj_by_serial, peak_by_serial, motion_ratio_by_serial


def resolve_on_object_frame(explicit, start_frame, default=20):
    """Which frame the "what is under the tracked points" check should read.

    `explicit` wins when given. Otherwise `default` (20 -- the frame Step 1 segmented, and
    safely past the black/exposure-ramp opening frames, CLAUDE.md gotcha #9), unless tracking
    started later than that, in which case the first tracked frame is the only honest choice:
    before `start_frame` every track is NaN, so the check would read nothing and report an
    all-NaN median as int64-min garbage. Reached once `run_cotracker --trim-leading-still`
    began moving `start_frame` to 541 on the YellowToast take.
    """
    if explicit is not None:
        return int(explicit)
    return int(max(default, start_frame))


def report_on_object(session_dir, camera_serials, uv, frame, mask_dir, excluded):
    """Prints, per camera, what the image actually contains under the
    tracked points at `frame` -- the check that decides whether a camera's
    seeds landed on the object at all, without going through that camera's
    own (possibly wrong) calibration."""
    import run_cotracker as rc
    print(f"\nWhat is under the tracked points at frame {frame} "
          f"(calibration-independent -- reads the pixels themselves):")
    print(f"{'camera':>14} {'seeds':>6} {'HSV median':>18} {'in own SAM2 mask':>17} "
          f"{'mask covers':>12}")
    for ci, serial in enumerate(camera_serials):
        paths = rc.frame_paths_from_manifest(session_dir, serial)
        K, dist, K_opt = rc.load_calibration(serial)
        img = rc.undistort_bgr(cv2.imread(paths[int(frame)]), K, dist, K_opt)
        pixels = seed_pixels(uv[:, :, ci, :], frame, img.shape)
        hsv = seed_hsv_median(img, pixels)
        mask_path = os.path.join(mask_dir, f'{serial}_sam2_mask.png')
        if os.path.exists(mask_path):
            frac, fg = on_object_fraction(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE), pixels)
            mask_cols = f"{100 * frac:>16.0f}% {100 * fg:>11.0f}%"
        else:
            mask_cols = f"{'-':>17} {'-':>12}"
        tag = ' *excluded' if serial in excluded else ''
        print(f"{serial:>14} {len(pixels):>6} "
              f"{'H%3d S%3d V%3d' % tuple(hsv.astype(int)):>18} {mask_cols}{tag}")


def parse_args():
    parser = argparse.ArgumentParser(
        description='Step 10 QC: per-camera + 3-up overlay videos of the tracked points, '
                    'a contact sheet, and a quantitative drift/occlusion/reprojection report.')
    parser.add_argument('--session', default=DEFAULT_SESSION)
    parser.add_argument('--tracks', default=os.path.join('tracking', 'tracks_selected_100.h5'))
    parser.add_argument('--output-dir', default=os.path.join('logs', '20260903'))
    parser.add_argument('--prefix', default='step10_selected')
    parser.add_argument('--fps', type=float, default=DEFAULT_FPS)
    parser.add_argument('--trail-len', type=int, default=DEFAULT_TRAIL_LEN,
                        help='frames of motion trail behind each point (0 disables)')
    parser.add_argument('--contact-sheet-frames', type=int, default=6)
    parser.add_argument('--contact-key', default='contact_point_raw',
                        choices=('contact_point_raw', 'contact_point_snapped'),
                        help="Which of dataset.json's two contact-point conventions to draw "
                             "the magenta cross from. Default `_raw`, matching (and for the "
                             "same reason as) validate_tracks.py's own default: this "
                             "session's `_snapped` points are pinned ~36cm from the plush "
                             "because the export had no registered mesh to snap against.")
    parser.add_argument('--no-per-camera', action='store_true',
                        help='skip the three single-camera videos, render only the montage')
    parser.add_argument('--no-montage', action='store_true')
    parser.add_argument('--no-report', action='store_true')
    parser.add_argument('--mask-dir', default=os.path.join('scripts', 'scene_mesh', 'sam2_work'),
                        help="Where Step 1's per-camera `<serial>_sam2_mask.png` live; used "
                             "only for the on-object hit-rate column, skipped if absent.")
    parser.add_argument('--on-object-frame', type=int, default=None,
                        help='Frame to read the image content under the tracked points from. '
                             'Default: 20 (the frame Step 1 segmented, safely past the '
                             'black/exposure-ramp opening frames, CLAUDE.md gotcha #9), or '
                             "the tracks' own start_frame when tracking began later than "
                             'that -- before start_frame every track is NaN.')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    import validate_tracks as vt

    with h5py.File(args.tracks, 'r') as f:
        point_id = f['point_id'][:]
        uv = f['uv'][:]
        visibility = f['visibility'][:]
        camera_serials = [s.decode() for s in f['camera_serials'][:]]
        triangulation_valid = f['triangulation_valid'][:] if 'triangulation_valid' in f else None
        reprojection_error = f['reprojection_error'][:] if 'reprojection_error' in f else None
        excluded = [s.decode() if isinstance(s, bytes) else str(s)
                    for s in f.attrs.get('excluded_cameras', [])]
        start_frame = int(f.attrs.get('start_frame', 0))

    n_points = len(point_id)
    colors = {int(pid): point_id_color(int(pid), n_points) for pid in point_id}
    contact_flags, contact_points = vt.load_contact(
        os.path.join(args.session, 'dataset.json'), key=args.contact_key)
    contact_frame = vt.first_contact_frame(contact_flags)
    print(f"{args.tracks}: {n_points} points x {uv.shape[1]} frames x {len(camera_serials)} cameras"
          f"  (start_frame={start_frame}, first contact={contact_frame}, "
          f"excluded={excluded or 'none'})")

    contact_uv = {s: contact_pixels(args.session, s, contact_points) for s in camera_serials}
    notes = {s: 'EXCLUDED from triangulation/scoring' if s in excluded else ''
             for s in camera_serials}

    def frames_for(serial):
        ci = camera_serials.index(serial)
        return overlay_frames(args.session, serial, point_id, uv[:, :, ci, :],
                               visibility[:, :, ci], triangulation_valid, colors,
                               trail_len=args.trail_len, contact_uv=contact_uv[serial],
                               note=notes[serial])

    if not args.no_per_camera:
        for serial in camera_serials:
            path = os.path.join(args.output_dir, f'{args.prefix}_overlay_{serial}.mp4')
            n = write_video((frame for _, frame in frames_for(serial)), path, fps=args.fps)
            print(f"  wrote {path} ({n} frames)")

    if not args.no_montage:
        labels = [f"{s}{'  [EXCLUDED]' if s in excluded else ''}" for s in camera_serials]
        sheet_at = set(sample_frame_indices(uv.shape[1], args.contact_sheet_frames, start_frame))
        boxes = None
        stills, zoom_stills, montage_frames = [], [], []
        for group in zip(*[frames_for(s) for s in camera_serials]):
            t = group[0][0]
            if boxes is None:   # frame shape read from the data, never hardcoded
                boxes = {s: crop_box(uv[:, :, camera_serials.index(s), :],
                                     group[0][1].shape)
                         for s in camera_serials}
            frame = montage([f for _, f in group], labels=labels)
            if t in sheet_at:
                stills.append(frame)
                crops = []
                for (_, f), serial in zip(group, camera_serials):
                    x0, y0, x1, y1 = boxes[serial]
                    crops.append(resize_to_height(f[y0:y1, x0:x1], 300))
                zoom_stills.append(montage(crops, labels=labels))
            montage_frames.append(frame)
        path = os.path.join(args.output_dir, f'{args.prefix}_montage.mp4')
        n = write_video(montage_frames, path, fps=args.fps)
        print(f"  wrote {path} ({n} frames, {os.path.getsize(path) / 1e6:.1f} MB)")
        if stills:
            sheet_path = os.path.join(args.output_dir, f'{args.prefix}_contactsheet.png')
            # One montage row per still, half scale: a 6-row sheet of full-size
            # 3-up montages would be ~1932x2900 px, which no reviewer opens.
            half = [cv2.resize(s, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                    for s in stills]
            cv2.imwrite(sheet_path, contact_sheet(half, n_cols=1, separator=4))
            print(f"  wrote {sheet_path} ({len(stills)} stills)")
            zoom_path = os.path.join(args.output_dir, f'{args.prefix}_contactsheet_zoom.png')
            cv2.imwrite(zoom_path, contact_sheet(zoom_stills, n_cols=1, separator=4))
            print(f"  wrote {zoom_path} (same stills, cropped to each camera's own "
                  f"tracked-point bounding box)")

    if not args.no_report and reprojection_error is not None and contact_frame is not None:
        drift, ratios, _reproj, peak, _motion_ratio = report(
            uv, visibility, reprojection_error, camera_serials, excluded,
            start_frame, contact_frame)
        report_on_object(args.session, camera_serials, uv,
                         resolve_on_object_frame(args.on_object_frame, start_frame),
                         args.mask_dir, excluded)
        counts = visibility_counts_over_time(visibility)
        plot_path = os.path.join(args.output_dir, f'{args.prefix}_qc.png')
        plot_qc(drift, ratios, peak, counts, contact_flags, excluded,
                camera_serials, plot_path)
        print(f"\n  wrote {plot_path}")


if __name__ == '__main__':
    main()
