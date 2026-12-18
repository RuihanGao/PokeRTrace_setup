"""Step 6: run CoTracker3 per camera, seeded from Step 5's `initial_uv`/
`initial_visibility` (`tracking/sample_points.h5`), and append raw
(pre-filter) tracks to `tracking/tracks_all_candidates.h5`.

One CoTracker3 pass per camera (not a single multi-view pass -- CoTracker3
tracks within a single video, it has no notion of multiple synchronized
cameras), reusing the same global `point_id` across all 3 cameras so Step 7
can join tracks by point_id/frame across cameras. Each camera's frames are
undistorted with the same `optimal_intrinsics` convention Step 5 projected
`initial_uv` against (see `sam2_multiview_segment.undistort_frame` /
`project_candidates.py`'s module docstring) -- getting this wrong would mean
the query pixel handed to CoTracker doesn't match the pixel Step 5 actually
computed.

Only points visible (per Step 5's ray-cast, at the rest pose) in a given
camera are queried in that camera; points never visible from a camera are
left as NaN/not-visible/0-confidence in that camera's slot rather than
seeding a query at a meaningless pixel.

**Tracking does not start at frame 0.** Each camera's first several frames
are pure black (mean exactly 0.0) followed by a short auto-exposure ramp;
seeding CoTracker3's queries there gave every point an appearance template
built from a black image, which made the tracks drift off the object
immediately (median 71px displacement-from-seed by frame 70 on provably
static footage). The video is trimmed to `[start_frame:]` and queries are
seeded on that first kept frame instead -- see `first_exposed_frame` for the
detection rule and the measured before/after numbers.

**Uses the streaming `CoTrackerOnlinePredictor` ("cotracker3_online"), not
the offline predictor.** The offline model (`cotracker3_offline`) processes
the whole T=227-frame video in one shot (its internal chunking is only over
the CNN feature-extraction step, not the transformer/correlation state) and
was verified on this repo's actual 8GB laptop GPU (RTX 4060 Laptop) to
CUDA-OOM at ~9GB needed -- confirmed independent of point count (the OOM
happens inside the per-frame CNN encoder, before query points are even
touched) and not fixable with `torch.autocast` (fp16) either, since
`InstanceNorm2d` (used by the CNN encoder) is kept in fp32 by autocast's
default policy, so the failing allocation is unchanged. The online
predictor is CoTracker3's own answer to exactly this: a sliding-window
(`window_len=16`, `step=8`) recurrent tracker with an internal state that
persists across windows (`model.init_video_online_processing()`), so memory
is bounded by one 16-frame window regardless of total video length --
confirmed to run all 3 cameras' full 227-frame videos on the same GPU.

Bypasses `CoTrackerOnlinePredictor.__call__` for the actual per-window
compute (keeping it only for the one-time priming call, which just records
`predictor.queries`/resets state and does no tracking) and calls
`predictor.model(..., is_online=True)` directly instead, replicating the
wrapper's own resize/rescale steps -- the wrapper fuses
`visibilities = visibilities * confidence` before returning, discarding the
separate confidence head this pipeline's `confidence[P,T,C]` schema needs.
"""
import argparse
import json
import os

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F

CALIB_DIR = os.environ.get("POKERTRACE_CALIB_DIR", os.path.join(os.path.dirname(__file__), '..', 'camera_calibration', 'data'))

# Matches CoTrackerOnlinePredictor.forward's own `thr = 0.6` for the online
# variant (the offline predictor instead uses 0.9 -- the two checkpoints are
# calibrated differently, so this isn't an arbitrary re-pick).
VISIBILITY_THRESHOLD = 0.6


def load_calibration(serial):
    """(K_raw, dist, K_opt) for `serial` -- same convention as
    `sam2_multiview_segment.undistort_frame` / `project_candidates.
    load_optimal_intrinsics` (duplicated locally rather than imported, same
    reasoning as `project_candidates.py`: avoid pulling in unrelated globals)."""
    with open(os.path.join(CALIB_DIR, f'calib_param_{serial}.json')) as f:
        calib = json.load(f)
    K = np.array([[calib['intrinsics']['fx'], 0.0, calib['intrinsics']['cx']],
                  [0.0, calib['intrinsics']['fy'], calib['intrinsics']['cy']],
                  [0.0, 0.0, 1.0]])
    dist = np.array([calib['distortion'][k] for k in
                      ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')])
    opt = calib['optimal_intrinsics']
    K_opt = np.array([[opt['fx'], 0.0, opt['cx']],
                       [0.0, opt['fy'], opt['cy']],
                       [0.0, 0.0, 1.0]])
    return K, dist, K_opt


def undistort_bgr(img_bgr, K, dist, K_opt):
    return cv2.undistort(img_bgr, K, dist, newCameraMatrix=K_opt)


def frame_paths_from_manifest(session_dir, serial):
    """Ordered (by manifest `index`, ascending) list of absolute
    `frames/<serial>/rgb_*.png` paths for one camera."""
    rows = []
    with open(os.path.join(session_dir, 'manifest.jsonl')) as f:
        for line in f:
            rows.append(json.loads(line))
    rows.sort(key=lambda r: r['index'])
    return [os.path.join(session_dir, r['image_paths'][serial]) for r in rows]


def build_video_rgb(frame_paths, K, dist, K_opt):
    """(T,H,W,3) uint8 RGB, undistorted per `load_calibration`'s K/dist/K_opt
    (CoTracker's own `read_video_from_path` uses imageio, which is RGB, so
    the BGR->RGB swap here matters -- frames are loaded with cv2, which is
    BGR)."""
    frames = []
    for path in frame_paths:
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            raise FileNotFoundError(path)
        rectified = undistort_bgr(img_bgr, K, dist, K_opt)
        frames.append(cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB))
    return np.stack(frames, axis=0)


def frame_mean_brightness(frame_paths):
    """(T,) mean grayscale value per frame, in `frame_paths` order.

    Read raw (no undistortion) -- this only feeds `first_exposed_frame`'s
    exposure-ramp detection, where a global mean is unaffected by the mild
    geometric remap undistortion applies."""
    means = np.empty(len(frame_paths), dtype=np.float64)
    for i, path in enumerate(frame_paths):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        means[i] = img.mean()
    return means


def first_exposed_frame(frame_means, rel_floor=0.95, rel_step=0.02, margin=2):
    """First frame index whose exposure has settled, given per-frame mean
    brightness.

    **Why this exists (root cause of the pre-poke track drift, found
    2026-09-02):** this session's cameras start with several *pure black*
    frames (mean exactly 0.0 -- 4 frames on `104122064031`, 5 on
    `104122064169`, 6 on `145522066514`) followed by a ~5-frame auto-exposure
    ramp. Seeding CoTracker3's queries on frame 0 hands the model a black
    image to build every point's appearance template from, so it has no real
    feature to lock onto and the tracks wander from the very first frame:
    measured median displacement-from-seed of 19px by frame 20 and 71px by
    frame 70 on `104122064031`, on footage where the scene is provably static
    (frame-to-frame mean abs difference ~2/255 over that whole window, and
    `dataset.json`'s `contact_flag` doesn't fire until frame 72). Re-seeding
    on a properly exposed frame drops that to a median of 0.11-0.14px.

    Two criteria, both relative to the video's median frame brightness (a
    robust stand-in for "settled" exposure, since the ramp is a small
    fraction of the session):
      1. `mean >= rel_floor * median` -- excludes the black frames and the
         steep part of the ramp.
      2. `|mean[i+1] - mean[i]| <= rel_step * median` -- excludes the tail of
         the ramp, where brightness is within a few percent of settled but
         still climbing. Criterion 1 alone lets those through.

    `margin` frames of slack are then added on top, clamped to stay in range.
    An all-black video (median 0) returns 0 rather than discarding every
    frame -- there is nothing to detect, and silently returning an empty
    video would be worse than tracking and failing visibly."""
    means = np.asarray(frame_means, dtype=np.float64)
    if means.size == 0:
        raise ValueError("frame_means is empty")
    reference = float(np.median(means))
    if reference <= 0.0:
        return 0
    bright_enough = means >= rel_floor * reference
    # a frame is "settled" if the step to its successor is small; the final
    # frame has no successor, so treat it as settled.
    settled = np.append(np.abs(np.diff(means)) <= rel_step * reference, True)
    good = bright_enough & settled
    start = int(np.argmax(good)) if good.any() else 0
    return int(min(start + margin, means.size - 1))


def common_start_frame(per_camera_start):
    """One shared start frame for all cameras: the latest per-camera value.

    The cameras' exposure ramps end on different frames, and a per-camera
    start would leave the `(P,T,C)` arrays' valid windows misaligned across
    the camera axis -- Step 7's ">=2 cameras visible at frame t"
    triangulation test would then silently see fewer cameras in the first few
    frames for no reason inherent to the data."""
    return int(max(per_camera_start.values()))


def leading_still_end(positions, valid, fps, window_s=2.0, tol_m=0.005,
                      min_still_s=5.0, depart_tol_m=0.020, min_depart_s=0.5,
                      max_end_frame=None):
    """Global frame index at which the first sustained hold-still period ends, or None.

    The poke protocol opens by holding the rig motionless off the object, purely so the
    exporter has a tactile force baseline (67 s of the 160 s YellowToast take). Those frames
    carry no deformation, cost GPU memory and wall-clock to track, and bury the approach.

    Detection is by *local* spread rather than by distance from a fixed reference: the
    operator picks the rig up and settles into position first, so a reference taken from the
    opening frames measures the settling, not the hold. For each frame, the spread of
    positions over the next `window_s` is computed; a frame is "still" when that stays under
    `tol_m`. The first run of still frames lasting at least `min_still_s` is the hold, and
    its end is where the rig departs toward the object.

    Measured on YellowToast_poke_20261102: the rig sits within +/-2.5 mm from t=4 s to
    t=61 s, then the approach displaces it ~130 mm, with first contact at 67.1 s. So a 5 mm
    tolerance separates hold from approach by a factor of ~25.

    `max_end_frame` bounds where the hold may END, and exists because the premise above --
    "the opening hold is the steadiest stretch of the take" -- is not always true. On
    YellowPuff (2026-11-09) the operator was instructed to keep the tip **in the air** for the
    whole 51 s baseline, so the rig was unsupported and never held within `tol_m` for
    `min_still_s`; meanwhile each poke hold had the tip **braced against the object** and was
    rock steady. The only still runs in the entire session were the five poke holds, and this
    function selected P3 -- which would have trimmed away P1, P2 and P3, violating PIPELINE's
    rule that frames between pokes are never trimmed. Taking the *first* run instead of the
    longest would not have helped: the first run was P1.

    Pass the first-contact frame from the force trace (`stage5_capture_gate.py` prints it) and
    no post-contact hold can be selected. A bound derived from an independent measurement is
    the fix here; retuning `tol_m` is not, because there is no tolerance at which a hand-held
    baseline is steadier than a braced press.

    Returns None when no hold is found, and also when the hold never ends (the whole session
    is still) -- there is nothing to trim toward, and cutting would be destructive.
    """
    positions = np.asarray(positions, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    idx = np.where(valid)[0]
    window = max(2, int(round(window_s * fps)))
    min_still = max(2, int(round(min_still_s * fps)))
    if len(idx) < window + 1:
        return None

    still = np.zeros(len(idx), dtype=bool)
    for k in range(len(idx) - window + 1):
        chunk = positions[idx[k:k + window]]
        still[k] = np.linalg.norm(chunk - np.median(chunk, axis=0), axis=1).max() <= tol_m

    # Longest still run, not the first. A single hand twitch mid-hold splits the run, and
    # taking the first piece ends the hold early: on YellowToast_poke_20261102 that returned
    # t=42.0 s when the rig in fact stayed put until t=61 s.
    best = None
    k = 0
    while k < len(still):
        if not still[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(still) and still[j + 1]:
            j += 1
        run_end = min(j + window - 1, len(idx) - 1)   # still[j] = window STARTING at j
        eligible = max_end_frame is None or idx[run_end] <= max_end_frame
        if eligible and (run_end - k + 1) >= min_still and (
                best is None or (run_end - k) > (best[1] - best[0])):
            best = (k, run_end)
        k = j + 1
    if best is None:
        return None

    # The hold ends where the rig leaves that resting place for good. Judged against the
    # run's own reference position with a much looser tolerance than the stillness test, so
    # tremor cannot end the hold but the approach (~130 mm on this take) certainly does.
    ref = np.median(positions[idx[best[0]:best[1] + 1]], axis=0)
    away = np.linalg.norm(positions[idx] - ref, axis=1) > depart_tol_m
    min_depart = max(1, int(round(min_depart_s * fps)))
    for k in range(best[1], len(idx) - min_depart + 1):
        if away[k:k + min_depart].all():
            return int(idx[k])
    return None          # never departs -- nothing to trim toward


def trimmed_start_frame(positions, valid, fps, keep_s, exposure_start,
                        window_s=2.0, tol_m=0.005, min_still_s=5.0,
                        depart_tol_m=0.020, min_depart_s=0.5,
                        first_contact_frame=None):
    """Where to start the tracked video: `keep_s` before the hold ends, never earlier than
    `exposure_start`.

    Keeping a lead-in is the point -- it leaves a clear approach phase visible before first
    contact instead of opening mid-press. The `exposure_start` floor preserves Known Issue 9:
    seeding a query on an unexposed frame builds every point's appearance template from a
    black image.

    `first_contact_frame` (from the force trace) does two things, and it is the difference
    between trimming the baseline and trimming real pokes:

    * it bounds the stillness search, so no post-contact hold can be mistaken for the
      opening one (see `leading_still_end`);
    * it provides the fallback when the baseline was never still enough to detect -- the
      baseline provably ends at first contact whether or not the operator held the rig
      steady, so `first_contact_frame - keep_s` is the right cut even with no hold found.

    With `first_contact_frame=None` the behaviour is exactly as before: no bound, and no trim
    when no hold is found.
    """
    end = leading_still_end(positions, valid, fps, window_s, tol_m, min_still_s,
                            depart_tol_m, min_depart_s,
                            max_end_frame=first_contact_frame)
    if end is None:
        if first_contact_frame is None:
            return int(exposure_start)
        end = int(first_contact_frame)
    return int(max(exposure_start, end - int(round(keep_s * fps))))


def build_queries_for_camera(initial_uv, initial_visibility, camera_index, query_frame=0):
    """`point_ids` (K,) into the global 0..P-1 point array, plus `queries`
    (K,3) rows of `(query_frame, u, v)`, for exactly the points visible in
    camera `camera_index` at Step 5's rest pose
    (`initial_visibility[:, camera_index]`). Points not visible in this
    camera are simply omitted -- there is no meaningful pixel to seed a
    query at."""
    visible = initial_visibility[:, camera_index]
    point_ids = np.where(visible)[0]
    uv = initial_uv[point_ids, camera_index, :]
    queries = np.concatenate(
        [np.full((len(point_ids), 1), float(query_frame)), uv], axis=1)
    return point_ids, queries


def online_step_windows(n_frames, step):
    """The exact chunk-boundary schedule `online_demo.py` (upstream) uses to
    drive `CoTrackerOnlinePredictor`: trigger points at every multiple of
    `step` less than `n_frames` (each covering the most recent `2*step`
    frames), plus one final tail window covering whatever's left so every
    frame gets covered even when `n_frames` isn't a multiple of `step`.
    Returns a list of `(start, end)` frame index pairs, in call order."""
    windows = []
    for i in range(step, n_frames, step):
        windows.append((max(0, i - step * 2), i))
    tail_len = min(n_frames, ((n_frames - 1) % step) + step + 1)
    windows.append((n_frames - tail_len, n_frames))
    return windows


def _run_online_window(predictor, chunk, device):
    """One non-priming `CoTrackerOnlinePredictor` step, reimplemented from
    `CoTrackerOnlinePredictor.forward`'s non-priming branch (resize to
    `predictor.interp_shape`, call `predictor.model(..., is_online=True)`,
    rescale back) -- but keeping `visibility`/`confidence` separate instead
    of the wrapper's `visibilities = visibilities * confidence` fusion.
    `predictor.model`'s internal recurrent state means each call's returned
    tensors already cover every frame processed so far (T grows by `step`
    each call), not just this call's local window -- so the final call's
    return is the complete per-camera result, matching how `online_demo.py`
    only uses the last call's output."""
    B, T, C, H, W = chunk.shape
    interp_shape = predictor.interp_shape
    resized = chunk.reshape(B * T, C, H, W)
    resized = F.interpolate(resized, tuple(interp_shape), mode='bilinear', align_corners=True)
    resized = resized.reshape(B, T, C, interp_shape[0], interp_shape[1])
    with torch.no_grad():
        tracks, visibility, confidence, _ = predictor.model(
            video=resized, queries=predictor.queries, iters=6, is_online=True)
    tracks = tracks * tracks.new_tensor(
        [(W - 1) / (interp_shape[1] - 1), (H - 1) / (interp_shape[0] - 1)])
    if predictor.support_grid_size > 0:
        n = predictor.N
        tracks = tracks[:, :, :n]
        visibility = visibility[:, :, :n]
        confidence = confidence[:, :, :n]
    return tracks, visibility, confidence


def track_camera(predictor, video_rgb, queries, device):
    """Run CoTracker3 (streaming/online variant) on one camera's full video,
    seeded with `queries` (K,3) rows of `(query_frame, u, v)` in the video's
    original pixel coordinates.

    `video_rgb`: (T,H,W,3) uint8 RGB. Returns
    `(tracks (T,K,2) float64, visibility (T,K) bool, confidence (T,K) float64)`.
    """
    # The full video stays on the CPU; only the current window is moved to the device.
    # The online predictor's *working* memory is bounded by one 16-frame window, but
    # materialising the whole (1,T,3,H,W) float tensor on the GPU is not bounded at all:
    # at 640x480 that is ~3.7 MB per frame, so a 1486-frame session wants ~5.5 GB of VRAM
    # before a single frame is tracked. c11's 1149 frames (~4.2 GB) fit on this 8 GB card
    # and YellowToast's 1486 did not -- it OOMed in the feature net on the first window.
    # Per-window transfer costs ~59 MB of traffic per step and changes no numerics.
    video = torch.from_numpy(video_rgb).permute(0, 3, 1, 2)[None].float()
    q = torch.from_numpy(np.asarray(queries, dtype=np.float32))[None].to(device)
    n_frames = video.shape[1]
    step = predictor.step

    windows = online_step_windows(n_frames, step)
    # first call is always the priming call (see online_demo.py): it only
    # records predictor.queries (rescaled + support grid) and resets the
    # model's recurrent state -- no tracking happens yet, so its window's
    # content is irrelevant (CoTrackerOnlinePredictor.forward unpacks the
    # chunk's shape but doesn't otherwise read it on this branch).
    start, end = windows[0]
    predictor(video[:, start:end].to(device), is_first_step=True, queries=q,
              add_support_grid=True)

    result = None
    for start, end in windows[1:]:
        result = _run_online_window(predictor, video[:, start:end].to(device), device)
    tracks, visibility, confidence = result

    return (tracks[0].detach().cpu().double().numpy(),
            (visibility[0] > VISIBILITY_THRESHOLD).detach().cpu().numpy(),
            confidence[0].detach().cpu().double().numpy())


def scatter_into_global(point_ids, n_points, n_frames, tracks, visibility,
                        confidence, start_frame=0):
    """Places one camera's sparse (K,...) tracker output into full
    `(n_points, n_frames, ...)` arrays -- NaN/False/0.0 for points never
    queried in this camera (not visible at the rest pose per Step 5).

    `start_frame > 0` means the video handed to the tracker had its leading
    unexposed frames trimmed (see `first_exposed_frame`), so `tracks` covers
    global frames `start_frame..n_frames-1` only; the trimmed-off frames stay
    NaN/not-visible instead of being shifted onto frame 0."""
    n_tracked = n_frames - start_frame
    if tracks.shape[0] != n_tracked:
        raise ValueError(
            f"tracks has {tracks.shape[0]} frames, expected "
            f"{n_tracked} (= n_frames {n_frames} - start_frame {start_frame})")
    uv_full = np.full((n_points, n_frames, 2), np.nan, dtype=np.float64)
    vis_full = np.zeros((n_points, n_frames), dtype=bool)
    conf_full = np.zeros((n_points, n_frames), dtype=np.float64)
    sl = slice(start_frame, n_frames)
    uv_full[point_ids, sl, :] = tracks.transpose(1, 0, 2)
    vis_full[point_ids, sl] = visibility.T
    conf_full[point_ids, sl] = confidence.T
    return uv_full, vis_full, conf_full


def filter_excluded_cameras(camera_serials, exclude):
    """`camera_serials` with any serial in `exclude` removed, order
    preserved. Used to test whether a given camera's tracks influence
    another camera's -- they shouldn't, since each camera is tracked as a
    fully independent CoTracker3 video/predictor-state pass (see module
    docstring), with no cross-camera fusion happening inside this script at
    all."""
    exclude = set(exclude)
    return [s for s in camera_serials if s not in exclude]


def load_predictor(device):
    checkpoint = os.environ.get('POKERTRACE_COTRACKER_CHECKPOINT')
    if checkpoint:
        from cotracker.predictor import CoTrackerOnlinePredictor
        return CoTrackerOnlinePredictor(checkpoint=checkpoint).to(device).eval()
    predictor = torch.hub.load('facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d', 'cotracker3_online',
                                trust_repo=True)
    return predictor.to(device).eval()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 6: run CoTracker3 per camera, seeded from Step 5's "
                    "initial_uv/initial_visibility.")
    parser.add_argument('--session', default=os.path.join(
        'scripts', 'rig_tracking', 'data',
        'c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed'))
    parser.add_argument('--sample-points', default=os.path.join('tracking', 'sample_points.h5'))
    parser.add_argument('--output', default=os.path.join('tracking', 'tracks_all_candidates.h5'))
    parser.add_argument('--exclude-cameras', nargs='*', default=[],
                         help="Camera serial(s) to skip entirely (diagnostic use -- e.g. testing "
                              "whether a known-unreliable camera's own tracks are influencing "
                              "another camera's, which architecturally they cannot: each camera "
                              "is tracked as a fully independent CoTracker3 pass).")
    parser.add_argument('--start-frame', type=int, default=None,
                         help="Global frame index to start tracking at; also the frame the "
                              "queries are seeded on (the video is trimmed to [start:], so "
                              "the seed frame is the tracker's own frame 0 -- the online "
                              "predictor tracks strictly forward from its query frame). "
                              "Default: auto-detected per camera via first_exposed_frame() "
                              "and shared across cameras via common_start_frame(), which "
                              "skips this session's leading pure-black + exposure-ramp "
                              "frames. Must stay inside the rest-pose hold that Step 5's "
                              "initial_uv was projected against (contact_flag first fires at "
                              "frame 72 in the V1 session), since initial_uv assumes the "
                              "undeformed mesh.")
    parser.add_argument('--trim-leading-still', default=None, type=float,
                         metavar='SECONDS',
                         help="Trim the opening hold-still window (the tactile force "
                              "baseline -- 67 s of the 160 s YellowToast take), keeping this "
                              "many seconds of it so the approach phase stays visible. "
                              "Frames BETWEEN pokes are never trimmed. Ignored when "
                              "--start-frame is given explicitly; the exposure-settling "
                              "floor still applies (Known Issue 9). Off by default.")
    parser.add_argument('--first-contact-s', default=None, type=float,
                         metavar='SECONDS',
                         help="Seconds from session start to first contact, as printed by "
                              "stage5_capture_gate.py. Strongly recommended alongside "
                              "--trim-leading-still: the opening baseline is NOT always the "
                              "steadiest part of a take (if the operator holds the rig in the "
                              "air it is the least steady, while each braced poke hold is "
                              "rock solid), and without this bound the stillness heuristic "
                              "picked a poke hold on YellowPuff 2026-11-09 and would have "
                              "trimmed away three of five pokes. Bounds the search so no "
                              "post-contact hold can be selected, and supplies the cut point "
                              "directly when the baseline was never still enough to detect.")
    parser.add_argument('--exposure-margin', type=int, default=2,
                         help="Extra frames of slack added past the auto-detected settled-"
                              "exposure frame. Ignored when --start-frame is given.")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def main():
    args = parse_args()

    with h5py.File(args.sample_points, 'r') as f:
        initial_uv = f['initial_uv'][:]
        initial_visibility = f['initial_visibility'][:]
        camera_serials = [s.decode() for s in f['camera_serials'][:]]
        point_id = f['point_id'][:]
    n_points = len(point_id)

    kept_serials = filter_excluded_cameras(camera_serials, args.exclude_cameras)
    if args.exclude_cameras:
        print(f"Excluding {args.exclude_cameras} -- tracking {kept_serials} only")
    # original_index maps each kept serial back to its column in
    # initial_uv/initial_visibility (which are indexed by sample_points.h5's
    # full, unfiltered camera_serials order) -- NOT the enumerate index over
    # kept_serials, which would silently mis-index once a camera is excluded.
    original_index = {s: i for i, s in enumerate(camera_serials)}
    camera_serials = kept_serials

    paths_by_serial = {}
    n_frames = None
    for serial in camera_serials:
        frame_paths = frame_paths_from_manifest(args.session, serial)
        if n_frames is None:
            n_frames = len(frame_paths)
        elif len(frame_paths) != n_frames:
            raise ValueError(f"{serial} has {len(frame_paths)} frames, expected {n_frames}")
        paths_by_serial[serial] = frame_paths

    if args.start_frame is None:
        per_camera = {s: first_exposed_frame(frame_mean_brightness(p),
                                              margin=args.exposure_margin)
                       for s, p in paths_by_serial.items()}
        start_frame = common_start_frame(per_camera)
        print("Auto-detected settled-exposure start frame per camera: "
              + ", ".join(f"{s}={i}" for s, i in per_camera.items())
              + f" -> using {start_frame} for all cameras")
    else:
        start_frame = args.start_frame
        print(f"Using explicit --start-frame {start_frame}")

    if args.trim_leading_still is not None and args.start_frame is None:
        rows = [json.loads(l) for l in
                open(os.path.join(args.session, 'manifest.jsonl')) if l.strip()]
        times = np.array([r['t'] for r in rows], dtype=float)
        fps = (len(rows) - 1) / (times[-1] - times[0]) if len(rows) > 1 else 10.0
        positions = np.full((len(rows), 3), np.nan)
        for i, row in enumerate(rows):
            pose = row.get('rig_pose_joint') or row.get('rig_pose')
            if pose:
                positions[i] = np.asarray(pose['t'], dtype=float).ravel()
        valid = np.isfinite(positions).all(axis=1)
        contact_frame = None
        if args.first_contact_s is not None:
            contact_frame = int(np.searchsorted(times - times[0], args.first_contact_s))
            print(f"First contact at t={args.first_contact_s:.1f}s -> frame "
                  f"{contact_frame}; the hold-still search is bounded to end at or before it")
        hold_end = leading_still_end(positions, valid, fps, max_end_frame=contact_frame)
        trimmed = trimmed_start_frame(positions, valid, fps,
                                      keep_s=args.trim_leading_still,
                                      exposure_start=start_frame,
                                      first_contact_frame=contact_frame)
        if trimmed > start_frame:
            if hold_end is None:
                print(f"No hold-still window detected before first contact (a rig held in "
                      f"the air never settles within tolerance); cutting from the measured "
                      f"contact frame instead, keeping {args.trim_leading_still:.1f}s of "
                      f"lead-in -> starting at frame {trimmed} instead of {start_frame} "
                      f"({trimmed - start_frame} frames / "
                      f"{times[trimmed] - times[start_frame]:.1f}s trimmed)")
            else:
                print(f"Leading hold-still ends at frame {hold_end} "
                      f"(t={times[hold_end] - times[0]:.1f}s); keeping "
                      f"{args.trim_leading_still:.1f}s of lead-in -> starting at frame "
                      f"{trimmed} instead of {start_frame} "
                      f"({trimmed - start_frame} frames / "
                      f"{times[trimmed] - times[start_frame]:.1f}s trimmed)")
            start_frame = trimmed
        else:
            print("Leading hold-still trim requested but nothing to trim "
                  f"(hold_end={hold_end}, exposure start={start_frame})")
        if contact_frame is not None and start_frame >= contact_frame:
            raise ValueError(
                f"start_frame {start_frame} is at or after first contact "
                f"(frame {contact_frame}); that would open mid-press and the queries would "
                f"be seeded on an already-deformed object, which initial_uv does not assume. "
                f"Reduce --trim-leading-still or check --first-contact-s.")

    if not 0 <= start_frame < n_frames:
        raise ValueError(f"start_frame {start_frame} outside [0, {n_frames})")

    print(f"Loading CoTracker3 (online/streaming) onto {args.device}...")
    predictor = load_predictor(args.device)

    uv_all, vis_all, conf_all = [], [], []
    for serial in camera_serials:
        frame_paths = paths_by_serial[serial][start_frame:]
        K, dist, K_opt = load_calibration(serial)
        video = build_video_rgb(frame_paths, K, dist, K_opt)

        # query_frame=0 is the *tracker-local* frame index, which is global
        # frame `start_frame` -- the online predictor tracks strictly forward
        # from its query frame, so the seed frame has to be the video's first.
        point_ids, queries = build_queries_for_camera(
            initial_uv, initial_visibility, original_index[serial], query_frame=0)
        print(f"  {serial}: tracking {len(point_ids)}/{n_points} points over "
              f"{len(frame_paths)} frames (global {start_frame}..{n_frames - 1})...")
        tracks, visibility, confidence = track_camera(predictor, video, queries, args.device)

        uv_full, vis_full, conf_full = scatter_into_global(
            point_ids, n_points, n_frames, tracks, visibility, confidence,
            start_frame=start_frame)
        uv_all.append(uv_full)
        vis_all.append(vis_full)
        conf_all.append(conf_full)

    uv = np.stack(uv_all, axis=2)            # (P,T,C,2)
    visibility = np.stack(vis_all, axis=2)   # (P,T,C)
    confidence = np.stack(conf_all, axis=2)  # (P,T,C)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with h5py.File(args.output, 'w') as f:
        f.create_dataset('point_id', data=point_id)
        f.create_dataset('uv', data=uv)
        f.create_dataset('visibility', data=visibility)
        f.create_dataset('confidence', data=confidence)
        f.create_dataset('camera_serials', data=np.array(camera_serials, dtype='S'))
        # query_frame == start_frame by construction (see the loop above):
        # the seed frame is always the first tracked frame. Both are written
        # so downstream steps that need "the reference/rest frame" (Step 8's
        # X_j^0) don't have to assume it's frame 0 -- frames before
        # start_frame are deliberately NaN/not-visible.
        f.attrs['query_frame'] = start_frame
        f.attrs['start_frame'] = start_frame
        f.attrs['sample_points'] = args.sample_points
        f.attrs['session'] = args.session
    print(f"Wrote uv/visibility/confidence ({n_points} points x {n_frames} frames x "
          f"{len(camera_serials)} cameras, tracked from frame {start_frame}) "
          f"to {args.output}")


if __name__ == '__main__':
    main()
