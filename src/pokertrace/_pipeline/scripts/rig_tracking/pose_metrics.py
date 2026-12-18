"""Phase 6 ("quantify pose jitter/noise", todo 2a) -- pure functions over a
recorded manifest.jsonl to characterize rig-pose noise before Phase 7 tries to
smooth it. Every function here takes already-parsed rows/arrays, not a file
path, so it can be tested with synthetic data (this file's own docstring
convention: `python3 scripts/rig_tracking/test_pose_metrics.py`, no pytest).

Three noise numbers matter for Phase 7:
  - translation_std_about_local_mean / rotation_deviation_std_deg: is the
    static-clip noise floor continuous jitter or something else?
  - jump_rate: what fraction of that jitter is discrete 180-degree-class
    flips (a different failure mode than continuous noise -- a smoother
    can average away the former but must explicitly un-flip the latter,
    Phase 7's "global flip repair").
  - inter_camera_disagreement: the only noise proxy available without
    ground truth -- how much do the 3 cameras' own raw per-camera estimates
    (Phase 2's `detections`) disagree with each other at the same instant.
"""
import json

import numpy as np

import extrinsics_fit as ef


def load_manifest_rows(path):
    """Read a manifest.jsonl into a list of plain dicts, one per row, in
    file order -- no interpretation of `rig_pose`/`detections` here, callers
    decide what they need (rig_pose_arrays, inter_camera_disagreement, etc.)."""
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def rig_pose_arrays(rows):
    """rows -> (translations Nx3, rotations list of 3x3, indices) for every
    row with a non-null `rig_pose`, in ascending index order. Rows with a
    null rig_pose are dropped here (see dropout_rate for counting them)."""
    translations = []
    rotations = []
    indices = []
    for row in rows:
        if row["rig_pose"] is None:
            continue
        indices.append(row["index"])
        rotations.append(np.asarray(row["rig_pose"]["R"], dtype=float))
        translations.append(np.asarray(row["rig_pose"]["t"], dtype=float))
    return np.array(translations), rotations, np.array(indices)


def _rolling_mean(values, window):
    """Centered rolling mean along axis 0, window clipped to the available
    neighbourhood at the edges (no NaN padding) -- `window=1` degenerates to
    each sample being its own "local mean" only in the trivial sense that a
    window of 1 can't detrend anything, so callers wanting a genuine global
    mean for a stationary clip should pass a window >= len(values)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    half = window // 2
    out = np.empty_like(values)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = values[lo:hi].mean(axis=0)
    return out


def translation_std_about_local_mean(translations, window=30):
    """Per-axis std of translation about a centered rolling-window mean of
    the given `window` size. A small window tracks slow drift/known-motion
    and leaves mostly noise in the residual; a window >= len(translations)
    degenerates to the plain global mean, appropriate for a static clip."""
    translations = np.asarray(translations, dtype=float)
    window = max(1, min(window, len(translations)))
    local_mean = _rolling_mean(translations, window)
    residual = translations - local_mean
    return residual.std(axis=0)


def rotation_deviation_std_deg(rotations, window=30):
    """Std (degrees) of each rotation's angular deviation from a local
    (windowed) chordal-mean rotation -- the rotation analogue of
    translation_std_about_local_mean. Uses extrinsics_fit.average_rotations
    for the local mean and rotation_angle_deg for the deviation, reusing the
    same primitives the rest of this codebase already relies on."""
    rotations = list(rotations)
    n = len(rotations)
    window = max(1, min(window, n))
    half = window // 2
    deviations = np.empty(n)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        local_mean = ef.average_rotations(rotations[lo:hi])
        deviations[i] = ef.rotation_angle_deg(local_mean.T @ rotations[i])
    return float(deviations.std())


def frame_to_frame_deltas(translations, rotations, indices):
    """(trans_deltas_m, rot_deltas_deg, num_gaps_skipped) computed only over
    index pairs exactly 1 apart -- a gap (missing rig_pose in between) spans
    more than one frame of real motion, not pure frame-to-frame noise, so
    it's excluded rather than silently averaged in. Same convention as
    quantify_pose_oscillation.consecutive_pose_deltas, reimplemented here as
    a pure function over already-loaded arrays (not a manifest path) so it
    composes with rig_pose_arrays and is independently unit-testable."""
    indices = list(indices)
    trans_deltas = []
    rot_deltas = []
    num_gaps_skipped = 0
    for i in range(len(indices) - 1):
        if indices[i + 1] - indices[i] != 1:
            num_gaps_skipped += 1
            continue
        trans_deltas.append(np.linalg.norm(
            np.asarray(translations[i + 1]) - np.asarray(translations[i])))
        rot_deltas.append(ef.rotation_angle_deg(
            np.asarray(rotations[i]).T @ np.asarray(rotations[i + 1])))
    return np.array(trans_deltas), np.array(rot_deltas), num_gaps_skipped


def jump_rate(rot_deltas_deg, threshold_deg=90.0):
    """(rate, num_flips). A single discrete flip (e.g. a 180-degree axis
    flip) shows up as a *contiguous run* of over-threshold deltas -- one on
    the way into the flipped frame, one on the way back out -- so flips are
    counted per contiguous run, not per over-threshold delta, or a single
    flip event would be double-counted. `rate` is num_flips / total deltas."""
    rot_deltas_deg = np.asarray(rot_deltas_deg, dtype=float)
    n = len(rot_deltas_deg)
    if n == 0:
        return 0.0, 0
    is_jump = rot_deltas_deg > threshold_deg
    num_flips = int(np.sum(np.diff(is_jump.astype(int)) == 1))
    if is_jump[0]:
        num_flips += 1
    return num_flips / n, num_flips


def dropout_rate(rows):
    """Fraction of rows whose `rig_pose` is null."""
    if not rows:
        return 0.0
    num_null = sum(1 for row in rows if row["rig_pose"] is None)
    return num_null / len(rows)


def inter_camera_disagreement(rows):
    """(trans_spread_m, rot_spread_deg), one entry per row that has >= 2
    cameras reporting a non-null `per_camera_rig_pose` in `detections` --
    rows with 0 or 1 such estimate are skipped (no disagreement to measure).
    Spread is the max pairwise distance/angle among that row's per-camera
    estimates -- the single best noise proxy available without ground
    truth, per the plan (Phase 2's raw `detections` is what makes this
    possible at all)."""
    trans_spreads = []
    rot_spreads = []
    for row in rows:
        poses = []
        for det in row["detections"].values():
            pose = det["per_camera_rig_pose"]
            if pose is not None:
                poses.append((np.asarray(pose["R"], dtype=float),
                              np.asarray(pose["t"], dtype=float)))
        if len(poses) < 2:
            continue
        max_trans = 0.0
        max_rot = 0.0
        for i in range(len(poses)):
            for j in range(i + 1, len(poses)):
                R_i, t_i = poses[i]
                R_j, t_j = poses[j]
                max_trans = max(max_trans, float(np.linalg.norm(t_i - t_j)))
                max_rot = max(max_rot, ef.rotation_angle_deg(R_i.T @ R_j))
        trans_spreads.append(max_trans)
        rot_spreads.append(max_rot)
    return np.array(trans_spreads), np.array(rot_spreads)


def reprojection_error_distribution(rows):
    """{serial: array of every reproj_err_px seen for that camera, across
    every tag and every row} -- the per-camera detection-quality picture,
    independent of whether that tag's estimate ended up in a fused pose."""
    dist = {}
    for row in rows:
        for serial, det in row["detections"].items():
            dist.setdefault(serial, [])
            for tag in det["tags"].values():
                dist[serial].append(tag["reproj_err_px"])
    return {serial: np.array(values) for serial, values in dist.items()}


def fit_line(translations):
    """(axis, point): best-fit 3D line through `translations` via SVD of the
    centered points -- `point` is the centroid, `axis` is the dominant
    direction (unit vector, sign arbitrary). Used to find the known-motion
    clip's slide direction so distance/straightness can be measured against
    it without assuming which world axis the rig was slid along."""
    translations = np.asarray(translations, dtype=float)
    point = translations.mean(axis=0)
    _, _, Vt = np.linalg.svd(translations - point, full_matrices=False)
    return Vt[0], point


def project_onto_line(translations, axis, point):
    """(proj_1d, perp_residual_m): signed distance of each point along
    `axis` from `point`, and its perpendicular (off-axis) distance --
    the known-motion clip's "distance travelled" and "straightness residual"
    checks, respectively."""
    translations = np.asarray(translations, dtype=float)
    axis = np.asarray(axis, dtype=float)
    centered = translations - point
    proj = centered @ axis
    perp = centered - np.outer(proj, axis)
    return proj, np.linalg.norm(perp, axis=1)


def zigzag_turning_points(values, min_amplitude):
    """Indices of alternating local extrema in a 1D signal whose swing (from
    the previous confirmed extreme) is at least `min_amplitude` -- the
    standard "zigzag" segmentation used to split a back-and-forth
    known-motion clip into individual legs while ignoring small-amplitude
    noise wiggles that aren't real direction reversals. Always includes
    index 0 and the last running-extreme index, so consecutive turning
    points bound every leg actually swept, including the trailing partial
    one at the end of the clip."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return np.array([], dtype=int)

    turning_idx = [0]
    direction = None  # None until the first swing >= min_amplitude confirms one
    min_idx = 0  # running min/max since the last confirmed turning point --
    max_idx = 0  # needed (not just a single running "ext_idx") while direction
                 # is still undetermined, since a gradual ramp's point-to-point
                 # deltas are individually far below min_amplitude and only the
                 # cumulative swing from the true extreme crosses the threshold.
    ext_idx = 0  # index of the running extreme, used once direction is known

    for i in range(1, n):
        if direction is None:
            if values[i] > values[max_idx]:
                max_idx = i
            if values[i] < values[min_idx]:
                min_idx = i
            if values[i] - values[min_idx] >= min_amplitude:
                direction = 1
                turning_idx[-1] = min_idx
                ext_idx = i
            elif values[max_idx] - values[i] >= min_amplitude:
                direction = -1
                turning_idx[-1] = max_idx
                ext_idx = i
            continue

        if direction == 1:
            if values[i] >= values[ext_idx]:
                ext_idx = i
            elif values[ext_idx] - values[i] >= min_amplitude:
                turning_idx.append(ext_idx)
                direction = -1
                ext_idx = i
        else:
            if values[i] <= values[ext_idx]:
                ext_idx = i
            elif values[i] - values[ext_idx] >= min_amplitude:
                turning_idx.append(ext_idx)
                direction = 1
                ext_idx = i

    if ext_idx != turning_idx[-1]:
        turning_idx.append(ext_idx)
    return np.array(turning_idx)


def translation_power_spectrum(translations, dt):
    """(freqs_hz, power) via a plain periodogram (|rfft|^2 / n) per axis --
    no scipy dependency, matching this package's existing numpy-only
    convention. Used to tell whether jitter is white noise (flat spectrum)
    or has a structured peak (drift/resonance), per the plan."""
    translations = np.asarray(translations, dtype=float)
    n = len(translations)
    freqs = np.fft.rfftfreq(n, d=dt)
    centered = translations - translations.mean(axis=0)
    spectrum = np.fft.rfft(centered, axis=0)
    power = (np.abs(spectrum) ** 2) / n
    return freqs, power


def cross_correlation_lag(signal_a, signal_b, max_lag):
    """(lag, correlation): the integer lag (samples, in [-max_lag, max_lag])
    that maximizes normalized cross-correlation between `signal_a` and
    `signal_b` -- positive lag means signal_b is DELAYED relative to
    signal_a, i.e. b[i] best matches a[i - lag]. Phase 7's lag metric: an
    offline (non-causal) smoother compared against the raw signal should show
    lag ~= 0, unlike an online (causal) filter, which necessarily lags.
    """
    a = np.asarray(signal_a, dtype=float) - np.mean(signal_a)
    b = np.asarray(signal_b, dtype=float) - np.mean(signal_b)
    n = len(a)
    best_lag, best_corr = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a_seg, b_seg = a[:n - lag], b[lag:]
        else:
            a_seg, b_seg = a[-lag:], b[:n + lag]
        if len(a_seg) < 2:
            continue
        denom = np.linalg.norm(a_seg) * np.linalg.norm(b_seg)
        corr = 0.0 if denom < 1e-12 else float(np.dot(a_seg, b_seg) / denom)
        if corr > best_corr:
            best_corr, best_lag = corr, lag
    return best_lag, best_corr
