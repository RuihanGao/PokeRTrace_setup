"""Assemble the shareable data package for the sparse plush-tracking dataset.

Produces the source spec's `dataset/` layout
(`_doc/plush_segmentation_infilling_sparse_tracking_plan.md`, section 1) under
`data/packages/<name>/`:

    README.md
    calibration/{cameras.json, world_frame.json}
    scene/{plush_template_world.obj, table_plane.json, anchor_region.json,
           observed_surface_mask.npy}
    rig/{rig_mesh.stl, rig_pose.csv, force.csv}
    videos/{<serial>.mp4, timestamps.csv}
    tracking/{sample_points.h5, tracks_all_candidates.h5, tracks_selected_100.h5,
              motion_scores.h5, overlays/}

Four decisions this script makes, all of which a consumer would otherwise have
to guess at (and all of which are stated again in the generated README):

1. **`145522066514` is dropped from every tracking array, not down-weighted.**
   Step 10 measured its tracked pixels at ~1/7th the colour saturation of the
   other two cameras' -- they sit on the pale table, not the saturated-brown
   plush. Its *stability* (0.46 px pre-contact drift) and its reprojection
   error (sub-pixel) both look fine, because a track parked on a static table
   beside the object is perfectly self-consistent; neither can detect this.
   Its calibration and its video still ship, flagged, since those are raw
   observations -- only the tracks are wrong.

2. **The videos ship undistorted (rectified), matching the tracks.** Every
   `uv` in the tracking arrays is in rectified pixels produced by
   `cv2.undistort(img, K_raw, dist, newCameraMatrix=K_opt)`, so the package
   ships that same rectification and `K_undistorted` (= `optimal_intrinsics`)
   alongside. Shipping raw video with rectified `uv` would put every overlay a
   few pixels off with no error anywhere.

3. **Forces use the `force_on_object_*` convention** (plan constraint #2) --
   the force applied *onto the object*, which is what a deformation solver
   needs. The opposite (sensor-reaction) convention also exists in
   `dataset.json` and is named in the README rather than silently collapsed.
   Contact points use `contact_point_raw`: this session's
   `contact_point_snapped` is pinned to one distant location because the
   export had no registered mesh to snap against.

4. **CSV rows are per *frame*, not per *valid sample*.** The rig is only
   tracked in 184/227 frames; emitting only the posed rows would make CSV row
   N stop meaning frame N and silently misalign the poses against the
   tracking arrays. Missing values are NaN -- never 0, which is a valid
   translation and would average into a plausible wrong answer.

Run (needs h5py, so the sam2 venv, not the system python):
    ~/.sam2_venv/bin/python scripts/sparse_tracking/build_package.py
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_SESSION = os.path.join(
    REPO_ROOT, 'scripts', 'rig_tracking', 'data',
    'c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed')
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, 'data', 'packages', 'c9_poke_v1')
DEFAULT_TRACKING_DIR = os.path.join(REPO_ROOT, 'tracking')
DEFAULT_MESH_DIR = os.path.join(REPO_ROOT, 'data', 'meshes',
                                '20260819_GingerBreadOctopus_01')
DEFAULT_OVERLAY_DIR = os.path.join(REPO_ROOT, 'logs', '20260903')
CALIB_DIR = os.environ.get("POKERTRACE_CALIB_DIR", os.path.join(REPO_ROOT, 'scripts', 'camera_calibration', 'data'))
RIG_MESH = os.path.join(REPO_ROOT, '3Dprinting', 'april_tags_support.stl')

DEFAULT_FORCE_KEY = 'force_on_object_world_calibrated'
DEFAULT_CONTACT_KEY = 'contact_point_raw'
DISTORTION_MODEL = 'OpenCV rational (k1,k2,p1,p2,k3,k4,k5,k6)'
TRAIL_LEN = 12

# Which axis of each tracking array is the camera axis. Explicit rather than
# inferred from a shape match: with 3 cameras and 3 spatial components, an
# `xyz_triangulated` (P,T,3) would be indistinguishable from a per-camera
# array by shape alone, and dropping its z column would be silent corruption.
CAMERA_AXIS = {
    'uv': 2,
    'visibility': 2,
    'confidence': 2,
    'reprojection_error': 2,
}

MIN_POKE_RUN_FRAMES = 3


def count_poke_events(flags, min_run=MIN_POKE_RUN_FRAMES):
    """Number of distinct pokes, from contiguous runs of `contact_flag`.

    A minimum run length is required because the flag flickers: the 2026-10-11
    session's runs are [181, 139, **2**, 140, 112, 148] -- five real pokes plus
    one 2-frame blip, which a naive rising-edge count reports as six. The
    README states this number to collaborators, so an off-by-one there is a
    false claim about the data. 3 frames is ~0.33 s at this session's ~9.2 Hz,
    far below the shortest real poke (112 frames) and above any flicker seen.
    """
    runs = []
    n = 0
    for v in list(flags) + [False]:
        if v:
            n += 1
        else:
            if n:
                runs.append(n)
            n = 0
    return sum(1 for r in runs if r >= min_run)


EXCLUDED_CAMERA_NOTE = (
    'Excluded from all tracking arrays (2026-09-03). Its CoTracker3 tracks sit on '
    'the pale wood table, not on the saturated-brown plush: seed-pixel HSV median '
    'saturation 22, vs 148 and 160 for the other two cameras. Note that neither of '
    'the obvious tests detects this -- its pre-contact drift is 0.46 px (sub-pixel, '
    'comparable to the good cameras) and its reprojection error is sub-pixel too, '
    'because both are self-consistent for a track parked on a static table. Its '
    'calibration and video are still shipped here; only its tracks are unusable. '
    'Root cause is the unresolved extrinsics ceiling for this camera (159.9 px '
    'joint-BA reprojection RMSE vs 2.3-2.6 px for the other two).'
)


# --------------------------------------------------------------- rotations

def quaternion_from_matrix(R):
    """Unit quaternion as [x, y, z, w] -- the same order tf.transformations
    uses everywhere else in this repo (rig_kalman.py), so the package reads
    the way the existing consumers expect."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(np.asarray(R, dtype=float)).as_quat()


def matrix_from_quaternion(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.asarray(q, dtype=float)).as_matrix()


# ------------------------------------------------------------ CSV builders

def rig_pose_rows(frames):
    """(frame, timestamp, tx, ty, tz, qx, qy, qz, qw) per frame.

    One row per frame including the unposed ones (NaN), see decision 4 in the
    module docstring."""
    rows = []
    for i, frame in enumerate(frames):
        pose = frame.get('T_world_rig')
        if pose is None:
            rows.append((i, frame['t']) + (np.nan,) * 7)
            continue
        t = np.asarray(pose['t'], dtype=float)
        q = quaternion_from_matrix(pose['R'])
        rows.append((i, frame['t'], t[0], t[1], t[2], q[0], q[1], q[2], q[3]))
    return rows


def force_rows(frames, force_key=DEFAULT_FORCE_KEY, contact_key=DEFAULT_CONTACT_KEY):
    """(frame, timestamp, fx, fy, fz, contact_flag, cx, cy, cz) per frame.

    `contact_flag` and a solved contact point are independent -- a flagged frame
    may legitimately carry NaN coordinates (C9: 138 flagged, 127 with a point).
    The README reports this session's own counts, never these."""
    rows = []
    for i, frame in enumerate(frames):
        force = frame.get(force_key)
        f = np.asarray(force, dtype=float) if force is not None else np.full(3, np.nan)
        point = frame.get(contact_key)
        c = np.asarray(point, dtype=float) if point is not None else np.full(3, np.nan)
        rows.append((i, frame['t'], f[0], f[1], f[2],
                     int(bool(frame.get('contact_flag'))), c[0], c[1], c[2]))
    return rows


def timestamps_rows(frames):
    """(frame, timestamp, t_relative) -- absolute time preserved as captured,
    plus a zero-based one so a consumer can seek the mp4 without subtracting
    a 10-digit epoch by hand."""
    t0 = frames[0]['t']
    return [(i, frame['t'], frame['t'] - t0) for i, frame in enumerate(frames)]


def csv_cell(v):
    """One CSV cell: NaN -> blank, float -> a full-precision plain literal.

    `float(v)` before `repr` is load-bearing, not defensive. `np.float64`
    subclasses `float`, so it reaches this branch, and numpy 2 renders its
    scalar repr as `np.float64(0.5)` -- which is not a number any reader can
    parse. That shipped: c10_poke_v1 was built with the numpy-2 venv and put
    `np.float64(...)` in all 956 posed rows of rig_pose.csv and force.csv,
    and the archived C9 delivery also contains these strings (verified 2026-10-11). numpy ints have the same repr
    change, so they are coerced too.
    """
    if isinstance(v, (float, np.floating)):
        return '' if np.isnan(v) else repr(float(v))
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(int(v))
    return v


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            writer.writerow([csv_cell(v) for v in row])


# ------------------------------------------------------- camera exclusion

def drop_cameras(arrays, serials, drop):
    """Remove `drop`'s columns from every array that has a camera axis.

    Returns (new_arrays, new_serials). Raises rather than no-opping on a
    serial that is not present -- a typo must not silently ship the excluded
    camera's table-tracking pixels into the deliverable."""
    serials = list(serials)
    drop = list(drop)
    missing = [s for s in drop if s not in serials]
    if missing:
        raise ValueError(f"cannot drop camera(s) not in this file: {missing} "
                         f"(present: {serials})")
    keep_idx = [i for i, s in enumerate(serials) if s not in drop]
    if not keep_idx:
        raise ValueError('dropping every camera would leave no tracks at all')

    out = {}
    for name, value in arrays.items():
        if name == 'camera_serials':
            out[name] = np.array([serials[i].encode() for i in keep_idx])
        elif name in CAMERA_AXIS:
            out[name] = np.take(value, keep_idx, axis=CAMERA_AXIS[name])
        else:
            out[name] = value
    return out, [serials[i] for i in keep_idx]


# ------------------------------------------------------- calibration JSON

DISTORTION_KEYS = ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')


def load_calibration(serial, calib_dir=CALIB_DIR):
    """(K_raw, dist, K_opt, roi) from `calib_param_<serial>.json`.

    Duplicated from `run_cotracker.load_calibration` rather than imported, for
    the reason that module already gives for duplicating it from
    `project_candidates`: importing it drags torch (and a GPU init) into a
    script that only needs to copy files. The **coefficient order matters** --
    OpenCV's rational model wants (k1,k2,p1,p2,k3,k4,k5,k6), not the JSON's own
    key order -- so this must stay pinned to the same tuple the tracks were
    rectified with, or the packaged video would be undistorted differently
    from the pixels the `uv` coordinates refer to."""
    with open(os.path.join(calib_dir, f'calib_param_{serial}.json')) as fh:
        calib = json.load(fh)
    intr = calib['intrinsics']
    K = np.array([[intr['fx'], 0.0, intr['cx']],
                  [0.0, intr['fy'], intr['cy']],
                  [0.0, 0.0, 1.0]])
    dist = np.array([calib['distortion'][k] for k in DISTORTION_KEYS])
    opt = calib['optimal_intrinsics']
    K_opt = np.array([[opt['fx'], 0.0, opt['cx']],
                      [0.0, opt['fy'], opt['cy']],
                      [0.0, 0.0, 1.0]])
    return K, dist, K_opt, calib.get('roi', {})


def camera_entry(serial, R_world_cam, t_world_cam, K_raw, dist, K_opt,
                 image_size, excluded, roi=None):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R_world_cam, dtype=float)
    T[:3, 3] = np.asarray(t_world_cam, dtype=float)
    return {
        'serial': serial,
        'T_world_from_cam': T.tolist(),
        'image_size': list(image_size),
        'K_undistorted': np.asarray(K_opt, dtype=float).tolist(),
        'K_raw': np.asarray(K_raw, dtype=float).tolist(),
        'distortion_model': DISTORTION_MODEL,
        'distortion_coefficients': np.asarray(dist, dtype=float).ravel().tolist(),
        'distortion_coefficient_order': list(DISTORTION_KEYS),
        'roi': roi or {},
        'images_are_undistorted': True,
        'excluded_from_tracking': bool(excluded),
        'note': EXCLUDED_CAMERA_NOTE if excluded else '',
    }


def world_frame_entry(world_serial, T_world_mesh):
    """The world frame is the *first camera's optical frame*, not the ChArUco
    board frame. `dataset.json`'s `board_pose` is all-None for this session, so
    claiming the board frame here would silently rotate every downstream
    result."""
    s = float(T_world_mesh['s'])
    return {
        'world_frame': world_serial,
        'definition': (f"the optical frame of camera {world_serial} "
                       "(OpenCV convention: +X right, +Y down, +Z forward along "
                       "the optical axis). All extrinsics, rig poses, forces, "
                       "template-mesh vertices and triangulated tracks are in "
                       "this frame."),
        'board_pose_available': False,
        'T_world_from_scan': {
            'scale': s,
            'R': np.asarray(T_world_mesh['R'], dtype=float).tolist(),
            't': np.asarray(T_world_mesh['t'], dtype=float).tolist(),
            'is_similarity': not np.isclose(s, 1.0),
            'apply': 'x_world = scale * R @ x_scan + t',
            'note': ('Maps the raw Polycam scan into the world frame. It is a '
                     '*similarity*, not a rigid transform -- treating it as a '
                     'rigid 4x4 leaves the mesh mis-scaled. '
                     'scene/plush_template_world.obj is already in world '
                     'coordinates, so this is only needed to bring the '
                     'original scan across.'),
        },
    }


def table_plane_entry(anchor_region):
    point = anchor_region.get('plane_point')
    normal = anchor_region.get('plane_normal')
    if point is None or normal is None:
        raise ValueError('anchor_region.json carries no table plane '
                         '(plane_point/plane_normal are null)')
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    p = np.asarray(point, dtype=float)
    return {
        'point': p.tolist(),
        'normal': n.tolist(),
        'd': float(-n @ p),
        'convention': 'n . x + d = 0, with n unit length; world frame, meters',
        'source': ('fitted during Step 3 (anchor-region marking) and copied from '
                   'anchor_region.json so the two can never disagree'),
        'method': anchor_region.get('method', 'unknown'),
    }


# -------------------------------------------------------- README / legend

def overlay_legend_markdown():
    """How to read `tracking/overlays/`. Kept as one function because it is
    asserted verbatim by the tests and pasted into the plan doc -- the videos
    are uninterpretable without it, and every artifact below is non-obvious."""
    return """### How to read the overlays

| Drawn artifact | Meaning |
|---|---|
| **colour** | keyed **only** by `point_id`, and identical in all camera panels — the same hue is the same physical point in every view, so cross-view disagreement is visible by eye |
| **filled disc** | the point is tracked **and** CoTracker3 reports it visible in that frame |
| **hollow ring** | tracked but **not visible** — occluded by the rig, the hand, or the plush itself |
| **thin white outline** | that frame **failed to triangulate** (fewer than 2 usable views). Independent of visibility, so a filled disc can still carry a white outline |
| **short trail** | the point's last **12** frames, split at gaps rather than bridged — a trail that stops and restarts is an occlusion, not a teleport |
| **white-haloed black cross** | the rig's **contact point** (`contact_point_raw`; deliberately achromatic so it stays findable among the full-hue-wheel markers) |
| **`[EXCLUDED]` in a panel label** | that camera is excluded from the tracking arrays — drawn for inspection only, and contributes to nothing in this package |

- `selected_100_montage.mp4` — camera panels side by side over the recorded timeline, serial in each panel's top-left corner.
- `selected_100_contactsheet_zoom.png` — six stills spanning the session, **each panel cropped to that camera's own tracked-point bounding box**. The crop is the point: the plush covers less than a fifth of a 640x480 frame, so an uncropped sheet cannot answer "is this point on the object". Inspect every panel for off-object tracks; exclusions are take-specific.
- `selected_100_qc.png` — four-panel quantitative QC: visibility over time, pre-contact drift CDF, post-occlusion recovery, cross-view motion agreement.
"""


def readme_markdown(facts):
    """Take-specific conventions and measured facts; no copied C9 statistics."""
    import json
    f = facts
    pct = 100 * f['n_image_sourced'] / max(1, f['n_selected'])
    excluded = ('; '.join('`' + x + '` is excluded from every tracking array' for x in f['excluded_serials'])
                if f['excluded_serials'] else 'No camera is excluded')
    snap = f.get('median_snap_distance_m')
    snap_note = ('Unknown; no measured snap distance supplied.' if snap is None else f'{1000*snap:.0f} mm measured median snap distance.')
    return (f"# {f['package_name']}\n\n{f['n_poke_events']} poke(s); {f['n_frames']} frames; "
            f"{f['n_selected']} selected points, {f['n_image_sourced']} image-sourced ({pct:.0f}%).\n\n"
            "Length: meters. Force: Newtons on object. Time: seconds. Quaternions: [qx, qy, qz, qw].\n"
            "T_A_from_B maps B coordinates to A; world is the reference camera optical frame.\n"
            f"Distortion: {DISTORTION_MODEL}. Videos and tracking pixels are undistorted/rectified; use K_undistorted.\n"
            "Force exports are latest sensor samples at recorder timestamps, not verified native-rate or hardware-synchronized logs.\n"
            f"Tracking starts at frame {f['start_frame']}; earlier timeline rows remain present.\n"
            f"{excluded}. Exclusion diagnostics must come from this take; historical saturation statistics are not reused.\n"
            f"{f['n_contact']} frames are contact-flagged; {f['n_contact_point']} carry a point. {snap_note}\n"
            "xyz_triangulated may be NaN; motion_score_source and triangulation_valid distinguish usable observations.\n"
            f"Mask and anchors index {f['n_template_vertices']} vertices in the historical post_processing mesh representation. Preserve indexed ordering.\n"
            "rig_mesh.stl is support CAD in millimetres, not probe-tip geometry.\n\n"
            + overlay_legend_markdown() + "\n## Measured facts\n\n```json\n" + json.dumps(f,indent=2,default=str) + "\n```\n")


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def copy_h5(src, dst, drop_serials=()):
    """Copy an HDF5 tracking file, dropping the excluded cameras' columns.

    Attrs are carried over verbatim except `camera_serials`-adjacent
    provenance, plus a note recording what this copy removed."""
    import h5py

    with h5py.File(src, 'r') as fin:
        arrays = {name: fin[name][()] for name in fin.keys()}
        attrs = dict(fin.attrs)

    serials = [s.decode() if isinstance(s, bytes) else str(s)
               for s in arrays['camera_serials']]
    present = [s for s in drop_serials if s in serials]
    arrays, kept = drop_cameras(arrays, serials, present)

    with h5py.File(dst, 'w') as fout:
        for name, value in arrays.items():
            fout.create_dataset(name, data=value)
        for key, value in attrs.items():
            fout.attrs[key] = value
        fout.attrs['packaged_from'] = os.path.relpath(src, REPO_ROOT)
        fout.attrs['cameras_dropped_when_packaged'] = np.array(
            [s.encode() for s in present]) if present else np.array([], dtype='S1')
    return kept, present


def encode_video(session_dir, serial, frames, calib, out_path, fps):
    """Write the rectified colour stream for one camera, using the same
    undistortion the tracks were produced with (see decision 2)."""
    import cv2

    K, dist, K_opt, _ = calib
    writer = None
    n = 0
    for frame in frames:
        rel = frame['rgb_paths'][serial]
        img = cv2.imread(os.path.join(session_dir, rel), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"could not read {rel}")
        rect = cv2.undistort(img, K, dist, newCameraMatrix=K_opt)
        if writer is None:
            h, w = rect.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                     fps, (w, h))
        writer.write(rect)
        n += 1
    if writer is not None:
        writer.release()
    return n


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--session', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--tracking-dir', required=True)
    p.add_argument('--mesh-dir', required=True)
    p.add_argument('--overlay-dir', required=True)
    p.add_argument('--overlay-prefix', default='step10_selected',
                   help='basename prefix of the Step 10 QC artifacts to ship.')
    p.add_argument('--force-key', default=DEFAULT_FORCE_KEY)
    p.add_argument('--contact-key', default=DEFAULT_CONTACT_KEY,
                   help="contact_point_snapped is unusable on this session -- "
                        "see the module docstring.")
    p.add_argument('--extra-caveats', default=None,
                   help='Markdown file appended verbatim to the generated README, for '
                        'session-specific findings the generator cannot derive (e.g. a '
                        'known defect in one shipped field). Kept out of the generator '
                        'so it cannot become the next hardcoded C9 fact.')
    p.add_argument('--object-description', default='a plush toy',
                   help='Noun phrase naming the poked object, used in the README\'s opening '
                        'sentence (e.g. "a brown plush bird, lying prone"). This was '
                        'hardcoded to "a plush gingerbread octopus" until 2026-11-21, so '
                        'every package built before then describes the C9 object whatever '
                        'it actually shipped -- the exact "hardcoded C9 fact" that '
                        '--extra-caveats exists to prevent. The default is deliberately '
                        'generic rather than a guess derived from the package name.')
    p.add_argument('--calib-dir', default=CALIB_DIR)
    p.add_argument('--rig-mesh', required=True, help='AprilTag support CAD STL; native units mm')
    p.add_argument('--no-video', action='store_true',
                   help='skip re-encoding the three mp4s (slow) and keep the rest.')
    return p.parse_args()


EXCLUDED_CANDIDATES_NAME = 'tracks_excl1455.h5'
ALL_CANDIDATES_NAME = 'tracks_all_candidates.h5'


def resolve_all_candidates_source(tracking_dir, excluded):
    """Which all-candidates HDF5 to ship as `tracking/tracks_all_candidates.h5`.

    When a camera is excluded, the shipped file must be the variant
    **re-triangulated without it** -- dropping its 2D columns afterwards is not
    the same thing, because the 3D points were already contaminated. C9 excluded
    `145522066514` and so shipped `tracks_excl1455.h5` under this name.

    C10 excludes nothing (its `145522066514` scores *best* on the seed-saturation
    test, 188 vs 148/155), so no such variant exists and the plain
    all-candidates file is the correct source. Hardcoding C9's filename made
    `build_package.py` unable to package any session without an excluded camera
    -- i.e. it could not package a *better* capture than C9's.
    """
    if excluded:
        src = os.path.join(tracking_dir, EXCLUDED_CANDIDATES_NAME)
        if not os.path.exists(src):
            raise IOError(
                f"cameras {excluded} are excluded, so the all-candidates file must be "
                f"re-triangulated without them, but {src} is missing. Re-run "
                f"triangulate_and_validate.py with --exclude-cameras {' '.join(excluded)} "
                f"--output {src}.")
        return src
    return os.path.join(tracking_dir, ALL_CANDIDATES_NAME)


def main():
    import project_candidates as pc

    args = parse_args()
    out = args.output
    if os.path.exists(out) and os.listdir(out):
        raise FileExistsError("Package output must be empty: " + out)
    for sub in ('calibration', 'scene', 'rig', 'videos', 'tracking',
                os.path.join('tracking', 'overlays')):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    dataset = load_json(os.path.join(args.session, 'dataset.json'))
    frames = dataset['frames']
    world_transforms, serials, _ = pc.resolve_camera_poses(args.session)
    world_serial = serials[0]

    # ---- tracking (drives which cameras the rest of the package calls excluded)
    selected_src = os.path.join(args.tracking_dir, 'tracks_selected_100.h5')
    import h5py
    with h5py.File(selected_src, 'r') as fh:
        excluded = [s.decode() for s in fh.attrs.get('excluded_cameras', [])]
        n_selected = int(fh.attrs['n_selected'])
        n_candidates = int(fh.attrs['n_candidates'])
        start_frame = int(fh.attrs['start_frame'])
        sources = [s.decode() for s in fh['motion_score_source'][()]]
    n_image_sourced = sum(1 for s in sources if s == 'image')

    tracking_out = os.path.join(out, 'tracking')
    kept, dropped = copy_h5(selected_src,
                            os.path.join(tracking_out, 'tracks_selected_100.h5'),
                            excluded)
    copy_h5(resolve_all_candidates_source(args.tracking_dir, excluded),
            os.path.join(tracking_out, 'tracks_all_candidates.h5'), excluded)
    for name in ('sample_points.h5', 'motion_scores.h5'):
        shutil.copy2(os.path.join(args.tracking_dir, name),
                     os.path.join(tracking_out, name))
    print(f"tracking/: {n_selected} selected points, cameras {kept} "
          f"(dropped {dropped or 'none'})")

    # ---- overlays
    overlays_out = os.path.join(tracking_out, 'overlays')
    overlay_files = [(f"{args.overlay_prefix}_montage.mp4", 'selected_100_montage.mp4'),
                     (f"{args.overlay_prefix}_contactsheet_zoom.png",
                      'selected_100_contactsheet_zoom.png'),
                     (f"{args.overlay_prefix}_qc.png", 'selected_100_qc.png')]
    for src_name, dst_name in overlay_files:
        src = os.path.join(args.overlay_dir, src_name)
        if not os.path.exists(src):
            raise IOError(f"missing QC artifact {src} -- run render_overlays.py first")
        shutil.copy2(src, os.path.join(overlays_out, dst_name))
    print(f"tracking/overlays/: {len(overlay_files)} artifacts")

    # ---- calibration
    calibs = {}
    cameras = {}
    for serial in serials:
        K, dist, K_opt, roi = load_calibration(serial, calib_dir=args.calib_dir)
        calibs[serial] = (K, dist, K_opt, roi)
        image_size = dataset['metadata']['camera_intrinsics'][serial]['image_size']
        R, t = world_transforms[serial]
        cameras[serial] = camera_entry(serial, R, t, K, dist, K_opt, image_size,
                                       serial in excluded, roi)
    with open(os.path.join(out, 'calibration', 'cameras.json'), 'w') as fh:
        json.dump({'world_frame': world_serial,
                   'transform_convention': 'T_A_from_B maps coordinates B -> A',
                   'cameras': cameras}, fh, indent=2)
    with open(os.path.join(out, 'calibration', 'world_frame.json'), 'w') as fh:
        json.dump(world_frame_entry(world_serial, dataset['metadata']['T_world_mesh']),
                  fh, indent=2)
    print(f"calibration/: {len(cameras)} cameras, world = {world_serial}")

    # ---- scene
    anchor = load_json(os.path.join(args.mesh_dir, 'anchor_region.json'))
    shutil.copy2(os.path.join(args.mesh_dir, 'plush_template_world.obj'),
                 os.path.join(out, 'scene', 'plush_template_world.obj'))
    shutil.copy2(os.path.join(args.mesh_dir,
                              'plush_template_world_observed_surface.npy'),
                 os.path.join(out, 'scene', 'observed_surface_mask.npy'))
    with open(os.path.join(out, 'scene', 'anchor_region.json'), 'w') as fh:
        json.dump(anchor, fh, indent=2)
    with open(os.path.join(out, 'scene', 'table_plane.json'), 'w') as fh:
        json.dump(table_plane_entry(anchor), fh, indent=2)
    n_anchor = len(anchor['anchor_vertex_ids'])
    n_vertices = int(anchor['n_vertices_total'])
    print(f"scene/: template {n_vertices} v, anchor {n_anchor} v")

    # ---- rig
    shutil.copy2(args.rig_mesh, os.path.join(out, 'rig', 'rig_mesh.stl'))
    pose_rows = rig_pose_rows(frames)
    write_csv(os.path.join(out, 'rig', 'rig_pose.csv'),
              ['frame', 'timestamp', 'tx', 'ty', 'tz', 'qx', 'qy', 'qz', 'qw'],
              pose_rows)
    f_rows = force_rows(frames, args.force_key, args.contact_key)
    write_csv(os.path.join(out, 'rig', 'force.csv'),
              ['frame', 'timestamp', 'fx', 'fy', 'fz', 'contact_flag',
               'cx', 'cy', 'cz'], f_rows)
    n_posed = sum(1 for r in pose_rows if not np.isnan(r[2]))
    n_contact = sum(1 for r in f_rows if r[5])
    n_contact_point = sum(1 for r in f_rows if r[5] and not np.isnan(r[6]))
    n_poke_events = count_poke_events([bool(r[5]) for r in f_rows])
    print(f"rig/: {n_posed}/{len(frames)} posed frames, {n_contact} contact-flagged")

    # ---- videos
    ts_rows = timestamps_rows(frames)
    write_csv(os.path.join(out, 'videos', 'timestamps.csv'),
              ['frame', 'timestamp', 't_relative'], ts_rows)
    duration = ts_rows[-1][2]
    fps = (len(frames) - 1) / duration if duration > 0 else 30.0
    if args.no_video:
        print('videos/: skipped (--no-video)')
    else:
        for serial in serials:
            n = encode_video(args.session, serial, frames, calibs[serial],
                             os.path.join(out, 'videos', f'{serial}.mp4'), fps)
            print(f"videos/{serial}.mp4: {n} rectified frames @ {fps:.2f} fps")

    # ---- README
    contact_frame = next((i for i, fr in enumerate(frames) if fr.get('contact_flag')),
                         start_frame)
    facts = {
        'package_name': os.path.basename(os.path.normpath(out)),
        'session': os.path.basename(os.path.normpath(args.session)),
        'n_frames': len(frames),
        'start_frame': start_frame,
        'contact_frame': contact_frame,
        'fps': fps,
        'serials': serials,
        'tracking_serials': kept,
        'excluded_serials': excluded,
        'world_serial': world_serial,
        'image_size': cameras[world_serial]['image_size'],
        'n_selected': n_selected,
        'n_image_sourced': n_image_sourced,
        'n_candidates': n_candidates,
        'n_rig_posed': n_posed,
        'n_contact': n_contact,
        'n_contact_point': n_contact_point,
        'n_poke_events': n_poke_events,
        'median_snap_distance_m': dataset.get('median_snap_distance_m'),
        'n_template_vertices': n_vertices,
        'n_anchor_vertices': n_anchor,
        'force_key': args.force_key,
        'contact_key': args.contact_key,
        'object_description': args.object_description,
    }
    readme = readme_markdown(facts)
    if args.extra_caveats:
        with open(args.extra_caveats) as fh:
            readme = readme.rstrip() + '\n\n---\n\n' + fh.read().strip() + '\n'
        print(f"README.md: appended session caveats from {args.extra_caveats}")
    with open(os.path.join(out, 'README.md'), 'w') as fh:
        fh.write(readme)
    print(f"README.md: {facts['n_image_sourced']}/{facts['n_selected']} points are "
          f"single-camera (no 3D track); excluded {excluded or 'none'}")
    print(f"\npackage written to {out}")


if __name__ == '__main__':
    main()
