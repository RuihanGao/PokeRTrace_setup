"""Poke-session dataset export contract (plan Phase 5): reads a recorded session
(manifest.jsonl + camera_meta.json, written by multimodal_recorder.py/rig_fusion_live.py
--record) plus an optional mesh_align.py registration result, and writes one documented
data/<session>/dataset.json so the SubGauss side consumes a single specified format rather
than reverse-engineering the manifest.

Per-frame record: {t, rgb_paths, depth_paths, T_world_rig, T_world_tactile, force_xyz_world,
force_xyz_sensor, force_on_object_world, force_on_object_sensor, force_xyz_world_calibrated,
force_xyz_sensor_calibrated, force_on_object_world_calibrated, force_on_object_sensor_calibrated,
contact_flag, contact_point_raw, contact_point_snapped}. A row with no fused
pose that tick (rig_pose/tactile_pose None) exports every pose/force-derived field as an
explicit null -- same "don't mask a gap" convention multimodal_recorder.py and
playback_session.py already use -- rather than being dropped or holding the last value.

Per-taxel force calibration (Phase 5 addendum, 2026-08-21): the session's own hold-still
baseline window (`--baseline-duration`, default 5s) is also used to compute a per-taxel
resting-offset mean (`baseline_force_offset`, exported at the session level), which is
subtracted from every frame's raw forces to produce the `*_calibrated` fields above. The raw
(uncalibrated) `force_xyz_*`/`force_on_object_*` fields are kept unchanged, never collapsed
into the calibrated ones -- same "keep both, never silently collapse" precedent as the
sensor_measurement/force_on_object sign-convention pair below and contact_point_raw/snapped.

Session-level metadata: camera intrinsics/depth_scale (from camera_meta.json), camera
extrinsics (fitted_extrinsics.json contents already embedded there), T_world_mesh/mesh_path/
board_pose from mesh_align.py's mesh_alignment.json when given (None when the session has no
mesh registration yet -- Track C's C8 breakpoint found this is often still a work in progress,
not always available), rig geometry constants, and the git commit the session was recorded
under.

Contact-event derivation: |resultant force| - baseline_mean > k * baseline_std, where
baseline_mean/baseline_std are the mean/std of |resultant force| over the session's own
hold-still baseline segment (the first --baseline-duration seconds of recorded rows with a
force reading) -- the per-session baseline Phase 5's protocol calls for, not a fixed global
threshold. The mean must be subtracted, not just compared against k*std directly: real sensor
hardware has a persistent nonzero resting offset (e.g. ~0.067 on the 2026-08-21 uSPa22 unit)
with a tiny std (~0.0005), so a bare `magnitude > k*std` check flags every single resting frame
as contact, since the resting magnitude alone already dwarfs k*std. |resultant force| is the
same whether computed in the sensor's local frame or rotated into world frame (rotation
preserves vector norm), so the threshold check only needs one of the two.

Contact proximity (2026-11-02): with --contact-max-distance, a frame additionally has to have
its tactile tip within that distance of the given mesh to count as contact. Force alone cannot
tell pressing the object from setting the tip down on the table beside it -- on the YellowToast
take the single largest force in the session (0.726 N) was the tip touching the tabletop ~150 mm
away -- and the "contact points above the table" audit cannot catch it either, because a
tabletop is above the table. Off by default, so existing exports keep their semantics.

Contact point: the tactile point (T_world_tactile's translation) at contact-flagged frames,
logged both raw and snapped to the nearest mesh vertex (when a mesh's world-frame points are
given) via Open3D's KDTree -- same backend alignment_check.median_point_to_mesh_distance uses.
Both are kept, per the plan's explicit instruction that the raw-vs-snapped distance is Phase
8's validation metric and must not be silently collapsed.

Force sign convention (2026-08-21 finding, from the c9_poke_session_20260821_v2 breakpoint):
force_xyz_world/force_xyz_sensor are the raw "sensor_measurement" convention -- the reaction
force the tactile sensor itself measures (Newton's 3rd law: the object pushes back on the
sensor), which points away from whatever it's touching. Rendering that convention's arrow in
scene_visualizer_3d.py against a real poke session showed it visibly pointing away from the
object even in a near-zero-registration-error frame, not a registration artifact. Both
conventions are kept rather than picking one: force_on_object_world/force_on_object_sensor are
the negated "force_on_object" convention -- the force applied by the sensor onto the object,
which points into what's touched -- for QC visualization (scene_visualizer_3d.py renders this
one) and any downstream physics use that wants the applied-force direction directly.
"""
import argparse
import json
import os
import sys

import numpy as np
import open3d as o3d

from multimodal_recorder import _pose_to_json as pose_to_json
from playback_session import load_manifest, tactile_pose_for_row, world_rig_pose, paired_tactile_field

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_geometry as rg  # noqa: E402

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scene_mesh'))
import mesh_scene as msc  # noqa: E402

_NON_CAMERA_CAMERA_META_KEYS = ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')


def resultant_force_vector(forces):
    """Sum the (4,3) per-taxel readings into one resultant 3-vector, in whichever frame
    `forces` itself is expressed in (local/sensor unless already rotated by the caller)."""
    return np.asarray(forces, dtype=np.float64).sum(axis=0)


def force_xyz_sensor(forces):
    if forces is None:
        return None
    return resultant_force_vector(forces).tolist()


def force_xyz_world(forces, tactile_pose):
    if forces is None or tactile_pose is None:
        return None
    R_world_tactile, _ = tactile_pose
    return (R_world_tactile @ resultant_force_vector(forces)).tolist()


def force_on_object_world(forces, tactile_pose):
    """Negated force_xyz_world -- see module docstring's Force sign convention section."""
    result = force_xyz_world(forces, tactile_pose)
    return None if result is None else [-x for x in result]


def force_on_object_sensor(forces):
    """Negated force_xyz_sensor -- see module docstring's Force sign convention section."""
    result = force_xyz_sensor(forces)
    return None if result is None else [-x for x in result]


def compute_baseline_stats(rows, baseline_duration_s):
    """Mean and std of |resultant force|, plus the per-taxel mean reading, over rows within
    the first `baseline_duration_s` seconds (by row['t'] relative to the first row's t) that
    have a non-null force reading. The magnitude mean/std feed `derive_contact_flag`'s
    threshold; the per-taxel mean is the Phase 5 addendum's "rest reading" -- subtracted from
    every exported force reading in the session, not just used for the contact threshold.
    Raises ValueError when no such row exists -- a session recorded without a hold-still
    baseline segment can't have a contact threshold or force calibration derived from it."""
    if not rows:
        raise ValueError("compute_baseline_stats: no rows")
    t0 = rows[0]['t']
    baseline_forces = [row['forces'] for row in rows
                        if row.get('forces') is not None and row['t'] - t0 <= baseline_duration_s]
    if not baseline_forces:
        raise ValueError(f"no frames with forces within the first {baseline_duration_s}s "
                          f"baseline window")
    magnitudes = [float(np.linalg.norm(resultant_force_vector(forces)))
                  for forces in baseline_forces]
    per_taxel_mean = np.mean(np.asarray(baseline_forces, dtype=np.float64), axis=0)
    return {'mean': float(np.mean(magnitudes)), 'std': float(np.std(magnitudes)),
            'per_taxel_mean': per_taxel_mean.tolist()}


def subtract_baseline_offset(forces, per_taxel_mean):
    """Per-taxel baseline-subtracted forces, same (4,3) shape as `forces`. `None` in, `None`
    out, matching this module's existing null-propagation convention."""
    if forces is None:
        return None
    return (np.asarray(forces, dtype=np.float64)
            - np.asarray(per_taxel_mean, dtype=np.float64)).tolist()


def distance_to_mesh(point, mesh_points):
    """Distance from `point` to the nearest of `mesh_points`, or None if either is missing.

    Nearest *vertex*, not nearest surface -- consistent with `snap_point_to_mesh`, which is
    what `contact_point_snapped` already reports. On a template with ~3 mm vertex spacing
    that overstates the true surface distance by at most ~1.5 mm, which is immaterial against
    a contact radius of tens of millimetres.
    """
    if point is None or mesh_points is None:
        return None
    mp = np.asarray(mesh_points, dtype=np.float64)
    return float(np.linalg.norm(mp - np.asarray(point, dtype=np.float64), axis=1).min())


def derive_contact_flag(forces, baseline_mean, baseline_std, k=3.0, threshold=None,
                        tip_point=None, mesh_points=None, max_distance_m=None):
    """True when this frame is in contact **with the object**.

    Default rule: |resultant| exceeds the rest baseline by k standard
    deviations. `threshold` overrides it with an **absolute** |resultant| in
    newtons.

    **Why the override exists (2026-10-11).** The k-sigma rule assumes the
    sensor returns to its pre-session resting level between contacts. This
    hardware does not: measured on the first C10 poke take, the resting
    |resultant| steps from 0.065 N to ~0.115-0.18 N after the first poke and
    stays there for the rest of the session (the persistent post-load offset
    characterised in plan Phase 10.3). A quiet pre-session window has
    std ~0.0027 N, so mean + 3*sigma ~ 0.075 N sits *below* the inter-poke
    resting level and every frame after the first poke flags as one merged
    contact -- 690 of 826 frames, 1 event instead of 5. Raising k does not
    separate them either; the two populations are not separated by any
    multiple of that sigma.

    A longer rest hold cannot fix this, because the offset only appears
    *after* the first contact, so an absolute threshold placed in the gap
    between "resting after a poke" and "poking" is the honest fix. On that
    take the gap spans 0.18 N to 1.8 N -- an order of magnitude -- so the
    threshold is not delicately placed.

    **Proximity criterion (2026-11-02).** Force alone cannot distinguish pressing the object
    from setting the tip down on the table next to it. On the YellowToast take that produced
    a 6-frame event at 123.0-123.5 s carrying the session's *largest* force (0.726 N) with
    the tip ~150 mm from the nearest template vertex. It is not a sensor glitch, so no force
    threshold removes it -- and the "contact points above the table" audit passes it, because
    a tabletop is above the table. `max_distance_m` additionally requires the tip to be within
    that distance of `mesh_points`, making the flag mean "in contact with the object".

    Left disabled (`max_distance_m=None`) the function reproduces the force-only rule exactly,
    so previously exported datasets keep their semantics. When it is enabled but the tip
    position is unknown (no solved rig pose on that frame), the result is False: contact on
    the object cannot be confirmed, and asserting it would be a guess.
    """
    if forces is None:
        return False
    magnitude = float(np.linalg.norm(resultant_force_vector(forces)))
    if threshold is not None:
        force_ok = bool(magnitude > threshold)
    else:
        force_ok = bool(magnitude - baseline_mean > k * baseline_std)
    if not force_ok:
        return False
    if max_distance_m is None or mesh_points is None:
        return True
    distance = distance_to_mesh(tip_point, mesh_points)
    if distance is None:
        return False
    return bool(distance <= max_distance_m)


def snap_point_to_mesh(point, mesh_points):
    """Nearest row of `mesh_points` to `point`, via Open3D's KDTree (same backend
    alignment_check.median_point_to_mesh_distance uses for its own nearest-neighbor query)."""
    mesh_points = np.asarray(mesh_points, dtype=np.float64)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(mesh_points)
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    _, idx, _ = kdtree.search_knn_vector_3d(np.asarray(point, dtype=np.float64), 1)
    return mesh_points[idx[0]]


def build_session_metadata(camera_meta, mesh_alignment=None):
    camera_intrinsics = {serial: meta for serial, meta in camera_meta.items()
                          if serial not in _NON_CAMERA_CAMERA_META_KEYS}
    metadata = {
        'camera_intrinsics': camera_intrinsics,
        'camera_extrinsics': camera_meta.get('fitted_extrinsics'),
        'tag_size_m': camera_meta.get('tag_size_m'),
        'rig_geometry': camera_meta.get('rig_geometry'),
        'git_commit': camera_meta.get('git_commit'),
        'T_world_mesh': None,
        'mesh_path': None,
        'board_pose': None,
    }
    if mesh_alignment is not None:
        metadata['T_world_mesh'] = {'s': mesh_alignment['s'], 'R': mesh_alignment['R'],
                                     't': mesh_alignment['t']}
        metadata['mesh_path'] = mesh_alignment.get('mesh_path')
        metadata['board_pose'] = {
            'board_tag_id': mesh_alignment.get('board_tag_id'),
            'plane_point': mesh_alignment.get('plane_point'),
            'plane_normal': mesh_alignment.get('plane_normal'),
        }
    return metadata


def build_frame_record(row, tactile_offset, baseline_mean, baseline_std,
                        per_taxel_baseline_mean=None, contact_k=3.0,
                        contact_threshold=None, mesh_points=None,
                        pose_field='rig_pose', tactile_field=None,
                        contact_max_distance_m=None):
    rig_pose = world_rig_pose(row, pose_field=pose_field)
    tactile_pose = tactile_pose_for_row(row, tactile_offset, tactile_field=tactile_field,
                                         pose_field=pose_field)
    forces = row.get('forces')
    calibrated_forces = (subtract_baseline_offset(forces, per_taxel_baseline_mean)
                          if per_taxel_baseline_mean is not None else None)

    contact_flag = derive_contact_flag(
        forces, baseline_mean, baseline_std, k=contact_k, threshold=contact_threshold,
        tip_point=None if tactile_pose is None else tactile_pose[1],
        mesh_points=mesh_points, max_distance_m=contact_max_distance_m)
    contact_point_raw = None
    contact_point_snapped = None
    if contact_flag and tactile_pose is not None:
        contact_point_raw = tactile_pose[1].tolist()
        if mesh_points is not None:
            contact_point_snapped = snap_point_to_mesh(tactile_pose[1], mesh_points).tolist()

    return {
        't': row['t'],
        'index': row.get('index'),
        'rgb_paths': row.get('image_paths'),
        'depth_paths': row.get('depth_paths'),
        'T_world_rig': pose_to_json(rig_pose),
        'T_world_tactile': pose_to_json(tactile_pose),
        'force_xyz_world': force_xyz_world(forces, tactile_pose),
        'force_xyz_sensor': force_xyz_sensor(forces),
        'force_on_object_world': force_on_object_world(forces, tactile_pose),
        'force_on_object_sensor': force_on_object_sensor(forces),
        'force_xyz_world_calibrated': force_xyz_world(calibrated_forces, tactile_pose),
        'force_xyz_sensor_calibrated': force_xyz_sensor(calibrated_forces),
        'force_on_object_world_calibrated': force_on_object_world(calibrated_forces, tactile_pose),
        'force_on_object_sensor_calibrated': force_on_object_sensor(calibrated_forces),
        'contact_flag': contact_flag,
        'contact_point_raw': contact_point_raw,
        'contact_point_snapped': contact_point_snapped,
    }


MAX_PLAUSIBLE_SNAP_M = 0.10


def check_snap_plausibility(frames, limit_m=MAX_PLAUSIBLE_SNAP_M):
    """Raise if contact points snap implausibly far to the mesh.

    `contact_point_snapped` is the nearest mesh vertex to the tactile tip. If
    the tip was really touching the object, that distance is small -- C9
    measured a 34.4 mm median. A large median means the mesh is not where the
    sensor was, which in practice means it is in the wrong frame.

    **The trap this catches (2026-10-11).** `--mesh` is transformed by
    `--mesh-alignment` into world, so it must be given in *mesh* coordinates
    (the later C9 command also passed a world mesh; its snapped field was not
    shipped). Passing `plush_template_world.obj` --
    which is already in world coordinates, as its name says -- applies the
    transform a second time and lands the mesh ~43 cm away. Nothing failed:
    the export completed, every frame got a contact point, and the error was
    only visible by computing this statistic by hand.
    """
    distances = [float(np.linalg.norm(np.asarray(f['contact_point_raw']) -
                                      np.asarray(f['contact_point_snapped'])))
                 for f in frames
                 if f.get('contact_point_raw') is not None
                 and f.get('contact_point_snapped') is not None]
    if not distances:
        return None
    median = float(np.median(distances))
    if limit_m is not None and median > limit_m:
        raise ValueError(
            f"contact points snap a median {median * 1000:.0f} mm to the mesh "
            f"(limit {limit_m * 1000:.0f} mm) -- the mesh is not where the tactile "
            f"sensor was. Most likely --mesh was given in WORLD coordinates (e.g. "
            f"plush_template_world.obj) while --mesh-alignment transforms it again; "
            f"pass the mesh-frame scan instead. Override with --max-snap-distance.")
    return median


def export_dataset(session_dir, mesh_alignment=None, baseline_duration_s=5.0, contact_k=3.0,
                    contact_threshold=None, mesh_points=None, tactile_offset=None,
                    pose_field='rig_pose', tactile_field=None,
                    max_snap_distance_m=MAX_PLAUSIBLE_SNAP_M,
                    contact_max_distance_m=None):
    rows = load_manifest(session_dir)
    if not rows:
        raise ValueError(f"empty manifest: {session_dir}")
    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    tactile_field = paired_tactile_field(pose_field, tactile_field)
    if tactile_offset is None and tactile_field == 'derive':
        raise ValueError('derive requires explicitly selected tactile geometry/offset')
    legacy_default_geometry = tactile_offset is None and pose_field == 'rig_pose'
    if legacy_default_geometry:
        tactile_offset = rg.tactile_point_in_rig_frame()

    # Stored corrected exports infer their historical rigid transform once, then
    # validate every available pair against it. Never fill a stored null.
    geometry_origin = ('historical_raw_default' if legacy_default_geometry else
                       'explicit' if tactile_offset is not None else 'stored_pair')
    if tactile_offset is None and pose_field != 'rig_pose':
        for row in rows:
            rig = world_rig_pose(row, pose_field)
            tactile = tactile_pose_for_row(row, None, tactile_field, pose_field)
            if rig is not None and tactile is not None:
                tactile_offset = rg.compose_poses(*rg.invert_pose(*rig), *tactile)
                break

    baseline_stats = compute_baseline_stats(rows, baseline_duration_s)
    frames = [build_frame_record(row, tactile_offset, baseline_stats['mean'],
                                  baseline_stats['std'],
                                  per_taxel_baseline_mean=baseline_stats['per_taxel_mean'],
                                  contact_k=contact_k,
                                  contact_threshold=contact_threshold,
                                  mesh_points=mesh_points,
                                  contact_max_distance_m=contact_max_distance_m,
                                  pose_field=pose_field, tactile_field=tactile_field)
              for row in rows]
    median_snap = check_snap_plausibility(frames, max_snap_distance_m)
    return {
        'session': session_dir,
        'pose_provenance': {
            'rig_field': pose_field, 'tactile_field': tactile_field,
            'T_rig_from_tactile': pose_to_json(tactile_offset),
            'geometry_origin': geometry_origin,
            'missing_pose_policy': 'null; no fallback to raw',
        },
        'metadata': build_session_metadata(camera_meta, mesh_alignment),
        'baseline_mean': baseline_stats['mean'],
        'baseline_std': baseline_stats['std'],
        'baseline_force_offset': baseline_stats['per_taxel_mean'],
        'contact_threshold_n': contact_threshold,
        'contact_max_distance_m': contact_max_distance_m,
        'median_snap_distance_m': median_snap,
        'contact_k': None if contact_threshold is not None else contact_k,
        'frames': frames,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description='Export a recorded poke session to the Phase 5 dataset.json contract.')
    parser.add_argument('--session', required=True, type=str)
    parser.add_argument('--mesh-alignment', default=None, type=str,
                         help='Path to mesh_align.py\'s mesh_alignment.json. Omit if the '
                              'session has no mesh registration yet.')
    parser.add_argument('--mesh', default=None, type=str,
                         help='Path to the registered object mesh (for contact-point '
                              'snap-to-surface). Requires --mesh-alignment.')
    parser.add_argument('--baseline-duration', default=5.0, type=float,
                         help='Seconds from session start treated as the hold-still baseline '
                              '(Phase 5 addendum: also the per-taxel force calibration window '
                              '-- record at least this long of a hold-still rest reading).')
    parser.add_argument('--max-snap-distance', default=MAX_PLAUSIBLE_SNAP_M, type=float,
                        help="Fail if contact points snap a median farther than this (m) to "
                             "the mesh -- catches --mesh being given in world coordinates "
                             "when --mesh-alignment will transform it again. 0 disables.")
    parser.add_argument('--contact-max-distance', default=None, type=float,
                        help="Also require the tactile tip to be within this many metres of "
                             "--mesh for a frame to count as contact. Off by default, which "
                             "reproduces the historical force-only rule exactly. 0.03 is a "
                             "good value for the poke rig: it keeps genuine presses (which "
                             "snap a median ~10-17 mm) and rejects setting the tip down on "
                             "the table, which force alone cannot distinguish -- see "
                             "derive_contact_flag's Proximity criterion note.")
    parser.add_argument('--contact-threshold', default=None, type=float,
                        help="Absolute |resultant force| in N above which a frame counts as "
                             "contact. Overrides --contact-k entirely. Use this when the "
                             "sensor's resting level shifts after the first contact, which "
                             "makes the k-sigma rule unusable at any k -- see "
                             "derive_contact_flag's docstring.")
    parser.add_argument('--contact-k', default=3.0, type=float,
                         help='Contact threshold: |resultant force| > k * baseline_std.')
    parser.add_argument('--geometry-config', default=None, help='Physical rig JSON profile; validates its measurement chain.')
    parser.add_argument('--tactile-offset-m', default=None, type=float,
                        help='Explicit axial geometry in metres; required for joint derivation.')
    parser.add_argument('--pose-source', choices=('raw', 'smoothed', 'joint'), default=None,
                        help='raw: historical; smoothed: stored paired poses; joint: derive '
                             'from rig_pose_joint with explicit --tactile-offset-m.')
    parser.add_argument('--pose-field', default=None, type=str,
                         help='Manifest key for the rig pose (default: raw "rig_pose". Pass '
                              '"rig_pose_smoothed" to export against a smooth_session.py-'
                              'augmented manifest\'s corrected/smoothed trajectory instead.)')
    parser.add_argument('--tactile-field', default=None, type=str,
                         help='Manifest key for the tactile pose (pairs with --pose-field, '
                              'e.g. "tactile_pose_smoothed"); inferred automatically. Use derive to '
                              'compose the selected rig with explicit geometry.')
    parser.add_argument('--output', default=None, type=str,
                         help='Default: <session>/dataset.json')
    return parser.parse_args()


def main():
    args = parse_args()
    from geometry_config import resolve_geometry
    args.tactile_offset_m, _, geometry_profile = resolve_geometry(args.geometry_config, args.tactile_offset_m)
    if args.mesh and not args.mesh_alignment:
        raise ValueError("--mesh requires --mesh-alignment")

    mesh_alignment = None
    if args.mesh_alignment:
        with open(args.mesh_alignment) as f:
            mesh_alignment = json.load(f)

    mesh_points = None
    if args.mesh:
        mesh_points, _ = msc.load_mesh_m(args.mesh)
        s, R, t = mesh_alignment['s'], np.array(mesh_alignment['R']), np.array(mesh_alignment['t'])
        mesh_points = (s * (R @ mesh_points.T)).T + t

    if args.pose_source and (args.pose_field or args.tactile_field):
        raise ValueError('use --pose-source OR field selection, not both')
    pose_field = args.pose_field or {'raw': 'rig_pose', 'smoothed': 'rig_pose_smoothed',
                                    'joint': 'rig_pose_joint'}.get(args.pose_source, 'rig_pose')
    tactile_field = 'derive' if args.pose_source == 'joint' else args.tactile_field
    tactile_offset = (None if args.tactile_offset_m is None else
                      rg.tactile_point_in_rig_frame(args.tactile_offset_m))
    dataset = export_dataset(args.session, mesh_alignment=mesh_alignment,
                              baseline_duration_s=args.baseline_duration,
                              contact_k=args.contact_k,
                              contact_threshold=args.contact_threshold,
                              contact_max_distance_m=args.contact_max_distance,
                              max_snap_distance_m=(args.max_snap_distance
                                                   if args.max_snap_distance > 0 else None),
                              mesh_points=mesh_points,
                              tactile_offset=tactile_offset, pose_field=pose_field,
                              tactile_field=tactile_field)

    if geometry_profile is not None:
        dataset['pose_provenance']['geometry_profile'] = geometry_profile
    output_path = args.output or os.path.join(args.session, 'dataset.json')
    with open(output_path, 'w') as f:
        json.dump(dataset, f)
    num_contact = sum(1 for frame in dataset['frames'] if frame['contact_flag'])
    print(f"Exported {len(dataset['frames'])} frames ({num_contact} contact-flagged) to "
          f"{output_path} (baseline_mean={dataset['baseline_mean']:.4f}, "
          f"baseline_std={dataset['baseline_std']:.4f})")


if __name__ == '__main__':
    main()
