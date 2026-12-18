"""Phase 7 (2026-08-24): offline re-fusion of a recorded session's raw per-tag
corner detections.

Per _doc/multicamera_apriltag_pose_fusion_and_smoothing.md Section 1, the actual
cross-camera fusion is `joint_pose_fusion.solve_joint_multi_camera_pose`: ONE
robust reprojection-error optimization per timestamp over every visible
(camera, tag, corner) observation at once, solving directly for a single
T_{world<-rig} -- not solving each camera's pose independently and averaging
the resulting pose matrices (an earlier version of this module did exactly
that, via a medoid/robust-average of per-camera poses; retired in favor of the
doc's joint solve, which uses strictly more information per timestamp and has
its own per-corner robust weighting built in, so a separate whole-clip
outlier-rejection pass is no longer needed here).

What lives in *this* module is everything upstream of that joint solve:
  - per_camera_frame_pose: an independent per-camera pose estimate (joint-tag
    PnP when >=2 known tags are visible to that camera -- see
    multi_tag_pnp.py, Phase 6 addendum -- else a single-tag solve with both
    ambiguous IPPE candidates kept). Not used for fusion itself anymore, only
    as the seed/initial-guess strategy the doc's Section 1 recommends ("the
    best individual tag-PnP estimate transformed into frame coordinates") for
    frames where no previous solved pose is available to warm-start from.
  - resolve_single_tag_ambiguities: non-causal "flip repair" for single-tag
    frames' 2-way planar-PnP ambiguity (Phase 6 addendum: the 2 IPPE candidates
    are tied to within 0.07-0.16px, so no single-frame signal can pick between
    them) -- used only to make the *seed* pose good, since the joint solve
    itself, once running with a good warm-start, resolves this ambiguity on
    its own for any frame with >=2 total observations (even split across
    cameras).
  - row_observations / seed_pose_for_frame / fuse_session_joint: load raw
    per-(camera, tag) corner detections and drive the per-timestamp joint solve
    across a whole session, carrying the previous frame's solved pose forward
    as the next frame's warm-start.
"""
import json
import os

import cv2
import numpy as np

import extrinsics_fit as ef
import rig_fusion
import rig_geometry as rg
from joint_pose_fusion import solve_joint_multi_camera_pose
from multi_tag_pnp import solve_joint_multi_tag_pnp
from single_tag_pose import build_object_points, solve_planar_pnp_candidates


def per_camera_frame_pose(tags_dict, tag_size, tag_to_rig, camera_matrix, dist_coeffs):
    """One camera/row's raw `tags` dict (`{tag_id(_str): {'corners': 4x2}}`, as
    logged by multi_cam_rig_pose.detect_known_tags -- corners already have
    single_tag_pose.apply_generator_canonical_correction applied at record time,
    must NOT be re-applied here) -> a pose record, or None if no known tag is
    present.

    Returns {'R_cam_rig', 't_cam_rig', 'reproj_err_px', 'num_tags_seen', 'source'
    ('joint'|'single'), 'candidates'}. `candidates` is None for a joint solve
    (unambiguous by construction); for a single-tag solve it is the list of both
    IPPE candidates (each {'R_cam_rig','t_cam_rig','reproj_err_px'}), sorted by
    reprojection error, for resolve_single_tag_ambiguities to pick from.
    """
    known = {int(tag_id): np.array(info['corners'], dtype=np.float32)
             for tag_id, info in tags_dict.items() if int(tag_id) in tag_to_rig}

    if len(known) >= 2:
        result = solve_joint_multi_tag_pnp(known, tag_size, tag_to_rig, camera_matrix, dist_coeffs)
        if result is None:
            return None
        R_cam_rig, t_cam_rig, reproj_err_px = result
        return {
            'R_cam_rig': R_cam_rig, 't_cam_rig': t_cam_rig, 'reproj_err_px': reproj_err_px,
            'num_tags_seen': len(known), 'source': 'joint', 'candidates': None,
        }

    if len(known) == 1:
        tag_id, image_points = next(iter(known.items()))
        object_points = build_object_points(tag_size)
        candidates = solve_planar_pnp_candidates(object_points, image_points, camera_matrix, dist_coeffs)
        if not candidates:
            return None
        R_tag_rig, t_tag_rig = tag_to_rig[tag_id]
        resolved = []
        for rvec, tvec, err in candidates:
            R_cam_tag, _ = cv2.Rodrigues(rvec)
            R_cam_rig, t_cam_rig = rg.camera_to_rig_pose(R_cam_tag, tvec.flatten(), R_tag_rig, t_tag_rig)
            resolved.append({'R_cam_rig': R_cam_rig, 't_cam_rig': t_cam_rig, 'reproj_err_px': err})
        best = resolved[0]
        return {
            'R_cam_rig': best['R_cam_rig'], 't_cam_rig': best['t_cam_rig'],
            'reproj_err_px': best['reproj_err_px'], 'num_tags_seen': 1, 'source': 'single',
            'candidates': resolved,
        }

    return None


def resolve_single_tag_ambiguities(per_frame, serials):
    """Non-causal "global flip repair": for every frame/camera whose estimate is a
    'single'-source pose with >1 candidate, replace it with whichever candidate's
    rotation is closest (chordal angle) to the nearest already-unambiguous frame on
    the SAME camera stream (searching outward, earlier and later, over the whole
    clip). Falls back to the existing lower-reprojection-error tie-break
    (candidates[0]) if no anchor exists anywhere in the clip for that camera.

    Returns a new list (does not mutate `per_frame`); every returned per-camera
    dict that was resolved this way also gains `flip_repaired` (bool).
    """
    resolved = [dict(frame) for frame in per_frame]
    n = len(resolved)

    def is_anchor(frame, serial):
        est = frame.get(serial)
        if est is None:
            return False
        return est['source'] == 'joint' or not est.get('candidates') or len(est['candidates']) <= 1

    for serial in serials:
        ambiguous_indices = [
            i for i in range(n)
            if resolved[i].get(serial) is not None
            and resolved[i][serial]['source'] == 'single'
            and resolved[i][serial].get('candidates')
            and len(resolved[i][serial]['candidates']) > 1
        ]

        for i in ambiguous_indices:
            anchor_R = None
            for radius in range(1, n):
                lo, hi = i - radius, i + radius
                if lo >= 0 and is_anchor(resolved[lo], serial):
                    anchor_R = resolved[lo][serial]['R_cam_rig']
                    break
                if hi < n and is_anchor(resolved[hi], serial):
                    anchor_R = resolved[hi][serial]['R_cam_rig']
                    break

            candidates = resolved[i][serial]['candidates']
            if anchor_R is None:
                best = candidates[0]
            else:
                best = min(candidates, key=lambda c: ef.rotation_angle_deg(anchor_R.T @ c['R_cam_rig']))

            new_est = dict(resolved[i][serial])
            new_est['R_cam_rig'] = best['R_cam_rig']
            new_est['t_cam_rig'] = best['t_cam_rig']
            new_est['reproj_err_px'] = best['reproj_err_px']
            new_est['flip_repaired'] = anchor_R is not None
            resolved[i] = dict(resolved[i])
            resolved[i][serial] = new_est

    return resolved


def row_observations(row, serials, tag_to_rig):
    """One manifest row's raw `detections` -> a flat list of
    {'serial', 'tag_id', 'image_points'} across every camera and known tag
    visible that row -- the joint solver's input format. Corners are used
    as-logged (already single_tag_pose.apply_generator_canonical_correction-ed
    at record time, see multi_cam_rig_pose.detect_known_tags). Cameras/tags
    absent or unknown are silently skipped, not an error -- a normal frame only
    has a subset of cameras/tags visible.
    """
    observations = []
    for serial in serials:
        det = row.get('detections', {}).get(serial)
        if not det:
            continue
        for tag_id_str, tag_data in det.get('tags', {}).items():
            tag_id = int(tag_id_str)
            if tag_id not in tag_to_rig:
                continue
            observations.append({
                'serial': serial, 'tag_id': tag_id,
                'image_points': np.array(tag_data['corners'], dtype=np.float64),
            })
    return observations


def seed_pose_for_frame(frame_estimates, world_transforms):
    """The doc's recommended fallback initial guess for the joint solve: "the
    best individual tag-PnP estimate transformed into frame coordinates" --
    picks the camera in `frame_estimates` (per_camera_frame_pose's per-camera
    output, ideally after resolve_single_tag_ambiguities) with the most tags
    seen (ties broken by lowest reprojection error), and composes its
    camera->rig_center pose into world frame. None if `frame_estimates` is
    empty.
    """
    if not frame_estimates:
        return None
    best_serial = max(frame_estimates,
                       key=lambda s: (frame_estimates[s]['num_tags_seen'],
                                      -frame_estimates[s]['reproj_err_px']))
    est = frame_estimates[best_serial]
    R_world_cam, t_world_cam = world_transforms[best_serial]
    return rg.compose_poses(R_world_cam, t_world_cam, est['R_cam_rig'], est['t_cam_rig'])


def _load_session(session_dir, serials=None):
    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    with open(os.path.join(session_dir, 'manifest.jsonl')) as f:
        rows = [json.loads(line) for line in f]

    tag_size_m = camera_meta['tag_size_m']
    rig_geom = camera_meta.get('rig_geometry', {})
    tag_to_rig = rg.build_tag_to_rig_transforms(
        radius_m=rig_geom.get('radius_m', rg.DEFAULT_RADIUS_M),
        tilt_deg=rig_geom.get('tilt_deg', rg.DEFAULT_TILT_DEG),
        # Present only for sessions processed after 2026-10-26; older ones omit
        # it and keep the historical centred-marker assumption.
        tangential_offset_m=rig_geom.get('tangential_offset_m',
                                          rg.DEFAULT_TANGENTIAL_OFFSET_M))

    camera_matrices, dist_coeffs_by_cam = {}, {}
    for serial, meta in camera_meta.items():
        if not isinstance(meta, dict) or 'color_intrinsics' not in meta:
            continue
        camera_matrices[serial] = np.array(meta['color_intrinsics'], dtype=np.float64)
        dist_coeffs_by_cam[serial] = np.array(meta['dist_coeffs'], dtype=np.float64)
    if serials is None:
        serials = list(camera_matrices.keys())

    return rows, camera_meta, tag_to_rig, serials, tag_size_m, camera_matrices, dist_coeffs_by_cam


def session_frame_poses(session_dir, serials=None):
    """Load a Phase-2-recorded session's camera_meta.json + manifest.jsonl and
    compute per_camera_frame_pose for every camera/row. Returns (per_frame,
    tag_to_rig, camera_meta) -- per_frame[i] is {serial: pose_record}, only
    including cameras that saw >=1 known tag that row.

    No longer the fusion path itself (see fuse_session_joint) -- kept as the
    seed-pose source for frames where the joint solve has no previous solved
    pose to warm-start from.
    """
    rows, camera_meta, tag_to_rig, serials, tag_size_m, camera_matrices, dist_coeffs_by_cam = \
        _load_session(session_dir, serials)

    per_frame = []
    for row in rows:
        frame_estimates = {}
        for serial in serials:
            det = row.get('detections', {}).get(serial)
            if not det:
                continue
            est = per_camera_frame_pose(det.get('tags', {}), tag_size_m, tag_to_rig,
                                         camera_matrices[serial], dist_coeffs_by_cam[serial])
            if est is not None:
                frame_estimates[serial] = est
        per_frame.append(frame_estimates)
    return per_frame, tag_to_rig, camera_meta


def fuse_session_joint(session_dir, world_serial, serials=None, robust_scale_px=5.0):
    """End-to-end Phase 7 spatial fusion for one recorded session, per
    _doc/multicamera_apriltag_pose_fusion_and_smoothing.md Section 1: at every
    timestamp, jointly solve one T_{world<-rig} from ALL visible
    (camera, tag, corner) observations at once (joint_pose_fusion), warm-started
    from the previous solved frame -- falling back to seed_pose_for_frame's
    per-camera estimate (after resolve_single_tag_ambiguities) for the first
    solvable frame or right after a gap.

    Reuses the session's own embedded `fitted_extrinsics` (camera_meta.json),
    same precedent as board_pose.py, rather than re-reading the live (possibly
    since-changed) fitted_extrinsics.json.

    Returns a list, one entry per manifest row: {'R', 't', 'info'} (info is
    solve_joint_multi_camera_pose's diagnostics: final_rms_px,
    num_observations, num_iterations, corner_weights) or None for a frame with
    no visible known tag anywhere (a gap).
    """
    rows, camera_meta, tag_to_rig, serials, tag_size_m, camera_matrices, dist_coeffs_by_cam = \
        _load_session(session_dir, serials)

    per_frame_estimates = []
    for row in rows:
        frame_estimates = {}
        for serial in serials:
            det = row.get('detections', {}).get(serial)
            if not det:
                continue
            est = per_camera_frame_pose(det.get('tags', {}), tag_size_m, tag_to_rig,
                                         camera_matrices[serial], dist_coeffs_by_cam[serial])
            if est is not None:
                frame_estimates[serial] = est
        per_frame_estimates.append(frame_estimates)

    repaired_estimates = resolve_single_tag_ambiguities(per_frame_estimates, serials)

    edges = rig_fusion.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world_transforms = rig_fusion.build_world_transforms(edges, world_serial, serials)

    fused = []
    last_pose = None
    for row, frame_estimates in zip(rows, repaired_estimates):
        observations = row_observations(row, serials, tag_to_rig)
        if not observations:
            fused.append(None)
            continue

        init = last_pose if last_pose is not None else seed_pose_for_frame(
            frame_estimates, world_transforms)
        if init is None:
            fused.append(None)
            continue
        init_R, init_t = init

        R_fit, t_fit, info = solve_joint_multi_camera_pose(
            observations, world_transforms, tag_to_rig, tag_size_m, camera_matrices,
            dist_coeffs_by_cam, init_R, init_t, robust_scale_px=robust_scale_px)
        fused.append({'R': R_fit, 't': t_fit, 'info': info})
        last_pose = (R_fit, t_fit)

    return fused
