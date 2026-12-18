"""Offline playback of a recorded session (plan Phase 9): plays back
data/<session>/manifest.jsonl + frames/<serial>/rgb_*.png with the tracked rig-center pose
and tactile-point pose redrawn over each camera tile, plus the per-timestep force reading as
on-screen text -- so a capture can be checked by eye instead of only by parsing manifest.jsonl
numbers by hand (Phase 6's breakpoint method).

The recorder (multimodal_recorder.py) writes the *raw* camera frame each timestep -- no overlay
was burned in at record time -- so this script redraws it, reusing exactly the same
rig_geometry.compose_poses + cv2.drawFrameAxes logic rig_fusion_live.py's live loop uses for the
rig-center axes and tactile gizmo.

Gap visibility: a row's rig/tactile overlay is only drawn when that row's pose is non-null --
skipped (not "hold last") when null, matching the "gap should be visible, not masked" principle
Phase 6 already established for recording.

tactile_pose: manifest rows from Phase 7 onward carry a "tactile_pose" field recorded directly
(already composed with rig_geometry.tactile_point_in_rig_frame()'s offset by
rig_fusion_live.py's --record branch) -- preferred over recomputing it here. Older manifests
(e.g. data/phase6_breakpoint/, recorded before Phase 7 landed) have no such key at all, not just
a null value -- see tactile_pose_for_row's key-presence check.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_fusion as rf
import rig_geometry as rg
from single_tag_pose import MEASURED_TAG_SIZE_M
from view_utils import tile_grid

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'camera_calibration'))
from utils import calib_io

DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')
DEFAULT_EXTRINSICS = os.path.join(os.path.dirname(__file__), '..', 'rig_tracking',
                                   'data', 'fitted_extrinsics.json')
FORCE_AXIS_NAMES = ('Fx', 'Fy', 'Fz')
WINDOW_NAME = "playback_session (top: cam1, cam2 | bottom: cam3)"


def _pose_from_json(pose_json):
    if pose_json is None:
        return None
    return np.array(pose_json['R']), np.array(pose_json['t'])


def world_rig_pose(row, pose_field='rig_pose'):
    """Row's world-frame rig-center pose, or None when no fused estimate that tick.

    `pose_field` selects which manifest key to read -- defaults to the raw 'rig_pose',
    but Phase 7's smooth_session.py adds a 'rig_pose_smoothed' field alongside it in the
    SAME row (never overwriting the raw field), so passing pose_field='rig_pose_smoothed'
    lets a caller render the smoothed trajectory from the same manifest/session directory
    used for the raw one.
    """
    if pose_field != 'rig_pose' and pose_field not in row:
        raise ValueError(f'missing selected pose field: {pose_field}')
    return _pose_from_json(row.get(pose_field))


def paired_tactile_field(pose_field, tactile_field=None):
    """One source selects both poses; 'derive' explicitly ignores stored tactile data."""
    if pose_field != 'rig_pose' and not pose_field.startswith('rig_pose_'):
        raise ValueError("pose field must be rig_pose or rig_pose_<source>")
    matching = pose_field.replace('rig_pose', 'tactile_pose', 1)
    if tactile_field not in (None, matching, 'derive'):
        raise ValueError(f"pose provenance mismatch: {pose_field} requires {matching} or derive")
    return matching if tactile_field is None else tactile_field


def tactile_pose_for_row(row, tactile_offset, tactile_field=None, pose_field='rig_pose'):
    """Resolve one coherent pose chain, retaining nulls and historical raw behavior.

    Corrected stored fields must be paired by source and, when geometry is supplied,
    agree with T_rig_from_tactile. Missing corrected fields are errors. Explicit
    'derive' requires geometry and composes only the selected rig pose. Stored null
    tactile poses remain null. Raw-only legacy manifests may derive a missing key.
    """
    field = paired_tactile_field(pose_field, tactile_field)
    if field == 'derive' and tactile_offset is None:
        raise ValueError("derive requires explicitly selected tactile geometry/offset")
    rig_pose = world_rig_pose(row, pose_field=pose_field)
    if pose_field != 'rig_pose' and rig_pose is None:
        return None
    if field != 'derive' and field in row:
        tactile = _pose_from_json(row[field])
        if tactile is not None and pose_field != 'rig_pose' and tactile_offset is not None:
            expected = rg.compose_poses(*rig_pose, *tactile_offset)
            if not all(np.allclose(a, b, atol=1e-9, rtol=0)
                       for a, b in zip(tactile, expected)):
                raise ValueError(f"{field} disagrees with selected rig/geometry transform")
        return tactile
    if field != 'derive' and pose_field != 'rig_pose':
        raise ValueError(f"missing {field}; select derive with explicit tactile geometry")
    if rig_pose is None:
        return None
    if tactile_offset is None:
        raise ValueError("missing tactile geometry/offset")
    return rg.compose_poses(*rig_pose, *tactile_offset)


def camera_overlay_poses(row, world_transforms, tactile_offset):
    """For one manifest row, compute each camera's rig-center axes pose
    (R_cam_rig, t_cam_rig) and tactile-point pose (R_cam_tactile, t_cam_tactile) in that
    camera's own frame -- or None for either when no fused estimate exists this tick.

    Pure function, independent of cv2/display, so it's checkable against known rig poses
    without a window -- same testable/untestable split as rig_fusion_live.py's
    should_record/build_rig_pose_msg.
    """
    rig_pose = world_rig_pose(row)
    tactile_pose = tactile_pose_for_row(row, tactile_offset)
    overlays = {}
    for serial, (R_world_cam, t_world_cam) in world_transforms.items():
        R_cam_world, t_cam_world = rg.invert_pose(R_world_cam, t_world_cam)
        cam_rig = None
        if rig_pose is not None:
            R_rig, t_rig = rig_pose
            cam_rig = rg.compose_poses(R_cam_world, t_cam_world, R_rig, t_rig)
        cam_tactile = None
        if tactile_pose is not None:
            R_tac, t_tac = tactile_pose
            cam_tactile = rg.compose_poses(R_cam_world, t_cam_world, R_tac, t_tac)
        overlays[serial] = {'rig': cam_rig, 'tactile': cam_tactile}
    return overlays


def infer_fps(rows, default_fps=10.0):
    """Playback rate inferred from consecutive recorded timestamps (median dt), so default
    playback matches the rate --record-hz actually achieved rather than a guessed constant.
    Falls back to default_fps with fewer than 2 rows or no positive delta (e.g. a
    single-row/corrupted manifest)."""
    ts = [row['t'] for row in rows]
    deltas = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    if not deltas:
        return default_fps
    return 1.0 / float(np.median(deltas))


def force_summary_text(forces):
    """One-line force summary for on-screen display: the taxel/axis with the
    largest-magnitude reading this row, and its signed value. None when no tactile
    reading was available yet that tick (mirrors the rig/tactile pose null convention)."""
    if forces is None:
        return None
    forces = np.asarray(forces, dtype=float)
    taxel, axis = np.unravel_index(np.argmax(np.abs(forces)), forces.shape)
    return f"peak force: taxel {taxel} {FORCE_AXIS_NAMES[axis]}={forces[taxel, axis]:+.2f}N"


def load_manifest(session_dir):
    manifest_path = os.path.join(session_dir, 'manifest.jsonl')
    with open(manifest_path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_cameras(serials, calib_dir):
    cams = {}
    for serial in serials:
        calib_path = os.path.join(calib_dir, f'calib_param_{serial}.json')
        calib_param = calib_io.load_camera_param(calib_path)
        cams[serial] = {'camera_matrix': calib_param['intrinsics'],
                         'dist_coeffs': calib_param['distortion']}
    return cams


def draw_camera_tile(session_dir, row, serial, cam, overlay, tag_size):
    image_path = os.path.join(session_dir, row['image_paths'][serial])
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"could not read frame image: {image_path}")
    display = image.copy()

    if overlay['rig'] is not None:
        R_cam_rig, t_cam_rig = overlay['rig']
        rvec_cam_rig, _ = cv2.Rodrigues(R_cam_rig)
        cv2.drawFrameAxes(display, cam['camera_matrix'], cam['dist_coeffs'],
                           rvec_cam_rig, t_cam_rig, tag_size)
        status, color = "rig pose", (0, 255, 0)
    else:
        status, color = "no rig pose", (0, 0, 255)
    cv2.putText(display, f"{serial} idx={row['index']} {status}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    if overlay['tactile'] is not None:
        R_cam_tac, t_cam_tac = overlay['tactile']
        rvec_cam_tac, _ = cv2.Rodrigues(R_cam_tac)
        cv2.drawFrameAxes(display, cam['camera_matrix'], cam['dist_coeffs'],
                           rvec_cam_tac, t_cam_tac, tag_size * 0.5)
        label_point, _ = cv2.projectPoints(np.zeros((1, 3)), rvec_cam_tac, t_cam_tac,
                                            cam['camera_matrix'], cam['dist_coeffs'])
        label_x, label_y = label_point.ravel()
        cv2.putText(display, "tactile", (int(label_x), int(label_y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
    return display


def build_frame(session_dir, row, serials, cams, world_transforms, tactile_offset, tag_size,
                 scale):
    overlays = camera_overlay_poses(row, world_transforms, tactile_offset)
    tiles = [draw_camera_tile(session_dir, row, serial, cams[serial], overlays[serial], tag_size)
             for serial in serials]
    grid = tile_grid(tiles, scale=scale)

    force_text = force_summary_text(row.get('forces'))
    if force_text is not None:
        cv2.putText(grid, force_text, (10, grid.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return grid


def export_video(session_dir, rows, serials, cams, world_transforms, tactile_offset, tag_size,
                  scale, fps, output_path):
    """Write every row's overlay frame to output_path as a video, in order, once through --
    no pause/step controls, since this is a batch export rather than the interactive loop in
    main(). Returns False (and leaves no file behind) when rows is empty, since a VideoWriter
    can't be sized without at least one built frame."""
    writer = None
    for row in rows:
        grid = build_frame(session_dir, row, serials, cams, world_transforms, tactile_offset,
                            tag_size, scale)
        if writer is None:
            height, width = grid.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        writer.write(grid)
    if writer is None:
        return False
    writer.release()
    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description='Offline playback of a recorded session (plan Phase 9): synchronized '
                    'multi-camera video with the tracked rig/tactile pose redrawn and force '
                    'shown as on-screen text.')
    parser.add_argument('session', type=str, help='Session directory, e.g. data/phase6_breakpoint')
    parser.add_argument('--serials', nargs=3, default=list(DEFAULT_SERIALS),
                         metavar=('CAM1', 'CAM2', 'CAM3'))
    parser.add_argument('--world-serial', default=None, type=str,
                         help='Camera whose frame the recorded rig_pose is expressed in. '
                              'Default: the first --serials entry (matches '
                              'rig_fusion_live.py\'s default).')
    parser.add_argument('--extrinsics', default=DEFAULT_EXTRINSICS, type=str,
                         help='Path to compute_extrinsics.py output JSON.')
    parser.add_argument('--tag-size', default=MEASURED_TAG_SIZE_M, type=float,
                         help='Tag black-square edge length in meters (axis-gizmo size).')
    parser.add_argument('--tactile-offset-m', default=rg.DEFAULT_TACTILE_OFFSET_M, type=float,
                         help='rig_center -> tactile_point offset, meters (fallback path only, '
                              'for manifests recorded before Phase 7 added the tactile_pose '
                              'field).')
    parser.add_argument('--calib-dir',
                         default=os.path.join(os.path.dirname(__file__), '..',
                                               'camera_calibration', 'data'),
                         type=str, help='Directory containing calib_param_<serial>.json.')
    parser.add_argument('--fps', default=None, type=float,
                         help='Playback rate. Default: inferred from the manifest\'s own '
                              'recorded timestamps (median frame-to-frame delta).')
    parser.add_argument('--scale', default=0.5, type=float,
                         help='Shrink each tile by this factor before display.')
    parser.add_argument('--save-video', default=None, type=str,
                         help='Also write the full session to this video file (e.g. out.mp4), '
                              'one frame per manifest row, before starting the interactive '
                              'space/n/p/q playback below.')
    return parser.parse_args()


def main():
    args = parse_args()
    world_serial = args.world_serial or args.serials[0]

    rows = load_manifest(args.session)
    if not rows:
        raise ValueError(f"empty manifest: {args.session}")
    fps = args.fps if args.fps is not None else infer_fps(rows)
    delay_ms = max(int(round(1000.0 / fps)), 1)
    print(f"Loaded {len(rows)} rows from {args.session}, playback fps={fps:.1f} "
          f"({sum(1 for r in rows if r.get('rig_pose') is not None)} with a fused rig pose)")

    cams = load_cameras(args.serials, args.calib_dir)
    edges = rf.load_fitted_extrinsics(args.extrinsics)
    world_transforms = rf.build_world_transforms(edges, world_serial, args.serials)
    tactile_offset = rg.tactile_point_in_rig_frame(args.tactile_offset_m)

    if args.save_video:
        wrote = export_video(args.session, rows, args.serials, cams, world_transforms,
                              tactile_offset, args.tag_size, args.scale, fps, args.save_video)
        print(f"--save-video: wrote {len(rows)} frames to {args.save_video} ({fps:.1f} fps)"
              if wrote else "--save-video: no rows to export.")

    print("Playback controls: space=pause/resume, n/p=step frame (while paused), q=quit.")
    index = 0
    paused = False
    try:
        while 0 <= index < len(rows):
            row = rows[index]
            grid = build_frame(args.session, row, args.serials, cams, world_transforms,
                                tactile_offset, args.tag_size, args.scale)
            cv2.imshow(WINDOW_NAME, grid)

            key = cv2.waitKey(0 if paused else delay_ms) & 0xFF
            if key == ord('q'):
                break
            if key == ord(' '):
                paused = not paused
                continue
            if paused:
                if key == ord('n'):
                    index += 1
                elif key == ord('p'):
                    index -= 1
                continue
            index += 1
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
