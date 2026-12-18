"""3-camera fused rig-pose viewer (plan step 6): runs the same per-camera
detection as multi_cam_rig_pose.py (step 4), then combines whichever cameras see
a known tag this frame into one world-frame pose via rig_fusion.fuse_rig_estimates,
weighted by reprojection error + tag count, and lightly smooths it across frames
with rig_fusion.TemporalSmoother.

World frame = one chosen camera's own frame (--world-serial, default the first
--serials entry). Cross-camera transforms come from --extrinsics
(compute_extrinsics.py's fitted_extrinsics.json, plan step 5) -- NOT YET checked
against a tape-measured baseline (see the plan's "Note on step 5 verification",
deferred to after the step 7 robustness pass), so the fused pose inherits
whatever error that leaves in the extrinsics.

This path selects ONE tag per camera, averages poses, then smooths temporally.
It is NOT the offline joint all-corner solver. A missing fused pose is recorded
as null and no rig/tactile overlay is drawn. The 142.2 mm live tactile offset
and identity sensor rotation are inherited, not physically validated.

Camera ownership conflict (see CLAUDE.md): stop multi_camera.launch first.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import rospy

import rig_fusion as rf
import rig_geometry as rg
import rig_kalman as rk
from multi_cam_rig_pose import detect_known_tags, open_camera, summarize_detections
from single_tag_pose import MEASURED_TAG_SIZE_M, build_object_points
from view_utils import tile_grid

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'multimodal_sync'))
import multimodal_recorder

DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')
DEFAULT_EXTRINSICS = os.path.join(os.path.dirname(__file__), 'data', 'fitted_extrinsics.json')
DEFAULT_RIG_TOPIC = '/rig/pose'
DEFAULT_TACTILE_TOPIC = '/tactile/sensor_data'


def should_record(last_record_time, now, record_hz):
    """Rate-limit gate for --record: True on the first call (last_record_time=None) or once
    1/record_hz seconds have elapsed since the last recorded timestep. Split out as a pure
    function so the gating logic is unit-testable without a live camera/tactile/rospy loop."""
    if last_record_time is None:
        return True
    return (now - last_record_time) >= (1.0 / record_hz) - 1e-9


def build_smoother(smoother_name, alpha):
    """Construct the pose smoother named by --smoother (plan Phase 8). Split out
    for unit-testability, same precedent as should_record/build_rig_pose_msg."""
    if smoother_name == 'kalman':
        return rk.RigPoseKalmanFilter()
    return rf.TemporalSmoother(alpha=alpha)


def rs_intrinsics_to_dict(intrinsics):
    """rs.intrinsics -> plain dict for camera_meta.json (Phase 2/C3); None passes
    through unchanged (depth disabled, or no frame has arrived yet to derive it)."""
    if intrinsics is None:
        return None
    return {
        'width': intrinsics.width, 'height': intrinsics.height,
        'fx': intrinsics.fx, 'fy': intrinsics.fy,
        'ppx': intrinsics.ppx, 'ppy': intrinsics.ppy,
        'model': str(intrinsics.model), 'coeffs': list(intrinsics.coeffs),
    }


def git_commit_hash():
    """Best-effort current commit for camera_meta.json's reproducibility record;
    None (not raised) if git is unavailable or this isn't a git checkout."""
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=os.path.dirname(__file__),
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def build_camera_meta(cams, args, width, height):
    """One-shot data/<session>/camera_meta.json contents (Phase 2/C3): per-serial
    intrinsics + depth_scale, the fitted_extrinsics.json contents in force at record
    time, --tag-size, rig geometry constants, and the git commit -- so a session is
    reproducible without guessing which calibration was live."""
    with open(args.extrinsics) as f:
        fitted_extrinsics = json.load(f)
    per_camera = {}
    for cam in cams:
        per_camera[cam['serial']] = {
            'color_intrinsics': np.asarray(cam['camera_matrix']).tolist(),
            'dist_coeffs': np.asarray(cam['dist_coeffs']).tolist(),
            'depth_scale': cam['depth_scale'],
            'depth_intrinsics': rs_intrinsics_to_dict(cam['depth_intrinsics']),
            'image_size': [width, height],
        }
    meta = dict(per_camera)
    meta['fitted_extrinsics'] = fitted_extrinsics
    meta['tag_size_m'] = args.tag_size
    # Pin the FULL rig model, not just radius/tilt. The tangential offset (the
    # markers being glued corner-aligned rather than centred, see
    # marker_placement.py) is part of the geometry a session must be
    # reinterpretable with -- if it is left to the module default, changing that
    # default later silently reinterprets every already-recorded session.
    meta['rig_geometry'] = {'radius_m': args.radius, 'tilt_deg': args.tilt_deg,
                             'tangential_offset_m': getattr(args, 'tangential_offset_m', rg.DEFAULT_TANGENTIAL_OFFSET_M)}
    meta['geometry_profile'] = getattr(args, 'geometry_profile', None)
    meta['tactile_offset_m'] = getattr(args, 'tactile_offset_m', rg.DEFAULT_TACTILE_OFFSET_M)
    meta['git_commit'] = git_commit_hash()
    return meta


def build_rig_pose_msg(R, t, frame_id, stamp):
    """geometry_msgs/PoseStamped from a fused (R, t) world-frame rig pose. Split out from
    main()'s --publish-ros branch so Phase 5's sync work can unit-test the R/t -> quaternion
    conversion (test_rig_fusion_live.py) without rospy.init_node()/a live topic."""
    import tf.transformations as tft
    from geometry_msgs.msg import Pose, PoseStamped, Point, Quaternion

    M = np.eye(4)
    M[:3, :3] = R
    qx, qy, qz, qw = tft.quaternion_from_matrix(M)

    msg = PoseStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.pose = Pose(position=Point(x=t[0], y=t[1], z=t[2]),
                     orientation=Quaternion(x=qx, y=qy, z=qz, w=qw))
    return msg


def parse_args():
    parser = argparse.ArgumentParser(
        description='3-camera fused + temporally-smoothed rig pose (plan step 6).')
    parser.add_argument('--serials', nargs=3, default=list(DEFAULT_SERIALS),
                         metavar=('CAM1', 'CAM2', 'CAM3'))
    parser.add_argument('--world-serial', default=None, type=str,
                         help='Camera whose frame is the fusion world frame. '
                              'Default: the first --serials entry.')
    parser.add_argument('--extrinsics', default=DEFAULT_EXTRINSICS, type=str,
                         help='Path to compute_extrinsics.py output JSON.')
    parser.add_argument('--tag-size', default=MEASURED_TAG_SIZE_M, type=float,
                         help='Tag black-square edge length in meters.')
    parser.add_argument('--radius', default=rg.DEFAULT_RADIUS_M, type=float,
                         help='Tag center distance from tube axis, meters.')
    parser.add_argument('--tilt-deg', default=rg.DEFAULT_TILT_DEG, type=float,
                         help='Tag normal tilt from purely radial toward axial, degrees.')
    parser.add_argument('--alpha', default=0.5, type=float,
                         help='TemporalSmoother weight on the newest fused estimate '
                              '(1.0 = no smoothing, smaller = smoother but laggier). '
                              '--smoother ema only.')
    parser.add_argument('--smoother', choices=['ema', 'kalman'], default='ema',
                         help='Pose smoothing strategy (plan Phase 8): "ema" is the '
                              'existing TemporalSmoother (default, unchanged behavior); '
                              '"kalman" is the new 6-DOF constant-velocity '
                              'RigPoseKalmanFilter with jump-rejection (rig_kalman.py).')
    parser.add_argument('--width', default=640, type=int, help='Color stream width.')
    parser.add_argument('--height', default=480, type=int, help='Color stream height.')
    parser.add_argument('--fps', default=30, type=int, help='Color stream fps.')
    parser.add_argument('--enable-depth', action='store_true',
                         help='Also stream + align + record depth (Phase 2/C2-C3). Off by '
                              'default so plain fusion-viewing (no --record) or RGB-only '
                              'recording sessions see no bandwidth/CPU change.')
    parser.add_argument('--depth-width', default=848, type=int)
    parser.add_argument('--depth-height', default=480, type=int)
    parser.add_argument('--depth-fps', default=30, type=int)
    parser.add_argument('--calib-dir',
                         default=os.path.join(os.path.dirname(__file__), '..',
                                               'camera_calibration', 'data'),
                         type=str, help='Directory containing calib_param_<serial>.json.')
    parser.add_argument('--dict', default='DICT_APRILTAG_36h11', type=str,
                         help='cv2.aruco predefined dictionary name.')
    parser.add_argument('--scale', default=0.5, type=float,
                         help='Shrink each tile by this factor before display.')
    parser.add_argument('--publish-ros', action='store_true',
                         help='Also publish the fused rig pose as geometry_msgs/PoseStamped '
                              '(plan Phase 5) so downstream nodes can sync it against camera '
                              'and tactile topics. Requires a roscore.')
    parser.add_argument('--rig-topic', default=DEFAULT_RIG_TOPIC,
                         help='Topic to publish the fused rig pose on (--publish-ros only).')
    parser.add_argument('--record', action='store_true',
                         help='Also record the synchronized (camera frames, rig pose, tactile '
                              'force) tuple per output timestep to data/<output>/ (plan Phase '
                              '6). Runs in-process -- avoids the confirmed camera-ownership '
                              'conflict with multi_camera.launch (see module docstring) -- so '
                              'rig pose and camera frames come from this same loop; tactile '
                              'force is the latest /tactile/sensor_data message (no baseline '
                              'correction, see multimodal_recorder.py). Requires a roscore and '
                              'a running xela_bridge_node publishing --tactile-topic.')
    parser.add_argument('--output', default=None, type=str,
                         help='Session name for --record output (data/<output>/). Required with '
                              '--record.')
    parser.add_argument('--record-hz', default=10.0, type=float,
                         help='Max recording rate in Hz, independent of the camera/tactile '
                              'rates (--record only).')
    parser.add_argument('--tactile-topic', default=DEFAULT_TACTILE_TOPIC,
                         help='xela_msgs/SensorData topic to record force from (--record only).')
    parser.add_argument('--geometry-config', default=None, help='Explicit measured rig geometry JSON')
    args = parser.parse_args()
    if args.record and not args.geometry_config:
        parser.error('--record requires --geometry-config')
    if args.record and args.output and os.path.exists(args.output) and os.listdir(args.output):
        parser.error('recording output must be new or empty')
    if args.geometry_config:
        from geometry_config import resolve_geometry
        args.tactile_offset_m, _, args.geometry_profile = resolve_geometry(args.geometry_config)
        model = args.geometry_profile['rig_model']
        args.radius = model['radius_m']
        args.tilt_deg = model['tilt_deg']
        args.tangential_offset_m = model['tangential_offset_m']
    if args.record and not args.output:
        parser.error('--record requires --output')
    return args


def format_elapsed(seconds):
    """Elapsed time as MM:SS, clamped at zero and counting past an hour.

    Rendered on the live window so the operator can follow Phase 11's
    pre-committed protocol (45 s rest hold, then timed press/hold/release
    cycles) without a stopwatch. Added 2026-10-11 after the first C10 take
    drifted badly from the script -- the rest hold came out 17.4 s instead of
    45 s and there were 5 pokes instead of 4, because nothing in the window
    told the operator how far in they were.
    """
    seconds = max(0.0, float(seconds))
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def timer_box_rect(image_shape, text_size, margin=12, padding=10):
    """Top-centre placement for the timer box: (box_rect, text_origin).

    Pure so the geometry is testable without a window. The box is centred
    horizontally and clamped to stay inside the image, so a long string or a
    narrow frame cannot push it off-screen (where it would be useless and
    silently so).
    """
    height, width = image_shape[0], image_shape[1]
    text_w, text_h = text_size
    box_w = min(text_w + 2 * padding, width)
    box_h = min(text_h + 2 * padding, height)
    x0 = max(0, (width - box_w) // 2)
    y0 = max(0, margin if margin + box_h <= height else height - box_h)
    rect = (x0, y0, x0 + box_w, y0 + box_h)
    origin = (x0 + padding, y0 + box_h - padding)
    return rect, origin


def draw_timer(image, elapsed_s, recording=True, font_scale=1.6, thickness=3):
    """Draw the elapsed-time box onto `image` in place and return it."""
    label = format_elapsed(elapsed_s)
    if not recording:
        label += "  (not recording)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
    (x0, y0, x1, y1), origin = timer_box_rect(image.shape, (text_w, text_h))
    cv2.rectangle(image, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.rectangle(image, (x0, y0), (x1, y1),
                  (0, 220, 0) if recording else (120, 120, 120), 2)
    cv2.putText(image, label, origin, font, font_scale,
                (0, 255, 0) if recording else (200, 200, 200), thickness,
                cv2.LINE_AA)
    return image


def main():
    args = parse_args()
    world_serial = args.world_serial or args.serials[0]

    tag_to_rig = rg.build_tag_to_rig_transforms(radius_m=args.radius, tilt_deg=args.tilt_deg, tangential_offset_m=getattr(args, "tangential_offset_m", rg.DEFAULT_TANGENTIAL_OFFSET_M))
    R_rig_tactile, t_rig_tactile = rg.tactile_point_in_rig_frame(getattr(args, "tactile_offset_m", rg.DEFAULT_TACTILE_OFFSET_M))
    edges = rf.load_fitted_extrinsics(args.extrinsics)
    world_transforms = rf.build_world_transforms(edges, world_serial, args.serials)
    print(f"World frame = {world_serial}. Loaded extrinsics for pairs: {sorted(edges.keys())}")

    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    object_points = build_object_points(args.tag_size)
    smoother = build_smoother(args.smoother, args.alpha)

    if args.publish_ros or args.record:
        rospy.init_node('rig_fusion_live', anonymous=True)

    rig_pub = None
    if args.publish_ros:
        from geometry_msgs.msg import PoseStamped

        rig_pub = rospy.Publisher(args.rig_topic, PoseStamped, queue_size=10)
        print(f"--publish-ros: publishing fused rig pose on {args.rig_topic}")

    cams = []
    try:
        for serial in args.serials:
            print(f"Starting {serial}...")
            cams.append(open_camera(serial, args.calib_dir, args.width, args.height,
                                     args.fps, aruco_dict, enable_depth=args.enable_depth,
                                     depth_width=args.depth_width, depth_height=args.depth_height,
                                     depth_fps=args.depth_fps))
    except Exception:
        for cam in cams:
            cam['pipeline'].stop()
        raise

    recorder = None
    latest_force = {'forces': None}
    last_record_time = None
    record_t0 = None          # zeroed on the first recorded timestep (see draw_timer)
    loop_t0 = time.time()
    if args.record:
        from xela_msgs.msg import SensorData

        camera_meta = build_camera_meta(cams, args, args.width, args.height)
        recorder = multimodal_recorder.MultimodalRecorder(
            args.output, args.serials, camera_meta=camera_meta)

        def _tactile_callback(msg):
            latest_force['forces'] = np.asarray(msg.calibrated, dtype=np.float32).reshape(4, 3)

        rospy.Subscriber(args.tactile_topic, SensorData, _tactile_callback)
        print(f"--record: writing frames+pose+force to data/{args.output}/ "
              f"(rate-limited to {args.record_hz}Hz, tactile from {args.tactile_topic}, "
              f"depth {'enabled' if args.enable_depth else 'disabled'})")

    print("Streaming 3 cameras. Press 'q' in any window to quit.")
    try:
        while not rospy.is_shutdown():
            estimates = {}
            displays = {}
            detections = {}

            for cam in cams:
                frames = cam['pipeline'].poll_for_frames()
                if frames.size() != 0:
                    color_frame = frames.get_color_frame()
                    if color_frame:
                        cam['last_image'] = np.asanyarray(color_frame.get_data())
                    if cam['align'] is not None:
                        depth_frame = cam['align'].process(frames).get_depth_frame()
                        if depth_frame:
                            cam['last_depth'] = np.asanyarray(depth_frame.get_data())

                image = cam['last_image']
                display = image.copy()

                records = detect_known_tags(image, cam['detector'], object_points, tag_to_rig,
                                             cam['camera_matrix'], cam['dist_coeffs'])
                est = summarize_detections(records)
                detections[cam['serial']] = {
                    'tags': {r['tag_id']: {'corners': r['corners'],
                                            'reproj_err_px': r['reproj_err_px']}
                             for r in records},
                    'per_camera_rig_pose': (est['R_cam_rig'], est['t_cam_rig'])
                    if est is not None else None,
                    'num_tags': len(records),
                }
                if est is not None:
                    estimates[cam['serial']] = est
                    cv2.putText(display, f"{cam['serial']} tag {est['tag_id']} "
                                          f"({est['num_tags_seen']} detected; 1 used) "
                                          f"err={est['reproj_err_px']:.2f}px",
                                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                else:
                    cv2.putText(display, f"{cam['serial']} no known tag",
                                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

                displays[cam['serial']] = display

            fused = rf.fuse_rig_estimates(estimates, world_transforms)
            rig_pose_for_record = None
            tactile_pose_for_record = None
            if fused is not None:
                R_smoothed, t_smoothed = smoother.update(fused['R'], fused['t'])
                rig_pose_for_record = (R_smoothed, t_smoothed)
                tactile_pose_for_record = rg.compose_poses(
                    R_smoothed, t_smoothed, R_rig_tactile, t_rig_tactile)
                dist_m = float(np.linalg.norm(t_smoothed))
                weight_str = ", ".join(f"{s}:{w:.1f}" for s, w in fused['weights'].items())
                print(f"single-tag/camera averaged (NOT joint; world={world_serial}) dist={dist_m * 100:.1f}cm "
                      f"weights=[{weight_str}]")

                if rig_pub is not None:
                    rig_pub.publish(build_rig_pose_msg(
                        R_smoothed, t_smoothed, world_serial, rospy.Time.now()))

                for cam in cams:
                    R_world_cam, t_world_cam = world_transforms[cam['serial']]
                    R_cam_world, t_cam_world = rg.invert_pose(R_world_cam, t_world_cam)
                    R_cam_rig, t_cam_rig = rg.compose_poses(
                        R_cam_world, t_cam_world, R_smoothed, t_smoothed)
                    rvec_cam_rig, _ = cv2.Rodrigues(R_cam_rig)
                    cv2.drawFrameAxes(displays[cam['serial']], cam['camera_matrix'],
                                       cam['dist_coeffs'], rvec_cam_rig, t_cam_rig, args.tag_size)

                    R_cam_tactile, t_cam_tactile = rg.compose_poses(
                        R_cam_rig, t_cam_rig, R_rig_tactile, t_rig_tactile)
                    rvec_cam_tactile, _ = cv2.Rodrigues(R_cam_tactile)
                    cv2.drawFrameAxes(displays[cam['serial']], cam['camera_matrix'],
                                       cam['dist_coeffs'], rvec_cam_tactile, t_cam_tactile,
                                       args.tag_size * 0.5)
                    label_point, _ = cv2.projectPoints(
                        np.zeros((1, 3)), rvec_cam_tactile, t_cam_tactile,
                        cam['camera_matrix'], cam['dist_coeffs'])
                    label_x, label_y = label_point.ravel()
                    cv2.putText(displays[cam['serial']], "tactile (profile; lab acceptance pending)",
                                (int(label_x), int(label_y) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

            if recorder is not None:
                now = time.time()
                if should_record(last_record_time, now, args.record_hz):
                    recorder.add_timestep(
                        t=now,
                        images={cam['serial']: cam['last_image'] for cam in cams},
                        rig_pose=rig_pose_for_record,
                        forces=latest_force['forces'],
                        tactile_pose=tactile_pose_for_record,
                        depth_images={cam['serial']: cam['last_depth'] for cam in cams},
                        detections=detections)
                    last_record_time = now
                    if record_t0 is None:
                        record_t0 = now

            tiles = [displays[cam['serial']] for cam in cams]
            grid = tile_grid(tiles, scale=args.scale)
            if recorder is not None:
                # Zero the clock on the first *recorded* frame, not on window
                # open, so what the operator reads matches the session's own
                # timeline (manifest t - t[0]) exactly.
                draw_timer(grid, 0.0 if record_t0 is None else time.time() - record_t0,
                           recording=record_t0 is not None)
            else:
                draw_timer(grid, time.time() - loop_t0, recording=False)
            cv2.imshow("rig_fusion_live: single tag/camera + averaging, NOT joint", grid)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        for cam in cams:
            cam['pipeline'].stop()
        if recorder is not None:
            recorder.close()
            print(f"--record: wrote {len(recorder)} timesteps to data/{args.output}/")
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
