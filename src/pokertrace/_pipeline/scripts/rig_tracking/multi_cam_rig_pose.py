"""3-camera independent rig-center pose reporting (plan step 4) plus camera-pair
relative-pose data recording for later extrinsics fitting (plan step 5, method b --
reuse the rig itself, no ChArUco board needed; classic pairwise ChArUco calibration
is deferred, see plan).

Each of the 3 D415 pipelines runs its own tag detection independently and reports
its own camera->rig_center pose whenever it sees a known tag (id 0/1/2) -- this is
step 4. There is no hardware sync between the 3 cameras (see CLAUDE.md gotcha #7),
so "simultaneous" here means "same software loop iteration," which is close enough
for this purpose (the rig is expected to be moved slowly by hand during a capture
session, not tracked at speed).

Whenever >=2 cameras have a valid rig_center estimate in the same iteration, this
also computes the camera_a->camera_b relative pose for each such pair (via
rig_geometry.relative_camera_pose, which cancels out the common rig_center
reference) and appends one JSONL record per pair per iteration to --output.
Accumulate samples across many rig placements/orientations, covering the rig
being seen by each pair of cameras from a variety of relative angles, then run
compute_extrinsics.py to fit an averaged extrinsic per camera pair.

Camera ownership conflict (see CLAUDE.md): stop multi_camera.launch first.
"""
import argparse
import itertools
import json
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'camera_calibration'))
from utils import calib_io

import rig_geometry as rg
from multi_tag_pnp import solve_joint_multi_tag_pnp
from single_tag_pose import (MEASURED_TAG_SIZE_M, apply_generator_canonical_correction,
                              build_object_points, solve_planar_pnp)
from view_utils import tile_grid

DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')
DEFAULT_OUTPUT = os.path.join(os.path.dirname(__file__), 'data',
                               'pairwise_extrinsic_samples.jsonl')


def parse_args():
    parser = argparse.ArgumentParser(
        description='3-camera independent rig-center pose (step 4) + camera-pair '
                    'relative-pose recording for extrinsics fitting (step 5b).')
    parser.add_argument('--serials', nargs=3, default=list(DEFAULT_SERIALS),
                         metavar=('CAM1', 'CAM2', 'CAM3'))
    parser.add_argument('--tag-size', default=MEASURED_TAG_SIZE_M, type=float,
                         help='Tag black-square edge length in meters.')
    parser.add_argument('--radius', default=rg.DEFAULT_RADIUS_M, type=float,
                         help='Tag center distance from tube axis, meters.')
    parser.add_argument('--tilt-deg', default=rg.DEFAULT_TILT_DEG, type=float,
                         help='Tag normal tilt from purely radial toward axial, degrees.')
    parser.add_argument('--width', default=640, type=int, help='Color stream width.')
    parser.add_argument('--height', default=480, type=int, help='Color stream height.')
    parser.add_argument('--fps', default=30, type=int, help='Color stream fps.')
    parser.add_argument('--calib-dir',
                         default=os.path.join(os.path.dirname(__file__), '..',
                                               'camera_calibration', 'data'),
                         type=str, help='Directory containing calib_param_<serial>.json.')
    parser.add_argument('--dict', default='DICT_APRILTAG_36h11', type=str,
                         help='cv2.aruco predefined dictionary name.')
    parser.add_argument('--output', default=DEFAULT_OUTPUT, type=str,
                         help='JSONL log appended to whenever >=2 cameras see the '
                              'rig at the same loop iteration. Feed into '
                              'compute_extrinsics.py once enough rig placements '
                              'have been recorded.')
    parser.add_argument('--no-record', action='store_true',
                         help='Disable writing to --output (viewing/debugging only).')
    parser.add_argument('--scale', default=0.5, type=float,
                         help='Shrink each tile by this factor before display, so the '
                              '2-top/1-bottom grid fits on screen. 1.0 = full res.')
    return parser.parse_args()


def detect_known_tags(image, detector, object_points, tag_to_rig, camera_matrix, dist_coeffs):
    """Detect every known tag (id in tag_to_rig) in `image` and solve each one's own
    composed camera->rig_center pose independently. Returns a list of records
    {tag_id, corners (4x2 list), reproj_err_px, ambiguous, R_cam_rig, t_cam_rig},
    one per successfully-solved known tag -- unlike best_rig_estimate below, nothing
    is collapsed down to a single best pick. This is Phase 2's raw per-camera
    detection log (multimodal_recorder.py's `detections` field): offline re-fusion
    needs every tag's independent estimate, not just the frame's single winner.
    """
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return []

    records = []
    for marker_corners, marker_id in zip(corners, ids.flatten()):
        if marker_id not in tag_to_rig:
            continue
        image_points = marker_corners.reshape(4, 2).astype(np.float32)
        image_points = apply_generator_canonical_correction(image_points)
        result = solve_planar_pnp(object_points, image_points, camera_matrix, dist_coeffs)
        if result is None:
            continue
        rvec, tvec, reproj_err_px, ambiguous = result
        R_cam_tag, _ = cv2.Rodrigues(rvec)
        t_cam_tag = tvec.flatten()
        R_tag_rig, t_tag_rig = tag_to_rig[marker_id]
        R_cam_rig, t_cam_rig = rg.camera_to_rig_pose(R_cam_tag, t_cam_tag, R_tag_rig, t_tag_rig)
        records.append({
            'tag_id': int(marker_id),
            'corners': image_points.tolist(),
            'reproj_err_px': float(reproj_err_px),
            'ambiguous': bool(ambiguous),
            'R_cam_rig': R_cam_rig,
            't_cam_rig': t_cam_rig,
        })
    return records


def summarize_detections(records):
    """Reduce detect_known_tags' per-tag records to the single lowest-reproj-error
    tag (ties keep the first, matching best_rig_estimate's prior tie-break), in the
    shape best_rig_estimate has always returned. None if `records` is empty."""
    if not records:
        return None
    best = min(records, key=lambda r: r['reproj_err_px'])
    return {
        'tag_id': best['tag_id'],
        'ambiguous': best['ambiguous'],
        'reproj_err_px': best['reproj_err_px'],
        'num_tags_seen': len(records),
        'R_cam_rig': best['R_cam_rig'],
        't_cam_rig': best['t_cam_rig'],
    }


def best_rig_estimate(image, detector, object_points, tag_to_rig, camera_matrix, dist_coeffs):
    """Detect known tags in `image`; return a dict describing the lowest-
    reprojection-error tag's composed camera->rig_center pose, or None if no known
    tag is visible. Mirrors rig_pose.py's per-tag composition, but collapses
    multiple simultaneously-visible tags down to a single best estimate per
    camera per frame, since callers here need one camera->rig_center pose per
    camera per instant (not every tag's independent estimate).

    Also reports `num_tags_seen` -- how many known tags contributed a valid pose
    this frame -- since fusion (plan step 6, rig_fusion.py) needs a per-camera
    confidence signal beyond reprojection error, and a decoded AprilTag always
    yields all 4 corners (cv2.aruco only returns fully-decoded markers), so
    corner count itself carries no information here; tag count is the available
    stand-in.
    """
    records = detect_known_tags(image, detector, object_points, tag_to_rig, camera_matrix,
                                 dist_coeffs)
    return summarize_detections(records)


def best_rig_estimate_joint(image, detector, object_points, tag_to_rig, camera_matrix,
                             dist_coeffs, tag_size):
    """Like best_rig_estimate, but uses joint multi-tag PnP (multi_tag_pnp.
    solve_joint_multi_tag_pnp) whenever >=2 known tags are visible, instead of
    independently solving each tag and picking the lowest-reprojection-error one.

    This matters because a single planar tag's pose is subject to the classic
    2-solution IPPE ambiguity, and for this rig's tags at their typical viewing
    distance the two candidates are tied to within a fraction of a pixel of
    reprojection error (Phase 6 finding, logs/20260824) -- so reprojection error
    can never pick the right one, and best_rig_estimate's per-tag approach ends
    up recording an effectively-random flip on nearly every sample. That
    contaminates compute_extrinsics.py's fit in a way its robust MAD-based
    outlier rejection can't clean up, since the contamination isn't a minority
    of samples, it's close to all of them. >=2 simultaneously-visible tags at
    different azimuths/tilts span a non-planar point set with no such ambiguity
    (multi_tag_pnp.py), so use that whenever possible; fall back to the ambiguous
    single-tag solve (via summarize_detections) only when just one tag is seen.

    Same return shape as best_rig_estimate, except `tag_id` is None and
    `ambiguous` is always False for a joint-solved estimate (unambiguous by
    construction).
    """
    records = detect_known_tags(image, detector, object_points, tag_to_rig, camera_matrix,
                                 dist_coeffs)
    if len(records) < 2:
        return summarize_detections(records)

    tag_corners = {r['tag_id']: r['corners'] for r in records}
    result = solve_joint_multi_tag_pnp(tag_corners, tag_size, tag_to_rig, camera_matrix,
                                        dist_coeffs)
    if result is None:
        return summarize_detections(records)

    R_cam_rig, t_cam_rig, reproj_err_px = result
    return {
        'tag_id': None,
        'ambiguous': False,
        'reproj_err_px': reproj_err_px,
        'num_tags_seen': len(records),
        'R_cam_rig': R_cam_rig,
        't_cam_rig': t_cam_rig,
    }


def pose_to_json(R, t):
    return {'R': np.asarray(R).tolist(), 't': np.asarray(t).flatten().tolist()}


def open_camera(serial, calib_dir, width, height, fps, aruco_dict,
                 enable_depth=False, depth_width=848, depth_height=480, depth_fps=30):
    """Start one D415 pipeline. Depth is opt-in (`enable_depth`, Phase 2/C2) so
    existing color-only callers (multi_cam_rig_pose.py's own main, rig_fusion_live.py)
    see no bandwidth-behavior change unless they ask for depth.

    When enabled, depth is aligned to the color frame (`rs.align`) since that is the
    frame `fitted_extrinsics.json` is expressed in -- callers get the aligned depth
    frame back with color-frame intrinsics, not the depth module's native intrinsics.
    """
    calib_path = os.path.join(calib_dir, f'calib_param_{serial}.json')
    calib_param = calib_io.load_camera_param(calib_path)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    if enable_depth:
        config.enable_stream(rs.stream.depth, depth_width, depth_height, rs.format.z16, depth_fps)
    profile = pipeline.start(config)

    align = None
    depth_scale = None
    depth_intrinsics = None
    if enable_depth:
        align = rs.align(rs.stream.color)
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        depth_intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile() \
            .get_intrinsics()

    return {
        'serial': serial,
        'pipeline': pipeline,
        'align': align,
        'depth_scale': depth_scale,
        'depth_intrinsics': depth_intrinsics,
        'detector': cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters()),
        'camera_matrix': calib_param['intrinsics'],
        'dist_coeffs': calib_param['distortion'],
        'last_image': np.zeros((height, width, 3), dtype=np.uint8),
        'last_depth': None,
    }


def main():
    args = parse_args()

    tag_to_rig = rg.build_tag_to_rig_transforms(radius_m=args.radius, tilt_deg=args.tilt_deg)
    print(f"Rig geometry: radius={args.radius * 1000:.1f}mm tilt={args.tilt_deg:.1f}deg "
          f"tag_ids={list(tag_to_rig.keys())}")

    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    object_points = build_object_points(args.tag_size)

    cams = []
    try:
        for serial in args.serials:
            print(f"Starting {serial}...")
            cams.append(open_camera(serial, args.calib_dir, args.width, args.height,
                                     args.fps, aruco_dict))
    except Exception:
        for cam in cams:
            cam['pipeline'].stop()
        raise

    log_file = None
    record = not args.no_record
    if record:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        log_file = open(args.output, 'a')
        print(f"Recording camera-pair samples to {args.output}")
    else:
        print("Recording disabled (--no-record).")

    frame_index = 0
    print("Streaming 3 cameras. Press 'q' in any window to quit.")

    try:
        while True:
            frame_index += 1
            estimates = {}
            displays = {}

            for cam in cams:
                frames = cam['pipeline'].poll_for_frames()
                if frames.size() != 0:
                    color_frame = frames.get_color_frame()
                    if color_frame:
                        cam['last_image'] = np.asanyarray(color_frame.get_data())

                image = cam['last_image']
                display = image.copy()

                est = best_rig_estimate_joint(image, cam['detector'], object_points, tag_to_rig,
                                               cam['camera_matrix'], cam['dist_coeffs'],
                                               args.tag_size)
                if est is not None:
                    estimates[cam['serial']] = est
                    dist_m = float(np.linalg.norm(est['t_cam_rig']))
                    ambiguous_tag = " AMBIGUOUS" if est['ambiguous'] else ""
                    tag_desc = f"joint({est['num_tags_seen']} tags)" if est['tag_id'] is None \
                        else f"tag {est['tag_id']}"
                    print(f"[{cam['serial']}] cam->rig via {tag_desc}: "
                          f"dist={dist_m * 100:.1f}cm reproj_err={est['reproj_err_px']:.2f}px"
                          f"{ambiguous_tag}")

                    rvec_cam_rig, _ = cv2.Rodrigues(est['R_cam_rig'])
                    cv2.drawFrameAxes(display, cam['camera_matrix'], cam['dist_coeffs'],
                                       rvec_cam_rig, est['t_cam_rig'], args.tag_size)
                    cv2.putText(display, f"{cam['serial']} rig dist={dist_m * 100:.1f}cm",
                                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                else:
                    cv2.putText(display, f"{cam['serial']} no known tag",
                                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

                displays[cam['serial']] = display

            seen_serials = list(estimates.keys())
            if record and len(seen_serials) >= 2:
                timestamp = time.time()
                pair_count = 0
                for serial_a, serial_b in itertools.combinations(seen_serials, 2):
                    est_a, est_b = estimates[serial_a], estimates[serial_b]
                    R_a_b, t_a_b = rg.relative_camera_pose(
                        est_a['R_cam_rig'], est_a['t_cam_rig'],
                        est_b['R_cam_rig'], est_b['t_cam_rig'])
                    entry = {
                        'timestamp': timestamp,
                        'frame_index': frame_index,
                        'cam_a': serial_a,
                        'cam_b': serial_b,
                        'pose_a_b': pose_to_json(R_a_b, t_a_b),
                        'tag_id_a': est_a['tag_id'],
                        'tag_id_b': est_b['tag_id'],
                        'reproj_err_px_a': est_a['reproj_err_px'],
                        'reproj_err_px_b': est_b['reproj_err_px'],
                        'ambiguous_a': est_a['ambiguous'],
                        'ambiguous_b': est_b['ambiguous'],
                    }
                    log_file.write(json.dumps(entry) + '\n')
                    pair_count += 1
                log_file.flush()
                print(f"Recorded {pair_count} pair sample(s) at frame {frame_index}: "
                      f"cams {seen_serials}")

            tiles = [displays[cam['serial']] for cam in cams]
            grid = tile_grid(tiles, scale=args.scale)
            cv2.imshow("multi_cam_rig_pose (top: cam1, cam2 | bottom: cam3)", grid)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        for cam in cams:
            cam['pipeline'].stop()
        if log_file is not None:
            log_file.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
