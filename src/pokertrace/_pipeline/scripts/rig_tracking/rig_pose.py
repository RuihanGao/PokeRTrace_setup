import argparse
import itertools
import os
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'camera_calibration'))
from utils import calib_io

import rig_geometry as rg
from single_tag_pose import (MEASURED_TAG_SIZE_M, apply_generator_canonical_correction,
                              build_object_points, solve_planar_pnp)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Single-camera rig-center pose via known tags (plan step 3).')
    parser.add_argument('--serial', default='104122064031', type=str,
                         help='RealSense D415 serial number to open.')
    parser.add_argument('--tag-size', default=MEASURED_TAG_SIZE_M, type=float,
                         help='Tag black-square edge length in meters.')
    parser.add_argument('--radius', default=rg.DEFAULT_RADIUS_M, type=float,
                         help='Tag center distance from tube axis, meters (working '
                              'estimate, see CLAUDE.md AprilTag Tracking Rig section).')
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
    return parser.parse_args()


def main():
    args = parse_args()

    tag_to_rig = rg.build_tag_to_rig_transforms(radius_m=args.radius, tilt_deg=args.tilt_deg)
    print(f"Rig geometry: radius={args.radius * 1000:.1f}mm tilt={args.tilt_deg:.1f}deg "
          f"tag_ids={list(tag_to_rig.keys())} (working estimate, not CAD -- see CLAUDE.md)")

    calib_path = os.path.join(args.calib_dir, f'calib_param_{args.serial}.json')
    calib_param = calib_io.load_camera_param(calib_path)
    camera_matrix = calib_param['intrinsics']
    dist_coeffs = calib_param['distortion']

    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    object_points = build_object_points(args.tag_size)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    pipeline.start(config)

    window_name = f"rig_pose ({args.serial})"
    print("Streaming. Press 'q' in the image window to quit.")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            image = np.asanyarray(color_frame.get_data())
            display = image.copy()

            corners, ids, _ = detector.detectMarkers(image)
            rig_estimates = []
            detections = {}

            if ids is not None:
                cv2.aruco.drawDetectedMarkers(display, corners, ids)

                for marker_corners, marker_id in zip(corners, ids.flatten()):
                    if marker_id not in tag_to_rig:
                        continue

                    image_points = marker_corners.reshape(4, 2).astype(np.float32)
                    image_points = apply_generator_canonical_correction(image_points)
                    result = solve_planar_pnp(object_points, image_points, camera_matrix, dist_coeffs)
                    if result is None:
                        continue
                    rvec_cam_tag, tvec_cam_tag, reproj_err_px, ambiguous = result

                    R_cam_tag, _ = cv2.Rodrigues(rvec_cam_tag)
                    t_cam_tag = tvec_cam_tag.flatten()
                    detections[marker_id] = (R_cam_tag, t_cam_tag)
                    if ambiguous:
                        print(f"id={marker_id} WARNING: ambiguous planar pose "
                              f"(reproj_err={reproj_err_px:.3f}px) -- treat this frame's "
                              f"pose with caution")
                    R_tag_rig, t_tag_rig = tag_to_rig[marker_id]

                    R_cam_rig, t_cam_rig = rg.camera_to_rig_pose(
                        R_cam_tag, t_cam_tag, R_tag_rig, t_tag_rig)
                    rig_estimates.append((marker_id, R_cam_rig, t_cam_rig))

                    # Tag's own frame, short axes -- reference to confirm detection
                    # itself is solid (should hug the marker exactly, like single_tag_pose.py).
                    cv2.drawFrameAxes(display, camera_matrix, dist_coeffs,
                                       rvec_cam_tag, tvec_cam_tag, args.tag_size * 0.5)

                    # Composed rig-center frame, long axes -- intentionally offset from
                    # the tag by exactly `args.radius` meters (see rig_geometry.py); it is
                    # NOT expected to land on the marker itself.
                    rvec_cam_rig, _ = cv2.Rodrigues(R_cam_rig)
                    cv2.drawFrameAxes(display, camera_matrix, dist_coeffs,
                                       rvec_cam_rig, t_cam_rig, args.tag_size)

                    offset_m = float(np.linalg.norm(t_cam_rig - t_cam_tag))
                    dist_m = float(np.linalg.norm(t_cam_rig))
                    print(f"id={marker_id} rig_center tvec={t_cam_rig} dist_from_camera={dist_m:.4f} m "
                          f"(tag->rig offset: {offset_m * 100:.2f} cm, i.e. radius*sin(tilt) "
                          f"combined with radius*cos(tilt) -- should equal exactly {args.radius * 100:.2f} cm "
                          f"regardless of tilt, per the distance-preservation invariant)")

                    text_pos = tuple(marker_corners.reshape(4, 2).astype(int)[0])
                    offset_label = f"tag->rig offset {offset_m * 100:.1f}cm"
                    if ambiguous:
                        offset_label += " AMBIGUOUS"
                    cv2.putText(display, offset_label,
                                (text_pos[0], text_pos[1] + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

            for i, (id_a, _, t_a) in enumerate(rig_estimates):
                y = 30 + i * 20
                dist_m = float(np.linalg.norm(t_a))
                cv2.putText(display, f"cam->rig via tag {id_a}: dist={dist_m * 100:.1f}cm",
                            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            pairs = list(itertools.combinations(rig_estimates, 2))
            for j, ((id_a, _, t_a), (id_b, _, t_b)) in enumerate(pairs):
                agreement_cm = float(np.linalg.norm(t_a - t_b)) * 100
                print(f"agreement tags {id_a}<->{id_b}: {agreement_cm:.2f} cm apart")
                y = 30 + (len(rig_estimates) + j) * 20
                cv2.putText(display, f"agree {id_a}<->{id_b}: {agreement_cm:.1f}cm",
                            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)

            # Rigid-rig diagnostic: the TRUE tag_a->tag_b transform is fixed no matter
            # how the rig is held. Compare the model's prediction (pure geometry, no
            # camera measurement involved) against the empirical transform recovered
            # from the two live detections -- this localizes whether the disagreement
            # above comes from a rotation error (e.g. a tag mounted rotated about its
            # own normal relative to what the model assumes) or a translation/spacing
            # error (radius, azimuth spacing, tilt), instead of just reporting that the
            # composed estimates disagree.
            for id_a, id_b in itertools.combinations(sorted(detections), 2):
                R_cam_a, t_cam_a = detections[id_a]
                R_cam_b, t_cam_b = detections[id_b]
                R_emp_a_b = R_cam_a.T @ R_cam_b
                t_emp_a_b = R_cam_a.T @ (t_cam_b - t_cam_a)

                R_model_a_b, t_model_a_b = rg.tag_to_tag_transform(id_a, id_b, tag_to_rig)

                R_diff = R_model_a_b.T @ R_emp_a_b
                rvec_diff, _ = cv2.Rodrigues(R_diff)
                rot_diff_deg = float(np.degrees(np.linalg.norm(rvec_diff)))
                trans_diff_cm = float(np.linalg.norm(t_emp_a_b - t_model_a_b)) * 100

                print(f"tag{id_a}->tag{id_b} model-vs-empirical: rotation off by "
                      f"{rot_diff_deg:.1f} deg, translation off by {trans_diff_cm:.2f} cm "
                      f"(model dist={np.linalg.norm(t_model_a_b) * 100:.2f}cm, "
                      f"empirical dist={np.linalg.norm(t_emp_a_b) * 100:.2f}cm)")

            if not rig_estimates:
                cv2.putText(display, "no known tag detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow(window_name, display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
