import argparse
import os
import sys

import cv2
import numpy as np

# Guarded, not top-level: `rs` is used only by this module's live-capture
# `main()`, but `MEASURED_TAG_SIZE_M` below is imported by a chain of purely
# offline analysis code (playback_session -> scene_export_threejs -> the
# sparse-tracking QC layer). A hard import forced every offline consumer into
# an interpreter with the RealSense bindings installed, which the h5py-having
# `~/.sam2_venv` is not -- that is what blocked Step 10's trajectory layer.
try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'camera_calibration'))
from utils import calib_io

DEFAULT_CALIB_DIR = os.path.join(os.path.dirname(__file__), '..', 'camera_calibration', 'data')

# Measured with calipers 2026-08-05 (see _plans/2026-08-05_apriltag_rig_marker_tracking.md,
# "Tag / rig physical prep"): black-square edge length of the current printed tags.
MEASURED_TAG_SIZE_M = 0.018


def parse_args():
    parser = argparse.ArgumentParser(
        description='Single-camera, single-tag AprilTag pose sanity check (plan step 2).')
    parser.add_argument('--serial', default='104122064031', type=str,
                         help='RealSense D415 serial number to open.')
    parser.add_argument('--tag-size', default=MEASURED_TAG_SIZE_M, type=float,
                         help='Tag black-square edge length in meters (default: caliper-measured '
                              '18 mm for the current print run -- override if tags are reprinted).')
    parser.add_argument('--width', default=640, type=int, help='Color stream width.')
    parser.add_argument('--height', default=480, type=int, help='Color stream height.')
    parser.add_argument('--fps', default=30, type=int, help='Color stream fps.')
    parser.add_argument('--calib-dir', default=DEFAULT_CALIB_DIR, type=str,
                         help='Directory containing calib_param_<serial>.json files.')
    parser.add_argument('--dict', default='DICT_APRILTAG_36h11', type=str,
                         help='cv2.aruco predefined dictionary name.')
    return parser.parse_args()


def build_object_points(tag_size):
    # Matches OpenCV's legacy estimatePoseSingleMarkers convention: corners ordered
    # TL, TR, BR, BL; marker frame X-right, Y-up, Z out of the tag plane toward the camera.
    #
    # This exact corner-to-coordinate layout is a hard precondition of
    # SOLVEPNP_IPPE_SQUARE (used by solve_planar_pnp below) -- it is not a generic
    # 4-point PnP solver and relies on this specific canonical assignment to compute
    # its two candidate poses correctly. Confirmed empirically 2026-08-05: negating
    # both axes here (to compensate for a 180 deg print/decoder canonical mismatch,
    # see apply_generator_canonical_correction below) breaks IPPE_SQUARE's internal
    # ambiguity resolution -- it silently returns the *wrong* candidate as
    # lowest-reprojection-error on an otherwise-unambiguous synthetic test (a clean
    # regression caught by test_single_tag_pose.py). Do not modify this function to
    # apply that correction; apply it to the image points instead.
    half = tag_size / 2.0
    return np.array([
        [-half,  half, 0],
        [ half,  half, 0],
        [ half, -half, 0],
        [-half, -half, 0],
    ], dtype=np.float32)


def apply_generator_canonical_correction(image_points):
    """Roll detected marker corners by 2 positions to compensate for a confirmed
    180 deg mismatch between the online generator used to design/verify these
    printed tags' canonical orientation and OpenCV's own cv2.aruco decode
    convention for DICT_APRILTAG_36h11.

    Confirmed empirically 2026-08-05: AprilTag/ArUco decoding is rotation-invariant
    by design (any of the 4 rotations of a printed pattern decodes to the same ID),
    so "which rotation counts as canonical/upright" is an arbitrary per-tool choice
    invisible to the eye on a 36h11 grid -- the printed tags were directly compared,
    side by side, against cv2.aruco.generateImageMarker's own rendering for the same
    IDs and found to be 180 deg rotated from it (consistent across all three tags,
    since they came from the same generator/print run).

    This must be applied to the *image points* (which OpenCV corner gets treated as
    tag-frame TL), not by permuting build_object_points()'s coordinate values --
    SOLVEPNP_IPPE_SQUARE requires that function's object_points in one specific
    canonical layout, and permuting it breaks the solver's internal ambiguity
    resolution (see build_object_points' comment). rig_geometry.py's
    tag_pose_in_rig_frame assumes the resulting corrected tag frame -- if this
    correction is ever removed or changed, its tag_x sign must be flipped to match.
    """
    return np.roll(image_points, shift=2, axis=0)


def solve_planar_pnp_candidates(object_points, image_points, camera_matrix, dist_coeffs):
    """Solve a planar square marker's pose via SOLVEPNP_IPPE_SQUARE and return every
    candidate solution, sorted ascending by reprojection error, as a list of
    (rvec, tvec, reproj_error_px) -- empty if the solver fails.

    Split out of solve_planar_pnp (2026-08-24, Phase 7) so callers that need *both*
    candidates -- not just the best one -- can get them. In particular, offline
    temporal flip repair for single-tag frames (offline_refusion.py) needs both: at
    the near-fronto-parallel viewing angles this rig's tags are typically seen at,
    the 2 candidates are tied to within a fraction of a pixel (Phase 6 addendum
    finding), so no single-frame signal (reprojection error) can pick the right one --
    only comparing each candidate against the surrounding, non-ambiguous trajectory
    can.
    """
    ok, rvecs, tvecs, errors = cv2.solvePnPGeneric(
        object_points, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or len(rvecs) == 0:
        return []

    errors = np.asarray(errors).flatten()
    order = np.argsort(errors)
    return [(rvecs[i], tvecs[i], float(errors[i])) for i in order]


def solve_planar_pnp(object_points, image_points, camera_matrix, dist_coeffs,
                      ambiguity_margin_px=1.0):
    """Solve for a planar square marker's pose, resolving the classic 2-solution
    ambiguity that plain cv2.solvePnP (SOLVEPNP_ITERATIVE) can silently fall into
    at near-fronto-parallel viewing angles -- discovered 2026-08-05 when rig_pose.py's
    tag-to-tag rotation diagnostic swung wildly (34-156 deg) frame to frame despite a
    physically fixed rig, which is the signature of the solver flipping between the
    two ambiguous poses rather than a real geometry error.

    Uses solve_planar_pnp_candidates (SOLVEPNP_IPPE_SQUARE via solvePnPGeneric, which
    is designed for exactly this case and returns both candidate solutions with
    reprojection error), picking the lower-error one explicitly instead of trusting
    whichever the iterative solver's initial guess converged to.

    Returns (rvec, tvec, reproj_error_px, ambiguous) or None if the solver fails.
    `ambiguous` is True when a second candidate's error is within `ambiguity_margin_px`
    of the best one -- i.e. the pose is not well-constrained from this viewpoint alone.
    """
    candidates = solve_planar_pnp_candidates(object_points, image_points, camera_matrix,
                                              dist_coeffs)
    if not candidates:
        return None

    rvec, tvec, best_error = candidates[0]
    ambiguous = len(candidates) > 1 and (candidates[1][2] - best_error) < ambiguity_margin_px
    return rvec, tvec, best_error, ambiguous


def main():
    args = parse_args()

    print(f"Using tag size {args.tag_size * 1000:.1f} mm.")

    calib_path = os.path.join(args.calib_dir, f'calib_param_{args.serial}.json')
    calib_param = calib_io.load_camera_param(calib_path)
    camera_matrix = calib_param['intrinsics']
    dist_coeffs = calib_param['distortion']

    print(f"Loaded intrinsics for {args.serial} from {calib_path}")
    print("camera_matrix:\n", camera_matrix)
    print("dist_coeffs:\n", dist_coeffs)

    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    detector_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)

    object_points = build_object_points(args.tag_size)

    if rs is None:
        raise SystemExit("pyrealsense2 is not installed in this interpreter -- "
                         "single_tag_pose's live capture needs it "
                         "(`pip3 install pyrealsense2`, or use the system python3).")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    pipeline.start(config)

    window_name = f"single_tag_pose ({args.serial})"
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

            if ids is not None:
                cv2.aruco.drawDetectedMarkers(display, corners, ids)

                for marker_corners, marker_id in zip(corners, ids.flatten()):
                    image_points = marker_corners.reshape(4, 2).astype(np.float32)
                    image_points = apply_generator_canonical_correction(image_points)

                    result = solve_planar_pnp(object_points, image_points, camera_matrix, dist_coeffs)
                    if result is None:
                        continue
                    rvec, tvec, error_px, ambiguous = result

                    cv2.drawFrameAxes(display, camera_matrix, dist_coeffs, rvec, tvec, args.tag_size * 0.5)

                    distance_m = float(np.linalg.norm(tvec))
                    origin = tuple(image_points[0].astype(int))
                    ambiguous_tag = " AMBIGUOUS" if ambiguous else ""
                    cv2.putText(display, f"id={marker_id} dist={distance_m * 100:.1f}cm{ambiguous_tag}",
                                (origin[0], origin[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    print(f"id={marker_id} tvec={tvec.flatten()} dist={distance_m:.4f} m "
                          f"reproj_err={error_px:.3f}px ambiguous={ambiguous}")
            else:
                cv2.putText(display, "no tag detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow(window_name, display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
