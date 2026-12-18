"""Replace the stored checkerboard intrinsics with the D415's own per-unit
factory calibration.

Why (Phase 0.3, 2026-10-26, `_plans/2026-10-26_recalibration_and_height_validation.md`)
---------------------------------------------------------------------------------------
The stored `calib_param_<serial>.json` files came from this repo's checkerboard
pipeline and had never been compared to anything outside the repo. Against the
per-unit factory values the device reports (identical whether read through the
Python SDK or `rs-enumerate-devices -c`), the stored focal lengths are 1.8-4.1 %
low, and the three units' stored values scatter 2.09 % where the factory values
agree to 0.31 %.

The cause is visible in the files themselves: the SDK reports the D415 colour
profile as `inverse_brown_conrady` with **all-zero** coefficients -- the stream
is delivered already rectified -- yet the stored files carry an 8-coefficient
rational model (k1=27, k2=189, k3=-840 on 104122064031) fitted to that stream.
Those coefficients are fitting noise, they diverge to 119-347 px at the frame
edges, and an over-parameterised distortion model trades directly against focal
length, which is how fx came out low.

PnP range is proportional to assumed focal length, so this biased every solved
point 1.8-4.1 % toward its camera -- ~11-20 mm at the working distance. It is
invisible to reprojection residual (a planar target absorbs a focal error by
moving in range: 0.84 vs 0.93 px under the two models, while the solved range
moves 11 mm), which is why no structural check ever caught it.

Writing `optimal_intrinsics` equal to `intrinsics` also fixes a second, quieter
problem: the rig-PnP path reads `intrinsics` while the triangulation path reads
`optimal_intrinsics` (`sparse_tracking/project_candidates.load_optimal_intrinsics`),
and under the old files those differed by up to 4.8 % -- two different camera
models for the same physical camera.

This does NOT by itself prove the factory values are correct. That is settled by
Phase 3.2's riser test, the only external length reference in the plan.
"""
import argparse
import json
import os
import shutil

DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')
DEFAULT_CALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# A D415 colour stream at 640x480 is ~608 px focal. Anything far from that was
# almost certainly read at a different resolution, which would silently rescale
# every solve downstream.
FOCAL_MIN_PX, FOCAL_MAX_PX = 500.0, 750.0


def build_calib_param(fx, fy, cx, cy, width, height):
    """The calib_param dict for a rectified stream with known per-unit intrinsics."""
    for name, f in (('fx', fx), ('fy', fy)):
        if not FOCAL_MIN_PX <= f <= FOCAL_MAX_PX:
            raise ValueError(
                f'{name}={f} is outside the plausible {FOCAL_MIN_PX}-{FOCAL_MAX_PX} px range '
                f'for a D415 at {width}x{height}; was it read at another resolution?')
    if not (0 <= cx <= width and 0 <= cy <= height):
        raise ValueError(f'principal point ({cx}, {cy}) lies outside the {width}x{height} frame')

    intrinsics = {'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy}
    return {
        'intrinsics': intrinsics,
        # k1,k2,p1,p2,k3,k4,k5,k6 -- the layout every loader in this repo reads.
        'distortion': {k: 0.0 for k in ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')},
        # Zero distortion => cv2.undistort is a no-op => the rectified-image K is
        # the raw K. Keeping these equal keeps the PnP and triangulation paths on
        # one camera model.
        'optimal_intrinsics': dict(intrinsics),
        'roi': {'x': 0, 'y': 0, 'w': width, 'h': height},
        'provenance': {
            'source': 'D415 on-device per-unit factory calibration, as reported by the '
                      'librealsense SDK (same numbers as `rs-enumerate-devices -c`)',
            'resolution': [width, height],
            'adopted': '2026-10-26',
            'reason': 'stored checkerboard fit was 1.8-4.1% low with a divergent rational '
                      'distortion model fitted to an already-rectified stream; see '
                      '_plans/2026-10-26_recalibration_and_height_validation.md Finding A',
            'validation_status': 'pending Phase 3.2 riser test (external length reference)',
        },
    }


def backup_path(path, datestamp):
    root, ext = os.path.splitext(path)
    return f'{root}_pre_factory_{datestamp}{ext}'


def write_calib(path, calib_param, datestamp):
    """Back the existing file up, then write the new one. Returns the backup path."""
    backup = backup_path(path, datestamp)
    if os.path.exists(backup):
        raise FileExistsError(f'{backup} already exists; refusing to overwrite a backup')
    if os.path.exists(path):
        shutil.copy2(path, backup)
    with open(path, 'w') as fh:
        json.dump(calib_param, fh, indent=2)
        fh.write('\n')
    return backup


def read_factory_intrinsics(serial, width, height, fps):
    import pyrealsense2 as rs
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    prof = pipe.start(cfg)
    try:
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    finally:
        pipe.stop()
    if any(c != 0.0 for c in intr.coeffs):
        raise ValueError(
            f'{serial}: the SDK reports NON-zero distortion {list(intr.coeffs)} for the colour '
            f'stream. This script assumes a rectified stream -- stop and reassess.')
    return intr


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--serials', nargs='+', default=list(DEFAULT_SERIALS))
    parser.add_argument('--calib-dir', default=DEFAULT_CALIB_DIR)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--datestamp', default='20261026')
    parser.add_argument('--dry-run', action='store_true',
                        help='Report what would change without touching any file.')
    args = parser.parse_args()

    for serial in args.serials:
        path = os.path.join(args.calib_dir, f'calib_param_{serial}.json')
        old = json.load(open(path)) if os.path.exists(path) else None
        intr = read_factory_intrinsics(serial, args.width, args.height, args.fps)
        new = build_calib_param(intr.fx, intr.fy, intr.ppx, intr.ppy, args.width, args.height)

        if old:
            o = old['intrinsics']
            print(f'{serial}:  fx {o["fx"]:8.3f} -> {intr.fx:8.3f} '
                  f'({100 * (intr.fx - o["fx"]) / o["fx"]:+.2f} %)   '
                  f'cx {o["cx"]:7.2f} -> {intr.ppx:7.2f}   '
                  f'cy {o["cy"]:7.2f} -> {intr.ppy:7.2f}')
        if args.dry_run:
            continue
        backup = write_calib(path, new, args.datestamp)
        print(f'            backed up -> {os.path.basename(backup)}')

    if args.dry_run:
        print('\n(dry run -- nothing written)')


if __name__ == '__main__':
    main()
