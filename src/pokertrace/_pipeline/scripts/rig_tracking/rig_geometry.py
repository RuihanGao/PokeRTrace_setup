import numpy as np

# Rig frame: origin at rig_center, a point on the tube's central axis at the same
# axial height as all 3 tags. Z_rig points along the tube axis, in the direction the
# tags' normals sum toward (CLAUDE.md's working assumption). Tag i sits at azimuth
# phi_i = i * (360/num_tags) degrees around Z_rig, at radial distance DEFAULT_RADIUS_M
# from the axis. Tilt angle is measured from "flush against the tube" (normal purely
# radial, tilt=0) toward "facing along the tube axis" (normal purely axial, tilt=90),
# matching the fan/pinwheel-blade description in CLAUDE.md.
#
# CAD-derived (F2b, 2026-08-19): reconnaissance over `3Dprinting/april tags support.stl`
# (planar-patch segmentation of the 3 tag pockets) gives radius 19.34mm (was 20.0mm by
# caliper, 2026-08-05) and tilt 45.0deg exact (unchanged -- the description-based guess
# matched CAD exactly). DEFAULT_TILT_DEG is left at its original value.
# 2026-11-02: 0.020848, was 0.01934. The 19.34 mm figure is the CAD **pad** centre
# from april_tags_support.stl. The printed markers were glued to those pads
# corner-aligned rather than centred (30 mm sheet on a 25.2 mm pad), putting each
# marker centre 2.4 mm down-slope and 2.4 mm tangentially -- see marker_placement.py.
# Operator caliper of the tag centre-to-centre spacing (36.7 mm => R 21.19 mm)
# and a board-referenced sweep both confirm it. Historical sessions are unaffected:
# they pin their own radius in camera_meta['rig_geometry'].
DEFAULT_RADIUS_M = 0.020848
DEFAULT_TILT_DEG = 45.0
DEFAULT_TAG_IDS = (0, 1, 2)

# 2026-10-26: the CAD numbers above describe the 3D-printed PAD. The printed marker
# sheets were glued to those pads by their upper-left corners rather than centred,
# so each tag centre is displaced within the pad plane -- down-slope (absorbed by
# radius_m) and tangentially (this constant). See marker_placement.py for the
# derivation and _plans/2026-10-26_recalibration_and_height_validation.md Addendum 4.
# 2026-11-02: adopted as the default (was 0.0). It is NOT representable as a
# radius -- translating a marker inside its own plane moves its centre without
# rotating its normal, so the position azimuth shifts 6.5 deg while the normal's
# does not. Reversing its sign costs a factor ~5 in board reprojection, so the
# sign is determined, not assumed.
DEFAULT_TANGENTIAL_OFFSET_M = 0.0024

# Phase 7 (2026-08-12) originally set this to 13.5cm from CLAUDE.md's description of
# "the opposite end of the tube" from the tag mount. Z_rig points *toward* the
# tag-mounted end (tag_pose_in_rig_frame's empirically-confirmed sign, 2026-08-05), so
# the tactile point is at -Z_rig * offset, not +Z_rig.
#
# CAD+caliper-derived (F2a/F2b, 2026-08-19): rig_center->contact_face =
# 8.16mm (CAD: tag-centre axial height above the tube-entry plane)
# + 121.0mm (caliper: tag-mount -> sensor-cap span along the tube)
# + 13.0mm (CAD: sensor-cap height, module base -> actual contact face)
# = 142.2mm. Residual uncertainty ~2mm (whether the caliper span started at the tube's
# z=0 end face or the mount's z=-2.09mm lowest extent). Replaces the 135.0mm
# description-based guess (2026-08-12), which was coincidentally close but measured to
# the module base, not the contact face.
DEFAULT_TACTILE_OFFSET_M = 0.1422  # was 0.135 (description-based, 2026-08-12)

# User measurement (2026-08-23): the sensor die is a 2x2 taxel grid, 4.5mm between
# adjacent taxel centres, grid centred on the tube's centreline (X=Y=0, same as
# `tactile_point`), grid centre 3mm inward (toward rig_center) from the solid
# top/contact surface -- i.e. 3mm short of `tactile_point_in_rig_frame`'s contact
# face along Z. Which local taxel axis maps to which rig axis is unresolved (same
# open question as R_rig_tactile/F6); these constants only fix spacing and depth.
DEFAULT_TAXEL_GRID_SPACING_M = 0.0045
DEFAULT_TAXEL_GRID_DEPTH_M = 0.003


def invert_pose(R, t):
    R_inv = R.T
    t_inv = -R_inv @ t
    return R_inv, t_inv


def compose_poses(R_a_b, t_a_b, R_b_c, t_b_c):
    """Compose a->b with b->c to get a->c (p_a = R_a_b @ p_b + t_a_b)."""
    R_a_c = R_a_b @ R_b_c
    t_a_c = R_a_b @ t_b_c + t_a_b
    return R_a_c, t_a_c


def tag_pose_in_rig_frame(tag_index, num_tags, radius_m=DEFAULT_RADIUS_M,
                           tilt_deg=DEFAULT_TILT_DEG,
                           tangential_offset_m=DEFAULT_TANGENTIAL_OFFSET_M):
    """Pose of a tag's frame expressed in the rig frame: (R_rig_tag, t_rig_tag).

    Tag frame convention (matches single_tag_pose.py): X-right, Y-up, Z out of the
    tag plane. Tag's local X is chosen as the azimuthal/tangential direction, Y
    completes the right-handed frame.

    `tangential_offset_m` displaces the tag centre along its own in-plane
    tangential axis. This exists because the printed marker sheets were glued to
    the pads by their upper-left corners rather than centred (see
    marker_placement.py), which offsets each tag centre both down-slope and
    tangentially. The down-slope part is absorbed by `radius_m`; the tangential
    part is NOT representable as a radius, because translating a tag within its
    own plane moves its centre without rotating its normal.
    """
    # Sign confirmed empirically 2026-08-05: Z_rig (the direction tag normals sum
    # toward) points toward the tag-mounted end, not the far end -- the topline
    # (near-axis edge) leans toward the mount end. Viewed looking toward the far
    # end (the standard "look down the tube from the tag end" vantage), the
    # code's Z axis then points *toward the viewer*, which flips the usual
    # right-hand-rule CCW-for-increasing-phi into CW. Physical tag order 0->1->2
    # is CW from that vantage, so phi must be negated to match.
    phi = -2.0 * np.pi * tag_index / num_tags
    theta = np.radians(tilt_deg)

    radial = np.array([np.cos(phi), np.sin(phi), 0.0])
    tangent = np.array([-np.sin(phi), np.cos(phi), 0.0])
    axis = np.array([0.0, 0.0, 1.0])

    normal = np.cos(theta) * radial + np.sin(theta) * axis
    # In-plane (about-normal) direction must match single_tag_pose.build_object_points()'s
    # corner convention exactly -- verified 2026-08-05 via the model-vs-empirical
    # tag-to-tag diagnostic in rig_pose.py (mismatched -> ~150 deg composed rotation
    # error; matched -> 2.3 deg, confirming the pairing). build_object_points() applies
    # a 180 deg correction there (see its comment: the tags' printed pattern is
    # canonically rotated 180 deg from OpenCV's own decoder convention), so tag_x here
    # must be `tangent` to stay consistent with that -- NOT `-tangent`. If
    # build_object_points()'s convention ever changes, this must flip to match, and
    # the tag-to-tag diagnostic should be re-run to confirm.
    tag_x = tangent
    tag_y = np.cross(normal, tag_x)

    R_rig_tag = np.column_stack([tag_x, tag_y, normal])
    t_rig_tag = radius_m * radial + tangential_offset_m * tangent
    return R_rig_tag, t_rig_tag


def tactile_point_in_rig_frame(offset_m=DEFAULT_TACTILE_OFFSET_M):
    """Pose of the tactile sensing point (uSPa22 module) in the rig frame:
    (R_rig_tactile, t_rig_tactile).

    Pure translation along -Z_rig, away from the tag-mounted end (see
    DEFAULT_TACTILE_OFFSET_M comment for the sign rationale). No independently-measured
    orientation exists for this point -- same as rig_center itself -- so orientation is
    identity relative to the rig frame.
    """
    R_rig_tactile = np.eye(3)
    t_rig_tactile = np.array([0.0, 0.0, -offset_m])
    return R_rig_tactile, t_rig_tactile


def taxel_offsets_in_tactile_frame(spacing_m=DEFAULT_TAXEL_GRID_SPACING_M):
    """XY offsets (4x3, one row per taxel) of a 2x2 taxel grid's centres relative
    to the grid's own centre, in the tactile sensor's local frame -- Z offset is
    0 for all 4 (same depth, per the user's 2026-08-23 measurement). Order is
    (-,+), (+,+), (-,-), (+,-), i.e. row-major from the local +Y row down.
    """
    half = spacing_m / 2.0
    return np.array([
        [-half, half, 0.0],
        [half, half, 0.0],
        [-half, -half, 0.0],
        [half, -half, 0.0],
    ])


def taxel_positions_in_rig_frame(offset_m=DEFAULT_TACTILE_OFFSET_M,
                                  grid_depth_m=DEFAULT_TAXEL_GRID_DEPTH_M,
                                  spacing_m=DEFAULT_TAXEL_GRID_SPACING_M):
    """Positions (4x3) of the 4 taxel centres in the rig frame.

    Composed from `tactile_point_in_rig_frame` (the contact face) plus the
    user-measured grid depth/spacing, reusing that function's R_rig_tactile so a
    future fix to F6's rotation (currently identity, unverified) automatically
    carries through here too.
    """
    R_rig_tactile, t_rig_tactile = tactile_point_in_rig_frame(offset_m)
    t_rig_grid_center = t_rig_tactile + R_rig_tactile @ np.array([0.0, 0.0, grid_depth_m])
    offsets = taxel_offsets_in_tactile_frame(spacing_m)
    return np.array([t_rig_grid_center + R_rig_tactile @ offset for offset in offsets])


def build_tag_to_rig_transforms(tag_ids=DEFAULT_TAG_IDS, radius_m=DEFAULT_RADIUS_M,
                                 tilt_deg=DEFAULT_TILT_DEG,
                                 tangential_offset_m=DEFAULT_TANGENTIAL_OFFSET_M):
    """tag->rig_center transform for each tag id: {tag_id: (R_tag_rig, t_tag_rig)}."""
    num_tags = len(tag_ids)
    transforms = {}
    for index, tag_id in enumerate(tag_ids):
        R_rig_tag, t_rig_tag = tag_pose_in_rig_frame(index, num_tags, radius_m, tilt_deg,
                                                      tangential_offset_m)
        transforms[tag_id] = invert_pose(R_rig_tag, t_rig_tag)
    return transforms


def camera_to_rig_pose(R_cam_tag, t_cam_tag, R_tag_rig, t_tag_rig):
    """Compose a camera->tag pose (e.g. from solvePnP) with tag->rig_center."""
    return compose_poses(R_cam_tag, t_cam_tag, R_tag_rig, t_tag_rig)


def relative_camera_pose(R_a_rig, t_a_rig, R_b_rig, t_b_rig):
    """Given two cameras' independent camera->rig_center estimates observed at the
    same rig instant (plan step 4's per-camera output), return the fixed
    camera_a->camera_b extrinsic (T_a_b: transforms points in camera_b's frame into
    camera_a's frame).

    Exact for a single instant regardless of where the rig was held at that
    moment -- both estimates reference the same physical rig_center point, so it
    cancels out of the composition. Repeat across several rig placements (see
    multi_cam_rig_pose.py) and average per-sample noise away (extrinsics_fit.py) --
    this is plan step 5's method (b): reuse the rig itself instead of a separate
    ChArUco stereo calibration.
    """
    R_rig_b, t_rig_b = invert_pose(R_b_rig, t_b_rig)
    return compose_poses(R_a_rig, t_a_rig, R_rig_b, t_rig_b)


def tag_to_tag_transform(tag_id_a, tag_id_b, tag_to_rig):
    """Model-predicted tag_a->tag_b transform, composed via tag_a->rig_center->tag_b.

    Since this never touches any camera measurement, it's a pure function of the
    geometry model (radius/tilt/spacing) -- useful as a ground truth to diff against
    the *empirical* tag_a->tag_b transform recovered from two simultaneous detections
    on a rigid rig (see rig_pose.py), to localize which geometry parameter is wrong.
    """
    R_a_rig, t_a_rig = tag_to_rig[tag_id_a]
    R_b_rig, t_b_rig = tag_to_rig[tag_id_b]
    R_rig_b, t_rig_b = invert_pose(R_b_rig, t_b_rig)
    return compose_poses(R_a_rig, t_a_rig, R_rig_b, t_rig_b)
