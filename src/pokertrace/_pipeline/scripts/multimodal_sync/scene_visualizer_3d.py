"""Standalone 3D scene visualizer (plan Phase 10): a shared world-frame view of the three
cameras, the moving rig, and the measured tactile force as an arrow -- a level up from
Phase 9's per-camera 2D overlay (playback_session.py).

Reads data/<session>/manifest.jsonl (Phase 6's recorder) and the same --extrinsics
(fitted_extrinsics.json) rig_fusion_live.py uses. Cameras are drawn once, statically, via
rig_fusion.build_world_transforms -- the exact function the live pipeline uses, so this
visualizer's world frame can never silently diverge from it. The rig triad, tactile-point
gizmo, and force arrow are recomputed per row by row_to_scene, a pure function independent
of matplotlib (same testable/untestable split as playback_session.py's camera_overlay_poses).

Gap visibility: rig_pose is already the row's world-frame pose (rig_fusion.fuse_rig_estimates
fuses each camera's estimate into world frame before recording -- see rig_fusion_live.py's
--record branch), so no per-camera composition is needed here, only the Phase 7 rig->tactile
offset (reusing playback_session.tactile_pose_for_row's already-tested recorded-field-vs-
fallback logic). A null rig_pose row hides the triad/point/arrow entirely rather than holding
the last drawn pose, per Phase 9's same "don't mask a gap" precedent.
"""
import argparse
import json
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_fusion as rf
import rig_geometry as rg

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scene_mesh'))
import mesh_scene as msc

from playback_session import load_manifest, tactile_pose_for_row, world_rig_pose

DEFAULT_SERIALS = ('104122064031', '104122064169', '145522066514')
DEFAULT_EXTRINSICS = os.path.join(os.path.dirname(__file__), '..', 'rig_tracking',
                                   'data', 'fitted_extrinsics.json')
DEFAULT_RIG_MESH = os.path.join(os.path.dirname(__file__), '..', '..', '3Dprinting',
                                 'april tags support.stl')
DEFAULT_CAP_MESH = os.path.join(os.path.dirname(__file__), '..', '..', '3Dprinting',
                                 'force_sensor_cap.stl')
AXIS_COLORS = ('r', 'g', 'b')

# F2b (2026-08-19): in `april tags support.stl`'s own coordinate frame, the tube axis
# passes through the STL origin (X=Y=0) and the 3 tag-face centroids sit at Z=+8.16mm,
# identical height. rig_geometry's rig_center is defined as the point on the tube axis
# at that same tag axial height -- so translating the STL's vertices by this offset
# (in metres, after mesh_scene.load_mesh_m's mm->m conversion) recenters the mesh on
# rig_center. No rotation correction is applied: F2b also found the STL's tag-face
# normals sum toward +Z, matching rig_geometry's own definition of +Z_rig ("the
# direction tag normals sum toward"), so the two frames' Z axes already agree.
# Azimuthal (about-Z) alignment between the STL's own pocket layout and
# rig_geometry's phi=0 reference is NOT independently verified -- the mount is 3-fold
# symmetric at 120 deg spacing, same as the tag model, so a render that looks right
# only confirms alignment modulo 120 deg. --rig-mesh-azimuth-deg exposes this as an
# explicit, visually-tunable parameter rather than silently assuming 0.
RIG_STL_TAG_AXIAL_HEIGHT_M = 0.00816

# World frame here is world_serial's own OpenCV camera frame (X right, Y down, Z
# forward-into-scene -- see rig_fusion.py's module docstring: "World frame is
# defined as one chosen camera's own frame"). CLAUDE.md mounts all 3 D415s looking
# down at the tabletop from above, so that camera's own +Z (forward) points
# roughly toward the floor and its own -Y (image "up") points roughly toward true
# up. matplotlib's 3D axes render +Z as visually "up", so plotting raw world-frame
# coordinates puts the world_serial camera (t=(0,0,0)) BELOW anything in front of
# it (Z>0) -- exactly backwards from the physical mounting. 2026-08-21 user report
# after watching poke_session.mp4: cameras rendered at the bottom of the scene,
# rig/object above, when the real rig has them mounted at the top looking down.
# R_VIZ_UP is a 180-degree rotation about X (det +1, a proper rotation, not a
# mirror -- a mirror would flip mesh winding/normals) that remaps this
# camera-forward frame to a world-up one, for rendering ONLY. It is deliberately
# NOT applied inside row_to_scene/rig_mesh_polys_for_row -- those stay pure
# world-frame (the frame dataset_export.py and every other consumer uses) --
# only applied at the last mile, right before matplotlib.
R_VIZ_UP = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


def viz_frame_pose(R, t, R_viz=None):
    """World-frame (R, t) -> visualization-frame (R, t), for rendering camera/rig
    triads so "up" on screen means physically up. `R_viz` defaults to the
    camera-mount-geometry guess R_VIZ_UP; pass the measured
    viz_up_rotation_from_mesh_alignment result instead whenever a registered
    object mesh is in the scene (see that function's docstring for why)."""
    if R_viz is None:
        R_viz = R_VIZ_UP
    R, t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
    return R_viz @ R, R_viz @ t


def viz_frame_points(points, R_viz=None):
    """World-frame (..., 3) points/vectors -> visualization-frame, same R_viz
    rotation as viz_frame_pose (default R_VIZ_UP). Valid for direction vectors
    too (e.g. the force arrow), not just positions -- R_viz is a pure rotation
    with no translation component, so rotating a vector or a point is the same
    op."""
    if R_viz is None:
        R_viz = R_VIZ_UP
    points = np.asarray(points, dtype=float)
    return points @ R_viz.T


def rotation_aligning_vectors(a, b):
    """The rotation (proper, det=+1, minimal-angle -- rotation about a x b) that
    carries unit vector a onto unit vector b. Standard Rodrigues vector-alignment
    formula. a and b need not be pre-normalized. Falls back to the identity when
    already parallel, or a 180-degree rotation about an arbitrary axis
    orthogonal to a when antiparallel (a x b is degenerate in both those cases,
    so the general formula's division by |a x b|^2 would blow up)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    n = np.linalg.norm(v)
    if n < 1e-12:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis = axis / np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + skew + skew @ skew * (1 - c) / (n ** 2)


# The mesh-frame direction that is physically "up" (away from gravity) for the
# 20260819_GingerBreadOctopus_01 PolyCam LiDAR scan. mesh_align.render_top_down
# already established this scan is Y-up (its own docstring: bbox extent
# [0.66, 0.36, 0.62], Y thinnest) -- but bbox-thinness only pins down WHICH axis
# is vertical, not its SIGN (does +Y or -Y point away from the table?). Resolved
# empirically 2026-08-21: rendering both signs through
# viz_up_rotation_from_mesh_alignment against the real mesh_alignment.json and
# fitted_extrinsics.json for this session, only -Y produced the physically
# sane result (camera triads above a flat, right-side-up tabletop scene); +Y
# put the cameras below the mesh, the same upside-down failure mode this whole
# fix targets. If a future PolyCam scan uses a different up axis/sign, this
# constant (or the up-axis auto-detection precedent in mesh_align.render_top_down)
# is the place to revisit -- do not assume it generalizes silently.
#
# RE-VERIFIED 2026-08-25 after a user report that a front-view render and the
# interactive three.js export both LOOKED upside-down (table above the rig,
# tactile trail draping downward). Briefly flipped this constant to +Y in
# response, but that was wrong: mesh_alignment_final_20260824.json carries its
# own measured `plane_normal` (fit directly from depth points, independent of
# this constant entirely) at [-0.098, -0.474, -0.875] in world/camera1 frame,
# and world_serial camera1 (t=0) sits on its positive side (offset from
# plane_point dots to +0.56) -- i.e. that normal is *already* the
# ground-truth "table surface -> up, toward the cameras" direction. The -Y
# world_up (R_align @ [0,-1,0]) agrees with it to within 6.4 degrees; +Y is
# 173.6 degrees off (i.e. backwards). So -Y is correct and confirmed by data
# independent of any rendering; the visual "upside-down" reports instead trace
# to renderer-side viewpoint framing (see scene_visualizer_open3d.py's
# VIDEO_FRONT comment for the exact same illusion, previously root-caused
# 2026-08-21: a shallow/grazing elevation over a wide, sparsely-reconstructed
# tabletop makes the far table edge project higher on screen than a correctly
# on-top object placed nearer the camera). Do not re-flip this constant from a
# visual read alone -- cross-check against a measured plane_normal (or camera
# viz-Z vs. mesh viz-Z, as this docstring's history shows a pure top-down or
# shallow-elevation render can't be trusted to catch this either way).
MESH_UP_DIRECTION_POLYCAM = np.array([0.0, -1.0, 0.0])


def viz_up_rotation_from_mesh_alignment(R_align, mesh_up_direction=MESH_UP_DIRECTION_POLYCAM):
    """Derive the render's "world up" rotation from a REAL measured registration
    (mesh_align.py's Track C Umeyama+ICP result) instead of R_VIZ_UP's guess based
    on assumed camera-mount geometry. `R_align` is mesh_alignment.json's "R": the
    rotation in `world = s*R_align@mesh_point + t`.

    `mesh_up_direction` (mesh's own frame) is registration's ground truth for
    "which way is physically up" -- PolyCam's LiDAR exporter preserves ARKit's
    gravity-aligned world coordinates, so the scan's own up axis IS true up, more
    trustworthy than a mounting-angle assumption. Composing
    R_viz = rotation_aligning_vectors(R_align @ mesh_up_direction, +Z) gives one
    proper rotation applied uniformly to every scene element (cameras, rig,
    tactile point, object mesh) via viz_frame_pose/viz_frame_points's `R_viz`
    param -- same "single global rotation, applied only at the render layer"
    design as R_VIZ_UP, just computed from data rather than assumed.
    """
    world_up = np.asarray(R_align, dtype=float) @ np.asarray(mesh_up_direction, dtype=float)
    return rotation_aligning_vectors(world_up, np.array([0.0, 0.0, 1.0]))


def load_rig_mesh_in_rig_frame(path, max_tris, azimuth_deg=0.0):
    """Load the rig CAD mesh and re-express it in the rig frame (origin at
    rig_center, see RIG_STL_TAG_AXIAL_HEIGHT_M above), decimated up front so
    per-frame rendering doesn't have to simplify a ~7000-triangle mesh every tick.
    Returns (verts_rig_frame (N,3), tris (M,3))."""
    verts, tris = msc.load_mesh_m(path)
    verts, tris = msc.decimate(verts, tris, max_tris)
    verts = verts - np.array([0.0, 0.0, RIG_STL_TAG_AXIAL_HEIGHT_M])
    if azimuth_deg:
        theta = np.radians(azimuth_deg)
        R_azimuth = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                               [np.sin(theta), np.cos(theta), 0.0],
                               [0.0, 0.0, 1.0]])
        verts = msc.transform_mesh(verts, R_azimuth, np.zeros(3))
    return verts, tris


# F2/F2b (2026-08-19): force_sensor_cap.stl is XY-centred on its own origin (its
# cylindrical tube-wrap section's own centroid sits at exactly (0,0), per Phase 1's
# F6 investigation) and its own Z axis is the tube axis, spanning [0, 13.00mm]: z=0
# is the face that mates onto the tube (closer to rig_center), z=13.00mm is the
# physical contact face -- the same face DEFAULT_TACTILE_OFFSET_M's 142.2mm
# derivation terminates at (8.16mm CAD mount + 121.0mm caliper tube span + 13.0mm
# CAD cap height).
RIG_STL_CAP_HEIGHT_M = 0.013
# Historical placement above intentionally remains the default for old previews.
# The 2026-10-12 CAD face audit distinguishes the broad lower face at z=11mm,
# groove wall tips at z=13mm, and the separately measured physical contact at
# z=15.7mm. Current-profile callers pass cap_origin_to_contact_m explicitly.


def cap_mesh_verts_to_rig_frame(verts_cap_local, tactile_offset_m=rg.DEFAULT_TACTILE_OFFSET_M,
                              cap_origin_to_contact_m=RIG_STL_CAP_HEIGHT_M):
    """force_sensor_cap.stl's own local vertices (metres) -> rig frame, the same
    convention load_rig_mesh_in_rig_frame's output uses -- so rig_mesh_polys_for_row
    can place the cap CAD at each row's tracked pose exactly like the tag-mount CAD,
    with no new per-row placement function needed.

    The cap's local +Z (tube-mating -> contact-face direction) is mapped onto
    tactile_point_in_rig_frame's own -Z_rig offset direction via a proper (det=+1)
    180-degree rotation about local X (flips Y and Z, leaves X) -- a mirror would
    silently invert the mesh's face winding/normals instead. Composes
    rig_geometry.tactile_point_in_rig_frame's own (R_rig_tactile, t_rig_tactile)
    rather than hardcoding the identity it currently returns, so a future F6 fix
    (unresolved sensor-mount rotation) carries through automatically -- same
    "reuse, don't duplicate" precedent as rig_geometry.taxel_positions_in_rig_frame.
    """
    verts_cap_local = np.asarray(verts_cap_local, dtype=float)
    R_flip = np.diag([1.0, -1.0, -1.0])
    verts_tactile_frame = verts_cap_local @ R_flip.T + np.array([0.0, 0.0, cap_origin_to_contact_m])
    R_rig_tactile, t_rig_tactile = rg.tactile_point_in_rig_frame(tactile_offset_m)
    return verts_tactile_frame @ R_rig_tactile.T + t_rig_tactile


def load_cap_mesh_in_rig_frame(path, max_tris, tactile_offset_m=rg.DEFAULT_TACTILE_OFFSET_M,
                               cap_origin_to_contact_m=RIG_STL_CAP_HEIGHT_M):
    """Load the force-sensor-cap CAD mesh and re-express it in the rig frame (see
    cap_mesh_verts_to_rig_frame), decimated up front -- same convention as
    load_rig_mesh_in_rig_frame. Returns (verts_rig_frame (N,3), tris (M,3))."""
    verts, tris = msc.load_mesh_m(path)
    verts, tris = msc.decimate(verts, tris, max_tris)
    return cap_mesh_verts_to_rig_frame(verts, tactile_offset_m=tactile_offset_m,
                                      cap_origin_to_contact_m=cap_origin_to_contact_m), tris


def load_object_pose_json(path):
    """Load a hand-set world-frame object pose: {"R": 3x3 (optional, default identity),
    "t": [x, y, z]}. B5's placeholder object-placement route -- a human guess, not a
    registration result. Superseded by load_mesh_alignment_json below wherever a real
    `mesh_alignment.json` (Phase 3/C6-C7's measured registration) is available."""
    with open(path) as f:
        data = json.load(f)
    R = np.array(data['R'], dtype=float) if 'R' in data else np.eye(3)
    t = np.array(data['t'], dtype=float)
    return R, t


def load_mesh_alignment_json(path):
    """Load mesh_align.py's measured world-frame registration: {"s", "R", "t", "mesh_path",
    ...}. Returns (s, R, t, mesh_path) -- a real Umeyama+ICP result (Track C), not a hand-set
    guess, so callers that place a mesh with this route should NOT show the "placement NOT
    calibrated" watermark load_object_pose_json's route still needs."""
    with open(path) as f:
        data = json.load(f)
    s = float(data['s'])
    R = np.array(data['R'], dtype=float)
    t = np.array(data['t'], dtype=float)
    return s, R, t, data.get('mesh_path')


def place_object_mesh_similarity(verts, s, R, t):
    """p' = s*(R@p) + t for every vertex -- the same similarity transform
    mesh_align.apply_similarity uses, kept as a tiny local pure function here rather than
    importing that ~900-line CLI module for one line of math."""
    return (s * verts) @ R.T + t


def rig_mesh_polys_for_row(row, rig_mesh_verts_rigframe, rig_mesh_tris, pose_field='rig_pose'):
    """World-frame (M,3,3) triangle-vertex array for the rig CAD mesh at this row's
    tracked pose, or None when the row has no fused rig_pose that tick -- same
    gap-hides-everything convention as row_to_scene's rig_triad_pose. `pose_field`
    selects 'rig_pose' (default, raw) or 'rig_pose_smoothed' (Phase 7), same convention
    as row_to_scene."""
    rig_pose = world_rig_pose(row, pose_field=pose_field)
    if rig_pose is None:
        return None
    R, t = rig_pose
    world_verts = msc.transform_mesh(rig_mesh_verts_rigframe, R, t)
    return msc.mesh_to_poly3d(world_verts, rig_mesh_tris)


def resultant_force_local(forces):
    """Sum the (4,3) per-taxel forces into one resultant 3-vector in the tactile
    sensor's own local frame (Fx, Fy, Fz), before rotation into world frame."""
    return np.asarray(forces, dtype=float).sum(axis=0)


def row_to_scene(row, tactile_offset, force_scale=1.0, pose_field='rig_pose',
                  tactile_field='tactile_pose'):
    """Pure per-row scene primitives, independent of matplotlib rendering.

    Returns {'rig_triad_pose': (R, t) or None, 'tactile_point': (3,) or None,
    'force_vector_world': (3,) or None}.

    A null rig_pose row (no fused estimate that tick) hides everything -- there's no
    tactile point to anchor a force arrow at even if `forces` happens to be present
    that tick. A null `forces` row keeps the triad/point but omits the arrow.

    `pose_field`/`tactile_field` select which manifest keys to read (default the raw
    'rig_pose'/'tactile_pose'; Phase 7's smooth_session.py adds 'rig_pose_smoothed'/
    'tactile_pose_smoothed' alongside them in the SAME row) -- lets a caller render
    either trajectory from one session directory.

    `force_vector_world` renders the force_on_object convention, not the raw sensor
    reading: a tactile sensor measures the reaction force pushing back on itself
    (Newton's 3rd law), which points away from whatever it's touching, so the resultant
    is negated here to point into the object instead (2026-08-21 finding -- confirmed by
    rendering the un-negated reading against a real poke session and seeing the arrow
    visibly point away from the object even at near-zero registration error; see
    dataset_export.py's module docstring for the full sign-convention writeup).
    """
    rig_pose = world_rig_pose(row, pose_field=pose_field)
    tactile_pose = tactile_pose_for_row(row, tactile_offset, tactile_field=tactile_field,
                                         pose_field=pose_field)

    force_vector_world = None
    if tactile_pose is not None and row.get('forces') is not None:
        R_world_tactile, _ = tactile_pose
        resultant_local = resultant_force_local(row['forces'])
        force_vector_world = -force_scale * (R_world_tactile @ resultant_local)

    return {
        'rig_triad_pose': rig_pose,
        'tactile_point': None if tactile_pose is None else tactile_pose[1],
        'force_vector_world': force_vector_world,
    }


def _draw_triad(ax, R, t, length, linewidth=1.5):
    """Draw one 3-axis (R/G/B = X/Y/Z) triad at (R, t), return its 3 line artists."""
    lines = []
    for i, color in enumerate(AXIS_COLORS):
        tip = t + R[:, i] * length
        line, = ax.plot([t[0], tip[0]], [t[1], tip[1]], [t[2], tip[2]],
                         color=color, linewidth=linewidth)
        lines.append(line)
    return lines


def _scene_bounds(world_transforms, rows, tactile_offset, padding=0.1, extra_points=None,
                   R_viz=None, pose_field='rig_pose', tactile_field=None):
    """Bounding box (min, max) per axis spanning the static cameras plus every row's
    tactile point (plus any extra_points, e.g. a static object mesh's world-frame
    vertices), so the animated view doesn't clip the rig's actual travel or the object.
    Computed in the viz frame (see viz_frame_pose's `R_viz`) so the bounds match what's
    actually drawn. `pose_field`/`tactile_field`: see row_to_scene."""
    points = [viz_frame_pose(R, t, R_viz=R_viz)[1] for R, t in world_transforms.values()]
    for row in rows:
        tactile_pose = tactile_pose_for_row(row, tactile_offset, tactile_field=tactile_field,
                                             pose_field=pose_field)
        if tactile_pose is not None:
            points.append(viz_frame_points(tactile_pose[1], R_viz=R_viz))
    if extra_points is not None and len(extra_points):
        points.extend(viz_frame_points(np.asarray(extra_points), R_viz=R_viz))
    points = np.array(points)
    center = (points.max(axis=0) + points.min(axis=0)) / 2.0
    half_range = max((points.max(axis=0) - points.min(axis=0)).max() / 2.0, 1e-3) + padding
    return center, half_range


def build_figure(world_transforms, rows, tactile_offset, cam_axis_length, object_mesh=None,
                  object_mesh_calibrated=False, R_viz=None, pose_field='rig_pose',
                  tactile_field='tactile_pose', title_suffix=''):
    """`object_mesh`, if given, is (verts_world (N,3), tris (M,3)) -- already placed in
    world frame by the caller, not tracked per-row like the rig mesh, so it's drawn once
    here as a static artist, same as the camera triads. `object_mesh_calibrated` says
    which placement route the caller used: False for B5's hand-set `--object-pose`
    guess (draws a red "placement NOT calibrated" watermark so it can never be mistaken
    for a registered result), True for a real measured `mesh_alignment.json`
    (--mesh-alignment, Track C's Umeyama+ICP result) -- no watermark, since that pose
    is an actual registration, not a guess. `R_viz` overrides the default R_VIZ_UP
    render rotation -- pass viz_up_rotation_from_mesh_alignment's result whenever
    object_mesh_calibrated is True, so the whole scene's "up" matches the mesh's own
    measured orientation instead of the camera-mount guess."""
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')

    for serial, (R, t) in world_transforms.items():
        R_cam_viz, t_cam_viz = viz_frame_pose(R, t, R_viz=R_viz)
        _draw_triad(ax, R_cam_viz, t_cam_viz, cam_axis_length, linewidth=2.5)
        ax.text(t_cam_viz[0], t_cam_viz[1], t_cam_viz[2], serial[-4:])

    object_mesh_verts = None
    if object_mesh is not None:
        object_mesh_verts, object_mesh_tris = object_mesh
        object_mesh_verts_viz = viz_frame_points(object_mesh_verts, R_viz=R_viz)
        collection = Poly3DCollection(msc.mesh_to_poly3d(object_mesh_verts_viz, object_mesh_tris),
                                       facecolor='tan', edgecolor='none', alpha=0.85)
        ax.add_collection3d(collection)
        if not object_mesh_calibrated:
            ax.text2D(0.5, 0.95, "placement NOT calibrated", transform=ax.transAxes,
                       color='red', fontweight='bold', ha='center')

    center, half_range = _scene_bounds(world_transforms, rows, tactile_offset,
                                        extra_points=object_mesh_verts, R_viz=R_viz,
                                        pose_field=pose_field, tactile_field=tactile_field)
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1, 1, 1))
    if title_suffix:
        ax.set_title(title_suffix)
    return fig, ax


def render_row(ax, row, tactile_offset, rig_axis_length, force_scale, dynamic_artists,
                rig_mesh=None, rig_mesh_color='0.6', cap_mesh=None, cap_mesh_color='0.25',
                R_viz=None, pose_field='rig_pose', tactile_field=None, title_suffix=''):
    """Remove the previous frame's dynamic artists and draw this row's triad/point/
    arrow/mesh (whichever are non-None). `rig_mesh`, if given, is (verts_rig_frame,
    tris) in the rig frame (see load_rig_mesh_in_rig_frame) -- re-transformed into
    world frame at this row's tracked pose, same as the triad. `cap_mesh` is the same
    shape (see load_cap_mesh_in_rig_frame) for the force-sensor-cap CAD -- placed via
    the same rig_mesh_polys_for_row composition, since cap_mesh_verts_to_rig_frame
    already expresses it in the rig frame. Returns the new list of dynamic artists.
    `R_viz` must match whatever build_figure used for this ax, so the moving
    rig/tactile/force stay in the same render frame as the static camera
    triads/object mesh. `pose_field`/`tactile_field`: see row_to_scene -- lets a
    caller render the smoothed trajectory ('rig_pose_smoothed'/
    'tactile_pose_smoothed') from the same manifest/session used for the raw one.
    `title_suffix`, if given, is appended to the per-frame title (e.g. "RAW" /
    "SMOOTHED") so a raw-vs-smoothed side-by-side pairing is visually labeled."""
    for artist in dynamic_artists:
        artist.remove()
    new_artists = []

    scene = row_to_scene(row, tactile_offset, force_scale=force_scale, pose_field=pose_field,
                          tactile_field=tactile_field)
    if scene['rig_triad_pose'] is not None:
        R, t = scene['rig_triad_pose']
        R_rig_viz, t_rig_viz = viz_frame_pose(R, t, R_viz=R_viz)
        new_artists.extend(_draw_triad(ax, R_rig_viz, t_rig_viz, rig_axis_length))
    if scene['tactile_point'] is not None:
        p = viz_frame_points(scene['tactile_point'], R_viz=R_viz)
        point, = ax.plot([p[0]], [p[1]], [p[2]], 'mo', markersize=6)
        new_artists.append(point)
        if scene['force_vector_world'] is not None:
            fv = viz_frame_points(scene['force_vector_world'], R_viz=R_viz)
            arrow = ax.quiver(p[0], p[1], p[2], fv[0], fv[1], fv[2], color='orange')
            new_artists.append(arrow)

    if rig_mesh is not None:
        rig_mesh_verts, rig_mesh_tris = rig_mesh
        polys = rig_mesh_polys_for_row(row, rig_mesh_verts, rig_mesh_tris, pose_field=pose_field)
        if polys is not None:
            polys_viz = viz_frame_points(polys, R_viz=R_viz)
            collection = Poly3DCollection(polys_viz, facecolor=rig_mesh_color, edgecolor='none',
                                           alpha=0.85)
            ax.add_collection3d(collection)
            new_artists.append(collection)

    if cap_mesh is not None:
        cap_mesh_verts, cap_mesh_tris = cap_mesh
        polys = rig_mesh_polys_for_row(row, cap_mesh_verts, cap_mesh_tris, pose_field=pose_field)
        if polys is not None:
            polys_viz = viz_frame_points(polys, R_viz=R_viz)
            collection = Poly3DCollection(polys_viz, facecolor=cap_mesh_color, edgecolor='none',
                                           alpha=0.95)
            ax.add_collection3d(collection)
            new_artists.append(collection)

    title = f"row {row['index']}  t={row['t']:.2f}"
    if title_suffix:
        title += f"  [{title_suffix}]"
    if scene['rig_triad_pose'] is None:
        title += "  (no rig pose)"
    ax.set_title(title)
    return new_artists


def export_video(world_transforms, rows, tactile_offset, cam_axis_length, rig_axis_length,
                  force_scale, fps, output_path, rig_mesh=None, cap_mesh=None, object_mesh=None,
                  object_mesh_calibrated=False, R_viz=None, pose_field='rig_pose',
                  tactile_field='tactile_pose', title_suffix=''):
    """Render every row through the 3D scene once, in order, to output_path as a video -- no
    interactive controls, a batch export (same precedent as playback_session.export_video).
    Reads pixels straight off the Agg canvas into cv2.VideoWriter rather than
    matplotlib.animation.save(), which needs an ffmpeg binary this environment doesn't have
    installed. Returns False (no file written) when rows is empty, since a VideoWriter can't be
    sized without at least one rendered frame. `pose_field`/`tactile_field`/`title_suffix`:
    see render_row -- lets this render either the raw or Phase 7 smoothed trajectory from
    one session directory, labeled accordingly."""
    if not rows:
        return False
    fig, ax = build_figure(world_transforms, rows, tactile_offset, cam_axis_length,
                            object_mesh=object_mesh, object_mesh_calibrated=object_mesh_calibrated,
                            R_viz=R_viz, pose_field=pose_field, tactile_field=tactile_field)
    canvas = fig.canvas
    dynamic_artists = []
    writer = None
    try:
        for row in rows:
            dynamic_artists = render_row(ax, row, tactile_offset, rig_axis_length, force_scale,
                                          dynamic_artists, rig_mesh=rig_mesh, cap_mesh=cap_mesh,
                                          R_viz=R_viz, pose_field=pose_field,
                                          tactile_field=tactile_field, title_suffix=title_suffix)
            canvas.draw()
            width, height = canvas.get_width_height()
            frame_rgba = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(
                height, width, 4)
            frame_bgr = cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            writer.write(frame_bgr)
    finally:
        if writer is not None:
            writer.release()
        plt.close(fig)
    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description='Standalone 3D scene visualizer (plan Phase 10): cameras + rig + '
                    'tactile force vector, animated from a recorded session.')
    parser.add_argument('session', type=str, help='Session directory, e.g. data/phase6_breakpoint')
    parser.add_argument('--serials', nargs=3, default=list(DEFAULT_SERIALS),
                         metavar=('CAM1', 'CAM2', 'CAM3'))
    parser.add_argument('--world-serial', default=None, type=str,
                         help='Camera whose frame the recorded rig_pose is expressed in. '
                              'Default: the first --serials entry (matches '
                              'rig_fusion_live.py\'s default).')
    parser.add_argument('--extrinsics', default=DEFAULT_EXTRINSICS, type=str,
                         help='Path to compute_extrinsics.py output JSON.')
    parser.add_argument('--tactile-offset-m', default=rg.DEFAULT_TACTILE_OFFSET_M, type=float,
                         help='rig_center -> tactile_point offset, meters (fallback path only, '
                              'for manifests recorded before Phase 7 added the tactile_pose '
                              'field).')
    parser.add_argument('--force-scale', default=0.05, type=float,
                         help='Meters of arrow length per Newton of resultant force. Default '
                              '0.05 m/N renders a single-digit-Newton press (Phase 3/4/6\'s '
                              'observed range) as a several-cm arrow instead of a sub-pixel nub.')
    parser.add_argument('--cam-axis-length', default=0.05, type=float,
                         help='Camera triad axis length, meters.')
    parser.add_argument('--rig-axis-length', default=0.03, type=float,
                         help='Rig-center triad axis length, meters.')
    parser.add_argument('--rig-mesh', default=None, type=str,
                         help='Path to the rig CAD mesh (STL/OBJ/PLY, e.g. '
                              f'"{DEFAULT_RIG_MESH}") to draw at each row\'s tracked rig '
                              'pose. Omit to skip mesh rendering entirely (default).')
    parser.add_argument('--rig-mesh-max-tris', default=800, type=int,
                         help='Decimate the rig mesh to at most this many triangles before '
                              'animating -- the mount STL\'s full 7186 triangles would crawl '
                              'in matplotlib over hundreds of frames.')
    parser.add_argument('--rig-mesh-azimuth-deg', default=0.0, type=float,
                         help='Extra rotation about Z_rig applied to the rig mesh before '
                              'placing it at each row\'s pose. The STL->rig_center frame '
                              'offset is CAD-derived (F2b), but azimuthal alignment between '
                              'the STL\'s own pocket layout and rig_geometry\'s phi=0 '
                              'reference is not independently verified -- tune this by eye '
                              'if the mount\'s blades don\'t sit on the detected tags.')
    parser.add_argument('--cap-mesh', default=None, type=str,
                         help='Path to the force-sensor-cap CAD mesh (STL/OBJ/PLY, e.g. '
                              f'"{DEFAULT_CAP_MESH}") to draw at each row\'s tracked tactile '
                              'point. Omit to skip mesh rendering entirely (default).')
    parser.add_argument('--cap-mesh-max-tris', default=800, type=int,
                         help='Decimate the cap mesh to at most this many triangles before '
                              'animating.')
    parser.add_argument('--object-mesh', default=None, type=str,
                         help='Path to a scanned object mesh (STL/OBJ/PLY) to draw statically '
                              'in world frame at --object-pose. B5\'s placeholder slot: the '
                              'pose is hand-set, not measured, so the render is always '
                              'watermarked "placement NOT calibrated". Requires --object-pose.')
    parser.add_argument('--object-pose', default=None, type=str,
                         help='Path to a JSON file {"R": 3x3 (optional), "t": [x,y,z]} giving '
                              'a hand-set world-frame pose to place --object-mesh at. Mutually '
                              'exclusive with --mesh-alignment; the render is watermarked '
                              '"placement NOT calibrated" on this route.')
    parser.add_argument('--mesh-alignment', default=None, type=str,
                         help='Path to mesh_align.py\'s measured mesh_alignment.json (Track '
                              'C\'s Umeyama+ICP registration: {"s","R","t","mesh_path",...}). '
                              'Mutually exclusive with --object-pose. If --object-mesh is '
                              'omitted, defaults to this file\'s own "mesh_path" field. No '
                              '"NOT calibrated" watermark on this route -- it is a real '
                              'registration result, not a guess.')
    parser.add_argument('--object-mesh-max-tris', default=2000, type=int,
                         help='Decimate --object-mesh to at most this many triangles before '
                              'rendering (it\'s drawn once, statically, not per-frame, so this '
                              'can be higher than --rig-mesh-max-tris).')
    parser.add_argument('--fps', default=None, type=float,
                         help='Playback rate. Default: inferred from the manifest\'s own '
                              'recorded timestamps (median frame-to-frame delta).')
    parser.add_argument('--save-video', default=None, type=str,
                         help='Also write the full session to this video file (e.g. out.mp4), '
                              'one frame per manifest row, before opening the interactive '
                              'window below.')
    parser.add_argument('--no-show', action='store_true',
                         help='Skip the interactive matplotlib window entirely (useful with '
                              '--save-video when no display is available, e.g. over SSH).')
    parser.add_argument('--pose-source', default='raw', choices=('raw', 'smoothed'),
                         help='Phase 7: "raw" (default) reads the manifest\'s \'rig_pose\'/'
                              '\'tactile_pose\' fields; "smoothed" reads \'rig_pose_smoothed\'/'
                              '\'tactile_pose_smoothed\' (written by smooth_session.py '
                              'alongside the raw fields in the SAME manifest) -- lets a '
                              'raw-vs-smoothed comparison render from one session directory.')
    return parser.parse_args()


def main():
    from matplotlib.animation import FuncAnimation
    from playback_session import infer_fps

    args = parse_args()
    world_serial = args.world_serial or args.serials[0]
    pose_field = 'rig_pose' if args.pose_source == 'raw' else 'rig_pose_smoothed'
    tactile_field = 'tactile_pose' if args.pose_source == 'raw' else 'tactile_pose_smoothed'
    title_suffix = '' if args.pose_source == 'raw' else 'SMOOTHED'

    rows = load_manifest(args.session)
    if not rows:
        raise ValueError(f"empty manifest: {args.session}")
    fps = args.fps if args.fps is not None else infer_fps(rows)
    interval_ms = max(int(round(1000.0 / fps)), 1)
    print(f"Loaded {len(rows)} rows from {args.session}, playback fps={fps:.1f} "
          f"({sum(1 for r in rows if r.get(pose_field) is not None)} with a fused rig pose, "
          f"pose_source={args.pose_source})")

    edges = rf.load_fitted_extrinsics(args.extrinsics)
    world_transforms = rf.build_world_transforms(edges, world_serial, args.serials)
    tactile_offset = rg.tactile_point_in_rig_frame(args.tactile_offset_m)

    rig_mesh = None
    if args.rig_mesh:
        rig_mesh = load_rig_mesh_in_rig_frame(args.rig_mesh, args.rig_mesh_max_tris,
                                               azimuth_deg=args.rig_mesh_azimuth_deg)
        print(f"Loaded rig mesh {args.rig_mesh}: {len(rig_mesh[1])} triangles "
              f"(decimated to <= {args.rig_mesh_max_tris})")

    cap_mesh = None
    if args.cap_mesh:
        cap_mesh = load_cap_mesh_in_rig_frame(args.cap_mesh, args.cap_mesh_max_tris,
                                               tactile_offset_m=args.tactile_offset_m)
        print(f"Loaded cap mesh {args.cap_mesh}: {len(cap_mesh[1])} triangles "
              f"(decimated to <= {args.cap_mesh_max_tris})")

    if args.object_pose and args.mesh_alignment:
        raise ValueError("--object-pose and --mesh-alignment are mutually exclusive")

    object_mesh = None
    object_mesh_calibrated = False
    R_viz = None
    if args.mesh_alignment:
        s_obj, R_obj, t_obj, alignment_mesh_path = load_mesh_alignment_json(args.mesh_alignment)
        object_mesh_path = args.object_mesh or alignment_mesh_path
        if not object_mesh_path:
            raise ValueError("--mesh-alignment's file has no \"mesh_path\" and --object-mesh "
                              "was not given")
        obj_verts, obj_tris = msc.load_mesh_m(object_mesh_path)
        obj_verts, obj_tris = msc.decimate(obj_verts, obj_tris, args.object_mesh_max_tris)
        object_mesh = (place_object_mesh_similarity(obj_verts, s_obj, R_obj, t_obj), obj_tris)
        object_mesh_calibrated = True
        # Derive "world up" from this real registration rather than R_VIZ_UP's
        # camera-mount guess (2026-08-21 user feedback: with only the guess, the
        # registered mesh rendered tilted/upside-down even though camera/rig/force
        # looked fine) -- see viz_up_rotation_from_mesh_alignment's docstring.
        R_viz = viz_up_rotation_from_mesh_alignment(R_obj)
        print(f"Loaded object mesh {object_mesh_path}: {len(obj_tris)} triangles "
              f"(decimated to <= {args.object_mesh_max_tris}) -- registered pose from "
              f"{args.mesh_alignment} (s={s_obj:.4f}), render \"up\" derived from this "
              "registration")
    elif args.object_mesh:
        if not args.object_pose:
            raise ValueError("--object-mesh requires --object-pose or --mesh-alignment")
        obj_verts, obj_tris = msc.load_mesh_m(args.object_mesh)
        obj_verts, obj_tris = msc.decimate(obj_verts, obj_tris, args.object_mesh_max_tris)
        R_obj, t_obj = load_object_pose_json(args.object_pose)
        object_mesh = (msc.transform_mesh(obj_verts, R_obj, t_obj), obj_tris)
        print(f"Loaded object mesh {args.object_mesh}: {len(obj_tris)} triangles "
              f"(decimated to <= {args.object_mesh_max_tris}) -- placement NOT calibrated "
              f"(hand-set pose from {args.object_pose})")

    if args.save_video:
        wrote = export_video(world_transforms, rows, tactile_offset, args.cam_axis_length,
                              args.rig_axis_length, args.force_scale, fps, args.save_video,
                              rig_mesh=rig_mesh, cap_mesh=cap_mesh, object_mesh=object_mesh,
                              object_mesh_calibrated=object_mesh_calibrated, R_viz=R_viz,
                              pose_field=pose_field, tactile_field=tactile_field,
                              title_suffix=title_suffix)
        print(f"--save-video: wrote {len(rows)} frames to {args.save_video} ({fps:.1f} fps)"
              if wrote else "--save-video: no rows to export.")

    if args.no_show:
        return None

    fig, ax = build_figure(world_transforms, rows, tactile_offset, args.cam_axis_length,
                            object_mesh=object_mesh, object_mesh_calibrated=object_mesh_calibrated,
                            R_viz=R_viz, pose_field=pose_field, tactile_field=tactile_field,
                            title_suffix=title_suffix)
    dynamic_artists = []

    def update(frame_index):
        nonlocal dynamic_artists
        dynamic_artists = render_row(ax, rows[frame_index], tactile_offset,
                                      args.rig_axis_length, args.force_scale, dynamic_artists,
                                      rig_mesh=rig_mesh, cap_mesh=cap_mesh, R_viz=R_viz,
                                      pose_field=pose_field, tactile_field=tactile_field,
                                      title_suffix=title_suffix)
        return dynamic_artists

    anim = FuncAnimation(fig, update, frames=len(rows), interval=interval_ms, blit=False)
    plt.show()
    return anim


if __name__ == '__main__':
    main()
