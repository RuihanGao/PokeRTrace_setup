"""Open3D-based 3D scene visualizer (Phase 9 overhaul, 2026-08-21): a richer,
orbit-able sibling to scene_visualizer_3d.py's matplotlib renderer, which the
user found "sparse and flat-colored" after also flagging (and having fixed --
see scene_visualizer_3d.R_VIZ_UP/viz_frame_pose/viz_frame_points) a
coordinate-frame bug in that tool.

Shows one Open3D scene with everything at once, for one chosen manifest row:
the 3 camera poses (RGB axis triads, same X/Y/Z=R/G/B convention as the
matplotlib tool), the registered object mesh (its real UV texture, loaded
directly via o3d.io.read_triangle_mesh rather than mesh_scene's verts/tris-only
loader -- that loader is fine for pure geometry math but drops texture info),
the rig CAD mesh at that row's tracked pose, and the tactile sensor's point +
force-on-object vector. An optional faint point trail of every row's tactile
point shows the rig's travel across the whole session, addressing the same
"sparse" complaint without a full frame-by-frame animation loop.

Reuses scene_visualizer_3d.row_to_scene / rig_mesh_polys_for_row / viz_frame_pose
/ viz_frame_points (same world-frame math, same "world up" fix) and
rig_fusion.build_world_transforms -- this file adds only the Open3D-specific
geometry construction, no new world-frame logic. This is an additional sibling
script, not a replacement: scene_visualizer_3d.py's matplotlib path is
unchanged and still works, per the plan's own "keep the existing path working
until the new one is verified equivalent" instruction.

The pure geometry-assembly functions below (triad_lines, force_arrow_lines,
merge_linesets, build_scene_linesets) return plain numpy arrays, no Open3D
objects, and are unit tested in test_scene_visualizer_open3d.py. The thin
Open3D object construction/display layer (make_*, build_open3d_scene, main)
is not directly unit tested -- same untested-rendering-layer split as
scene_visualizer_3d.py's own matplotlib calls.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import open3d as o3d

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_fusion as rf
import rig_geometry as rg

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scene_mesh'))
import mesh_scene as msc

from playback_session import load_manifest
from scene_visualizer_3d import (
    DEFAULT_SERIALS, DEFAULT_EXTRINSICS, DEFAULT_RIG_MESH, DEFAULT_CAP_MESH, R_VIZ_UP,
    load_rig_mesh_in_rig_frame, load_cap_mesh_in_rig_frame, load_object_pose_json,
    load_mesh_alignment_json, place_object_mesh_similarity, row_to_scene,
    rig_mesh_polys_for_row, viz_frame_pose, viz_frame_points,
    viz_up_rotation_from_mesh_alignment,
)

AXIS_RGB_COLORS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
FORCE_ARROW_COLOR = (1.0, 0.65, 0.0)
TACTILE_POINT_COLOR = (1.0, 0.0, 1.0)
TACTILE_TRAIL_COLOR = (0.7, 0.5, 0.7)
RIG_MESH_COLOR = (0.5, 0.5, 0.5)
CAP_MESH_COLOR = (0.2, 0.2, 0.2)


def triad_lines(R, t, length):
    """One 3-axis (R/G/B = X/Y/Z) triad at world pose (R, t), as raw LineSet
    arrays: (points (6,3), lines (3,2) vertex-index pairs, colors (3,3)) --
    same per-axis color convention as scene_visualizer_3d.AXIS_COLORS."""
    R, t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
    points = np.empty((6, 3))
    for i in range(3):
        points[2 * i] = t
        points[2 * i + 1] = t + R[:, i] * length
    lines = np.array([[0, 1], [2, 3], [4, 5]])
    colors = np.array(AXIS_RGB_COLORS)
    return points, lines, colors


def force_arrow_lines(point, vector):
    """A single line segment from `point` to `point + vector`, as raw LineSet
    arrays (points (2,3), lines (1,2), colors (1,3)) -- a plain segment, not a
    cone-tipped arrow mesh, to keep this pure/testable (same visual role as
    scene_visualizer_3d.py's ax.quiver call, just without the arrowhead glyph)."""
    point, vector = np.asarray(point, dtype=float), np.asarray(vector, dtype=float)
    points = np.array([point, point + vector])
    lines = np.array([[0, 1]])
    colors = np.array([FORCE_ARROW_COLOR])
    return points, lines, colors


def merge_linesets(linesets):
    """Concatenate a list of (points, lines, colors) triples into one, offsetting
    each entry's line vertex-indices by the running point count -- so several
    independent triads/arrows can be drawn as a single o3d.geometry.LineSet."""
    all_points, all_lines, all_colors = [], [], []
    offset = 0
    for points, lines, colors in linesets:
        points = np.asarray(points, dtype=float)
        lines = np.asarray(lines, dtype=int)
        colors = np.asarray(colors, dtype=float)
        all_points.append(points)
        all_lines.append(lines + offset)
        all_colors.append(colors)
        offset += len(points)
    if not all_points:
        return np.zeros((0, 3)), np.zeros((0, 2), dtype=int), np.zeros((0, 3))
    return (np.concatenate(all_points, axis=0),
            np.concatenate(all_lines, axis=0),
            np.concatenate(all_colors, axis=0))


def build_scene_linesets(world_transforms, row, tactile_offset, cam_axis_length=0.05,
                          rig_axis_length=0.03, force_scale=1.0, R_viz=None,
                          pose_field='rig_pose', tactile_field=None):
    """All of one row's triad/arrow geometry (static camera triads + that row's
    rig triad + force arrow, if present), viz-frame transformed (see
    scene_visualizer_3d.viz_frame_pose) and merged into a single (points, lines,
    colors) triple ready for one o3d.geometry.LineSet. `R_viz` overrides the
    default R_VIZ_UP render rotation -- pass
    scene_visualizer_3d.viz_up_rotation_from_mesh_alignment's result whenever a
    registered object mesh is in the scene. `pose_field`/`tactile_field`: see
    scene_visualizer_3d.row_to_scene -- lets a caller render the smoothed
    trajectory ('rig_pose_smoothed'/'tactile_pose_smoothed') instead of the raw one.

    Returns (points, lines, colors, tactile_point_viz) -- tactile_point_viz is
    (3,) or None (drawn separately as a sphere, not a line)."""
    linesets = []
    for R, t in world_transforms.values():
        R_cam_viz, t_cam_viz = viz_frame_pose(R, t, R_viz=R_viz)
        linesets.append(triad_lines(R_cam_viz, t_cam_viz, cam_axis_length))

    scene = row_to_scene(row, tactile_offset, force_scale=force_scale,
                          pose_field=pose_field, tactile_field=tactile_field)
    tactile_point_viz = None
    if scene['rig_triad_pose'] is not None:
        R_rig_viz, t_rig_viz = viz_frame_pose(*scene['rig_triad_pose'], R_viz=R_viz)
        linesets.append(triad_lines(R_rig_viz, t_rig_viz, rig_axis_length))
    if scene['tactile_point'] is not None:
        tactile_point_viz = viz_frame_points(scene['tactile_point'], R_viz=R_viz)
        if scene['force_vector_world'] is not None:
            fv_viz = viz_frame_points(scene['force_vector_world'], R_viz=R_viz)
            linesets.append(force_arrow_lines(tactile_point_viz, fv_viz))

    points, lines, colors = merge_linesets(linesets)
    return points, lines, colors, tactile_point_viz


def tactile_trail_points(rows, tactile_offset, R_viz=None, pose_field='rig_pose',
                          tactile_field='tactile_pose'):
    """Every row's viz-frame tactile point, skipping gap rows (no rig_pose that
    tick) -- a cheap stand-in for a full frame-by-frame animation, showing the
    rig's travel across the whole session as a faint point trail. `pose_field`/
    `tactile_field`: see scene_visualizer_3d.row_to_scene -- lets a caller render
    the smoothed trajectory instead of the raw one."""
    from playback_session import tactile_pose_for_row
    points = []
    for row in rows:
        tactile_pose = tactile_pose_for_row(row, tactile_offset, tactile_field=tactile_field,
                                             pose_field=pose_field)
        if tactile_pose is not None:
            points.append(viz_frame_points(tactile_pose[1], R_viz=R_viz))
    return np.array(points) if points else np.zeros((0, 3))


def make_lineset(points, lines, colors):
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(points)
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector(colors)
    return ls


def make_tactile_point_geometry(center, radius=0.008, color=TACTILE_POINT_COLOR):
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.translate(center)
    sphere.paint_uniform_color(color)
    sphere.compute_vertex_normals()
    return sphere


def make_tactile_trail_geometry(points, color=TACTILE_TRAIL_COLOR):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    pc.paint_uniform_color(color)
    return pc


def make_rig_mesh_geometry(polys, color=RIG_MESH_COLOR):
    """polys: (M, 3, 3) triangle-vertex array (rig_mesh_polys_for_row's own
    output shape) -> one flat-colored TriangleMesh with M independent
    triangles (no shared-vertex welding needed for a non-deforming display-only
    mesh)."""
    polys = np.asarray(polys, dtype=float)
    verts = polys.reshape(-1, 3)
    tris = np.arange(len(verts)).reshape(-1, 3)
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(tris)
    mesh.paint_uniform_color(color)
    mesh.compute_vertex_normals()
    return mesh


def load_textured_object_mesh(path, s, R, t, R_viz=None):
    """Load an object mesh keeping its real UV texture (unlike mesh_scene.load_mesh_m,
    which returns bare verts/tris for pure geometry math) and place it via the
    measured similarity transform. A similarity transform only moves vertex
    positions, so the mesh's existing triangle_uvs/textures stay valid unchanged."""
    mesh = o3d.io.read_triangle_mesh(path, enable_post_processing=True)
    verts_placed = place_object_mesh_similarity(np.asarray(mesh.vertices), s, R, t)
    mesh.vertices = o3d.utility.Vector3dVector(viz_frame_points(verts_placed, R_viz=R_viz))
    mesh.compute_vertex_normals()
    return mesh


def build_open3d_scene(world_transforms, row, tactile_offset, rig_mesh=None, cap_mesh=None,
                        object_mesh_geometry=None, trail_points=None,
                        cam_axis_length=0.05, rig_axis_length=0.03, force_scale=1.0,
                        R_viz=None, pose_field='rig_pose', tactile_field=None):
    """Assemble every o3d.geometry.* artist for one row into a single list, ready
    for o3d.visualization.draw_geometries. `rig_mesh` is (verts_rig_frame, tris)
    in the rig frame (see scene_visualizer_3d.load_rig_mesh_in_rig_frame); `cap_mesh`
    is the same shape for the force-sensor-cap CAD (see
    scene_visualizer_3d.load_cap_mesh_in_rig_frame), placed via the same
    rig_mesh_polys_for_row composition. `object_mesh_geometry` is an
    already-placed, already-viz-framed o3d.geometry.TriangleMesh (see
    load_textured_object_mesh). `R_viz` overrides the default R_VIZ_UP render
    rotation and must match whatever was used to build
    `object_mesh_geometry`/`trail_points`, or the pieces will disagree on which
    way is "up". `pose_field`/`tactile_field`: see
    scene_visualizer_3d.row_to_scene -- lets a caller render the smoothed
    trajectory instead of the raw one."""
    points, lines, colors, tactile_point_viz = build_scene_linesets(
        world_transforms, row, tactile_offset, cam_axis_length=cam_axis_length,
        rig_axis_length=rig_axis_length, force_scale=force_scale, R_viz=R_viz,
        pose_field=pose_field, tactile_field=tactile_field)
    geometries = [make_lineset(points, lines, colors)]

    if tactile_point_viz is not None:
        geometries.append(make_tactile_point_geometry(tactile_point_viz))

    if trail_points is not None and len(trail_points):
        geometries.append(make_tactile_trail_geometry(trail_points))

    if rig_mesh is not None:
        rig_mesh_verts, rig_mesh_tris = rig_mesh
        polys = rig_mesh_polys_for_row(row, rig_mesh_verts, rig_mesh_tris, pose_field=pose_field)
        if polys is not None:
            geometries.append(make_rig_mesh_geometry(viz_frame_points(polys, R_viz=R_viz)))

    if cap_mesh is not None:
        cap_mesh_verts, cap_mesh_tris = cap_mesh
        polys = rig_mesh_polys_for_row(row, cap_mesh_verts, cap_mesh_tris, pose_field=pose_field)
        if polys is not None:
            geometries.append(make_rig_mesh_geometry(viz_frame_points(polys, R_viz=R_viz),
                                                       color=CAP_MESH_COLOR))

    if object_mesh_geometry is not None:
        geometries.append(object_mesh_geometry)

    return geometries


def parse_args():
    parser = argparse.ArgumentParser(
        description='Open3D 3D scene visualizer (Phase 9 overhaul): cameras + rig + '
                    'tactile force + registered object mesh, one row at a time, '
                    'interactive/orbit-able.')
    parser.add_argument('session', type=str, help='Session directory, e.g. data/phase6_breakpoint')
    parser.add_argument('--serials', nargs=3, default=list(DEFAULT_SERIALS),
                         metavar=('CAM1', 'CAM2', 'CAM3'))
    parser.add_argument('--world-serial', default=None, type=str,
                         help="Camera whose frame the recorded rig_pose is expressed in. "
                              "Default: the first --serials entry.")
    parser.add_argument('--extrinsics', default=DEFAULT_EXTRINSICS, type=str)
    parser.add_argument('--tactile-offset-m', default=rg.DEFAULT_TACTILE_OFFSET_M, type=float)
    parser.add_argument('--force-scale', default=0.05, type=float)
    parser.add_argument('--cam-axis-length', default=0.05, type=float)
    parser.add_argument('--rig-axis-length', default=0.03, type=float)
    parser.add_argument('--row', default=None, type=int,
                         help='Manifest row index to render the dynamic content (rig/tactile/'
                              'force) at. Default: the first row with a fused rig pose.')
    parser.add_argument('--no-trail', action='store_true',
                         help="Skip the faint whole-session tactile-point trail.")
    parser.add_argument('--rig-mesh', default=None, type=str)
    parser.add_argument('--rig-mesh-max-tris', default=800, type=int)
    parser.add_argument('--rig-mesh-azimuth-deg', default=0.0, type=float)
    parser.add_argument('--cap-mesh', default=None, type=str,
                         help='Path to the force-sensor-cap CAD mesh (STL/OBJ/PLY, e.g. '
                              f'"{DEFAULT_CAP_MESH}") to draw at each row\'s tracked tactile '
                              'point.')
    parser.add_argument('--cap-mesh-max-tris', default=800, type=int)
    parser.add_argument('--object-mesh', default=None, type=str)
    parser.add_argument('--object-pose', default=None, type=str)
    parser.add_argument('--mesh-alignment', default=None, type=str)
    parser.add_argument('--pose-source', default='raw', choices=('raw', 'smoothed'),
                         help='Phase 7: "raw" (default) reads the manifest\'s \'rig_pose\'/'
                              '\'tactile_pose\' fields; "smoothed" reads \'rig_pose_smoothed\'/'
                              '\'tactile_pose_smoothed\' (written by smooth_session.py '
                              'alongside the raw fields in the SAME manifest) -- same flag as '
                              'scene_visualizer_3d.py, closing this tool\'s previous gap of '
                              'always reading the raw trajectory.')
    parser.add_argument('--save-screenshot', default=None, type=str,
                         help='Render one offscreen screenshot to this PNG path (no display '
                              'needed) instead of / in addition to the interactive window.')
    parser.add_argument('--save-video', default=None, type=str,
                         help='Render every manifest row through this Open3D scene to this '
                              'video file (e.g. out.mp4), Open3D-frame-quality output instead '
                              'of scene_visualizer_3d.py --save-video\'s flatter matplotlib '
                              'Poly3DCollection rendering. No display needed.')
    parser.add_argument('--video-fps', default=None, type=float,
                         help='--save-video playback rate. Default: inferred from the '
                              'manifest\'s own recorded timestamps (median frame-to-frame '
                              'delta), same as scene_visualizer_3d.py.')
    parser.add_argument('--no-show', action='store_true',
                         help='Skip the interactive orbit-able window (useful with '
                              '--save-screenshot/--save-video when no display is available).')
    parser.add_argument('--viewpoint', default=None, type=str,
                         help='Path to a viewpoint JSON (see --pick-viewpoint) to use for '
                              '--save-screenshot/--save-video instead of the fixed '
                              'VIDEO_FRONT/VIDEO_UP default.')
    parser.add_argument('--front', nargs=3, default=None, type=float, metavar=('FX', 'FY', 'FZ'),
                         help='Override VIDEO_FRONT (camera sits at lookat + front*distance, '
                              'see the VIDEO_FRONT comment) for --save-screenshot/--save-video '
                              'when --viewpoint is not given. E.g. a low-elevation near-'
                              'horizontal "front" view instead of the near-overhead default: '
                              '--front 0.15 -0.95 0.15.')
    parser.add_argument('--up', nargs=3, default=None, type=float, metavar=('UX', 'UY', 'UZ'),
                         help='Override VIDEO_UP to pair with --front.')
    parser.add_argument('--pick-viewpoint', action='store_true',
                         help='Open an interactive window on this row\'s scene (needs a real '
                              'display) -- orbit/pan/zoom to the desired render angle, then '
                              'close the window to save that view to --viewpoint (required '
                              'with this flag). Exits without rendering; rerun without '
                              '--pick-viewpoint (keeping --viewpoint) to render with it.')
    return parser.parse_args()


# Open3D's ViewControl positions the render camera at lookat + front*distance
# (confirmed empirically 2026-08-21 via convert_to_pinhole_camera_parameters()
# on a synthetic two-point test scene: front=(0,-1,-0.3) put the camera at
# world Z=-0.42 while the real poke-session scene's lookat sits around
# Z=-0.44 -- i.e. the OLD front's negative Z component placed the render
# camera BELOW the tabletop, looking up at its underside, not above it
# looking down. That is what the user saw as "the scene is upside-down" in
# poke_session_open3d.mp4 -- the mesh's own orientation/R_viz was already
# correct (checked: after R_viz, the mesh's flattest PCA axis is within ~9
# degrees of +Z, and the 3 camera triads sit at higher viz-Z than the mesh),
# only this rendering viewpoint was wrong. Fix: flip the Z component positive
# so the render camera sits above the scene (verified: camera Z ends up
# higher than every camera triad's own Z), looking down at it.
#
# Round 4 (2026-08-21, user feedback on the round-3 render): the above fix's
# shallow ~32-degree elevation (atan(0.5/0.8)) still read as "the plush toy
# is pointing down, underneath the tabletop" and "the trail doesn't touch
# the point cloud". Numerically this scene's data is correct in every check
# that matters: the real measured `plane_normal` from mesh_alignment.json
# (fit from actual depth points, sign-disambiguated by confirming all 3
# cameras sit on its positive side) agrees with the mesh-derived world_up
# to within 0.1 degrees, and the tactile trail's raw world-frame points
# (independent of R_viz entirely) sit a median 2.5cm from the mesh surface,
# ~3cm above the registered table plane -- both consistent with a sensor
# genuinely poking the top of an object sitting on the table, not a
# flipped/offset registration. The illusion was purely a framing artifact:
# at a shallow ~32-degree elevation over a wide, sparsely-reconstructed
# tabletop, the table's far edge projects HIGHER on screen than a correctly
# on-top-of-the-table object placed nearer the camera, reading as "the
# object is behind/under the table's far edge" even though its actual Z is
# above the table everywhere it matters. Fix: steepen the elevation to
# ~70 degrees (atan(0.94/sqrt(0.15^2+0.3^2))) -- confirmed by direct
# screenshot inspection this removes the illusion (object and trail cluster
# render clearly inside/on top of the table outline, same read as a true
# top-down shot) while keeping enough tilt for depth perception, unlike a
# pure top-down front which flattens every triad into an unreadable dot.
VIDEO_FRONT = (0.15, -0.3, 0.94)
VIDEO_UP = (0.0, 0.0, 1.0)


def _combined_center(geometries):
    """World-frame center of the combined axis-aligned bounding box of every
    geometry -- shared by _save_screenshot and export_video so both pick the
    same lookat point for a given scene."""
    bboxes = [geom.get_axis_aligned_bounding_box() for geom in geometries]
    return (np.min([b.min_bound for b in bboxes], axis=0)
            + np.max([b.max_bound for b in bboxes], axis=0)) / 2.0


def _rviz_sidecar_path(viewpoint_path):
    return viewpoint_path + '.rviz.json'


def pick_viewpoint(geometries, output_path, window_name='pick viewpoint',
                    image_size=(1024, 768), R_viz=None):
    """Interactive viewpoint picker (2026-08-21 user request: VIDEO_FRONT/VIDEO_UP
    is one fixed guess, and the user wants to choose the render camera's angle by
    hand instead). Opens a normal orbit-able window on `geometries`; the user
    drags/scrolls to the desired angle, then closes the window, and this saves
    that exact view as an Open3D PinholeCameraParameters JSON to `output_path`.
    Reload it later via load_viewpoint + the --viewpoint flag to reuse that same
    view in _save_screenshot/export_video instead of VIDEO_FRONT/VIDEO_UP.

    Also saves the `R_viz` that was active in *this* scene (defaulting to
    R_VIZ_UP, same as viz_frame_pose/viz_frame_points) to a JSON sidecar next to
    `output_path`: the picked camera extrinsic is an absolute pose in
    `geometries`' own coordinates, which are already rotated by R_viz -- so
    replaying it against a scene built with a *different* R_viz (e.g. picking
    without --mesh-alignment, then rendering with it) would point the camera
    somewhere else entirely. _apply_viewpoint uses this sidecar to correct for
    that whenever the two R_viz's differ (2026-08-21 bug: picked view didn't
    match between a plain render and a --mesh-alignment render)."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=image_size[0], height=image_size[1])
    for geom in geometries:
        vis.add_geometry(geom)
    vis.get_render_option().mesh_show_back_face = True
    print("Orbit/pan/zoom (mouse) to the desired render angle, then close this "
          f"window to save it to {output_path}.")
    vis.run()
    params = vis.get_view_control().convert_to_pinhole_camera_parameters()
    vis.destroy_window()
    o3d.io.write_pinhole_camera_parameters(output_path, params)
    effective_R_viz = R_VIZ_UP if R_viz is None else np.asarray(R_viz, dtype=float)
    with open(_rviz_sidecar_path(output_path), 'w') as f:
        json.dump({'R_viz': effective_R_viz.tolist()}, f)
    print(f"Saved viewpoint to {output_path}")


def load_viewpoint(path):
    """Load a viewpoint JSON saved by pick_viewpoint, for _save_screenshot/
    export_video's `viewpoint=` argument. Returns (params, R_viz_at_pick_time) --
    R_viz_at_pick_time is None (assume it matches whatever's rendering now, the
    old pre-2026-08-21-fix behavior) if the sidecar from pick_viewpoint is
    missing, e.g. a viewpoint file saved before this fix."""
    params = o3d.io.read_pinhole_camera_parameters(path)
    sidecar = _rviz_sidecar_path(path)
    R_viz_at_pick = None
    if os.path.exists(sidecar):
        with open(sidecar) as f:
            R_viz_at_pick = np.asarray(json.load(f)['R_viz'], dtype=float)
    return params, R_viz_at_pick


def _apply_viewpoint(ctr, center, viewpoint=None, current_R_viz=None,
                      front=VIDEO_FRONT, up=VIDEO_UP):
    """Point the view at either a user-picked `viewpoint` (see pick_viewpoint/
    load_viewpoint) or the default fixed `front`/`up` looking at `center` --
    shared by _save_screenshot and export_video so both honor --viewpoint the
    same way.

    `viewpoint` is the (params, R_viz_at_pick) tuple load_viewpoint returns.
    If the scene being rendered now uses a different R_viz than was active when
    the viewpoint was picked (e.g. picked without --mesh-alignment, applied
    with it), the saved extrinsic is corrected by the rotation delta between
    the two so the camera lands on the same *physical* viewpoint rather than
    the same raw numbers in a now-differently-rotated coordinate frame.

    `params` (the loaded viewpoint) is never mutated: export_video calls this
    once per row with the SAME `viewpoint` object, so writing the corrected
    extrinsic back into `params` (2026-08-21 bug, round6_myview.mp4) would have
    every subsequent call re-apply the correction on top of the previous
    call's already-corrected result, compounding a rotation frame over frame
    -- "the whole tabletop scene is rotating per-frame". Instead, the
    correction is recomputed fresh from `params`' original, untouched
    extrinsic on every call, and handed to the renderer via a throwaway
    PinholeCameraParameters."""
    if viewpoint is not None:
        params, R_viz_at_pick = viewpoint
        effective_current = R_VIZ_UP if current_R_viz is None else np.asarray(current_R_viz, dtype=float)
        extrinsic = np.array(params.extrinsic)
        if R_viz_at_pick is not None and not np.allclose(R_viz_at_pick, effective_current):
            delta = R_viz_at_pick @ effective_current.T
            extrinsic[:3, :3] = extrinsic[:3, :3] @ delta
        applied = o3d.camera.PinholeCameraParameters()
        applied.intrinsic = params.intrinsic
        applied.extrinsic = extrinsic
        ctr.convert_from_pinhole_camera_parameters(applied, allow_arbitrary=True)
    else:
        ctr.set_front(front)
        ctr.set_up(up)
        ctr.set_lookat(center.tolist())


def _save_screenshot(geometries, path, image_size=(1024, 768), viewpoint=None, R_viz=None,
                      front=VIDEO_FRONT, up=VIDEO_UP):
    """Headless capture via the legacy Visualizer (create_window(visible=False))
    -- no Filament/Material texture-binding dance needed here (unlike
    mesh_align.py's OffscreenRenderer route) because the legacy visualizer
    renders a TriangleMesh's UV texture directly, the same as the interactive
    window does. Uses VIDEO_FRONT/VIDEO_UP (a steep ~70-degree near-overhead
    view, camera above the scene looking mostly straight down with a slight
    tilt) rather than the legacy default top-down view -- a top-down shot
    can't show whether "up" content
    actually renders above "down" content, which is exactly what this tool
    exists to verify."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=image_size[0], height=image_size[1])
    for geom in geometries:
        vis.add_geometry(geom)
    center = _combined_center(geometries)
    ctr = vis.get_view_control()
    _apply_viewpoint(ctr, center, viewpoint=viewpoint, current_R_viz=R_viz, front=front, up=up)
    # 2026-08-21 (user report: "point cloud rendering is very sparse ... white
    # pixels occlude the actual scene"): the object mesh (a single-sided Polycam
    # scan -- it was only ever scanned from above, so its triangle winding only
    # has a front face on the "outward" side) renders almost entirely culled once
    # placed by the real registration rotation, because that rotation (verified
    # det=+1, a proper rotation, not a mirror) happens to leave VIDEO_FRONT looking
    # at the BACK of most faces. Confirmed directly: re-rendering the same
    # transformed mesh alone with mesh_show_back_face=True turned the "sparse
    # scattered dots" into the full solid tabletop+octopus. Default
    # mesh_show_back_face=False assumes every mesh is a closed, consistently-wound
    # solid; a single-sided scan isn't, so cull nothing here.
    vis.get_render_option().mesh_show_back_face = True
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(path, do_render=True)
    vis.destroy_window()


def export_video(world_transforms, rows, tactile_offset, output_path, fps,
                  cam_axis_length=0.05, rig_axis_length=0.03, force_scale=1.0,
                  rig_mesh=None, cap_mesh=None, object_mesh_geometry=None, trail_points=None,
                  R_viz=None, image_size=(1024, 768), viewpoint=None,
                  pose_field='rig_pose', tactile_field=None,
                  front=VIDEO_FRONT, up=VIDEO_UP):
    """Render every row through this Open3D scene once, in order, to output_path as
    a video -- the Open3D analogue of scene_visualizer_3d.export_video, for the
    2026-08-21 user request for real Open3D-quality frames (textured mesh, lit
    spheres) instead of matplotlib's flatter Poly3DCollection rendering. Headless,
    one persistent window reused across all rows (same legacy-Visualizer route
    _save_screenshot uses): the object mesh and whole-session tactile trail don't
    change per row, so they're added once before the loop; only the camera+rig
    triads/force-arrow lineset, tactile sphere, rig-mesh, and cap-mesh geometry
    (all of which DO change per row) are rebuilt and swapped each frame. The view
    (front/up/lookat) is fixed once from a preview of the first tracked row's full
    scene, so the camera doesn't drift or rescale frame to frame. `pose_field`/
    `tactile_field`: see scene_visualizer_3d.row_to_scene -- lets a caller render
    the smoothed trajectory instead of the raw one. Returns False (no file
    written) when rows is empty."""
    if not rows:
        return False
    preview_row = next((r for r in rows if r.get(pose_field) is not None), rows[0])
    preview_geoms = build_open3d_scene(
        world_transforms, preview_row, tactile_offset, rig_mesh=rig_mesh, cap_mesh=cap_mesh,
        object_mesh_geometry=object_mesh_geometry, trail_points=trail_points,
        cam_axis_length=cam_axis_length, rig_axis_length=rig_axis_length,
        force_scale=force_scale, R_viz=R_viz, pose_field=pose_field, tactile_field=tactile_field)
    center = _combined_center(preview_geoms)

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=image_size[0], height=image_size[1])
    static_geoms = []
    if object_mesh_geometry is not None:
        static_geoms.append(object_mesh_geometry)
    if trail_points is not None and len(trail_points):
        static_geoms.append(make_tactile_trail_geometry(trail_points))
    for g in static_geoms:
        vis.add_geometry(g)
    ctr = vis.get_view_control()
    # Same single-sided-scan back-face-culling fix as _save_screenshot -- see its
    # comment. Without this every frame of the video shows the same sparse,
    # mostly-culled object mesh.
    vis.get_render_option().mesh_show_back_face = True

    dynamic_geoms = []
    writer = None
    try:
        for row in rows:
            for g in dynamic_geoms:
                vis.remove_geometry(g, reset_bounding_box=False)
            points, lines, colors, tactile_point_viz = build_scene_linesets(
                world_transforms, row, tactile_offset, cam_axis_length=cam_axis_length,
                rig_axis_length=rig_axis_length, force_scale=force_scale, R_viz=R_viz,
                pose_field=pose_field, tactile_field=tactile_field)
            dynamic_geoms = [make_lineset(points, lines, colors)]
            if tactile_point_viz is not None:
                dynamic_geoms.append(make_tactile_point_geometry(tactile_point_viz))
            if rig_mesh is not None:
                rig_mesh_verts, rig_mesh_tris = rig_mesh
                polys = rig_mesh_polys_for_row(row, rig_mesh_verts, rig_mesh_tris,
                                                pose_field=pose_field)
                if polys is not None:
                    dynamic_geoms.append(
                        make_rig_mesh_geometry(viz_frame_points(polys, R_viz=R_viz)))
            if cap_mesh is not None:
                cap_mesh_verts, cap_mesh_tris = cap_mesh
                polys = rig_mesh_polys_for_row(row, cap_mesh_verts, cap_mesh_tris,
                                                pose_field=pose_field)
                if polys is not None:
                    dynamic_geoms.append(
                        make_rig_mesh_geometry(viz_frame_points(polys, R_viz=R_viz),
                                                color=CAP_MESH_COLOR))
            for g in dynamic_geoms:
                vis.add_geometry(g, reset_bounding_box=False)

            _apply_viewpoint(ctr, center, viewpoint=viewpoint, current_R_viz=R_viz,
                              front=front, up=up)
            vis.poll_events()
            vis.update_renderer()
            frame = np.asarray(vis.capture_screen_float_buffer(do_render=True))
            frame_bgr = cv2.cvtColor((frame * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            if writer is None:
                height, width = frame_bgr.shape[:2]
                writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                          fps, (width, height))
            writer.write(frame_bgr)
    finally:
        if writer is not None:
            writer.release()
        vis.destroy_window()
    return True


def main():
    args = parse_args()
    world_serial = args.world_serial or args.serials[0]
    pose_field = 'rig_pose' if args.pose_source == 'raw' else 'rig_pose_smoothed'
    tactile_field = 'tactile_pose' if args.pose_source == 'raw' else 'tactile_pose_smoothed'

    rows = load_manifest(args.session)
    if not rows:
        raise ValueError(f"empty manifest: {args.session}")
    row_index = args.row
    if row_index is None:
        row_index = next((i for i, r in enumerate(rows) if r.get(pose_field) is not None), 0)
    row = rows[row_index]
    print(f"Loaded {len(rows)} rows from {args.session}, rendering row {row_index} "
          f"(t={row['t']:.2f}, {pose_field}="
          f"{'present' if row.get(pose_field) is not None else 'MISSING'}, "
          f"pose_source={args.pose_source})")

    edges = rf.load_fitted_extrinsics(args.extrinsics)
    world_transforms = rf.build_world_transforms(edges, world_serial, args.serials)
    tactile_offset = rg.tactile_point_in_rig_frame(args.tactile_offset_m)

    rig_mesh = None
    if args.rig_mesh:
        rig_mesh = load_rig_mesh_in_rig_frame(args.rig_mesh, args.rig_mesh_max_tris,
                                               azimuth_deg=args.rig_mesh_azimuth_deg)

    cap_mesh = None
    if args.cap_mesh:
        cap_mesh = load_cap_mesh_in_rig_frame(args.cap_mesh, args.cap_mesh_max_tris,
                                               tactile_offset_m=args.tactile_offset_m)

    if args.object_pose and args.mesh_alignment:
        raise ValueError("--object-pose and --mesh-alignment are mutually exclusive")

    object_mesh_geometry = None
    R_viz = None
    if args.mesh_alignment:
        s_obj, R_obj, t_obj, alignment_mesh_path = load_mesh_alignment_json(args.mesh_alignment)
        object_mesh_path = args.object_mesh or alignment_mesh_path
        if not object_mesh_path:
            raise ValueError('--mesh-alignment has no "mesh_path" and --object-mesh was not given')
        # Derive "world up" from this real registration rather than R_VIZ_UP's
        # camera-mount guess (2026-08-21 user feedback: with only the guess, the
        # registered mesh rendered tilted/upside-down even though camera/rig/force
        # looked fine) -- see scene_visualizer_3d.viz_up_rotation_from_mesh_alignment.
        R_viz = viz_up_rotation_from_mesh_alignment(R_obj)
        object_mesh_geometry = load_textured_object_mesh(object_mesh_path, s_obj, R_obj, t_obj,
                                                           R_viz=R_viz)
        print(f"Loaded textured object mesh {object_mesh_path} -- registered pose "
              f"from {args.mesh_alignment} (s={s_obj:.4f}), render \"up\" derived from "
              "this registration")
    elif args.object_mesh:
        if not args.object_pose:
            raise ValueError('--object-mesh requires --object-pose or --mesh-alignment')
        R_obj, t_obj = load_object_pose_json(args.object_pose)
        object_mesh_geometry = load_textured_object_mesh(args.object_mesh, 1.0, R_obj, t_obj)
        print(f"Loaded textured object mesh {args.object_mesh} -- placement NOT calibrated "
              f"(hand-set pose from {args.object_pose})")

    trail_points = None if args.no_trail else tactile_trail_points(
        rows, tactile_offset, R_viz=R_viz, pose_field=pose_field, tactile_field=tactile_field)

    geometries = build_open3d_scene(
        world_transforms, row, tactile_offset, rig_mesh=rig_mesh, cap_mesh=cap_mesh,
        object_mesh_geometry=object_mesh_geometry, trail_points=trail_points,
        cam_axis_length=args.cam_axis_length, rig_axis_length=args.rig_axis_length,
        force_scale=args.force_scale, R_viz=R_viz, pose_field=pose_field,
        tactile_field=tactile_field)

    if args.pick_viewpoint:
        if not args.viewpoint:
            raise ValueError('--pick-viewpoint requires --viewpoint <path> to save to')
        pick_viewpoint(geometries, args.viewpoint,
                        window_name=f"{args.session} row {row_index} -- pick viewpoint",
                        R_viz=R_viz)
        return

    viewpoint = load_viewpoint(args.viewpoint) if args.viewpoint else None
    front = tuple(args.front) if args.front is not None else VIDEO_FRONT
    up = tuple(args.up) if args.up is not None else VIDEO_UP

    if args.save_screenshot:
        _save_screenshot(geometries, args.save_screenshot, viewpoint=viewpoint, R_viz=R_viz,
                          front=front, up=up)
        print(f"--save-screenshot: wrote {args.save_screenshot}")

    if args.save_video:
        from playback_session import infer_fps
        fps = args.video_fps if args.video_fps is not None else infer_fps(rows)
        wrote = export_video(world_transforms, rows, tactile_offset, args.save_video, fps,
                              cam_axis_length=args.cam_axis_length,
                              rig_axis_length=args.rig_axis_length, force_scale=args.force_scale,
                              rig_mesh=rig_mesh, cap_mesh=cap_mesh,
                              object_mesh_geometry=object_mesh_geometry,
                              trail_points=trail_points, R_viz=R_viz, viewpoint=viewpoint,
                              pose_field=pose_field, tactile_field=tactile_field,
                              front=front, up=up)
        print(f"--save-video: wrote {len(rows)} frames to {args.save_video} ({fps:.1f} fps)"
              if wrote else "--save-video: no rows to export.")

    if not args.no_show:
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name=f"{args.session} row {row_index}")
        for geom in geometries:
            vis.add_geometry(geom)
        vis.get_render_option().mesh_show_back_face = True
        _apply_viewpoint(vis.get_view_control(), _combined_center(geometries), viewpoint=viewpoint,
                          current_R_viz=R_viz)
        vis.run()
        vis.destroy_window()


if __name__ == '__main__':
    main()
