"""Interactive Open3D-scene -> self-contained three.js HTML exporter (2026-08-25
user request): scene_visualizer_open3d.py's --save-video is a fixed camera
angle, so a viewer can't tell from one render whether the tactile sensor's
force-sensor-cap CAD is actually touching the object mesh -- the top-down
default (VIDEO_FRONT) foreshortens exactly the depth axis that would answer
that question, and even the new --front/--up override (see
scene_visualizer_open3d.py) is still only one fixed angle per render. This
module exports the SAME session (real textured PolyCam scan, camera triads,
rig/cap CAD, tactile point + force arrow) to one standalone .html file with a
three.js TrackballControls camera (mouse-drag/scroll for unrestricted
360-degree rotate/zoom in real time -- TrackballControls rather than
OrbitControls specifically because OrbitControls pins camera.up and clamps its
polar angle to [0, PI], which feels "stuck" at the poles even though it
technically covers the whole sphere; 2026-08-25 user report) and a play/scrub
timeline stepping through every manifest row.

World-frame convention: everything is computed in the same viz frame (Z-up)
scene_visualizer_3d.py/scene_visualizer_open3d.py already use (viz_frame_pose/
viz_frame_points, R_viz from viz_up_rotation_from_mesh_alignment when a real
mesh_alignment.json is given). This module adds exactly one more fixed
rotation, C_YUP, applied at the very last step to remap that Z-up viz frame
onto three.js's Y-up convention -- no new world-frame math, mirroring
scene_visualizer_3d.py's own "R_VIZ_UP is a render-only last-mile rotation"
precedent.

Per-row rigid transforms (the rig/cap CAD) are exported as the CAD's own
LOCAL "rig frame" geometry (see scene_visualizer_3d.load_rig_mesh_in_rig_frame/
load_cap_mesh_in_rig_frame) plus a per-row (position, quaternion) -- i.e. the
exact same composition scene_visualizer_open3d.rig_mesh_polys_for_row does in
Python (place local verts by the row's world (R, t), then viz_frame_points),
just deferred to a three.js Object3D transform instead of recomputing world
vertices every frame in Python. object_transform_for_row is the pure function
that derives that (position, quaternion) pair; it is unit tested against
viz_frame_pose directly in test_scene_export_threejs.py so this equivalence
isn't just asserted here, it's checked.

The pure numeric helpers below (to_threejs, mat3_to_quaternion,
object_transform_for_row, build_timeline_row/build_timeline) have no Open3D/
HTML dependency and are unit tested. The HTML/Open3D asset-assembly layer
(export_html and its helpers below the "---- rendering layer ----" marker) is
not unit tested, following the same untested-rendering-layer split as
scene_visualizer_3d.py's matplotlib calls and scene_visualizer_open3d.py's
make_*/build_open3d_scene functions.
"""
import argparse
import base64
import json
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_fusion as rf
import rig_geometry as rg

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scene_mesh'))
import mesh_scene as msc

from playback_session import load_manifest, world_rig_pose, tactile_pose_for_row, infer_fps
from scene_visualizer_3d import (
    DEFAULT_SERIALS, DEFAULT_EXTRINSICS, DEFAULT_RIG_MESH, DEFAULT_CAP_MESH,
    load_rig_mesh_in_rig_frame, load_cap_mesh_in_rig_frame, load_mesh_alignment_json,
    place_object_mesh_similarity, viz_frame_pose, viz_frame_points,
    viz_up_rotation_from_mesh_alignment, resultant_force_local,
)

# Fixed axis remap: viz frame is Z-up (scene_visualizer_3d.R_VIZ_UP / the
# measured mesh-alignment "up"); three.js's OrbitControls/scene convention is
# Y-up. Maps world +Z -> threejs +Y, leaves +X alone, world +Y -> threejs -Z.
# Proper rotation (det=+1, orthonormal) -- verified in
# test_to_threejs_is_orthonormal_proper_rotation.
C_YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def to_threejs(points):
    """World/viz-frame (..., 3) points or direction vectors -> three.js (Y-up)
    frame. Valid for vectors too (C_YUP is a pure rotation), same as
    scene_visualizer_3d.viz_frame_points's own vector/point duality."""
    points = np.asarray(points, dtype=float)
    return points @ C_YUP.T


def mat3_to_quaternion(R):
    """Proper (det=+1) 3x3 rotation matrix -> quaternion (x, y, z, w), same
    convention three.js's Quaternion.setFromRotationMatrix / Matrix4.compose
    use (so the JS side can build the Object3D transform with no extra
    conversion). Standard Shepperd/Mike-Day branch-on-largest-diagonal-term
    algorithm -- the naive sqrt(1+trace) formula is numerically unstable (and
    outright breaks, sqrt of a negative number) whenever trace(R) <= 0, e.g.
    the R_flip=diag(1,-1,-1) 180-degree rotation this module's cap-mesh
    placement composes through cap_mesh_verts_to_rig_frame."""
    R = np.asarray(R, dtype=float)
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    trace = m00 + m11 + m22
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m21 - m12) * s
        y = (m02 - m20) * s
        z = (m10 - m01) * s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * np.sqrt(1.0 + m00 - m11 - m22)
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * np.sqrt(1.0 + m11 - m00 - m22)
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m22 - m00 - m11)
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def object_transform_for_row(R_row, t_row, R_viz=None):
    """A row's world-frame rigid pose (R_row, t_row) -> three.js (position (3,),
    quaternion (4,) xyzw) for an Object3D holding CAD geometry already
    expressed in the rig-local frame (see load_rig_mesh_in_rig_frame/
    load_cap_mesh_in_rig_frame). Composes viz_frame_pose (same viz-frame
    convention as every other renderer in this repo) then conjugates by
    C_YUP, so `to_threejs(local_point) `transformed by (position, quaternion)`
    in three.js lands exactly where viz_frame_points(R_row @ local_point +
    t_row, R_viz) would in the existing matplotlib/Open3D renderers -- checked
    directly in test_object_transform_for_row_quaternion_rotates_consistently
    _with_viz_frame_pose."""
    R_viz_row, t_viz_row = viz_frame_pose(R_row, t_row, R_viz=R_viz)
    position = to_threejs(t_viz_row)
    R_threejs_row = C_YUP @ R_viz_row @ C_YUP.T
    quaternion = mat3_to_quaternion(R_threejs_row)
    return position, quaternion


def build_timeline_row(row, tactile_offset, force_scale=1.0, R_viz=None,
                        pose_field='rig_pose', tactile_field=None):
    """One manifest row -> a plain-dict timeline entry ready for JSON: {'t',
    'valid', 'rig_position', 'rig_quaternion', 'tactile_point', 'force_vector'}.
    A null rig_pose that tick (no fused estimate) produces valid=False with
    every other field None -- same gap-hides-everything convention as
    scene_visualizer_3d.row_to_scene. All positions/vectors are already in
    three.js (Y-up) coordinates."""
    rig_pose = world_rig_pose(row, pose_field=pose_field)
    entry = {'t': row['t'], 'valid': False, 'rig_position': None, 'rig_quaternion': None,
              'tactile_point': None, 'force_vector': None}
    if rig_pose is None:
        return entry
    R_row, t_row = rig_pose
    position, quaternion = object_transform_for_row(R_row, t_row, R_viz=R_viz)
    entry['valid'] = True
    entry['rig_position'] = position.tolist()
    entry['rig_quaternion'] = quaternion.tolist()

    tactile_pose = tactile_pose_for_row(row, tactile_offset, tactile_field=tactile_field,
                                         pose_field=pose_field)
    if tactile_pose is not None:
        R_world_tactile, t_world_tactile = tactile_pose
        entry['tactile_point'] = to_threejs(viz_frame_points(t_world_tactile, R_viz=R_viz)).tolist()
        if row.get('forces') is not None:
            resultant_local = resultant_force_local(row['forces'])
            force_vector_world = -force_scale * (R_world_tactile @ resultant_local)
            entry['force_vector'] = to_threejs(
                viz_frame_points(force_vector_world, R_viz=R_viz)).tolist()
    return entry


def build_timeline(rows, tactile_offset, force_scale=1.0, R_viz=None,
                    pose_field='rig_pose', tactile_field=None, dataset=None):
    """Keep all frames/nulls. Optional dataset supplies the exported calibrated force.

    Dataset geometry and frame alignment must match the selected manifest poses;
    otherwise a plausible-looking HTML could combine different processing runs.
    Omitting dataset retains the historical uncalibrated preview behavior.
    """
    if dataset is not None and len(dataset['frames']) != len(rows):
        raise ValueError('dataset/manifest frame count mismatch')
    timeline = [build_timeline_row(row, tactile_offset, force_scale=force_scale,
                  R_viz=R_viz, pose_field=pose_field, tactile_field=tactile_field)
                for row in rows]
    if dataset is None:
        return timeline
    for i, (entry, row, frame) in enumerate(zip(timeline, rows, dataset['frames'])):
        if frame['t'] != row['t']:
            raise ValueError(f'frame {i}: dataset timestamp alignment mismatch')
        if frame.get('index') is not None and frame['index'] != row.get('index', i):
            raise ValueError(f'frame {i}: dataset index alignment mismatch')
        rig = world_rig_pose(row, pose_field)
        tactile = tactile_pose_for_row(row, tactile_offset, tactile_field, pose_field)
        for key, selected in (('T_world_rig', rig), ('T_world_tactile', tactile)):
            exported = frame[key]
            if (exported is None) != (selected is None):
                raise ValueError(f'frame {i}: dataset pose geometry mismatch ({key})')
            if selected is not None and not all(
                    np.allclose(exported[k], value, atol=1e-12, rtol=0)
                    for k, value in zip(('R', 't'), selected)):
                raise ValueError(f'frame {i}: dataset pose geometry mismatch ({key})')
        force = frame['force_on_object_world_calibrated']
        if tactile is None and force is not None:
            raise ValueError(f'frame {i}: world force without matching tactile pose')
        entry['force_vector'] = (None if force is None else
            to_threejs(viz_frame_points(force_scale * np.asarray(force), R_viz=R_viz)).tolist())
        entry['contact_flag'] = bool(frame['contact_flag'])
    return timeline



def track_positions_threejs(xyz, valid, R_viz=None):
    """`(T, P, 3)` float array of the sparse-tracking pipeline's triangulated
    world-frame trajectories in the three.js (Y-up) frame, NaN wherever the
    sample is not usable. Frame-major (not point-major) because the player
    uploads one frame's worth of positions per tick.

    A sample is dropped both when `valid` says so (Step 7's
    `triangulation_valid`) *and* when the coordinate is already NaN --
    Step 9's `tracks_selected_100.h5` carries `xyz_triangulated` as all-NaN
    for the 36 of 100 selected points that only ever had one camera, so the
    two conditions are not redundant."""
    xyz = np.asarray(xyz, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(xyz).all(axis=2)
    out = to_threejs(viz_frame_points(xyz.reshape(-1, 3), R_viz=R_viz)).reshape(xyz.shape)
    out = np.where(valid[:, :, None], out, np.nan)
    return np.transpose(out, (1, 0, 2))


def track_trail_segments(xyz, valid, colors_by_index, R_viz=None):
    """`{'positions', 'colors'}` flat lists for one `THREE.LineSegments`
    holding every point's whole-session trajectory, each in its own color.

    Only *consecutive* valid samples are paired. Bridging a gap would draw
    motion that was never measured -- the same rule
    `render_overlays.trail_polylines` applies to the 2D overlays, and the
    reason both split rather than concatenate."""
    xyz = np.asarray(xyz, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(xyz).all(axis=2)
    positions, colors = [], []
    for p in range(xyz.shape[0]):
        color = list(colors_by_index[p])
        pts = to_threejs(viz_frame_points(xyz[p], R_viz=R_viz))
        for t in range(xyz.shape[1] - 1):
            if valid[p, t] and valid[p, t + 1]:
                positions.extend([*pts[t], *pts[t + 1]])
                colors.extend([*color, *color])
    return {'positions': [float(v) for v in positions],
            'colors': [float(v) for v in colors]}


# ---------------------------------------------------------------------------
# ---- rendering / asset-assembly layer (Open3D + HTML, not unit tested) ----
# ---------------------------------------------------------------------------

THREE_JS_VERSION = '0.128.0'
VENDOR_DIR = os.path.join(os.path.dirname(__file__), 'vendor')
THREE_JS_PATH = os.path.join(VENDOR_DIR, f'three-{THREE_JS_VERSION}.min.js')
TRACKBALL_CONTROLS_PATH = os.path.join(VENDOR_DIR, f'TrackballControls-{THREE_JS_VERSION}.js')


def _read_text(path):
    with open(path, 'r') as f:
        return f.read()


def _mesh_to_threejs_arrays(verts, tris, color=None):
    """Flat (non-indexed) three.js BufferGeometry arrays for a solid-color CAD
    mesh: position (3*M, 3) with each triangle's 3 corners duplicated (matches
    scene_visualizer_open3d.make_rig_mesh_geometry's own "independent
    triangles, no shared-vertex welding" choice) -- returned as plain lists
    (small meshes, no need for base64 packing)."""
    verts = np.asarray(verts, dtype=float)
    tris = np.asarray(tris, dtype=int)
    positions = to_threejs(verts[tris.reshape(-1)])
    return {'positions': positions.flatten().tolist(), 'color': list(color) if color else None}


def _b64_float32(arr):
    return base64.b64encode(np.asarray(arr, dtype=np.float32).tobytes()).decode('ascii')


def _load_object_mesh_threejs(path, s, R, t, R_viz=None):
    """Real UV-textured PolyCam scan -> three.js data: base64 Float32
    position/uv buffers (one entry per triangle corner, matching Open3D's own
    per-triangle-corner triangle_uvs layout -- no re-indexing needed) plus the
    base64-embedded texture image bytes. No decimation: this is a one-time,
    offline-viewed local HTML file, not a network asset, so full scan fidelity
    is kept."""
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(path, enable_post_processing=True)
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    verts_placed = place_object_mesh_similarity(verts, s, R, t)
    verts_viz = viz_frame_points(verts_placed, R_viz=R_viz)
    positions = to_threejs(verts_viz[tris.reshape(-1)])
    triangle_uvs = np.asarray(mesh.triangle_uvs)
    if triangle_uvs.shape[0] != positions.shape[0]:
        raise ValueError(f"{path}: triangle_uvs count {triangle_uvs.shape[0]} != "
                          f"3*num_triangles {positions.shape[0]} -- unexpected mesh format")

    texture_b64 = None
    texture_ext = None
    if mesh.textures:
        tex_dir = os.path.dirname(os.path.abspath(path))
        # Open3D's OBJ loader doesn't expose the original texture file path,
        # so recover it the same way any OBJ/MTL viewer would: read the
        # sibling .mtl for its map_Kd entry.
        mtl_candidates = [f for f in os.listdir(tex_dir) if f.lower().endswith('.mtl')]
        texture_path = None
        for mtl_name in mtl_candidates:
            with open(os.path.join(tex_dir, mtl_name)) as f:
                for line in f:
                    if line.strip().lower().startswith('map_kd'):
                        texture_path = os.path.join(tex_dir, line.split(None, 1)[1].strip())
                        break
            if texture_path:
                break
        if texture_path and os.path.exists(texture_path):
            with open(texture_path, 'rb') as f:
                texture_b64 = base64.b64encode(f.read()).decode('ascii')
            texture_ext = os.path.splitext(texture_path)[1].lstrip('.').lower()

    return {
        'positions_b64': _b64_float32(positions),
        'uvs_b64': _b64_float32(triangle_uvs),
        'count': int(positions.shape[0]),
        'texture_b64': texture_b64,
        'texture_ext': texture_ext or 'jpg',
    }


def _load_track_layer_threejs(tracks_path, n_frames, R_viz=None):
    """Scene data for the sparse-tracking trajectory layer (Step 10) from a
    `tracking/tracks_*.h5`: per-frame point positions (packed frame-major as
    base64 float32, NaN = nothing to draw this frame) plus one static
    LineSegments set holding every trajectory.

    Point colors come from `render_overlays.point_id_rgb`, i.e. the *same*
    per-`point_id` hue the 2D overlay videos draw -- so a point picked out in
    one view is findable in the other. That module is imported here rather
    than at module scope on purpose: this exporter runs happily with no
    tracks at all, and only the `--tracks` path needs h5py/cv2."""
    import h5py
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'sparse_tracking'))
    from render_overlays import point_id_rgb

    with h5py.File(tracks_path, 'r') as f:
        point_id = f['point_id'][:]
        xyz = f['xyz_triangulated'][:]
        valid = f['triangulation_valid'][:]
    if xyz.shape[1] != n_frames:
        raise ValueError(f"{tracks_path} has {xyz.shape[1]} frames but the session manifest "
                         f"has {n_frames} rows -- the player indexes both by the same frame "
                         f"number, so a mismatch would silently show the wrong frame's points")

    n_points = len(point_id)
    colors_by_index = {i: point_id_rgb(int(pid), n_points) for i, pid in enumerate(point_id)}
    positions = track_positions_threejs(xyz, valid, R_viz=R_viz)          # (T,P,3)
    trails = track_trail_segments(xyz, valid, colors_by_index, R_viz=R_viz)
    ever_tracked = int(np.isfinite(positions[:, :, 0]).any(axis=0).sum())
    print(f"Loaded {n_points} tracked points from {tracks_path} "
          f"({ever_tracked} with at least one triangulated frame, "
          f"{len(trails['positions']) // 6} trajectory segments)")
    return {
        'n_points': n_points,
        'n_ever_tracked': ever_tracked,
        'positions_b64': _b64_float32(positions),
        'colors': [float(c) for i in range(n_points) for c in colors_by_index[i]],
        'trails': trails,
    }


def _camera_triads_threejs(world_transforms, R_viz=None, axis_length=0.05):
    """Static per-camera RGB axis triads (same convention as
    scene_visualizer_open3d.triad_lines), flattened to one three.js
    LineSegments-ready {positions, colors} pair, plus serial labels+positions
    for on-screen text sprites."""
    axis_colors = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    positions, colors, labels = [], [], []
    for serial, (R, t) in world_transforms.items():
        R_viz_cam, t_viz_cam = viz_frame_pose(R, t, R_viz=R_viz)
        origin = to_threejs(t_viz_cam)
        for i in range(3):
            tip = to_threejs(t_viz_cam + R_viz_cam[:, i] * axis_length)
            positions.extend([*origin, *tip])
            colors.extend([*axis_colors[i], *axis_colors[i]])
        labels.append({'text': serial[-4:], 'position': origin.tolist()})
    return {'positions': positions, 'colors': colors, 'labels': labels}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; overflow: hidden; background: #1b1b1f; font-family: sans-serif; }
  #canvas-holder { position: absolute; inset: 0; }
  /* #hud and #controls are overlay boxes positioned on top of the canvas
     (absolute, later in DOM order). TrackballControls only starts a drag from
     a 'mousedown' that lands on the canvas element itself -- a drag begun
     while the cursor is over these boxes (the #controls bar in particular
     spans nearly the full viewport width along the bottom edge) never
     reaches the canvas at all, which reads as "rotation is blocked" whenever
     the user drags through the corner/bottom strip (2026-08-25 user report).
     pointer-events: none on the boxes lets such drags fall through to the
     canvas; auto on the interactive children keeps the play button, slider,
     and checkboxes clickable. */
  #hud { position: absolute; top: 8px; left: 8px; color: #eee; background: rgba(0,0,0,0.5);
         padding: 8px 12px; border-radius: 6px; font-size: 13px; max-width: 360px;
         pointer-events: none; }
  #controls { position: absolute; bottom: 8px; left: 8px; right: 8px; color: #eee;
              background: rgba(0,0,0,0.5); padding: 8px 12px; border-radius: 6px;
              display: flex; align-items: center; gap: 10px; font-size: 13px;
              pointer-events: none; }
  #controls > * { pointer-events: auto; }
  #timeline { flex: 1; }
  button { cursor: pointer; }
  label.toggle { display: flex; align-items: center; gap: 4px; }
</style>
</head>
<body>
<div id="canvas-holder"></div>
<div id="hud">
  <div><b>__TITLE__</b></div>
  <div>Drag = free rotate (any axis), scroll = zoom, right-drag = pan.</div>
  <div id="session-info"></div>
  <div id="frame-info">frame 0 / 0</div>
</div>
<div id="controls">
  <button id="play-btn">Play</button>
  <input id="timeline" type="range" min="0" max="1" step="1" value="0">
  <label class="toggle"><input type="checkbox" id="trail-toggle" checked> trail</label>
  <label class="toggle"><input type="checkbox" id="tracks-toggle" checked> tracked points</label>
  <label class="toggle"><input type="checkbox" id="track-trails-toggle"> track paths</label>
  <label class="toggle">speed <input id="speed" type="range" min="1" max="8" step="1" value="2"></label>
</div>
<script>__THREE_JS__</script>
<script>__TRACKBALL_CONTROLS_JS__</script>
<script>
const SCENE_DATA = __SCENE_DATA_JSON__;

function b64ToFloat32(b64) {
  const raw = atob(b64);
  const buf = new ArrayBuffer(raw.length);
  const view = new Uint8Array(buf);
  for (let i = 0; i < raw.length; i++) view[i] = raw.charCodeAt(i);
  return new Float32Array(buf);
}

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1b1b1f);

const holder = document.getElementById('canvas-holder');
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.01, 100);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
holder.appendChild(renderer.domElement);

const bbox = new THREE.Box3(
  new THREE.Vector3(...SCENE_DATA.bounds.min),
  new THREE.Vector3(...SCENE_DATA.bounds.max)
);
const center = bbox.getCenter(new THREE.Vector3());
const radius = bbox.getSize(new THREE.Vector3()).length() / 2 || 1.0;

// Steep (~70deg elevation) initial view, not a shallow/grazing one -- a
// grazing angle over a wide, sparsely-reconstructed tabletop scan makes the
// far table edge project HIGHER on screen than a correctly on-top object
// placed nearer the camera, reading as "upside-down"/"floating under the
// table" even when the underlying data is right (root-caused for this same
// dataset in scene_visualizer_open3d.py's VIDEO_FRONT comment, 2026-08-21).
// Ratio matches that file's validated VIDEO_FRONT=(0.15,-0.3,0.94) (viz-frame,
// Z-up), converted to three.js's Y-up axes via this module's own C_YUP
// ((x,y,z) -> (x,z,-y)): (0.15, 0.94, 0.3), scaled by 1.5x for a comfortable
// viewing distance. Mouse-drag rotates freely from here regardless.
camera.position.set(center.x + radius * 0.225, center.y + radius * 1.41, center.z + radius * 0.45);
// TrackballControls, not OrbitControls: OrbitControls pins camera.up and clamps
// its polar angle to [0, PI], which mathematically covers the whole sphere but
// feels "stuck" at the poles -- a vertical drag that reaches straight-down/up
// can't continue tumbling over the top, and a horizontal drag right at the pole
// is a gimbal singularity (near-zero effect). TrackballControls has no such pole
// (arbitrary-axis quaternion rotation, camera.up itself rotates with the drag),
// giving genuinely unrestricted 360-degree rotation from any starting angle
// (2026-08-25 user report: "not fully free 360 degree rotation").
const controls = new THREE.TrackballControls(camera, renderer.domElement);
controls.target.copy(center);
controls.rotateSpeed = 3.0;
controls.zoomSpeed = 1.2;
controls.panSpeed = 0.5;
controls.update();

scene.add(new THREE.AmbientLight(0xffffff, 1.0));
// No global THREE.AxesHelper here: world-frame origin == world_serial camera's own
// position by construction (rig_fusion.build_world_transforms), so a generic RGB
// axes gizmo at (0,0,0) exactly overlaps that camera's own per-camera triad below,
// reading as a confusing "double gizmo" on that one camera (2026-08-25 user report)
// rather than adding any information the labeled camera triads don't already give.

// Object mesh (real UV-textured scan), static.
if (SCENE_DATA.object_mesh) {
  const om = SCENE_DATA.object_mesh;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(b64ToFloat32(om.positions_b64), 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(b64ToFloat32(om.uvs_b64), 2));
  let material;
  if (om.texture_b64) {
    const tex = new THREE.TextureLoader().load('data:image/' + om.texture_ext + ';base64,' + om.texture_b64);
    tex.flipY = true;
    material = new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide });
  } else {
    material = new THREE.MeshBasicMaterial({ color: 0xd2b48c, side: THREE.DoubleSide });
  }
  scene.add(new THREE.Mesh(geom, material));
}

// Camera triads (static).
{
  const ct = SCENE_DATA.camera_triads;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(ct.positions, 3));
  geom.setAttribute('color', new THREE.Float32BufferAttribute(ct.colors, 3));
  scene.add(new THREE.LineSegments(geom, new THREE.LineBasicMaterial({ vertexColors: true })));
}

function makeCadObject(meshData) {
  if (!meshData) return null;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(meshData.positions, 3));
  const color = meshData.color ? new THREE.Color(...meshData.color) : 0x888888;
  // Unlit (MeshBasicMaterial), same choice as the object mesh's own material --
  // these CAD meshes are small and dark-colored by design (to read as "hardware,
  // not scene") so lighting-direction-dependent shading risked them rendering
  // near-invisible against the dark page background.
  const material = new THREE.MeshBasicMaterial({ color: color, side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(geom, material);
  scene.add(mesh);
  return mesh;
}
const rigMeshObj = makeCadObject(SCENE_DATA.rig_mesh);
const capMeshObj = makeCadObject(SCENE_DATA.cap_mesh);

// Tactile point + force arrow (dynamic, updated per frame).
const tactileGeom = new THREE.SphereGeometry(SCENE_DATA.tactile_radius, 16, 16);
const tactileMat = new THREE.MeshBasicMaterial({ color: 0xff00ff });
const tactileSphere = new THREE.Mesh(tactileGeom, tactileMat);
tactileSphere.visible = false;
scene.add(tactileSphere);

const arrowHelper = new THREE.ArrowHelper(
  new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 0), 1, 0xffa500, undefined, undefined
);
arrowHelper.visible = false;
scene.add(arrowHelper);

// Whole-session tactile trail (static point cloud, all valid frames).
const trailPts = SCENE_DATA.timeline.filter(f => f.tactile_point).map(f => f.tactile_point);
const trailGeom = new THREE.BufferGeometry();
trailGeom.setAttribute('position', new THREE.Float32BufferAttribute(trailPts.flat(), 3));
const trailPoints = new THREE.Points(trailGeom, new THREE.PointsMaterial({ color: 0xb87ab8, size: radius * 0.01 }));
scene.add(trailPoints);
document.getElementById('trail-toggle').addEventListener('change', (e) => {
  trailPoints.visible = e.target.checked;
});

// Sparse-tracking layer (Step 10): per-frame triangulated point markers plus
// the whole-session trajectories. Positions arrive frame-major and NaN-filled
// (a point with no triangulation this frame). Rather than trying to hide
// individual vertices, each frame compacts the finite ones to the front of the
// buffer and setDrawRange caps how many are drawn -- NaN coordinates would
// otherwise poison the geometry's bounding sphere and blank the whole cloud.
let trackPoints = null, trackTrails = null, trackPos = null, trackColors = null;
let trackCount = 0;
if (SCENE_DATA.tracks) {
  const tr = SCENE_DATA.tracks;
  trackPos = b64ToFloat32(tr.positions_b64);
  trackColors = new Float32Array(tr.colors);
  trackCount = tr.n_points;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(trackCount * 3), 3));
  geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(trackCount * 3), 3));
  geom.boundingSphere = new THREE.Sphere(center, radius * 4);
  trackPoints = new THREE.Points(geom, new THREE.PointsMaterial({
    vertexColors: true, size: radius * 0.018, sizeAttenuation: true }));
  trackPoints.frustumCulled = false;
  scene.add(trackPoints);

  const tgeom = new THREE.BufferGeometry();
  tgeom.setAttribute('position', new THREE.Float32BufferAttribute(tr.trails.positions, 3));
  tgeom.setAttribute('color', new THREE.Float32BufferAttribute(tr.trails.colors, 3));
  trackTrails = new THREE.LineSegments(tgeom, new THREE.LineBasicMaterial({ vertexColors: true }));
  // Off by default (100 overlaid paths is a hairball), but openable via
  // file.html#trails=1 -- same deep-link idea as #frame=N below, and for the
  // same reason: it is the only way a headless screenshot can check this
  // layer renders at all.
  trackTrails.visible = /trails=1/.test(window.location.hash);
  document.getElementById('track-trails-toggle').checked = trackTrails.visible;
  scene.add(trackTrails);

  document.getElementById('tracks-toggle').addEventListener('change', (e) => {
    trackPoints.visible = e.target.checked;
  });
  document.getElementById('track-trails-toggle').addEventListener('change', (e) => {
    trackTrails.visible = e.target.checked;
  });
} else {
  for (const id of ['tracks-toggle', 'track-trails-toggle']) {
    const el = document.getElementById(id);
    el.disabled = true;
    el.parentElement.style.opacity = 0.4;
  }
}

function updateTracks(i) {
  if (!trackPoints) return 0;
  const pos = trackPoints.geometry.attributes.position.array;
  const col = trackPoints.geometry.attributes.color.array;
  const base = i * trackCount * 3;
  let n = 0;
  for (let p = 0; p < trackCount; p++) {
    const x = trackPos[base + p * 3], y = trackPos[base + p * 3 + 1], z = trackPos[base + p * 3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    pos[n * 3] = x; pos[n * 3 + 1] = y; pos[n * 3 + 2] = z;
    col[n * 3] = trackColors[p * 3];
    col[n * 3 + 1] = trackColors[p * 3 + 1];
    col[n * 3 + 2] = trackColors[p * 3 + 2];
    n++;
  }
  trackPoints.geometry.setDrawRange(0, n);
  trackPoints.geometry.attributes.position.needsUpdate = true;
  trackPoints.geometry.attributes.color.needsUpdate = true;
  return n;
}

const timeline = SCENE_DATA.timeline;
const slider = document.getElementById('timeline');
slider.max = timeline.length - 1;
const frameInfo = document.getElementById('frame-info');

// Whole-session summary, shown once on load -- the timeline array always
// holds every manifest row (see build_timeline in scene_export_threejs.py),
// so a session that only spans a few seconds (e.g. a short static-calibration
// capture) will legitimately loop back to frame 0 quickly during playback;
// this line makes that duration explicit instead of it reading as truncation.
const validCount = timeline.filter(f => f.valid).length;
const duration = timeline.length > 1 ? (timeline[timeline.length - 1].t - timeline[0].t) : 0;
document.getElementById('session-info').textContent =
  `${timeline.length} frames (${validCount} tracked) spanning ${duration.toFixed(1)}s -- loops after the last frame. ` +
  `${SCENE_DATA.force_convention}; arrow scale ${SCENE_DATA.force_scale_m_per_N} m/N.`;

function applyFrame(i) {
  const f = timeline[i];
  const nTracked = updateTracks(i);
  frameInfo.textContent = `frame ${i} / ${timeline.length - 1}  t=${f.t.toFixed(2)}  ` +
    (SCENE_DATA.tracks ? `${nTracked}/${SCENE_DATA.tracks.n_points} points triangulated  ` : '') +
    (f.valid ? '' : '(gap: no tracked pose this frame)');
  const visible = f.valid;
  if (rigMeshObj) {
    rigMeshObj.visible = visible;
    if (visible) {
      rigMeshObj.position.set(...f.rig_position);
      rigMeshObj.quaternion.set(...f.rig_quaternion);
    }
  }
  if (capMeshObj) {
    capMeshObj.visible = visible;
    if (visible) {
      capMeshObj.position.set(...f.rig_position);
      capMeshObj.quaternion.set(...f.rig_quaternion);
    }
  }
  tactileSphere.visible = !!f.tactile_point;
  if (f.tactile_point) tactileSphere.position.set(...f.tactile_point);
  if (f.tactile_point && f.force_vector) {
    arrowHelper.visible = true;
    const dir = new THREE.Vector3(...f.force_vector);
    const len = dir.length() || 1e-6;
    arrowHelper.position.set(...f.tactile_point);
    arrowHelper.setDirection(dir.normalize());
    arrowHelper.setLength(len, len * 0.3, len * 0.15);
  } else {
    arrowHelper.visible = false;
  }
}
slider.addEventListener('input', () => applyFrame(parseInt(slider.value, 10)));

// Deep-link support: open file.html#frame=105 to land directly on a row
// (also used by the automated headless-browser smoke check for this exporter).
const hashMatch = window.location.hash.match(/frame=(\d+)/);
const initialFrame = hashMatch ? Math.min(parseInt(hashMatch[1], 10), timeline.length - 1) : 0;
slider.value = initialFrame;
applyFrame(initialFrame);

let playing = false;
const playBtn = document.getElementById('play-btn');
playBtn.addEventListener('click', () => {
  playing = !playing;
  playBtn.textContent = playing ? 'Pause' : 'Play';
});
let lastAdvance = 0;
function maybeAdvance(nowMs) {
  if (!playing) return;
  const speed = parseInt(document.getElementById('speed').value, 10);
  const intervalMs = 200 / speed;
  if (nowMs - lastAdvance > intervalMs) {
    let next = parseInt(slider.value, 10) + 1;
    if (next >= timeline.length) next = 0;
    slider.value = next;
    applyFrame(next);
    lastAdvance = nowMs;
  }
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  controls.handleResize();
});

function animate(nowMs) {
  requestAnimationFrame(animate);
  maybeAdvance(nowMs || 0);
  controls.update();
  renderer.render(scene, camera);
}
animate(0);
</script>
</body>
</html>
"""


def export_html(session_dir, output_path, serials=DEFAULT_SERIALS, world_serial=None,
                 extrinsics=DEFAULT_EXTRINSICS, tactile_offset_m=rg.DEFAULT_TACTILE_OFFSET_M,
                 force_scale=0.05, rig_mesh_path=None, rig_mesh_max_tris=800,
                 cap_mesh_path=None, cap_mesh_max_tris=800, object_mesh_path=None,
                 mesh_alignment_path=None, pose_source='raw', title=None,
                 tracks_path=None, dataset_path=None, cap_origin_to_contact_m=.013,
                 geometry_profile=None):
    """Assemble one self-contained interactive HTML file for `session_dir`.
    Mirrors scene_visualizer_open3d.main()'s CLI-arg plumbing (same defaults,
    same --mesh-alignment/--pose-source semantics) but renders to three.js
    instead of an Open3D offscreen video."""
    world_serial = world_serial or serials[0]
    pose_field = 'rig_pose' if pose_source == 'raw' else 'rig_pose_smoothed'
    tactile_field = 'tactile_pose' if pose_source == 'raw' else 'tactile_pose_smoothed'

    rows = load_manifest(session_dir)
    if not rows:
        raise ValueError(f"empty manifest: {session_dir}")

    edges = rf.load_fitted_extrinsics(extrinsics)
    world_transforms = rf.build_world_transforms(edges, world_serial, serials)
    tactile_offset = rg.tactile_point_in_rig_frame(tactile_offset_m)

    R_viz = None
    object_mesh_data = None
    if mesh_alignment_path:
        s_obj, R_obj, t_obj, alignment_mesh_path = load_mesh_alignment_json(mesh_alignment_path)
        object_mesh_path = object_mesh_path or alignment_mesh_path
        if not object_mesh_path:
            raise ValueError('--mesh-alignment has no "mesh_path" and --object-mesh was not given')
        R_viz = viz_up_rotation_from_mesh_alignment(R_obj)
        object_mesh_data = _load_object_mesh_threejs(object_mesh_path, s_obj, R_obj, t_obj, R_viz=R_viz)
        print(f"Loaded textured object mesh {object_mesh_path} ({object_mesh_data['count']} "
              f"triangle-corners) -- registered pose from {mesh_alignment_path}")

    rig_mesh_data = None
    if rig_mesh_path:
        verts, tris = load_rig_mesh_in_rig_frame(rig_mesh_path, rig_mesh_max_tris)
        rig_mesh_data = _mesh_to_threejs_arrays(verts, tris, color=(0.5, 0.5, 0.5))

    cap_mesh_data = None
    if cap_mesh_path:
        verts, tris = load_cap_mesh_in_rig_frame(cap_mesh_path, cap_mesh_max_tris,
                                                  tactile_offset_m=tactile_offset_m,
                                                  cap_origin_to_contact_m=cap_origin_to_contact_m)
        cap_mesh_data = _mesh_to_threejs_arrays(verts, tris, color=(0.2, 0.2, 0.2))

    camera_triads = _camera_triads_threejs(world_transforms, R_viz=R_viz)
    dataset = None
    if dataset_path:
        with open(dataset_path) as stream:
            dataset = json.load(stream)
    timeline = build_timeline(rows, tactile_offset, force_scale=force_scale, R_viz=R_viz,
                               pose_field=pose_field, tactile_field=tactile_field, dataset=dataset)

    tracks_data = None
    if tracks_path:
        tracks_data = _load_track_layer_threejs(tracks_path, len(rows), R_viz=R_viz)

    all_points = [np.array(l['position']) for l in camera_triads['labels']]
    all_points += [np.array(f['tactile_point']) for f in timeline if f['tactile_point']]
    if tracks_data:
        track_pos = np.frombuffer(base64.b64decode(tracks_data['positions_b64']),
                                   dtype=np.float32).reshape(-1, 3)
        track_pos = track_pos[np.isfinite(track_pos).all(axis=1)]
        if len(track_pos):
            all_points.append(track_pos.min(axis=0))
            all_points.append(track_pos.max(axis=0))
    if object_mesh_data:
        obj_pos = np.frombuffer(base64.b64decode(object_mesh_data['positions_b64']),
                                 dtype=np.float32).reshape(-1, 3)
        all_points.append(obj_pos.min(axis=0))
        all_points.append(obj_pos.max(axis=0))
    all_points = np.array(all_points) if all_points else np.zeros((1, 3))
    bounds = {'min': all_points.min(axis=0).tolist(), 'max': all_points.max(axis=0).tolist()}

    scene_data = {
        'geometry_profile': geometry_profile,
        'force_scale_m_per_N': force_scale,
        'force_convention': ('baseline-subtracted force on object' if dataset is not None
                             else 'uncalibrated force on object (historical preview)'),
        'object_mesh': object_mesh_data,
        'camera_triads': camera_triads,
        'rig_mesh': rig_mesh_data,
        'cap_mesh': cap_mesh_data,
        'timeline': timeline,
        'tracks': tracks_data,
        'bounds': bounds,
        'tactile_radius': max(0.006, float(np.linalg.norm(all_points.max(axis=0) - all_points.min(axis=0))) * 0.006),
    }

    html = HTML_TEMPLATE
    html = html.replace('__TITLE__', os.path.basename(session_dir.rstrip('/')))
    html = html.replace('__THREE_JS__', _read_text(THREE_JS_PATH))
    html = html.replace('__TRACKBALL_CONTROLS_JS__', _read_text(TRACKBALL_CONTROLS_PATH))
    html = html.replace('__SCENE_DATA_JSON__', json.dumps(scene_data))

    with open(output_path, 'w') as f:
        f.write(html)
    print(f"Wrote interactive scene to {output_path} ({len(rows)} frames, "
           f"{os.path.getsize(output_path) / 1e6:.1f} MB)")


def parse_args():
    parser = argparse.ArgumentParser(
        description='Export an Open3D scene (cameras + rig/cap CAD + tactile force + '
                    'registered textured object mesh) to one self-contained, orbit-able, '
                    'play/scrub-able three.js HTML file.')
    parser.add_argument('session', type=str)
    parser.add_argument('--serials', nargs=3, default=list(DEFAULT_SERIALS),
                         metavar=('CAM1', 'CAM2', 'CAM3'))
    parser.add_argument('--world-serial', default=None, type=str)
    parser.add_argument('--extrinsics', default=DEFAULT_EXTRINSICS, type=str)
    parser.add_argument('--geometry-config', default=None, help='Physical rig JSON profile, including cap/contact datum.')
    parser.add_argument('--tactile-offset-m', default=None, type=float)
    parser.add_argument('--force-scale', default=0.05, type=float)
    parser.add_argument('--rig-mesh', default=None, type=str)
    parser.add_argument('--rig-mesh-max-tris', default=800, type=int)
    parser.add_argument('--cap-mesh', default=None, type=str)
    parser.add_argument('--cap-mesh-max-tris', default=800, type=int)
    parser.add_argument('--object-mesh', default=None, type=str)
    parser.add_argument('--mesh-alignment', default=None, type=str)
    parser.add_argument('--pose-source', default='raw', choices=('raw', 'smoothed'))
    parser.add_argument('--tracks', default=None, type=str,
                         help='Optional tracking/tracks_*.h5 (Step 9/10). Adds a per-frame '
                              'layer of triangulated tracked points plus their whole-session '
                              'trajectories, colored by point_id to match the 2D overlay '
                              'videos. Needs h5py, so run this under ~/.sam2_venv/bin/python.')
    parser.add_argument('--dataset', default=None, type=str,
                         help='Use calibrated force_on_object_world_calibrated from this '
                              'dataset; reject pose/timestamp mismatches.')
    parser.add_argument('--output', required=True, type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    from geometry_config import resolve_geometry
    offset, cap_offset, profile = resolve_geometry(args.geometry_config, args.tactile_offset_m,
                                                    legacy_default=rg.DEFAULT_TACTILE_OFFSET_M)
    export_html(args.session, args.output, serials=args.serials, world_serial=args.world_serial,
                extrinsics=args.extrinsics, tactile_offset_m=offset,
                force_scale=args.force_scale, rig_mesh_path=args.rig_mesh,
                rig_mesh_max_tris=args.rig_mesh_max_tris, cap_mesh_path=args.cap_mesh,
                cap_mesh_max_tris=args.cap_mesh_max_tris, object_mesh_path=args.object_mesh,
                mesh_alignment_path=args.mesh_alignment, pose_source=args.pose_source,
                tracks_path=args.tracks, dataset_path=args.dataset,
                cap_origin_to_contact_m=cap_offset, geometry_profile=profile)


if __name__ == '__main__':
    main()
