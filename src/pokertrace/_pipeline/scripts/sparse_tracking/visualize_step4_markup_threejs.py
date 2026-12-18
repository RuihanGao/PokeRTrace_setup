"""Ad-hoc QC visualization (2026-09-02 user request): a duplicate of
`plush_template_world.obj`, flat-colored to show Step 3's anchor region (red)
and Step 4's sampled candidate points (green) on top of the neutral mesh, in a
self-contained three.js HTML file with free mouse rotate/zoom -- so the user
can spin it around and screenshot whatever angle they want. Not itself a plan
step; a manual inspection aid for the Step 3/4 outputs.

Reuses the exact vendored three.js + TrackballControls files
`scripts/multimodal_sync/vendor/{three,TrackballControls}-0.128.0.js` and the
TrackballControls-over-OrbitControls rationale already established in
`scene_export_threejs.py` (OrbitControls pole-locks; this repo's prior
2026-08-25 user report). This script is intentionally much smaller than that
one -- no rig/camera/tactile timeline, just one static colored mesh plus a
point-marker overlay for the exact candidate locations.

Coloring is per-face (flat, non-indexed geometry -- each triangle's 3 corners
duplicated, same layout convention as scene_export_threejs._mesh_to_threejs_arrays):
a face is anchor-red if ALL 3 of its vertices are in anchor_region.json's
anchor_vertex_ids, candidate-green if its face_id appears in sample_points.h5,
partial-anchor-orange if only some of its vertices are anchor (mostly Step 2's
skirt triangles, which straddle the boundary by construction), else a neutral
base color -- see `build_face_colors` for why "all 3" and not "any", which
mattered a lot in practice. `build_face_colors` is the pure, unit-tested part;
HTML/Open3D assembly below the marker is not (same tested/untested split as
scene_export_threejs.py).
"""
import argparse
import base64
import json
import os
import sys

import h5py
import numpy as np

VENDOR_DIR = os.path.join(os.path.dirname(__file__), '..', 'multimodal_sync', 'vendor')
THREE_JS_PATH = os.path.join(VENDOR_DIR, 'three-0.128.0.min.js')
TRACKBALL_CONTROLS_PATH = os.path.join(VENDOR_DIR, 'TrackballControls-0.128.0.js')

# Same Z-up (world/mesh-alignment frame) -> Y-up (three.js) remap as
# scene_export_threejs.C_YUP -- duplicated locally rather than imported so
# this script doesn't pull in that module's rig_fusion/rig_geometry
# dependency chain for what is otherwise a single static mesh.
C_YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

BASE_COLOR = (0.82, 0.76, 0.66)
ANCHOR_COLOR = (0.85, 0.1, 0.1)
PARTIAL_ANCHOR_COLOR = (0.95, 0.6, 0.15)
CANDIDATE_COLOR = (0.15, 0.75, 0.2)


def to_threejs(points):
    return np.asarray(points, dtype=float) @ C_YUP.T


def build_face_colors(triangles, anchor_vertex_ids, candidate_face_ids,
                       base_color=BASE_COLOR, anchor_color=ANCHOR_COLOR,
                       candidate_color=CANDIDATE_COLOR,
                       partial_anchor_color=PARTIAL_ANCHOR_COLOR):
    """Per-triangle flat color, shape (num_triangles, 3). Precedence:

    1. `anchor_color` -- **all 3** of the triangle's vertices are anchor, i.e.
       the whole face is pinned.
    2. `candidate_color` -- the triangle's own index is in
       `candidate_face_ids`. This can legitimately coincide with a partially-
       anchor face: Step 3's anchor region dilates into the still-observed
       rim, which Step 4's eligibility filter (which excludes only
       synthesized/unobserved vertices) doesn't know about.
    3. `partial_anchor_color` -- some but not all vertices are anchor: a
       transition face straddling the anchor boundary, most of them Step 2's
       skirt triangles (bottom corners on the table-plane cap, top corners on
       the observed rim).
    4. `base_color`.

    **Why "all 3" rather than "any" (changed 2026-09-03).** The original
    "any of 3" rule painted a face full anchor-red on the strength of a single
    anchor corner. Combined with Step 2's skirt -- which by construction has
    exactly 1 or 2 anchor corners per triangle, and whose other corner(s) sat
    up to 74mm up the object before `complete_bottom.near_table_arcs` fixed
    that -- this rendered a red curtain reaching above the tentacles on an
    89mm-tall object, while every actual anchor *vertex* was within 2.5mm of
    the table plane. That over-painting is what the user read as "the anchor
    region expanded from the table surface all the way up above the
    tentacles". Partial faces get their own colour rather than being dropped,
    so nothing is hidden either."""
    triangles = np.asarray(triangles)
    n_tris = len(triangles)
    n_verts = int(triangles.max()) + 1 if n_tris else 0

    is_anchor_vertex = np.zeros(n_verts, dtype=bool)
    is_anchor_vertex[np.array(sorted(int(v) for v in anchor_vertex_ids), dtype=int)] = True
    anchor_corners = is_anchor_vertex[triangles]
    is_anchor_face = anchor_corners.all(axis=1)
    is_partial_anchor_face = anchor_corners.any(axis=1) & ~is_anchor_face

    is_candidate_face = np.zeros(n_tris, dtype=bool)
    cand_idx = np.array(sorted(int(f) for f in candidate_face_ids), dtype=int)
    if len(cand_idx):
        is_candidate_face[cand_idx] = True

    colors = np.tile(np.array(base_color, dtype=float), (n_tris, 1))
    colors[is_partial_anchor_face] = partial_anchor_color
    colors[is_candidate_face & ~is_anchor_face] = candidate_color
    colors[is_anchor_face] = anchor_color
    return colors


def _read_text(path):
    with open(path, 'r') as f:
        return f.read()


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; overflow: hidden; background: #1b1b1f; font-family: sans-serif; }
  #canvas-holder { position: absolute; inset: 0; }
  #hud { position: absolute; top: 8px; left: 8px; color: #eee; background: rgba(0,0,0,0.6);
         padding: 8px 12px; border-radius: 6px; font-size: 13px; max-width: 420px;
         pointer-events: none; line-height: 1.5; }
  .swatch { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 5px; }
</style>
</head>
<body>
<div id="canvas-holder"></div>
<div id="hud">
  <div><b>__TITLE__</b></div>
  <div>Drag = free rotate (any axis), scroll = zoom, right-drag = pan.</div>
  <div><span class="swatch" style="background:#d92b1a"></span>anchor faces (Step 3) -- all 3 corners anchor; __N_ANCHOR__ anchor vertices, __N_ANCHOR_FACES__ faces</div>
  <div><span class="swatch" style="background:#f29926"></span>partial-anchor faces -- __N_PARTIAL_ANCHOR_FACES__ (Step 2 skirt / anchor boundary; NOT pinned)</div>
  <div><span class="swatch" style="background:#26bf33"></span>candidate faces (Step 4) -- __N_CANDIDATE_FACES__ faces, __N_CANDIDATE_POINTS__ points</div>
  <div><span class="swatch" style="background:#d1c3a8"></span>other (neither)</div>
  <div>max anchor-vertex height above the table plane: __MAX_ANCHOR_HEIGHT__ mm</div>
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
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.001, 100);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
holder.appendChild(renderer.domElement);

const bbox = new THREE.Box3(
  new THREE.Vector3(...SCENE_DATA.bounds.min),
  new THREE.Vector3(...SCENE_DATA.bounds.max)
);
const center = bbox.getCenter(new THREE.Vector3());
const radius = bbox.getSize(new THREE.Vector3()).length() / 2 || 1.0;

camera.position.set(center.x + radius * 1.2, center.y + radius * 1.0, center.z + radius * 1.2);
const controls = new THREE.TrackballControls(camera, renderer.domElement);
controls.target.copy(center);
controls.rotateSpeed = 3.0;
controls.zoomSpeed = 1.2;
controls.panSpeed = 0.5;
controls.update();

scene.add(new THREE.AmbientLight(0xffffff, 1.0));

// Markup mesh: flat per-face vertex colors, non-indexed geometry (each
// triangle's 3 corners duplicated) -- unlit MeshBasicMaterial + DoubleSide so
// it renders regardless of this mesh's known inconsistent face winding
// (documented in Step 1/2 notes).
{
  const m = SCENE_DATA.mesh;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(b64ToFloat32(m.positions_b64), 3));
  geom.setAttribute('color', new THREE.BufferAttribute(b64ToFloat32(m.colors_b64), 3));
  const material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
  scene.add(new THREE.Mesh(geom, material));
}

// Exact candidate point markers, on top of the broader green face highlight,
// so the precise sampled (face_id, barycentric) location is visible too, not
// just which triangle it landed on.
{
  const p = SCENE_DATA.candidate_points;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(b64ToFloat32(p.positions_b64), 3));
  const material = new THREE.PointsMaterial({ color: 0x0a3d0a, size: Math.max(radius * 0.012, 0.003) });
  scene.add(new THREE.Points(geom, material));
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  controls.handleResize();
});

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();
</script>
</body>
</html>
"""


def _b64_float32(arr):
    return base64.b64encode(np.asarray(arr, dtype=np.float32).tobytes()).decode('ascii')


def export_html(mesh_path, anchor_region_path, sample_points_path, output_path, title=None):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(mesh_path, enable_post_processing=True)
    if len(mesh.vertices) == 0:
        raise ValueError(f"failed to load any geometry from {mesh_path}")
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)

    with open(anchor_region_path) as f:
        anchor_region = json.load(f)
    anchor_vertex_ids = anchor_region['anchor_vertex_ids']
    if anchor_region['n_vertices_total'] != len(verts):
        raise ValueError(f"{anchor_region_path} was built against a mesh with "
                          f"{anchor_region['n_vertices_total']} vertices, but {mesh_path} has "
                          f"{len(verts)} -- mismatched files?")

    with h5py.File(sample_points_path) as f:
        candidate_face_ids = f['face_id'][:]
        candidate_xyz = f['xyz_rest_world'][:]

    anchor_set = set(int(v) for v in anchor_vertex_ids)
    overlap = set(int(f) for f in candidate_face_ids) & {
        int(t) for t, tri in enumerate(tris) if any(int(v) in anchor_set for v in tri)}
    if overlap:
        # Expected, not a bug: Step 3's anchor region dilates a couple of mesh-edge hops into
        # the *observed* rim (still observed_surface==True), while Step 4's eligibility filter
        # only excludes faces touching a synthesized (observed_surface==False) vertex -- so a
        # face right at that dilated boundary can legally be both. A *fully*-anchor face is
        # rendered red; a partially-anchor one keeps candidate green (see build_face_colors).
        print(f"Note: {len(overlap)} candidate face(s) also touch a (still-observed) anchor "
              f"vertex from Step 3's rim dilation.")

    face_colors = build_face_colors(tris, anchor_vertex_ids, candidate_face_ids)
    anchor_corners = np.isin(tris, np.array(sorted(anchor_set), dtype=int))
    n_anchor_faces = int(anchor_corners.all(axis=1).sum())
    n_partial_anchor_faces = int((anchor_corners.any(axis=1) & ~anchor_corners.all(axis=1)).sum())
    # Quantitative honesty check alongside the render, per this project's standing rule not to
    # judge 3D claims by eye: how far above the fitted table plane the anchor *vertices* reach.
    plane_point = np.asarray(anchor_region['plane_point'], dtype=float)
    plane_normal = np.asarray(anchor_region['plane_normal'], dtype=float)
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    anchor_heights = (verts[np.array(sorted(anchor_set), dtype=int)] - plane_point) @ plane_normal
    max_anchor_height_mm = float(anchor_heights.max()) * 1000.0
    print(f"Anchor faces: {n_anchor_faces} fully-anchor, {n_partial_anchor_faces} partial; "
          f"max anchor-vertex height above the table plane {max_anchor_height_mm:.2f} mm")
    corner_colors = np.repeat(face_colors, 3, axis=0)
    positions = to_threejs(verts[tris.reshape(-1)])
    candidate_points_viz = to_threejs(candidate_xyz)

    all_points = np.vstack([positions, candidate_points_viz])
    bounds = {'min': all_points.min(axis=0).tolist(), 'max': all_points.max(axis=0).tolist()}

    scene_data = {
        'mesh': {
            'positions_b64': _b64_float32(positions),
            'colors_b64': _b64_float32(corner_colors),
        },
        'candidate_points': {
            'positions_b64': _b64_float32(candidate_points_viz),
        },
        'bounds': bounds,
    }

    html = HTML_TEMPLATE
    title = title or os.path.splitext(os.path.basename(mesh_path))[0]
    html = html.replace('__TITLE__', title)
    html = html.replace('__N_ANCHOR__', str(len(anchor_vertex_ids)))
    html = html.replace('__N_ANCHOR_FACES__', str(n_anchor_faces))
    html = html.replace('__N_PARTIAL_ANCHOR_FACES__', str(n_partial_anchor_faces))
    html = html.replace('__MAX_ANCHOR_HEIGHT__', f"{max_anchor_height_mm:.2f}")
    html = html.replace('__N_CANDIDATE_FACES__', str(len(set(int(f) for f in candidate_face_ids))))
    html = html.replace('__N_CANDIDATE_POINTS__', str(len(candidate_xyz)))
    html = html.replace('__THREE_JS__', _read_text(THREE_JS_PATH))
    html = html.replace('__TRACKBALL_CONTROLS_JS__', _read_text(TRACKBALL_CONTROLS_PATH))
    html = html.replace('__SCENE_DATA_JSON__', json.dumps(scene_data))

    with open(output_path, 'w') as f:
        f.write(html)
    print(f"Wrote {output_path} ({os.path.getsize(output_path) / 1e6:.1f} MB) -- "
          f"{len(anchor_vertex_ids)} anchor vertices, "
          f"{len(set(int(f) for f in candidate_face_ids))} candidate faces "
          f"({len(candidate_xyz)} points).")


def parse_args():
    parser = argparse.ArgumentParser(
        description="QC viewer: plush_template_world.obj with the Step 3 anchor region (red) "
                    "and Step 4 candidate points (green) marked, as a self-contained "
                    "rotate/zoom-able three.js HTML file.")
    default_dir = os.path.join('data', 'meshes', '20260819_GingerBreadOctopus_01')
    parser.add_argument('--mesh', default=os.path.join(default_dir, 'plush_template_world.obj'))
    parser.add_argument('--anchor-region', default=os.path.join(default_dir, 'anchor_region.json'))
    parser.add_argument('--sample-points', default=os.path.join('tracking', 'sample_points.h5'))
    parser.add_argument('--output', default=os.path.join(
        'logs', '20260902', 'step4_candidates_and_anchor_markup_20260902.html'))
    parser.add_argument('--title', default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    export_html(args.mesh, args.anchor_region, args.sample_points, args.output, title=args.title)


if __name__ == '__main__':
    main()
