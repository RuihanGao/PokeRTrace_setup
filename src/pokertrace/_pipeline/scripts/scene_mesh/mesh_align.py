"""Register a scanned object mesh into the world frame (plan Phase 3 / Track C6-C7):
coarse closed-form similarity (Umeyama, with scale) from board-corner correspondences,
then fine scaled ICP against the fused depth cloud (C7).

Coarse stage's fiddly part -- getting the board's corners *in the mesh's own
coordinates* -- has two routes. Route (a) (render-and-detect, no human needed:
`render_top_down` + the same ArUco detector used everywhere else in this repo +
`backproject_pixel_via_raycast`) was tried first and empirically FAILED on the real
2026-08-19 scan: the board's flat white paper reconstructed with visible tears/holes
in the PolyCam mesh, fragmenting the tag pattern enough that cv2.aruco found zero
decodable tags even at 3000px render resolution with relaxed detector parameters
(confirmed by visual inspection of the render crop, not just "detector returned
none"). Kept in this module since a cleaner scan could still make it work.

Route (b) -- hand-picking corners in Open3D's point-picking viewer
(`pick_board_corners.py`, run by the user, not this agent, since it needs a mouse/
GUI) -- is what's actually used. `match_tag_groups_to_world` +
`coarse_align_from_picked_corners` do the rest without requiring the user to know
which physical tag is which ID or to click in any particular order/winding.
"""
import argparse
import json
import os
import sys
from itertools import permutations, product

import cv2
import numpy as np
import open3d as o3d

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rig_tracking'))
import rig_fusion as rf
from single_tag_pose import build_object_points

import board_pose as bp
import grid_pose as gp
import mesh_scene as ms

DEFAULT_BOARD_TAG_IDS = (10, 11, 12, 13)


def umeyama_similarity(src, dst):
    """Closed-form similarity transform (scale + rotation + translation) minimizing
    sum ||dst - (s * R @ src + t)||^2 (Umeyama 1991). Returns (s, R, t). Raises
    ValueError with fewer than 3 points, or when `src` is (near-)collinear -- a
    rotation isn't well-determined by points spanning only a line.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"umeyama_similarity: src/dst must both be (N,3), "
                          f"got {src.shape} and {dst.shape}")
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"umeyama_similarity needs >=3 matched points, got {n}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = (src_c ** 2).sum() / n
    if var_src < 1e-12:
        raise ValueError("umeyama_similarity: degenerate input (src points coincide)")

    sigma = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(sigma)
    if D[1] < 1e-8 * max(D[0], 1e-12):
        raise ValueError("umeyama_similarity: degenerate input (src points are "
                          "collinear -- rotation not well-determined)")

    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U @ S @ Vt
    s = float(np.sum(D * np.diag(S)) / var_src)
    t = mu_dst - s * R @ mu_src
    return s, R, t


def apply_similarity(points, s, R, t):
    points = np.asarray(points, dtype=np.float64)
    return (s * (R @ points.T)).T + t


def invert_similarity(s, R, t):
    """(s, R, t) such that dst = s*R@src + t -> the (s, R, t) mapping dst back to
    src, so applying both in sequence is the identity."""
    R_inv = R.T
    s_inv = 1.0 / s
    t_inv = -s_inv * (R_inv @ t)
    return s_inv, R_inv, t_inv


def save_registered_mesh_world(mesh_path, s, R, t, output_path):
    """Doc Step 5 / `registered_polycam_mesh`: apply T_{W<-P} = (s, R, t) to every mesh
    vertex and write the result to `output_path`. Loads via `o3d.io.read_triangle_mesh`
    directly (not `mesh_scene.load_mesh_m`, which strips to bare vertices/triangles) so
    UVs and the material/texture reference survive -- the registered mesh is meant to
    stay usable for later texture-based video fusion, not just geometry. Writing
    `output_path` into the same directory as `mesh_path` keeps a relative `.mtl` texture
    reference valid; a different directory needs the texture file copied alongside.
    """
    mesh = o3d.io.read_triangle_mesh(mesh_path, enable_post_processing=True)
    if len(mesh.vertices) == 0:
        raise ValueError(f"save_registered_mesh_world: failed to load any geometry from {mesh_path}")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    mesh.vertices = o3d.utility.Vector3dVector(apply_similarity(verts, s, R, t))
    o3d.io.write_triangle_mesh(output_path, mesh)


def crop_to_object(points, plane_point, plane_normal, center, radius):
    """Keep only `points` strictly above the plane (plane_point, plane_normal) --
    i.e. on the side plane_normal points toward -- and within `radius` of `center`.
    Drops the table plane and background, per Phase 3's ICP-cropping step."""
    points = np.asarray(points, dtype=np.float64)
    plane_point = np.asarray(plane_point, dtype=np.float64)
    plane_normal = np.asarray(plane_normal, dtype=np.float64)
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    center = np.asarray(center, dtype=np.float64)

    signed_dist = (points - plane_point) @ plane_normal
    dist_from_center = np.linalg.norm(points - center, axis=1)
    mask = (signed_dist > 0) & (dist_from_center <= radius)
    return points[mask]


_AXES = {'x': np.array([1., 0., 0.]), 'y': np.array([0., 1., 0.]), 'z': np.array([0., 0., 1.])}


def render_top_down(mesh, image_size=1024, fov_deg=60.0, up_axis=None):
    """Render `mesh` from directly above its flattest side, returning
    (rgb_uint8, camera_matrix, R_cam_world, t_cam_world) for a detector to run on
    and for `backproject_pixel_via_raycast` to back-project hits with (a separate
    ray-cast into the mesh's own triangles, not a decode of the rasterizer's
    Z-buffer -- Open3D 0.13's OffscreenRenderer exposes no linear/metric depth
    output, only an opaque normalized buffer, so raycasting directly is both
    simpler and exact rather than approximate).

    `up_axis`: which of the mesh's own x/y/z axes is "vertical" (the scan's own
    coordinate convention, not necessarily world Z -- confirmed empirically
    2026-08-19 that this PolyCam scan is Y-up: its bbox extent is
    [0.66, 0.36, 0.62], Y the thinnest, matching a plush-toy-plus-flat-board scene
    lying flat on a table, not standing 0.66m tall). Default (None): auto-detect
    as the thinnest bbox extent, since a tabletop scan (object + board, both
    flattish) is expected to be thinnest along "up".

    Caveat this trades in vs. hand-picking (route (b)): if the mesh's board patch
    is blurry, occluded, or mis-textured in the scan, the ArUco detector may not
    find it here even though the board is physically flat and obvious to a human
    eye -- this is exactly the "fiddly part" the plan flagged, just automated
    rather than manual.
    """
    bbox = mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_extent()

    axis_names = ('x', 'y', 'z')
    if up_axis is None:
        up_axis = axis_names[int(np.argmin(extent))]
    view_dir = _AXES[up_axis]
    in_plane_axes = [a for a in axis_names if a != up_axis]
    half_span = max(extent[axis_names.index(a)] for a in in_plane_axes) / 2.0
    up_extent = extent[axis_names.index(up_axis)]

    fov_rad = np.deg2rad(fov_deg)
    height_above = up_extent / 2.0 + half_span / np.tan(fov_rad / 2.0)
    eye = center + view_dir * height_above
    lookat = center
    cam_up = _AXES[in_plane_axes[0]]  # any in-plane axis works as the look-at "up"

    renderer = o3d.visualization.rendering.OffscreenRenderer(image_size, image_size)
    renderer.scene.set_background([1, 1, 1, 1])
    material = o3d.visualization.rendering.Material()
    material.shader = 'defaultUnlit'
    if mesh.has_textures():
        # Open3D 0.13's high-level Material doesn't auto-bind an OBJ/MTL's texture
        # from the legacy TriangleMesh -- without this, defaultUnlit renders flat
        # grey and the tag pattern (only present in the photo texture, not the
        # geometry) is invisible to the detector. mesh.textures[0] itself can't be
        # assigned directly (pybind holder-type mismatch); rebuilding a fresh Image
        # from its pixel buffer works around it.
        material.albedo_img = o3d.geometry.Image(np.asarray(mesh.textures[0]))
    renderer.scene.add_geometry('mesh', mesh, material)
    renderer.setup_camera(fov_deg, lookat, eye, cam_up)

    cx = cy = image_size / 2.0
    fy = (image_size / 2.0) / np.tan(fov_rad / 2.0)
    camera_matrix = np.array([[fy, 0, cx], [0, fy, cy], [0, 0, 1]])

    rgb = np.asarray(renderer.render_to_image())
    R_cam_world, t_cam_world = _look_at_extrinsics(eye, lookat, cam_up)
    return rgb, camera_matrix, R_cam_world, t_cam_world


def _look_at_extrinsics(eye, lookat, up):
    eye = np.asarray(eye, dtype=np.float64)
    lookat = np.asarray(lookat, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = lookat - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, forward)
    # camera frame: x=right, y=true_up, z=-forward (OpenCV-style, z out of the lens
    # toward the scene is +z here since we store R_world_cam's inverse below)
    R_world_cam = np.stack([right, true_up, forward], axis=1)
    R_cam_world = R_world_cam.T
    t_cam_world = -R_cam_world @ eye
    return R_cam_world, t_cam_world


def resolve_tag_correspondence(mesh_corners, world_corners):
    """mesh_corners, world_corners: (4,3) arrays for the SAME physical tag, picked/
    computed independently -- so point i in one doesn't necessarily correspond to
    point i in the other (unknown starting corner/winding direction from how the
    user clicked vs. the tag's own local-frame convention). Tries all 4 cyclic
    rotations x 2 winding directions (8 total) of `mesh_corners` against
    `world_corners` and returns whichever reordering of `mesh_corners` minimizes
    the per-tag Umeyama residual, plus that residual -- resolving correspondence
    without requiring the user to click in any particular order.

    Limitation for single-tag use: one tag alone is a perfect square, so 4 of the
    8 candidates can tie at ~0 residual with nothing to break the tie -- the
    absolute in-plane rotation isn't recoverable from one square in isolation.
    coarse_align_from_picked_corners does NOT call this per tag for exactly this
    reason (see its own docstring); this function is exported for the genuinely
    single-tag case (accept the residual 90-degree ambiguity) and for testing.
    """
    mesh_corners = np.asarray(mesh_corners, dtype=np.float64)
    world_corners = np.asarray(world_corners, dtype=np.float64)

    best_order, best_residual = None, np.inf
    for start in range(4):
        for step in (1, -1):
            order = [(start + step * i) % 4 for i in range(4)]
            reordered = mesh_corners[order]
            try:
                s, R, t = umeyama_similarity(reordered, world_corners)
            except ValueError:
                continue
            fitted = apply_similarity(reordered, s, R, t)
            residual = float(np.sum((fitted - world_corners) ** 2))
            if residual < best_residual:
                best_residual = residual
                best_order = order

    if best_order is None:
        raise ValueError("resolve_tag_correspondence: no valid corner ordering found")
    return mesh_corners[best_order], best_residual


def match_tag_groups_to_world(mesh_groups, world_corners_by_tag, manual_tag_ids=None):
    """mesh_groups: list of (4,3) arrays, one per user-picked tag, in arbitrary
    (unlabeled) order. world_corners_by_tag: {tag_id: (4,3)} world-frame corners
    (see board_tag_world_corners). Matches each mesh group to the world tag id
    whose relative position in the 2x2 physical layout it's consistent with, via
    brute-force search over every assignment of mesh groups to a same-size subset
    of world tag ids, scored by how well the *pairwise inter-tag centroid
    distances* agree (a rigid+scale transform preserves relative distances, and
    that's the only reliable signal available since picking carries no identity
    information). Returns a list of (mesh_group, matched_world_corners,
    matched_tag_id) triples, one per input mesh group, in the input groups' order.

    Known limitation: a layout with its own permutation symmetry (e.g. all 4 of a
    perfectly rectangular 2x2 tag grid -- opposite corners are always equidistant
    from each other regardless of aspect ratio) is genuinely ambiguous to
    distance-only matching; the two symmetric assignments score identically and
    which one wins is an implementation-detail tie-break, not a resolved answer.
    **Confirmed to actually bite, 2026-08-25:** the real 2026-08-19
    GingerBreadOctopus board (near-square, sides ~0.088-0.098m, diagonals
    ~0.130-0.132m) hit exactly this tie, silently picking the mirrored assignment
    and producing a genuinely flipped/upside-down registration -- caught only by
    an independent physical landmark (a pole+camera visible in the mesh scan
    ending up on the wrong side of the fitted table plane), not by residual
    magnitude (the wrong fit's residual was *better* than the correct one's).
    C7/C8 downstream (ICP convergence + the median-distance/silhouette acceptance
    checks) would catch this for an asymmetric object, but did not save this run.

    `manual_tag_ids`: optional list of tag ids, one per `mesh_groups` entry in the
    same order, that bypasses the ambiguous search entirely -- use once the
    correct assignment has been pinned by an independent means (e.g. the
    landmark trick above). Raises ValueError if its length doesn't match
    `mesh_groups` or it references a tag id not in `world_corners_by_tag`.
    """
    if manual_tag_ids is not None:
        if len(manual_tag_ids) != len(mesh_groups):
            raise ValueError(f"manual_tag_ids has {len(manual_tag_ids)} entries but "
                              f"{len(mesh_groups)} mesh groups were given")
        unknown = set(manual_tag_ids) - set(world_corners_by_tag.keys())
        if unknown:
            raise ValueError(f"manual_tag_ids references tag id(s) {unknown} not present "
                              f"in world_corners_by_tag")
        return [(mesh_groups[i], world_corners_by_tag[manual_tag_ids[i]], manual_tag_ids[i])
                for i in range(len(mesh_groups))]

    world_ids = list(world_corners_by_tag.keys())
    if len(mesh_groups) > len(world_ids):
        raise ValueError(f"{len(mesh_groups)} mesh groups picked but only "
                          f"{len(world_ids)} world tags available to match against")
    if len(mesh_groups) < 2:
        # No relative-distance signal with <2 groups -- only one possible match.
        tag_id = world_ids[0]
        return [(mesh_groups[0], world_corners_by_tag[tag_id], tag_id)]

    mesh_centroids = np.array([np.mean(g, axis=0) for g in mesh_groups])
    world_centroids = {tid: np.mean(c, axis=0) for tid, c in world_corners_by_tag.items()}

    def pairwise(points):
        points = np.asarray(points)
        diffs = points[:, None, :] - points[None, :, :]
        return np.linalg.norm(diffs, axis=-1)

    mesh_dist = pairwise(mesh_centroids)

    best_assignment, best_score = None, np.inf
    for candidate_ids in permutations(world_ids, len(mesh_groups)):
        world_dist = pairwise([world_centroids[tid] for tid in candidate_ids])
        score = float(np.sum((mesh_dist - world_dist) ** 2))
        if score < best_score:
            best_score = score
            best_assignment = candidate_ids

    return [(mesh_groups[i], world_corners_by_tag[best_assignment[i]], best_assignment[i])
            for i in range(len(mesh_groups))]


_CORNER_ORDERINGS = [[(start + step * i) % 4 for i in range(4)]
                     for start in range(4) for step in (1, -1)]


def coarse_align_from_picked_corners(mesh_groups, world_corners_by_tag, manual_tag_ids=None):
    """End-to-end C6 coarse stage: match each user-picked tag group to its world
    tag id (match_tag_groups_to_world -- `manual_tag_ids` is forwarded as-is, see
    its docstring), then jointly search every combination of
    each tag's 8 possible corner orderings (resolve_tag_correspondence's
    candidates) for the ONE combination whose *combined* Umeyama fit (across all
    matched tags' corners at once) has the lowest total residual.

    Deliberately NOT "resolve each tag's ordering independently, then combine" --
    a single tag is a perfect square, so in isolation its own corner order is
    ambiguous under 90 degree rotation (4 of the 8 candidates can tie at ~0
    residual with no external reference to break the tie). Resolving tags
    independently lets each one silently pick a different, mutually-inconsistent
    90-degree relabeling -- individually "correct" (zero per-tag residual) but
    globally incoherent, which corrupts the combined scale/translation while
    leaving rotation looking approximately right (caught empirically: exactly
    this happened when tested naively). Searching all tags' orderings jointly
    uses their *relative arrangement* as the missing reference, the same
    information match_tag_groups_to_world relies on for tag-id assignment.

    8**N combinations for N matched tags (<=4096 for the realistic N<=4 board) --
    trivial to brute force. Returns (s, R, t, info) with matched_tag_ids and each
    tag's own residual under the winning combination, for diagnostics.
    """
    matched = match_tag_groups_to_world(mesh_groups, world_corners_by_tag,
                                         manual_tag_ids=manual_tag_ids)
    mesh_arrays = [np.asarray(m, dtype=np.float64) for m, _, _ in matched]
    world_arrays = [np.asarray(w, dtype=np.float64) for _, w, _ in matched]

    best_combo, best_residual, best_fit = None, np.inf, None
    for combo in product(range(len(_CORNER_ORDERINGS)), repeat=len(matched)):
        reordered = [mesh_arrays[i][_CORNER_ORDERINGS[order_idx]]
                     for i, order_idx in enumerate(combo)]
        all_mesh = np.concatenate(reordered, axis=0)
        all_world = np.concatenate(world_arrays, axis=0)
        try:
            s, R, t = umeyama_similarity(all_mesh, all_world)
        except ValueError:
            continue
        residual = float(np.sum((apply_similarity(all_mesh, s, R, t) - all_world) ** 2))
        if residual < best_residual:
            best_residual, best_fit, best_combo = residual, (s, R, t), combo

    if best_fit is None:
        raise ValueError("coarse_align_from_picked_corners: no valid corner "
                          "ordering combination found")

    s, R, t = best_fit
    per_tag_residual = {}
    matched_corners_P = {}
    for (mesh_arr, world_arr, tag_id), order_idx in zip(zip(mesh_arrays, world_arrays,
                                                             (tid for _, _, tid in matched)),
                                                         best_combo):
        reordered = mesh_arr[_CORNER_ORDERINGS[order_idx]]
        fitted = apply_similarity(reordered, s, R, t)
        per_tag_residual[int(tag_id)] = float(np.sum((fitted - world_arr) ** 2))
        # Winning corner ordering, same corner-index convention as grid_corners_G/
        # world_corners_by_tag (registration_validation.py's Step 6A/6B needs this
        # exact Y_j^P <-> X_j^G correspondence, not just the aggregate residual).
        matched_corners_P[int(tag_id)] = reordered

    info = {'matched_tag_ids': [int(tid) for _, _, tid in matched],
            'per_tag_residual': per_tag_residual,
            'matched_corners_P': matched_corners_P}
    return s, R, t, info


def make_raycasting_scene(mesh):
    """(vertices, triangles) numpy pair backing backproject_pixel_via_raycast's
    own vectorized ray-triangle intersection. Not o3d.t.geometry.RaycastingScene:
    this Open3D 0.13 build has no `t.geometry.RaycastingScene` at all (added in a
    later Open3D version) -- confirmed empirically 2026-08-19 (AttributeError),
    after two earlier Open3D-version API mismatches in this same module
    (MaterialRecord->Material, render_to_depth_image's z_in_view_space kwarg).
    Implementing intersection directly in numpy avoids a third round of chasing
    this environment's specific Open3D API surface."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    return verts, tris


def _ray_triangle_intersect_nearest(ray_origin, ray_dir, verts, tris):
    """Vectorized Moller-Trumbore ray/triangle intersection against every
    triangle in (verts, tris) at once. Returns the smallest positive hit
    distance along ray_dir, or None if the ray misses every triangle."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    edge1 = v1 - v0
    edge2 = v2 - v0

    h = np.cross(ray_dir[None, :], edge2)
    a = np.einsum('ij,ij->i', edge1, h)

    valid = np.abs(a) > 1e-12
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]

    s = ray_origin[None, :] - v0
    u = f * np.einsum('ij,ij->i', s, h)
    valid &= (u >= -1e-6) & (u <= 1 + 1e-6)

    q = np.cross(s, edge1)
    v = f * (q @ ray_dir)
    valid &= (v >= -1e-6) & (u + v <= 1 + 1e-6)

    t = f * np.einsum('ij,ij->i', edge2, q)
    valid &= (t > 1e-9)

    if not np.any(valid):
        return None
    return float(np.min(t[valid]))


def backproject_pixel_via_raycast(raycasting_scene, u, v, camera_matrix,
                                   R_cam_world, t_cam_world):
    """Undo render_top_down's projection by casting the ray for pixel (u, v)
    through `render_top_down`'s pinhole model and intersecting it with the mesh
    itself (via `raycasting_scene`, see make_raycasting_scene) -- returns the hit
    point in the mesh's own coordinate frame, or None if the ray misses the mesh
    entirely (e.g. a click just off the mesh's silhouette)."""
    verts, tris = raycasting_scene
    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
    dir_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    dir_cam = dir_cam / np.linalg.norm(dir_cam)

    R_world_cam = R_cam_world.T
    t_world_cam = -R_world_cam @ t_cam_world  # camera origin, mesh frame
    dir_world = R_world_cam @ dir_cam

    t_hit = _ray_triangle_intersect_nearest(t_world_cam, dir_world, verts, tris)
    if t_hit is None:
        return None
    return t_world_cam + t_hit * dir_world


def board_tag_world_corners(session_dir, tag_ids=DEFAULT_BOARD_TAG_IDS, robust=True):
    """{tag_id: (4,3) world-frame corner array} for every tag_id in `tag_ids` that
    board_pose.py's compute_world_board_pose could fuse a pose for in this
    session (C4's static registration capture) -- tags never seen are omitted.
    Reuses board_pose.py rather than re-implementing per-camera detection/fusion.
    """
    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    serials = [k for k in camera_meta.keys()
               if k not in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]
    edges = rf.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world_transforms = rf.build_world_transforms(edges, serials[0], serials)
    aruco_dict = cv2_aruco_dict()

    object_points = build_object_points(bp.BOARD_TAG_SIZE_M)
    corners_by_tag = {}
    for tag_id in tag_ids:
        fused = bp.compute_world_board_pose(session_dir, camera_meta, world_transforms,
                                             tag_id, bp.BOARD_TAG_SIZE_M, aruco_dict,
                                             robust=robust)
        if fused is None:
            continue
        R, t = fused
        corners_by_tag[tag_id] = apply_similarity(object_points, 1.0, R, t)
    return corners_by_tag


def cv2_aruco_dict(dict_name='DICT_APRILTAG_36h11'):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))


def board_tag_world_corners_from_joint_pose(session_dir, tag_ids=DEFAULT_BOARD_TAG_IDS,
                                             grid_corners_G=None, aruco_dict=None):
    """{tag_id: (4,3) world-frame corner array}, doc Step 1-2 done properly: one shared
    rigid T_{W<-G} (`grid_pose.solve_joint_grid_pose`, joint reprojection least-squares
    over every camera/frame/corner, robust loss + outlier rejection), applied to every
    tag's known grid-frame corners at once -- NOT `board_tag_world_corners`'s per-tag
    independent pose fusion/averaging (see grid_pose.py's module docstring for why that
    violates the doc's "do not average transformation matrices" rule). `grid_corners_G`
    defaults to the caliper-measured layout (`grid_pose.build_measured_grid_geometry`).

    Returns (world_corners_by_tag, joint_pose) -- `joint_pose` carries doc Step 2's
    diagnostics (mean/median/max/rms reprojection error px, per-camera RMSE, outlier
    count), worth keeping for validation/reporting rather than discarding.
    """
    if grid_corners_G is None:
        grid_corners_G = gp.build_measured_grid_geometry()
    if aruco_dict is None:
        aruco_dict = cv2_aruco_dict()

    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    serials = [k for k in camera_meta.keys()
               if k not in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]
    edges = rf.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world_transforms = rf.build_world_transforms(edges, serials[0], serials)

    observations, camera_params = gp.collect_board_corner_observations(
        session_dir, camera_meta, tag_ids=tag_ids, aruco_dict=aruco_dict)
    joint_pose = gp.solve_joint_grid_pose(observations, camera_params, world_transforms,
                                           grid_corners_G)

    R_wg, t_wg = joint_pose['R'], joint_pose['t']
    world_corners_by_tag = {tag_id: apply_similarity(grid_corners_G[tag_id], 1.0, R_wg, t_wg)
                             for tag_id in grid_corners_G if tag_id in tag_ids}
    return world_corners_by_tag, joint_pose


# ---- C7 fine stage: scaled ICP refinement of the coarse (s, R, t) against the
# fused 3-view depth cloud, cropped to the object via the table plane. ----

def similarity_matrix(s, R, t):
    """Pack (s, R, t) into the 4x4 homogeneous matrix Open3D's ICP consumes/
    returns, with the uniform scale folded into the rotation block (s*R) --
    the same convention `TransformationEstimationPointToPoint(with_scaling=True)`
    itself uses, so its `init`/`result.transformation` round-trip through this
    and `decompose_similarity_matrix` without any extra bookkeeping."""
    M = np.eye(4)
    M[:3, :3] = float(s) * np.asarray(R, dtype=np.float64)
    M[:3, 3] = np.asarray(t, dtype=np.float64)
    return M


def decompose_similarity_matrix(M):
    """Inverse of similarity_matrix: recover (s, R, t) from a 4x4 whose upper-
    left 3x3 block is s*R. Re-orthonormalizes R via SVD (same
    det-sign-correction as umeyama_similarity) so that small numerical drift in
    an ICP-returned matrix (it optimizes a scaled-rotation block directly, not
    s and R separately, so the block is only approximately s*R with R exactly
    orthonormal) doesn't leak into a non-orthonormal R downstream."""
    M = np.asarray(M, dtype=np.float64)
    block = M[:3, :3]
    s = float(np.linalg.norm(block[:, 0]))
    if s < 1e-12:
        raise ValueError("decompose_similarity_matrix: degenerate (near-zero scale)")
    U, _, Vt = np.linalg.svd(block / s)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U @ S @ Vt
    t = M[:3, 3].copy()
    return s, R, t


def backproject_depth_to_points(depth_m, fx, fy, ppx, ppy, min_depth=0.05, max_depth=3.0):
    """Pinhole back-projection of an aligned-to-color depth image (metres, 0 =
    no return) into that camera's own frame, keeping only pixels with
    `min_depth < z < max_depth` (drops the 0-depth "no return" pixels and
    implausibly close/far returns) -- the per-camera half of C7's fused-cloud
    step. Returns (N, 3), N possibly 0."""
    depth_m = np.asarray(depth_m, dtype=np.float64)
    height, width = depth_m.shape
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    valid = (depth_m > min_depth) & (depth_m < max_depth)
    z = depth_m[valid]
    x = (us[valid] - ppx) / fx * z
    y = (vs[valid] - ppy) / fy * z
    return np.stack([x, y, z], axis=-1)


def load_depth_m(path, depth_scale):
    """Read a recorder-written 16-bit raw depth PNG and scale to metres via
    the session's own recorded `depth_scale` (camera_meta.json) -- mirrors
    MultimodalRecorder's lossless, unscaled write."""
    depth_raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise ValueError(f"load_depth_m: failed to read {path}")
    return depth_raw.astype(np.float64) * depth_scale


def fused_world_depth_cloud_by_camera(session_dir, camera_meta, world_transforms,
                                       min_depth=0.05, max_depth=3.0):
    """Same back-projection as `fused_world_depth_cloud`, but keeps each
    camera's contribution separate -- {serial: (N_i, 3) world-frame points},
    N_i possibly 0 -- so per-camera fit quality (Phase 3 check 2's "reported
    per camera", C8) can be measured without re-deriving which points came
    from which camera after concatenation."""
    manifest_path = os.path.join(session_dir, 'manifest.jsonl')
    with open(manifest_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]

    non_camera_keys = ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')
    points_by_camera = {serial: [] for serial in camera_meta if serial not in non_camera_keys}
    for row in rows:
        for serial, rel_path in row['depth_paths'].items():
            if rel_path is None or serial not in points_by_camera:
                continue
            calib = camera_meta[serial]
            depth_m = load_depth_m(os.path.join(session_dir, rel_path), calib['depth_scale'])
            intr = calib['depth_intrinsics']
            cam_points = backproject_depth_to_points(
                depth_m, intr['fx'], intr['fy'], intr['ppx'], intr['ppy'],
                min_depth=min_depth, max_depth=max_depth)
            if len(cam_points) == 0:
                continue
            R_world_cam, t_world_cam = world_transforms[serial]
            points_by_camera[serial].append(apply_similarity(cam_points, 1.0, R_world_cam, t_world_cam))

    return {serial: (np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3)))
            for serial, chunks in points_by_camera.items()}


def fused_world_depth_cloud(session_dir, camera_meta, world_transforms,
                             min_depth=0.05, max_depth=3.0):
    """Back-project every camera's every non-null recorded depth frame in a
    session to world-frame points and concatenate -- the plan's "fused 3-view
    depth cloud" for C7's fine ICP target. Uses every frame, not just one,
    because C4's static-registration capture is deliberately static (A3:
    object + board taped down, no rig, no hands) for exactly this reason: more
    frames means a denser, less noisy cloud with no motion-blur/registration
    risk, unlike a poke session where frames aren't interchangeable this way.
    """
    by_camera = fused_world_depth_cloud_by_camera(session_dir, camera_meta, world_transforms,
                                                   min_depth=min_depth, max_depth=max_depth)
    all_points = [points for points in by_camera.values() if len(points) > 0]
    if not all_points:
        raise ValueError(f"fused_world_depth_cloud: no depth frames found under {session_dir}")
    return np.concatenate(all_points, axis=0)


def fit_table_plane(world_corners_by_tag, reference_normal=None):
    """Best-fit plane (SVD least-squares) through every detected board tag's
    world-frame corners at once, rather than trusting a single tag's own
    PnP-reported orientation -- more robust, since C5 found the board_pose.py
    default reference tag (10) is the noisiest of the 4 (highest MAD-robust
    rejection rate, 0 sightings from one camera). Returns (plane_point,
    plane_normal); a plane's normal has two equally valid signs from the
    points alone, so it's flipped to agree with `reference_normal` when given
    -- e.g. one tag's own fused R[:,2], whose outward-from-table sign C5
    independently confirmed (+0.78 dot product with the board->camera1
    direction, i.e. printed-face-up)."""
    all_points = np.concatenate(list(world_corners_by_tag.values()), axis=0)
    centroid = all_points.mean(axis=0)
    centered = all_points - centroid
    _, _, Vt = np.linalg.svd(centered)
    normal = Vt[-1] / np.linalg.norm(Vt[-1])
    if reference_normal is not None and np.dot(normal, reference_normal) < 0:
        normal = -normal
    return centroid, normal


def run_fine_icp(source_points, target_points, init_s, init_R, init_t,
                  max_correspondence_distance=0.02, max_iteration=50, with_scaling=True):
    """Point-to-point ICP (`TransformationEstimationPointToPoint`) refining
    `init_s/init_R/init_t` so that `source_points` transformed by the result
    lands on `target_points`. `with_scaling=True` (default) is the plan's
    literal "scaled ICP" API (Open3D 0.13 has no scaling option on
    point-to-plane); `with_scaling=False` holds `init_s` fixed and only
    refines R/t -- used by `run_multiscale_icp`'s early stages, see its own
    docstring for why. Returns {'s', 'R', 't', 'fitness', 'inlier_rmse'}.
    Raises ValueError on an empty source or target set rather than letting
    Open3D fail opaquely."""
    source_points = np.asarray(source_points, dtype=np.float64)
    target_points = np.asarray(target_points, dtype=np.float64)
    if len(source_points) == 0 or len(target_points) == 0:
        raise ValueError(f"run_fine_icp needs nonempty source and target point sets, "
                          f"got {len(source_points)} and {len(target_points)}")

    source_pc = o3d.geometry.PointCloud()
    source_pc.points = o3d.utility.Vector3dVector(source_points)
    target_pc = o3d.geometry.PointCloud()
    target_pc.points = o3d.utility.Vector3dVector(target_points)

    init = similarity_matrix(init_s, init_R, init_t)
    icp_result = o3d.pipelines.registration.registration_icp(
        source_pc, target_pc, max_correspondence_distance, init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=with_scaling),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iteration))

    s, R, t = decompose_similarity_matrix(icp_result.transformation)
    if not with_scaling:
        s = float(init_s)  # with_scaling=False leaves the block non-unit-norm; trust the input scale.
    return {'s': s, 'R': R, 't': t, 'fitness': icp_result.fitness,
            'inlier_rmse': icp_result.inlier_rmse}


def crop_mesh_points_to_object(points, center, radius):
    """Sphere-only crop (no plane -- there's no "table" to exclude via a
    half-space in the mesh's own local frame) of a MESH-FRAME point set to
    `radius` of `center`. Available on the ICP *source* side for a scan whose
    mesh bakes in a lot of surrounding board/table clutter (a PolyCam scan
    that "keeps the board in frame", plan Track A, A4) alongside the object,
    on the theory that a flat source region could otherwise correspond just
    as well to the depth cloud's own (much larger) flat table region as to
    the true object surface.

    **Tried and NOT adopted as a default on the real 2026-08-19 scan** (see
    the plan's C7 notes, 2026-08-20): tightening this to 0.25m (just past the
    picked board tags' ~150-200mm distance from the mesh centroid) made the
    real fit worse, not better -- recovered scale drifted from 0.99 (no crop)
    to 1.34, i.e. it *introduced* a degenerate fit rather than preventing one,
    most likely by starving ICP's largest-correspondence-distance stage of
    enough points to disambiguate against the still-large, not equally
    tightened depth-cloud crop. Kept as an opt-in tool (default radius large
    enough to be a no-op on this scan) rather than removed, since a scan with
    much more surrounding clutter than this one could still need it -- but
    it is not a validated fix and should be re-tested against real data
    before tightening its default."""
    points = np.asarray(points, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    d = np.linalg.norm(points - center, axis=1)
    return points[d <= radius]


def run_multiscale_icp(source_points, target_points, init_s, init_R, init_t,
                        distances=(0.15, 0.08, 0.04, 0.02, 0.01), max_iteration=50,
                        lock_scale_until_final_stage=True):
    """Chain run_fine_icp across progressively tighter `max_correspondence_distance`
    values, each stage seeded by the previous stage's result -- standard coarse-
    to-fine ICP practice, and empirically necessary here: the real C6 coarse
    stage's residual against the actual C4 depth cloud turned out to be several
    cm (hand-picked-corner + only-2-of-4-tags-matched error, likely compounded by
    the C3-documented ~40mm extrinsics bias on one camera), which a single
    tight-threshold ICP call can't bridge -- confirmed by
    test_run_multiscale_icp_recovers_known_transform_from_grossly_perturbed_init,
    where a single 0.02m call fails from an 8cm-off start and the staged schedule
    recovers the true transform. Returns the same dict shape as run_fine_icp,
    from the final (tightest) stage.

    `lock_scale_until_final_stage` (default True, Phase 8 real-data finding,
    2026-08-24): once the `145522066514` extrinsics bias (C3/C7/C8) was fixed,
    that camera's depth points started correctly landing near the object
    instead of being biased away from it, and the fused C4 depth cloud got
    dense enough within the crop radius (18.7M points vs the old, biased
    cloud's 7.0M at the same 0.4m radius) that an all-stages-with-scaling
    schedule collapsed scale to ~0.06-0.12 at the broad (0.15m) stage -- ICP
    found it could shrink the mesh to fit entirely inside a small, locally-
    dense patch of the now-denser cloud rather than aligning at the true
    scale, and finer stages only refined that wrong local minimum. Locking
    scale (with_scaling=False, so only R/t refine) through every stage except
    the last -- unlocking scale only once R/t are already well-aligned at the
    tightest correspondence distance -- avoids the collapse: verified against
    the real (corrected-extrinsics) C4 capture, recovering s=0.9917, matching
    the known-good baseline's s=0.9914 almost exactly (vs. 0.06-0.12
    uncorrected). Not reproduced as a synthetic unit test -- the collapse
    depends on the real cloud's specific density/geometry, which a synthetic
    fixture could not be trusted to replicate faithfully; verified directly
    against real data instead, per this file's existing convention for
    fine_align_from_session/board_tag_world_corners. Does not affect
    test_run_multiscale_icp_recovers_known_transform_from_grossly_perturbed_init,
    whose `init_s` already equals `s_true`, so locking it changes nothing.
    """
    s, R, t = init_s, init_R, init_t
    result = None
    for i, distance in enumerate(distances):
        is_final_stage = (i == len(distances) - 1)
        with_scaling = (not lock_scale_until_final_stage) or is_final_stage
        result = run_fine_icp(source_points, target_points, s, R, t,
                               max_correspondence_distance=distance,
                               max_iteration=max_iteration, with_scaling=with_scaling)
        s, R, t = result['s'], result['R'], result['t']
    return result


def fine_align_from_session(session_dir, mesh_path, coarse_s, coarse_R, coarse_t,
                             crop_radius=0.4,
                             mesh_crop_radius=0.5, voxel_size=0.005,
                             icp_distances=(0.15, 0.08, 0.04, 0.02, 0.01),
                             max_iteration=50, depth_min=0.05, depth_max=3.0):
    """End-to-end C7: load the mesh, fuse the session's 3-view depth cloud,
    crop it to the object via the board's table plane, voxel-downsample both
    sides, and run scaled ICP from the C6 coarse (s, R, t). Returns a dict
    with everything Phase 3 asks `mesh_alignment.json` to record, plus
    diagnostics (point counts pre/post crop) useful for judging the run.
    Not unit-tested directly (file I/O + Open3D voxel/ICP orchestration of
    already-tested pieces) -- exercised against the real C4 capture instead,
    per this file's existing convention for board_tag_world_corners.
    """
    verts, tris = ms.load_mesh_m(mesh_path)

    with open(os.path.join(session_dir, 'camera_meta.json')) as f:
        camera_meta = json.load(f)
    serials = [k for k in camera_meta.keys()
               if k not in ('fitted_extrinsics', 'tag_size_m', 'rig_geometry', 'git_commit')]
    edges = rf.parse_fitted_extrinsics(camera_meta['fitted_extrinsics'])
    world_transforms = rf.build_world_transforms(edges, serials[0], serials)

    world_points = fused_world_depth_cloud(session_dir, camera_meta, world_transforms,
                                            min_depth=depth_min, max_depth=depth_max)

    world_corners_by_tag, joint_pose = board_tag_world_corners_from_joint_pose(session_dir)
    reference_normal = joint_pose['R'][:, 2]  # grid's own Z axis in world (normal, toward cameras)
    plane_point, plane_normal = fit_table_plane(world_corners_by_tag, reference_normal)

    mesh_centroid_local = verts.mean(axis=0)
    mesh_centroid_world = apply_similarity(mesh_centroid_local[None, :],
                                            coarse_s, coarse_R, coarse_t)[0]
    cropped = crop_to_object(world_points, plane_point, plane_normal,
                              mesh_centroid_world, crop_radius)
    if len(cropped) == 0:
        raise ValueError("fine_align_from_session: crop_to_object left zero points -- "
                          "check crop_radius / the table-plane fit")

    mesh_object_points = crop_mesh_points_to_object(verts, mesh_centroid_local, mesh_crop_radius)
    if len(mesh_object_points) == 0:
        raise ValueError("fine_align_from_session: crop_mesh_points_to_object left zero "
                          "points -- check mesh_crop_radius")

    mesh_pc = o3d.geometry.PointCloud()
    mesh_pc.points = o3d.utility.Vector3dVector(mesh_object_points)
    mesh_pc = mesh_pc.voxel_down_sample(voxel_size)
    target_pc = o3d.geometry.PointCloud()
    target_pc.points = o3d.utility.Vector3dVector(cropped)
    target_pc = target_pc.voxel_down_sample(voxel_size)

    icp = run_multiscale_icp(np.asarray(mesh_pc.points), np.asarray(target_pc.points),
                              coarse_s, coarse_R, coarse_t,
                              distances=icp_distances, max_iteration=max_iteration)

    return {
        **icp,
        'mesh_path': mesh_path,
        'num_mesh_vertices': int(len(verts)),
        'num_mesh_points_object_cropped': int(len(mesh_object_points)),
        'num_world_points_before_crop': int(len(world_points)),
        'num_target_points_cropped': int(len(cropped)),
        'num_mesh_points_icp': int(len(mesh_pc.points)),
        'num_target_points_icp': int(len(target_pc.points)),
        'plane_point': plane_point.tolist(),
        'plane_normal': plane_normal.tolist(),
        'crop_radius_m': crop_radius,
        'mesh_crop_radius_m': mesh_crop_radius,
        'voxel_size_m': voxel_size,
        'joint_grid_pose_reprojection_rmse_px': joint_pose['rms_reprojection_error_px'],
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description='Register a scanned object mesh into the world frame: `coarse` '
                    '(C6, closed-form similarity from picked board corners) then '
                    '`fine` (C7, scaled ICP against the fused depth cloud).')
    sub = parser.add_subparsers(dest='stage', required=True)

    coarse = sub.add_parser('coarse', help='C6: Umeyama similarity from picked board corners.')
    coarse.add_argument('--session', required=True, type=str,
                         help='Session dir with manifest.jsonl + camera_meta.json '
                              '(e.g. C4\'s static registration capture).')
    coarse.add_argument('--picked', required=True, type=str,
                         help='JSON written by pick_board_corners.py.')
    coarse.add_argument('--output', default=None, type=str,
                         help='Optional path to save the coarse result as JSON. '
                              'Always printed to stdout.')
    coarse.add_argument('--mesh', default=None, type=str,
                         help='Path to the scanned mesh (OBJ/PLY) -- if given together with '
                              '--output-mesh, applies the coarse T_world_mesh to every vertex '
                              'and saves the registered mesh (doc Step 5).')
    coarse.add_argument('--output-mesh', default=None, type=str,
                         help='Path to save the registered mesh (world coordinates). '
                              'Requires --mesh. Write into the same directory as --mesh so a '
                              'relative .mtl texture reference stays valid.')

    fine = sub.add_parser('fine', help='C7: scaled ICP refinement against the fused depth cloud.')
    fine.add_argument('--session', required=True, type=str,
                       help='Session dir with manifest.jsonl + camera_meta.json + '
                            'per-frame depth PNGs (e.g. C4\'s static registration capture).')
    fine.add_argument('--mesh', required=True, type=str, help='Path to the scanned mesh (OBJ/PLY/STL).')
    fine.add_argument('--coarse', required=True, type=str,
                       help='mesh_alignment_coarse.json written by the `coarse` stage.')
    fine.add_argument('--output', default=None, type=str,
                       help='Optional path to save mesh_alignment.json. Always printed to stdout.')
    fine.add_argument('--crop-radius', default=0.4, type=float,
                       help='Metres from the coarsely-placed mesh centroid to keep when '
                            'cropping the fused depth cloud to the object (default 0.4).')
    fine.add_argument('--mesh-crop-radius', default=0.5, type=float,
                       help='Metres from the mesh\'s own vertex centroid (mesh-local frame) '
                            'to keep of the ICP *source* mesh -- intended to drop a scan\'s '
                            'own board/table geometry baked into the same mesh as the object '
                            '(Track A, A4 "keeps the board in frame"), so ICP can\'t '
                            'degenerately match that flat surface against the depth cloud\'s '
                            'own much larger table plane. Default 0.5 is deliberately a no-op '
                            'on the real 2026-08-19 scan (whose own bbox half-diagonal is '
                            '~0.49m) -- tightening it below the true object\'s extent was '
                            'tried and made the real fit WORSE (scale drifted to 1.34, see the '
                            'plan\'s C7 notes), not better, so this is opt-in tightening for a '
                            'scan with much more surrounding clutter, not a default-on fix.')
    fine.add_argument('--voxel-size', default=0.005, type=float,
                       help='Voxel size (m) for downsampling both the mesh and the cropped '
                            'depth cloud before ICP (default 5mm).')
    fine.add_argument('--icp-distances', default=[0.15, 0.08, 0.04, 0.02, 0.01], type=float,
                       nargs='+', help='Coarse-to-fine max_correspondence_distance schedule '
                                        '(metres), one run_fine_icp stage per value, each '
                                        'seeded by the previous stage\'s result (default a '
                                        '15cm->1cm schedule -- see run_multiscale_icp).')
    fine.add_argument('--max-iteration', default=50, type=int,
                       help='Max ICP iterations per distance stage (default 50).')
    fine.add_argument('--depth-min', default=0.05, type=float)
    fine.add_argument('--depth-max', default=3.0, type=float)
    fine.add_argument('--coarse-method', default='hand_picked_corners (route b)', type=str,
                       help='Free-text provenance note on how the coarse stage got board '
                            'corners in mesh coordinates (Phase 3\'s "which coarse method '
                            'was used" field).')

    return parser.parse_args()


def main_coarse(args):
    with open(args.picked) as f:
        picked = json.load(f)
    mesh_groups = [np.array(g) for g in picked['groups']]
    manual_tag_ids = picked.get('tag_ids')
    if manual_tag_ids is not None:
        print(f"Using manual_tag_ids from {args.picked}: {manual_tag_ids} "
              f"(bypassing match_tag_groups_to_world's ambiguous auto-search)")

    world_corners_by_tag, joint_pose = board_tag_world_corners_from_joint_pose(args.session)
    print(f"World tag poses available (joint T_world_grid solve): "
          f"{sorted(world_corners_by_tag.keys())}")
    print(f"Joint grid pose reprojection error (px): "
          f"mean={joint_pose['mean_reprojection_error_px']:.3f} "
          f"median={joint_pose['median_reprojection_error_px']:.3f} "
          f"max={joint_pose['max_reprojection_error_px']:.3f} "
          f"rms={joint_pose['rms_reprojection_error_px']:.3f} "
          f"(rejected {joint_pose['num_outliers_rejected']}/{joint_pose['num_observations']})")
    print(f"Per-camera reprojection RMSE (px): {joint_pose['per_camera_rmse_px']}")

    s, R, t, info = coarse_align_from_picked_corners(mesh_groups, world_corners_by_tag,
                                                      manual_tag_ids=manual_tag_ids)
    print(f"Coarse T_mesh_world: s={s:.4f}\nR=\n{R}\nt={t}")
    print(f"Matched tag ids: {info['matched_tag_ids']}")
    print(f"Per-tag residuals (m^2): {info['per_tag_residual']}")

    if args.output:
        info = {**info, 'matched_corners_P': {tag_id: arr.tolist()
                                               for tag_id, arr in info['matched_corners_P'].items()}}
        with open(args.output, 'w') as f:
            json.dump({'s': s, 'R': R.tolist(), 't': t.tolist(), **info,
                       'joint_grid_pose': {
                           'R': joint_pose['R'].tolist(), 't': joint_pose['t'].tolist(),
                           'mean_reprojection_error_px': joint_pose['mean_reprojection_error_px'],
                           'rms_reprojection_error_px': joint_pose['rms_reprojection_error_px'],
                           'per_camera_rmse_px': joint_pose['per_camera_rmse_px'],
                           'num_outliers_rejected': joint_pose['num_outliers_rejected'],
                           'num_observations': joint_pose['num_observations'],
                       }}, f, indent=2)
        print(f"Saved to {args.output}")

    if args.output_mesh:
        if not args.mesh:
            raise ValueError("--output-mesh requires --mesh")
        save_registered_mesh_world(args.mesh, s, R, t, args.output_mesh)
        print(f"Saved registered mesh (world coordinates) to {args.output_mesh}")


def main_fine(args):
    with open(args.coarse) as f:
        coarse = json.load(f)
    coarse_s = float(coarse['s'])
    coarse_R = np.array(coarse['R'])
    coarse_t = np.array(coarse['t'])

    result = fine_align_from_session(
        args.session, args.mesh, coarse_s, coarse_R, coarse_t,
        crop_radius=args.crop_radius,
        mesh_crop_radius=args.mesh_crop_radius, voxel_size=args.voxel_size,
        icp_distances=args.icp_distances,
        max_iteration=args.max_iteration, depth_min=args.depth_min, depth_max=args.depth_max)

    print(f"Mesh source: {result['num_mesh_vertices']} vertices, "
          f"{result['num_mesh_points_object_cropped']} within mesh-crop-radius="
          f"{args.mesh_crop_radius}m of the mesh's own centroid")
    print(f"Fused depth cloud: {result['num_world_points_before_crop']} points before crop, "
          f"{result['num_target_points_cropped']} after crop (radius={args.crop_radius}m)")
    print(f"ICP point counts after voxel_down_sample({args.voxel_size}m): "
          f"mesh {result['num_mesh_points_icp']}, target {result['num_target_points_icp']}")
    print(f"Fine T_mesh_world: s={result['s']:.4f}\nR=\n{result['R']}\nt={result['t']}")
    print(f"ICP fitness={result['fitness']:.4f} inlier_rmse={result['inlier_rmse']*1000:.2f}mm")
    print(f"Scale delta vs. coarse: {result['s'] - coarse_s:+.4f}")

    if args.output:
        output = {
            's': result['s'], 'R': result['R'].tolist(), 't': result['t'].tolist(),
            'fitness': result['fitness'], 'inlier_rmse': result['inlier_rmse'],
            'mesh_path': result['mesh_path'], 'coarse_method': args.coarse_method,
            'coarse_input_path': args.coarse, 'coarse_input': coarse,
            'session': args.session,
            'num_mesh_vertices': result['num_mesh_vertices'],
            'num_mesh_points_object_cropped': result['num_mesh_points_object_cropped'],
            'num_world_points_before_crop': result['num_world_points_before_crop'],
            'num_target_points_cropped': result['num_target_points_cropped'],
            'num_mesh_points_icp': result['num_mesh_points_icp'],
            'num_target_points_icp': result['num_target_points_icp'],
            'crop_radius_m': result['crop_radius_m'],
            'mesh_crop_radius_m': result['mesh_crop_radius_m'],
            'voxel_size_m': result['voxel_size_m'],
            'joint_grid_pose_reprojection_rmse_px': result['joint_grid_pose_reprojection_rmse_px'],
            'plane_point': result['plane_point'], 'plane_normal': result['plane_normal'],
        }
        with open(args.output, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"Saved to {args.output}")


def main():
    args = parse_args()
    if args.stage == 'coarse':
        main_coarse(args)
    else:
        main_fine(args)


if __name__ == '__main__':
    main()
