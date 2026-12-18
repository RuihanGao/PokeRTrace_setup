"""Extract the tabletop AprilTag board's 16 corners from a scan, in mesh
coordinates, by detection rather than by hand-clicking (plan Phase 8.2).

Writes the same `picked_corners.json` schema `pick_board_corners.py` writes, so
`mesh_align.py coarse` consumes it unchanged -- plus the `tag_ids` field, which
is the whole point.

## Why not just hand-pick

`pick_board_corners.py` is the established route and still works, but it has two
costs this replaces:

1. **Tag identity comes from reading printed labels off a torn, warped Polycam
   texture** ([[feedback_texture_id_labels_unreliable]]). Getting that wrong is
   not a small error: `match_tag_groups_to_world`'s pure-distance auto-search
   cannot distinguish a rectangle's mirror labelling (the wrong one scored
   *better* on residuals on 2026-08-25), so a misread ID silently produces a
   mirrored registration that every Step 6A/6B metric reports as excellent.
   Here the IDs come from the AprilTag *payload*, decoded by `cv2.aruco`. A
   36h11 code does not decode when mirrored, so a successful 4-of-4 decode is
   itself positive evidence the render is not reflected.
2. **Clicking precision.** The picker snaps to the nearest mesh *vertex*; on
   this scan the tabletop carries roughly one vertex per 5 mm, so a hand-picked
   "corner" can sit several mm from the true corner. ArUco corners are
   subpixel-refined, and at the resolutions used here one pixel is ~0.1 mm.

## How it works

No Open3D camera is involved, deliberately -- the pixel-to-world mapping is
defined here and is therefore exactly invertible, with no look-at/projection
convention to get subtly wrong (a mirrored or transposed mapping is exactly the
class of bug this step must not have). Instead:

1. Cast a regular grid of **parallel rays straight down the up-axis** over a
   world-space window of the tabletop, using `o3d.t.geometry.RaycastingScene`.
   That *is* an orthographic camera, with a mapping this module owns.
2. Color each hit by sampling the mesh's texture at the barycentrically
   interpolated UV of the hit triangle -- giving a true orthophoto of the
   tabletop.
3. Detect `tag36h11` markers in it. Re-render a second, tighter window around
   the detected board for subpixel precision, and detect again.
4. Map each subpixel corner back to a world (x, z), then cast one more ray at
   exactly that spot to read the mesh's own surface height there. So the output
   corners are points *on the scanned surface*, not on an assumed plane.

Run under the Python 3.10 venv (needs Open3D >= 0.19 for `RaycastingScene` with
`primitive_uvs`):

    ~/.sam2_venv/bin/python scripts/scene_mesh/detect_board_corners_3d.py \\
        --mesh data/meshes/<scan>/<scan>.obj \\
        --output picked_corners_uiuc_<date>.json \\
        --debug-dir logs/<date>
"""
import argparse
import json
import os

import numpy as np

UP_AXES = {'x': 0, 'y': 1, 'z': 2}


def pixel_to_world(px, py, window, width, height, up_axis='y'):
    """Map subpixel image coords to world coords in the two non-up axes.

    `window` is (a0, a1, b0, b1) covering the two non-up world axes in
    ascending axis order (for up='y' that is x then z). Image column 0's
    *center* sits at a0 + 0.5*da, matching OpenCV's convention that the
    top-left pixel's center is (0, 0) in corner coordinates.

    Returns (a, b) arrays. Exactly inverted by `world_to_pixel`.
    """
    a0, a1, b0, b1 = window
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    a = a0 + (px + 0.5) * (a1 - a0) / width
    b = b0 + (py + 0.5) * (b1 - b0) / height
    return a, b


def world_to_pixel(a, b, window, width, height):
    """Inverse of `pixel_to_world`."""
    a0, a1, b0, b1 = window
    px = (np.asarray(a, dtype=np.float64) - a0) * width / (a1 - a0) - 0.5
    py = (np.asarray(b, dtype=np.float64) - b0) * height / (b1 - b0) - 0.5
    return px, py


def build_ray_grid(window, width, height, up_axis, up_sign, start_height):
    """Parallel rays pointing *against* the up axis, one per pixel center.

    Returns an (H*W, 6) float32 array of [origin, direction] rows, in the
    row-major (row = second window axis) order the image uses.
    """
    axis = UP_AXES[up_axis]
    others = [i for i in range(3) if i != axis]
    cols = np.arange(width, dtype=np.float64)
    rows = np.arange(height, dtype=np.float64)
    grid_px, grid_py = np.meshgrid(cols, rows)
    a, b = pixel_to_world(grid_px.reshape(-1), grid_py.reshape(-1),
                          window, width, height)

    origins = np.zeros((a.size, 3), dtype=np.float64)
    origins[:, others[0]] = a
    origins[:, others[1]] = b
    origins[:, axis] = up_sign * start_height

    directions = np.zeros_like(origins)
    directions[:, axis] = -up_sign
    return np.hstack([origins, directions]).astype(np.float32)


def sample_triangle_texture(texture, triangle_uvs, triangles, primitive_ids, bary):
    """Color each ray hit by its triangle's barycentric-interpolated texture UV.

    `bary` is Open3D's `primitive_uvs`, i.e. (u, v) with the hit point equal to
    `(1-u-v)*c0 + u*c1 + v*c2` over the triangle's three corners.

    The texture row convention matches `pick_board_corners.bake_texture_to_vertex_colors`:
    `o3d.io.read_triangle_mesh` already returns the image flipped so row 0
    corresponds to v=0, so sampling uses `row = v * h` directly. Double-flipping
    it remaps vertices into unrelated charts of the atlas rather than merely
    mirroring the image (2026-08-20 finding) -- the failure looks like speckle,
    not like an upside-down picture, so it is easy to misdiagnose.
    """
    h, w = texture.shape[0], texture.shape[1]
    corner_uvs = np.asarray(triangle_uvs).reshape(len(triangles), 3, 2)
    uvs = corner_uvs[primitive_ids]  # (N, 3, 2)
    u = bary[:, 0:1]
    v = bary[:, 1:2]
    weights = np.concatenate([1.0 - u - v, u, v], axis=1)  # (N, 3)
    uv = np.einsum('nc,ncd->nd', weights, uvs)

    col = np.clip((uv[:, 0] * w).astype(np.int64), 0, w - 1)
    row = np.clip((uv[:, 1] * h).astype(np.int64), 0, h - 1)
    return texture[row, col]


def render_orthophoto(scene, mesh_data, window, width, height,
                      up_axis='y', up_sign=1.0, start_height=5.0,
                      background=(0, 0, 0)):
    """Orthographic top-down RGB image + per-pixel world height (NaN where no hit)."""
    import open3d as o3d

    rays = build_ray_grid(window, width, height, up_axis, up_sign, start_height)
    result = scene.cast_rays(o3d.core.Tensor(rays))
    t_hit = result['t_hit'].numpy()
    hit = np.isfinite(t_hit)

    image = np.zeros((height * width, 3), dtype=np.uint8)
    image[:] = background
    heights = np.full(height * width, np.nan, dtype=np.float64)

    if hit.any():
        prim = result['primitive_ids'].numpy()[hit].astype(np.int64)
        bary = result['primitive_uvs'].numpy()[hit].astype(np.float64)
        image[hit] = sample_triangle_texture(mesh_data['texture'],
                                             mesh_data['triangle_uvs'],
                                             mesh_data['triangles'], prim, bary)
        heights[hit] = up_sign * start_height - up_sign * t_hit[hit]

    return image.reshape(height, width, 3), heights.reshape(height, width)


def adaptive_thresh_ladder(image_shape, divisor=8, base=(23, 51, 101, 201)):
    """Odd `adaptiveThreshWinSizeMax` candidates to try, ascending.

    OpenCV's default of 23 px assumes markers that are small in frame. In an
    orthophoto zoomed onto the board a single tag bit can be 60+ px across,
    and a threshold window smaller than one bit speckles the interior of large
    solid regions instead of separating black from white. Measured on this
    project's own scan (2026-10-11): at 0.106 mm/px the default found **0 of 4**
    tags while a 201 px window found 4 of 4 -- but on the whole-tabletop coarse
    pass, where a tag is only ~110 px wide, the large window is the one that
    loses tags. The right window tracks *marker* size, which is not known until
    after detection, so try a ladder and keep the best result rather than
    guessing from image size alone.
    """
    scaled = max(base[0], int(min(image_shape[0], image_shape[1])) // divisor)
    if scaled % 2 == 0:
        scaled += 1
    return sorted({w for w in base if w <= scaled} | {scaled})


def median_tag_edge_px(detections):
    """Median marker edge length, in pixels, over a detection dict. None if empty."""
    edges = [float(np.linalg.norm(c[i] - c[(i + 1) % 4]))
             for c in detections.values() for i in range(4)]
    return float(np.median(edges)) if edges else None


def marker_sized_ladder(tag_edge_px, factors=(0.5, 0.8, 1.0, 1.3)):
    """Odd `adaptiveThreshWinSizeMax` candidates scaled to a *measured* marker edge.

    `adaptive_thresh_ladder` can only guess from image size, and deliberately stays small
    for small images because on a whole-tabletop pass a large window loses tags. But its cap
    of `min(side) // 8` is wrong in the opposite direction once the board fills the frame: on
    the 2026-11-02 YellowToast `_02` refine pass (1200x996 px, 0.211 mm/px) a 64 mm tag spans
    ~305 px, so the ladder topped out at 125 px -- under half a tag -- and found 2 of 3 tags,
    while 251-401 px found all 3. (501 px lost one again, so bigger is not monotonically
    better; hence a ladder here too rather than a single scaled guess.)

    The module docstring already names the principle: "The right window tracks *marker* size,
    which is not known until after detection". This is that, applied as a second pass once a
    first detection has measured the marker.
    """
    out = set()
    for f in factors:
        w = int(round(tag_edge_px * f))
        if w % 2 == 0:
            w += 1
        if w >= 3:
            out.add(w)
    return sorted(out)


def select_best_detection(candidates):
    """Pick the detection pass that found the most tags; first wins on ties.

    The ladder is tried in ascending window order, so a tie resolves toward
    the smaller window -- i.e. toward OpenCV's own default. Passes are
    deliberately *not* merged: corners from one consistent detector pass are
    preferable to a mix whose subpixel refinement came from differently
    thresholded images.
    """
    best = {}
    for found in candidates:
        if len(found) > len(best):
            best = found
    return best


def detect_tags(image, dictionary_name='DICT_APRILTAG_36h11', win_sizes=None):
    """Detect AprilTags; returns {tag_id: (4, 2) subpixel corner array}."""
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    auto = win_sizes is None
    if auto:
        win_sizes = adaptive_thresh_ladder(gray.shape)

    def passes(win_sizes):
        for win in win_sizes:
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            params.adaptiveThreshWinSizeMax = win
            params.adaptiveThreshWinSizeStep = max(
                10, (win - params.adaptiveThreshWinSizeMin) // 4)
            corners, ids, _ = cv2.aruco.ArucoDetector(
                dictionary, params).detectMarkers(gray)
            if ids is None:
                yield {}
                continue
            yield {int(i): np.asarray(c, dtype=np.float64).reshape(4, 2)
                   for i, c in zip(ids.reshape(-1), corners)}

    best = select_best_detection(passes(win_sizes))
    if not auto or not best:
        return best

    # Second stage: re-run with windows scaled to the marker size the first stage just
    # measured. Only accepted if it finds strictly more tags, so this can never lose a tag,
    # and the first stage's corners are kept otherwise (passes are never merged -- see
    # select_best_detection).
    second = marker_sized_ladder(median_tag_edge_px(best))
    if set(second) <= set(win_sizes):
        return best
    retry = select_best_detection(passes(second))
    return retry if len(retry) > len(best) else best


def tag_window(detections, window, width, height, margin_m=0.03):
    """A tighter world-space window bounding every detected tag, plus margin."""
    px = np.concatenate([c[:, 0] for c in detections.values()])
    py = np.concatenate([c[:, 1] for c in detections.values()])
    a, b = pixel_to_world(px, py, window, width, height)
    return (a.min() - margin_m, a.max() + margin_m,
            b.min() - margin_m, b.max() + margin_m)


def corners_to_world(corners_px, window, width, height, up_axis, up_sign,
                     scene, start_height=5.0):
    """Lift subpixel image corners to 3D points on the scanned surface."""
    import open3d as o3d

    axis = UP_AXES[up_axis]
    others = [i for i in range(3) if i != axis]
    a, b = pixel_to_world(corners_px[:, 0], corners_px[:, 1], window, width, height)

    rays = np.zeros((len(a), 6), dtype=np.float32)
    rays[:, others[0]] = a
    rays[:, others[1]] = b
    rays[:, axis] = up_sign * start_height
    rays[:, 3 + axis] = -up_sign
    t_hit = scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()

    points = np.zeros((len(a), 3), dtype=np.float64)
    points[:, others[0]] = a
    points[:, others[1]] = b
    points[:, axis] = up_sign * start_height - up_sign * t_hit
    return points, np.isfinite(t_hit)


def measure_board(points_by_tag):
    """Edge lengths and centre-to-centre pitches, for the print cross-check.

    This is an *independent* accuracy check on the scan: the board's real tag
    size and pitch were calipered in Phase 1.3, so a systematic disagreement
    here is Polycam's scale error, which `mesh_align coarse`'s `s` should then
    come back as roughly the reciprocal of.
    """
    out = {'tag_edge_mm': {}, 'tag_centers': {}, 'center_distances_mm': {}}
    for tag_id, pts in sorted(points_by_tag.items()):
        edges = [float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])) * 1000.0
                 for i in range(4)]
        out['tag_edge_mm'][tag_id] = edges
        out['tag_centers'][tag_id] = pts.mean(axis=0).tolist()
    ids = sorted(points_by_tag)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            d = np.linalg.norm(np.asarray(out['tag_centers'][a]) -
                               np.asarray(out['tag_centers'][b]))
            out['center_distances_mm'][f'{a}-{b}'] = float(d) * 1000.0
    return out


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mesh', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--texture', default=None,
                        help='Texture image path; defaults to the one the OBJ/MTL references.')
    parser.add_argument('--up-axis', default='y', choices=['x', 'y', 'z'])
    parser.add_argument('--up-sign', type=float, default=1.0, choices=[1.0, -1.0])
    parser.add_argument('--expect-tag-ids', type=int, nargs='*', default=[10, 11, 12, 13])
    parser.add_argument('--coarse-size', type=int, default=2000,
                        help='Pixels across the first, whole-tabletop pass.')
    parser.add_argument('--refine-size', type=int, default=1200,
                        help='Pixels across the second, board-only pass. A '
                             'resolution sweep on this project\'s scan (2026-10-11) '
                             'showed the recovered board geometry converges by '
                             '~900 px (~0.28 mm/px) and does not improve beyond it '
                             '-- the limit is the scan\'s own texture, not sampling.')
    parser.add_argument('--window', type=float, nargs=4, default=None,
                        metavar=('A0', 'A1', 'B0', 'B1'),
                        help='World window for the coarse pass over the two '
                             'non-up axes; defaults to the mesh bounding box.')
    parser.add_argument('--debug-dir', default=None,
                        help='Write the orthophotos + a detection overlay here.')
    return parser.parse_args()


def main():
    args = parse_args()
    import cv2
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(args.mesh, True)
    if len(mesh.textures) == 0:
        raise SystemExit(f"{args.mesh} has no texture; this step needs one.")
    texture = np.asarray(mesh.textures[0])
    if args.texture:
        texture = np.asarray(o3d.io.read_image(args.texture))

    mesh_data = {'texture': texture,
                 'triangle_uvs': np.asarray(mesh.triangle_uvs),
                 'triangles': np.asarray(mesh.triangles)}

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    verts = np.asarray(mesh.vertices)
    axis = UP_AXES[args.up_axis]
    others = [i for i in range(3) if i != axis]
    start_height = float(np.abs(verts[:, axis]).max() * 2.0 + 1.0)

    if args.window is not None:
        window = tuple(args.window)
    else:
        window = (verts[:, others[0]].min(), verts[:, others[0]].max(),
                  verts[:, others[1]].min(), verts[:, others[1]].max())

    def render(win, size):
        span_a, span_b = win[1] - win[0], win[3] - win[2]
        if span_a >= span_b:
            w, h = size, max(1, int(round(size * span_b / span_a)))
        else:
            h, w = size, max(1, int(round(size * span_a / span_b)))
        img, hts = render_orthophoto(scene, mesh_data, win, w, h,
                                     args.up_axis, args.up_sign, start_height)
        return img, hts, w, h

    print(f"coarse pass over window {tuple(round(v, 3) for v in window)}")
    image, _, width, height = render(window, args.coarse_size)
    detections = detect_tags(image)
    print(f"  {width}x{height} px, {(window[1]-window[0])/width*1000:.2f} mm/px, "
          f"detected tags {sorted(detections)}")
    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(args.debug_dir, 'orthophoto_coarse.png'),
                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not detections:
        raise SystemExit("No tags detected in the coarse pass -- check --window/--up-axis.")

    window = tag_window(detections, window, width, height)
    print(f"refine pass over window {tuple(round(v, 3) for v in window)}")
    image, _, width, height = render(window, args.refine_size)
    mm_per_px = (window[1] - window[0]) / width * 1000.0
    detections = detect_tags(image)
    print(f"  {width}x{height} px, {mm_per_px:.3f} mm/px, "
          f"detected tags {sorted(detections)}")

    missing = sorted(set(args.expect_tag_ids) - set(detections))
    if missing:
        raise SystemExit(f"Expected tags {args.expect_tag_ids}, missing {missing}. "
                         f"Fall back to pick_board_corners.py for this scan.")
    extra = sorted(set(detections) - set(args.expect_tag_ids))
    if extra:
        print(f"  WARNING: ignoring unexpected tag ids {extra}")

    tag_ids = sorted(args.expect_tag_ids)
    points_by_tag = {}
    for tag_id in tag_ids:
        pts, ok = corners_to_world(detections[tag_id], window, width, height,
                                   args.up_axis, args.up_sign, scene, start_height)
        if not ok.all():
            raise SystemExit(f"Tag {tag_id}: {int((~ok).sum())} corner ray(s) missed "
                             f"the mesh -- the board is torn there; hand-pick instead.")
        points_by_tag[tag_id] = pts

    stats = measure_board(points_by_tag)
    print("\nboard geometry measured in the scan (independent scale check):")
    for tag_id in tag_ids:
        e = stats['tag_edge_mm'][tag_id]
        print(f"  tag {tag_id}: edges {' '.join(f'{v:.1f}' for v in e)} mm "
              f"(mean {np.mean(e):.1f})")
    for k, v in stats['center_distances_mm'].items():
        print(f"  centre distance {k}: {v:.1f} mm")

    if args.debug_dir:
        overlay = image.copy()
        ids = np.array([[t] for t in tag_ids])
        corners = [detections[t].reshape(1, 4, 2).astype(np.float32) for t in tag_ids]
        cv2.aruco.drawDetectedMarkers(overlay, corners, ids)
        cv2.imwrite(os.path.join(args.debug_dir, 'orthophoto_board_detected.png'),
                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"\nwrote debug images to {args.debug_dir}")

    payload = {
        'mesh': args.mesh,
        'tag_ids': tag_ids,
        'groups': [points_by_tag[t].tolist() for t in tag_ids],
        '_source': 'detect_board_corners_3d.py (ArUco on a raycast orthophoto)',
        '_tag_ids_note': (
            'Tag ids come from the decoded tag36h11 payload, not from reading '
            'printed labels off the scan texture, and not from '
            "match_tag_groups_to_world's mirror-ambiguous distance search. A "
            '36h11 code does not decode when mirrored, so a clean 4-of-4 decode '
            'is positive evidence the orthophoto is not reflected.'),
        '_measurements': stats,
        '_mm_per_px': mm_per_px,
        '_detection': {
            'expected_tag_ids': sorted(args.expect_tag_ids),
            'detected_tag_ids': sorted(detections),
            'note': ('Tags are listed as actually decoded. If this is a subset of the '
                     'board, the missing tag was unreadable in this scan and was '
                     'deliberately excluded rather than force-decoded -- raising ArUco\'s '
                     'error-correction rate until a torn tag "decodes" also invents false '
                     'IDs, and a wrong ID is precisely what produces a mirrored '
                     'registration.'),
        },
    }
    with open(args.output, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {args.output}: {len(tag_ids)} tags x 4 corners, ids {tag_ids}")


if __name__ == '__main__':
    main()
