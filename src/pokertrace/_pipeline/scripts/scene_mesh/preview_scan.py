"""Headless multi-view preview render of a scanned mesh (plan Phase 8.1 check).

Why this exists: Phase 8.6's mirror-flip acceptance check needs the scan to
contain at least one **camera-on-a-pole** landmark (it is the only signal that
can detect a reflected registration -- Step 6A/6B's residuals are structurally
blind to it, see `_plans/2026-10-05_uiuc_lab_rebuild_and_c10_capture.md`). It is
much cheaper to confirm that landmark is in the scan *before* hand-picking 16
board corners than to discover it missing at 8.6. The same render also shows
whether the board's four tags survived the scan well enough to pick, and which
corner carries the black orientation triangle that identifies tag 10.

Renders without a GUI/display: the mesh's own vertices are projected
orthographically and drawn back-to-front with matplotlib (painter's algorithm),
colored by a texture bake. This deliberately avoids Open3D's offscreen
renderer, which needs EGL/GL context that is not reliably available here, and
it mirrors what `pick_board_corners.py` actually shows you in the picker window
(colored vertices, not a smooth textured surface) so the preview and the picker
agree.

Usage:
    python3 scripts/scene_mesh/preview_scan.py \\
        --mesh data/meshes/<scan>/<scan>.obj \\
        --output logs/<date>/scan_preview.png
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pick_board_corners import bake_texture_to_vertex_colors  # noqa: E402

AXES = {'x': np.array([1.0, 0.0, 0.0]),
        'y': np.array([0.0, 1.0, 0.0]),
        'z': np.array([0.0, 0.0, 1.0])}


def view_basis(up, azimuth_deg, elevation_deg):
    """Right-handed (right, up, view_dir) basis for an orthographic camera.

    `view_dir` points from the scene *toward* the camera, so a larger
    projection onto it means nearer to the viewer -- that is what
    `project_orthographic` sorts on for the painter's algorithm.

    Elevation is measured from the horizontal plane (the plane normal to
    `up`): +90 deg looks straight down the `up` axis at the scene from above.
    """
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    # Any vector not parallel to `up` works to seed the horizontal basis.
    seed = AXES['x'] if abs(up[0]) < 0.9 else AXES['y']
    e1 = np.cross(up, seed)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)

    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)
    view_dir = np.cos(el) * (np.cos(az) * e1 + np.sin(az) * e2) + np.sin(el) * up
    view_dir /= np.linalg.norm(view_dir)

    right = np.cross(up, view_dir)
    norm = np.linalg.norm(right)
    if norm < 1e-9:  # looking straight along `up`; pick any consistent right
        right = e1.copy()
    else:
        right = right / norm
    screen_up = np.cross(view_dir, right)
    return right, screen_up, view_dir


def project_orthographic(points, up, azimuth_deg, elevation_deg):
    """Project Nx3 world points to (Nx2 screen coords, N depths).

    Depth increases toward the viewer, so `np.argsort(depth)` gives
    back-to-front draw order.
    """
    points = np.asarray(points, dtype=np.float64)
    right, screen_up, view_dir = view_basis(up, azimuth_deg, elevation_deg)
    xy = np.stack([points @ right, points @ screen_up], axis=1)
    depth = points @ view_dir
    return xy, depth


def render_views(points, colors, views, up, point_size=0.6, dpi=160, title=None,
                 output=None):
    """Draw each (label, azimuth, elevation) view into one tiled figure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(views)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 5.0 * rows), dpi=dpi)
    axes = np.atleast_1d(axes).reshape(-1)

    for ax, (label, az, el) in zip(axes, views):
        xy, depth = project_orthographic(points, up, az, el)
        order = np.argsort(depth)
        ax.scatter(xy[order, 0], xy[order, 1], c=colors[order], s=point_size,
                   marker='.', linewidths=0)
        ax.set_aspect('equal')
        ax.set_facecolor('black')
        ax.set_title(f"{label}  (az={az:g}, el={el:g})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis('off')

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if output:
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        fig.savefig(output, facecolor='white')
        plt.close(fig)
    return fig


DEFAULT_VIEWS = [('top-down', 0, 89),
                 ('oblique A', 0, 45),
                 ('oblique B', 90, 45),
                 ('oblique C', 180, 45),
                 ('oblique D', 270, 45),
                 ('low angle', 45, 15)]


def crop_bbox(points, colors, bbox):
    """Keep only points inside an axis-aligned world bbox (x0 x1 y0 y1 z0 z1).

    Any bound may be given as NaN to leave that side unbounded, which is how
    the CLI expresses "crop in x and z but keep the full height".
    """
    points = np.asarray(points, dtype=np.float64)
    x0, x1, y0, y1, z0, z1 = bbox
    lo = np.array([x0, y0, z0], dtype=np.float64)
    hi = np.array([x1, y1, z1], dtype=np.float64)
    lo = np.where(np.isnan(lo), -np.inf, lo)
    hi = np.where(np.isnan(hi), np.inf, hi)
    keep = np.all((points >= lo) & (points <= hi), axis=1)
    return points[keep], np.asarray(colors)[keep], keep


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mesh', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--up', default='y', choices=['x', '-x', 'y', '-y', 'z', '-z'],
                        help="World axis pointing up. Polycam OBJ exports are Y-up; "
                             "confirmed +y for this project's scans by checking which "
                             "side of the dominant horizontal plane the object dome "
                             "and the camera poles sit on. If the render looks like "
                             "a table with its legs in the air, flip this.")
    parser.add_argument('--bbox', type=float, nargs=6, default=None,
                        metavar=('X0', 'X1', 'Y0', 'Y1', 'Z0', 'Z1'),
                        help='Optional world-space crop. Use nan for an unbounded side.')
    parser.add_argument('--views', default='all', choices=['all', 'top'],
                        help="'top' renders only the top-down view (useful with "
                             "--bbox for reading the tag board).")
    parser.add_argument('--gamma', type=float, default=0.7,
                        help='Color gamma; <1 brightens. Polycam scans of a dark '
                             'tabletop render almost black at gamma 1.')
    parser.add_argument('--point-size', type=float, default=2.0)
    parser.add_argument('--dpi', type=int, default=160)
    return parser.parse_args()


def main():
    args = parse_args()
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(args.mesh, enable_post_processing=True)
    points = np.asarray(mesh.vertices)
    if len(points) == 0:
        raise SystemExit(f"No vertices read from {args.mesh}")

    if mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors)
    else:
        baked = bake_texture_to_vertex_colors(mesh)
        colors = baked if baked is not None else np.full((len(points), 3), 0.7)
    colors = np.clip(colors, 0.0, 1.0)

    sign = -1.0 if args.up.startswith('-') else 1.0
    up = sign * AXES[args.up[-1]]

    print(f"{len(points)} vertices, bbox extent {np.ptp(points, axis=0).round(3)} m, "
          f"up axis {args.up}")
    if args.bbox is not None:
        points, colors, keep = crop_bbox(points, colors, args.bbox)
        print(f"cropped to {keep.sum()} vertices")
        if len(points) == 0:
            raise SystemExit("Crop removed every vertex -- check --bbox.")

    colors = np.clip(colors, 0.0, 1.0) ** args.gamma
    views = DEFAULT_VIEWS if args.views == 'all' else DEFAULT_VIEWS[:1]
    centered = points - points.mean(axis=0)
    render_views(centered, colors, views, up,
                 point_size=args.point_size, dpi=args.dpi,
                 title=os.path.basename(args.mesh), output=args.output)
    print(f"Wrote {args.output}")


if __name__ == '__main__':
    main()
