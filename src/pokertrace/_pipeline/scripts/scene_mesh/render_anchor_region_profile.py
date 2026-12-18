"""QC render for the Step 3 anchor region: a *side* view (height above the
fitted table plane vs. one in-plane axis) of every triangle, coloured the same
way `visualize_step4_markup_threejs.build_face_colors` colours them -- so
"does the anchor region stay at the table or climb up the object?" is answerable
from a static PNG, quantitatively, without spinning an interactive viewer.

Added 2026-09-03 while root-causing the reported "anchor region expanded from
the table surface all the way up above the tentacles". A top-down render (the
only one this pipeline had) cannot show that symptom at all -- height is the
collapsed axis. Accepts several (mesh, anchor_region) pairs and renders them as
side-by-side panels, which is how the before/after of that fix was verified.

Matplotlib, not an Open3D render: this needs a truthful height axis with tick
labels and a shared scale across panels, not a perspective view.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from matplotlib.collections import PolyCollection

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'sparse_tracking'))
import visualize_step4_markup_threejs as vis


def plane_frame(plane_point, plane_normal):
    """(plane_point, unit up normal, u_axis, v_axis) -- an orthonormal frame
    whose third axis is the table-plane normal, so heights are exact."""
    plane_point = np.asarray(plane_point, dtype=np.float64)
    up = np.asarray(plane_normal, dtype=np.float64)
    up = up / np.linalg.norm(up)
    seed = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(seed, up)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    u = seed - np.dot(seed, up) * up
    u /= np.linalg.norm(u)
    v = np.cross(up, u)
    return plane_point, up, u, v


def face_side_polygons(vertices, triangles, plane_point, plane_normal, azimuth_deg=0.0):
    """Per-triangle (3,2) polygons in a side-view frame: x = an in-plane
    direction rotated `azimuth_deg` about the plane normal, y = height above the
    plane. Returns (polygons (F,3,2), per-triangle max height)."""
    plane_point, up, u, v = plane_frame(plane_point, plane_normal)
    theta = np.radians(azimuth_deg)
    horizontal = np.cos(theta) * u + np.sin(theta) * v
    rel = np.asarray(vertices, dtype=np.float64) - plane_point
    x = rel @ horizontal
    h = rel @ up
    triangles = np.asarray(triangles)
    polys = np.stack([x[triangles], h[triangles]], axis=-1)
    return polys, h[triangles].max(axis=1)


def render_panels(panels, output_path, azimuth_deg=0.0, title=None):
    """`panels` = list of dicts with keys `label`, `mesh`, `anchor_region`
    (file paths). One column per panel, shared height axis."""
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 6.0),
                              squeeze=False, sharey=True)
    for ax, panel in zip(axes[0], panels):
        mesh = o3d.io.read_triangle_mesh(panel['mesh'], enable_post_processing=True)
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        with open(panel['anchor_region']) as f:
            region = json.load(f)
        if region['n_vertices_total'] != len(vertices):
            raise ValueError(f"{panel['anchor_region']} was built against a mesh with "
                              f"{region['n_vertices_total']} vertices but {panel['mesh']} has "
                              f"{len(vertices)}")
        anchor_ids = np.array(sorted(int(i) for i in region['anchor_vertex_ids']), dtype=int)

        colors = vis.build_face_colors(triangles, anchor_ids, candidate_face_ids=[])
        polys, face_max_h = face_side_polygons(vertices, triangles, region['plane_point'],
                                                region['plane_normal'], azimuth_deg)

        is_anchor = np.array([tuple(c) != vis.BASE_COLOR for c in colors])
        # Draw the neutral body first, then anchor/partial faces on top, so the
        # marked region is never hidden behind the far side of the object.
        for mask, alpha, zorder in ((~is_anchor, 0.35, 1), (is_anchor, 0.95, 2)):
            if mask.any():
                ax.add_collection(PolyCollection(polys[mask], facecolors=colors[mask],
                                                  edgecolors='none', alpha=alpha,
                                                  zorder=zorder))

        _, up, _, _ = plane_frame(region['plane_point'], region['plane_normal'])
        anchor_vertex_h = (vertices[anchor_ids] - np.asarray(region['plane_point'])) @ up
        object_h = face_max_h.max()
        marked_h = face_max_h[is_anchor].max() if is_anchor.any() else 0.0
        ax.axhline(0.0, color='0.3', lw=1.0, ls='-')
        ax.axhline(marked_h, color=vis.ANCHOR_COLOR, lw=1.0, ls='--')
        ax.set_xlim(polys[..., 0].min(), polys[..., 0].max())
        ax.set_ylim(min(-0.005, polys[..., 1].min()), object_h * 1.08)
        ax.set_xlabel('in-plane axis (m)')
        ax.set_title(f"{panel['label']}\n"
                     f"marked faces reach {marked_h * 1000:.1f} mm of the object's "
                     f"{object_h * 1000:.1f} mm height\n"
                     f"{len(anchor_ids)} anchor vertices, highest at "
                     f"{anchor_vertex_h.max() * 1000:.1f} mm", fontsize=10)
        ax.set_aspect('equal')
    axes[0][0].set_ylabel('height above fitted table plane (m)')
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    print(f"Wrote {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Side-view render of the Step 3 anchor region (height above the fitted "
                    "table plane), one panel per (mesh, anchor_region) pair.")
    default_dir = os.path.join('data', 'meshes', '20260819_GingerBreadOctopus_01')
    parser.add_argument('--panel', action='append', nargs=3,
                         metavar=('LABEL', 'MESH', 'ANCHOR_REGION'), default=None,
                         help="Repeatable. Defaults to the current pipeline output alone.")
    parser.add_argument('--azimuth-deg', type=float, default=0.0,
                         help="Rotate the in-plane view direction about the table normal.")
    parser.add_argument('--title', default=None)
    parser.add_argument('--output', default=os.path.join(
        'logs', '20260903', 'anchor_region_side_profile.png'))
    args = parser.parse_args()
    if not args.panel:
        args.panel = [['current', os.path.join(default_dir, 'plush_template_world.obj'),
                       os.path.join(default_dir, 'anchor_region.json')]]
    return args


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    panels = [{'label': label, 'mesh': mesh, 'anchor_region': region}
              for label, mesh, region in args.panel]
    render_panels(panels, args.output, azimuth_deg=args.azimuth_deg, title=args.title)


if __name__ == '__main__':
    main()
