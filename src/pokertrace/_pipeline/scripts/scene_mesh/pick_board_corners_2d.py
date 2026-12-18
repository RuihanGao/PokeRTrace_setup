"""2D fallback for pick_board_corners.py (plan Phase 3 / Track C6): Open3D's
VisualizerWithEditing (3D point-picking) reported "No point has been picked" on
every click on this machine, even after zooming in on a large surface -- a
systemic miss, not a precision issue, consistent with Open3D's known HiDPI/
display-scaling click-coordinate bug in its raw OpenGL pixel-readback picker
(confirmed 2026-08-19: basic clicks on a big, unambiguous patch also failed).

This routes around it entirely: render the mesh top-down to a 2D image (reusing
mesh_align.render_top_down, already built for route (a)'s automated detection,
which failed on this scan for a different reason -- torn board texture, not
picking), let you click on that PLAIN 2D IMAGE via matplotlib (no 3D raycount
picking involved, so the HiDPI bug doesn't apply), then back-project each 2D
click into a 3D mesh point via ray-casting (mesh_align.backproject_pixel_via_raycast).

Usage:
    python3 pick_board_corners_2d.py --mesh path/to/scan.obj --num-tags 2 \\
        --output picked_corners.json

A matplotlib window opens showing the top-down render. Left-click each corner (4
per tag, one tag's corners in a row before the next tag); right-click undoes the
last click. Close the window when you've clicked num_tags*4 points. Use
matplotlib's own toolbar (magnifying glass icon) to zoom in first if the board is
small in the render -- zooming doesn't affect click accuracy here, unlike the 3D
picker.
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import mesh_align as ma


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mesh', required=True, type=str)
    parser.add_argument('--num-tags', required=True, type=int,
                         help='How many board tags you will pick corners for -- '
                              'used only to validate you clicked num_tags*4 points.')
    parser.add_argument('--image-size', default=2048, type=int)
    parser.add_argument('--output', required=True, type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    mesh = o3d.io.read_triangle_mesh(args.mesh, enable_post_processing=True)
    mesh.compute_vertex_normals()

    print("Rendering top-down...")
    rgb, camera_matrix, R_cam_world, t_cam_world = ma.render_top_down(
        mesh, image_size=args.image_size)
    raycasting_scene = ma.make_raycasting_scene(mesh)

    expected = args.num_tags * 4
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(rgb)
    ax.set_title(f"Click {expected} points: {args.num_tags} tag(s) x 4 corners each "
                 f"(one tag's 4 in a row). Zoom with the toolbar first if needed.")
    print(f"Click {expected} points total ({args.num_tags} tags x 4 corners, one "
          f"tag's 4 in a row). Right-click to undo. Close the window when done.")

    clicked = fig.ginput(n=expected, timeout=0, show_clicks=True)
    plt.close(fig)

    if len(clicked) != expected:
        raise SystemExit(f"Expected {expected} points, got {len(clicked)}. Re-run "
                          f"and click exactly that many, in groups of 4 per tag.")

    points_3d = []
    misses = []
    for i, (u, v) in enumerate(clicked):
        point = ma.backproject_pixel_via_raycast(
            raycasting_scene, u, v, camera_matrix, R_cam_world, t_cam_world)
        if point is None:
            misses.append(i)
            continue
        points_3d.append(point.tolist())

    if misses:
        raise SystemExit(f"{len(misses)} click(s) (indices {misses}) missed the mesh "
                          f"entirely (off-silhouette) -- re-run and click more centrally "
                          f"on the mesh surface.")

    groups = [points_3d[i:i + 4] for i in range(0, expected, 4)]
    with open(args.output, 'w') as f:
        json.dump({'mesh': args.mesh, 'groups': groups}, f, indent=2)
    print(f"Saved {args.num_tags} group(s) of 4 points to {args.output}")


if __name__ == '__main__':
    main()
