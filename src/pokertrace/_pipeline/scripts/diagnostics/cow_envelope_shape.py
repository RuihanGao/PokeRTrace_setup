"""Stage 7's envelope arm reduces the object's footprint to ONE RADIUS, and that fails on an
elongated object.

Cow take 3 FAILED `contact points inside the object envelope` at 81.4 % (bar 95 %), on the
RADIUS arm: contact radius p95 58.4 mm against the object's p95 footprint radius of 53.96 mm.
Height was fine (45.7-64.2 mm inside an object spanning 0-79.1 mm).

But the same audit reports `contact points within 60 mm of the template` at **100 %, median
8.4 mm, max 15.3 mm**. A point 15 mm from the template SURFACE cannot be outside the object in
any useful sense. Two arms of one audit disagreeing about the same points is the signature of
a measure, not of data.

The envelope is `height in range AND radius <= p95 radius from the footprint centroid`. That
describes a disc. The template's footprint measures **117 x 74 mm, aspect 1.57:1** (wider than
the operator's 120 x 53 mm body ruler because the template includes the legs), so
centroid-to-end is ~58 mm while centroid-to-flank is ~37 mm. A single 54 mm radius is
simultaneously too permissive across the flanks and too strict along the body, and a poke
toward the head or tail exceeds it while sitting squarely on the animal. Takes 1 and 2 passed
(100 %, 99.8 %) only because their pokes sat nearer the middle -- their contact radius p95 was
43.4 and 50.9 mm against take 3's 58.4 mm. **An aspect ratio of only 1.57:1 is enough to break
it, so this is not an exotic-shape problem.**

This replaces the disc with the thing it was standing in for: the actual footprint POLYGON
(convex hull of the template's vertices projected onto the table plane). Same height arm,
same points, shape-aware containment.

Same family as CLAUDE.md Known Issue 29, where `trimmed_extent`'s principal axes are
degenerate on a square footprint: a shape assumption baked into a measure that is then
reported as a property of the object.
"""
import json
import os
import sys

import numpy as np
import open3d as o3d
from matplotlib.path import Path as MplPath

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.append(os.path.join(ROOT, 'scripts', 'capture_gates'))

TABLE_PLANE = os.path.join(HERE, 'cow_table_plane.json')
TAKES = {
    'take1': 'Cow_poke_v1_take1',
    'take2': 'Cow_poke_v1_take2',
    'take3': 'Cow_poke_v1_take3',
}


def basis(n):
    a = np.array([1.0, 0, 0])
    if abs(n @ a) > 0.9:
        a = np.array([0, 1.0, 0])
    u = np.cross(n, a); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def main():
    plane = json.load(open(TABLE_PLANE))
    n = np.asarray(plane['normal'], float)
    d = float(plane['d'])
    u, v = basis(n)

    out = {}
    for label, pkgname in TAKES.items():
        pkg = os.path.join(ROOT, 'data', 'packages', pkgname)
        mesh = o3d.io.read_triangle_mesh(os.path.join(pkg, 'scene',
                                                      'plush_template_world.obj'))
        tv = np.asarray(mesh.vertices)
        th = tv @ n + d
        tp = np.stack([(tv - np.outer(th, n)) @ u, (tv - np.outer(th, n)) @ v], axis=1)
        hull = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(np.c_[tp, np.zeros(len(tp))]))
        idx = hull.compute_convex_hull()[1] if False else None  # not needed; use 2D hull
        from scipy.spatial import ConvexHull
        h = ConvexHull(tp)
        poly = MplPath(tp[h.vertices])
        centroid = tp.mean(axis=0)
        r_t = np.linalg.norm(tp - centroid, axis=1) * 1000
        extent = (tp.max(axis=0) - tp.min(axis=0)) * 1000

        rows = json.load(open(os.path.join(pkg, 'rig', 'contact_points.json'))) \
            if os.path.exists(os.path.join(pkg, 'rig', 'contact_points.json')) else None
        # contact points come from the dataset the package was built from
        sess = {'take1': 'Cow_poke_20261121_take1', 'take2': 'Cow_poke_20261121_take2',
                'take3': 'Cow_poke_20261121_take3'}[label]
        frames = json.load(open(os.path.join(
            ROOT, 'scripts', 'rig_tracking', 'data', sess, 'dataset.json')))['frames']
        pts = np.array([f['contact_point_raw'] for f in frames
                        if f.get('contact_flag') and f.get('contact_point_raw')], float)
        ph = pts @ n + d
        pp = np.stack([(pts - np.outer(ph, n)) @ u, (pts - np.outer(ph, n)) @ v], axis=1)
        r_c = np.linalg.norm(pp - centroid, axis=1) * 1000

        r95 = float(np.percentile(r_t, 95))
        in_disc = float((r_c <= r95).mean())
        in_poly = float(poly.contains_points(pp).mean())
        h_ok = ((ph * 1000 >= th.min() * 1000) & (ph * 1000 <= th.max() * 1000))
        print(f'\n=== {label} ===   {len(pts)} contact points')
        print(f'  template footprint: {extent[0]:.0f} x {extent[1]:.0f} mm, '
              f'aspect {max(extent)/min(extent):.2f}:1, p95 radius {r95:.1f} mm')
        print(f'  contact radius p95 {np.percentile(r_c,95):.1f} mm')
        print(f'  inside the DISC  (radius <= p95)      : {100*in_disc:5.1f} %')
        print(f'  inside the POLYGON (actual footprint) : {100*in_poly:5.1f} %')
        print(f'  height inside the object range        : {100*h_ok.mean():5.1f} %')
        print(f'  disc arm AND height                   : {100*((r_c<=r95)&h_ok).mean():5.1f} %'
              '   <- what the audit scores')
        print(f'  polygon arm AND height                : '
              f'{100*(poly.contains_points(pp)&h_ok).mean():5.1f} %   <- shape-aware')
        out[label] = {'n': int(len(pts)),
                      'footprint_mm': [round(float(x), 1) for x in extent],
                      'aspect': round(float(max(extent) / min(extent)), 2),
                      'p95_radius_mm': round(r95, 1),
                      'inside_disc': round(in_disc, 4),
                      'inside_polygon': round(in_poly, 4),
                      'disc_and_height': round(float(((r_c <= r95) & h_ok).mean()), 4),
                      'polygon_and_height': round(
                          float((poly.contains_points(pp) & h_ok).mean()), 4)}

    print('\n' + '-' * 76)
    print('if the polygon arm passes where the disc arm fails, the ENVELOPE SHAPE is the')
    print('defect, not the contact data -- and the audit already says so itself, by scoring')
    print('"within 60 mm of the template" at 100 % on the same points.')
    with open(os.path.join(HERE, 'cow_envelope_shape.json'), 'w') as fh:
        json.dump(out, fh, indent=2)
    print('wrote cow_envelope_shape.json')


if __name__ == '__main__':
    main()
