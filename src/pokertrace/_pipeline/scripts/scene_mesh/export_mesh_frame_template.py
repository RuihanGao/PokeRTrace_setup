"""Write the SCAN-frame (mesh-frame) copy of a world-frame template.

`dataset_export.py --mesh` re-applies `--mesh-alignment` to whatever mesh it is handed, so it
must be given the template in SCAN coordinates. Passing `plush_template_world.obj` there
double-transforms it -- Known Issue 11, which a snap-plausibility guard once caught as a
465 mm median snap against a 100 mm limit.

This applies `invert_similarity` of the alignment to the `v` lines and copies every other
line through untouched, so `f` / `vn` / `vt` and the material references survive. Vertex
normals are direction vectors, not points, so they are rotated but NOT translated or scaled;
getting that wrong leaves a mesh whose shading is subtly inside-out.

    python3 scripts/scene_mesh/export_mesh_frame_template.py \
        --world-mesh data/meshes/<DIR>/plush_template_world.obj \
        --mesh-alignment mesh_alignment_<DATE>.json \
        --output data/meshes/<DIR>/plush_template_meshframe.obj
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from mesh_align import apply_similarity, invert_similarity  # noqa: E402


def transform_obj_lines(lines, s, R, t):
    """Yield `lines` with every `v ` transformed by the similarity (s, R, t) and every `vn `
    rotated by R alone. All other lines pass through byte-identical."""
    for line in lines:
        if line.startswith('v '):
            parts = line.split()
            p = np.array([[float(parts[1]), float(parts[2]), float(parts[3])]])
            q = apply_similarity(p, s, R, t)[0]
            rest = ' '.join(parts[4:])
            yield f'v {q[0]:.9f} {q[1]:.9f} {q[2]:.9f}' + (f' {rest}' if rest else '') + '\n'
        elif line.startswith('vn '):
            parts = line.split()
            d = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            d = R @ d
            norm = np.linalg.norm(d)
            if norm > 0:
                d = d / norm
            yield f'vn {d[0]:.9f} {d[1]:.9f} {d[2]:.9f}\n'
        else:
            yield line


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world-mesh', required=True)
    ap.add_argument('--mesh-alignment', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    d = json.load(open(args.mesh_alignment))
    s_inv, R_inv, t_inv = invert_similarity(d['s'], np.asarray(d['R']),
                                            np.asarray(d['t']).ravel())

    with open(args.world_mesh) as fh:
        lines = fh.readlines()
    out = list(transform_obj_lines(lines, s_inv, R_inv, t_inv))
    with open(args.output, 'w') as fh:
        fh.writelines(out)

    nv = sum(1 for l in out if l.startswith('v '))
    nf = sum(1 for l in out if l.startswith('f '))
    print(f'Wrote {args.output}: {nv} vertices, {nf} faces '
          f'(applied inverse similarity s={s_inv:.6f})')

    # Round-trip proof, printed rather than asserted silently: re-applying the forward
    # similarity must return the original world vertices.
    world = np.array([[float(x) for x in l.split()[1:4]] for l in lines if l.startswith('v ')])
    back = apply_similarity(
        np.array([[float(x) for x in l.split()[1:4]] for l in out if l.startswith('v ')]),
        d['s'], np.asarray(d['R']), np.asarray(d['t']).ravel())
    err = np.abs(back - world).max() * 1000
    print(f'Round-trip max error: {err:.6f} mm')


if __name__ == '__main__':
    main()
