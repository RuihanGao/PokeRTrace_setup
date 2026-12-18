"""Step 4: sample 300-500 candidate surface points on `plush_template_world.obj`,
restricted to the observed surface (never Step 2's synthesized bottom cap, and
never a face that even touches a synthesized vertex -- see `eligible_faces`).

Each candidate is tied to the canonical mesh surface, not a raw XYZ, per the
source spec's "Canonical sparse point representation"
(`_doc/plush_segmentation_infilling_sparse_tracking_plan.md`):
`point_id, face_id, barycentric[3], xyz_rest_world[3]`.

Sampling method: area-weighted random points on eligible faces, oversampled by
`--oversample-factor`, then greedy farthest-point sampling (Euclidean, in 3D --
this mesh has no long thin geodesic detours where that would diverge much from
true geodesic distance) down to `--num-points`. FPS gives good spatial coverage
without the tuning (radius search) that true Poisson-disk sampling needs.

Output: `tracking/sample_points.h5` with datasets `point_id, face_id,
barycentric, xyz_rest_world, observed_surface` (the last is per-candidate,
always True by construction -- stored anyway per the source spec's schema and
checked by the test).
"""
import argparse
import os

import h5py
import numpy as np
import open3d as o3d


def compute_face_areas(vertices, triangles):
    """Triangle area for every row of `triangles`, via the cross-product formula."""
    vertices = np.asarray(vertices)
    triangles = np.asarray(triangles)
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def eligible_faces(triangles, observed_surface):
    """Boolean mask over `triangles`: True iff all 3 of its vertices are
    observed (`observed_surface[v] == True`) -- a face that merely touches one
    synthesized vertex is excluded, not just faces made entirely of them, so
    no candidate point can land right on the synthesized-cap boundary."""
    triangles = np.asarray(triangles)
    observed_surface = np.asarray(observed_surface, dtype=bool)
    return observed_surface[triangles].all(axis=1)


def sample_points_on_faces(vertices, triangles, face_ids, rng, n):
    """Area-weighted random sample of `n` points on the faces in `face_ids`
    (indices into `triangles`). Returns `(sampled_face_ids, barycentric[n,3],
    xyz[n,3])`."""
    vertices = np.asarray(vertices)
    triangles = np.asarray(triangles)
    areas = compute_face_areas(vertices, triangles[face_ids])
    probs = areas / areas.sum()
    chosen = rng.choice(len(face_ids), size=n, p=probs)
    sampled_face_ids = face_ids[chosen]

    u = rng.uniform(0.0, 1.0, size=n)
    v = rng.uniform(0.0, 1.0, size=n)
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    barycentric = np.stack([1.0 - u - v, u, v], axis=1)

    tri = triangles[sampled_face_ids]
    a = vertices[tri[:, 0]]
    b = vertices[tri[:, 1]]
    c = vertices[tri[:, 2]]
    xyz = (barycentric[:, 0:1] * a + barycentric[:, 1:2] * b + barycentric[:, 2:3] * c)
    return sampled_face_ids, barycentric, xyz


def farthest_point_sampling(points, n_samples, rng, start_index=None):
    """Greedy farthest-point sampling: returns `n_samples` row-indices into
    `points`, starting from `start_index` (random if None) and repeatedly
    picking whichever remaining point is farthest (max of the min-distance to
    every already-picked point)."""
    points = np.asarray(points)
    n = len(points)
    n_samples = min(n_samples, n)
    if start_index is None:
        start_index = int(rng.integers(n))

    selected = np.empty(n_samples, dtype=int)
    selected[0] = start_index
    min_dist = np.linalg.norm(points - points[start_index], axis=1)
    for i in range(1, n_samples):
        next_index = int(np.argmax(min_dist))
        selected[i] = next_index
        dist_to_new = np.linalg.norm(points - points[next_index], axis=1)
        min_dist = np.minimum(min_dist, dist_to_new)
    return selected


def sample_candidates(vertices, triangles, observed_surface, n_points=400,
                       oversample_factor=50, rng=None):
    """End-to-end Step 4 sampling. Returns a dict of arrays: `point_id,
    face_id, barycentric, xyz_rest_world, observed_surface` (length
    `min(n_points, n_points * oversample_factor eligible-face draws)`)."""
    rng = rng or np.random.default_rng(0)
    triangles = np.asarray(triangles)
    face_ids = np.where(eligible_faces(triangles, observed_surface))[0]
    if len(face_ids) == 0:
        raise ValueError("no eligible (fully-observed) faces to sample from")

    n_pool = max(n_points * oversample_factor, n_points)
    pool_face_ids, pool_barycentric, pool_xyz = sample_points_on_faces(
        vertices, triangles, face_ids, rng, n_pool)

    picked = farthest_point_sampling(pool_xyz, n_points, rng)
    return {
        'point_id': np.arange(len(picked)),
        'face_id': pool_face_ids[picked],
        'barycentric': pool_barycentric[picked],
        'xyz_rest_world': pool_xyz[picked],
        'observed_surface': np.ones(len(picked), dtype=bool),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 4: sample candidate surface points on plush_template_world.obj.")
    default_dir = os.path.join('data', 'meshes', '20260819_GingerBreadOctopus_01')
    parser.add_argument('--mesh', default=os.path.join(default_dir, 'plush_template_world.obj'))
    parser.add_argument('--observed-surface', default=None,
                         help="Defaults to <mesh without extension>_observed_surface.npy "
                              "(Step 2's sidecar mask).")
    parser.add_argument('--num-points', type=int, default=400,
                         help="Target candidate count (source spec asks for 300-500).")
    parser.add_argument('--oversample-factor', type=int, default=50,
                         help="Size of the area-weighted random pool per requested point, "
                              "before farthest-point sampling thins it down.")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default=os.path.join('tracking', 'sample_points.h5'))
    return parser.parse_args()


def main():
    args = parse_args()
    observed_surface_path = args.observed_surface or (
        os.path.splitext(args.mesh)[0] + '_observed_surface.npy')

    mesh = o3d.io.read_triangle_mesh(args.mesh, enable_post_processing=True)
    if len(mesh.vertices) == 0:
        raise ValueError(f"failed to load any geometry from {args.mesh}")
    observed_surface = np.load(observed_surface_path)
    if len(observed_surface) != len(mesh.vertices):
        raise ValueError(f"observed_surface has {len(observed_surface)} entries but {args.mesh} "
                          f"has {len(mesh.vertices)} vertices -- mismatched files?")

    rng = np.random.default_rng(args.seed)
    result = sample_candidates(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                                observed_surface, n_points=args.num_points,
                                oversample_factor=args.oversample_factor, rng=rng)
    print(f"Sampled {len(result['point_id'])} candidate points "
          f"({int(eligible_faces(mesh.triangles, observed_surface).sum())}/"
          f"{len(mesh.triangles)} faces eligible).")

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with h5py.File(args.output, 'w') as f:
        for key, value in result.items():
            f.create_dataset(key, data=value)
        f.attrs['mesh'] = args.mesh
        f.attrs['observed_surface'] = observed_surface_path
        f.attrs['num_points'] = args.num_points
        f.attrs['oversample_factor'] = args.oversample_factor
        f.attrs['seed'] = args.seed
    print(f"Wrote {args.output}")


if __name__ == '__main__':
    main()
