"""Reusable mesh-import layer (plan Track B, B2): load a mesh, decimate it, transform
it into the world frame, and hand it to matplotlib -- the same four steps regardless
of whether the mesh is the rig's own CAD (B3) or a PolyCam scan of a real object (B5,
Phase 3). No hardware, no scan dependency; every function is pure numpy/Open3D.
"""
import numpy as np
import open3d as o3d


def load_mesh_m(path):
    """Load a mesh file, returning (vertices_m (N,3) float64, triangles (M,3) int64).

    STL files (3D-printing convention, e.g. `3Dprinting/*.stl`) are assumed authored
    in millimetres and are converted to metres. OBJ/PLY files (this repo's scan-export
    convention, e.g. PolyCam) are assumed already metric and are passed through
    unscaled -- dividing an already-metric scan by 1000 would shrink a real object to
    millimetre scale silently.
    """
    mesh = o3d.io.read_triangle_mesh(path)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        raise ValueError(f"failed to load any geometry from {path}")
    if path.lower().endswith('.stl'):
        verts = verts / 1000.0
    return verts, tris


def decimate(verts, tris, max_tris):
    """Reduce triangle count to at most max_tris via quadric decimation. No-op (same
    arrays back) if already at or below max_tris -- decimation should never be able
    to increase triangle count."""
    if len(tris) <= max_tris:
        return verts, tris
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(tris)
    simplified = mesh.simplify_quadric_decimation(target_number_of_triangles=max_tris)
    dec_verts = np.asarray(simplified.vertices, dtype=np.float64)
    dec_tris = np.asarray(simplified.triangles, dtype=np.int64)
    return dec_verts, dec_tris


def transform_mesh(verts, R, t):
    """Apply p' = R @ p + t to every vertex. `verts` is (N,3); returns (N,3)."""
    return verts @ R.T + t


def mesh_to_poly3d(verts, tris):
    """Return an (M,3,3) array of per-triangle vertex coordinates -- the format
    mpl_toolkits.mplot3d.art3d.Poly3DCollection expects as its `verts` argument."""
    return verts[tris]
