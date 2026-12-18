"""CAD-derived rig geometry (Phase 1, 2026-08-19 plan): extract the AprilTag mount's
radius/tilt/azimuth-spacing/axial-height/tag-side straight from `3Dprinting/*.stl`,
replacing the planning-level guesses baked into rig_geometry.py's DEFAULT_* constants.

Pure geometry, no hardware, no ROS. Pipeline: load_stl_mm -> segment_planar_patches
-> find_tag_pockets -> fit_tube_axis -> derive_rig_params. See F2/F2a/F2b in
_plans/2026-08-19_deformation_capture_pose_refinement_cad.md for the by-hand
reconnaissance this code is meant to reproduce, and test_cad_geometry.py for the
synthetic-mesh tests that pin the pipeline down independently of the real STLs.
"""
import itertools
import os
import struct

import numpy as np
from scipy.optimize import least_squares


def _orthonormal_basis(axis_dir):
    """Two unit vectors u, v spanning the plane perpendicular to unit `axis_dir`."""
    arbitrary = np.array([1.0, 0.0, 0.0]) if abs(axis_dir[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis_dir, arbitrary)
    u /= np.linalg.norm(u)
    v = np.cross(axis_dir, u)
    return u, v


def _read_binary_stl(path):
    """Parse a binary STL file, returning (verts (3M,3), tris (M,3), normals (M,3))
    in the file's own units (no mm/m conversion here -- see load_stl_mm).

    Vertices are NOT deduplicated across triangles, matching how the real
    3Dprinting/*.stl files are actually laid out on disk (confirmed during planning:
    Open3D's own loader returns 3x the raw `v`-line/triangle count for these files,
    i.e. no shared-vertex indexing). Per-facet normals are read directly from the
    file (the binary STL format stores one explicitly per triangle); a triangle
    with a degenerate (near-zero) stored normal falls back to the cross-product
    normal instead of silently keeping a zero vector.
    """
    with open(path, 'rb') as f:
        header = f.read(80)
        if len(header) < 80:
            raise ValueError(f"{path}: not a valid binary STL (header shorter than 80 bytes)")
        count_bytes = f.read(4)
        if len(count_bytes) < 4:
            raise ValueError(f"{path}: truncated binary STL (missing triangle count)")
        n_tris = struct.unpack('<I', count_bytes)[0]
        record_dtype = np.dtype([
            ('normal', '<f4', 3), ('v0', '<f4', 3), ('v1', '<f4', 3), ('v2', '<f4', 3),
            ('attr', '<u2'),
        ])
        data = f.read(record_dtype.itemsize * n_tris)
        if len(data) != record_dtype.itemsize * n_tris:
            raise ValueError(f"{path}: truncated binary STL, expected {n_tris} triangle records")

    records = np.frombuffer(data, dtype=record_dtype)
    normals = records['normal'].astype(np.float64).copy()
    verts = np.concatenate(
        [records['v0'], records['v1'], records['v2']], axis=0).astype(np.float64)
    tris = np.stack([np.arange(n_tris), n_tris + np.arange(n_tris), 2 * n_tris + np.arange(n_tris)],
                     axis=1)

    mag = np.linalg.norm(normals, axis=1)
    degenerate = mag < 1e-6
    if np.any(degenerate):
        v0 = verts[tris[degenerate, 0]]
        v1 = verts[tris[degenerate, 1]]
        v2 = verts[tris[degenerate, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        cross_mag = np.linalg.norm(cross, axis=1)
        cross_mag = np.where(cross_mag < 1e-12, 1.0, cross_mag)
        normals[degenerate] = cross / cross_mag[:, None]
        mag[degenerate] = 1.0
    normals = normals / mag[:, None]

    return verts, tris, normals


def load_stl_mm(path, expected_footprint_mm=None, footprint_tol_mm=1.0):
    """Load a binary STL authored in millimetres (3D-printing convention, e.g.
    `3Dprinting/*.stl`), returning (vertices_m (N,3), triangles (M,3), face_normals (M,3)).

    If `expected_footprint_mm` is given, asserts the loaded mesh's XY bounding-box
    extent matches it within `footprint_tol_mm` *before* converting to metres, so a
    units mistake (e.g. the file actually being in cm or already in metres) fails
    loudly here rather than silently scaling every downstream measurement by 1000.
    Per F2 in the Phase 1 plan: `3Dprinting/force_sensor_cap.stl`'s known real-world
    footprint is 18.5mm x 18.5mm, independently confirmed by the user's own caliper
    measurement of its 13mm height -- pass `expected_footprint_mm=18.5` when loading
    that file.
    """
    verts_mm, tris, normals = _read_binary_stl(path)
    if expected_footprint_mm is not None:
        extent_xy = verts_mm[:, :2].max(axis=0) - verts_mm[:, :2].min(axis=0)
        if not np.allclose(extent_xy, expected_footprint_mm, atol=footprint_tol_mm):
            raise ValueError(
                f"{path}: XY footprint {extent_xy} mm does not match expected "
                f"{expected_footprint_mm} mm (tol {footprint_tol_mm} mm) -- this usually "
                "means the file isn't authored in millimetres as assumed")
    return verts_mm / 1000.0, tris, normals


def segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=0.0,
                            offset_tol_m=2e-4):
    """Group coplanar triangles by (normal direction, plane offset), ignoring mesh
    connectivity -- sufficient here because distinct physical faces on this part
    don't happen to share both a normal direction and a plane offset (verified
    against the real STLs; see the module docstring's reconnaissance reference).

    Returns a list of patches, each `{centroid, normal, area, extent, triangle_indices}`,
    with `extent` the patch's diameter (2x max distance from any of its vertices to
    its centroid) -- descriptive only, not used for pocket selection itself.
    Patches with total area below `min_area` are dropped.
    """
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    unit_normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = np.einsum('ij,ij->i', unit_normals, v0)

    n_tris = len(tris)
    assigned = np.zeros(n_tris, dtype=bool)
    cos_tol = np.cos(np.radians(angle_tol_deg))
    order = np.argsort(-areas)

    patches = []
    for i in order:
        if assigned[i]:
            continue
        ref_normal = unit_normals[i]
        ref_offset = offsets[i]
        unassigned = ~assigned
        same_direction = (unit_normals @ ref_normal) >= cos_tol
        same_offset = np.abs(offsets - ref_offset) <= offset_tol_m
        idx = np.nonzero(unassigned & same_direction & same_offset)[0]
        assigned[idx] = True

        patch_area = float(areas[idx].sum())
        weights = areas[idx]
        centroid = (centroids[idx] * weights[:, None]).sum(axis=0) / weights.sum()
        avg_normal = unit_normals[idx].mean(axis=0)
        avg_normal /= np.linalg.norm(avg_normal)
        patch_verts = np.concatenate([v0[idx], v1[idx], v2[idx]], axis=0)
        extent = float(2.0 * np.max(np.linalg.norm(patch_verts - centroid, axis=1)))

        patches.append({
            'centroid': centroid,
            'normal': avg_normal,
            'area': patch_area,
            'extent': extent,
            'triangle_indices': idx,
        })

    return [p for p in patches if p['area'] >= min_area]


def find_tag_pockets(patches, expect=3, area_ratio_tol=0.25, azimuth_tol_deg=25.0,
                      candidate_pool_size=None):
    """Select the `expect` patches that are large, mutually ~(360/expect) degrees
    apart in azimuth, and of near-equal area -- the tag pockets, as opposed to the
    mount's other flat faces (blade side chamfers, decoys, etc).

    The azimuth check uses a *provisional* axis estimated from each candidate
    combination's own normals (sum-of-normals) purely as a self-consistent spacing
    check -- it does not depend on fit_tube_axis, so there's no circularity even
    though fit_tube_axis itself later takes this function's output as input.

    Raises ValueError if fewer than `expect` patches exist, or if no combination of
    `expect` patches satisfies the equal-area + spacing checks.
    """
    if len(patches) < expect:
        raise ValueError(f"need at least {expect} planar patches, found {len(patches)}")

    pool_size = candidate_pool_size or max(expect * 4, 10)
    candidates = sorted(patches, key=lambda p: -p['area'])[:min(len(patches), pool_size)]

    expected_gap = 360.0 / expect
    best = None
    for combo in itertools.combinations(candidates, expect):
        areas = np.array([p['area'] for p in combo])
        if areas.max() / areas.min() - 1.0 > area_ratio_tol:
            continue

        combo_normals = np.array([p['normal'] for p in combo])
        axis_guess = combo_normals.sum(axis=0)
        axis_norm = np.linalg.norm(axis_guess)
        if axis_norm < 1e-9:
            continue
        axis_guess /= axis_norm
        u, v = _orthonormal_basis(axis_guess)

        centers = np.array([p['centroid'] for p in combo])
        rels = centers - centers.mean(axis=0)
        angles = np.degrees(np.arctan2(rels @ v, rels @ u)) % 360.0
        angles_sorted = np.sort(angles)
        gaps = np.diff(np.concatenate([angles_sorted, angles_sorted[:1] + 360.0]))
        if np.max(np.abs(gaps - expected_gap)) > azimuth_tol_deg:
            continue

        total_area = float(areas.sum())
        if best is None or total_area > best[0]:
            best = (total_area, combo)

    if best is None:
        raise ValueError(
            f"could not find {expect} mutually ~{expected_gap:.0f}deg-spaced, "
            f"near-equal-area planar patches among {len(patches)} candidates")

    return [{'center': p['centroid'], 'normal': p['normal'], 'side_len': float(np.sqrt(p['area']))}
            for p in best[1]]


def pocket_normal_sum_axis(pockets):
    """The cheap 'independent estimate' of the tube axis direction: normalize(sum of
    the pockets' normals). This is exactly rig_geometry.py's long-standing working
    assumption (CLAUDE.md: 'the vector sum of the three tags' outward-facing normals
    approximates the tube's centerline direction') -- fit_tube_axis cross-checks its
    own least-squares result against this.
    """
    normals = np.array([p['normal'] for p in pockets])
    total = normals.sum(axis=0)
    norm = np.linalg.norm(total)
    if norm < 1e-9:
        raise ValueError("pocket normals sum to (near) zero -- cannot estimate an axis direction")
    return total / norm


def fit_tube_axis(verts, pockets, near_axis_fraction=0.5):
    """Least-squares cylinder fit to the tube's bore, returning (axis_point, axis_dir).

    Seeded from two closed-form estimates that hold exactly for N>=3 symmetric,
    equally-spaced pockets: axis_dir0 = pocket_normal_sum_axis(pockets), and
    axis_point0 = mean(pocket centers) -- the pockets' radial components cancel by
    symmetry, leaving a point exactly on the true axis line. Vertices within
    `near_axis_fraction` of the nearest pocket's radius are treated as candidate
    bore-wall samples (the pockets sit far out on the blades at ~2x the bore
    radius on the real mount, so this cleanly separates bore from blade); a
    nonlinear least-squares refinement (scipy) then fits axis direction, axis
    point, and radius to those points, minimizing (perpendicular_distance - radius)^2.

    The returned axis_point is canonicalized to the point on the fitted line
    closest to the coordinate origin (an arbitrary but deterministic choice --
    any point on the line describes the same axis; this one is stable and, for
    this mount specifically, F2b already found the true axis passes through the
    STL's own origin, so this canonicalization reproduces that convention).
    axis_dir is sign-corrected to point in the same half-space as axis_dir0.
    """
    axis_dir0 = pocket_normal_sum_axis(pockets)
    centers = np.array([p['center'] for p in pockets])
    axis_point0 = centers.mean(axis=0)

    rel = centers - axis_point0
    axial = rel @ axis_dir0
    radial = rel - np.outer(axial, axis_dir0)
    pocket_radii = np.linalg.norm(radial, axis=1)
    near_axis_radius = near_axis_fraction * float(np.min(pocket_radii))

    rel_all = verts - axis_point0
    axial_all = rel_all @ axis_dir0
    radial_all = rel_all - np.outer(axial_all, axis_dir0)
    dist_all = np.linalg.norm(radial_all, axis=1)
    bore_mask = dist_all < near_axis_radius
    if bore_mask.sum() < 10:
        raise ValueError(
            f"only {int(bore_mask.sum())} vertices found within near_axis_fraction="
            f"{near_axis_fraction} of the axis -- too few to fit a bore cylinder")
    bore_pts = verts[bore_mask]

    u0, v0 = _orthonormal_basis(axis_dir0)
    radius0 = float(np.mean(dist_all[bore_mask]))

    def residuals(params):
        du, dv, pu, pv, radius = params
        axis = axis_dir0 + du * u0 + dv * v0
        axis = axis / np.linalg.norm(axis)
        point = axis_point0 + pu * u0 + pv * v0
        rel = bore_pts - point
        ax = rel @ axis
        rad = rel - np.outer(ax, axis)
        return np.linalg.norm(rad, axis=1) - radius

    result = least_squares(residuals, x0=np.array([0.0, 0.0, 0.0, 0.0, radius0]))
    du, dv, pu, pv, _radius_fit = result.x

    axis_dir = axis_dir0 + du * u0 + dv * v0
    axis_dir /= np.linalg.norm(axis_dir)
    if np.dot(axis_dir, axis_dir0) < 0:
        axis_dir = -axis_dir
    axis_point = axis_point0 + pu * u0 + pv * v0

    # Canonicalize to the closest point on the fitted line to the origin.
    t = -np.dot(axis_point, axis_dir)
    axis_point = axis_point + t * axis_dir

    return axis_point, axis_dir


def axis_estimate_disagreement_deg(axis_dir_a, axis_dir_b):
    """Angle in degrees between two (not-necessarily-normalized) axis direction
    estimates -- used to report how much fit_tube_axis's cylinder fit disagrees
    with the cheap pocket_normal_sum_axis estimate."""
    a = np.asarray(axis_dir_a, dtype=float)
    b = np.asarray(axis_dir_b, dtype=float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    cos_angle = np.clip(np.dot(a, b), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def derive_rig_params(pockets, axis):
    """Given the 3 tag pockets and the fitted (axis_point, axis_dir), derive
    {radius_m, tilt_deg, azimuths_deg, axial_height_m, tag_side_m} -- the
    quantities rig_geometry.py's DEFAULT_* constants should be set from.

    radius_m/tilt_deg/axial_height_m/tag_side_m are averaged across the pockets
    (expected near-identical by 3-fold symmetry); azimuths_deg is per-pocket,
    since spacing (not a shared value) is what's being confirmed.
    """
    axis_point, axis_dir = axis
    axis_dir = np.asarray(axis_dir, dtype=float)
    axis_dir = axis_dir / np.linalg.norm(axis_dir)
    axis_point = np.asarray(axis_point, dtype=float)
    u, v = _orthonormal_basis(axis_dir)

    radii, tilts, axial_heights, azimuths, sides = [], [], [], [], []
    for pocket in pockets:
        rel = pocket['center'] - axis_point
        axial = float(np.dot(rel, axis_dir))
        radial_vec = rel - axial * axis_dir
        radius = float(np.linalg.norm(radial_vec))
        if radius < 1e-9:
            raise ValueError("a pocket center lies on the fitted axis -- cannot define "
                              "its radius/azimuth")
        radial_unit = radial_vec / radius
        normal = pocket['normal'] / np.linalg.norm(pocket['normal'])
        tilt = float(np.degrees(np.arctan2(np.dot(normal, axis_dir), np.dot(normal, radial_unit))))
        azimuth = float(np.degrees(np.arctan2(np.dot(radial_unit, v), np.dot(radial_unit, u))) % 360.0)

        radii.append(radius)
        tilts.append(tilt)
        axial_heights.append(axial)
        azimuths.append(azimuth)
        sides.append(pocket['side_len'])

    return {
        'radius_m': float(np.mean(radii)),
        'tilt_deg': float(np.mean(tilts)),
        'azimuths_deg': azimuths,
        'axial_height_m': float(np.mean(axial_heights)),
        'tag_side_m': float(np.mean(sides)),
    }


def _run_against_real_stls():
    base = os.path.join(os.path.dirname(__file__), '..', '..', '3Dprinting')
    mount_path = os.path.join(base, 'april_tags_support.stl')
    cap_path = os.path.join(base, 'force_sensor_cap.stl')

    # Sanity-checks load_stl_mm's unit assertion against the cap's known footprint.
    load_stl_mm(cap_path, expected_footprint_mm=18.5)
    print(f"OK: {cap_path} footprint matches the expected 18.5mm (mm-units assumption confirmed)")

    verts, tris, normals = load_stl_mm(mount_path)
    patches = segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=1e-5)
    pockets = find_tag_pockets(patches, expect=3)
    axis_point, axis_dir = fit_tube_axis(verts, pockets)
    normal_sum_dir = pocket_normal_sum_axis(pockets)
    disagreement_deg = axis_estimate_disagreement_deg(axis_dir, normal_sum_dir)
    params = derive_rig_params(pockets, (axis_point, axis_dir))

    print(f"axis_point={axis_point * 1000} mm  axis_dir={axis_dir}")
    print(f"cylinder-fit vs. sum-of-normals axis disagreement: {disagreement_deg:.3f} deg")
    print(f"radius_m={params['radius_m'] * 1000:.3f} mm (F2b: 19.34mm)")
    print(f"tilt_deg={params['tilt_deg']:.3f} deg (F2b: 45.0deg)")
    print(f"axial_height_m={params['axial_height_m'] * 1000:.3f} mm (F2b: +8.16mm)")
    print(f"tag_side_m={params['tag_side_m'] * 1000:.3f} mm (F2b: 25.0mm)")
    sorted_az = sorted(params['azimuths_deg'])
    gaps = [sorted_az[(i + 1) % 3] - sorted_az[i] if i < 2 else sorted_az[0] + 360.0 - sorted_az[2]
            for i in range(3)]
    print(f"azimuths_deg={params['azimuths_deg']} gaps={gaps} (F2b: 120.0deg spacing)")


if __name__ == '__main__':
    _run_against_real_stls()
