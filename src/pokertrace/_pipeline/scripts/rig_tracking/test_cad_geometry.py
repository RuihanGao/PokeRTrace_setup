"""Assert-based tests for cad_geometry.py (no pytest in this env -- run directly:
`python3 scripts/rig_tracking/test_cad_geometry.py`).

All geometry tests build a synthetic mount mesh with exactly-known 3-fold geometry
(chosen radius/tilt/azimuths/height/bore) purely in numpy, so the pipeline can be
checked against ground truth without depending on the real STLs at all. The real
STLs are checked separately (Phase 1's "run against real STLs" step, not a unit
test) by cad_geometry.py's own __main__ block.
"""
import os
import struct
import tempfile

import numpy as np

import cad_geometry as cg


def assert_close(a, b, tol=1e-6, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


# ---------------------------------------------------------------------------
# Synthetic mesh fixture -- a mount with 3 tag pockets + a faceted cylindrical
# bore + a couple of decoy flat patches that must NOT be mistaken for pockets.
# ---------------------------------------------------------------------------

def _orthonormal_basis(axis_dir):
    axis_dir = axis_dir / np.linalg.norm(axis_dir)
    arbitrary = np.array([1.0, 0.0, 0.0]) if abs(axis_dir[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis_dir, arbitrary)
    u /= np.linalg.norm(u)
    v = np.cross(axis_dir, u)
    return u, v


def _fix_winding(triangles, normal):
    fixed = []
    for a, b, c in triangles:
        cross = np.cross(b - a, c - a)
        if np.dot(cross, normal) < 0:
            b, c = c, b
        fixed.append((a, b, c))
    return fixed


def _make_square_patch_triangles(center, normal, tangent_hint, side):
    normal = normal / np.linalg.norm(normal)
    tangent = tangent_hint - np.dot(tangent_hint, normal) * normal
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(normal, tangent)
    h = side / 2.0
    p00 = center - h * tangent - h * bitangent
    p10 = center + h * tangent - h * bitangent
    p11 = center + h * tangent + h * bitangent
    p01 = center - h * tangent + h * bitangent
    return _fix_winding([(p00, p10, p11), (p00, p11, p01)], normal)


def build_synthetic_mount(radius_m=0.01934, tilt_deg=45.0, axial_height_m=0.00816,
                           tag_side_m=0.025, bore_radius_m=0.0087, bore_z_range=(-0.003, 0.003),
                           axis_dir=np.array([0.0, 0.0, 1.0]), axis_point=np.array([0.0, 0.0, 0.0]),
                           num_tags=3, n_bore_facets=24, add_decoys=True):
    """Build a synthetic mount as (verts (N,3), tris (M,3), normals (M,3)), all in
    metres, plus the ground-truth pocket list used to check the pipeline's output.
    """
    axis_dir = np.asarray(axis_dir, dtype=float)
    axis_dir = axis_dir / np.linalg.norm(axis_dir)
    axis_point = np.asarray(axis_point, dtype=float)
    u, v = _orthonormal_basis(axis_dir)

    all_tris = []
    all_normals = []
    ground_truth_pockets = []

    tilt = np.radians(tilt_deg)
    for i in range(num_tags):
        phi = 2 * np.pi * i / num_tags
        radial = np.cos(phi) * u + np.sin(phi) * v
        tangent_hint = -np.sin(phi) * u + np.cos(phi) * v
        normal = np.cos(tilt) * radial + np.sin(tilt) * axis_dir
        center = axis_point + radius_m * radial + axial_height_m * axis_dir
        for tri in _make_square_patch_triangles(center, normal, tangent_hint, tag_side_m):
            all_tris.append(tri)
            all_normals.append(normal)
        ground_truth_pockets.append({'center': center, 'normal': normal,
                                      'azimuth_deg': np.degrees(phi) % 360.0})

    z0, z1 = bore_z_range
    for k in range(n_bore_facets):
        phi0 = 2 * np.pi * k / n_bore_facets
        phi1 = 2 * np.pi * (k + 1) / n_bore_facets
        mid = (phi0 + phi1) / 2.0
        r0 = axis_point + bore_radius_m * (np.cos(phi0) * u + np.sin(phi0) * v) + z0 * axis_dir
        r1 = axis_point + bore_radius_m * (np.cos(phi1) * u + np.sin(phi1) * v) + z0 * axis_dir
        t0 = axis_point + bore_radius_m * (np.cos(phi0) * u + np.sin(phi0) * v) + z1 * axis_dir
        t1 = axis_point + bore_radius_m * (np.cos(phi1) * u + np.sin(phi1) * v) + z1 * axis_dir
        facet_normal = np.cos(mid) * u + np.sin(mid) * v
        for tri in _fix_winding([(r0, r1, t1), (r0, t1, t0)], facet_normal):
            all_tris.append(tri)
            all_normals.append(facet_normal)

    if add_decoys:
        decoy_center = axis_point + (radius_m * 1.6) * u + 0.02 * axis_dir
        decoy_normal = axis_dir
        for tri in _make_square_patch_triangles(decoy_center, decoy_normal, u, tag_side_m * 0.3):
            all_tris.append(tri)
            all_normals.append(decoy_normal)
        decoy_center2 = axis_point - (radius_m * 1.6) * u - 0.02 * axis_dir
        for tri in _make_square_patch_triangles(decoy_center2, decoy_normal, u, tag_side_m * 0.25):
            all_tris.append(tri)
            all_normals.append(decoy_normal)

    verts = np.array([p for tri in all_tris for p in tri], dtype=np.float64)
    tris_idx = np.arange(len(verts)).reshape(-1, 3)
    normals = np.array(all_normals, dtype=np.float64)
    return verts, tris_idx, normals, ground_truth_pockets


def _write_binary_stl(path, triangles_mm):
    """Minimal binary-STL writer for load_stl_mm's round-trip test. `triangles_mm`
    is a list of (p0, p1, p2) vertex triples in millimetres; normals are computed
    and written explicitly (matching how real STL exporters behave, per the real
    3Dprinting/*.stl files inspected during planning)."""
    with open(path, 'wb') as f:
        f.write(b'\x00' * 80)
        f.write(struct.pack('<I', len(triangles_mm)))
        for p0, p1, p2 in triangles_mm:
            p0, p1, p2 = np.asarray(p0), np.asarray(p1), np.asarray(p2)
            normal = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(normal)
            if norm > 1e-12:
                normal = normal / norm
            f.write(struct.pack('<12fH', *normal, *p0, *p1, *p2, 0))


# ---------------------------------------------------------------------------
# load_stl_mm
# ---------------------------------------------------------------------------

def test_load_stl_mm_converts_mm_to_metres():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'square.stl')
        # An 18.5mm x 18.5mm square (2 triangles), matching the real cap's footprint.
        h = 9.25
        p00, p10, p11, p01 = ([-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0])
        _write_binary_stl(path, [(p00, p10, p11), (p00, p11, p01)])

        verts_m, tris, normals = cg.load_stl_mm(path)
        assert tris.shape == (2, 3), f"expected 2 triangles, got {tris.shape}"
        assert_close(verts_m.max(axis=0) - verts_m.min(axis=0), [0.0185, 0.0185, 0.0],
                     msg="bbox extent should be footprint/1000")
        assert_close(np.abs(normals[0]), [0, 0, 1], msg="normal should be unit +/-Z")


def test_load_stl_mm_footprint_assertion_passes_for_matching_size():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'cap_like.stl')
        h = 9.25
        p00, p10, p11, p01 = ([-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0])
        _write_binary_stl(path, [(p00, p10, p11), (p00, p11, p01)])
        # Should not raise.
        cg.load_stl_mm(path, expected_footprint_mm=18.5)


def test_load_stl_mm_footprint_assertion_catches_unit_surprise():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'wrong_size.stl')
        # A 1.85mm x 1.85mm square -- 10x too small vs. the expected 18.5mm,
        # simulating a units mismatch (e.g. if the file were actually authored in cm).
        h = 0.925
        p00, p10, p11, p01 = ([-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0])
        _write_binary_stl(path, [(p00, p10, p11), (p00, p11, p01)])
        try:
            cg.load_stl_mm(path, expected_footprint_mm=18.5)
            assert False, "expected a ValueError for mismatched footprint"
        except ValueError:
            pass


def test_load_stl_mm_recovers_degenerate_zero_stored_normal_via_cross_product():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'zero_normal.stl')
        with open(path, 'wb') as f:
            f.write(b'\x00' * 80)
            f.write(struct.pack('<I', 1))
            # Explicit zero normal (some exporters do this) -- loader must recompute.
            f.write(struct.pack('<12fH', 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0))
        verts_m, tris, normals = cg.load_stl_mm(path)
        assert_close(normals[0], [0, 0, 1], msg="degenerate stored normal should be recomputed")


# ---------------------------------------------------------------------------
# segment_planar_patches / find_tag_pockets
# ---------------------------------------------------------------------------

def test_segment_planar_patches_finds_three_pocket_size_patches():
    verts, tris, normals, gt_pockets = build_synthetic_mount()
    patches = cg.segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=0.0)
    tag_side_m = 0.025
    matching = [p for p in patches if abs(p['area'] - tag_side_m ** 2) < 1e-6]
    assert len(matching) == 3, f"expected 3 patches at tag-pocket area, found {len(matching)}"
    for p in matching:
        assert_close(p['extent'], tag_side_m * np.sqrt(2), tol=1e-6, msg="square patch diagonal extent")


def test_segment_planar_patches_min_area_filters_small_patches():
    verts, tris, normals, gt_pockets = build_synthetic_mount()
    all_patches = cg.segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=0.0)
    filtered = cg.segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=1e-4)
    assert len(filtered) < len(all_patches), "min_area should drop the small decoy/bore-facet patches"
    for p in filtered:
        assert p['area'] >= 1e-4


def test_find_tag_pockets_selects_correct_three_and_ignores_decoys():
    verts, tris, normals, gt_pockets = build_synthetic_mount()
    patches = cg.segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=1e-5)
    pockets = cg.find_tag_pockets(patches, expect=3)
    assert len(pockets) == 3
    gt_centers = np.array([p['center'] for p in gt_pockets])
    for pocket in pockets:
        dists = np.linalg.norm(gt_centers - pocket['center'], axis=1)
        assert dists.min() < 1e-6, f"pocket center {pocket['center']} doesn't match any ground-truth pocket"
        assert abs(pocket['side_len'] - 0.025) < 1e-6, f"side_len should be 0.025, got {pocket['side_len']}"


def test_find_tag_pockets_raises_on_fewer_than_expected_patches():
    verts, tris, normals, gt_pockets = build_synthetic_mount()
    patches = cg.segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=1e-5)
    only_two = [p for p in patches if abs(p['area'] - 0.025 ** 2) < 1e-6][:2]
    try:
        cg.find_tag_pockets(only_two, expect=3)
        assert False, "expected ValueError with fewer than `expect` patches"
    except ValueError:
        pass


def test_find_tag_pockets_raises_when_no_spacing_matches():
    # Three equal-area, equal-normal (i.e. NOT mutually spaced) patches should not
    # be accepted as a 3-fold-symmetric pocket set.
    fake_patches = [
        {'centroid': np.array([0.02, 0.0, 0.0]), 'normal': np.array([1.0, 0.0, 0.0]),
         'area': 625e-6, 'extent': 0.025 * np.sqrt(2)},
        {'centroid': np.array([0.021, 0.001, 0.0]), 'normal': np.array([1.0, 0.0, 0.0]),
         'area': 624e-6, 'extent': 0.025 * np.sqrt(2)},
        {'centroid': np.array([0.019, -0.001, 0.0]), 'normal': np.array([1.0, 0.0, 0.0]),
         'area': 626e-6, 'extent': 0.025 * np.sqrt(2)},
    ]
    try:
        cg.find_tag_pockets(fake_patches, expect=3)
        assert False, "expected ValueError when no combination is ~120deg spaced"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# fit_tube_axis / derive_rig_params -- full pipeline against known ground truth
# ---------------------------------------------------------------------------

def test_fit_tube_axis_recovers_z_axis():
    verts, tris, normals, gt_pockets = build_synthetic_mount()
    patches = cg.segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=1e-5)
    pockets = cg.find_tag_pockets(patches, expect=3)
    axis_point, axis_dir = cg.fit_tube_axis(verts, pockets)
    assert_close(axis_dir, [0, 0, 1], tol=1e-3, msg="axis direction should recover known +Z")
    # Canonicalized to the point on the axis closest to the origin -- for an
    # axis through the origin, that point IS the origin.
    assert_close(axis_point, [0, 0, 0], tol=1e-3, msg="axis point should land at the origin")


def test_fit_tube_axis_recovers_arbitrary_tilted_axis():
    axis_dir_true = np.array([0.3, -0.2, 0.9])
    axis_dir_true /= np.linalg.norm(axis_dir_true)
    axis_point_true = np.array([0.01, -0.02, 0.03])
    verts, tris, normals, gt_pockets = build_synthetic_mount(
        axis_dir=axis_dir_true, axis_point=axis_point_true)
    patches = cg.segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=1e-5)
    pockets = cg.find_tag_pockets(patches, expect=3)
    axis_point, axis_dir = cg.fit_tube_axis(verts, pockets)
    assert_close(axis_dir, axis_dir_true, tol=1e-3, msg="axis direction should recover arbitrary tilt")
    # The reported axis_point is canonicalized to the closest point to the origin,
    # not axis_point_true itself -- check it lies ON the true axis line instead.
    rel = axis_point - axis_point_true
    radial = rel - np.dot(rel, axis_dir_true) * axis_dir_true
    assert np.linalg.norm(radial) < 1e-3, "fitted axis point should lie on the true axis line"


def test_pocket_normal_sum_axis_matches_fit_tube_axis_closely():
    # The two independent estimates (cheap sum-of-normals vs. the least-squares
    # cylinder fit) should agree closely for a clean synthetic mesh -- large
    # disagreement is exactly the "working assumption was wrong" signal Phase 1
    # is meant to catch, so confirm the clean case reports near-zero disagreement.
    verts, tris, normals, gt_pockets = build_synthetic_mount()
    patches = cg.segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=1e-5)
    pockets = cg.find_tag_pockets(patches, expect=3)
    axis_point, axis_dir = cg.fit_tube_axis(verts, pockets)
    normal_sum_dir = cg.pocket_normal_sum_axis(pockets)
    disagreement_deg = cg.axis_estimate_disagreement_deg(axis_dir, normal_sum_dir)
    assert disagreement_deg < 1.0, f"expected close agreement, got {disagreement_deg} deg"


def test_axis_estimate_disagreement_deg():
    assert abs(cg.axis_estimate_disagreement_deg([0, 0, 1], [0, 0, 1])) < 1e-9
    assert abs(cg.axis_estimate_disagreement_deg([1, 0, 0], [0, 1, 0]) - 90.0) < 1e-6
    assert abs(cg.axis_estimate_disagreement_deg([0, 0, 1], [0, 0, -1]) - 180.0) < 1e-6


def test_derive_rig_params_matches_known_geometry():
    radius_m, tilt_deg, axial_height_m, tag_side_m = 0.01934, 45.0, 0.00816, 0.025
    verts, tris, normals, gt_pockets = build_synthetic_mount(
        radius_m=radius_m, tilt_deg=tilt_deg, axial_height_m=axial_height_m, tag_side_m=tag_side_m)
    patches = cg.segment_planar_patches(verts, tris, normals, angle_tol_deg=2.0, min_area=1e-5)
    pockets = cg.find_tag_pockets(patches, expect=3)
    axis = cg.fit_tube_axis(verts, pockets)
    params = cg.derive_rig_params(pockets, axis)

    assert abs(params['radius_m'] - radius_m) < 1e-4, params
    assert abs(params['tilt_deg'] - tilt_deg) < 0.5, params
    assert abs(params['axial_height_m'] - axial_height_m) < 1e-4, params
    assert abs(params['tag_side_m'] - tag_side_m) < 1e-6, params
    assert len(params['azimuths_deg']) == 3
    sorted_az = np.sort(params['azimuths_deg'])
    gaps = np.diff(np.concatenate([sorted_az, sorted_az[:1] + 360.0]))
    assert np.allclose(gaps, 120.0, atol=2.0), f"azimuth gaps should be ~120deg apart: {gaps}"


def test_derive_rig_params_raises_when_pocket_on_axis():
    axis = (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    degenerate_pockets = [{'center': np.array([0.0, 0.0, 0.01]), 'normal': np.array([1.0, 0.0, 0.0]),
                            'side_len': 0.025}]
    try:
        cg.derive_rig_params(degenerate_pockets, axis)
        assert False, "expected ValueError for a pocket exactly on the axis"
    except ValueError:
        pass


def run_all():
    tests = [obj for name, obj in list(globals().items())
             if name.startswith("test_") and callable(obj)]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
