"""Assert-based tests for contact_validation.py (Phase 8, plan
_plans/2026-08-19_deformation_capture_pose_refinement_cad.md): does the tracked
contact point land on the aligned mesh? No pytest in this env -- run directly:
`python3 scripts/scene_mesh/test_contact_validation.py`. Confirm red first."""
import numpy as np

import contact_validation as cv


def test_contact_frames_keeps_only_contact_flagged_rows_with_both_points():
    dataset = {'frames': [
        {'contact_flag': False, 'contact_point_raw': [1, 0, 0], 'contact_point_snapped': [1, 0, 0]},
        {'contact_flag': True, 'contact_point_raw': None, 'contact_point_snapped': None},
        {'contact_flag': True, 'contact_point_raw': [0.0, 0.0, 0.0], 'contact_point_snapped': [0.01, 0.0, 0.0]},
        {'contact_flag': True, 'contact_point_raw': [1.0, 0.0, 0.0], 'contact_point_snapped': None},
    ]}
    pairs = cv.contact_frames(dataset)
    assert len(pairs) == 1
    raw, snapped = pairs[0]
    assert np.allclose(raw, [0.0, 0.0, 0.0])
    assert np.allclose(snapped, [0.01, 0.0, 0.0])


def test_contact_point_distances_mm_converts_metres_to_millimetres():
    pairs = [(np.array([0.0, 0.0, 0.0]), np.array([0.01, 0.0, 0.0])),
             (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))]
    distances = cv.contact_point_distances_mm(pairs)
    assert np.allclose(distances, [10.0, 0.0])


def test_summarize_distances_reports_median_and_pass_fail():
    below = cv.summarize_distances([1.0, 2.0, 3.0], threshold_mm=10.0)
    assert below['n'] == 3
    assert abs(below['median_mm'] - 2.0) < 1e-9
    assert below['pass'] is True

    above = cv.summarize_distances([20.0, 25.0, 30.0], threshold_mm=10.0)
    assert above['pass'] is False


def test_summarize_distances_raises_on_empty():
    try:
        cv.summarize_distances([])
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_nearest_vertex_normals_finds_closest_and_its_normal():
    mesh_verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mesh_normals = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    points = np.array([[0.05, 0.0, 0.02], [0.9, 0.1, 0.0]])
    nearest, normals = cv.nearest_vertex_normals(points, mesh_verts, mesh_normals)
    assert np.allclose(nearest[0], [0.0, 0.0, 0.0])
    assert np.allclose(normals[0], [0.0, 0.0, 1.0])
    assert np.allclose(nearest[1], [1.0, 0.0, 0.0])
    assert np.allclose(normals[1], [1.0, 0.0, 0.0])


def test_signed_distances_mm_positive_outside_negative_inside():
    # Flat mesh at z=0 with an up-facing normal.
    mesh_verts = np.array([[0.0, 0.0, 0.0]])
    mesh_normals = np.array([[0.0, 0.0, 1.0]])
    pairs = [
        (np.array([0.0, 0.0, 0.005]), np.array([0.0, 0.0, 0.0])),   # 5mm above -> outside -> +
        (np.array([0.0, 0.0, -0.003]), np.array([0.0, 0.0, 0.0])),  # 3mm below -> inside -> -
    ]
    signed = cv.signed_distances_mm(pairs, mesh_verts, mesh_normals)
    assert signed[0] > 0 and abs(signed[0] - 5.0) < 1e-6
    assert signed[1] < 0 and abs(signed[1] + 3.0) < 1e-6


def test_interpret_bias_flags_consistent_sign_as_axial_offset_candidate():
    # All frames land ~7mm outside, tight spread -> looks like a fixed axial
    # offset error (Phase 1's rig_center->tactile_point distance), not a
    # per-frame-orientation-dependent one.
    signed = [7.0, 7.5, 6.8, 7.2, 6.9]
    result = cv.interpret_bias(signed)
    assert result['consistent_sign'] is True
    assert result['suggests_axial_offset_fix'] is True
    assert abs(result['mean_signed_mm'] - np.mean(signed)) < 1e-9


def test_interpret_bias_flags_inconsistent_sign_as_not_axial():
    # Mixed sign, large spread relative to mean -> not a clean constant offset;
    # points at R_rig_tactile/tag-geometry instead per the plan's own guidance.
    signed = [8.0, -6.0, 3.0, -9.0, 5.0]
    result = cv.interpret_bias(signed)
    assert result['consistent_sign'] is False
    assert result['suggests_axial_offset_fix'] is False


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
