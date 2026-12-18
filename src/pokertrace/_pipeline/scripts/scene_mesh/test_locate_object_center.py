"""Assert-based tests for locate_object_center (repo convention -- no pytest; run directly:
`~/.sam2_venv/bin/python scripts/scene_mesh/test_locate_object_center.py`).

Cases are the failure modes PIPELINE Stage 4 names, not happy paths: frame rails and camera
poles out-competing the object, and a tilted table plane (the board is paper on a desk, so
the plane normal is never exactly a world axis).
"""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import locate_object_center as loc


def _plane_z():
    return np.array([0.0, 0.0, 1.0]), 0.0, np.zeros(3)


def _box(centre, size, n=1500, seed=0):
    """A filled box of points. Counts below are chosen for a realistic scan density
    (~20-25 points/cm^3); DBSCAN at eps=8 mm / min_points=30 needs that to form a core
    point, and a cloud thinner than a real Polycam scan fails for reasons that have nothing
    to do with the estimator under test."""
    rng = np.random.default_rng(seed)
    return np.asarray(centre) + rng.uniform(-np.asarray(size) / 2, np.asarray(size) / 2,
                                            size=(n, 3))


def test_in_plane_axes_are_orthonormal_and_span_the_plane():
    for n in ([0, 0, 1.0], [0.2265, 0.3001, 0.9266], [1.0, 0, 0], [0, 1.0, 0]):
        a, b = loc.in_plane_axes(n)
        nn = np.asarray(n, float) / np.linalg.norm(n)
        assert abs(np.dot(a, b)) < 1e-12
        assert abs(np.dot(a, nn)) < 1e-12
        assert abs(np.dot(b, nn)) < 1e-12
        assert abs(np.linalg.norm(a) - 1) < 1e-12
        assert abs(np.linalg.norm(b) - 1) < 1e-12


def test_picks_the_object_over_a_distant_frame_rail():
    """The real failure: rails and poles are big, so a global centroid lands in empty space."""
    n, d, origin = _plane_z()
    obj = _box([0.05, 0.04, 0.035], [0.07, 0.07, 0.07], n=8000, seed=1)
    # A rail inside the radius cut, at the same scan density: long, thin, and nothing like
    # the object -- but a global centroid of "everything above the table" would sit between
    # the two, in empty space.
    rail = _box([0.20, 0.10, 0.040], [0.02, 0.30, 0.02], n=2800, seed=2)
    v = np.vstack([obj, rail])
    res, _ = loc.cluster_candidates(v, n, d, origin, (0.010, 0.091), 0.300)
    best = res[0]
    c = np.asarray(best['centre_world_m'])
    assert np.linalg.norm(c[:2] - [0.05, 0.04]) < 0.010, best
    assert 60 < best['in_plane_extent_mm'][0] < 80, best


def test_radius_cut_excludes_far_clutter_entirely():
    n, d, origin = _plane_z()
    obj = _box([0.05, 0.04, 0.035], [0.07, 0.07, 0.07], n=8000, seed=3)
    far = _box([0.80, 0.80, 0.040], [0.05, 0.05, 0.02], n=9000, seed=4)
    res, n_band = loc.cluster_candidates(np.vstack([obj, far]), n, d, origin,
                                         (0.010, 0.091), 0.300)
    assert 6000 < n_band < 8000, n_band     # the object, minus its sub-10 mm skirt
    assert len(res) == 1, res               # the far blob never entered the band at all


def test_band_excludes_the_tabletop_and_the_paper_board():
    """The board is paper at ~0 mm; a 10 mm floor must drop it without touching the object."""
    n, d, origin = _plane_z()
    obj = _box([0.05, 0.04, 0.035], [0.07, 0.07, 0.07], n=8000, seed=5)
    paper = _box([0.0, 0.0, 0.0005], [0.20, 0.15, 0.001], n=40000, seed=6)
    res, n_band = loc.cluster_candidates(np.vstack([obj, paper]), n, d, origin,
                                         (0.010, 0.091), 0.300)
    assert 6000 < n_band < 8000, n_band  # only the obj points above 10 mm survive
    assert len(res) == 1, res            # the paper, though 5x denser, is entirely excluded


def test_segment_center_sits_at_half_height_regardless_of_shell_bias():
    """A scan that saw only the top face biases the centroid upward; the drop-and-raise must
    not inherit that."""
    n, d, _ = _plane_z()
    biased = np.array([0.05, 0.04, 0.065])       # centroid near the top of a 70 mm object
    c = loc.segment_center(biased, n, d, 0.070)
    assert abs(c[2] - 0.035) < 1e-12, c
    assert np.allclose(c[:2], [0.05, 0.04]), c


def test_segment_center_on_a_tilted_plane():
    """The table plane normal is never a world axis -- the board is paper on a real desk."""
    n = np.array([-0.22652, -0.30005, -0.92664])
    n = n / np.linalg.norm(n)
    d = 0.600634
    c = loc.segment_center(np.array([0.0, 0.05, 0.60]), n, d, 0.070)
    assert abs(float(c @ n + d) - 0.035) < 1e-9, float(c @ n + d)


def test_bbox_contains_edges_and_padding():
    bbox = (268, 120, 80, 96)                 # x, y, w, h -- check_aim's convention
    assert loc.bbox_contains(bbox, (300, 160))
    assert loc.bbox_contains(bbox, (268, 120))          # top-left corner is inside
    assert loc.bbox_contains(bbox, (348, 216))          # bottom-right corner is inside
    assert not loc.bbox_contains(bbox, (267, 160))
    assert not loc.bbox_contains(bbox, (300, 217))
    assert loc.bbox_contains(bbox, (263, 160), pad_px=5.0)


def test_bbox_contains_is_false_not_raising_on_missing_inputs():
    """A camera that saw no blob, or a point behind the camera, must not be scored as a hit
    and must not crash the sweep over candidate clusters."""
    assert loc.bbox_contains(None, (300, 160)) is False
    assert loc.bbox_contains((268, 120, 80, 96), None) is False
    assert loc.bbox_contains(None, None) is False


def test_too_few_points_is_an_actionable_exit_not_a_crash():
    n, d, origin = _plane_z()
    try:
        loc.cluster_candidates(_box([0, 0, 0.035], [0.01, 0.01, 0.01], n=5),
                               n, d, origin, (0.010, 0.091), 0.300)
    except SystemExit as e:
        assert 'widen' in str(e), e
    else:
        raise AssertionError('expected SystemExit')


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in fns:
        fn()
        print(f'ok  {fn.__name__}')
    print(f'\n{len(fns)} passed')
