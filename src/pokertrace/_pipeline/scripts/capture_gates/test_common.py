"""Assert-based tests for the capture-gate shared helpers (repo convention -- no pytest here;
run directly: `~/.sam2_venv/bin/python scripts/capture_gates/test_common.py`).

The estimators are tested against the failure modes that actually produced wrong verdicts
during the 2026-11-02 YellowToast session, not just against happy paths.
"""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import _common as c


def test_modal_surface_ignores_raised_clutter():
    """The real failure: a box selection around the board also contained the aluminium frame
    rails, which dragged the tabletop estimate to +1.87 mm with a 4.6-8.5 mm std."""
    rng = np.random.default_rng(0)
    table = rng.normal(0.1, 0.4, 20000)          # flat surface at +0.1 mm
    rails = rng.normal(12.0, 3.0, 4000)          # raised clutter
    median, n, std, _ = c.modal_surface(np.concatenate([table, rails]))
    assert abs(median - 0.1) < 0.2, median
    assert std < 1.0, std
    assert n > 10000, n


def test_modal_surface_survives_clutter_that_fools_a_plain_median():
    """Guards the reason this estimator exists.

    Modelled on the real selection that failed: a tight box around the board clipped the
    tabletop to |h|<25 mm while admitting most of the rails crossing nearby, so the clutter
    was a comparable fraction of the selection rather than a sprinkling.

    The real selection reported median +1.87 mm, mean +3.55 mm, std 8.45 mm on what should
    have been a flat table. The std is the diagnostic tell, and it is what this guards.
    """
    rng = np.random.default_rng(1)
    data = np.concatenate([rng.normal(0.1, 0.4, 6000),      # tabletop, clipped by the box
                           rng.uniform(2.0, 24.0, 5500)])    # rails and their shadows
    median, _, std, _ = c.modal_surface(data)
    assert data.mean() > 3.0, data.mean()        # the naive read is far off...
    assert data.std() > 5.0, data.std()          # ...and visibly so, via the spread
    assert abs(median - 0.1) < 0.2, median       # the modal one is not
    assert std < 1.0, std                        # and reports a believable spread


def test_modal_surface_prefers_the_thin_surface_over_a_thicker_denser_slab():
    """BrownSandwich, 2026-11-09: the gate reported the registered tabletop 16.6 mm BELOW the
    board plane at a 200 mm radius and +0.3 mm at 300 mm -- on nested selections of the same
    data, so one of them had to be wrong.

    The scan carried a Polycam artefact ~16-22 mm *below* the real desk: 5073 vertices, 26 % of
    the cloud inside 200 mm, spread over 8 mm. Depth saw 0 of 579188 points there, so it is not
    a real surface. Being thick but numerous it won the single densest 0.5 mm bin by **two
    counts** (539 vs 537), which is what flipped the verdict between the two radii.

    Picking the densest bin is the wrong rule: a tabletop is a thin sheet, so its points
    concentrate in a narrow band around its peak, while a thick blob's do not. Among peaks of
    comparable density, take the most concentrated one.
    """
    rng = np.random.default_rng(3)
    table = rng.normal(0.1, 0.4, 6000)           # thin real surface
    slab = rng.normal(-16.0, 2.5, 38000)         # thicker artefact, more total points
    data = np.concatenate([table, slab])

    counts, edges = np.histogram(data, bins=np.arange(-25, 25.5, 0.5))
    peak = 0.5 * (edges[counts.argmax()] + edges[counts.argmax() + 1])
    assert peak < -10.0, f'test is not exercising the tie: densest bin is at {peak}'

    median, n, std, _ = c.modal_surface(data)
    assert abs(median - 0.1) < 0.3, median
    assert std < 1.0, std


def test_modal_surface_still_takes_the_densest_when_nothing_competes():
    """Guards against over-correcting: with no comparably-dense rival, the densest peak wins
    even if some sparse far-away population happens to be thinner."""
    rng = np.random.default_rng(4)
    table = rng.normal(0.1, 0.5, 20000)
    whisker = rng.normal(-20.0, 0.05, 150)       # very thin, but nowhere near as dense
    median, _, std, _ = c.modal_surface(np.concatenate([table, whisker]))
    assert abs(median - 0.1) < 0.2, median
    assert std < 1.0, std


def test_modal_surface_returns_none_when_starved():
    median, n, _, _ = c.modal_surface(np.array([1.0, 2.0, 3.0]))
    assert median is None and n == 0


def _box_template(normal, d, half_mm=50.0, height_mm=67.6, n=4000):
    """A box-ish object sitting on the plane `normal . x + d = 0`, as world-frame vertices."""
    rng = np.random.default_rng(7)
    e1, e2 = c.table_axes(normal)
    # a point on the plane to build from
    origin = -d * np.asarray(normal, dtype=float)
    a = rng.uniform(-half_mm, half_mm, n) / 1000.0
    b = rng.uniform(-half_mm, half_mm, n) / 1000.0
    h = rng.uniform(0.0, height_mm, n) / 1000.0
    return (origin[None, :] + a[:, None] * e1[None, :] + b[:, None] * e2[None, :]
            + h[:, None] * np.asarray(normal, dtype=float)[None, :])


def _point_at(normal, d, height_mm, radius_mm):
    e1, e2 = c.table_axes(normal)
    origin = -d * np.asarray(normal, dtype=float)
    return (origin + (radius_mm / 1000.0) * e1
            + (height_mm / 1000.0) * np.asarray(normal, dtype=float))[None, :]


def test_envelope_containment_accepts_a_tip_pressed_inside_the_object():
    """The case `compute_signed_distance` gets wrong (Known Issue 25).

    On YellowPuff it reported the tactile tip 25 mm OUTSIDE an object it was well inside,
    because the template is not watertight and the sign is only defined on a watertight mesh.
    On BrownSandwich the tip sits ~15 mm below a 67.6 mm top, on the axis -- unambiguously
    inside. A sign-free measure must say so.
    """
    normal = np.array([0.0, 0.0, 1.0])
    d = 0.0
    verts = _box_template(normal, d)
    tip = _point_at(normal, d, height_mm=52.3, radius_mm=5.0)
    frac, detail = c.envelope_containment(tip, verts, normal, d)
    assert frac == 1.0, detail
    assert 52.0 < detail['height_mm']['median'] < 52.6, detail


def test_envelope_containment_rejects_a_tip_above_the_object():
    normal = np.array([0.0, 0.0, 1.0])
    d = 0.0
    verts = _box_template(normal, d)
    frac, _ = c.envelope_containment(
        _point_at(normal, d, height_mm=120.0, radius_mm=0.0), verts, normal, d)
    assert frac == 0.0, frac


def test_envelope_containment_rejects_a_tip_beside_the_object():
    """A set-down on the TABLETOP is above the table and at a plausible height for a short
    object -- the footprint-radius arm is what rejects it."""
    normal = np.array([0.0, 0.0, 1.0])
    d = 0.0
    verts = _box_template(normal, d)
    frac, _ = c.envelope_containment(
        _point_at(normal, d, height_mm=5.0, radius_mm=300.0), verts, normal, d)
    assert frac == 0.0, frac


def test_envelope_containment_works_under_a_tilted_table():
    """The real table plane is tilted in world coordinates -- nothing may assume +Z is up."""
    normal = np.array([-0.2266, -0.2999, -0.9267])
    normal = normal / np.linalg.norm(normal)
    d = 0.6007
    verts = _box_template(normal, d)
    inside = _point_at(normal, d, height_mm=52.3, radius_mm=5.0)
    outside = _point_at(normal, d, height_mm=52.3, radius_mm=400.0)
    assert c.envelope_containment(inside, verts, normal, d)[0] == 1.0
    assert c.envelope_containment(outside, verts, normal, d)[0] == 0.0


def test_envelope_containment_reports_the_objects_own_extent():
    normal = np.array([0.0, 0.0, 1.0])
    d = 0.0
    verts = _box_template(normal, d, half_mm=50.0, height_mm=67.6)
    _, detail = c.envelope_containment(
        _point_at(normal, d, 30.0, 0.0), verts, normal, d)
    assert abs(detail['object']['height_mm'][1] - 67.6) < 1.0, detail
    # p95 radius of a uniform 100x100 mm square is ~65 mm (corners reach 70.7)
    assert 55.0 < detail['object']['radius_p95_mm'] < 72.0, detail


def test_modal_top_reads_the_bulk_not_a_floater():
    """A photogrammetric mesh has a few vertices above the real top surface."""
    rng = np.random.default_rng(2)
    body = rng.uniform(0.0, 78.0, 4000)
    top = rng.normal(80.0, 0.6, 2000)
    floaters = np.array([88.0, 87.5, 86.9])
    h = np.concatenate([body, top, floaters])
    assert abs(c.modal_top(h) - 80.0) < 1.5, c.modal_top(h)
    assert h.max() > 86.0                        # the max is pulled up by the floaters


def test_trimmed_extent_uses_principal_axes_not_the_world_frame():
    """A diagonal bar must read as long-and-thin, not square."""
    t = np.linspace(-50, 50, 500)
    xy = np.stack([t * np.cos(0.7), t * np.sin(0.7)], axis=1)
    xy += np.random.default_rng(3).normal(0, 0.5, xy.shape)
    long_ax, short_ax = c.trimmed_extent(xy, trim_pct=0.0)
    assert long_ax > 95, long_ax
    assert short_ax < 10, short_ax


def test_trimmed_extent_trim_removes_the_stray_tail():
    xy = np.random.default_rng(4).uniform(-10, 10, (2000, 2))
    xy = np.vstack([xy, [[200.0, 0.0], [-200.0, 0.0]]])
    untrimmed, _ = c.trimmed_extent(xy, trim_pct=0.0)
    trimmed, _ = c.trimmed_extent(xy, trim_pct=1.0)
    assert untrimmed > 300, untrimmed
    assert trimmed < 25, trimmed


def test_trimmed_extent_is_none_when_starved():
    assert c.trimmed_extent(np.zeros((2, 2)))[0] is None


def test_heights_mm_is_signed_and_in_millimetres():
    n, d = np.array([0.0, 0.0, 1.0]), -0.5
    h = c.heights_mm(np.array([[0.0, 0.0, 0.6], [0.0, 0.0, 0.4]]), n, d)
    assert np.allclose(h, [100.0, -100.0])


def test_table_axes_are_orthonormal_and_in_plane():
    for normal in (np.array([0.0, 0.0, 1.0]),
                   np.array([-0.227, -0.301, -0.926]) / np.linalg.norm([-0.227, -0.301, -0.926])):
        e1, e2 = c.table_axes(normal)
        assert abs(e1 @ normal) < 1e-12
        assert abs(e2 @ normal) < 1e-12
        assert abs(e1 @ e2) < 1e-12
        assert abs(np.linalg.norm(e1) - 1) < 1e-12
        assert abs(np.linalg.norm(e2) - 1) < 1e-12


def test_gate_fails_on_a_hard_check_but_not_on_a_warn():
    g = c.Gate('t')
    g.check(True, 'ok')
    g.warn(False, 'known-miscalibrated check')
    assert g.failed is False
    g.check(False, 'real failure')
    assert g.failed is True


def test_gate_report_exit_code_matches_failure():
    passing, failing = c.Gate('a'), c.Gate('b')
    passing.check(True, 'ok')
    failing.check(False, 'bad')
    assert passing.report() == 0
    assert failing.report() == 1


def test_min_area_extent_recovers_a_square_at_any_rotation():
    """The CheeseBlock failure: a 70 mm cube's footprint is square, so `trimmed_extent`'s
    principal axes are degenerate and it reported 87.2 x 81.3 mm against a 70 mm ruler.
    The minimum-area rectangle is rotation invariant and must recover 70 mm at every angle."""
    rng = np.random.default_rng(0)
    u = rng.uniform(-35.0, 35.0, (4000, 2))          # a filled 70 x 70 mm square, mm
    for deg in (0.0, 12.0, 28.0, 45.0, 73.8):
        t = np.deg2rad(deg)
        rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        long_mm, short_mm, _ = c.min_area_extent(u @ rot.T)
        assert abs(long_mm - 70.0) < 1.5, (deg, long_mm)
        assert abs(short_mm - 70.0) < 1.5, (deg, short_mm)


def test_principal_axes_really_are_degenerate_on_that_square():
    """Guards the diagnosis, not just the fix: if this ever stops over-reading, the note in
    `trimmed_extent` and in Stage 4's lateral arm should be revisited."""
    rng = np.random.default_rng(0)
    u = rng.uniform(-35.0, 35.0, (4000, 2))
    t = np.deg2rad(28.0)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    long_pca, _ = c.trimmed_extent(u @ rot.T, trim_pct=0.0)
    long_rect, _, _ = c.min_area_extent(u @ rot.T)
    assert long_pca > long_rect + 5.0, (long_pca, long_rect)


def test_min_area_extent_still_matches_principal_axes_on_an_elongated_object():
    """Where PCA is well conditioned the two measures must agree -- otherwise this would be
    swapping one bias for another on every non-square object already pinned."""
    rng = np.random.default_rng(1)
    u = np.stack([rng.uniform(-50.0, 50.0, 4000), rng.uniform(-15.0, 15.0, 4000)], axis=1)
    t = np.deg2rad(31.0)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    xy = u @ rot.T
    long_pca, short_pca = c.trimmed_extent(xy, trim_pct=0.0)
    long_rect, short_rect, _ = c.min_area_extent(xy)
    assert abs(long_pca - long_rect) < 2.0, (long_pca, long_rect)
    assert abs(short_pca - short_rect) < 2.0, (short_pca, short_rect)


def test_min_area_extent_is_none_when_starved():
    assert c.min_area_extent(np.zeros((2, 2)))[0] is None


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f'PASS: {test.__name__}')
    print(f'\n{len(tests)} tests passed.')
