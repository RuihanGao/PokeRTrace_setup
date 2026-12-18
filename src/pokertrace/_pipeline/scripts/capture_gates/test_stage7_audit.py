"""Assert-based tests for the Stage 7 audit (repo convention -- no pytest here;
run directly: `~/.sam2_venv/bin/python scripts/capture_gates/test_stage7_audit.py`).

Covers the two arms that have misled a reader, rather than the happy path:

* the envelope check, which replaced a signed distance that reports an arbitrary sign on the
  non-watertight templates this project ships (Known Issue 25);
* the watertightness precondition, which must be stated on every run rather than relying on
  the reader remembering a Known Issue.

The geometry fixtures mirror the real failure: a tip ~15 mm below a 67.6 mm top, on the axis,
which `compute_signed_distance` called "25 mm outside" on YellowPuff.
"""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import _common as c
import stage7_audit as s7

TILTED = np.array([-0.22657664, -0.2998639, -0.92668477])
TILTED = TILTED / np.linalg.norm(TILTED)
TILTED_D = 0.6006746885817327


def _box(normal, d, half_mm=50.0, height_mm=67.6, n=4000, seed=11):
    rng = np.random.default_rng(seed)
    e1, e2 = c.table_axes(normal)
    origin = -d * np.asarray(normal, dtype=float)
    a = rng.uniform(-half_mm, half_mm, n) / 1000.0
    b = rng.uniform(-half_mm, half_mm, n) / 1000.0
    h = rng.uniform(0.0, height_mm, n) / 1000.0
    return (origin[None, :] + a[:, None] * e1[None, :] + b[:, None] * e2[None, :]
            + h[:, None] * np.asarray(normal, dtype=float)[None, :])


def _tip(normal, d, height_mm, radius_mm):
    e1, _ = c.table_axes(normal)
    origin = -d * np.asarray(normal, dtype=float)
    return (origin + (radius_mm / 1000.0) * e1
            + (height_mm / 1000.0) * np.asarray(normal, dtype=float))[None, :]


def test_envelope_gate_threshold_accepts_the_brownsandwich_numbers():
    """BrownSandwich scored 97.5 % and 98.2 %; the gate must not be set above what a good
    session actually achieves. A deformable object poked near its rim legitimately puts a few
    tips outside the STATIC footprint."""
    assert s7.ENVELOPE_MIN <= 0.975, s7.ENVELOPE_MIN
    assert s7.ENVELOPE_MIN >= 0.90, 'too loose to catch a tip beside the object'


def test_envelope_accepts_pressed_in_tips_and_rejects_a_tabletop_setdown():
    """One fixture, both verdicts -- the pair that matters.

    A set-down beside the object is ABOVE THE TABLE (so check 1 passes it, which is how
    YellowToast v1 shipped one) and at a plausible height for a short object. Only the radius
    arm rejects it.
    """
    verts = _box(TILTED, TILTED_D)
    pressed = _tip(TILTED, TILTED_D, height_mm=52.3, radius_mm=5.0)
    setdown = _tip(TILTED, TILTED_D, height_mm=2.0, radius_mm=150.0)

    assert c.envelope_containment(pressed, verts, TILTED, TILTED_D)[0] == 1.0
    assert c.envelope_containment(setdown, verts, TILTED, TILTED_D)[0] == 0.0

    # and the set-down really is above the table, i.e. check 1 cannot catch it
    assert c.heights_mm(setdown, TILTED, TILTED_D)[0] > 0


def test_envelope_fraction_is_reported_with_the_objects_own_extent():
    """The detail must carry the object's extent, not just a verdict -- a reader has to be
    able to see WHY a tip was called inside or outside."""
    verts = _box(TILTED, TILTED_D)
    tips = np.concatenate([_tip(TILTED, TILTED_D, 52.3, 5.0),
                           _tip(TILTED, TILTED_D, 52.3, 400.0)])
    frac, detail = c.envelope_containment(tips, verts, TILTED, TILTED_D)
    assert abs(frac - 0.5) < 1e-9, frac
    assert detail['n'] == 2
    assert abs(detail['object']['height_mm'][1] - 67.6) < 1.0, detail
    assert detail['object']['radius_p95_mm'] > 0


def test_watertight_precondition_is_queryable():
    """`mesh_is_watertight` is what lets the audit state the precondition on every run instead
    of relying on the reader knowing Known Issue 25. A closed box is watertight; the open
    sheet the templates resemble is not."""
    import open3d as o3d
    import tempfile

    closed = o3d.geometry.TriangleMesh.create_box(0.1, 0.1, 0.1)
    opened = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(closed.vertices)),
        o3d.utility.Vector3iVector(np.asarray(closed.triangles)[:-2]))
    with tempfile.TemporaryDirectory() as td:
        pc = os.path.join(td, 'closed.obj')
        po = os.path.join(td, 'open.obj')
        o3d.io.write_triangle_mesh(pc, closed)
        o3d.io.write_triangle_mesh(po, opened)
        assert c.mesh_is_watertight(pc) is True
        assert c.mesh_is_watertight(po) is False


def test_shipped_templates_are_not_watertight():
    """Documents the standing fact the Known Issue rests on. Skips if the packages are not
    on this machine (data/ is gitignored)."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, '..', '..'))
    checked = 0
    for name in ('c11_poke_v1', 'YellowToast_poke_v2',
                 'YellowPuff_poke_v1_take1', 'BrownSandwich_poke_v1_take1'):
        p = os.path.join(root, 'data', 'packages', name,
                         'scene', 'plush_template_world.obj')
        if not os.path.exists(p):
            continue
        checked += 1
        assert c.mesh_is_watertight(p) is False, f'{name} is watertight -- Known Issue 25 ' \
                                                 'should be revisited'
    print(f'    (checked {checked} shipped templates)')


def test():
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'PASS: {name}')
    print(f'\n{sum(1 for n in globals() if n.startswith("test_"))} tests passed.')


if __name__ == '__main__':
    test()
