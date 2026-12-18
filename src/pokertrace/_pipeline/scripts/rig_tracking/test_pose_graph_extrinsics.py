"""Tests for pose_graph_extrinsics.py."""
import itertools
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pose_graph_extrinsics as pge
import rig_geometry as rg
from extrinsics_fit import rotation_angle_deg

A, B, C = 'camA', 'camB', 'camC'
SERIALS = [A, B, C]


def _rot(rx, ry, rz):
    R, _ = cv2.Rodrigues(np.array([rx, ry, rz], float))
    return R


def _consistent_world_poses():
    """Ground-truth per-camera poses; A is the reference (identity)."""
    return {
        A: (np.eye(3), np.zeros(3)),
        B: (_rot(0.2, -0.3, 0.1), np.array([0.30, -0.05, 0.12])),
        C: (_rot(-0.15, 0.45, -0.2), np.array([-0.10, 0.28, 0.20])),
    }


def _pairwise_from(poses):
    return pge.pairwise_from_poses(poses, SERIALS)


# ---- loop_closure_error ----

def test_loop_closure_is_zero_for_a_consistent_set():
    pw = _pairwise_from(_consistent_world_poses())
    mm, deg = pge.loop_closure_error(pw, (A, B, C))
    assert mm < 1e-6 and deg < 1e-6, (mm, deg)


def test_loop_closure_detects_an_injected_inconsistency():
    pw = _pairwise_from(_consistent_world_poses())
    R_ac, t_ac = pw[(A, C)]
    pw[(A, C)] = (R_ac @ _rot(0.0, 0.03, 0.0), t_ac + np.array([0.012, 0.0, 0.0]))
    mm, deg = pge.loop_closure_error(pw, (A, B, C))
    assert mm > 5.0, mm
    assert deg > 1.0, deg


# ---- solve_consistent_poses / pairwise_from_poses ----

def test_output_always_composes_exactly():
    """The defining property: whatever goes in, what comes out must close the loop."""
    pw = _pairwise_from(_consistent_world_poses())
    R_ac, t_ac = pw[(A, C)]
    pw[(A, C)] = (R_ac @ _rot(0.0, 0.04, 0.01), t_ac + np.array([0.02, -0.01, 0.0]))
    assert pge.loop_closure_error(pw, (A, B, C))[0] > 5.0

    poses, serials, _ = pge.solve_consistent_poses(pw)
    adjusted = pge.pairwise_from_poses(poses, serials)
    mm, deg = pge.loop_closure_error(adjusted, (A, B, C))
    assert mm < 1e-6 and deg < 1e-6, (mm, deg)


def test_a_already_consistent_set_is_left_essentially_unchanged():
    """Consistency must not be bought by moving a good solution around."""
    truth = _consistent_world_poses()
    pw = _pairwise_from(truth)
    poses, serials, _ = pge.solve_consistent_poses(pw)
    adjusted = pge.pairwise_from_poses(poses, serials)
    for pair, (R_new, t_new) in adjusted.items():
        R_old, t_old = pw[pair]
        assert np.linalg.norm(t_new - t_old) < 1e-6
        assert rotation_angle_deg(R_old.T @ R_new) < 1e-4


def test_inconsistency_is_distributed_not_dumped_on_one_pair():
    """A least-squares fit should spread a single injected error across the measurements
    rather than leaving two pairs untouched and absorbing it all in the third."""
    pw = _pairwise_from(_consistent_world_poses())
    R_ac, t_ac = pw[(A, C)]
    pw[(A, C)] = (R_ac, t_ac + np.array([0.030, 0.0, 0.0]))
    poses, serials, _ = pge.solve_consistent_poses(pw)
    moved = pge.adjustment_report(pw, pge.pairwise_from_poses(poses, serials))
    shifts = sorted(mm for mm, _ in moved.values())
    assert shifts[-1] < 30.0, f'one pair absorbed everything: {moved}'
    assert shifts[0] > 0.5, f'some pair was not adjusted at all: {moved}'


def test_reference_camera_is_pinned_to_identity():
    pw = _pairwise_from(_consistent_world_poses())
    poses, serials, _ = pge.solve_consistent_poses(pw, reference=B)
    assert serials[0] == B
    R, t = poses[B]
    assert np.allclose(R, np.eye(3)) and np.allclose(t, 0.0)


def test_result_is_independent_of_which_camera_is_the_reference():
    """Changing the reference re-expresses the same geometry; the pairwise poses it
    implies must not change."""
    pw = _pairwise_from(_consistent_world_poses())
    R_ac, t_ac = pw[(A, C)]
    pw[(A, C)] = (R_ac @ _rot(0.0, 0.02, 0.0), t_ac + np.array([0.01, 0.0, 0.0]))

    adj_a = pge.pairwise_from_poses(*pge.solve_consistent_poses(pw, reference=A)[:2])
    adj_c = pge.pairwise_from_poses(*pge.solve_consistent_poses(pw, reference=C)[:2])
    for pair in adj_a:
        R1, t1 = adj_a[pair]
        R2, t2 = adj_c[pair]
        assert np.linalg.norm(t1 - t2) < 1e-4, (pair, t1, t2)
        assert rotation_angle_deg(R1.T @ R2) < 1e-2


def test_recovers_truth_when_one_measurement_is_corrupted():
    """Two good measurements out of three should pull the corrupted one back toward truth."""
    truth = _consistent_world_poses()
    pw = _pairwise_from(truth)
    R_bc, t_bc = pw[(B, C)]
    pw[(B, C)] = (R_bc @ _rot(0.0, 0.05, 0.0), t_bc + np.array([0.0, 0.025, 0.0]))

    poses, serials, _ = pge.solve_consistent_poses(pw)
    for serial in SERIALS:
        R_got, t_got = poses[serial]
        R_true, t_true = truth[serial]
        assert np.linalg.norm(t_got - t_true) < 0.02, serial
        assert rotation_angle_deg(R_true.T @ R_got) < 2.5, serial


# ---- parse / order helpers ----

def test_parse_pairwise_round_trips_the_json_schema():
    data = {'x->y': {'R': np.eye(3).tolist(), 't': [1.0, 2.0, 3.0]}}
    pw = pge.parse_pairwise(data)
    assert ('x', 'y') in pw
    R, t = pw[('x', 'y')]
    assert np.allclose(R, np.eye(3)) and np.allclose(t, [1, 2, 3])


def test_camera_order_puts_the_reference_first():
    pw = {('b', 'c'): None, ('a', 'b'): None, ('a', 'c'): None}
    assert pge.camera_order(pw)[0] == 'a'
    assert pge.camera_order(pw, 'c')[0] == 'c'
    assert sorted(pge.camera_order(pw, 'c')) == ['a', 'b', 'c']


def test_camera_order_rejects_an_unknown_reference():
    try:
        pge.camera_order({('a', 'b'): None}, 'zzz')
    except ValueError:
        return
    raise AssertionError('unknown reference should raise')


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
        except Exception as exc:
            failures += 1
            print(f"ERROR {test.__name__}: {exc!r}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
