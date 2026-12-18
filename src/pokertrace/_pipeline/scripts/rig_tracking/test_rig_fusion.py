"""Assert-based tests for rig_fusion.py (no pytest in this env -- run directly:
`python3 scripts/rig_tracking/test_rig_fusion.py`)."""
import json
import os
import tempfile

import numpy as np

import rig_fusion as rf


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def rotation_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


# ---- load_fitted_extrinsics ----

def test_load_fitted_extrinsics_parses_serials_and_arrays():
    R = rotation_from_axis_angle([0, 0, 1], 0.3)
    t = [0.1, 0.2, 0.3]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fitted.json")
        with open(path, "w") as f:
            json.dump({"cam1->cam2": {"R": R.tolist(), "t": t}}, f)
        edges = rf.load_fitted_extrinsics(path)
    assert set(edges.keys()) == {("cam1", "cam2")}
    R_loaded, t_loaded = edges[("cam1", "cam2")]
    assert_close(R_loaded, R)
    assert_close(t_loaded, t)


# ---- resolve_world_transform ----

def test_resolve_world_transform_identity_when_world_is_target():
    R_id, t_id = rf.resolve_world_transform({}, "cam1", "cam1")
    assert_close(R_id, np.eye(3))
    assert_close(t_id, np.zeros(3))


def test_resolve_world_transform_direct_edge():
    R, t = rotation_from_axis_angle([1, 0, 0], 0.4), np.array([1.0, 0.0, 0.0])
    edges = {("cam1", "cam2"): (R, t)}
    R_out, t_out = rf.resolve_world_transform(edges, "cam1", "cam2")
    assert_close(R_out, R)
    assert_close(t_out, t)


def test_resolve_world_transform_inverted_edge():
    R, t = rotation_from_axis_angle([0, 1, 0], 0.5), np.array([0.0, 2.0, 0.0])
    edges = {("cam1", "cam2"): (R, t)}
    R_out, t_out = rf.resolve_world_transform(edges, "cam2", "cam1")
    import rig_geometry as rg
    R_expected, t_expected = rg.invert_pose(R, t)
    assert_close(R_out, R_expected)
    assert_close(t_out, t_expected)


def test_resolve_world_transform_composes_two_hop_path():
    import rig_geometry as rg
    R_ab, t_ab = rotation_from_axis_angle([1, 0, 0], 0.2), np.array([1.0, 0.0, 0.0])
    R_bc, t_bc = rotation_from_axis_angle([0, 0, 1], 0.3), np.array([0.0, 1.0, 0.0])
    edges = {("camA", "camB"): (R_ab, t_ab), ("camB", "camC"): (R_bc, t_bc)}
    R_out, t_out = rf.resolve_world_transform(edges, "camA", "camC")
    R_expected, t_expected = rg.compose_poses(R_ab, t_ab, R_bc, t_bc)
    assert_close(R_out, R_expected)
    assert_close(t_out, t_expected)


def test_resolve_world_transform_prefers_direct_edge_over_longer_path():
    import rig_geometry as rg
    R_direct, t_direct = rotation_from_axis_angle([0, 0, 1], 0.1), np.array([5.0, 0.0, 0.0])
    R_ab, t_ab = rotation_from_axis_angle([1, 0, 0], 0.2), np.array([1.0, 0.0, 0.0])
    R_bc, t_bc = rotation_from_axis_angle([0, 0, 1], 0.3), np.array([0.0, 1.0, 0.0])
    edges = {("camA", "camC"): (R_direct, t_direct),
             ("camA", "camB"): (R_ab, t_ab),
             ("camB", "camC"): (R_bc, t_bc)}
    R_out, t_out = rf.resolve_world_transform(edges, "camA", "camC")
    assert_close(R_out, R_direct)
    assert_close(t_out, t_direct)


def test_resolve_world_transform_raises_when_no_path_exists():
    edges = {("camA", "camB"): (np.eye(3), np.zeros(3))}
    try:
        rf.resolve_world_transform(edges, "camA", "camZ")
        assert False, "expected ValueError when target is unreachable"
    except ValueError:
        pass


# ---- estimate_weight ----

def test_estimate_weight_decreases_with_higher_reprojection_error():
    low_err = rf.estimate_weight(reproj_err_px=0.5, num_tags_seen=1)
    high_err = rf.estimate_weight(reproj_err_px=5.0, num_tags_seen=1)
    assert low_err > high_err


def test_estimate_weight_increases_with_more_tags_seen():
    one_tag = rf.estimate_weight(reproj_err_px=1.0, num_tags_seen=1)
    two_tags = rf.estimate_weight(reproj_err_px=1.0, num_tags_seen=2)
    assert two_tags > one_tag


# ---- fuse_rig_estimates ----

def test_fuse_rig_estimates_returns_none_for_no_cameras():
    assert rf.fuse_rig_estimates({}, {}) is None


def test_fuse_rig_estimates_single_camera_passes_through_world_transform():
    import rig_geometry as rg
    R_world_cam = rotation_from_axis_angle([0, 1, 0], 0.6)
    t_world_cam = np.array([1.0, 0.0, 0.0])
    R_cam_rig = rotation_from_axis_angle([1, 0, 0], 0.1)
    t_cam_rig = np.array([0.0, 0.0, 0.5])

    estimates = {"cam1": {"R_cam_rig": R_cam_rig, "t_cam_rig": t_cam_rig,
                           "reproj_err_px": 1.0, "num_tags_seen": 1}}
    world_transforms = {"cam1": (R_world_cam, t_world_cam)}

    fused = rf.fuse_rig_estimates(estimates, world_transforms)
    R_expected, t_expected = rg.compose_poses(R_world_cam, t_world_cam, R_cam_rig, t_cam_rig)
    assert_close(fused["R"], R_expected)
    assert_close(fused["t"], t_expected)
    assert list(fused["weights"].keys()) == ["cam1"]


def test_fuse_rig_estimates_weights_toward_lower_reprojection_error():
    identity = np.eye(3)
    estimates = {
        "confident": {"R_cam_rig": identity, "t_cam_rig": np.array([0.0, 0.0, 0.0]),
                       "reproj_err_px": 0.2, "num_tags_seen": 1},
        "noisy": {"R_cam_rig": identity, "t_cam_rig": np.array([10.0, 0.0, 0.0]),
                  "reproj_err_px": 5.0, "num_tags_seen": 1},
    }
    world_transforms = {"confident": (identity, np.zeros(3)), "noisy": (identity, np.zeros(3))}
    fused = rf.fuse_rig_estimates(estimates, world_transforms)
    assert fused["t"][0] < 5.0, "fused translation should sit closer to the confident estimate"
    assert fused["weights"]["confident"] > fused["weights"]["noisy"]


# ---- TemporalSmoother ----

def test_temporal_smoother_first_update_passes_through_unchanged():
    smoother = rf.TemporalSmoother(alpha=0.3)
    R, t = rotation_from_axis_angle([0, 0, 1], 0.4), np.array([1.0, 2.0, 3.0])
    R_out, t_out = smoother.update(R, t)
    assert_close(R_out, R)
    assert_close(t_out, t)


def test_temporal_smoother_alpha_one_always_replaces():
    smoother = rf.TemporalSmoother(alpha=1.0)
    R1, t1 = np.eye(3), np.array([0.0, 0.0, 0.0])
    R2, t2 = rotation_from_axis_angle([0, 0, 1], 0.7), np.array([9.0, 9.0, 9.0])
    smoother.update(R1, t1)
    R_out, t_out = smoother.update(R2, t2)
    assert_close(R_out, R2)
    assert_close(t_out, t2)


def test_temporal_smoother_blends_translation_by_alpha():
    smoother = rf.TemporalSmoother(alpha=0.25)
    R = np.eye(3)
    smoother.update(R, np.array([0.0, 0.0, 0.0]))
    _, t_out = smoother.update(R, np.array([4.0, 0.0, 0.0]))
    assert_close(t_out, [1.0, 0.0, 0.0], tol=1e-9)


def test_temporal_smoother_reset_clears_state():
    smoother = rf.TemporalSmoother(alpha=0.5)
    R, t = np.eye(3), np.array([1.0, 1.0, 1.0])
    smoother.update(R, t)
    smoother.reset()
    R2, t2 = np.eye(3), np.array([9.0, 9.0, 9.0])
    R_out, t_out = smoother.update(R2, t2)
    assert_close(R_out, R2)
    assert_close(t_out, t2)


def test_temporal_smoother_rejects_invalid_alpha():
    try:
        rf.TemporalSmoother(alpha=0.0)
        assert False, "expected ValueError for alpha=0.0"
    except ValueError:
        pass
    try:
        rf.TemporalSmoother(alpha=1.5)
        assert False, "expected ValueError for alpha>1.0"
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
