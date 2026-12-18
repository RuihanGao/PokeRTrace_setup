"""Assert-based tests for dataset_export.py (no pytest in this env -- run directly:
`python3 scripts/multimodal_sync/test_dataset_export.py`). Per this repo's convention, pure
functions are tested directly with synthetic arrays/dicts; the one integration test builds a
throwaway session directory (tempfile) to exercise export_dataset() end to end. Confirm red
first."""
import json
import os
import tempfile

import numpy as np

import dataset_export as de

IDENTITY_POSE = (np.eye(3), np.array([0.0, 0.0, 0.0]))


def _pose_json(R, t):
    return {"R": np.asarray(R).tolist(), "t": np.asarray(t).tolist()}


def test_resultant_force_vector_sums_taxels():
    forces = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]]
    result = de.resultant_force_vector(forces)
    assert np.allclose(result, [2.0, 1.0, 2.0])


def test_force_xyz_sensor_matches_local_sum():
    forces = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert de.force_xyz_sensor(forces) == [1.0, 0.0, 0.0]
    assert de.force_xyz_sensor(None) is None


def test_force_xyz_world_rotates_by_tactile_pose():
    forces = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    theta = np.pi / 2
    R_world_tactile = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                                 [np.sin(theta), np.cos(theta), 0.0],
                                 [0.0, 0.0, 1.0]])
    tactile_pose = (R_world_tactile, np.array([0.1, 0.2, 0.3]))
    result = de.force_xyz_world(forces, tactile_pose)
    assert np.allclose(result, [0.0, 1.0, 0.0], atol=1e-9)
    assert de.force_xyz_world(forces, None) is None
    assert de.force_xyz_world(None, tactile_pose) is None


def test_force_on_object_world_is_negated_force_xyz_world():
    # 2026-08-21 finding: the raw sensor reading is the reaction force pushing back on
    # the sensor (Newton's 3rd law), which points away from whatever it's touching --
    # confirmed by rendering it in scene_visualizer_3d.py against a real poke session
    # and seeing the arrow point away from the object even at near-zero registration
    # error. force_on_object_* negates it to point into what's touched instead.
    forces = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    theta = np.pi / 2
    R_world_tactile = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                                 [np.sin(theta), np.cos(theta), 0.0],
                                 [0.0, 0.0, 1.0]])
    tactile_pose = (R_world_tactile, np.array([0.1, 0.2, 0.3]))
    result = de.force_on_object_world(forces, tactile_pose)
    assert np.allclose(result, [0.0, -1.0, 0.0], atol=1e-9)
    assert de.force_on_object_world(forces, None) is None
    assert de.force_on_object_world(None, tactile_pose) is None


def test_force_on_object_sensor_is_negated_force_xyz_sensor():
    forces = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    result = de.force_on_object_sensor(forces)
    assert np.allclose(result, [-1.0, -2.0, 0.0])
    assert de.force_on_object_sensor(None) is None


def test_compute_baseline_stats_uses_only_baseline_window():
    rows = [
        {"t": 0.0, "forces": [[0.0, 0.0, 0.0]] * 4},
        {"t": 0.5, "forces": [[0.1, 0.0, 0.0]] * 4},
        {"t": 1.0, "forces": [[-0.1, 0.0, 0.0]] * 4},
        {"t": 5.0, "forces": [[50.0, 0.0, 0.0]] * 4},  # well outside a 2s baseline window
    ]
    stats = de.compute_baseline_stats(rows, baseline_duration_s=2.0)
    magnitudes = [0.0, 0.4, 0.4]  # |sum of 4 taxels| for the first three rows
    assert abs(stats["mean"] - float(np.mean(magnitudes))) < 1e-9
    assert abs(stats["std"] - float(np.std(magnitudes))) < 1e-9


def test_compute_baseline_stats_raises_when_no_forces_in_window():
    rows = [{"t": 0.0, "forces": None}, {"t": 10.0, "forces": [[1.0, 0.0, 0.0]] * 4}]
    try:
        de.compute_baseline_stats(rows, baseline_duration_s=2.0)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_derive_contact_flag_true_above_threshold_false_below():
    baseline_mean, baseline_std = 0.0, 1.0
    big_forces = [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    small_forces = [[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert de.derive_contact_flag(big_forces, baseline_mean, baseline_std, k=3.0) is True
    assert de.derive_contact_flag(small_forces, baseline_mean, baseline_std, k=3.0) is False
    assert de.derive_contact_flag(None, baseline_mean, baseline_std, k=3.0) is False


def test_derive_contact_flag_subtracts_baseline_mean_not_just_std():
    # Real sensor hardware (2026-08-21 poke session) has a persistent nonzero resting
    # offset (~0.067) with a tiny std (~0.0005) -- comparing raw magnitude against
    # k*std alone (the original bug) flags every single resting frame as contact,
    # since the resting magnitude itself already dwarfs k*std. The threshold must be
    # relative to the baseline mean: magnitude - baseline_mean > k*std.
    baseline_mean, baseline_std = 0.067, 0.0005
    resting_forces = [[0.0670, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    real_poke_forces = [[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert de.derive_contact_flag(resting_forces, baseline_mean, baseline_std, k=3.0) is False
    assert de.derive_contact_flag(real_poke_forces, baseline_mean, baseline_std, k=3.0) is True


def test_compute_baseline_stats_includes_per_taxel_mean():
    # Phase 5 addendum (2026-08-21): the per-session rest reading must be captured per-taxel,
    # not just as a resultant-magnitude mean/std, so it can be subtracted from every exported
    # force reading (not just used for the contact-flag threshold).
    rows = [
        {"t": 0.0, "forces": [[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3], [0.0, 0.0, 0.0]]},
        {"t": 0.5, "forces": [[0.3, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 0.0]]},
        {"t": 10.0, "forces": [[99.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
    ]
    stats = de.compute_baseline_stats(rows, baseline_duration_s=1.0)
    expected = [[0.2, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.2], [0.0, 0.0, 0.0]]
    assert np.allclose(stats["per_taxel_mean"], expected)


def test_subtract_baseline_offset_removes_known_offset():
    # Synthetic nonzero-offset fixture -- same lesson C9 already found for the contact-flag
    # bug: a near-zero synthetic baseline never exercises the real resting-offset behavior.
    offset = [[0.067, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    resting_forces = [[0.067, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    calibrated = de.subtract_baseline_offset(resting_forces, offset)
    assert np.allclose(calibrated, [[0.0, 0.0, 0.0]] * 4)

    poke_forces = [[2.067, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    calibrated_poke = de.subtract_baseline_offset(poke_forces, offset)
    assert np.allclose(calibrated_poke,
                        [[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert de.subtract_baseline_offset(None, offset) is None


def test_build_frame_record_calibrated_fields_use_baseline_subtracted_forces():
    # Raw fields must keep the uncalibrated (offset-included) reading -- mirroring the
    # sensor_measurement/force_on_object dual-convention precedent, calibrated fields are
    # added alongside the raw ones, never collapsed into them.
    offset = [[0.067, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    row = {"t": 1.0, "image_paths": {}, "depth_paths": {},
           "rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
           "tactile_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
           "forces": [[2.067, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
    record = de.build_frame_record(row, tactile_offset=IDENTITY_POSE, baseline_mean=0.0,
                                    baseline_std=0.1, per_taxel_baseline_mean=offset)
    assert np.allclose(record["force_xyz_sensor"], [2.067, 0.0, 0.0])
    assert np.allclose(record["force_xyz_sensor_calibrated"], [2.0, 0.0, 0.0])
    assert np.allclose(record["force_xyz_world_calibrated"], [2.0, 0.0, 0.0])
    assert np.allclose(record["force_on_object_sensor_calibrated"], [-2.0, 0.0, 0.0])
    assert np.allclose(record["force_on_object_world_calibrated"], [-2.0, 0.0, 0.0])


def test_build_frame_record_calibrated_fields_none_without_baseline_offset():
    row = {"t": 1.0, "image_paths": {}, "depth_paths": {},
           "rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
           "tactile_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
           "forces": [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
    record = de.build_frame_record(row, tactile_offset=IDENTITY_POSE, baseline_mean=0.0,
                                    baseline_std=0.1)
    assert record["force_xyz_sensor_calibrated"] is None
    assert record["force_xyz_world_calibrated"] is None
    assert record["force_on_object_sensor_calibrated"] is None
    assert record["force_on_object_world_calibrated"] is None


def test_snap_point_to_mesh_returns_nearest():
    mesh_points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    nearest = de.snap_point_to_mesh(np.array([0.9, 0.1, 0.0]), mesh_points)
    assert np.allclose(nearest, [1.0, 0.0, 0.0])


def test_build_session_metadata_includes_t_world_mesh_when_given():
    camera_meta = {
        "104122064031": {"color_intrinsics": {"fx": 600.0}, "depth_scale": 0.001},
        "fitted_extrinsics": {"some": "edges"},
        "tag_size_m": 0.018,
        "rig_geometry": {"radius_m": 0.02},
        "git_commit": "abc123",
    }
    mesh_alignment = {
        "s": 0.99, "R": np.eye(3).tolist(), "t": [0.1, 0.2, 0.3],
        "mesh_path": "data/meshes/obj.obj",
        "board_tag_id": 10,
        "plane_point": [0.0, 0.0, 0.0],
        "plane_normal": [0.0, 0.0, 1.0],
    }
    metadata = de.build_session_metadata(camera_meta, mesh_alignment)
    assert metadata["T_world_mesh"] == {"s": 0.99, "R": np.eye(3).tolist(), "t": [0.1, 0.2, 0.3]}
    assert metadata["mesh_path"] == "data/meshes/obj.obj"
    assert metadata["board_pose"]["board_tag_id"] == 10
    assert metadata["camera_intrinsics"]["104122064031"]["depth_scale"] == 0.001
    assert "fitted_extrinsics" not in metadata["camera_intrinsics"]
    assert metadata["camera_extrinsics"] == {"some": "edges"}
    assert metadata["git_commit"] == "abc123"


def test_build_session_metadata_none_fields_when_no_mesh_alignment():
    camera_meta = {"104122064031": {}, "fitted_extrinsics": {}, "tag_size_m": 0.018,
                   "rig_geometry": {}, "git_commit": None}
    metadata = de.build_session_metadata(camera_meta, mesh_alignment=None)
    assert metadata["T_world_mesh"] is None
    assert metadata["mesh_path"] is None
    assert metadata["board_pose"] is None


def test_build_frame_record_null_pose_exports_as_none():
    row = {"t": 1.0, "image_paths": {"c": "a.png"}, "depth_paths": {"c": None},
           "rig_pose": None, "tactile_pose": None, "forces": None}
    record = de.build_frame_record(row, tactile_offset=IDENTITY_POSE, baseline_mean=0.0,
                                    baseline_std=0.1)
    assert record["T_world_rig"] is None
    assert record["T_world_tactile"] is None
    assert record["force_xyz_world"] is None
    assert record["force_xyz_sensor"] is None
    assert record["force_on_object_world"] is None
    assert record["force_on_object_sensor"] is None
    assert record["contact_flag"] is False


def test_build_frame_record_contact_point_snapped_when_mesh_given():
    tactile_pose_json = _pose_json(np.eye(3), [0.9, 0.1, 0.0])
    row = {"t": 1.0, "image_paths": {}, "depth_paths": {},
           "rig_pose": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
           "tactile_pose": tactile_pose_json,
           "forces": [[100.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
    mesh_points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    record = de.build_frame_record(row, tactile_offset=IDENTITY_POSE, baseline_mean=0.0,
                                    baseline_std=0.1, contact_k=3.0, mesh_points=mesh_points)
    assert record["contact_flag"] is True
    assert np.allclose(record["contact_point_raw"], [0.9, 0.1, 0.0])
    assert np.allclose(record["contact_point_snapped"], [1.0, 0.0, 0.0])
    assert np.allclose(record["force_on_object_sensor"], [-100.0, 0.0, 0.0])
    assert np.allclose(record["force_on_object_world"], [-100.0, 0.0, 0.0])


def test_build_frame_record_uses_pose_field_and_tactile_field_when_given():
    # Phase 8 (2026-08-24): dataset_export needs to be able to read a
    # smooth_session.py-augmented manifest's 'rig_pose_smoothed'/
    # 'tactile_pose_smoothed' fields instead of the raw ones, so the
    # contact-point-to-mesh check can run against the corrected/smoothed
    # trajectory -- same pose_field/tactile_field convention playback_session.py
    # already added in Phase 7, threaded through here rather than duplicated.
    row = {"t": 1.0, "image_paths": {}, "depth_paths": {},
           "rig_pose": _pose_json(np.eye(3), [9.0, 9.0, 9.0]),
           "tactile_pose": _pose_json(np.eye(3), [9.0, 9.0, 9.0]),
           "rig_pose_smoothed": _pose_json(np.eye(3), [0.0, 0.0, 0.0]),
           "tactile_pose_smoothed": _pose_json(np.eye(3), [0.5, 0.0, 0.0]),
           "forces": [[100.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
    record = de.build_frame_record(row, tactile_offset=(np.eye(3), np.array([.5, 0, 0])), baseline_mean=0.0,
                                    baseline_std=0.1, pose_field='rig_pose_smoothed',
                                    tactile_field='tactile_pose_smoothed')
    assert np.allclose(record["T_world_rig"]["t"], [0.0, 0.0, 0.0])
    assert np.allclose(record["T_world_tactile"]["t"], [0.5, 0.0, 0.0])
    assert np.allclose(record["contact_point_raw"], [0.5, 0.0, 0.0])


def test_export_dataset_round_trip_on_synthetic_session():
    with tempfile.TemporaryDirectory() as session_dir:
        camera_meta = {"104122064031": {"depth_scale": 0.001}, "fitted_extrinsics": {},
                       "tag_size_m": 0.018, "rig_geometry": {}, "git_commit": "deadbeef"}
        with open(os.path.join(session_dir, "camera_meta.json"), "w") as f:
            json.dump(camera_meta, f)

        theta = np.pi / 2
        R_tactile = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                               [np.sin(theta), np.cos(theta), 0.0],
                               [0.0, 0.0, 1.0]])
        rows = [
            {"t": 0.0, "image_paths": {}, "depth_paths": {},
             "rig_pose": _pose_json(np.eye(3), [0, 0, 0]),
             "tactile_pose": _pose_json(R_tactile, [0, 0, 0]),
             "forces": [[0.0, 0.0, 0.0]] * 4},
            {"t": 0.5, "image_paths": {}, "depth_paths": {},
             "rig_pose": _pose_json(np.eye(3), [0, 0, 0]),
             "tactile_pose": _pose_json(R_tactile, [0, 0, 0]),
             "forces": [[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
            {"t": 1.0, "image_paths": {}, "depth_paths": {},
             "rig_pose": None, "tactile_pose": None, "forces": None},
            {"t": 1.5, "image_paths": {}, "depth_paths": {},
             "rig_pose": _pose_json(np.eye(3), [0, 0, 0]),
             "tactile_pose": _pose_json(R_tactile, [0, 0, 0]),
             "forces": [[50.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
        ]
        with open(os.path.join(session_dir, "manifest.jsonl"), "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        dataset = de.export_dataset(session_dir, mesh_alignment=None,
                                     baseline_duration_s=1.0, contact_k=3.0)

        assert len(dataset["frames"]) == 4
        for key in ("t", "rgb_paths", "depth_paths", "T_world_rig", "T_world_tactile",
                    "force_xyz_world", "force_xyz_sensor", "force_on_object_world",
                    "force_on_object_sensor", "contact_flag"):
            assert key in dataset["frames"][0], f"missing field {key}"

        # missing-pose frame (row index 2) exports as explicit nulls, not dropped/held-last.
        gap_frame = dataset["frames"][2]
        assert gap_frame["T_world_rig"] is None
        assert gap_frame["T_world_tactile"] is None
        assert gap_frame["force_xyz_world"] is None
        assert gap_frame["contact_flag"] is False

        # contact flag matches the synthetic force profile: baseline-only rows 0-1 (t<=1.0s)
        # stay below threshold, the big spike at t=1.5 (outside the baseline window) trips it.
        assert dataset["frames"][0]["contact_flag"] is False
        assert dataset["frames"][1]["contact_flag"] is False
        assert dataset["frames"][3]["contact_flag"] is True

        # world/sensor force pair consistent under the known 90deg-about-Z tactile rotation.
        spike = dataset["frames"][3]
        assert np.allclose(spike["force_xyz_sensor"], [50.0, 0.0, 0.0])
        assert np.allclose(spike["force_xyz_world"], [0.0, 50.0, 0.0], atol=1e-6)
        assert np.allclose(spike["force_on_object_sensor"], [-50.0, 0.0, 0.0])
        assert np.allclose(spike["force_on_object_world"], [0.0, -50.0, 0.0], atol=1e-6)

        assert dataset["metadata"]["git_commit"] == "deadbeef"
        assert dataset["metadata"]["T_world_mesh"] is None

        # baseline mean is reported alongside std (rows 0-1: magnitudes [0.0, 0.1]).
        assert abs(dataset["baseline_mean"] - 0.05) < 1e-9

        # per-taxel baseline offset (rows 0-1's own forces averaged elementwise) is exported
        # at the session level and applied to produce the calibrated per-frame fields.
        expected_offset = [[0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        assert np.allclose(dataset["baseline_force_offset"], expected_offset)
        assert np.allclose(spike["force_xyz_sensor_calibrated"], [49.95, 0.0, 0.0])
        assert np.allclose(spike["force_on_object_world_calibrated"], [0.0, -49.95, 0.0],
                            atol=1e-6)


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



# ---- absolute contact threshold (added 2026-10-11) ----
#
# The k-sigma rule assumes the sensor returns to its pre-session resting level
# between contacts. On the first C10 take it did not: resting |resultant|
# stepped 0.065 -> ~0.115-0.18 N after poke 1 and stayed there, so mean + 3*sigma
# (sigma ~ 0.0027 N) sat below the inter-poke rest and merged all 5 pokes into
# one 690-frame event. No k separates them.


def _forces(magnitude):
    """A (4,3) reading whose resultant has the given magnitude along +z."""
    f = np.zeros((4, 3))
    f[0, 2] = magnitude
    return f.tolist()


def test_contact_threshold_overrides_k_sigma():
    # k-sigma would flag this (0.13 well above 0.065 + 3*0.003); the absolute
    # threshold must not.
    assert de.derive_contact_flag(_forces(0.13), 0.065, 0.003, k=3.0) is True
    assert de.derive_contact_flag(_forces(0.13), 0.065, 0.003, k=3.0,
                                   threshold=0.3) is False


def test_contact_threshold_still_flags_a_real_poke():
    assert de.derive_contact_flag(_forces(2.0), 0.065, 0.003, k=3.0,
                                   threshold=0.3) is True


def test_contact_threshold_ignores_baseline_entirely():
    # Same reading, wildly different baselines -> same verdict under the override.
    for mean, std in ((0.0, 1e-9), (0.74, 0.79), (5.0, 2.0)):
        assert de.derive_contact_flag(_forces(2.0), mean, std, threshold=0.3) is True
        assert de.derive_contact_flag(_forces(0.1), mean, std, threshold=0.3) is False


def test_contact_threshold_is_strict_inequality_at_the_boundary():
    assert de.derive_contact_flag(_forces(0.3), 0.0, 1e-9, threshold=0.3) is False
    assert de.derive_contact_flag(_forces(0.3001), 0.0, 1e-9, threshold=0.3) is True


def test_no_threshold_keeps_the_k_sigma_behaviour():
    assert de.derive_contact_flag(_forces(0.13), 0.065, 0.003, k=3.0,
                                   threshold=None) is True
    assert de.derive_contact_flag(_forces(0.066), 0.065, 0.003, k=3.0,
                                   threshold=None) is False


def test_contact_threshold_handles_missing_forces():
    assert de.derive_contact_flag(None, 0.0, 1.0, threshold=0.3) is False


def test_the_real_c10_separation_is_recovered():
    """The actual numbers from the 2026-10-11 take, as a regression."""
    inter_poke_rest = [0.115, 0.137, 0.149, 0.180]
    poke_peaks = [2.01, 2.46, 2.51, 1.82, 2.43]
    for v in inter_poke_rest:
        assert de.derive_contact_flag(_forces(v), 0.0653, 0.00274,
                                       threshold=0.3) is False, v
        # ...and that the k-sigma rule genuinely fails on them, which is the
        # whole reason this option exists.
        assert de.derive_contact_flag(_forces(v), 0.0653, 0.00274, k=3.0) is True, v
    for v in poke_peaks:
        assert de.derive_contact_flag(_forces(v), 0.0653, 0.00274,
                                       threshold=0.3) is True, v



# ---- snap-plausibility guard (added 2026-10-11) ----
#
# --mesh is transformed by --mesh-alignment into world, so it must be given in
# MESH coordinates. Passing plush_template_world.obj (already world) applies
# the transform twice and puts the mesh ~43cm away. Nothing failed: the export
# completed and every frame got a contact point. Only computing the raw->
# snapped distance by hand revealed it.


def _frame(raw, snapped):
    return {'contact_point_raw': list(raw), 'contact_point_snapped': list(snapped)}


def test_snap_check_passes_on_plausible_distances():
    frames = [_frame((0, 0, 0), (0.01, 0, 0)), _frame((0, 0, 0), (0.03, 0, 0))]
    assert abs(de.check_snap_plausibility(frames) - 0.02) < 1e-9


def test_snap_check_raises_on_the_real_failure_distance():
    # The actual numbers from the 2026-10-11 mistake: ~0.43 m median.
    frames = [_frame((0, 0, 0), (0.43, 0, 0))] * 5
    try:
        de.check_snap_plausibility(frames)
    except ValueError as exc:
        assert 'WORLD coordinates' in str(exc), str(exc)
        assert '430 mm' in str(exc), str(exc)
    else:
        raise AssertionError('guard did not fire on a 430 mm median snap')


def test_snap_check_uses_median_not_max():
    # One far outlier must not trip the guard; the bulk being fine is what matters.
    frames = [_frame((0, 0, 0), (0.01, 0, 0))] * 9 + [_frame((0, 0, 0), (5.0, 0, 0))]
    assert de.check_snap_plausibility(frames) is not None


def test_snap_check_respects_c9_reference_distance():
    # C9 measured a 34.4 mm median against the default 100 mm limit.
    frames = [_frame((0, 0, 0), (0.0344, 0, 0))] * 5
    assert abs(de.check_snap_plausibility(frames) - 0.0344) < 1e-9


def test_snap_check_can_be_disabled():
    frames = [_frame((0, 0, 0), (0.43, 0, 0))] * 5
    assert abs(de.check_snap_plausibility(frames, limit_m=None) - 0.43) < 1e-9


def test_snap_check_ignores_frames_without_contact_points():
    frames = [{'contact_point_raw': None, 'contact_point_snapped': None},
              _frame((0, 0, 0), (0.02, 0, 0))]
    assert abs(de.check_snap_plausibility(frames) - 0.02) < 1e-9


def test_snap_check_returns_none_when_nothing_to_check():
    assert de.check_snap_plausibility([]) is None
    assert de.check_snap_plausibility(
        [{'contact_point_raw': None, 'contact_point_snapped': None}]) is None



# --- contact proximity criterion (2026-11-02) ---------------------------------
# `contact_flag` was force-only, so setting the rig tip down on the TABLE registered as
# contact. On the YellowToast take that produced a 6-frame event at 123.0-123.5 s carrying
# the session's LARGEST force (0.726 N) while the tip sat ~150 mm from the nearest template
# vertex and 2-6 mm above the table. The contact-points-above-the-table audit passes such an
# event happily -- a tabletop IS above the table -- so force alone cannot be the rule.

_PROX_MESH = np.zeros((1, 3))          # a one-vertex "mesh" at the origin
_HARD_PRESS = [[0.0, 0.0, 1.0]]        # |resultant| = 1.0 N
_FEATHER = [[0.0, 0.0, 0.001]]


def _prox_flag(forces, tip, max_d):
    return de.derive_contact_flag(forces, baseline_mean=0.0, baseline_std=1e-6,
                                  threshold=0.1, tip_point=tip,
                                  mesh_points=_PROX_MESH, max_distance_m=max_d)


def test_contact_proximity_force_on_the_object_is_contact():
    assert _prox_flag(_HARD_PRESS, [0.0, 0.0, 0.01], 0.03) is True


def test_contact_proximity_large_force_far_from_object_is_not_contact():
    # the tabletop tap: biggest force in the session, 150 mm away
    assert _prox_flag(_HARD_PRESS, [0.0, 0.0, 0.150], 0.03) is False


def test_contact_proximity_close_but_no_force_is_not_contact():
    assert _prox_flag(_FEATHER, [0.0, 0.0, 0.001], 0.03) is False


def test_contact_proximity_unknown_tip_cannot_confirm_contact():
    # a frame with no solved rig pose has no tip position; with proximity enabled the honest
    # answer is "not confirmed on the object", not "contact"
    assert _prox_flag(_HARD_PRESS, None, 0.03) is False


def test_contact_proximity_disabled_reproduces_force_only_rule():
    # max_distance_m=None must leave every pre-existing package's semantics unchanged
    for tip in ([0.0, 0.0, 0.01], [0.0, 0.0, 10.0], None):
        assert de.derive_contact_flag(_HARD_PRESS, 0.0, 1e-6, threshold=0.1, tip_point=tip,
                                      mesh_points=_PROX_MESH, max_distance_m=None) is True


def test_contact_proximity_without_a_mesh_cannot_be_applied():
    assert de.derive_contact_flag(_HARD_PRESS, 0.0, 1e-6, threshold=0.1,
                                  tip_point=[0.0, 0.0, 10.0], mesh_points=None,
                                  max_distance_m=0.03) is True


def test_contact_proximity_boundary_is_inclusive():
    assert _prox_flag(_HARD_PRESS, [0.0, 0.0, 0.03], 0.03) is True


def test_contact_proximity_applies_to_the_k_sigma_rule_too():
    assert de.derive_contact_flag(_HARD_PRESS, baseline_mean=0.0, baseline_std=1e-6, k=3.0,
                                  threshold=None, tip_point=[0.0, 0.0, 0.150],
                                  mesh_points=_PROX_MESH, max_distance_m=0.03) is False


def test_distance_to_mesh_takes_the_nearest_vertex():
    mesh = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    assert abs(de.distance_to_mesh([0.9, 0.0, 0.0], mesh) - 0.1) < 1e-9


def test_distance_to_mesh_is_none_without_inputs():
    assert de.distance_to_mesh(None, np.zeros((1, 3))) is None
    assert de.distance_to_mesh([0.0, 0.0, 0.0], None) is None


if __name__ == "__main__":
    run_all()

