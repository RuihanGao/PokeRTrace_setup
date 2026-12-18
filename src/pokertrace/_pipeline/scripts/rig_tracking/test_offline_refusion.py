"""Assert-based tests for offline_refusion.py (Phase 7, 2026-08-24) -- no pytest in
this env: run directly `python3 scripts/rig_tracking/test_offline_refusion.py`."""
import cv2
import numpy as np

import rig_geometry as rg
from multi_tag_pnp import build_rig_frame_object_points
from offline_refusion import (per_camera_frame_pose, resolve_single_tag_ambiguities,
                               row_observations, seed_pose_for_frame)
from single_tag_pose import apply_generator_canonical_correction, build_object_points

CAMERA_MATRIX = np.array([
    [600.0, 0.0, 320.0],
    [0.0, 600.0, 240.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
DIST_COEFFS = np.zeros(5)
TAG_SIZE = 0.018


def assert_close(a, b, tol=1e-3, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def _project_tag(tag_id, tag_to_rig, R_cam_rig, t_cam_rig):
    rig_frame_points = build_rig_frame_object_points([tag_id], TAG_SIZE, tag_to_rig)[tag_id]
    cam_frame_points = (R_cam_rig @ rig_frame_points.T).T + t_cam_rig
    rvec, _ = cv2.Rodrigues(R_cam_rig)
    image_points, _ = cv2.projectPoints(rig_frame_points, rvec, t_cam_rig, CAMERA_MATRIX, DIST_COEFFS)
    return image_points.reshape(4, 2).astype(np.float32), cam_frame_points


def _make_tags_dict(tag_ids, tag_to_rig, R_cam_rig, t_cam_rig):
    tags_dict = {}
    for tag_id in tag_ids:
        corners, _ = _project_tag(tag_id, tag_to_rig, R_cam_rig, t_cam_rig)
        tags_dict[str(tag_id)] = {'corners': corners.tolist()}
    return tags_dict


def test_per_camera_frame_pose_returns_none_for_no_known_tags():
    tag_to_rig = rg.build_tag_to_rig_transforms()
    result = per_camera_frame_pose({}, TAG_SIZE, tag_to_rig, CAMERA_MATRIX, DIST_COEFFS)
    assert result is None


def test_per_camera_frame_pose_uses_joint_solve_for_two_tags():
    tag_to_rig = rg.build_tag_to_rig_transforms()
    true_rvec = np.array([0.3, -0.2, 0.15])
    R_cam_rig_true, _ = cv2.Rodrigues(true_rvec)
    t_cam_rig_true = np.array([0.01, -0.02, 0.5])

    tags_dict = _make_tags_dict([0, 1], tag_to_rig, R_cam_rig_true, t_cam_rig_true)
    result = per_camera_frame_pose(tags_dict, TAG_SIZE, tag_to_rig, CAMERA_MATRIX, DIST_COEFFS)

    assert result is not None
    assert result['source'] == 'joint'
    assert result['num_tags_seen'] == 2
    assert result['candidates'] is None
    assert_close(result['R_cam_rig'], R_cam_rig_true, tol=1e-3, msg="R_cam_rig")
    assert_close(result['t_cam_rig'], t_cam_rig_true, tol=1e-3, msg="t_cam_rig")
    assert result['reproj_err_px'] < 1e-2


def test_per_camera_frame_pose_single_tag_returns_two_candidates():
    tag_to_rig = rg.build_tag_to_rig_transforms()
    # Near-fronto-parallel single-tag view -- the textbook 2-candidate case.
    R_cam_rig_true, _ = cv2.Rodrigues(np.array([0.05, 0.02, 0.0]))
    t_cam_rig_true = np.array([0.0, 0.0, 0.5])

    tags_dict = _make_tags_dict([0], tag_to_rig, R_cam_rig_true, t_cam_rig_true)
    result = per_camera_frame_pose(tags_dict, TAG_SIZE, tag_to_rig, CAMERA_MATRIX, DIST_COEFFS)

    assert result is not None
    assert result['source'] == 'single'
    assert result['num_tags_seen'] == 1
    assert result['candidates'] is not None
    assert len(result['candidates']) == 2
    assert result['reproj_err_px'] < 1e-2


def test_resolve_single_tag_ambiguities_picks_candidate_closest_to_neighbor():
    anchor_R, _ = cv2.Rodrigues(np.array([0.1, 0.0, 0.0]))
    anchor_t = np.array([0.0, 0.0, 0.5])
    close_R, _ = cv2.Rodrigues(np.array([0.11, 0.01, 0.0]))  # near anchor
    flipped_R = anchor_R @ np.diag([1.0, -1.0, -1.0])  # ~180 deg flip about X

    per_frame = [
        {'camA': {'R_cam_rig': anchor_R, 't_cam_rig': anchor_t, 'reproj_err_px': 0.1,
                   'num_tags_seen': 2, 'source': 'joint', 'candidates': None}},
        {'camA': {'R_cam_rig': flipped_R, 't_cam_rig': anchor_t, 'reproj_err_px': 0.2,
                   'num_tags_seen': 1, 'source': 'single', 'candidates': [
                       {'R_cam_rig': flipped_R, 't_cam_rig': anchor_t, 'reproj_err_px': 0.2},
                       {'R_cam_rig': close_R, 't_cam_rig': anchor_t, 'reproj_err_px': 0.21},
                   ]}},
    ]

    resolved = resolve_single_tag_ambiguities(per_frame, ['camA'])

    assert_close(resolved[1]['camA']['R_cam_rig'], close_R, tol=1e-6,
                 msg="should pick the candidate close to the anchor, not the lower-reproj-error one")
    assert resolved[1]['camA']['flip_repaired'] is True
    # Original input must not be mutated.
    assert_close(per_frame[1]['camA']['R_cam_rig'], flipped_R, tol=1e-9,
                 msg="resolve_single_tag_ambiguities must not mutate its input")


def test_resolve_single_tag_ambiguities_falls_back_to_best_reproj_when_no_anchor():
    R0, _ = cv2.Rodrigues(np.array([0.1, 0.0, 0.0]))
    R1, _ = cv2.Rodrigues(np.array([0.2, 0.0, 0.0]))
    t = np.array([0.0, 0.0, 0.5])
    per_frame = [
        {'camA': {'R_cam_rig': R0, 't_cam_rig': t, 'reproj_err_px': 0.1, 'num_tags_seen': 1,
                   'source': 'single', 'candidates': [
                       {'R_cam_rig': R0, 't_cam_rig': t, 'reproj_err_px': 0.1},
                       {'R_cam_rig': R1, 't_cam_rig': t, 'reproj_err_px': 0.15},
                   ]}},
    ]
    resolved = resolve_single_tag_ambiguities(per_frame, ['camA'])
    assert_close(resolved[0]['camA']['R_cam_rig'], R0, tol=1e-9,
                 msg="no anchor available anywhere in the clip -> keep the lower-reproj-error candidate")
    assert resolved[0]['camA']['flip_repaired'] is False


def test_row_observations_collects_all_camera_tag_pairs_for_known_tags():
    tag_to_rig = rg.build_tag_to_rig_transforms()
    row = {
        'detections': {
            'camA': {'tags': {
                '0': {'corners': [[1, 1], [2, 1], [2, 2], [1, 2]]},
                '99': {'corners': [[5, 5], [6, 5], [6, 6], [5, 6]]},  # unknown tag id
            }},
            'camB': {'tags': {'1': {'corners': [[3, 3], [4, 3], [4, 4], [3, 4]]}}},
        },
    }
    observations = row_observations(row, ['camA', 'camB'], tag_to_rig)

    assert len(observations) == 2, f"unknown tag 99 should be filtered out: {observations}"
    by_key = {(o['serial'], o['tag_id']): o['image_points'] for o in observations}
    assert (0, 99) not in [(o['serial'], o['tag_id']) for o in observations]
    assert_close(by_key[('camA', 0)], [[1, 1], [2, 1], [2, 2], [1, 2]])
    assert_close(by_key[('camB', 1)], [[3, 3], [4, 3], [4, 4], [3, 4]])


def test_row_observations_handles_missing_or_null_detections():
    tag_to_rig = rg.build_tag_to_rig_transforms()
    assert row_observations({}, ['camA'], tag_to_rig) == []
    row = {'detections': {'camA': None, 'camB': {'tags': {}}}}
    assert row_observations(row, ['camA', 'camB'], tag_to_rig) == []


def test_seed_pose_for_frame_returns_none_for_empty_frame():
    world_transforms = {'camA': (np.eye(3), np.zeros(3))}
    assert seed_pose_for_frame({}, world_transforms) is None


def test_seed_pose_for_frame_picks_camera_with_most_tags_then_lowest_reproj_err():
    R_A, _ = cv2.Rodrigues(np.array([0.1, 0.0, 0.0]))
    t_A = np.array([0.0, 0.0, 0.5])
    R_B, _ = cv2.Rodrigues(np.array([0.2, 0.0, 0.0]))
    t_B = np.array([0.0, 0.0, 0.6])
    world_transforms = {'camA': (np.eye(3), np.zeros(3)), 'camB': (np.eye(3), np.zeros(3))}

    # camB saw more tags -> should win regardless of reproj error.
    frame = {
        'camA': {'R_cam_rig': R_A, 't_cam_rig': t_A, 'reproj_err_px': 0.1, 'num_tags_seen': 1},
        'camB': {'R_cam_rig': R_B, 't_cam_rig': t_B, 'reproj_err_px': 0.5, 'num_tags_seen': 2},
    }
    R_seed, t_seed = seed_pose_for_frame(frame, world_transforms)
    assert_close(R_seed, R_B, tol=1e-9)
    assert_close(t_seed, t_B, tol=1e-9)

    # Tied tag count -> lower reproj error wins.
    frame_tied = {
        'camA': {'R_cam_rig': R_A, 't_cam_rig': t_A, 'reproj_err_px': 0.1, 'num_tags_seen': 2},
        'camB': {'R_cam_rig': R_B, 't_cam_rig': t_B, 'reproj_err_px': 0.5, 'num_tags_seen': 2},
    }
    R_seed2, t_seed2 = seed_pose_for_frame(frame_tied, world_transforms)
    assert_close(R_seed2, R_A, tol=1e-9)
    assert_close(t_seed2, t_A, tol=1e-9)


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
