"""Multi-camera rig-pose fusion (plan step 6): combine each camera's independent
camera->rig_center estimate (multi_cam_rig_pose.best_rig_estimate, step 4) into one
world-frame pose, weighted by detection confidence, with light temporal smoothing
across frames.

World frame is defined as one chosen camera's own frame (--world-serial in
rig_fusion_live.py) -- there's no separate "world" reference target on this rig,
so picking a camera avoids introducing an unmeasured transform. Cross-camera
transforms come from compute_extrinsics.py's fitted_extrinsics.json (plan step 5).
That fit has NOT been checked against a tape-measured baseline yet (see the plan's
"Note on step 5 verification" -- deferred to after the step 7 robustness pass), so
fused poses inherit whatever error that leaves in the extrinsics.

No IMU on the D415 (CLAUDE.md) -- nothing to fuse against for filling gaps, so
expect more noise at grazing tag angles or longer range, and no gap-filling
prediction here (that would need step 7's explicit no-pose handling to decide
when a gap should hold, reset, or report "no pose" instead of smoothing through
it).
"""
import json
from collections import deque

import numpy as np

import extrinsics_fit as ef
import rig_geometry as rg


def parse_fitted_extrinsics(raw):
    """{'camA->camB': {'R':.., 't':..}, ...} -> {(cam_a, cam_b): (R, t)} -- the
    pure parsing half of load_fitted_extrinsics, split out so callers that already
    have the dict in memory (e.g. board_pose.py reading it back out of a session's
    camera_meta.json rather than re-reading the possibly-since-changed live
    fitted_extrinsics.json) don't have to round-trip it through a temp file."""
    edges = {}
    for key, value in raw.items():
        cam_a, cam_b = key.split('->')
        edges[(cam_a, cam_b)] = (np.array(value['R']), np.array(value['t']))
    return edges


def load_fitted_extrinsics(path):
    """Load compute_extrinsics.py's output JSON into {(cam_a, cam_b): (R, t)},
    where (R, t) transforms points in cam_b's frame into cam_a's frame (matches
    rig_geometry.relative_camera_pose's convention: R_a_b/t_a_b)."""
    with open(path) as f:
        raw = json.load(f)
    return parse_fitted_extrinsics(raw)


def resolve_world_transform(edges, world_serial, target_serial):
    """Find the (R_world_target, t_world_target) transform that maps
    target_serial's frame into world_serial's frame, searching the (possibly
    partial) pairwise-extrinsics graph in `edges`. Each recorded edge is usable
    in both directions (inverted via rig_geometry.invert_pose when traversed
    backwards), and a path through intermediate cameras is composed when no
    direct edge exists. Breadth-first, so a direct edge is always preferred over
    a longer composed path when both exist.
    """
    if world_serial == target_serial:
        return np.eye(3), np.zeros(3)

    neighbors = {}
    for (a, b), (R, t) in edges.items():
        neighbors.setdefault(a, []).append((b, R, t))
        R_inv, t_inv = rg.invert_pose(R, t)
        neighbors.setdefault(b, []).append((a, R_inv, t_inv))

    visited = {world_serial}
    queue = deque([(world_serial, np.eye(3), np.zeros(3))])
    while queue:
        node, R_world_node, t_world_node = queue.popleft()
        if node == target_serial:
            return R_world_node, t_world_node
        for neighbor, R_node_neighbor, t_node_neighbor in neighbors.get(node, []):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            R_world_neighbor, t_world_neighbor = rg.compose_poses(
                R_world_node, t_world_node, R_node_neighbor, t_node_neighbor)
            queue.append((neighbor, R_world_neighbor, t_world_neighbor))

    raise ValueError(f"resolve_world_transform: no path from {world_serial!r} to "
                      f"{target_serial!r} in edges {sorted(edges.keys())}")


def build_world_transforms(edges, world_serial, camera_serials):
    """Convenience wrapper: resolve_world_transform for every camera in
    `camera_serials`, as a {serial: (R_world_cam, t_world_cam)} dict."""
    return {serial: resolve_world_transform(edges, world_serial, serial)
            for serial in camera_serials}


def estimate_weight(reproj_err_px, num_tags_seen, eps=1e-6):
    """Confidence weight for one camera's rig-pose estimate this frame. Plan
    step 6 calls for weighting by reprojection error and corner count; a
    decoded AprilTag always contributes all 4 corners (cv2.aruco only returns
    fully-decoded markers, never partial ones), so corner count carries no
    signal here -- `num_tags_seen` (how many of the known tags this camera saw
    at once, see multi_cam_rig_pose.best_rig_estimate) stands in as the
    available proxy alongside reprojection error. Both grazing angles and
    longer range tend to raise reprojection error and lower tag count, so both
    push weight down together, matching the plan's noise expectation.
    """
    return num_tags_seen / (reproj_err_px ** 2 + eps)


def fuse_rig_estimates(estimates, world_transforms):
    """Combine each camera's camera->rig_center estimate into one world-frame
    rig pose.

    estimates: {serial: {'R_cam_rig', 't_cam_rig', 'reproj_err_px',
        'num_tags_seen'}} -- one entry per camera that saw a known tag this
        frame (see multi_cam_rig_pose.best_rig_estimate); cameras with no
        estimate this frame should simply be absent.
    world_transforms: {serial: (R_world_cam, t_world_cam)} -- see
        build_world_transforms; must have an entry for every serial that
        appears in `estimates`.

    Returns {'R': R_world_rig, 't': t_world_rig, 'weights': {serial: weight}},
    or None if `estimates` is empty (no camera saw the rig this frame).
    """
    if not estimates:
        return None

    world_poses = []
    weights = []
    per_camera_weight = {}
    for serial, est in estimates.items():
        R_world_cam, t_world_cam = world_transforms[serial]
        R_world_rig, t_world_rig = rg.compose_poses(
            R_world_cam, t_world_cam, est['R_cam_rig'], est['t_cam_rig'])
        weight = estimate_weight(est['reproj_err_px'], est.get('num_tags_seen', 1))
        world_poses.append((R_world_rig, t_world_rig))
        weights.append(weight)
        per_camera_weight[serial] = weight

    R_fused, t_fused = ef.average_relative_poses(world_poses, weights=weights)
    return {'R': R_fused, 't': t_fused, 'weights': per_camera_weight}


class TemporalSmoother:
    """Light exponential-moving-average smoothing of the fused pose across
    frames (plan step 6). `alpha` is the weight given to the newest estimate --
    alpha=1.0 disables smoothing (always replace), smaller alpha smooths more
    but lags more. Only ever blends two actual estimates; does not extrapolate
    through a missing frame -- callers decide what to do when there is no fused
    estimate to feed in (step 7's explicit no-pose handling).
    """

    def __init__(self, alpha=0.5):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"TemporalSmoother: alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self._R = None
        self._t = None

    def reset(self):
        self._R = None
        self._t = None

    def update(self, R, t):
        R, t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
        if self._R is None:
            self._R, self._t = R, t
            return self._R, self._t
        self._R, self._t = ef.average_relative_poses(
            [(self._R, self._t), (R, t)], weights=[1.0 - self.alpha, self.alpha])
        return self._R, self._t
