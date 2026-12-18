"""Assert-based tests for rig_fusion_live.py's --publish-ros helper (no pytest in this env --
run directly: `python3 scripts/rig_tracking/test_rig_fusion_live.py`)."""
import numpy as np
import rospy
import rospy.rostime as rostime

import rig_fusion as rf
import rig_fusion_live as rfl
import rig_kalman as rk

rostime.set_rostime_initialized(True)


def test_identity_pose():
    msg = rfl.build_rig_pose_msg(np.eye(3), np.array([0.1, 0.2, 0.3]), "cam1",
                                  rospy.Time.from_sec(5.0))
    assert msg.header.frame_id == "cam1"
    assert msg.header.stamp.to_sec() == 5.0
    assert np.allclose([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
                        [0.1, 0.2, 0.3])
    assert np.allclose([msg.pose.orientation.x, msg.pose.orientation.y,
                         msg.pose.orientation.z, msg.pose.orientation.w], [0, 0, 0, 1])


def test_90deg_yaw_rotation():
    # Rotation by 90 deg about Z: quaternion (0, 0, sin(45deg), cos(45deg))
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    msg = rfl.build_rig_pose_msg(R, np.zeros(3), "world", rospy.Time.from_sec(0.0))
    q = [msg.pose.orientation.x, msg.pose.orientation.y,
         msg.pose.orientation.z, msg.pose.orientation.w]
    expected = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    assert np.allclose(q, expected, atol=1e-9), f"expected {expected}, got {q}"


def test_quaternion_is_unit_norm():
    R = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])
    msg = rfl.build_rig_pose_msg(R, np.zeros(3), "world", rospy.Time.from_sec(0.0))
    q = [msg.pose.orientation.x, msg.pose.orientation.y,
         msg.pose.orientation.z, msg.pose.orientation.w]
    assert abs(np.linalg.norm(q) - 1.0) < 1e-9, f"quaternion not unit norm: {q}"


def test_should_record_first_call_always_true():
    assert rfl.should_record(None, now=100.0, record_hz=10.0) is True


def test_should_record_true_once_interval_elapsed():
    # record_hz=10 -> 0.1s interval; 0.1s elapsed is exactly enough
    assert rfl.should_record(last_record_time=100.0, now=100.1, record_hz=10.0) is True


def test_should_record_false_before_interval_elapsed():
    assert rfl.should_record(last_record_time=100.0, now=100.05, record_hz=10.0) is False


def test_build_smoother_ema_returns_temporal_smoother_with_alpha():
    smoother = rfl.build_smoother('ema', alpha=0.3)
    assert isinstance(smoother, rf.TemporalSmoother)
    assert smoother.alpha == 0.3


def test_build_smoother_kalman_returns_rig_pose_kalman_filter():
    smoother = rfl.build_smoother('kalman', alpha=0.5)
    assert isinstance(smoother, rk.RigPoseKalmanFilter)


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


# ---- live-window elapsed timer (added 2026-10-11) ----
#
# The first C10 take drifted hard from Phase 11's pre-committed protocol -- a
# 17.4 s rest hold instead of 45 s, and 5 pokes instead of 4 -- because the
# window gave the operator no sense of elapsed time. These cover the pure
# formatting/placement helpers; the cv2 drawing itself is left untested, same
# precedent as the rest of this module's rendering code.


def test_format_elapsed_zero():
    assert rfl.format_elapsed(0.0) == "00:00"


def test_format_elapsed_counts_seconds_and_minutes():
    assert rfl.format_elapsed(7.0) == "00:07"
    assert rfl.format_elapsed(45.0) == "00:45"
    assert rfl.format_elapsed(59.9) == "00:59"
    assert rfl.format_elapsed(60.0) == "01:00"
    assert rfl.format_elapsed(91.4) == "01:31"


def test_format_elapsed_truncates_rather_than_rounds():
    # 44.9 s must not read "00:45" -- the operator would release the rest hold
    # a beat early, and the whole point is matching the script.
    assert rfl.format_elapsed(44.9) == "00:44"


def test_format_elapsed_clamps_negative():
    assert rfl.format_elapsed(-3.0) == "00:00"


def test_format_elapsed_past_an_hour():
    assert rfl.format_elapsed(3671.0) == "61:11"


def test_timer_box_is_horizontally_centred():
    rect, _ = rfl.timer_box_rect((480, 640), (200, 40))
    x0, _, x1, _ = rect
    assert abs((x0 + x1) // 2 - 320) <= 1, rect


def test_timer_box_stays_inside_the_image():
    for shape in [(480, 640), (100, 120), (40, 60)]:
        rect, origin = rfl.timer_box_rect(shape, (200, 40))
        x0, y0, x1, y1 = rect
        assert 0 <= x0 < x1 <= shape[1], (shape, rect)
        assert 0 <= y0 < y1 <= shape[0], (shape, rect)
        assert 0 <= origin[0] <= shape[1] and 0 <= origin[1] <= shape[0], (shape, origin)


def test_timer_text_origin_sits_on_the_box_baseline():
    rect, origin = rfl.timer_box_rect((480, 640), (200, 40), padding=10)
    x0, _, _, y1 = rect
    assert origin == (x0 + 10, y1 - 10), (rect, origin)


def test_timer_box_grows_with_the_text():
    small, _ = rfl.timer_box_rect((480, 640), (100, 30))
    large, _ = rfl.timer_box_rect((480, 640), (300, 30))
    assert (large[2] - large[0]) > (small[2] - small[0])


def test_draw_timer_marks_the_box_and_preserves_shape():
    import numpy as _np
    img = _np.full((480, 640, 3), 128, dtype=_np.uint8)
    before = img.copy()
    out = rfl.draw_timer(img, 45.0)
    assert out.shape == before.shape
    assert not _np.array_equal(out, before), "draw_timer must actually draw"
    # bottom rows are far from a top-centre box and must be untouched
    assert _np.array_equal(out[-50:], before[-50:])


if __name__ == "__main__":
    run_all()
