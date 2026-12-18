"""Tests for analyze_extrinsic_samples.py's per-pair statistics and grading."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import analyze_extrinsic_samples as aes


def _entry(tag_a=None, tag_b=None, amb_a=False, amb_b=False, err_a=0.3, err_b=0.4):
    return {'cam_a': 'A', 'cam_b': 'B', 'tag_id_a': tag_a, 'tag_id_b': tag_b,
            'ambiguous_a': amb_a, 'ambiguous_b': amb_b,
            'reproj_err_px_a': err_a, 'reproj_err_px_b': err_b}


def test_joint_fraction_counts_only_samples_where_BOTH_cameras_solved_jointly():
    entries = [_entry(), _entry(),                       # both joint
               _entry(tag_a=0), _entry(tag_b=2)]         # one camera fell back
    s = aes.summarize_pair(entries)
    assert s['n_both_joint'] == 2
    assert abs(s['joint_fraction'] - 0.5) < 1e-9


def test_per_camera_and_both_joint_fractions_are_reported_separately():
    """These two are quoted interchangeably in the plans and are not the same number --
    per-camera is always >= both-joint. Conflating them mis-sets the acceptance gate."""
    entries = [_entry(),                      # both joint
               _entry(tag_b=1),               # only A joint
               _entry(tag_b=2),               # only A joint
               _entry(tag_a=0, tag_b=1)]      # neither
    s = aes.summarize_pair(entries)
    assert abs(s['joint_fraction'] - 0.25) < 1e-9
    assert abs(s['joint_fraction_cam_a'] - 0.75) < 1e-9
    assert abs(s['joint_fraction_cam_b'] - 0.25) < 1e-9
    assert s['joint_fraction'] <= min(s['joint_fraction_cam_a'], s['joint_fraction_cam_b'])


def test_ambiguity_is_reported_separately_for_joint_and_fallback_samples():
    """The real 2026-08-28 pattern: jointly-solved samples are 0% ambiguous while
    single-tag fallbacks stay ~100%. Collapsing the two hides the whole finding."""
    entries = ([_entry(amb_a=False, amb_b=False) for _ in range(10)] +
               [_entry(tag_a=0, amb_a=True, amb_b=True) for _ in range(10)])
    s = aes.summarize_pair(entries)
    assert s['ambiguous_fraction_joint'] == 0.0
    assert s['ambiguous_fraction_fallback'] == 1.0


def test_a_sample_is_ambiguous_if_either_camera_is():
    s = aes.summarize_pair([_entry(amb_a=True, amb_b=False)])
    assert s['ambiguous_fraction_joint'] == 1.0


def test_ambiguity_fraction_is_none_when_that_subset_is_empty():
    s = aes.summarize_pair([_entry(), _entry()])
    assert s['ambiguous_fraction_fallback'] is None


def test_median_reprojection_uses_the_worse_of_the_two_cameras():
    s = aes.summarize_pair([_entry(err_a=1.0, err_b=5.0)])
    assert s['median_reproj_px'] == 5.0


def test_a_good_recording_passes():
    entries = [_entry() for _ in range(2000)]
    assert aes.grade_pair(aes.summarize_pair(entries))['ok']


def test_too_few_samples_fails():
    g = aes.grade_pair(aes.summarize_pair([_entry() for _ in range(50)]))
    assert not g['ok']
    assert any('only 50 samples' in r for r in g['reasons'])


def test_low_joint_fraction_fails_even_with_plenty_of_samples():
    # The historical failure: lots of data, but every camera saw one tag at a time.
    entries = ([_entry() for _ in range(300)] +
               [_entry(tag_a=0, amb_a=True, amb_b=True) for _ in range(2700)])
    g = aes.grade_pair(aes.summarize_pair(entries))
    assert not g['ok']
    assert any('joint multi-tag solve fired on only 10%' in r for r in g['reasons'])


def test_gate_accepts_a_recording_matching_the_best_historical_session():
    # The 2026-08-28 post-fix subset measured 27-36% both-joint; a wave at that quality
    # must not be rejected by the default gate, or the bar is unachievable.
    entries = ([_entry() for _ in range(360)] +
               [_entry(tag_a=0, amb_a=True, amb_b=True) for _ in range(640)])
    assert aes.grade_pair(aes.summarize_pair(entries))['ok']


def test_ambiguous_joint_samples_are_flagged_as_a_should_not_happen():
    entries = [_entry(amb_a=True) for _ in range(1000)] + [_entry() for _ in range(1000)]
    g = aes.grade_pair(aes.summarize_pair(entries))
    assert not g['ok']
    assert any('still flagged' in r for r in g['reasons'])


def test_thresholds_are_configurable():
    entries = [_entry() for _ in range(200)]
    assert not aes.grade_pair(aes.summarize_pair(entries))['ok']
    assert aes.grade_pair(aes.summarize_pair(entries), min_samples=100)['ok']


def test_empty_input_does_not_divide_by_zero():
    s = aes.summarize_pair([])
    assert s['total'] == 0 and s['joint_fraction'] == 0.0
    assert s['median_reproj_px'] is None
    assert not aes.grade_pair(s)['ok']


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
