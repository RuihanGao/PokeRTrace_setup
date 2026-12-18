"""Assert-based tests for compute_extrinsics.py (no pytest in this env -- run
directly: `python3 scripts/rig_tracking/test_compute_extrinsics.py`)."""
import json
import os
import tempfile

import numpy as np

import compute_extrinsics as ce


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def make_entry(cam_a, cam_b, R, t, reproj_a=0.1, reproj_b=0.1, tag_a=0, tag_b=1,
               frame_index=1, timestamp=0.0):
    return {
        'timestamp': timestamp,
        'frame_index': frame_index,
        'cam_a': cam_a,
        'cam_b': cam_b,
        'pose_a_b': {'R': np.asarray(R).tolist(), 't': np.asarray(t).tolist()},
        'tag_id_a': tag_a,
        'tag_id_b': tag_b,
        'reproj_err_px_a': reproj_a,
        'reproj_err_px_b': reproj_b,
    }


def write_jsonl(path, entries):
    with open(path, 'w') as f:
        for entry in entries:
            f.write(json.dumps(entry) + '\n')


def test_load_samples_groups_by_pair_preserving_order():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'samples.jsonl')
        entries = [
            make_entry('camA', 'camB', np.eye(3), [1, 0, 0], frame_index=1),
            make_entry('camB', 'camA', np.eye(3), [0, 1, 0], frame_index=2),
            make_entry('camA', 'camB', np.eye(3), [1, 0, 0.1], frame_index=3),
        ]
        write_jsonl(path, entries)

        grouped = ce.load_samples(path)
        assert set(grouped.keys()) == {('camA', 'camB'), ('camB', 'camA')}
        assert len(grouped[('camA', 'camB')]) == 2
        assert len(grouped[('camB', 'camA')]) == 1


def test_load_samples_skips_blank_lines():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'samples.jsonl')
        with open(path, 'w') as f:
            f.write(json.dumps(make_entry('camA', 'camB', np.eye(3), [0, 0, 0])) + '\n')
            f.write('\n')
            f.write(json.dumps(make_entry('camA', 'camB', np.eye(3), [0, 0, 0])) + '\n')

        grouped = ce.load_samples(path)
        assert len(grouped[('camA', 'camB')]) == 2


def test_filter_samples_no_threshold_keeps_all():
    entries = [make_entry('a', 'b', np.eye(3), [0, 0, 0], reproj_a=5.0, reproj_b=5.0)]
    assert ce.filter_samples(entries, None) == entries


def test_filter_samples_drops_high_reprojection_error():
    entries = [
        make_entry('a', 'b', np.eye(3), [0, 0, 0], reproj_a=0.2, reproj_b=0.3),
        make_entry('a', 'b', np.eye(3), [0, 0, 0], reproj_a=5.0, reproj_b=0.3),
        make_entry('a', 'b', np.eye(3), [0, 0, 0], reproj_a=0.2, reproj_b=5.0),
    ]
    filtered = ce.filter_samples(entries, max_reproj_err_px=1.0)
    assert len(filtered) == 1


def test_filter_samples_drops_ambiguous_when_requested():
    entries = [
        make_entry('a', 'b', np.eye(3), [0, 0, 0]),
        make_entry('a', 'b', np.eye(3), [0, 0, 0]),
    ]
    entries[0]['ambiguous_a'] = False
    entries[0]['ambiguous_b'] = False
    entries[1]['ambiguous_a'] = True
    entries[1]['ambiguous_b'] = False

    assert len(ce.filter_samples(entries, None, drop_ambiguous=False)) == 2
    filtered = ce.filter_samples(entries, None, drop_ambiguous=True)
    assert len(filtered) == 1


def test_filter_samples_drop_ambiguous_keeps_records_missing_the_field():
    entries = [make_entry('a', 'b', np.eye(3), [0, 0, 0])]
    filtered = ce.filter_samples(entries, None, drop_ambiguous=True)
    assert len(filtered) == 1


def test_fit_pair_averages_translation_and_rotation():
    entries = [
        make_entry('a', 'b', np.eye(3), [1.0, 2.0, 3.0]),
        make_entry('a', 'b', np.eye(3), [1.2, 1.8, 3.2]),
        make_entry('a', 'b', np.eye(3), [0.8, 2.2, 2.8]),
    ]
    R_avg, t_avg = ce.fit_pair(entries)
    assert_close(R_avg, np.eye(3), tol=1e-9)
    assert_close(t_avg, [1.0, 2.0, 3.0], tol=1e-9)


def test_main_end_to_end_writes_output_json():
    with tempfile.TemporaryDirectory() as tmp:
        input_path = os.path.join(tmp, 'samples.jsonl')
        output_path = os.path.join(tmp, 'fitted.json')
        entries = [
            make_entry('camA', 'camB', np.eye(3), [1.0, 0.0, 0.0]),
            make_entry('camA', 'camB', np.eye(3), [1.0, 0.0, 0.02]),
        ]
        write_jsonl(input_path, entries)

        import sys
        old_argv = sys.argv
        try:
            sys.argv = ['compute_extrinsics.py', '--input', input_path,
                        '--output', output_path]
            ce.main()
        finally:
            sys.argv = old_argv

        assert os.path.exists(output_path)
        with open(output_path) as f:
            result = json.load(f)
        assert 'camA->camB' in result
        assert_close(result['camA->camB']['t'], [1.0, 0.0, 0.01], tol=1e-9)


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
