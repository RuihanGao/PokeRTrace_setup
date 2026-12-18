"""Assert-based tests for baseline_stats.py (no pytest in this env -- run directly:
`python3 scripts/tactile_sensor/test_baseline_stats.py`)."""
import numpy as np

import baseline_stats as bs


def test_mean_and_std_shape_4x3():
    samples = np.zeros((10, 4, 3), dtype=np.float32)
    result = bs.compute_baseline_stats(samples)
    assert result["mean"].shape == (4, 3), f"unexpected mean shape {result['mean'].shape}"
    assert result["std"].shape == (4, 3), f"unexpected std shape {result['std'].shape}"


def test_mean_matches_known_values():
    samples = np.stack([
        np.full((4, 3), 1.0, dtype=np.float32),
        np.full((4, 3), 3.0, dtype=np.float32),
    ])
    result = bs.compute_baseline_stats(samples)
    assert np.allclose(result["mean"], 2.0), f"expected mean 2.0, got {result['mean']}"


def test_std_zero_for_constant_samples():
    samples = np.stack([np.full((4, 3), 5.0, dtype=np.float32) for _ in range(5)])
    result = bs.compute_baseline_stats(samples)
    assert np.allclose(result["std"], 0.0), f"expected std 0.0, got {result['std']}"


def test_std_nonzero_for_varying_samples():
    samples = np.stack([
        np.full((4, 3), 0.0, dtype=np.float32),
        np.full((4, 3), 2.0, dtype=np.float32),
    ])
    result = bs.compute_baseline_stats(samples)
    assert np.allclose(result["std"], 1.0), f"expected std 1.0, got {result['std']}"


def test_rejects_wrong_shape():
    samples = np.zeros((10, 4), dtype=np.float32)
    try:
        bs.compute_baseline_stats(samples)
        assert False, "expected ValueError for wrong-shape samples"
    except ValueError:
        pass


def test_rejects_empty_samples():
    samples = np.zeros((0, 4, 3), dtype=np.float32)
    try:
        bs.compute_baseline_stats(samples)
        assert False, "expected ValueError for empty samples"
    except ValueError:
        pass


def test_compare_to_reference_flags_drift():
    mean = np.zeros((4, 3), dtype=np.float32)
    reference = np.zeros((4, 3), dtype=np.float32)
    reference[2, 2] = 1.0  # taxel 2, Fz reference is far from measured mean
    flags = bs.compare_to_reference(mean, reference, tolerance=0.01)
    assert flags[2, 2], "expected drift flag at taxel 2, axis Fz"
    assert not flags[0, 0], "expected no drift flag at taxel 0, axis Fx"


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
