"""Assert-based tests for view_utils.py (no pytest in this env -- run directly:
`python3 scripts/rig_tracking/test_view_utils.py`)."""
import numpy as np

import view_utils as vu


def assert_close(a, b, tol=1e-9, msg=""):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(a, b, atol=tol), f"{msg}: {a} != {b}"


def make_images(h=40, w=60):
    return [np.full((h, w, 3), fill_value=v, dtype=np.uint8) for v in (10, 20, 30)]


def test_tile_grid_shape_no_scale():
    images = make_images(h=40, w=60)
    grid = vu.tile_grid(images, scale=1.0)
    assert grid.shape == (80, 120, 3), f"unexpected shape {grid.shape}"


def test_tile_grid_bottom_tile_centered():
    images = make_images(h=10, w=20)
    grid = vu.tile_grid(images, scale=1.0)
    bottom_row = grid[10:, :, :]
    assert_close(bottom_row[:, :10, :], 0, msg="left pad should be black")
    assert_close(bottom_row[:, 10:30, :], 30, msg="center should be bottom image's value")
    assert_close(bottom_row[:, 30:, :], 0, msg="right pad should be black")


def test_tile_grid_scale_shrinks_output():
    images = make_images(h=40, w=60)
    grid = vu.tile_grid(images, scale=0.5)
    assert grid.shape[0] < 80 and grid.shape[1] < 120, f"expected smaller output, got {grid.shape}"


def test_tile_grid_rejects_wrong_count():
    try:
        vu.tile_grid(make_images()[:2], scale=1.0)
        assert False, "expected ValueError for wrong image count"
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
