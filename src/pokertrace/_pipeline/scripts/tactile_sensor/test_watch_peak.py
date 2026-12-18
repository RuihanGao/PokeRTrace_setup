"""Tests for watch_peak.py's live-display formatting.

The ROS subscriber loop stays untested (a manual diagnostic tool, same
precedent as the rest of this module), but `format_live_line` is pure and is
the thing that makes the tool usable at all -- before 2026-10-11 it printed
nothing while running, so "press the sensor and watch the reading respond"
could not actually be done.

Imported without ROS: `watch_peak` imports rospy and xela_msgs at module
scope, so these tests stub them out rather than requiring a sourced workspace.
"""
import os
import sys
import types
import unittest

import numpy as np

sys.modules.setdefault('rospy', types.ModuleType('rospy'))
_xela = types.ModuleType('xela_msgs')
_msg = types.ModuleType('xela_msgs.msg')
_msg.SensorData = object
_xela.msg = _msg
sys.modules.setdefault('xela_msgs', _xela)
sys.modules.setdefault('xela_msgs.msg', _msg)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watch_peak as wp  # noqa: E402


def dev_with(taxel, axis, value, shape=(4, 3)):
    dev = np.zeros(shape)
    dev[taxel, axis] = value
    return dev


class TestFormatLiveLine(unittest.TestCase):
    def test_fixed_width_so_carriage_return_overwrites_cleanly(self):
        short = wp.format_live_line(0.0, np.zeros((4, 3)), 1.0)
        long = wp.format_live_line(123.4, np.full((4, 3), -9.87654), 1.0)
        self.assertEqual(len(short), wp.LINE_WIDTH)
        self.assertEqual(len(long), wp.LINE_WIDTH)

    def test_empty_bar_at_rest(self):
        line = wp.format_live_line(1.0, np.zeros((4, 3)), 1.0)
        self.assertIn("[" + "-" * wp.BAR_WIDTH + "]", line)

    def test_bar_fills_proportionally(self):
        half = wp.format_live_line(1.0, dev_with(0, 2, 0.5), full_scale=1.0)
        filled = half.split("[")[1].split("]")[0].count("#")
        self.assertEqual(filled, wp.BAR_WIDTH // 2)

    def test_bar_clamps_at_full_rather_than_overflowing(self):
        line = wp.format_live_line(1.0, dev_with(0, 2, 50.0), full_scale=1.0)
        bar = line.split("[")[1].split("]")[0]
        self.assertEqual(len(bar), wp.BAR_WIDTH)
        self.assertEqual(bar.count("#"), wp.BAR_WIDTH)

    def test_names_the_largest_signed_axis(self):
        line = wp.format_live_line(1.0, dev_with(2, 1, -0.42), full_scale=1.0)
        self.assertIn("peak taxel 2", line)
        self.assertIn("Fy=-0.4200", line)

    def test_largest_by_absolute_value_not_signed_value(self):
        dev = np.zeros((4, 3))
        dev[1, 0] = 0.10
        dev[3, 2] = -0.90          # bigger in magnitude, negative
        line = wp.format_live_line(1.0, dev, full_scale=1.0)
        self.assertIn("peak taxel 3", line)
        self.assertIn("Fz=-0.9000", line)

    def test_bar_uses_vector_magnitude_not_a_single_axis(self):
        # 3-4-0 triangle: magnitude 0.5, but no single axis exceeds 0.4.
        dev = np.zeros((4, 3))
        dev[0, 0], dev[0, 1] = 0.3, 0.4
        line = wp.format_live_line(1.0, dev, full_scale=0.5)
        filled = line.split("[")[1].split("]")[0].count("#")
        self.assertEqual(filled, wp.BAR_WIDTH)

    def test_reports_every_taxel_magnitude(self):
        line = wp.format_live_line(1.0, dev_with(0, 2, 0.25), full_scale=1.0)
        for i in range(wp.TAXEL_COUNT):
            self.assertIn(f"t{i}:", line)
        self.assertIn("t0:0.250", line)
        self.assertIn("t1:0.000", line)

    def test_shows_elapsed_time(self):
        self.assertIn("t=  7.5s", wp.format_live_line(7.5, np.zeros((4, 3)), 1.0))

    def test_zero_full_scale_does_not_divide_by_zero(self):
        line = wp.format_live_line(1.0, dev_with(0, 0, 0.1), full_scale=0.0)
        self.assertEqual(len(line), wp.LINE_WIDTH)

    def test_accepts_a_flat_12_vector(self):
        flat = np.zeros(12)
        flat[5] = 0.3
        line = wp.format_live_line(1.0, flat, full_scale=1.0)
        self.assertIn("peak taxel 1", line)   # index 5 -> taxel 1, axis 2
        self.assertIn("Fz=+0.3000", line)


if __name__ == '__main__':
    unittest.main(verbosity=2)
