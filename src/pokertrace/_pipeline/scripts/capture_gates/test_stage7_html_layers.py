"""Tests for stage7_html_layers.

The gate exists because of Known Issue 13: `playback_session.tactile_pose_for_row` branches
on `field in row`, so a `tactile_pose` key present with a NULL value returns None rather than
deriving -- silently removing the tactile point, the tactile trail AND the force arrows. The
export still succeeds and the file still opens, so the only way to know is to count.

The null-key case is therefore the single most important test here: a row carrying
`tactile_pose: null` must count as EMPTY, not as present.
"""
import json
import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from stage7_html_layers import (count_layers, extract_scene_data,  # noqa: E402
                                truthy_point)


class TestTruthyPoint(unittest.TestCase):
    def test_none_is_empty(self):
        self.assertFalse(truthy_point(None))

    def test_empty_list_is_empty(self):
        self.assertFalse(truthy_point([]))

    def test_list_with_a_none_is_empty(self):
        """A half-written point is not a point."""
        self.assertFalse(truthy_point([1.0, None, 3.0]))

    def test_populated_list_is_truthy(self):
        self.assertTrue(truthy_point([1.0, 2.0, 3.0]))

    def test_all_zero_point_is_truthy(self):
        """The world origin is a legitimate position; 0,0,0 must not read as absent."""
        self.assertTrue(truthy_point([0.0, 0.0, 0.0]))


class TestExtractSceneData(unittest.TestCase):
    def test_extracts_const_declaration(self):
        html = '<script>const SCENE_DATA = {"timeline": [{"a": 1}]};</script>'
        self.assertEqual(extract_scene_data(html)['timeline'], [{'a': 1}])

    def test_extracts_window_declaration(self):
        html = 'window.SCENE_DATA   =   {"timeline": []}'
        self.assertEqual(extract_scene_data(html)['timeline'], [])

    def test_braces_inside_strings_do_not_end_the_object(self):
        """Brace counting must respect string literals and escapes, or a label
        containing '}' truncates the parse."""
        html = 'var SCENE_DATA = {"label": "a } brace \\" and quote", "timeline": [1]}'
        data = extract_scene_data(html)
        self.assertEqual(data['label'], 'a } brace " and quote')
        self.assertEqual(data['timeline'], [1])

    def test_missing_scene_data_raises(self):
        with self.assertRaises(ValueError):
            extract_scene_data('<html>no payload here</html>')


class TestCountLayers(unittest.TestCase):
    def test_counts_each_layer_independently(self):
        timeline = [
            {'rig_position': [0, 0, 1], 'rig_quaternion': [0, 0, 0, 1],
             'tactile_point': [1, 2, 3], 'force_vector': [0, 0, 1], 'contact_flag': True},
            {'rig_position': [0, 0, 1], 'rig_quaternion': [0, 0, 0, 1],
             'tactile_point': [1, 2, 3], 'force_vector': [0, 0, 1], 'contact_flag': False},
            {},
        ]
        c = count_layers(timeline)
        self.assertEqual(c['rows'], 3)
        self.assertEqual(c['rig_pose'], 2)
        self.assertEqual(c['tactile_point'], 2)
        self.assertEqual(c['force_vector'], 2)
        self.assertEqual(c['contact_flag'], 1)

    def test_null_tactile_pose_counts_as_empty(self):
        """Known Issue 13 in one assertion: the key is PRESENT and the layer is DEAD."""
        timeline = [{'tactile_pose': None} for _ in range(10)]
        self.assertEqual(count_layers(timeline)['tactile_point'], 0)

    def test_rig_pose_needs_both_position_and_quaternion(self):
        timeline = [{'rig_position': [0, 0, 1]}, {'rig_quaternion': [0, 0, 0, 1]}]
        self.assertEqual(count_layers(timeline)['rig_pose'], 0)

    def test_empty_timeline_does_not_divide_by_zero(self):
        c = count_layers([])
        self.assertEqual(c['rows'], 0)
        self.assertEqual(c['tactile_point'], 0)


class TestEndToEnd(unittest.TestCase):
    def test_counts_from_html_text(self):
        timeline = [{'rig_position': [0, 0, 1], 'rig_quaternion': [0, 0, 0, 1],
                     'tactile_point': [1, 2, 3], 'force_vector': [0, 0, 1],
                     'contact_flag': True}]
        html = 'const SCENE_DATA = ' + json.dumps({'timeline': timeline}) + ';'
        c = count_layers(extract_scene_data(html)['timeline'])
        self.assertEqual(
            (c['rows'], c['tactile_point'], c['force_vector'], c['contact_flag']),
            (1, 1, 1, 1))


if __name__ == '__main__':
    unittest.main()
