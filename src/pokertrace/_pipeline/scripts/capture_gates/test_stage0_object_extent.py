"""Tests for stage0_object_extent.

The regression at the bottom is the important one: it reproduces the **published** 108 x 170 px
figure for BrownBird_Sitting's `104122064169` (CLAUDE.md Known Issue 33) from the real still,
through the promoted gate. That pins the convention, so a later refactor cannot quietly change
what "extent" means -- the same practice that settled the template-height gate.
"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stage0_object_extent import (  # noqa: E402
    channel_rule, hue_separation, inset, largest_interior_blob, object_mask, roi_extent,
    score_camera, value_band,
)

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')

DARK_WARM = (60, 75, 95)      # BGR -> H 13, S 93, V 95   (brown fur)
BRIGHT_WARM = (140, 160, 180)  # BGR -> H 15, S 56, V 180  (blond wood)


def scene(object_box=None, extra_boxes=(), size=(480, 640)):
    """A bright-warm table with dark-warm regions painted on it."""
    img = np.zeros((size[0], size[1], 3), np.uint8)
    img[:, :] = BRIGHT_WARM
    for x0, y0, x1, y1 in ([object_box] if object_box else []) + list(extra_boxes):
        img[y0:y1, x0:x1] = DARK_WARM
    return img


class TestValueBand(unittest.TestCase):
    def test_darker_object_takes_an_upper_cap(self):
        band = value_band(90, 160)
        self.assertEqual(band['direction'], 'darker')
        self.assertEqual(band['hi'], 125.0)
        self.assertEqual(band['lo'], 60.0)

    def test_brighter_object_takes_a_lower_floor(self):
        """A pale object on a dark surface must not be silently mis-masked."""
        band = value_band(200, 100)
        self.assertEqual(band['direction'], 'brighter')
        self.assertEqual(band['lo'], 150.0)
        self.assertEqual(band['hi'], 256.0)

    def test_bound_sits_at_the_midpoint_so_the_extent_is_a_lower_bound(self):
        self.assertEqual(value_band(80, 180)['cap'], 130.0)


class TestInset(unittest.TestCase):
    def test_samples_the_middle_not_the_whole_roi(self):
        self.assertEqual(inset((100, 100, 200, 300)), (125, 150, 175, 250))

    def test_inset_of_a_generous_roi_excludes_its_margin(self):
        """The whole point: a generous ROI contains table, and sampling it would raise the
        cap and admit more table."""
        img = scene(object_box=(150, 150, 250, 250))
        roi = (100, 100, 300, 300)      # object occupies the middle quarter
        whole = img[roi[1]:roi[3], roi[0]:roi[2]]
        x0, y0, x1, y1 = inset(roi)
        middle = img[y0:y1, x0:x1]
        v_whole = np.median(cv2.cvtColor(whole, cv2.COLOR_BGR2HSV)[:, :, 2])
        v_middle = np.median(cv2.cvtColor(middle, cv2.COLOR_BGR2HSV)[:, :, 2])
        self.assertEqual(v_middle, 95)          # pure object
        self.assertGreater(v_whole, v_middle)   # contaminated by table


class TestExtent(unittest.TestCase):
    def test_measures_a_dark_object_on_a_bright_table(self):
        img = scene(object_box=(200, 200, 320, 300))     # 120 x 100
        result, _ = score_camera(img, (170, 170, 350, 330), (50, 400, 150, 460))
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['roi_extent']['width_px'], 120, delta=4)
        self.assertAlmostEqual(result['roi_extent']['height_px'], 100, delta=4)
        self.assertFalse(result['roi_extent']['roi_clipped'])
        self.assertEqual(result['value_band']['direction'], 'darker')

    def test_fails_an_object_below_the_pixel_bar(self):
        img = scene(object_box=(300, 300, 340, 340))     # 40 x 40, under 90
        result, _ = score_camera(img, (280, 280, 360, 360), (50, 400, 150, 460))
        self.assertFalse(result['passed'])
        self.assertLess(result['roi_extent']['min_side_px'], 90)

    def test_flags_a_roi_that_clips_the_object(self):
        img = scene(object_box=(200, 200, 320, 300))
        tight = (220, 220, 300, 280)                      # inside the object
        result, _ = score_camera(img, tight, (50, 400, 150, 460))
        self.assertTrue(result['roi_extent']['roi_clipped'])

    def test_reports_no_pixels_rather_than_crashing(self):
        img = scene()                                     # table only
        result, _ = score_camera(img, (200, 200, 320, 300), (50, 400, 150, 460))
        self.assertIsNone(result['roi_extent'])
        self.assertFalse(result['passed'])


class TestBorderBlobTrap(unittest.TestCase):
    """The failure that made a 502 px clamp get reported as a bird."""

    def setUp(self):
        # Object merged with a dark region running off the left edge, plus a small
        # interior speck elsewhere -- exactly BrownBird_Sitting's 104122064169.
        self.img = scene(object_box=(200, 200, 320, 300),
                         extra_boxes=[(0, 240, 205, 270),      # bridge to the frame edge
                                      (500, 100, 530, 130)])   # stray interior speck
        self.roi = (170, 170, 350, 330)
        self.table = (50, 400, 150, 460)

    def test_unconstrained_blob_picks_the_speck(self):
        result, mask = score_camera(self.img, self.roi, self.table)
        blob, rejected = largest_interior_blob(mask)
        self.assertIsNotNone(blob)
        self.assertLess(blob['area_px'], 2000)          # the speck, not the object
        self.assertGreater(rejected, 10000)             # the object was thrown away
        self.assertGreater(blob['bbox'][0], 400)        # and it is the speck's location

    def test_roi_measurement_is_immune_and_the_trap_is_flagged(self):
        result, _ = score_camera(self.img, self.roi, self.table)
        self.assertTrue(result['border_blob_trap'])
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['roi_extent']['height_px'], 100, delta=4)


class TestSaturationInversion(unittest.TestCase):
    def test_detects_a_less_saturated_object(self):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:, :] = (100, 140, 190)                       # table: S high
        img[200:300, 200:320] = (70, 80, 92)              # object: S lower, V lower
        result, _ = score_camera(img, (170, 170, 350, 330), (50, 400, 150, 460))
        self.assertTrue(result['saturation_inverted'])
        self.assertLess(result['deltas']['dS'], 0)
        self.assertLess(result['deltas']['dV'], 0)


COOL_BRIGHT = (190, 170, 150)  # BGR -> H ~105, V 190   (white plastic, cool under this WB)
COOL_DARK = (70, 55, 45)       # BGR -> H ~105, V  70    (its black patches, same hue)
WARM_TABLE = (120, 150, 185)   # BGR -> H ~ 16, V 185    (blond wood, brighter than the dark
                               #                          patches and darker than the white)


class TestChannelRule(unittest.TestCase):
    """Cow (2026-11-21): a neutral/cool object that straddles the table in VALUE."""

    def test_hue_separation_is_circular(self):
        self.assertEqual(hue_separation(5, 175), 10)      # across the wrap, not 170
        self.assertEqual(hue_separation(108, 12), 84)     # Cow vs its table

    def test_a_cool_object_on_warm_wood_picks_hue(self):
        rule = channel_rule([108, 65, 164], [12, 87, 150])
        self.assertEqual(rule['channel'], 'hue')
        self.assertEqual(rule['hue_center'], 108)
        self.assertEqual(rule['value_band']['hi'], 256.0)  # value left WIDE, not midpointed

    def test_a_warm_dark_object_still_picks_value(self):
        """BrownBird separates by only 3 in hue; it must keep the value path."""
        rule = channel_rule([9, 71, 92], [12, 88, 158])
        self.assertEqual(rule['channel'], 'value')
        self.assertEqual(rule['value_band']['cap'], 125.0)

    def test_hue_mode_keeps_a_bimodal_object_whole(self):
        """The failure that forced this: a midpoint value bound cuts such an object in half."""
        img = np.zeros((480, 640, 3), np.uint8)
        img[:, :] = WARM_TABLE
        img[200:300, 200:260] = COOL_BRIGHT        # brighter than the table
        img[200:300, 260:320] = COOL_DARK          # much darker than the table
        roi, table = (170, 170, 350, 330), (50, 400, 150, 460)

        result, _ = score_camera(img, roi, table)
        self.assertEqual(result['channel'], 'hue')
        # the whole 120 px object, both halves, not just one of them
        self.assertGreater(result['roi_extent']['width_px'], 100)

    def test_value_mode_would_have_cut_that_object_in_half(self):
        """Documents why the rule was needed, by forcing the old behaviour."""
        img = np.zeros((480, 640, 3), np.uint8)
        img[:, :] = WARM_TABLE
        img[200:300, 200:260] = COOL_BRIGHT
        img[200:300, 260:320] = COOL_DARK
        forced = {'channel': 'value', 'legacy_max_hue': 179,
                  'value_band': value_band(70, 185)}    # midpoint on the DARK half
        mask = object_mask(img, forced)
        ext = roi_extent(mask, (170, 170, 350, 330))
        self.assertLess(ext['width_px'], 100)           # only one half survives


class TestBrownBirdSittingRegression(unittest.TestCase):
    """Reproduce the published 108 x 170 px from the real 2026-11-20 still.

    Boxes are yesterday's one-offs verbatim: the HSV box from bbs_aim_diagnostic.py and the
    extent ROI from bbs_cam169_debug.py. The derived cap must land on 125, which is what
    those scripts hardcoded.
    """
    STILL = os.path.join(REPO, 'logs', '20261120', 'bbs_aim_104122064169.png')

    def setUp(self):
        if not os.path.exists(self.STILL):
            self.skipTest('BrownBird_Sitting reference still not present')

    def test_reproduces_the_published_extent(self):
        bgr = cv2.imread(self.STILL)
        result, _ = score_camera(bgr,
                                 object_roi=(255, 180, 380, 350),
                                 table_roi=(400, 380, 500, 440),
                                 hsv_roi=(260, 190, 360, 330))
        self.assertEqual(result['value_band']['cap'], 125.0)
        self.assertEqual(result['roi_extent']['width_px'], 108)
        self.assertEqual(result['roi_extent']['height_px'], 170)
        self.assertEqual(result['roi_extent']['pixels'], 12078)

    def test_the_published_number_was_itself_roi_clipped(self):
        """170 == the ROI's full height, so the published figure is a lower bound."""
        bgr = cv2.imread(self.STILL)
        result, _ = score_camera(bgr,
                                 object_roi=(255, 180, 380, 350),
                                 table_roi=(400, 380, 500, 440),
                                 hsv_roi=(260, 190, 360, 330))
        self.assertTrue(result['roi_extent']['roi_clipped'])

    def test_the_trap_that_produced_the_502px_clamp(self):
        bgr = cv2.imread(self.STILL)
        _, mask = score_camera(bgr,
                               object_roi=(255, 180, 380, 350),
                               table_roi=(400, 380, 500, 440),
                               hsv_roi=(260, 190, 360, 330))
        blob, rejected = largest_interior_blob(mask)
        self.assertEqual(blob['area_px'], 502)
        self.assertGreater(rejected, 20000)


if __name__ == '__main__':
    unittest.main()
