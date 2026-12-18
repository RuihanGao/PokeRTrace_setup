"""Video/track QC must inspect actual tracks, not hardcode frame20 before start21."""
import unittest
from unittest.mock import patch
import numpy as np
import cv2
import verify_package as verify

class ExposureFrame(unittest.TestCase):
    def test_video_check_seeks_first_tracked_frame(self):
        uv = np.full((3, 30, 1, 2), np.nan)
        uv[:, 21:, 0] = np.array([[2.,2.],[3.,2.],[4.,2.]])[:,None,:]
        hsv = np.zeros((10,10,3), dtype=np.uint8)
        hsv[:,:,:] = [10,20,180]
        hsv[2,2:5,1] = 180
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        events = []
        class Capture:
            def set(self, prop, frame): events.append(frame)
            def read(self): return True, image
            def release(self): pass
        reports = []
        with patch.object(cv2,'VideoCapture',return_value=Capture()):
            verify.check_uv_lands_on_the_object('unused',{},['camera'],uv,
                lambda name,ok,detail='': reports.append((ok,detail)))
        self.assertEqual(events,[21])
        self.assertTrue(reports[0][0],reports)
    def test_empty_tracking_fails_clearly_without_reading_video(self):
        reports = []
        with patch.object(cv2,'VideoCapture') as capture:
            capture.return_value.read.return_value = (False, None)
            verify.check_uv_lands_on_the_object('unused',{},['camera'],np.full((2,30,1,2),np.nan),
                lambda name,ok,detail='': reports.append((ok,detail)))
        capture.assert_not_called()
        self.assertFalse(reports[0][0])
        self.assertIn('no tracked frame',reports[0][1])

if __name__ == '__main__': unittest.main()
