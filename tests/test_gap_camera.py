'''Exposure control of im_classes/GapCamera.py on a simulated DirectShow driver.'''
import os
import sys

import pytest

cv2 = pytest.importorskip('cv2')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from im_classes.GapCamera import GapCamera  # noqa: E402


class FakeDShow:
    '''Exposure writes as in OpenCV's cap_dshow.cpp: CAP_PROP_EXPOSURE goes
    with flags = 0, which this driver takes as "auto".'''

    def __init__(self, drift=0):
        self.value, self.auto, self.drift = -4, True, drift

    def getBackendName(self):
        return 'DSHOW'

    def set(self, prop, val):
        if prop == cv2.CAP_PROP_EXPOSURE:
            self.value, self.auto = int(val), True
            if self.drift:              # auto exposure acts before the next write
                self.drift -= 1
                self.value += 1
        elif prop == cv2.CAP_PROP_AUTO_EXPOSURE:
            self.auto = round(val) == 1
        return True

    def get(self, prop):
        return float(self.value) if prop == cv2.CAP_PROP_EXPOSURE else -1.0


@pytest.mark.parametrize('drift', [0, 2])
def test_manual_exposure_stays_manual(drift):
    cam = GapCamera()
    cam._cap = cap = FakeDShow(drift)
    cam.set_auto_exposure(False, others=False)
    assert cam.set_exposure(-7)
    assert cap.value == -7 and not cap.auto
    cam.set_auto_exposure(True, others=False)
    assert cap.auto


def test_frame_held_from_before_the_move_is_not_averaged():
    import numpy as np

    class Cap:
        frames = [200] + [10] * 20      # the first one was taken before the move

        def read(self):
            return True, np.full((4, 4, 3), self.frames.pop(0), np.uint8)

    cam = GapCamera()
    cam._cap = Cap()
    assert cam.grab_fresh(5).max() == 10
