'''«Настройки камеры»: Enter in a field must not press a button of the dialog.'''
import os
import sys
import types

import pytest

pytest.importorskip('cv2')
pytest.importorskip('PyQt5')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.name != 'nt':
    sys.modules.setdefault('winsound', types.SimpleNamespace(Beep=lambda *a: None))

from PyQt5 import QtCore, QtTest, QtWidgets  # noqa: E402

# before the other imports: created after them it sometimes crashes (offscreen, Linux)
APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication(['test'])
FC = pytest.importorskip('im_classes.FocusController')


class Dlg(QtCore.QObject):
    show_camera_settings = FC.FocusController.show_camera_settings
    _dlg_show_ms = FC.FocusController._dlg_show_ms

    def __init__(self):
        super().__init__()
        self.m, self._cam_dialog, self._dlg, self.calls = None, None, None, []
        self.session = types.SimpleNamespace(cfg={})

    def _dlg_refresh(self):
        pass

    def _dlg_exposure_changed(self, v):
        self.calls.append(('exp', v))

    def _dlg_gain_changed(self, v):
        self.calls.append(('gain', v))

    def _set_cfg(self, *a):
        pass

    def set_auto_exposure_on(self):
        self.calls.append('auto')

    def set_camera_auto(self):
        self.calls.append('all auto')

    def show_driver_settings(self):
        self.calls.append('driver')


def test_enter_in_exposure_does_not_switch_auto_on():
    c = Dlg()
    c.show_camera_settings()
    APP.processEvents()
    for key, text, value in (('exp', '-12', -12), ('gain', '30', 30)):
        c.calls.clear()
        box = c._dlg[key]
        box.setFocus()
        box.selectAll()
        QtTest.QTest.keyClicks(box, text)
        QtTest.QTest.keyClick(box, QtCore.Qt.Key_Return)
        APP.processEvents()
        assert c.calls == [(key, value)]
        assert c._cam_dialog.isVisible()
    c._dlg['timer'].stop()
    c._cam_dialog.close()
