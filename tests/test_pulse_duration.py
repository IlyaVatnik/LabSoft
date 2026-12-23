'''Tests for the pulse duration recalculated to the laser power of the day.'''
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
try:
    import winsound  # noqa: F401
except ImportError:
    sys.modules['winsound'] = types.SimpleNamespace(Beep=lambda *a: None)

from PyQt5 import QtCore, QtWidgets

from im_classes.PulseDuration import correctedOpenTime, isUnchecked


@pytest.mark.parametrize('today, expected', [
    (6.8, 100), (6.8 * 0.98, 104), (6.8 * 1.02, 96), (6.8 * 0.95, 111), (0, 100)])
def test_law(today, expected):
    # required times by SNAP_ThermalModel: 104.2, 96.1, 111.0 ms
    assert correctedOpenTime(100, 6.8, today) == expected


def test_limits():
    assert correctedOpenTime(100, 0, 6.8) == 100
    assert isUnchecked(6.8, 6.3) and not isUnchecked(6.8, 6.6) and not isUnchecked(0, 6.6)
    with pytest.raises(ValueError):
        correctedOpenTime(100, 6.8, 0.68)


@pytest.fixture
def window(monkeypatch, tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.chdir(tmp_path)  # the program writes focus_config.json there
    QtCore.QSettings.setPath(QtCore.QSettings.NativeFormat, QtCore.QSettings.UserScope, str(tmp_path))
    import ImpulseMaker
    monkeypatch.setattr(ImpulseMaker, 'DEBUG', True)
    # never touch the real settings (on Windows they are in the registry)
    store = {}
    monkeypatch.setattr(ImpulseMaker.QtCore, 'QSettings', lambda *a: types.SimpleNamespace(
        value=lambda key, default, type: store.get(key, default), setValue=store.__setitem__))
    w = ImpulseMaker.MainApp()
    w.store, w.app = store, app
    w.timeToHeat = 0.01
    w.calls = []
    rec = lambda name: lambda *a: w.calls.append((name, *a))
    w.Shutter = types.SimpleNamespace(
        getToggle=lambda: '0', setMode=rec('mode'), setRepeat=rec('repeat'), setToggle=rec('shot'),
        setOpenTime=rec('open'), setCloseTime=rec('close'))
    w.Laser = types.SimpleNamespace(setMode=rec('lmode'), setPower=rec('power'), setOn=rec('on'),
                                    setOff=rec('off'), close=lambda: None)
    w.Motor = types.SimpleNamespace(move_to=lambda x, blocking: None)
    w.openSpinBox.setValue(100)
    w.periodSpinBox.setValue(200)
    for i, text in enumerate(('30', '2')):
        w.tableWidget.setItem(0, i, QtWidgets.QTableWidgetItem(text))
    yield w
    w.close()


def test_process(window):
    w = window
    w.powerCalibrationBox.setValue(6.8)
    w.powerTodayBox.setValue(6.664)
    assert w.correctedTimeLabel.text() == 'Затвор: 100 → 104 мс'
    assert w.store == {'power_calibration_W': 6.8}
    for _ in range(2):  # the correction is not accumulated
        w.calls.clear()
        w.start()
        assert ('open', 104) in w.calls and ('close', 96) in w.calls
        assert w.calls.count(('shot',)) == 2
        assert w.openSpinBox.value() == 100


def test_no_correction(window):
    window.start()
    assert ('open', 100) in window.calls and ('close', 100) in window.calls


def test_wrong_power_does_not_fire(window):
    w = window
    w.powerCalibrationBox.setValue(6.8)
    w.powerTodayBox.setValue(0.68)
    w.start()
    assert 'Process failed' in w.LogField.toPlainText()
    assert ('shot',) not in w.calls and ('on',) not in w.calls
    assert w.isNotStarted.is_set() and w.powerTodayBox.isEnabled()
