'''Main window: the laser button shows the state read from UC-2000 (emulated on a
pseudo terminal), the coordinate of the stage is shown above "Move by".'''
import os
import sys
import threading
import time
import types

import pytest

pytest.importorskip('PyQt5')
pytest.importorskip('cv2')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.name != 'nt':
    sys.modules.setdefault('winsound', types.SimpleNamespace(Beep=lambda *a: None))

from PyQt5 import QtWidgets  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication(['test'])
ImpulseMaker = pytest.importorskip('ImpulseMaker')
from im_classes.StageMonitor import SharedMotor  # noqa: E402
from libs.SynradLaser import Laser  # noqa: E402
from test_laser_power import FakeUC2000  # noqa: E402


@pytest.fixture
def window(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ImpulseMaker, 'DEBUG', True)        # no search for the equipment
    w = ImpulseMaker.MainApp()
    yield w
    w.laserPower.stop()
    w.stagePosition.stop()


def wait(cond, timeout=6):
    t = time.time()
    while not cond():
        assert time.time() - t < timeout
        APP.processEvents()
        time.sleep(0.01)


def text(w):
    return w.laserButton.text()


def test_laser_button(window):
    w = window
    assert text(w) == 'Лазер: нет связи'
    w.laserButton.click()                                   # not connected: only a warning
    assert 'не подключён' in w.LogField.toPlainText()
    dev = FakeUC2000()
    w.Laser = Laser(dev.port)
    w.laserPower.start()
    wait(lambda: text(w) == 'Лазер выключен')
    w.laserButton.click()
    wait(lambda: text(w) == 'Лазер включён' and w.laserButton.isEnabled())
    assert dev.on and 'ff6060' in w.laserButton.styleSheet()
    dev.on = False                                          # switched off not by the program
    wait(lambda: text(w) == 'Лазер выключен')
    dev.on = True
    wait(lambda: text(w) == 'Лазер включён')
    w.laserButton.click()
    wait(lambda: text(w) == 'Лазер выключен' and w.laserButton.isEnabled())
    assert not dev.on and w.laserButton.styleSheet() == ''


def test_unknown_state_never_switches_on(window):
    w = window
    dev = FakeUC2000()
    w.Laser = Laser(dev.port)
    dev.on = True
    assert w.laserState is None
    w.laserButton.click()
    wait(lambda: not dev.on)
    wait(lambda: text(w) == 'Лазер выключен')


class FakeMotor:
    def __init__(self):
        self.position, self.go, self.fail, self.asked_moving = 70.0, threading.Event(), False, False
        self.moving = False

    def move_to(self, x, blocking=False):
        self.moving = True
        if blocking:
            self.go.wait(5)
        self.position, self.moving = x, False

    def has_homed(self):
        return True


def test_stage_coordinate(window):
    w, m = window, FakeMotor()
    shown = w.stagePositionLabel.text
    w.stagePosition.refresh()
    assert shown() == 'Координата: —'
    w.Motor = SharedMotor(m)
    w.stagePosition.refresh()
    assert shown() == 'Координата: 70.000 мм' and w.Motor.has_homed()
    t = threading.Thread(target=w.Motor.move_to, args=(73.25, True))
    t.start()
    wait(lambda: m.moving)
    t0 = time.time()
    w.stagePosition.refresh()                               # does not wait for the move
    assert time.time() - t0 < 1 and shown() == 'Координата: → 73.250 мм'
    m.go.set()
    t.join()
    w.stagePosition.refresh()
    assert shown() == 'Координата: 73.250 мм'
    lay = w.StagesLayout
    row = lambda x: lay.getItemPosition(lay.indexOf(x))[0]
    assert row(w.stagePositionLabel) == row(w.MoveStagesButton) - 1


def test_check_boxes(window):
    lay = window.focusChecksLayout
    assert lay.indexOf(window.focusCvCheckBox) == 0 and lay.indexOf(window.focusNoFiberCheckBox) == 1
