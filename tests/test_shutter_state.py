'''The shutter button shows the state of the SC10 (emulated on a pseudo terminal).'''
import os
import sys
import threading
import types

import pytest

pytest.importorskip('PyQt5')
pytest.importorskip('instruments')
pty = pytest.importorskip('pty')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt5 import QtWidgets  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication(['test'])
from im_classes.ShutterMonitor import CLOSED, OPEN, PULSES, UNKNOWN, VIEW, ShutterMonitor  # noqa: E402
from libs.SC10Shutter import Shutter  # noqa: E402


class FakeSC10:
    '''Echoes the command, answers a query, then sends the prompt.'''

    def __init__(self):
        import tty
        self.fd, slave = pty.openpty()
        tty.setraw(slave)
        self.port = os.ttyname(slave)
        self.ens, self.mode, self.commands, self.silent = 0, 1, [], False
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        buf = b''
        while True:
            buf += os.read(self.fd, 100)
            while b'\r' in buf:
                cmd, buf = buf.split(b'\r', 1)
                cmd = cmd.decode()
                self.commands.append(cmd)
                if self.silent:
                    continue
                out = cmd + '\r'
                if cmd == 'ens':
                    self.ens = 1 - self.ens
                elif cmd.startswith('mode='):
                    self.mode = int(cmd[5:])
                elif cmd.endswith('?'):
                    out += {'ens?': str(self.ens), 'mode?': str(self.mode), 'id?': 'THORLABS SC10'}[cmd] + '\r'
                os.write(self.fd, (out + '> ').encode())


@pytest.fixture
def rig():
    dev = FakeSC10()
    window = QtWidgets.QWidget()
    window.annealBox = QtWidgets.QGroupBox(window)
    button = QtWidgets.QPushButton(window.annealBox)
    mon = ShutterMonitor(window, button)
    return types.SimpleNamespace(dev=dev, window=window, button=button, mon=mon)


def shown(rig):
    rig.mon.refresh()
    return {v[0]: k for k, v in VIEW.items()}[rig.button.text()]


def test_states(rig):
    assert shown(rig) == UNKNOWN                     # nothing connected
    rig.window.Shutter = s = Shutter(rig.dev.port)
    assert shown(rig) == UNKNOWN and rig.dev.commands == []      # port not checked yet: not touched
    s.getID()
    assert shown(rig) == CLOSED
    s.setToggle()
    assert shown(rig) == OPEN
    rig.dev.ens = 0                                  # front panel
    assert shown(rig) == CLOSED
    s.setMode(4)
    s.setToggle()
    assert shown(rig) == PULSES


def test_no_queries_while_burning(rig):
    rig.window.Shutter = s = Shutter(rig.dev.port)
    s.getID()
    s.setMode(1)
    s.getToggle()
    rig.window.annealBox.setEnabled(False)
    n = len(rig.dev.commands)
    assert shown(rig) == CLOSED
    s.setToggle()                                    # annealing: opened by hand mode
    assert shown(rig) == OPEN
    s.setToggle()
    assert shown(rig) == CLOSED
    s.setMode(4)
    assert shown(rig) == CLOSED                      # no shots yet
    s.setToggle()
    s.setToggle()
    assert shown(rig) == PULSES
    assert rig.dev.commands[n:] == ['ens', 'ens', 'mode=4', 'ens', 'ens']


def test_lost_connection_and_recovery(rig):
    rig.window.Shutter = s = Shutter(rig.dev.port)
    s.getID()
    s.setToggle()
    assert shown(rig) == OPEN
    rig.dev.silent = True
    rig.mon.refresh()
    assert shown(rig) == UNKNOWN
    rig.dev.silent = False
    assert shown(rig) == OPEN


def test_commands_from_two_threads(rig):
    rig.window.Shutter = s = Shutter(rig.dev.port)
    s.getID()
    errors = []

    def poll():
        try:
            for _ in range(60):
                assert s.getToggle() in ('0', '1')
        except Exception as exc:
            errors.append(exc)
    th = threading.Thread(target=poll)
    th.start()
    for _ in range(60):
        s.setToggle()
        assert s.getMode() == '1'
    th.join()
    assert not errors
