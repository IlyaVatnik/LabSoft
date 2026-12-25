'''Tests for reading the measured power from UC-2000 (emulated on a pseudo terminal).'''
import os
import sys
import threading
import time
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import winsound  # noqa: F401
except ImportError:
    sys.modules['winsound'] = types.SimpleNamespace(Beep=lambda *a: None)

from im_classes.LaserPowerMonitor import describe
from libs.SynradLaser import Laser, LaserStatus, parseStatus


def answer(s1, s2, pwm, power):
    return bytes([0xAA, s1, s2, pwm, power, 255 - (s1 + s2 + pwm + power) % 256])


def test_manual_example():
    # example from the manual, p. 3-20: MANUAL mode, the Power byte is not valid
    status = parseStatus(bytes.fromhex('AA207649D24E'))
    assert status == LaserStatus(0, False, 36.5, None)


def test_closed_loop():
    status = parseStatus(answer(0b00111011, 0x76, 38, 39))
    assert status == LaserStatus(3, True, 19.0, 19.5)
    assert describe(status) == ('Laser power: 19.5 % = 6.40 W at the fiber   (set 19.0 %)', False)


def test_warning_only_when_on():
    assert describe(LaserStatus(3, True, 19.0, 15.0))[1]
    assert not describe(LaserStatus(3, False, 19.0, 0.0))[1]


@pytest.mark.parametrize('bad', [b'', b'\xAA\x20', bytes.fromhex('AA207649D24F')])
def test_bad_answers(bad):
    with pytest.raises(ValueError):
        parseStatus(bad)


class FakeUC2000:
    '''Answers like UC-2000 with the checksum protocol; counts broken commands.'''

    def __init__(self):
        pty = pytest.importorskip('pty')
        import tty
        self.fd, slave = pty.openpty()
        tty.setraw(slave)
        self.port = os.ttyname(slave)
        self.on, self.set, self.errors, self.silent = False, 0, 0, False
        threading.Thread(target=self.run, daemon=True).start()

    def byte(self):
        return os.read(self.fd, 1)[0]

    def run(self):
        while True:
            b = self.byte()
            if b == 0x7E:
                if self.silent:
                    continue
                s1 = 0b00101011 | (self.on << 4)
                for x in answer(s1, 0x76, self.set, self.set if self.on else 0):
                    os.write(self.fd, bytes([x]))
                    time.sleep(0.002)
                continue
            if b != 0x5B:
                self.errors += 1
                continue
            cmd = self.byte()
            data = self.byte() if cmd == 0x7F else 0
            if 255 - (cmd + data) % 256 != self.byte():
                self.errors += 1
                os.write(self.fd, b'\x3F')
                continue
            if cmd == 0x7F:
                self.set = data
            elif cmd in (0x75, 0x76):
                self.on = cmd == 0x75
            os.write(self.fd, b'\xAA')


def test_polling_does_not_break_commands():
    uc = FakeUC2000()
    laser = Laser(uc.port)
    stop, seen, failed = threading.Event(), [], []

    def poll():
        while not stop.is_set():
            try:
                seen.append(laser.readStatus())
            except Exception as e:
                failed.append(e)
            time.sleep(0.005)

    t = threading.Thread(target=poll)
    t.start()
    try:
        for p in (20, 19, 40.5):
            laser.setPower(p)
            laser.setOn()
            assert uc.on and uc.set == int(p * 2)
            time.sleep(0.05)
            laser.setOff()
            assert not uc.on
    finally:
        stop.set()
        t.join()
    assert uc.errors == 0 and not failed
    assert any(s.is_on and s.power == 19.0 for s in seen)
    # lost answer: an error for the poll, the next command still works
    uc.silent = True
    with pytest.raises(ValueError):
        laser.readStatus()
    laser.setOn()
    assert uc.on
    laser.close()
