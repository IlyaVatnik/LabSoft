'''Shows the actual laser power measured by the closed loop kit of the Synrad laser.'''
import threading

from PyQt5 import QtCore

# UC-2000 reports the power in % of the rated power. Watts shown are the power that
# reaches the fiber (after the 4 mirrors), from a measurement with an external power meter:
# 19.5 % (closed loop reading) -> 6.4 W at the fiber (2026-12-25). Assumed proportional.
CALIB_PERCENT = 19.5
CALIB_WATTS = 6.4
W_PER_PERCENT = CALIB_WATTS / CALIB_PERCENT
POLL_PERIOD = 0.5  # s
MAX_FAILS = 2  # failed polls in a row before the value is removed from the screen


def describe(status):
    '''(text, warning flag) for the label; status is LaserStatus.'''
    if status.power is None:
        return 'Laser power: not measured (UC-2000 is not in a closed loop mode)', status.is_on
    text = 'Laser power: %.1f %% = %.2f W at the fiber' % (status.power, status.power * W_PER_PERCENT)
    if not status.is_on:
        return text + '   (laser off, set %.1f %%)' % status.setpoint, False
    # regulation is +-2 % of the setpoint, the resolution of the reading is 0.5 %
    off_setpoint = abs(status.power - status.setpoint) > max(1.0, 0.05 * status.setpoint)
    return text + '   (set %.1f %%)' % status.setpoint, off_setpoint


class LaserPowerMonitor(QtCore.QObject):

    updated = QtCore.pyqtSignal(str, bool)
    stateRead = QtCore.pyqtSignal(object)   # True: the laser is on, False: off, None: no answer

    def __init__(self, main, label):
        super().__init__(main)
        self.main = main
        self.label = label
        self.label.setToolTip('Measured by the laser closed loop sensor, before the shutter;\n'
                              'W: power at the fiber (after the mirrors), calibrated: %.1f %% = %.1f W.\n'
                              % (CALIB_PERCENT, CALIB_WATTS) +
                              'Orange: the power does not follow the setpoint '
                              '(warming up or out of the 20-80 % control range)')
        self.updated.connect(self.show)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(1)

    def _run(self):
        fails = 0
        while not self._stop.wait(POLL_PERIOD):
            # main.Laser is replaced on every (auto)connection
            laser = getattr(self.main, 'Laser', None)
            if laser is None or not laser.is_open:
                self.updated.emit('Laser power: —', False)
                self.stateRead.emit(None)
                continue
            commands = self.main.laserCommands
            try:
                status = laser.readStatus()
            except Exception:
                fails += 1
                if fails >= MAX_FAILS:
                    self.updated.emit('Laser power: no answer from UC-2000', True)
                    self.stateRead.emit(None)
                continue
            fails = 0
            self.updated.emit(*describe(status))
            if commands == self.main.laserCommands:      # not switched since this answer
                self.stateRead.emit(status.is_on)

    def show(self, text, warning):
        self.label.setText(text)
        self.label.setStyleSheet('font-size: 11pt; font-weight: bold;'
                                 + (' color: #d06000;' if warning else ''))
