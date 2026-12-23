'''Shows the actual laser power measured by the closed loop kit of the Synrad laser.'''
import threading

from PyQt5 import QtCore

RATED_POWER_W = 25.0  # Synrad 48-2; UC-2000 reports the power in % of it
POLL_PERIOD = 0.5  # s
MAX_FAILS = 2  # failed polls in a row before the value is removed from the screen


def describe(status):
    '''(text, warning flag) for the label; status is LaserStatus.'''
    if status.power is None:
        return 'Laser power: not measured (UC-2000 is not in a closed loop mode)', status.is_on
    text = 'Laser power: %.1f %% = %.2f W' % (status.power, status.power / 100 * RATED_POWER_W)
    if not status.is_on:
        return text + '   (laser off, set %.1f %%)' % status.setpoint, False
    # regulation is +-2 % of the setpoint, the resolution of the reading is 0.5 %
    off_setpoint = abs(status.power - status.setpoint) > max(1.0, 0.05 * status.setpoint)
    return text + '   (set %.1f %%)' % status.setpoint, off_setpoint


class LaserPowerMonitor(QtCore.QObject):

    updated = QtCore.pyqtSignal(str, bool)

    def __init__(self, main, label):
        super().__init__(main)
        self.main = main
        self.label = label
        self.label.setToolTip('Measured at the laser output, before the shutter.\n'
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
                continue
            try:
                status = laser.readStatus()
            except Exception:
                fails += 1
                if fails >= MAX_FAILS:
                    self.updated.emit('Laser power: no answer from UC-2000', True)
                continue
            fails = 0
            self.updated.emit(*describe(status))

    def show(self, text, warning):
        self.label.setText(text)
        self.label.setStyleSheet('font-size: 11pt; font-weight: bold;'
                                 + (' color: #d06000;' if warning else ''))
