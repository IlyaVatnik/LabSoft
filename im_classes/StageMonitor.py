'''Shows the current coordinate of the stage above the "Move by" button.'''
import threading

from PyQt5 import QtCore

POLL_PERIOD = 0.25  # s
MAX_FAILS = 2  # failed polls in a row before the coordinate is removed from the screen


class SharedMotor:
    '''The APT motor used from several threads, one command at a time: the
    coordinate is never requested while a blocking move is waited for.'''

    def __init__(self, motor):
        self._motor = motor
        self.lock = threading.RLock()
        self.target = None      # of the move being waited for, if known

    def __getattr__(self, name):    # everything not listed here
        return getattr(self._motor, name)

    def _run(self, target, func, *args):
        with self.lock:
            self.target = target
            try:
                return func(*args)
            finally:
                self.target = None

    def move_to(self, value, blocking=False):
        return self._run(value, self._motor.move_to, value, blocking)

    def move_by(self, value, blocking=False):
        return self._run(None, self._motor.move_by, value, blocking)

    def move_home(self, blocking=False):
        return self._run(0.0, self._motor.move_home, blocking)

    def set_velocity_parameters(self, *args):
        return self._run(None, self._motor.set_velocity_parameters, *args)

    @property
    def position(self):
        with self.lock:
            return self._motor.position


class StageMonitor(QtCore.QObject):

    updated = QtCore.pyqtSignal(str)

    def __init__(self, main, label):
        super().__init__(main)
        self.main = main
        self._fails = 0
        self.updated.connect(label.setText)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(1)

    def refresh(self):
        '''Read the coordinate (any thread) and show it.'''
        motor = getattr(self.main, 'Motor', None)
        if not isinstance(motor, SharedMotor):
            self.updated.emit('Координата: —')
            return
        if not motor.lock.acquire(blocking=False):
            target = motor.target
            self.updated.emit('Координата: движение…' if target is None
                              else 'Координата: → %.3f мм' % target)
            return
        try:
            pos = motor.position
        except Exception:
            self._fails += 1
            if self._fails >= MAX_FAILS:
                self.updated.emit('Координата: нет ответа')
            return
        finally:
            motor.lock.release()
        self._fails = 0
        self.updated.emit('Координата: %.3f мм' % pos)

    def _run(self):
        while not self._stop.wait(POLL_PERIOD):
            self.refresh()
