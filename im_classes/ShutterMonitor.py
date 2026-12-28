'''Shows on the shutter button whether the shutter is open or closed.'''
import threading

from PyQt5 import QtCore

POLL_PERIOD = 0.5  # s
MAX_FAILS = 2  # failed polls in a row before the state is shown as unknown

OPEN, CLOSED, PULSES, UNKNOWN = 'open', 'closed', 'pulses', 'unknown'

VIEW = {  # state: (text, style, tooltip)
    OPEN: ('Шаттер открыт', 'background-color: #ff6060; font-weight: bold;', 'Нажмите, чтобы закрыть'),
    CLOSED: ('Шаттер закрыт', '', 'Нажмите, чтобы открыть'),
    PULSES: ('Шаттер: импульсы', 'background-color: #ffc040; font-weight: bold;',
             'Идут выстрелы: шаттер открывается и закрывается'),
    UNKNOWN: ('Шаттер: нет связи', 'color: gray;', 'Контроллер шаттера не подключён или не отвечает'),
}


def tracked_state(shutter):
    '''State from the commands already sent, without using the port.'''
    if shutter.is_open is None:
        return UNKNOWN
    if not shutter.is_open:
        return CLOSED
    return OPEN if shutter.mode in (None, 1) else PULSES


def read_state(shutter):
    '''State from the controller; also right if its front panel was used.'''
    with shutter.lock:
        if shutter.getToggle().strip() != '1':
            return CLOSED
        # enabled in any mode but the manual one: the shutter opens and closes by itself
        return OPEN if shutter.getMode().strip() == '1' else PULSES


class ShutterMonitor(QtCore.QObject):

    updated = QtCore.pyqtSignal(str)

    def __init__(self, main, button):
        super().__init__(main)
        self.main = main
        self.button = button
        self._fails = 0
        self.updated.connect(self.show)
        self.show(UNKNOWN)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(1)

    def refresh(self):
        '''Read the state (any thread) and show it.'''
        # main.Shutter is replaced on every (auto)connection
        shutter = getattr(self.main, 'Shutter', None)
        if shutter is None or not shutter.identified:
            self.updated.emit(UNKNOWN)
            return
        if not self.main.annealBox.isEnabled():
            # burning, annealing: no extra queries, they would delay the shots
            self.updated.emit(tracked_state(shutter))
            return
        try:
            state = read_state(shutter)
        except Exception:
            self._fails += 1
            shutter.resync()
            if self._fails >= MAX_FAILS:
                self.updated.emit(UNKNOWN)
            return
        self._fails = 0
        self.updated.emit(state)

    def _run(self):
        while not self._stop.wait(POLL_PERIOD):
            self.refresh()

    def show(self, state):
        text, style, tip = VIEW[state]
        self.button.setText(text)
        self.button.setStyleSheet(style)
        self.button.setToolTip(tip)
