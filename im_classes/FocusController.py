'''Qt glue of the "Фокус" tab of ImpulseMaker.

All widgets are created in ui/IM.ui (see the ТЗ, table «Виджеты в ui/IM.ui»);
this class only connects them to FocusSession / GapCamera.

Threading
---------
One background loop (started on the main window's QThreadPool) owns the
camera: preview, alignment, glow and the scan all run in it. The GUI is only
touched in slots connected to the signals of ``_Signals`` (queued
connections), never from the loop. Other threads (e.g. ImpulseMaker.start)
get measurements through ``_call_in_loop``.

Safety: the module never switches the laser or the shutter. The scan is
refused while burning/annealing runs, while the laser is on or the shutter
is open.
'''

import math
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from common.Common import Worker
from im_classes import GapMeasure as GM
from im_classes.AreaPicker import AreaPicker
from im_classes.FocusSession import FocusSession, load_scan_csv

try:
    from im_classes.GapCamera import GapCamera, GapCameraError
except ImportError as exc:  # OpenCV missing: the tab shows the reason
    GapCamera, GapCameraError = None, RuntimeError
    _CAMERA_IMPORT_ERROR = str(exc)
else:
    _CAMERA_IMPORT_ERROR = None


FILES_FOLDER = os.path.join('saves', 'microscope')   # camera index -1: frames from files


class _Signals(QtCore.QObject):
    frame = QtCore.pyqtSignal(object, object, float, object)   # image, MeasureResult, delta, glow
    log = QtCore.pyqtSignal(str, bool)
    scanPoint = QtCore.pyqtSignal(object)
    scanDone = QtCore.pyqtSignal(object)
    loopStopped = QtCore.pyqtSignal()
    ask = QtCore.pyqtSignal(str)
    done = QtCore.pyqtSignal(object)                           # callable to run in the GUI thread


class FocusController:

    def __init__(self, main, canvas, config_path='focus_config.json'):
        self.m = main
        self.canvas = canvas
        self.session = FocusSession(config_path=config_path)
        self.cam = None
        self.sig = _Signals()
        self._mode = 'preview'
        self._running = threading.Event()
        self._stop_scan = threading.Event()
        self._cmd = queue.Queue()
        self._ask_event = threading.Event()
        self._ask_answer = False
        self._calib_step = 0
        self._scan_xy = []
        self._scan_range = None
        self._last_plot = 0.0
        self._last_res = None
        self._full_view = None
        self._last_frame = None
        self._auto_before_glow = None
        self._auto_known = None     # auto exposure state, when the driver cannot report it
        self._cam_dialog = None
        self._dlg = None
        self._dlg_busy = False
        self._blocked = []
        self.picker = AreaPicker(lambda: None if self._last_frame is None else self._last_frame.shape[:2], main)
        self.picker.add(main.focusPreviewView)

        self.sig.frame.connect(self._on_frame)
        self.sig.log.connect(self._on_log)
        self.sig.scanPoint.connect(self._on_scan_point)
        self.sig.scanDone.connect(self._on_scan_done)
        self.sig.loopStopped.connect(self._on_loop_stopped)
        self.sig.ask.connect(self._on_ask)
        self.sig.done.connect(lambda fn: fn())

        self._install_layout()
        self._load_widgets()
        self._connect()
        self._set_camera_widgets(False)
        if _CAMERA_IMPORT_ERROR:
            self.m.logWarningText('Фокус: ' + _CAMERA_IMPORT_ERROR)
            self.m.camConnectButton.setEnabled(False)

    # ------------------------------------------------------------------
    # widgets

    def _install_layout(self):
        '''The tab is drawn with fixed geometry in IM.ui; put it into layouts
        so that the picture and the texts grow with the window.'''
        m = self.m
        need = ('focusTab', 'focusCameraBox', 'focusCameraLayoutWidget', 'focusParamsBox',
                'focusParamsLayoutWidget', 'focusControlBox', 'focusControlLayoutWidget', 'focusViewTabs',
                'focusPreviewPage', 'focusPreviewView', 'focusPlotPage', 'focusPlotView')
        if not all(hasattr(m, n) for n in need):
            return
        for box, inner in ((m.focusCameraBox, m.focusCameraLayoutWidget),
                           (m.focusParamsBox, m.focusParamsLayoutWidget),
                           (m.focusControlBox, m.focusControlLayoutWidget)):
            lay = QtWidgets.QVBoxLayout(box)
            lay.setContentsMargins(6, 4, 6, 6)
            lay.addWidget(inner)
        for page, view in ((m.focusPreviewPage, m.focusPreviewView), (m.focusPlotPage, m.focusPlotView)):
            lay = QtWidgets.QVBoxLayout(page)
            lay.setContentsMargins(2, 2, 2, 2)
            lay.addWidget(view)
        # the picture must not dictate the size of the window
        m.focusPreviewView.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        m.focusPreviewView.setMinimumSize(160, 128)

        left = QtWidgets.QVBoxLayout()
        for box in (m.focusCameraBox, m.focusParamsBox, m.focusControlBox):
            box.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
            left.addWidget(box)
        left.addStretch(1)
        leftw = QtWidgets.QWidget(m.focusTab)
        leftw.setLayout(left)
        leftw.setMinimumWidth(225)
        leftw.setMaximumWidth(330)

        right = QtWidgets.QVBoxLayout()
        right.addWidget(m.focusViewTabs, 1)
        # the row under the picture must not take width from the left column
        m.focusAreaWidget.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        right.addWidget(m.focusAreaWidget)
        for name in ('focusDeltaLabel', 'focusAbsLabel', 'focusScaleLabel', 'focusGlowLabel',
                     'focusVerdictLabel'):
            lab = getattr(m, name)
            lab.setWordWrap(True)
            lab.setMinimumHeight(0)
            lab.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            lab.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            right.addWidget(lab)

        top = QtWidgets.QHBoxLayout(m.focusTab)
        top.setContentsMargins(4, 4, 4, 4)
        top.addWidget(leftw, 2)
        top.addLayout(right, 3)

    def _load_widgets(self):
        c, p, m = self.session.cfg, self.session.cfg['params'], self.m
        m.camIndexBox.setValue(int(c['camera_index']))
        m.fiberDiamBox.setValue(float(p['fiber_d_um']))
        m.bflBox.setValue(float(p['bfl_mm']))
        m.lensOffsetBox.setValue(float(p['lens_offset_mm']))
        m.focusTolBox.setValue(int(round(c['tol_um'])))
        m.scanStepBox.setValue(float(c['step_mm']))
        m.settleBox.setValue(float(c['settle_s']))
        m.nAvgBox.setValue(int(c['n_avg']))
        if c.get('test_pos_mm') is not None:
            m.glowTestPosBox.setValue(float(c['test_pos_mm']))
        if hasattr(m, 'focusCvCheckBox'):
            m.focusCvCheckBox.setChecked(bool(c.get('cv_enabled', True)))
        m.focusNoFiberCheckBox.setChecked(bool(c.get('no_fiber')))
        self._update_scale_label()
        self._show_areas()

    def _connect(self):
        m = self.m
        m.camConnectButton.clicked.connect(self.toggle_camera)
        m.calibFiberButton.clicked.connect(self.calibrate_fiber)
        m.calibLensButton.clicked.connect(self.calibrate_lens)
        m.fixFocusButton.clicked.connect(self.fix_focus)
        m.focusScanButton.clicked.connect(self.toggle_scan)
        m.focusAlignButton.toggled.connect(self.toggle_align)
        m.focusGlowButton.toggled.connect(self.toggle_glow)
        m.fixGlowFocusButton.clicked.connect(self.fix_glow_focus)
        m.focusSaveButton.clicked.connect(self.save_scan)
        m.focusFullFrameButton.clicked.connect(self.show_full_frame)
        m.focusSnapshotButton.clicked.connect(self.save_snapshot)
        if hasattr(m, 'focusDriverSettingsButton'):
            m.focusDriverSettingsButton.clicked.connect(self.show_camera_settings)
        m.focusOpenScanButton.clicked.connect(self.open_scans)
        for box, setter in (
                (m.camIndexBox, lambda v: self._set_cfg('camera_index', int(v))),
                (m.fiberDiamBox, lambda v: self._set_param('fiber_d_um', float(v))),
                (m.bflBox, lambda v: self._set_param('bfl_mm', float(v))),
                (m.lensOffsetBox, lambda v: self._set_param('lens_offset_mm', float(v))),
                (m.focusTolBox, lambda v: self._set_cfg('tol_um', float(v))),
                (m.scanStepBox, lambda v: self._set_cfg('step_mm', float(v))),
                (m.settleBox, lambda v: self._set_cfg('settle_s', float(v))),
                (m.nAvgBox, lambda v: self._set_cfg('n_avg', int(v))),
                (m.glowTestPosBox, lambda v: self._set_cfg('test_pos_mm', float(v)))):
            box.valueChanged.connect(setter)
        if hasattr(m, 'focusCvCheckBox'):
            m.focusCvCheckBox.toggled.connect(self.toggle_cv)
        for key, (button, clear, _) in self._area_widgets().items():
            button.toggled.connect(lambda on, k=key: self.pick_area(k, on))
            clear.clicked.connect(lambda _=False, k=key: self._set_area(k, None))
        m.focusNoFiberCheckBox.toggled.connect(self.toggle_no_fiber)

    def _set_cfg(self, key, value):
        self.session.cfg[key] = value
        self.session.save()

    # -- search areas ------------------------------------------------------

    def _area_widgets(self):
        m = self.m
        return {'template_area': (m.focusTemplateAreaButton, m.focusTemplateAreaClearButton, 'Область шаблона'),
                'glow_area': (m.focusGlowAreaButton, m.focusGlowAreaClearButton, 'Область свечения')}

    def _show_areas(self):
        for key, (button, clear, name) in self._area_widgets().items():
            is_set = self.session.cfg.get(key) is not None
            button.setText(name)
            clear.setEnabled(is_set)

    def pick_area(self, key, on):
        '''The button is pressed: the next rectangle drawn on the picture is the area.'''
        widgets = self._area_widgets()
        button, _, name = widgets[key]
        if not on:
            self.picker.cancel()
            return
        if self._last_frame is None or not self.loop_running:
            self.m.logWarningText(name + ': нет кадра, подключите камеру')
            button.setChecked(False)
            return
        for k, w in widgets.items():
            if k != key:
                w[0].setChecked(False)
        self.m.focusViewTabs.setCurrentWidget(self.m.focusPreviewPage)
        what = 'оба выступа одной рамкой, с запасом на ход линзы' if key == 'template_area' \
            else 'место нагрева, без бликов держателя'
        self.m.logText('%s: обведите мышью на кадре %s' % (name, what))

        def done(area):
            button.setChecked(False)
            self._set_area(key, area)
        self.picker.start(done)

    def _set_area(self, key, area):
        name = self._area_widgets()[key][2]
        shape = self._last_frame.shape[:2] if self._last_frame is not None else (0, 0)

        def job():
            return self.session.set_area(key, area, shape, restart_glow=self._mode == 'glow')

        def done(ok):
            self._show_areas()
            if not ok:
                self.m.logWarningText(name + ': рамка слишком мала, область не изменена')
            elif area is None:
                self.m.logText(name + ' убрана: поиск по всему кадру')
            elif key == 'template_area':
                self.m.logText(name + ' задана. Проверьте на кадре с подсветкой, что жёлтые крестики '
                                      'стоят на кончиках обоих выступов')
            else:
                self.m.logText(name + ' задана: точка ищется только внутри рамки')
        if self.loop_running:
            # in the camera loop: not in the middle of a frame
            self._in_background(lambda: self._call_in_loop(job), done)
        else:
            done(job())

    def toggle_no_fiber(self, on):
        '''The fiber is not searched for: faster, and no false fiber.'''
        self._set_cfg('no_fiber', bool(on))
        if on and self.m.focusAlignButton.isChecked():
            self.m.focusAlignButton.setChecked(False)

    def _fiber_expected(self, what):
        if self.session.cfg.get('no_fiber'):
            self.m.logWarningText(what + ': стоит галочка «Без волокна», снимите её')
            return False
        return True

    def toggle_cv(self, on):
        '''Image processing in the live preview on/off. The modes that need a
        measurement (alignment, scan, glow, the check during burning and the
        calibration buttons) always measure.'''
        self._set_cfg('cv_enabled', bool(on))
        if not on:
            m = self.m
            m.focusDeltaLabel.setText('—')
            m.focusDeltaLabel.setStyleSheet('color: gray;')
            m.focusAbsLabel.setText('Распознавание выключено: быстрый просмотр кадра')

    def _set_param(self, key, value):
        self.session.cfg['params'][key] = value
        self.session.save()

    def _set_camera_widgets(self, connected):
        m = self.m
        m.camConnectButton.setText('Отключить' if connected else 'Подключить')
        m.camIndexBox.setEnabled(not connected)
        for w in (m.calibFiberButton, m.calibLensButton, m.fixFocusButton, m.focusScanButton,
                  m.focusAlignButton, m.focusGlowButton, m.fixGlowFocusButton, m.focusFullFrameButton,
                  m.focusTemplateAreaButton, m.focusGlowAreaButton):
            w.setEnabled(connected)
        if getattr(self, '_burning', False):
            m.focusScanButton.setEnabled(False)
            m.camConnectButton.setEnabled(False)

    def block(self, flag):
        '''Called from MainApp.interfaceBlock while burning/annealing. The tab
        stays usable (camera view, alignment, glow, calibrations); only what
        would move the stage or drop the camera is locked: the scan and
        connecting/disconnecting the camera (the check before shots needs it).'''
        self._burning = bool(flag)
        m = self.m
        m.focusScanButton.setEnabled(not flag and self.loop_running)
        m.camConnectButton.setEnabled(not flag)

    # ------------------------------------------------------------------
    # camera and loop

    @property
    def loop_running(self):
        return self._running.is_set()

    def toggle_camera(self):
        if self.loop_running:
            self.stop()
            return
        idx = int(self.m.camIndexBox.value())
        try:
            if idx < 0:
                self.cam = GapCamera.from_files(FILES_FOLDER, pattern='*.*')
            else:
                # exposure, gain etc.: the driver's own settings (button «Настройки камеры…»)
                self.cam = GapCamera(index=idx)
            self.cam.open()
            self._auto_known = None
            self.session.reset_scale()   # new camera position/zoom: new scale
        except Exception as exc:
            self.m.logWarningText('Камера не открылась: ' + str(exc))
            self.cam = None
            return
        res = self.cam.actual_resolution
        self.m.logText('Камера подключена: %dx%d%s' % (res[0], res[1],
                       ' (запрошено 1280x1024)' if self.cam.resolution_mismatch else ''))
        self._mode = 'preview'
        self._running.set()
        self.m.threadpool.start(Worker(self._loop))
        self._set_camera_widgets(True)

    def stop(self):
        '''Stop the loop and release the camera (also called on close).'''
        self._stop_scan.set()
        self._running.clear()

    def shutdown(self, timeout=3.0):
        self.stop()
        t0 = time.time()
        while self.cam is not None and time.time() - t0 < timeout:
            QtWidgets.QApplication.processEvents()
            time.sleep(0.05)
        self.session.save()

    def _loop(self):
        try:
            self._log_camera_settings('Камера')
            while self._running.is_set():
                try:
                    fn, event, box = self._cmd.get_nowait()
                except queue.Empty:
                    fn = None
                if fn is not None:
                    try:
                        box['result'] = fn()
                    except Exception as exc:
                        box['error'] = exc
                    event.set()
                    continue
                mode = self._mode
                if mode == 'scan':
                    self._do_scan()
                    self._mode = 'preview'
                elif mode == 'glow':
                    raw = self.cam.read_raw()
                    st, gl = self.session.glow_update(GM.to_gray(raw), window_s=float(self.session.cfg.get('glow_avg_s', 1.0)))
                    self.sig.frame.emit(raw, None, float('nan'), (st, gl))
                elif mode == 'align':
                    gray = self.cam.grab(max(1, int(self.session.cfg['n_avg']) // 2))
                    res, delta = self.session.measure(gray)
                    self.sig.frame.emit(gray, res, delta, None)
                elif not self.session.cfg.get('cv_enabled', True):
                    # fast preview: the frame only, no image processing
                    raw = self.cam.read_raw()
                    self.sig.frame.emit(raw, None, float('nan'), None)
                    time.sleep(0.01)
                else:
                    raw = self.cam.read_raw()
                    res, delta = self.session.measure(GM.to_gray(raw))
                    self.sig.frame.emit(raw, res, delta, None)
                    time.sleep(0.1)
        except Exception:
            self.sig.log.emit('Фокус: ошибка камеры: ' + str(sys.exc_info()[1]), True)
            traceback.print_exc()
        finally:
            self._running.clear()
            try:
                self.cam.close()
            except Exception:
                pass
            self.cam = None
            # commands still waiting get an error
            while True:
                try:
                    fn, event, box = self._cmd.get_nowait()
                except queue.Empty:
                    break
                box['error'] = RuntimeError('камера отключена')
                event.set()
            self.sig.loopStopped.emit()

    def _log_camera_settings(self, prefix):
        '''Log the driver's exposure and gain (read only: the program does not
        change them; they are set in the driver's own dialog).'''
        cam = self.cam
        if cam is None:
            return
        e, g = cam.get_exposure(), cam.get_gain()
        self.sig.log.emit('%s: экспозиция %s, усиление %s (настройки драйвера)' % (
            prefix, '—' if e is None else '%g' % e, '—' if g is None else '%g' % g), False)

    def _glow_enter(self):
        '''Look for the template once more before the lighting goes off (in the
        preview it may be switched off by «Распознавание на кадре»).'''
        s = self.session
        res, _ = s.measure_avg(self.cam.grab)
        if s.last_template is None:
            self.sig.log.emit('Свечение: шаблон не найден — G считается, но расстояние до линзы '
                              'неизвестно и фокус по свечению не вычислить. Нужен кадр с подсветкой', True)
        elif not res.template_ok:
            self.sig.log.emit('Свечение: шаблон сейчас не виден, используется кадр %s'
                              % self._clock(s.last_template_time), False)
        self._glow_exposure_enter()

    @staticmethod
    def _clock(t):
        return time.strftime('%H:%M:%S', time.localtime(t))

    def _glow_exposure_enter(self):
        '''Glow mode needs a fixed exposure (G must be comparable between
        frames): auto exposure is switched off, the current value kept.
        Exposure and gain can then be set in the camera's own dialog.'''
        cam = self.cam
        if cam is None:
            return
        before = cam.get_auto_exposure()
        if before is None:
            before = self._auto_known      # set by «Всё автоматически» in this session
        self._auto_before_glow = before
        e = cam.get_exposure()
        cam.set_auto_exposure(False, others=False)
        self._auto_known = False
        if e is not None:
            cam.set_exposure(e)
        self._log_camera_settings('Свечение: автоэкспозиция выключена')

    def _glow_exposure_exit(self):
        cam = self.cam
        if cam is None:
            return
        before = getattr(self, '_auto_before_glow', None)
        if before is True:
            cam.set_auto_exposure(True, others=False)
            self._auto_known = True
            self.sig.log.emit('Автоэкспозиция снова включена', False)
        elif before is None:
            self.sig.log.emit('Автоэкспозиция осталась выключенной; если нужна, нажмите «Всё автоматически» '
                              'в «Настройках камеры…»', False)
        self._auto_before_glow = None

    def show_camera_settings(self):
        '''One window with what is changed often: exposure, gain, auto
        exposure, the glow smoothing; the rest is in the driver's own dialog.
        The fields show the driver's live values (read every second) and
        write to the driver at once; the program keeps no copies of them.'''
        m = self.m
        if self._cam_dialog is None:
            d = QtWidgets.QDialog(m)
            d.setWindowTitle('Настройки камеры')
            lay = QtWidgets.QFormLayout(d)

            exp = QtWidgets.QSpinBox(d)
            exp.setRange(-13, 10)
            exp.setToolTip('Единицы драйвера; для DirectShow — log2 секунд: −6 ≈ 16 мс, −3 ≈ 125 мс, −1 = 0,5 с. '
                           'Изменение выключает автоэкспозицию')
            exp.setKeyboardTracking(False)      # typed value: on Enter / leaving the field
            exp.valueChanged.connect(self._dlg_exposure_changed)
            exp_ms = QtWidgets.QLabel(d)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(exp)
            row.addWidget(exp_ms)
            lay.addRow('Экспозиция', row)

            gain = QtWidgets.QSpinBox(d)
            gain.setRange(0, 10000)
            gain.setToolTip('Усиление (ISO), единицы драйвера')
            gain.setKeyboardTracking(False)
            gain.valueChanged.connect(self._dlg_gain_changed)
            lay.addRow('Усиление', gain)

            auto_exp = QtWidgets.QPushButton('Автоматическая экспозиция', d)
            auto_exp.clicked.connect(self.set_auto_exposure_on)
            lay.addRow(auto_exp)
            auto_all = QtWidgets.QPushButton('Всё автоматически (экспозиция, баланс белого, фокус)', d)
            auto_all.clicked.connect(self.set_camera_auto)
            lay.addRow(auto_all)

            state = QtWidgets.QLabel(d)
            lay.addRow(state)

            sm = QtWidgets.QDoubleSpinBox(d)
            sm.setRange(0.1, 30.0)
            sm.setDecimals(1)
            sm.setSingleStep(0.5)
            sm.setSuffix(' с')
            sm.setToolTip('В «Свечении» G и N — медиана кадров за это время: больше — ровнее, но медленнее отклик')
            sm.valueChanged.connect(lambda v: self._set_cfg('glow_avg_s', float(v)))
            lay.addRow('Сглаживание свечения', sm)

            drv = QtWidgets.QPushButton('Остальные настройки (окно драйвера)…', d)
            drv.clicked.connect(self.show_driver_settings)
            lay.addRow(drv)
            box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close, parent=d)
            box.rejected.connect(d.close)
            lay.addRow(box)
            # QDialog presses its first "auto default" button on Enter: Enter in
            # the exposure field switched auto exposure back on
            for b in d.findChildren(QtWidgets.QPushButton):
                b.setAutoDefault(False)
                b.setDefault(False)

            timer = QtCore.QTimer(d)
            timer.setInterval(1000)
            timer.timeout.connect(self._dlg_refresh)
            d.finished.connect(lambda *_: timer.stop())
            self._cam_dialog = d
            self._dlg = dict(exp=exp, exp_ms=exp_ms, gain=gain, state=state, smooth=sm, timer=timer)
        w = self._dlg
        w['smooth'].blockSignals(True)
        w['smooth'].setValue(float(self.session.cfg.get('glow_avg_s', 1.0)))
        w['smooth'].blockSignals(False)
        self._dlg_refresh()
        w['timer'].start()
        self._cam_dialog.show()
        self._cam_dialog.raise_()

    def _dlg_refresh(self):
        '''Show the driver's current values in the dialog (not over a field being edited).'''
        w = getattr(self, '_dlg', None)
        if w is None:
            return
        connected = self.loop_running
        for k in ('exp', 'gain'):
            w[k].setEnabled(connected)
        if not connected:
            w['state'].setText('Камера не подключена')
            return
        if self._dlg_busy:
            return
        self._dlg_busy = True

        def read():
            return self.cam.get_exposure(), self.cam.get_gain()

        def show(v):
            self._dlg_busy = False
            e, g = v
            for key, val in (('exp', e), ('gain', g)):
                box = w[key]
                if val is not None and not box.hasFocus():
                    box.blockSignals(True)
                    box.setValue(int(round(val)))
                    box.blockSignals(False)
            self._dlg_show_ms()
            auto = {True: 'автоматическая', False: 'ручная', None: 'режим неизвестен'}[self._auto_known]
            w['state'].setText('Экспозиция: %s%s' % (auto, ' · идёт «Свечение»' if self._mode == 'glow' else ''))
        self._in_background(lambda: self._call_in_loop(read), on_done=show)
        # if the read fails, allow the next one
        QtCore.QTimer.singleShot(3000, lambda: setattr(self, '_dlg_busy', False))

    def _dlg_show_ms(self):
        w = self._dlg
        v = int(w['exp'].value())
        w['exp_ms'].setText('≈ %s' % ('%.0f мс' % (1000 * 2.0 ** v) if v < 0 else '%g с' % 2.0 ** v)
                            if v <= 0 else '')

    def _dlg_exposure_changed(self, v):
        self._dlg_show_ms()
        if not self.loop_running:
            return

        def job():
            self.cam.set_auto_exposure(False, others=False)
            ok = self.cam.set_exposure(int(v))
            self._auto_known = False
            return ok, self.cam.get_exposure()

        def done(r):
            ok, now = r
            if not ok:
                self.m.logWarningText('Экспозиция %d не принята драйвером (сейчас %s)' % (
                    v, '—' if now is None else '%g' % now))
        self._in_background(lambda: self._call_in_loop(job), on_done=done)

    def _dlg_gain_changed(self, v):
        if self.loop_running:
            self._in_background(lambda: self._call_in_loop(lambda: self.cam.set_gain(int(v))))

    def set_auto_exposure_on(self):
        if not self.loop_running:
            self.m.logWarningText('Автоэкспозиция: камера не подключена')
            return
        if self._mode == 'glow':
            self.m.logWarningText('Идёт «Свечение»: с автоэкспозицией G между кадрами несравнимы')

        def job():
            self.cam.set_auto_exposure(True, others=False)
            self._auto_known = True
        self._in_background(lambda: self._call_in_loop(job),
                            on_done=lambda _: self.m.logText('Автоэкспозиция включена'))

    def set_camera_auto(self):
        '''One click instead of ticking every «Auto» box in the driver's dialog.'''
        if not self.loop_running:
            self.m.logWarningText('Всё автоматически: камера не подключена')
            return
        glow = self._mode == 'glow'

        def job():
            res = self.cam.set_all_auto(exposure=not glow)
            if res.get('exposure'):
                self._auto_known = True
            return res

        def done(res):
            names = {'exposure': 'экспозиция', 'white balance': 'баланс белого', 'focus': 'фокус'}
            parts = ['%s %s' % (names[k], 'да' if v else 'нет (драйвер не принял)') for k, v in res.items()]
            text = 'Авторежимы камеры: ' + (', '.join(parts) if parts else 'нет')
            if glow:
                text += '; экспозиция оставлена ручной: идёт «Свечение»'
            self.m.logText(text + '. Усиление и остальное — в окне драйвера')
        self._in_background(lambda: self._call_in_loop(job), on_done=done)

    def show_driver_settings(self):
        '''The driver's own settings dialog: exposure, gain, auto modes.'''
        if not self.loop_running:
            self.m.logWarningText('Окно драйвера: камера не подключена')
            return

        # auto exposure can be changed there unseen: do not "restore" it after the glow mode
        self._auto_known = None

        def done(ok):
            if not ok:
                self.m.logWarningText('У драйвера этой камеры нет окна настроек (или его не удалось открыть)')
        self._in_background(lambda: self._call_in_loop(self.cam.show_driver_settings), on_done=done)

    def _call_in_loop(self, fn, timeout=30.0):
        '''Run fn in the camera loop and wait for its result (any thread but the loop).'''
        if not self.loop_running:
            raise RuntimeError('камера не подключена')
        event, box = threading.Event(), {}
        self._cmd.put((fn, event, box))
        if not event.wait(timeout):
            raise RuntimeError('нет ответа от камеры')
        if 'error' in box:
            raise box['error']
        return box['result']

    def _in_background(self, fn, on_done=None):
        '''Run fn (which may call _call_in_loop) without freezing the GUI.'''
        def job():
            try:
                result = fn()
            except Exception as exc:
                self.sig.log.emit('Фокус: ' + str(exc), True)
                return
            if on_done is not None:
                self.sig.done.emit(lambda: on_done(result))
        self.m.threadpool.start(Worker(job))

    def _measure_avg(self):
        return self._call_in_loop(lambda: self.session.measure_avg(self.cam.grab_fresh))

    def _on_loop_stopped(self):
        self._set_camera_widgets(False)
        self.picker.cancel()
        for b in (self.m.focusAlignButton, self.m.focusGlowButton,
                  self.m.focusTemplateAreaButton, self.m.focusGlowAreaButton):
            b.blockSignals(True)
            b.setChecked(False)
            b.blockSignals(False)
        self._restore_after_scan()
        self.m.logText('Камера отключена')

    # ------------------------------------------------------------------
    # display

    def _on_frame(self, img, res, delta, glow):
        self._last_frame = img
        tol_ok = None if not np.isfinite(delta) else abs(delta) <= self.session.tol_mm
        g = glow[1] if glow else None
        c = self.session.cfg
        # the focus area fixed by the glow: also in the glow mode, to compare the spot with it
        spot = self.session.focus_spot_px(res) if res is not None else \
            (self.session.focus_spot_px() if glow is not None else None)
        over = GM.draw_overlay(img, res, g, tol_ok, c.get('template_area'), c.get('glow_area'), spot)
        self._show(self.m.focusPreviewView, over)
        if self._full_view is not None and self._full_view.isVisible():
            self._show(self._full_view, over)
        if res is not None:
            self._last_res = res
            self._update_labels(res, delta)
        if glow is not None:
            self._update_glow(*glow)

    @staticmethod
    def _to_qimage(bgr):
        a = np.ascontiguousarray(np.clip(bgr, 0, 255).astype(np.uint8)[..., ::-1])
        h, w = a.shape[:2]
        return QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()

    def _show(self, label, bgr, fit=True):
        pix = QtGui.QPixmap.fromImage(self._to_qimage(bgr))
        if fit:
            pix = pix.scaled(label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        label.setPixmap(pix)

    def save_snapshot(self):
        '''Save the current camera frame (without overlay) to saves/microscope.'''
        img = self._last_frame
        if img is None:
            self.m.logWarningText('Снимок: нет кадра (камера не подключена?)')
            return
        folder = os.path.join('saves', 'microscope')
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime('frame_%Y%m%d_%H%M%S.png'))
        a = np.clip(img, 0, 255).astype(np.uint8)
        if not GM.cv2.imwrite(path, a):
            self.m.logWarningText('Снимок не сохранён: ' + path)
            return
        self.m.logText('Снимок сохранён: ' + os.path.abspath(path))

    def show_full_frame(self):
        if self._full_view is None:
            v = QtWidgets.QLabel()
            v.setWindowTitle('Фокус: полный кадр')
            v.setAlignment(QtCore.Qt.AlignCenter)
            v.setStyleSheet('background-color: black;')
            v.setMinimumSize(160, 128)
            v.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
            v.resize(960, 790)
            self._full_view = v
            self.picker.add(v)
            if self.picker.active:
                v.setCursor(QtCore.Qt.CrossCursor)
        self._full_view.show()
        self._full_view.raise_()

    def _update_labels(self, res, delta):
        m = self.m
        if not res.ok:
            m.focusDeltaLabel.setText('—')
            m.focusDeltaLabel.setStyleSheet('color: gray;')
            if res.template_ok:
                m.focusAbsLabel.setText('Шаблон найден, волокна в кадре нет: измеряется только свечение')
                self._update_scale_label(res)
            else:
                m.focusAbsLabel.setText('Нет измерения: ' + res.reason)
            return
        tol = self.session.tol_mm
        um = delta * 1000.0
        if abs(delta) <= tol:
            colour, hint = 'green', 'в допуске'
        else:
            colour = 'red'
            hint = 'линзу к волокну' if delta > 0 else 'линзу от волокна'
        hit = self.session.in_spot(res)
        if hit is not None:
            hint = ('в зоне фокуса, ' if hit else 'мимо зоны фокуса, ') + hint
            if hit and colour == 'red':
                colour = '#d06000'
        m.focusDeltaLabel.setText('δ = %+.0f мкм  (%s)' % (um, hint))
        m.focusDeltaLabel.setStyleSheet('color: %s; font-weight: bold;' % colour)
        f = float(self.session.cfg['params']['bfl_mm'])
        text = 'd = %.3f мм, d − f = %+.0f мкм, d0 = %.3f мм' % (res.d_mm, (res.d_mm - f) * 1000, self.session.d0)
        sp = self.session.cfg.get('focus_spot')
        if sp:
            text += '; δ — от зоны фокуса (%+.2f мм от оси линзы)' % (sp['s_px'] * sp['k_mm_per_px'])
        ang = self.session.fiber_vs_stage_deg(res)
        if ang is not None:
            text = self._stage_angle_text(ang) + '; ' + text
        m.focusAbsLabel.setText(text)
        self._update_scale_label(res)

    @staticmethod
    def _stage_angle_text(deg, side_known=True):
        '''Fiber to the motion of the stage: 0 is the goal of the alignment.'''
        text = 'угол волокна к ходу подвижки %.2f° (%.1f мкм/мм' % (abs(deg), abs(math.tan(math.radians(deg))) * 1000)
        if side_known and abs(deg) >= 0.005:
            text += ', правый край %s' % ('дальше от линзы' if deg > 0 else 'ближе к линзе')
        return text + ')'

    def _update_scale_label(self, res=None):
        cfg = self.session.cfg
        src = cfg['params'].get('scale_source', 'tips')
        names = {'tips': 'по выступам', 'lens_shift': 'по сдвигу линзы', 'fiber': 'по волокну',
                 'manual': 'вручную'}
        if res is not None and res.template_ok:
            text = 'k = %.2f мкм/px (%s)' % (res.k_mm_per_px * 1000, names.get(src, src))
            if res.ok:
                text += '; волокно к плоскости линзы %.1f°' % res.fiber_vs_lens_deg
            if res.warnings:
                text += '; ' + '; '.join(res.warnings)
        else:
            text = 'масштаб: %s' % names.get(src, src)
        self.m.focusScaleLabel.setText(text)

    def _update_glow(self, st, gl):
        txt = 'G = %.0f  (%.0f %% от макс. %.0f), пик %.0f, медиана %d кадров' % (
            st.G, st.percent, st.G_max, gl.peak, getattr(st, 'n_avg', 1))
        if np.isfinite(getattr(st, 'N', float('nan'))):
            txt += '; N = %.0f px' % st.N
            if np.isfinite(st.N_min):
                txt += ' (мин. %.0f)' % st.N_min
        if not gl.ok:
            txt += ' — пятна нет' + (' внутри области' if self.session.cfg.get('glow_area') else '')
        elif gl.at_edge:
            txt += ' — у края области: возможно, это блик снаружи'
        if np.isfinite(st.s_mm):
            txt += ', пятно %+.2f мм от оси линзы' % st.s_mm
        if np.isfinite(st.d_mm):
            txt += ', d пятна = %.2f мм' % st.d_mm
        if st.saturated:
            txt += ' — ПЕРЕСВЕТ: уменьшите экспозицию или мощность'
        self.m.focusGlowLabel.setText(txt)
        self.m.focusGlowLabel.setStyleSheet('color: red;' if st.saturated else '')
        now = time.time()
        if now - self._last_plot > 0.5 and st.history:
            self._last_plot = now
            hist = st.history[-600:]
            t = [h[0] for h in hist]
            g = [h[1] for h in hist]
            n = [h[2] if len(h) > 2 else float('nan') for h in hist]
            ax = self._clear_plot()
            # brightness: the main (larger) panel; spot size: a smaller one below
            ax_n = self._split_plot()
            ax.plot(t, g, color='m', lw=1)
            ax.axhline(st.G_max, color='m', ls='--', lw=0.8)
            ax.set_ylabel('G (яркость)')
            if ax_n is None:            # no figure to split (should not happen)
                ax.set_xlabel('t, с')
                self.canvas.draw()
                return
            ax.tick_params(labelbottom=False)
            ax_n.plot(t, n, color='tab:blue', lw=1)
            if np.isfinite(st.N_min):
                ax_n.axhline(st.N_min, color='tab:blue', ls='--', lw=0.8)
            nn = [v for v in n if np.isfinite(v)]
            ax_n.set_ylim(0, max(nn) * 1.1 + 1 if nn else 1)
            ax_n.set_xlim(ax.get_xlim())
            ax_n.set_ylabel('N, пикс.')
            ax_n.set_xlabel('t, с')
            self.canvas.draw()

    def _clear_plot(self):
        # the canvas comes with a twin axis sharing x; it is not used here and
        # would pull the x range toward 0, so it is removed from the figure
        ax2 = getattr(self.canvas, 'axes_2', None)
        fig = getattr(self.canvas, 'figure', None)
        if ax2 is not None and fig is not None and ax2 in fig.axes:
            fig.delaxes(ax2)
        for name in ('_twin_ax', '_sub_ax'):
            extra = getattr(self, name, None)
            if extra is not None and fig is not None and extra in fig.axes:
                fig.delaxes(extra)
            setattr(self, name, None)
        ax = self.canvas.axes
        if getattr(self, '_main_pos', None) is not None:
            ax.set_position(self._main_pos)      # back to the full panel
        ax.cla()
        return ax

    def _split_plot(self, ratio=0.3, gap=0.06):
        '''Shrink the main axes to the top part of its panel and add a smaller
        axes below it (ratio of the panel height). Undone by _clear_plot.'''
        fig = getattr(self.canvas, 'figure', None)
        ax = self.canvas.axes
        if fig is None:
            return None
        if getattr(self, '_main_pos', None) is None:
            self._main_pos = ax.get_position()
        p = self._main_pos
        lift = 0.04                     # room for the time label under the lower panel
        y0, height = p.y0 + lift, p.height - lift
        h_sub = height * ratio
        h_gap = height * gap
        ax.set_position([p.x0, y0 + h_sub + h_gap, p.width, height - h_sub - h_gap])
        self._sub_ax = fig.add_axes([p.x0, y0, p.width, h_sub])
        return self._sub_ax

    def _on_log(self, text, warn):
        (self.m.logWarningText if warn else self.m.logText)(text)

    def _on_ask(self, text):
        r = QtWidgets.QMessageBox.question(self.m, 'Фокус', text,
                                           QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        self._ask_answer = r == QtWidgets.QMessageBox.Yes
        self._ask_event.set()

    def _ask_from_worker(self, text, timeout=600):
        self._ask_event.clear()
        self.sig.ask.emit(text)
        if not self._ask_event.wait(timeout):
            return False
        return self._ask_answer

    # ------------------------------------------------------------------
    # calibration and focus

    def calibrate_fiber(self):
        if not self._fiber_expected('Калибровка по волокну'):
            return

        def done(r):
            res, _ = r
            if not res.ok:
                self.m.logWarningText('Масштаб: нет измерения (' + res.reason + ')')
                return
            self.m.logText('Масштаб по выступам %.2f мкм/px, по ширине волокна %.2f мкм/px (ширина %.1f px)'
                           % (res.k_tips * 1000, res.k_fiber * 1000, res.fiber.width_px))
            if np.isfinite(res.k_fiber) and abs(res.k_fiber / res.k_tips - 1) > 0.1:
                self.m.logWarningText('Масштаб по волокну и по выступам расходится больше чем на 10 %: '
                                      'на тёмном фоне видимая ширина волокна (блик) ненадёжна')
        self._in_background(self._measure_avg, done)

    def calibrate_lens(self):
        m = self.m
        if self._calib_step == 0:
            def done(r):
                res, _ = r
                try:
                    self.session.lens_calib_start(res)
                except ValueError as exc:
                    m.logWarningText('Калибровка: ' + str(exc))
                    return
                self._calib_step = 1
                m.calibLensButton.setText('Готово: сдвинул на 5 мм')
                m.logText('Калибровка: сдвиньте линзу микроподвижкой ровно на %.1f мм к волокну '
                          '(вилку отведите в сторону) и нажмите «Готово»'
                          % self.session.cfg['lens_shift_mm'])
            self._in_background(self._measure_avg, done)
        else:
            def done(r):
                res, _ = r
                self._calib_step = 0
                m.calibLensButton.setText("Сдвиг линзы 5 мм")
                try:
                    out = self.session.lens_calib_finish(res)
                except ValueError as exc:
                    m.logWarningText('Калибровка: ' + str(exc))
                    return
                m.logText('Масштаб по сдвигу линзы: %.3f мкм/px (по выступам %.3f, отношение %.4f); '
                          'ось линзы отклонена от нормали к линии выступов на %.1f мрад. '
                          'Верните линзу и зафиксируйте фокус заново.'
                          % (out['k_mm_per_px'] * 1000, out['k_tips'] * 1000, out['ratio'],
                             out['angle_mrad']))
                self._update_scale_label()
            self._in_background(self._measure_avg, done)

    def fix_focus(self):
        if not self._fiber_expected('Зафиксировать фокус'):
            return

        def done(r):
            res, _ = r
            try:
                d0 = self.session.fix_focus(res)
            except ValueError as exc:
                self.m.logWarningText('Фокус не зафиксирован: ' + str(exc))
                return
            self.m.logText('Фокус зафиксирован: d0 = %.3f мм (d0 − f = %+.0f мкм)'
                           % (d0, (d0 - float(self.session.cfg['params']['bfl_mm'])) * 1000))
        self._in_background(self._measure_avg, done)

    # ------------------------------------------------------------------
    # alignment and glow

    def toggle_align(self, on):
        if on and not self._fiber_expected('Юстировка'):
            self.m.focusAlignButton.setChecked(False)
            return
        if on and self.m.focusGlowButton.isChecked():
            self.m.focusGlowButton.setChecked(False)
        self._mode = 'align' if on else 'preview'

    def toggle_glow(self, on):
        m = self.m
        if on:
            if m.focusAlignButton.isChecked():
                m.focusAlignButton.setChecked(False)
            test = self.session.cfg.get('test_pos_mm')
            if test is not None and hasattr(m, 'Motor') and not getattr(self, '_burning', False):
                r = QtWidgets.QMessageBox.question(
                    m, 'Фокус по свечению',
                    'Свечение сильно нагревает волокно. Отвести подвижку на тестовую точку %.3f мм?' % test,
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
                if r == QtWidgets.QMessageBox.Yes:
                    self._in_background(lambda: m.Motor.move_to(test, True))
            self.session.glow_start()
            if self.loop_running:
                self._in_background(lambda: self._call_in_loop(self._glow_enter))
            self._mode = 'glow'
            m.logText('Свечение: выключите подсветку микроскопа и включите лазер (кнопка Laser ON, '
                      'шаттер открыт). Максимизируйте G перископом и линзой.')
        else:
            self._mode = 'preview'
            self.session.glow_stop()
            if self.loop_running:
                self._in_background(lambda: self._call_in_loop(self._glow_exposure_exit))
            m.logText('Свечение выключено, положение точки запомнено. Выключите лазер и нажмите '
                      '«Зафиксировать фокус по свечению». Если двигали линзу, сначала включите подсветку, '
                      'чтобы шаблон был виден')

    def fix_glow_focus(self):
        m = self.m
        if m.focusGlowButton.isChecked():
            m.focusGlowButton.setChecked(False)

        def done(r):
            res, _ = r
            try:
                d0, corr = self.session.glow_fix(res)
            except ValueError as exc:
                m.logWarningText('Фокус по свечению: ' + str(exc))
                return
            info = self.session.glow_fix_info
            text = 'Зона фокуса — место свечения: %+.2f мм от оси линзы, %.3f мм от линзы (к номиналу %+.0f мкм), ' \
                   'радиус %.0f мкм. Волокно теперь проверяется на попадание в неё' \
                   % (info['s_mm'], d0, corr * 1000, info['r_mm'] * 1000)
            g = self.session.cfg.get('glow_G')
            if g is not None:
                text += '; G = %.0f (макс. %.0f)' % (g, self.session.cfg.get('glow_G_max', g))
                if self.session.cfg.get('glow_N') is not None:
                    text += ', N = %.0f px' % self.session.cfg['glow_N']
            m.logText(text)
            if not info['template_now']:
                m.logWarningText('Шаблон сейчас не виден, взят из кадра %s. Если после этого двигали линзу '
                                 'или микроскоп, зона фокуса неверна: включите подсветку и зафиксируйте ещё раз'
                                 % self._clock(info['template_time']))
            if np.isfinite(info.get('delta_mm', float('nan'))) and abs(info['delta_mm']) > self.session.tol_mm:
                m.logWarningText('Волокно на кадре с подсветкой не там, где была светящаяся точка: '
                                 'δ = %+.0f мкм' % (info['delta_mm'] * 1000))
        self._in_background(self._measure_avg, done)

    # ------------------------------------------------------------------
    # scan

    def toggle_scan(self):
        if self._mode != 'scan' and not self._fiber_expected('Прогон'):
            return
        if self._mode == 'scan':
            self._stop_scan.set()
            return
        m = self.m
        if not m.isNotStarted.is_set():
            m.logWarningText('Прогон недоступен: идёт прожиг')
            return
        if getattr(m, 'laserIsOn', False):
            m.logWarningText('Прогон недоступен: лазер включён')
            return
        xs = self.session.scan_positions(m.annealStartPos.value(), m.annealStopPos.value())
        if not hasattr(m, 'Motor'):
            m.logWarningText('Подвижка не подключена: прогон в режиме симуляции (без движения)')
        self._scan_xy = []
        self._scan_range = (min(xs), max(xs))
        self._stop_scan.clear()
        self._scan_xs = xs
        self._block_for_scan(True)
        m.focusScanButton.setText('Стоп')
        m.logText('Прогон: %d точек от %.3f до %.3f мм' % (len(xs), xs[0], xs[-1]))
        self._mode = 'scan'

    def _do_scan(self):
        m = self.m
        try:
            shutter = getattr(m, 'Shutter', None)
            if shutter is not None and str(shutter.getToggle()) == '1':
                self.sig.log.emit('Прогон отменён: шаттер открыт', True)
                self.sig.scanDone.emit(None)
                return
        except Exception:
            pass
        motor = getattr(m, 'Motor', None)

        def move_to(x):
            if motor is not None:
                motor.move_to(x, True)

        def on_point(p):
            self.sig.scanPoint.emit(p)
            res = self.session.last
            self.sig.frame.emit(self.session.last_frame, res, p.delta_mm, None)

        summary = self.session.run_scan(self._scan_xs, move_to, self.cam.grab_fresh,
                                        stop_event=self._stop_scan, on_point=on_point,
                                        log=lambda t, w: self.sig.log.emit(t, w),
                                        real_motion=motor is not None)
        self.sig.scanDone.emit(summary)

    def _block_for_scan(self, flag):
        m = self.m
        if flag:
            widgets = [m.ConnectionBox, m.StagesConrtolBox, m.ParametersBox, m.annealBox,
                       m.startButton, m.focusCameraBox, m.focusParamsBox,
                       m.calibFiberButton, m.calibLensButton, m.fixFocusButton, m.focusAlignButton,
                       m.focusGlowButton, m.fixGlowFocusButton, m.focusSaveButton]
            self._blocked = [w for w in widgets if w.isEnabled()]
            for w in self._blocked:
                w.setEnabled(False)
        else:
            for w in self._blocked:
                w.setEnabled(True)
            self._blocked = []

    def _restore_after_scan(self):
        if self._blocked:
            self._block_for_scan(False)
        self.m.focusScanButton.setText('Прогон')

    def _on_scan_point(self, p):
        if p.ok:
            self._scan_xy.append((p.x, p.delta_mm * 1000))
        else:
            self.m.logWarningText('Точка %.3f мм: %s' % (p.x, p.note))
        if p.note and p.ok:
            self.m.logWarningText('Точка %.3f мм: %s' % (p.x, p.note))
        self._plot_scan()

    def _plot_scan(self, summary=None):
        ax = self._clear_plot()
        tol = self.session.cfg['tol_um']
        ax.axhspan(-tol, tol, color='green', alpha=0.12)
        if self._scan_xy:
            x, d = zip(*self._scan_xy)
            ax.plot(x, d, 'o-', ms=3)
            # x range = measured coordinates (or the planned range of the scan)
            lo, hi = min(x), max(x)
            if self._scan_range is not None:
                lo, hi = min(lo, self._scan_range[0]), max(hi, self._scan_range[1])
            pad = 0.03 * (hi - lo) if hi > lo else 0.5
            ax.set_xlim(lo - pad, hi + pad)
        ax.axhline(0, color='gray', lw=0.8)
        ax.set_xlabel('x, мм')
        ax.set_ylabel('δ, мкм')
        if summary and 'R' in summary:
            ax.set_title('R = %.0f мкм' % (summary['R'] * 1000), fontsize=9)
        self.canvas.draw()

    def _on_scan_done(self, summary):
        self._restore_after_scan()
        self._mode = 'preview' if self.loop_running else self._mode
        if not summary or summary.get('n', 0) == 0:
            self.m.focusVerdictLabel.setText('Прогон: нет достоверных точек')
            return
        # the points were rescaled with one scale for the whole scan
        self._scan_xy = [(p.x, p.delta_mm * 1000) for p in self.session.scan_points if p.ok]
        self._plot_scan(summary)
        text = self._summary_text(summary)
        self.m.focusVerdictLabel.setText(text)
        self.m.logText('Прогон завершён: ' + text)
        ax = self.session.cfg.get('stage_axis')
        if ax and ax.get('deg') is not None and 'stage_side' in summary:
            self.m.logText('Ход подвижки запомнен (%+.2f° к плоскости линзы): угол волокна к нему '
                           'показывается под кадром, при юстировке сводите его к 0' % ax['deg'])
        elif 'stage_angle_deg' in summary and not (ax and ax.get('deg') is not None):
            self.m.logText('Живой угол к ходу подвижки пока не показать: по кадрам не видно, в какую сторону '
                           'едет волокно. Измените наклон волокна больше чем на 0.3° и повторите прогон')

    @staticmethod
    def _summary_text(s):
        '''One-line verdict from a scan summary (live or read from a CSV).'''
        def f(key):
            v = s.get(key)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
        parts = []
        if f('R') is not None:
            parts.append('R = %.0f мкм' % (f('R') * 1000))
        if s.get('verdict'):
            parts.append(str(s['verdict']))
        text = ', '.join(parts)
        if s.get('fits_one_position') is True and s.get('in_tol') is False and f('lens_shift') is not None:
            text += '; сдвиньте линзу на %.0f мкм %s' % (
                abs(f('lens_shift')) * 1000, 'к волокну' if f('lens_shift') > 0 else 'от волокна')
        if f('tilt_mrad') is not None:
            deg = f('stage_angle_deg')
            if deg is None:         # an old file or a short scan
                deg = abs(math.degrees(f('tilt_mrad') / 1000))
            text += '; ' + FocusController._stage_angle_text(deg, f('stage_side') is not None)
            if f('stage_angle_err_deg') is not None:
                text += ' ±%.2f°' % f('stage_angle_err_deg')
            if f('bow') is not None:
                text += ', изгиб %.0f мкм' % (f('bow') * 1000)
        if f('glow_G') is not None:
            text += '; фокус по свечению: G = %.0f' % f('glow_G')
            if f('glow_G_max') is not None:
                text += ' (макс. %.0f)' % f('glow_G_max')
            if s.get('glow_saturated') is True:
                text += ', пересвет'
        return text

    def open_scans(self):
        '''Load one or several saved scans (CSV) and plot them together.'''
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self.m, 'Открыть прогоны фокуса', 'saves', 'Прогон фокуса (focus_scan_*.csv);;CSV (*.csv)')
        if not paths:
            return
        scans = []
        for p in sorted(paths):
            try:
                scans.append(load_scan_csv(p))
            except Exception as exc:
                self.m.logWarningText('Не открыт %s: %s' % (os.path.basename(p), exc))
        if scans:
            self.show_scans(scans)

    def show_scans(self, scans):
        ax = self._clear_plot()
        tols = [sc['summary'].get('tol_um') for sc in scans]
        tol = next((t for t in tols if isinstance(t, float)), float(self.session.cfg['tol_um']))
        ax.axhspan(-tol, tol, color='green', alpha=0.12)
        ax.axhline(0, color='gray', lw=0.8)
        xs = []
        for sc in scans:
            if not sc['x']:
                continue
            label = sc['name'].replace('focus_scan_', '').replace('.csv', '')
            ax.plot(sc['x'], sc['delta_um'], 'o-', ms=3, label=label)
            xs += sc['x']
        if xs:
            lo, hi = min(xs), max(xs)
            pad = 0.03 * (hi - lo) if hi > lo else 0.5
            ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel('x, мм')
        ax.set_ylabel('δ, мкм')
        if len(scans) > 1:
            ax.legend(fontsize=7)
        else:
            s = scans[0]['summary']
            title = scans[0]['name']
            if isinstance(s.get('R'), float):
                title += ':  R = %.0f мкм' % (s['R'] * 1000)
            ax.set_title(title, fontsize=9)
        self.canvas.draw()
        lines = []
        for sc in scans:
            s = sc['summary']
            line = '%s: %d точек' % (sc['name'], len(sc['x']))
            txt = self._summary_text(s)
            if txt:
                line += '; ' + txt
            if isinstance(s.get('d0_mm'), float):
                line += '; d0 = %.3f мм' % s['d0_mm']
            lines.append(line)
            self.m.logText('Прогон из файла ' + line)
        self.m.focusVerdictLabel.setText('\n'.join(lines))
        tabs = getattr(self.m, 'focusViewTabs', None)
        if tabs is not None:
            tabs.setCurrentWidget(self.m.focusPlotPage)

    def save_scan(self):
        if not self.session.scan_points:
            self.m.logWarningText('Нет результатов прогона')
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self.m, 'Папка для результатов', 'saves')
        if not folder:
            return
        try:
            paths = self.session.save_scan(folder)
        except Exception as exc:
            self.m.logWarningText('Не сохранено: ' + str(exc))
            return
        self.m.logText('Сохранено: ' + ', '.join(os.path.basename(p) for p in paths))

    # ------------------------------------------------------------------
    # check before shots (called from ImpulseMaker.start in a worker thread)

    def check_point(self, x):
        '''True: go on burning this point. False: stop the process.'''
        if not self.m.focusCheckBox.isChecked():
            return True
        if not self.loop_running:
            return self._ask_from_worker('Проверка фокуса включена, но камера не подключена. '
                                         'Продолжить прожиг без проверки?')
        try:
            res, delta = self._measure_avg()
        except Exception as exc:
            res, delta = None, float('nan')
            self.sig.log.emit('Проверка фокуса: ' + str(exc), True)
        ok, text = self.session.check(res, delta)
        if self.session.cfg.get('no_fiber'):
            text += ' (стоит галочка «Без волокна»)'
        self.sig.log.emit('Фокус в точке %.3f мм: %s' % (x, text), not ok)
        if ok:
            return True
        return self._ask_from_worker('Точка %.3f мм: %s, вне допуска ±%.0f мкм.\nПродолжить прожиг?'
                                     % (x, text, self.session.cfg['tol_um']))
