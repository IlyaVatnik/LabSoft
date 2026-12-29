import importlib
import threading
import time
import sys
import os
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d
import json

from im_classes.CustomTable import CustomTable
from im_classes.FocusController import FocusController
from im_classes.LaserPowerMonitor import LaserPowerMonitor
from im_classes.ShutterMonitor import ShutterMonitor
from im_classes.StageMonitor import SharedMotor, StageMonitor
from common.Common import Worker, CommonClass, resource_path
from common import AppSettings
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT as NavigationToolbar
import matplotlib.pyplot as plt

from ui import IM as ui
from PyQt5.QtWidgets import QFileDialog
from PyQt5.QtWidgets import QTableWidgetItem
from PyQt5 import QtCore, QtWidgets, QtGui

DEBUG = False


def _format_duration(seconds):
    '''Format a number of seconds as H:MM:SS (or M:SS) for the log.'''
    seconds = int(round(max(0, seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


_version_ = '2.7'
_date_ = '2026.12.29'

LASER_VIEW = {  # state read from UC-2000: (text, style, tooltip)
    True: ('Лазер включён', 'background-color: #ff6060; font-weight: bold;', 'Нажмите, чтобы выключить'),
    False: ('Лазер выключен', '', 'Нажмите, чтобы включить (мощность — Laser power)'),
    None: ('Лазер: нет связи', 'color: gray;',
           'Контроллер лазера не подключён или не отвечает.\nНажатие отправит команду «выключить»'),
}


class MplCanvas(FigureCanvasQTAgg):
    '''Canvas for combining matplotlib plots and qt graphics'''

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = fig.add_subplot(111)
        self.axes_2 = self.axes.twinx()
        super(MplCanvas, self).__init__(fig)


class MainApp(CommonClass, ui.Ui_MainWindow):

    # laser state for the GUI: (is_on, message, is_error); emitted from any thread
    laserStateChanged = QtCore.pyqtSignal(bool, str, bool)

    def __init__(self):
        ''''Class initialization'''

        # Define constants
        self.sliderZero = 1548.195
        self.stepsInMm = 2.5/1000
        self.filedir = "saves"
        self.ERVdir = "."
        self.IMSdir = "."
        self.conversionFilePath = "."

        # Run initialization
        CommonClass.__init__(self)
        ui.Ui_MainWindow.__init__(self)
        self.setupUi(self)
        self.setWindowTitle("ImpulseMaker V. "+_version_+', date  ' + _date_)
        self.setWindowIcon(QtGui.QIcon(resource_path('assets/impulsemaker.ico')))
        self.isNotStarted = threading.Event()
        self.isNotStarted.set()
        self.laserIsOn = False
        self.laserCommands = 0      # on/off commands sent so far
        self.laserState = None      # shown on the button: True, False or None (unknown)
        # progress of the current modification (None when not started/resumed),
        # kept between a "Pause" and the next "Resume" so the process continues
        self._process_state = None
        # True when the running process is being paused (keeps the progress),
        # False means a "Stop" (discards the progress)
        self._pauseRequested = False

        self.tableWidget = CustomTable(self.tab)
        self.setupButtons()
        self.setupBox()

        # Start to detect equipment
        if not DEBUG:
            self.threadpool.start(self.worker1)
            self.threadpool.start(self.worker2)

        # define plotы for function generator
        self.canvas = MplCanvas(self, width=5, height=4, dpi=100)
        toolbar = NavigationToolbar(self.canvas, self)

        layout = QtWidgets.QGridLayout(self.tab_2)
        layout.addWidget(toolbar)
        layout.addWidget(self.canvas)

        # define  ERV plot for correction
        self.ERVcanvas = MplCanvas(self, dpi=70)
        ERVlayout = QtWidgets.QGridLayout(self.ERVView)
        ERVlayout.addWidget(self.ERVcanvas)

        # define  correction plot for correction
        self.corCanvas = MplCanvas(self, dpi=70)
        corLayout = QtWidgets.QGridLayout(self.correctionView)
        corLayout.addWidget(self.corCanvas)

        # "Фокус" tab: lens-fiber focus control with the USB microscope
        self.focusCanvas = MplCanvas(self, dpi=70)
        focusLayout = QtWidgets.QGridLayout(self.focusPlotView)
        focusLayout.setContentsMargins(0, 0, 0, 0)
        focusLayout.addWidget(self.focusCanvas)
        self.focus = FocusController(self, self.focusCanvas,
                                     config_path='focus_config.json')

        # measured laser power above the tabs (closed loop sensor of the laser)
        self.laserPower = LaserPowerMonitor(self, self.laserPowerLabel)
        self.laserPower.stateRead.connect(self.showLaserState)
        self.showLaserState(None)
        if not DEBUG:
            self.laserPower.start()

        # coordinate of the stage above "Move by"
        self.stagePosition = StageMonitor(self, self.stagePositionLabel)
        if not DEBUG:
            self.stagePosition.start()

        # state of the shutter on its button
        self.shutterState = ShutterMonitor(self, self.toggleShutterButton)
        if not DEBUG:
            self.shutterState.start()

        # resizable window: the tabs and the log grow, the left column stays
        self._baseGeometry = {w: w.geometry() for w in (self.tabWidget, self.LogBox, self.LogField)}
        self.resize(1100, 780)

        # define interpolation scipy objects for calibration R_eff<->N_shots
        self.N_to_dR = None
        self.dR_to_N = None

        # settings of all fields: menu + automatic load at start
        self.setupSettingsMenu()
        if os.path.exists(AppSettings.DEFAULT_FILE):
            self.loadSettings(AppSettings.DEFAULT_FILE)

    # ------------------------------------------------------------------
    # settings of all input fields (ImpulseMaker_settings.json)

    def setupSettingsMenu(self):
        menu = self.menubar.addMenu('Настройки')
        for text, slot, key in (
                ('Сохранить настройки', lambda: self.saveSettings(AppSettings.DEFAULT_FILE), 'Ctrl+S'),
                ('Сохранить настройки как…', lambda: self.saveSettings(None), None),
                ('Загрузить настройки', lambda: self.loadSettings(AppSettings.DEFAULT_FILE), None),
                ('Загрузить настройки из файла…', lambda: self.loadSettings(None), None)):
            act = menu.addAction(text)
            act.triggered.connect(slot)
            if key:
                act.setShortcut(key)
        self.menubar.show()

    def saveSettings(self, path):
        '''All input fields of the window to a JSON file (path None: ask).'''
        if path is None:
            path = QFileDialog.getSaveFileName(self, 'Сохранить настройки', AppSettings.DEFAULT_FILE,
                                               'Настройки ImpulseMaker (*.json)')[0]
            if not path:
                return
        try:
            n = AppSettings.save(self, path, extra={'filedir': self.filedir})
        except Exception:
            self.logWarningText('Настройки не сохранены: ' + str(sys.exc_info()[1]))
            return
        self.logText('Настройки сохранены (%d полей): %s' % (n, os.path.abspath(path)))

    def loadSettings(self, path):
        '''Fields from a JSON file saved by saveSettings (path None: ask).'''
        if path is None:
            path = QFileDialog.getOpenFileName(self, 'Загрузить настройки', '.',
                                               'Настройки ImpulseMaker (*.json)')[0]
            if not path:
                return
        try:
            n, missing, extra = AppSettings.load(self, path)
        except Exception:
            self.logWarningText('Настройки не загружены: ' + str(sys.exc_info()[1]))
            return
        if extra.get('filedir'):
            self.filedir = extra['filedir']
        text = 'Настройки загружены (%d полей): %s' % (n, os.path.abspath(path))
        if missing:
            text += '; нет в программе: ' + ', '.join(missing)
        self.logText(text)

    def update_plot(self):
        '''
        Draw/redraw the function plot in the "N(x)" tab from table located in
        the "Main functions" tab.

        Returns
        -------
        None.

        '''
        if self.tabWidget.currentIndex() == 1 and self.tableWidget.rowCount() > 1:
            try:
                x_data = []
                N_data = []
                dR_data = []
                num_lines = self.tableWidget.rowCount()
                # if self.
                for i in range(0, num_lines):
                    x_item = self.tableWidget.item(i, 0)
                    n_item = self.tableWidget.item(i, 1)
                    dR_item = self.tableWidget.item(i, 2)
                    x = float(x_item.text())
                    try:
                        n = int(n_item.text())
                    except:
                        n = 0
                    try:
                        dR = float(dR_item.text())
                    except:
                        dR = 0

                    x_data.append(x)
                    N_data.append(n)
                    dR_data.append(dR)

                x_data = np.asarray(x_data, dtype=float)
                N_data = np.asarray(N_data, dtype=float)
                dR_data = np.asarray(dR_data, dtype=float)

                self.canvas.axes.cla()  # Clear the canvas.
                self.canvas.axes_2.cla()  # Clear the canvas.

                # A single-pass file has x sorted (increasing or decreasing) and
                # is drawn as a line. A multi-pass plan (e.g. SNAP plans) sweeps
                # the same region several times, so x jumps back at every pass
                # start; drawing it row by row would smear into a triangle. For
                # such files we sum the shots of all passes at each position.
                diffs = np.diff(x_data)
                monotonic = (np.all(diffs >= -1e-9) or
                             np.all(diffs <= 1e-9))

                if monotonic:
                    self.canvas.axes.plot(x_data, N_data, 'r')
                    self.canvas.axes_2.plot(x_data, dR_data, 'b')
                    n_label = '$N_{shots}$'
                else:
                    order = np.argsort(x_data)
                    xs = x_data[order]
                    ns = N_data[order]
                    ds = dR_data[order]
                    n_bins = int(np.clip(len(xs) // 4, 20, 400))
                    edges = np.linspace(xs[0], xs[-1], n_bins + 1)
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    shots, _ = np.histogram(xs, bins=edges, weights=ns)
                    d_sum, _ = np.histogram(xs, bins=edges, weights=ds)
                    d_cnt, _ = np.histogram(xs, bins=edges)
                    mean_dR = np.divide(d_sum, d_cnt, out=np.zeros(n_bins),
                                        where=d_cnt > 0)
                    self.canvas.axes.step(centers, shots, where='mid',
                                          color='r')
                    self.canvas.axes_2.step(centers, mean_dR, where='mid',
                                            color='b')
                    n_label = '$\\Sigma N_{shots}$'

                self.canvas.axes.set_xlabel('x')
                self.canvas.axes.set_ylabel(n_label, color='r')
                self.canvas.axes_2.set_ylabel('$dR$', color='b')

                # Trigger the canvas to update and redraw.
                self.canvas.draw()
            except:
                self.logWarningText("Plotting failed: " +
                                    str(sys.exc_info()[1]))

    def interfaceBlock(self, flag):
        '''Block the interface while the shooting proccess running'''
        blk = not flag
        self.ConnectionBox.setEnabled(blk)
        self.StagesConrtolBox.setEnabled(blk)
        self.ParametersBox.setEnabled(blk)
        self.annealBox.setEnabled(blk)
        if hasattr(self, 'focus'):
            self.focus.block(flag)

    def startBlock(self, flag):
        self.interfaceBlock(flag)
        blk = not flag
        self.ParametersBox.setEnabled(True)
        self.fileButton.setEnabled(blk)
        self.powerSpinBox.setEnabled(blk)
        self.openSpinBox.setEnabled(blk)
        self.periodSpinBox.setEnabled(blk)
        self.saveButton.setEnabled(blk)
        # Start/Stop and Pause/Resume controls
        paused = (not flag) and (self._process_state is not None)
        self.startButton.setEnabled(True)
        self.startButton.setText("Start" if (not flag and not paused) else "Stop")
        self.pauseButton.setEnabled(flag or paused)
        self.pauseButton.setText("Resume" if paused else "Pause")

    def setupButtons(self):
        '''Connect all buttons to their functions'''
        self.manualConnectionBox.stateChanged.connect(
            self.manualConnectionClicked)
        self.AutoDetectButton.clicked.connect(self.autoDetectClicked)
        self.manualConnectButton.clicked.connect(self.manualConnectClicked)
        self.StagesToZerosButton.clicked.connect(
            lambda: self.runThread(self.stagesToZerosClicked))
        self.StagesToHomeButton.clicked.connect(
            lambda: self.runThread(self.stagesToHomeClicked))
        self.MoveStagesButton.clicked.connect(
            lambda: self.runThread(self.moveStagesClicked))
        self.MoveToStagesButton.clicked.connect(
            lambda: self.runThread(self.moveStagesToClicked))
        self.startButton.clicked.connect(self.startClicked)
        self.pauseButton.clicked.connect(self.pauseClicked)
        self.pauseButton.setEnabled(False)  # nothing to pause until the process runs
        self.fileButton.clicked.connect(self.fileClicked)
        self.startAnnealButton.clicked.connect(
            lambda: self.runThread(self.startAnneal))
        self.toggleShutterButton.clicked.connect(self.toggleShutter)
        self.laserButton.clicked.connect(self.laserClicked)
        self.laserStateChanged.connect(self.onLaserState)
        self.saveButton.clicked.connect(self.saveConfig)
        self.tableWidget.cellChanged.connect(self.cellChangeHandler)
        self.tabWidget.currentChanged.connect(self.update_plot)
        self.generateArrayButton.clicked.connect(self.generateArray)
        self.inputERVButton.clicked.connect(self.corLoadERV)
        self.inputIMSButton.clicked.connect(self.corLoadIMS)
        self.zeroLevelBox.valueChanged.connect(self.corrRecalc)
        self.zeroLevelSlider.valueChanged.connect(lambda: self.zeroLevelBox.setValue(float(self.zeroLevelBox.minimum(
        ) + self.zeroLevelSlider.value()*(self.zeroLevelBox.maximum()-self.zeroLevelBox.minimum())/100)))
        self.x0Slider.valueChanged.connect(
            lambda: self.x0Box.setValue(self.x0Slider.value()))
        self.calcCorrectionButton.clicked.connect(self.correct)
        self.x0Box.valueChanged.connect(self.corrRecalc)
        self.radiusButton.toggled.connect(lambda: self.tableWidget.changeMode(
            self.shotsButton.isChecked()))  # TODO: rename button to appropriate label
        self.modFileButton.clicked.connect(self.setConversionFile)
        self.conversionButton.clicked.connect(self.startConversion)

    def manualConnectionClicked(self):
        '''Change the "Conection" box when the "Manual connection" (un)checked'''
        if self.manualConnectionBox.isChecked() == True:
            self.laserPortLineEdit.setVisible(True)
            self.shutterPortLineEdit.setVisible(True)
            self.manualConnectButton.setVisible(True)
            self.AutoDetectButton.setEnabled(False)
            self.ConnectionBox.setGeometry(QtCore.QRect(10, 20, 211, 161))
        else:
            self.laserPortLineEdit.setVisible(False)
            self.shutterPortLineEdit.setVisible(False)
            self.manualConnectButton.setVisible(False)
            self.AutoDetectButton.setEnabled(True)
            self.ConnectionBox.setGeometry(QtCore.QRect(10, 20, 211, 121))

    def fileClicked(self):
        '''Load all parameters from the file'''
        try:

            filepath = QFileDialog.getOpenFileName(self, "Open File", self.filedir,
                                                   "Impulse Maker savefile (*.ims)")[0]

            self.filedir = str(Path(filepath).parent)
            if filepath == "":
                self.logText("File load aborted")
                return
            f = open(filepath, 'r')
            filename = filepath.split('/')[-1]

            num_lines = int(f.readline())
            self.tableWidget.setRowCount(num_lines)

            params = f.readline().split()
            self.powerSpinBox.setValue(float(params[0]))
            self.openSpinBox.setValue(int(params[1]))
            self.periodSpinBox.setValue(int(params[2]))

            params = f.readline()
            params = params.rstrip('\n')
            self.comboBox_proccesing_type.setCurrentText(str(params))

            params = f.readline().split()
            self.annealPowerBox.setValue(float(params[0]))
            self.annealSpeedBox.setValue(float(params[1]))
            # start, stop, number of repeats: absent in files saved before V. 2.7
            anneal_full = len(params) >= 5
            if anneal_full:
                self.annealStartPos.setValue(float(params[2]))
                self.annealStopPos.setValue(float(params[3]))
                self.Anneal_number.setValue(int(params[4]))

            for i in range(0, num_lines):
                line = f.readline()
                columns = line.split()
                x_item = QTableWidgetItem(columns[0])
                n_item = QTableWidgetItem(columns[1])
                self.tableWidget.setItem(i, 0, x_item)
                self.tableWidget.setItem(i, 1, n_item)

                r_item = QTableWidgetItem(None)
                self.tableWidget.setItem(i, 2, r_item)

            params = f.readline().split()
            self.startPosBox.setValue(float(params[0]))
            self.endPosBox.setValue(float(params[1]))
            self.stepFuncBox.setValue(float(params[2]))

            num_lines = int(f.readline())
            code = ""
            for i in range(0, num_lines):
                code = code + f.readline()
            self.codeBowser.setFontPointSize(12)
            self.codeBowser.setPlainText(code)

            self.tableWidget.changeMode(self.shotsButton.isChecked())

            f.close()
            self.fileEdit.setText(filename)
            self.logText("Successfully loaded configuration file " + filename)
            if not anneal_full:
                self.logWarningText("В файле нет координат отжига и числа повторов (старый формат): "
                                    "в полях остались прежние значения")
        except:
            self.logWarningText("File loading failed: "
                                + str(sys.exc_info()[1]))

    def saveConfig(self):
        '''Save all parameters to the file'''
        try:
            filepath = QFileDialog.getSaveFileName(self, "Open File", self.filedir,
                                                   "Impulse Maker savefile (*.ims)")[0]

            self.filedir = str(Path(filepath).parent)

            if filepath == "":
                self.logText("File save aborted")
                return
            f = open(filepath, 'w')
            filename = filepath.split('/')[-1]

            num_lines = self.tableWidget.rowCount()
            f.write(str(num_lines) + '\n')

            f.write(str(self.powerSpinBox.value()) + " ")
            f.write(str(self.openSpinBox.value()) + " ")
            f.write(str(self.periodSpinBox.value()) + "\n")

            f.write(str(self.comboBox_proccesing_type.currentText()) + "\n")

            f.write(str(self.annealPowerBox.value()) + " ")
            f.write(str(self.annealSpeedBox.value()) + " ")
            f.write(str(self.annealStartPos.value()) + " ")
            f.write(str(self.annealStopPos.value()) + " ")
            f.write(str(self.Anneal_number.value()))

            for i in range(0, num_lines):
                x_item = self.tableWidget.item(i, 0)
                n_item = self.tableWidget.item(i, 1)
                f.write("\n" + x_item.text() + '\t' + n_item.text())
            f.write("\n")

            f.write(str(self.startPosBox.value()) + " ")
            f.write(str(self.endPosBox.value()) + " ")
            f.write(str(self.stepFuncBox.value()) + "\n")

            lines_code = self.codeBowser.toPlainText().split('\n')
            num_lines_code = len(lines_code)
            f.write(str(num_lines_code) + "\n")
            f.write(self.codeBowser.toPlainText())

            f.close()
            self.fileEdit.setText(filename)
            self.logText(
                "Successfully saved the configuration file " + filename)
        except AttributeError:
            self.logWarningText("File saving failed: incorrect number of rows."
                                + " Make sure that all rows filled")
            f.close()
        except:
            self.logWarningText("File saving failed: "
                                + str(sys.exc_info()[1]))
            f.close()

    def startAnneal(self):
        try:
            self.logText("Anneal started")
            self.interfaceBlock(True)
            self.startButton.setEnabled(True)
            start_pos = self.annealStartPos.value()
            end_pos = self.annealStopPos.value()
            Anneal_number = self.Anneal_number.value()

            self.Laser.setMode('MANCLOSED')
            self.Laser.setPower(self.annealPowerBox.value())
            self.Shutter.setMode(1)
            if self.Shutter.getToggle() == "1":
                self.Shutter.setToggle()

            self.logText("Moving to the start position")
            self.Motor.set_velocity_parameters(0, 10, self.motorDefaultSpeed)
            self.Motor.move_to(start_pos, True)
            self.Motor.set_velocity_parameters(
                0, 10, self.annealSpeedBox.value())

            self.laserOn()
            self.logText("Heating laser...")
            time.sleep(10)
            self.logText("Starting to burn")

            # будем отжигать Anneal_number раз
            for i in range(0, Anneal_number):
                self.Shutter.setToggle()  # видимо, открываем шаттер
                self.Motor.move_to(end_pos, True)  # видимо, двигаем в конец
                self.Shutter.setToggle()  # видимо, закрываем шаттер
                # видимо, устанавливаем высокую скорость, чтобы вернуться быстро назад
                self.Motor.set_velocity_parameters(
                    0, 10, self.motorDefaultSpeed)
                self.Motor.move_to(start_pos, True)
                self.Motor.set_velocity_parameters(
                    0, 10, self.annealSpeedBox.value())

            self.laserOff()
            self.logText("Anneal finished")
            self.interfaceBlock(False)
        except:
            try:
                self.laserOff()
            except:
                pass
            self.logWarningText("Process failed: " + str(sys.exc_info()[1]))
            self.interfaceBlock(False)

    def start(self):

        def _create_working_table():
            raw_table = []
            for i in range(0, self.tableWidget.rowCount()):
                x_item = self.tableWidget.item(i, 0)
                n_item = self.tableWidget.item(i, 1)
                x = (float(x_item.text()))
                n = (int(n_item.text()))
                raw_table.append([x, n, False])
            if self.comboBox_proccesing_type.currentText() == 'Point by point':
                return raw_table
            elif self.comboBox_proccesing_type.currentText() == 'Slice by slice':
                table = []
                forward_direction = True
                while len(raw_table) > 0:
                    temp_table = []
                    i = 0
                    length = len(raw_table)
                    while i < length:
                        t = raw_table[i]
                        if t[1] > 1:
                            raw_table[i][1] -= 1
                            temp_table.append([t[0], 1, False])
                        elif t[1] == 1:
                            raw_table.pop(i)
                            temp_table.append([t[0], 1, False])
                            length -= 1
                            i -= 1
                        elif t[1] == 0:
                            raw_table.pop(i)
                            length -= 1
                            i -= 1
                        i += 1
                    if forward_direction:
                        temp_table.sort(key=lambda x: x[0])
                        forward_direction = not forward_direction
                    else:
                        temp_table.sort(key=lambda x: -x[0])
                        forward_direction = not forward_direction
                    temp_table[-1][2] = True
                    table = table+temp_table
                return table

        try:

            table = _create_working_table()
            print(table)
            self.startBlock(True)

            power = self.powerSpinBox.value()
            Topen = self.openSpinBox.value()
            Tperiod = self.periodSpinBox.value()
            self.isNotStarted.clear()

            # predicted processing time of every step: laser shots plus the pause
            # taken at the points where the processing direction changes
            step_durations = []
            for t in table:
                dt = t[1] * Tperiod / 1000 if t[1] > 0 else 0
                if t[2]:
                    dt += 1.5
                step_durations.append(dt)
            total_steps = len(table)

            # Resume a previously stopped modification if neither the points
            # table nor the process parameters have been changed since then.
            params_sig = (self.comboBox_proccesing_type.currentText(),
                          power, Topen, Tperiod)
            resume = self._process_state
            if (resume is not None and resume.get('params') == params_sig
                    and resume.get('table') == table
                    and 0 <= resume.get('step', 0) < total_steps):
                start_step = resume['step']
                start_shots = resume['shots_done']
            else:
                start_step, start_shots = 0, 0
            if start_step > 0 or start_shots > 0:
                self.logText("Resuming modification from step %d of %d, %d shot(s) already done at this point"
                             % (start_step + 1, total_steps, start_shots))
            self._process_state = {'params': params_sig, 'table': table,
                                   'step': start_step, 'shots_done': start_shots}

            self.Laser.setMode('MANCLOSED')
            self.Laser.setPower(power)

            self.Shutter.setMode(1)
            if self.Shutter.getToggle() == "1":
                self.Shutter.setToggle()
            self.laserOn()
            self.logText("Heating laser")

            self.isNotStarted.wait(self.timeToHeat)
            if self.isNotStarted.isSet():
                self._abortProcess("interrupted during heating")
                return
            self.logText("Laser heated. Starting process")
            initial_remaining = sum(step_durations[start_step:])
            if start_step < total_steps:
                initial_remaining -= start_shots * Tperiod / 1000
            self.logText("Estimated remaining time: " + _format_duration(initial_remaining))

            focus_checked = set()
            overhead_accum = 0.0
            steps_done_run = 0
            for ind, t in enumerate(table):

                if ind < start_step:
                    continue

                if self.isNotStarted.isSet():
                    self._abortProcess()
                    return

                shots_done = start_shots if ind == start_step else 0
                shots_left = max(0, t[1] - shots_done)

                remaining_planned = shots_left * Tperiod / 1000
                if t[2]:
                    remaining_planned += 1.5
                remaining_planned += sum(step_durations[ind + 1:])
                overhead_per_step = overhead_accum / steps_done_run if steps_done_run else 0
                eta = remaining_planned + overhead_per_step * (total_steps - ind)

                self.logText("Step "+str(ind)+" of " + str(total_steps)+". Processing coordinate "
                             + str(t[0]) + " with " + str(shots_left) + " shot(s) left. Estimated time remaining: "
                             + _format_duration(eta))
                step_start = time.time()
                self.Motor.move_to(t[0], True)
                if t[1] > shots_done and round(t[0], 4) not in focus_checked:
                    # optional focus check (tab "Фокус"), once per coordinate
                    focus_checked.add(round(t[0], 4))
                    if not self.focus.check_point(t[0]):
                        self.laserOff()
                        self.logWarningText("Interrupted by the focus check. "
                                            "Progress kept, press Resume after fixing the focus")
                        self.isNotStarted.set()
                        self._pauseRequested = False
                        self.startBlock(False)
                        return
                if t[1] > shots_done:
                    self.Shutter.setMode(4)
                    self.Shutter.setRepeat(1)
                    self.Shutter.setOpenTime(Topen)
                    self.Shutter.setCloseTime(Tperiod - Topen)
                    shots_t0 = time.time()
                    for shot in range(shots_done, t[1]):
                        if self.isNotStarted.isSet():
                            self._abortProcess()
                            return
                        self.Shutter.setToggle()
                        # keep the requested period regardless of the serial
                        # command latency, so the shot rate stays accurate
                        delay = (shots_t0 + (shot - shots_done + 1) * Tperiod / 1000) - time.time()
                        if delay > 0:
                            time.sleep(delay)
                        # remember the progress so the next Start continues here
                        self._process_state['step'] = ind
                        self._process_state['shots_done'] = shot + 1
                if t[2]:  # in points where direction of processing changes
                    time.sleep(1.5)

                # this point is fully processed; advance the resume marker
                self._process_state['step'] = ind + 1
                self._process_state['shots_done'] = 0
                planned_this_step = shots_left * Tperiod / 1000
                if t[2]:
                    planned_this_step += 1.5
                overhead_accum += (time.time() - step_start) - planned_this_step
                steps_done_run += 1

            self.laserOff()
            self.logText("Completed")
            self._process_state = None
            self._pauseRequested = False
            self.isNotStarted.set()
            self.startBlock(False)
        except AttributeError:
            self.logWarningText("Looks like there are empty values" +
                                "in coordinates list. Process stopped.")
            self.laserOff()
            self._pauseRequested = False
            self.isNotStarted.set()
            self.startBlock(False)
        except:
            self.logWarningText("Process failed: " + str(sys.exc_info()[1]))
            self._pauseRequested = False
            self.isNotStarted.set()
            self.startBlock(False)
            try:
                self.laserOff()
            except:
                pass
        #

    def startClicked(self):
        '''"Start/Stop": start a fresh modification, or stop/discard the current one.'''
        try:
            if not self.isNotStarted.isSet():
                # running -> Stop: discard the progress
                self._pauseRequested = False
                self.isNotStarted.set()
                self.startButton.setEnabled(False)
                self.pauseButton.setEnabled(False)
                return

            if self._process_state is not None:
                # paused -> Stop: discard the kept progress
                self._process_state = None
                self._pauseRequested = False
                self.startBlock(False)
                return

            # idle -> Start a fresh process
            self._pauseRequested = False
            self.startButton.setEnabled(False)
            self.pauseButton.setEnabled(False)
            worker = Worker(self.start)
            self.threadpool.start(worker)
        except:
            self.logWarningText(str(sys.exc_info()[1]))

    def pauseClicked(self):
        '''"Pause/Resume": pause keeping the progress, or resume a paused process.'''
        try:
            if not self.isNotStarted.isSet():
                # running -> Pause: keep the progress, stop after the current shot
                self._pauseRequested = True
                self.isNotStarted.set()
                self.startButton.setEnabled(False)
                self.pauseButton.setEnabled(False)
                return

            if self._process_state is not None:
                # paused -> Resume
                self._pauseRequested = False
                self.startButton.setEnabled(False)
                self.pauseButton.setEnabled(False)
                worker = Worker(self.start)
                self.threadpool.start(worker)
        except:
            self.logWarningText(str(sys.exc_info()[1]))

    def _abortProcess(self, reason=""):
        '''Stop the process on an interrupt, keeping the progress only on Pause.'''
        self.laserOff()
        suffix = (": " + reason) if reason else ""
        if self._pauseRequested:
            self.logWarningText("Paused" + suffix + ". Press Resume to continue")
        else:
            self.logWarningText("Stopped" + suffix + ". Progress discarded")
            self._process_state = None
        self._pauseRequested = False
        self.startBlock(False)

    def cellChangeHandler(self, row, collumn):
        try:

            x_item = self.tableWidget.item(row, 0)
            n_item = self.tableWidget.item(row, 1)

            if x_item is None:
                self.tableWidget.setItem(row, 0, QTableWidgetItem(""))
                return
            if n_item is None:
                self.tableWidget.setItem(row, 1, QTableWidgetItem(""))
                return

            x = x_item.text()
            n = n_item.text()

            if x == "" and n == "" and self.tableWidget.rowCount() != 1:
                self.tableWidget.removeRow(row)
        except ValueError:
            self.logWarningText("Process failed: " + str(sys.exc_info()[1]))

    def generateArray(self):
        try:
            start_pos = self.startPosBox.value()
            end_pos = self.endPosBox.value()
            step = self.stepFuncBox.value()
            num = int((end_pos - start_pos)/step + 1)
            xs = np.linspace(start_pos, end_pos, num)

            lines = self.codeBowser.toPlainText().split('\n')
            with open("temp.py", "w") as f:
                f.write("def func(x):\n")
                for line in lines:
                    f.write("\t" + line + "\n")
                f.write("\treturn round(f,3)")
                f.close()

            if "temp" in sys.modules:
                importlib.reload(self.module)
            else:
                self.module = importlib.import_module("temp")

            self.tableWidget.setRowCount(num)
            if self.radiusButton.isChecked():
                for i in range(0, num):
                    x_item = QTableWidgetItem(str(xs[i]))
                    r_item = QTableWidgetItem(str(self.module.func(xs[i])))
                    self.tableWidget.setItem(i, 0, x_item)
                    self.tableWidget.setItem(i, 2, r_item)
            else:
                for i in range(0, num):
                    x_item = QTableWidgetItem(str(xs[i]))
                    n_item = QTableWidgetItem(
                        str(int(self.module.func(xs[i]))))
                    self.tableWidget.setItem(i, 0, x_item)
                    self.tableWidget.setItem(i, 1, n_item)
            os.remove("temp.py")

            self.logText("Array generated")
        except:
            self.logWarningText(str(sys.exc_info()[1]))

    def loadShotsFromIms(self, filename):
        f = open(filename, 'r')

        numLines = int(f.readline())
        shotsArray = np.zeros((numLines, 2))
        f.readline()    # burning parameters
        # processing type, then the anneal line; old files have no processing type
        if f.readline().strip() in ('Point by point', 'Slice by slice'):
            f.readline()
        for i in range(0, numLines):
            line = f.readline().split()
            shotsArray[i, 0] = float(line[0])
            shotsArray[i, 1] = int(line[1])

        f.close()

        return shotsArray

    def corrRecalc(self):
        try:
            ERVarray = np.loadtxt(self.inputERVEdit.text())[
                :, :2]  # scan array

            self.ERVcanvas.axes.cla()  # Clear the canvas.
            self.ERVcanvas.axes.plot(ERVarray[:, 0], ERVarray[:, 1], 'b')
            self.ERVcanvas.axes.axhline(
                self.zeroLevelBox.value(), color='green', ls='--', lw=1)
            self.ERVcanvas.axes.axvline(
                self.x0Box.value(), color='red', ls='--', lw=1)
            self.ERVcanvas.draw()

            if self.inputIMSEdit.text() != "":
                IMSarray = self.loadShotsFromIms(
                    self.inputIMSEdit.text())  # shots array
                # only modified points
                ERVmod = ERVarray[ERVarray[:, 1] > self.zeroLevelBox.value()]
                x_n = (ERVmod[:, 0] * self.stepsInMm) + \
                    (IMSarray[0, 0] - self.x0Box.value() * self.stepsInMm)

                y = np.empty(len(IMSarray))

                for i in range(len(IMSarray)):
                    cor = np.argmin(abs(IMSarray[i, 0] - x_n))
                    # ERV coordinates. corresponding to x points
                    y[i] = ERVmod[cor, 1]

                # ERV Y points in IMS coordinates
                y_n = (y - self.zeroLevelBox.value()) / \
                    np.mean((y-self.zeroLevelBox.value())/IMSarray[:, 1])

                y_new = IMSarray[:, 1] + max(y_n - IMSarray[:, 1])

                y_corr = np.round(y_new-y_n)

                self.corCanvas.axes.cla()  # Clear the canvas.
                self.corCanvas.axes.plot(IMSarray[:, 0], IMSarray[:, 1], 'b')
                self.corCanvas.axes.plot(IMSarray[:, 0], y_n, 'g')
                self.corCanvas.axes.plot(IMSarray[:, 0], y_new, '--g')
                self.corCanvas.draw()

                return (IMSarray[:, 0], y_corr)

        except:
            self.logWarningText(str(sys.exc_info()[1]))

    def IMSredraw(self):
        shotsArray = self.loadShotsFromIms(self.inputIMSEdit.text())

        self.corCanvas.axes.cla()  # Clear the canvas.
        self.corCanvas.axes.plot(shotsArray[:, 0], shotsArray[:, 1], 'b')
        self.corCanvas.draw()

        if self.inputERVEdit.text() != "":
            self.corrRecalc()

    def corLoadERV(self):
        try:
            filepath = QFileDialog.getOpenFileName(self, "Open File", self.ERVdir,
                                                   "ERV data file (*.txt)")[0]

            self.ERVdir = str(Path(filepath).parent)
            if filepath == "":
                self.logText("File load aborted")
                return
            self.inputERVEdit.setText(filepath)

            ERVarray = np.loadtxt(self.inputERVEdit.text())[:, :2]

            self.x0Slider.setMinimum(int(ERVarray[0, 0]))
            self.x0Box.setMinimum(int(ERVarray[0, 0]))
            self.x0Slider.setMaximum(int(ERVarray[-1, 0]))
            self.x0Box.setMaximum(int(ERVarray[-1, 0]))

            self.x0Slider.setValue(int(ERVarray[0, 0] + 60/2.5))

            self.zeroLevelBox.setMinimum(np.nanmin(ERVarray[:, 1]))
            self.zeroLevelBox.setMaximum(np.nanmax(ERVarray[:, 1]))

            self.zeroLevelBox.setValue(
                (np.nanmax(ERVarray[:, 1])+np.nanmin(ERVarray[:, 1]))/2)

            self.corrRecalc()
        except:
            self.logWarningText(str(sys.exc_info()[1]))

    def corLoadIMS(self):
        try:
            filepath = QFileDialog.getOpenFileName(self, "Open File", self.IMSdir,
                                                   "IMS data file (*.ims)")[0]

            self.IMSdir = str(Path(filepath).parent)
            if filepath == "":
                self.logText("File load aborted")
                return
            self.inputIMSEdit.setText(filepath)

            self.IMSredraw()
        except:
            self.logWarningText(str(sys.exc_info()[1]))

    def correct(self):
        try:
            corArray = self.corrRecalc()
            print(corArray)
            num_lines = len(corArray[0])
            self.tableWidget.setRowCount(num_lines)
            for i in range(0, num_lines):
                x_item = QTableWidgetItem(str(corArray[0][i]))
                n_item = QTableWidgetItem(str(int(corArray[1][i])))
                self.tableWidget.setItem(i, 0, x_item)
                self.tableWidget.setItem(i, 1, n_item)
            self.logText(
                "Array generated successfully. See 'Main features' and 'N(x)' tabs for details")
        except:
            self.logWarningText(str(sys.exc_info()[1]))

    def toggleShutter(self):
        try:
            self.Shutter.setMode(1)
            self.Shutter.setToggle()
        except:
            self.logWarningText(str(sys.exc_info()[1]))
        self.shutterState.refresh()

    def shutUp(self, N, Topen, Tclose):
        self.Shutter.setMode(4)
        self.Shutter.setRepeat(N)
        self.Shutter.setOpenTime(Topen)
        self.Shutter.setCloseTime(Tclose)
        self.Shutter.setToggle()
        time.sleep(N * (Topen + Tclose)/1000)

    def setConversionFile(self):
        try:
            filepath = QFileDialog.getOpenFileName(self, "Open File",
                                                   self.conversionFilePath, "Multiple JEN file (*.mjen)")[0]
            self.modFileEdit.setText(filepath.split('/')[-1])
            self.conversionFilePath = filepath

        except:
            self.logWarningText(
                "MJEN File path not set: " + str(sys.exc_info()[1]))
        try:
            with open(self.conversionFilePath, 'r') as file:
                conversionFile = json.load(file)
            d = conversionFile["dR_avg(N)"]
            dRtable = np.array([[i['N_shots'], i['dR_avg']] for i in d])
            plt.figure()
            plt.title('Calibration curve, P={} %, T={} ms'.format(
                conversionFile['laser_power'], conversionFile['open_time']))
            plt.plot(dRtable[:, 0], dRtable[:, 1], 'o')
            plt.xlabel('$N_{shots}$')
            plt.ylabel(r'$\Delta R_{eff}$, nm')
            self.logText("Calibration successfully set")
            self.N_to_dR = interp1d(
                dRtable[:, 0], dRtable[:, 1], fill_value='extrapolate')
            self.dR_to_N = interp1d(
                dRtable[:, 1], dRtable[:, 0], fill_value='extrapolate')
            n_array = np.linspace(0, max(dRtable[:, 0]), 100)
            plt.plot(n_array, self.N_to_dR(n_array))
        except:
            self.logWarningText(
                f'Wrong calibration file : {str(sys.exc_info()[1])}')

    def startConversion(self):
        try:
            if self.radiusButton.isChecked():  # dReff -> N Conversion
                for i in range(self.tableWidget.rowCount()):
                    dR = float(self.tableWidget.item(i, 2).text())
                    self.tableWidget.setItem(
                        i, 1, QTableWidgetItem(str(int(self.dR_to_N(dR)))))
            else:  # N -> dReff conversion
                for i in range(self.tableWidget.rowCount()):
                    N = float(self.tableWidget.item(i, 1).text())
                    self.tableWidget.setItem(i, 2, QTableWidgetItem(
                        str(np.round(self.N_to_dR(N), 3))))

            self.tableWidget.changeMode(self.shotsButton.isChecked())
            self.logText("Conversion succeed")
        except:
            self.logWarningText(f'Conversion failed: {str(sys.exc_info()[1])}')

        # try:
        #     with open(self.conversionFilePath, 'r') as file:
        #         conversionFile = json.load(file)

        # # TODO: laser/file parameters check with a popup warning if needed
        #     d = conversionFile["dR_avg(N)"]
        #     if self.radiusButton.isChecked(): # dReff -> N Conversion
        #         dRtable = np.array([i['dR_avg'] for i in d])
        #         for i in range(self.tableWidget.rowCount()):
        #             dR = float(self.tableWidget.item(i, 2).text())
        #             # find closest to each dr
        #             closestInd = np.argmin(np.abs(dRtable-dR))
        #             #fill the value into the table
        #             nItem = QTableWidgetItem(str(d[closestInd]['N_shots']))
        #             self.tableWidget.setItem(i, 1, nItem)
        #     else: # N -> dReff conversion
        #         Ntable = np.array([i['N_shots'] for i in d])
        #         for i in range(self.tableWidget.rowCount()):
        #             N = float(self.tableWidget.item(i, 1).text())
        #             # find closest to each dr
        #             closestInd = np.argmin(np.abs(Ntable-N))
        #             #fill the value into the table
        #             dRitem = QTableWidgetItem(str(d[closestInd]['dR_avg']))
        #             self.tableWidget.setItem(i, 2, dRitem)

        #     self.tableWidget.changeMode(self.shotsButton.isChecked())
        #     self.logText("Conversion succeed")
        # except:
        #     self.logWarningText(f'Conversion failed: {str(sys.exc_info()[1])}')

    def laserOn(self):
        '''Switch the laser on (any thread) and report the state to the GUI.'''
        self.Laser.setOn()
        self.laserIsOn = True
        self.laserCommands += 1
        self.laserStateChanged.emit(True, '', False)

    def laserOff(self):
        '''Switch the laser off (any thread) and report the state to the GUI.'''
        self.Laser.setOff()
        self.laserIsOn = False
        self.laserCommands += 1
        self.laserStateChanged.emit(False, '', False)

    def setupMotor(self):
        super().setupMotor()
        if hasattr(self, 'Motor'):
            self.Motor = SharedMotor(self.Motor)

    def laserClicked(self):
        '''Laser button: power from the "Laser power" field of the anneal box.
        Switches on only if the laser is known to be off.'''
        on = self.laserState is False
        if not hasattr(self, 'Laser') or not self.Laser.is_open:
            self.logWarningText('Лазер не подключён')
            return
        self.laserButton.setEnabled(False)
        power = self.annealPowerBox.value()

        def job():
            try:
                if on:
                    self.Laser.setMode('MANCLOSED')
                    self.Laser.setPower(power)
                    self.laserOn()
                    self.laserStateChanged.emit(True, 'Laser on, power %.1f %%' % power, False)
                else:
                    self.laserOff()
                    self.laserStateChanged.emit(False, 'Laser off', False)
            except Exception:
                msg = str(sys.exc_info()[1])
                if on:
                    self.laserStateChanged.emit(self.laserIsOn, 'Laser was not switched on: ' + msg, True)
                else:
                    self.laserStateChanged.emit(self.laserIsOn,
                                                'Laser was not switched off: ' + msg +
                                                '. TURN THE LASER OFF MANUALLY', True)
        self.runThread(job)

    def onLaserState(self, on, message, error):
        if not error:       # after an error the state is shown by the next poll
            self.showLaserState(on)
        self.laserButton.setEnabled(True)
        if message:
            (self.logWarningText if error else self.logText)(message)

    def showLaserState(self, state):
        self.laserState = state
        text, style, tip = LASER_VIEW[state]
        self.laserButton.setText(text)
        self.laserButton.setStyleSheet(style)
        self.laserButton.setToolTip(tip)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, '_baseGeometry'):
            return
        # geometry in IM.ui is drawn for the 800x600 window
        dw = max(0, self.width() - 800)
        dh = max(0, self.height() - 600)
        dh_log = dh // 4
        dh_tab = dh - dh_log
        g = self._baseGeometry
        t = g[self.tabWidget]
        self.tabWidget.setGeometry(t.x(), t.y(), t.width() + dw, t.height() + dh_tab)
        # the log box ends at the bottom of the central widget (in IM.ui it was
        # taller than the space left under the menu and status bars)
        b = g[self.LogBox]
        central_h = self.height() - self.menuBar().height()
        if self.statusBar().isVisible():
            central_h -= self.statusBar().height()
        y = b.y() + dh_tab
        h = max(60, central_h - y - 4)
        self.LogBox.setGeometry(b.x(), y, b.width() + dw, h)
        f = g[self.LogField]
        self.LogField.setGeometry(f.x(), f.y(), b.width() + dw - 2 * f.x(), max(30, h - f.y() - 8))

    def closeEvent(self, event):
        try:
            self.focus.shutdown()
        except Exception:
            pass
        self.laserPower.stop()
        self.shutterState.stop()
        self.stagePosition.stop()
        if self.laserIsOn or self.laserState:
            try:
                self.Laser.setOff()
            except Exception:
                pass
        event.accept()

    def __del__(self):  # TODO: change to close event?
        try:
            self.Laser.close()
            self.Shutter.sc._file.close()
            apt._cleanup()
            print("Cleared")
        except NameError:
            pass
        except:
            print(str(sys.exc_info()[1]))


def main():
    if not QtWidgets.QApplication.instance():
        app = QtWidgets.QApplication(sys.argv)
    else:
        app = QtWidgets.QApplication.instance()

    main = MainApp()
    main.show()
    # sys.exit(app.exec()) # Uncomment for inline graphics mode in Spyder
    return main


if __name__ == '__main__':

    m = main()
    if getattr(sys, 'frozen', False):
        sys.exit(QtWidgets.QApplication.instance().exec_())
