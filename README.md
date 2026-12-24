# Fiber Lasers Lab soft
It is a collection of all soft in it's actual state used in Fiber Lasers Laboratory of Novosibirsk
State University.

## Installing
1. Download and install [Anaconda](https://www.anaconda.com/) software
2. Download and install [Thorlabs apt software](https://www.thorlabs.com/software_pages/ViewSoftwarePage.cfm?Code=Motion_Control&viewtab=1)
3. Run Anaconda Powershel Prompt (Run->Anaconda) and type following commands
(in *italics*) to install missing modules:
	* *conda install -c anaconda pyserial* - Module for work with serial conections  
	* *pip install thorlabs-apt* - Thorlabs controller module
	* *pip install instrumentkit xdrlib3* - Shutter controller module. 
	On Python 3.13 the stdlib `xdrlib` was removed; the `xdrlib3` backport together with
	`xdrlib.py` in the project root restores it for `instrumentkit`/`vxi11`.
	Before building with PyInstaller run `pip uninstall enum34` — the obsolete `enum34`
	backport that old `instrumentkit` pulls in aborts the build.
	* *pip install opencv-python-headless* - Capture frames from the USB microscope (focus/gap module).
4. Run Spyder and open a program you want to use. Start it.

## Content

### ImpulseMaker
The program to make impulses.

* **Laser ON/OFF** button (next to *Shutter* in the anneal box) switches the CO2 laser on with
  the power from *Laser power*.
* **Laser power** line above the tabs shows the power measured by the closed loop sensor of the
  laser (read from UC-2000 twice a second), in % of the rated power and in W, and the setpoint.
  The sensor is before the shutter, so the value does not depend on the shutter state. Orange —
  the measured power does not follow the setpoint. Rated power (25 W for 48-2) is `RATED_POWER_W`
  in `im_classes/LaserPowerMonitor.py`.
* **«Фокус» tab** — lens–fiber focus control with the USB microscope (Levenhuk Discovery Artisan 32)
  and the printed reference template on the RSP1/M mount. See
  *ТЗ модуль контроля зазора линза–волокно для ImpulseMaker.md*. In short:
  1. *Подключить* the camera (index −1 replays frames from `saves/microscope/` for testing).
  2. *Свечение*: microscope lighting off, laser on at the test point — maximize G with the
     periscope and the lens; then lighting on and *Фокус по свечению* fixes d0.
  3. *Прогон* drives the stage from *Start* to *Stop* of the anneal fields with the given step and
     shows δ(x), the lens shift to recommend and the fiber tilt. *Сохранить* writes CSV + PNG.
  4. *Проверять фокус при прожиге* (main tab) checks the focus before shots in each point.
  *Распознавание на кадре* off — fast camera preview without image processing (alignment, scan,
  glow and the check during burning still measure). Template geometry is set in `focus_config.json`
  → `params`: `prong_sep_mm` (distance between the prong tips) and `prong_offset_mm` (tips from the
  flat face of the mount); any pointed prongs of any size work, both tips must be in the frame.
  *Экспозиция* / *Авто* (camera box) — exposure of the lit frame, manual (driver units; DirectShow:
  log2 of seconds, −6 ≈ 16 ms) or driver auto; turning auto off keeps the value auto has chosen. The
  glow mode always uses a fixed exposure: `exposure_glow` in `focus_config.json`, or the current one.
  *Усиление* — sensor gain ("ISO") of the lit frame (`gain_lit`); the glow mode uses `gain_glow`, or the
  current gain, and restores the lit one on exit. *Настройки драйвера…* opens the camera driver's own
  dialog (auto gain and other settings); values changed there are taken over by the program.
  Settings are kept in `focus_config.json`. Image processing: `im_classes/GapMeasure.py`,
  logic: `im_classes/FocusSession.py`, GUI: `im_classes/FocusController.py`.
  Tests: `python -m pytest tests`.

### TaperMaker
 The program to make tapers.