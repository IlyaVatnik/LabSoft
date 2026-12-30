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

* **Menu «Настройки»**: save / load the values of all input fields of the window (laser, shutter,
  anneal, ports, focus tab, …) to `ImpulseMaker_settings.json` (Ctrl+S), or to / from another file.
  The default file is loaded automatically at start. Shot tables and the code stay in .ims files.
* **.ims file** keeps the shot table, the burning parameters, the code and the anneal settings: one line
  *laser power, velocity, start, stop, number of repeats*. In files saved before V. 2.7 the line has only
  the power and the velocity: they load too, with a warning, and the other anneal fields are not changed.
* **Shutter** button shows the state read from the SC10 controller twice a second (also if the shutter
  was switched from its front panel): *Шаттер открыт* (red), *Шаттер закрыт*, *Шаттер: импульсы*
  (shots are running), *Шаттер: нет связи*. A press opens / closes the shutter.
* **Laser** button (below the shutter button in the anneal box) shows the state read from UC-2000 twice
  a second: *Лазер включён* (red), *Лазер выключен*, *Лазер: нет связи*. A press switches the laser on
  (with the power from *Laser power*) or off; without an answer from UC-2000 it only sends "off".
* **Координата** above *Move by*: the current coordinate of the stage; during a move the program waits
  for (anneal, burning, *Stages to zeros*) — where the stage is going: *→ 73.000 мм*.
* **Laser power** line above the tabs shows the power measured by the closed loop sensor of the
  laser (read from UC-2000 twice a second), in % of the rated power and in W, and the setpoint.
  The sensor is before the shutter, so the value does not depend on the shutter state. Orange —
  the measured power does not follow the setpoint. Watts are the power at the fiber (after the
  mirrors), proportional to the reading: 19.5 % = 6.4 W measured with an external power meter
  (2026-12-25); `CALIB_PERCENT`, `CALIB_WATTS` in `im_classes/LaserPowerMonitor.py`.
* **«Фокус» tab** — lens–fiber focus control with the USB microscope (Levenhuk Discovery Artisan 32)
  and the printed reference template on the RSP1/M mount. See
  *ТЗ модуль контроля зазора линза–волокно для ImpulseMaker.md*. In short:
  1. *Подключить* the camera (index −1 replays frames from `saves/microscope/` for testing).
  2. *Свечение*: microscope lighting off, laser on at the test point — maximize G with the
     periscope and the lens; then *Фокус по свечению* remembers the glowing area
     itself as the focus, wherever it is relative to the lens axis (the beam may be tilted or off
     centre). It is bound to the template, so it follows the lens and the camera. After that δ is the
     distance from this area to the fiber, and the area is drawn in the frame: green — the fiber is
     within the tolerance, red — not. Repeat it after moving the periscope. The template is taken from the current frame, or, if it is not
     visible, from the last frame where it was: after moving the lens switch the lighting on first.
  3. *Прогон* drives the stage from *Start* to *Stop* of the anneal fields with the given step and
     shows δ(x), the lens shift to recommend and the angle between the fiber and the motion of the
     stage (it does not depend on how the lens or the beam are tilted). The direction of the motion is
     then remembered relative to the template (`stage_axis`), and the angle is shown live under the
     picture: align the fiber to 0. Repeat the scan if the lens mount or the stage was turned.
     *Сохранить* writes CSV + PNG.
  4. *Проверять фокус при прожиге* (main tab) checks the focus before shots in each point.
  *Распознавание на кадре* off — fast camera preview without image processing (alignment, scan,
  glow and the check during burning still measure). Template geometry is set in `focus_config.json`
  → `params`: `prong_sep_mm` (distance between the prong tips) and `prong_offset_mm` (tips from the
  flat face of the mount); any pointed prongs of any size work, both tips must be in the frame.
  The template is found without a fiber, so the focus can be adjusted on any small heated object:
  first a lit frame with the template, then *Свечение* shows the spot position relative to the
  lens axis and its distance d from the lens. If the template body is out of the frame, set
  `template_side` to `up` or `down` (otherwise it could be confused with the fork holders).
* **Search areas** (*Область шаблона*, *Область свечения*): press the button and draw a rectangle on the
  picture; ✕ removes it. The template is then looked for only inside the light blue rectangle (it must
  hold both prongs, one at each end, with a margin for the lens travel), the glowing spot only inside
  the green one, so reflections elsewhere do not matter and the room light may stay on. Redraw them
  after moving the camera. *Без волокна* skips the search for the fiber (much faster).
  *Настройки камеры…*: one window with the camera exposure and gain (live values of the driver,
  changed at once), *Автоматическая экспозиция*, *Всё автоматически* (exposure, white balance, focus),
  smoothing of the glow reading (`glow_avg_s`) and the driver's own dialog for the rest. The program
  keeps no copies of the camera settings; the glow mode switches auto exposure off (and back on at exit,
  if it was on). The glow plot also shows N, the spot size in pixels above `glow_area_level` (0.3)
  of its peak contrast.
  Settings are kept in `focus_config.json`. Image processing: `im_classes/GapMeasure.py`,
  logic: `im_classes/FocusSession.py`, GUI: `im_classes/FocusController.py`.
  Tests: `python -m pytest tests`.

### TaperMaker
 The program to make tapers.