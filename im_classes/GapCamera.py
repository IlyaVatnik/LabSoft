'''Frame source for the lens-fiber gap module (ImpulseMaker "Фокус" tab).

Captures frames from the USB microscope (Levenhuk Discovery Artisan 32, UVC)
through OpenCV ``cv2.VideoCapture``. No Qt dependency: frames are returned as
numpy arrays so the module can be tested without a GUI.

Two frame sources share the same interface:

* live device      -- ``GapCamera(index=0)``;
* a folder of files -- ``GapCamera.from_files('saves/microscope')`` for
  debugging without hardware.

Usage
-----
>>> cam = GapCamera(index=0)
>>> cam.open()
>>> frame = cam.grab(5)        # float32 grayscale averaged over 5 frames
>>> raw = cam.read_raw()       # uint8 BGR frame for preview / saturation check
>>> cam.close()

The "Фокус по свечению" mode needs a fixed manual exposure (auto-exposure
would eat the brightness rise), so ``set_auto_exposure``/``set_exposure`` can be
called at any time, not only during ``open()``. Saturation (pixels at 255)
must be checked on raw frames, therefore ``read_raw`` returns uint8 and
``grab`` records the maximum raw value it saw in ``last_max``.
'''

import glob
import os

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover - depends on environment
    raise ImportError(
        'GapCamera requires OpenCV. Install it with:\n'
        '    pip install opencv-python-headless'
    ) from exc


class GapCameraError(RuntimeError):
    '''Raised when the frame source cannot be opened or a frame cannot be read.'''


class GapCamera:
    '''Frame source with a single ``grab``/``read_raw`` interface.

    Parameters
    ----------
    index : int or None
        Device index for a live camera. ``None`` selects file mode (set up by
        ``from_files``).
    width, height : int
        Requested capture resolution; the actual one is read back into
        ``width``/``height`` after ``open``.
    exposure : float or None
        Manual exposure value (driver specific). ``None`` keeps the driver
        default. Applied on ``open`` when not ``None``.
    '''

    def __init__(self, index=0, width=1280, height=1024, exposure=None):
        self.index = index
        self.requested_width = width
        self.requested_height = height
        self.exposure = exposure

        self.folder = None
        self.pattern = '*.png'

        self._cap = None
        self._files = None
        self._file_pos = 0

        self.width = None
        self.height = None
        self.resolution_mismatch = False
        self.last_max = None

    # -- construction ------------------------------------------------------

    @classmethod
    def from_files(cls, folder='saves/microscope', pattern='*.png', exposure=None):
        '''Debug source that cycles through image files in *folder*.'''
        cam = cls(index=None, exposure=exposure)
        cam.folder = folder
        cam.pattern = pattern
        return cam

    # -- lifecycle ---------------------------------------------------------

    def open(self):
        '''Open the frame source and read back the actual resolution.'''
        if self.is_open():
            return self

        if self.index is None:
            self._open_files()
        else:
            self._open_device()
        return self

    def _open_device(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.index)
            if not cap.isOpened():
                cap.release()
                raise GapCameraError(
                    'Cannot open camera index ' + str(self.index))

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
        self._cap = cap

        # exposure, gain and auto modes are left as the driver has them (set
        # in its own dialog); only an explicitly given exposure is applied
        if self.exposure is not None:
            self.set_auto_exposure(False)
            self.set_exposure(self.exposure)

        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.resolution_mismatch = (
            self.width, self.height) != (self.requested_width, self.requested_height)

        for _ in range(3):
            cap.read()

    def _open_files(self):
        if not self.folder:
            raise GapCameraError('File mode needs a folder')
        self._files = sorted(glob.glob(os.path.join(self.folder, self.pattern)))
        if not self._files:
            raise GapCameraError(
                'No images found in ' + self.folder + ' matching ' + self.pattern)
        self._file_pos = 0

        first = cv2.imread(self._files[0], cv2.IMREAD_COLOR)
        if first is None:
            raise GapCameraError('Cannot read image ' + self._files[0])
        self.height, self.width = first.shape[:2]

    def close(self):
        '''Release the device / reset file mode.'''
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        self._files = None
        self._file_pos = 0
        self.width = None
        self.height = None

    def is_open(self):
        return self._cap is not None or self._files is not None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    # -- device settings ---------------------------------------------------

    def set_auto_exposure(self, enabled=False, others=True):
        '''Best-effort switch of driver auto-exposure (0.75/0.25: V4L2 style;
        DirectShow takes round(value) == 1 as auto). others=True also switches
        off auto gain, white balance and focus when disabling.'''
        if self._cap is None:
            return
        try:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if enabled else 0.25)
        except Exception:
            pass
        if not enabled and others:
            for name in ('CAP_PROP_AUTOFOCUS', 'CAP_PROP_AUTO_WB',
                         'CAP_PROP_AUTO_GAIN'):
                prop = getattr(cv2, name, None)
                if prop is not None:
                    try:
                        self._cap.set(prop, 0)
                    except Exception:
                        pass

    def _is_dshow(self):
        try:
            return self._cap.getBackendName() == 'DSHOW'
        except Exception:
            return False

    def set_exposure(self, value):
        '''Set manual exposure (driver specific units). Returns True if the
        driver reports the requested value afterwards.

        OpenCV's DirectShow backend writes CAP_PROP_EXPOSURE with flags = 0,
        i.e. without the "manual" flag, and a driver may take that as a return
        to auto exposure. CAP_PROP_AUTO_EXPOSURE = off rewrites the current
        value WITH the manual flag, so it must be the last write.'''
        if value is not None:
            self.exposure = value
        if self._cap is None or value is None:
            return False
        dshow = self._is_dshow()
        for _ in range(3 if dshow else 1):   # auto may change the value between the two writes
            try:
                self._cap.set(cv2.CAP_PROP_EXPOSURE, float(value))
            except Exception:
                pass
            if dshow:
                self.set_auto_exposure(False, others=False)
            now = self.get_exposure()
            if now is not None and abs(now - float(value)) < 0.5:
                return True
        return False

    def set_all_auto(self, exposure=True):
        '''Switch on the driver's auto modes that OpenCV can reach: exposure,
        white balance, focus. Returns {name: accepted by the driver}. Gain and
        the other picture settings have no auto switch through OpenCV.'''
        out = {}
        if self._cap is None:
            return out
        props = [('white balance', 'CAP_PROP_AUTO_WB', 1), ('focus', 'CAP_PROP_AUTOFOCUS', 1)]
        if exposure:
            props.insert(0, ('exposure', 'CAP_PROP_AUTO_EXPOSURE', 0.75))  # DirectShow: round(.) == 1 -> auto
        for name, attr, val in props:
            prop = getattr(cv2, attr, None)
            if prop is None:
                continue
            try:
                out[name] = bool(self._cap.set(prop, val))
            except Exception:
                out[name] = False
        return out

    def get_auto_exposure(self):
        '''True/False if the backend reports the auto-exposure state, None if
        it does not (OpenCV's DirectShow backend cannot read it).'''
        if self._cap is None:
            return None
        try:
            v = float(self._cap.get(cv2.CAP_PROP_AUTO_EXPOSURE))
        except Exception:
            return None
        if v in (0.75, 3.0):
            return True
        if v in (0.25, 1.0):
            return False
        return None

    def set_gain(self, value):
        '''Set the sensor gain ("ISO"; driver specific units). DirectShow sets it
        as a manual value; auto gain is only in the driver's own dialog.'''
        if self._cap is None or value is None:
            return
        try:
            self._cap.set(cv2.CAP_PROP_GAIN, float(value))
        except Exception:
            pass

    def get_gain(self):
        '''Current gain as reported by the driver, or None (unknown / not supported).'''
        if self._cap is None:
            return None
        try:
            v = self._cap.get(cv2.CAP_PROP_GAIN)
        except Exception:
            return None
        return None if v is None or v < 0 else float(v)

    def show_driver_settings(self):
        '''Open the driver's own settings dialog (DirectShow property page).
        Returns False if the backend has none.'''
        if self._cap is None:
            return False
        try:
            return bool(self._cap.set(cv2.CAP_PROP_SETTINGS, 1))
        except Exception:
            return False

    def get_exposure(self):
        '''Return the current exposure as reported by the driver, or None.'''
        if self._cap is None:
            return None
        try:
            return self._cap.get(cv2.CAP_PROP_EXPOSURE)
        except Exception:
            return None

    # -- frame access ------------------------------------------------------

    def _read_frame(self):
        '''Return one raw uint8 BGR frame from the active source.'''
        if self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                raise GapCameraError('Failed to read frame from camera')
            return frame

        if self._files is not None:
            path = self._files[self._file_pos % len(self._files)]
            self._file_pos += 1
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is None:
                raise GapCameraError('Failed to read image ' + path)
            return frame

        raise GapCameraError('Camera is not open')

    def read_raw(self):
        '''Return a single raw uint8 BGR frame (preview, saturation check).'''
        frame = self._read_frame()
        self.last_max = int(frame.max()) if frame.size else 0
        return frame

    def grab_fresh(self, n_avg=5, skip=2):
        '''``grab`` after a move of the stage: the first frames are dropped, the
        driver may still hold one taken before or during the move.'''
        if self._cap is not None:
            for _ in range(skip):
                self._read_frame()
        return self.grab(n_avg)

    def grab(self, n_avg=5):
        '''Return an HxW float32 grayscale image averaged over *n_avg* frames.

        Updates ``last_max`` with the largest raw pixel value seen, so the
        caller can warn about saturation.
        '''
        n_avg = max(1, int(n_avg))
        acc = None
        count = 0
        peak = 0
        while count < n_avg:
            frame = self._read_frame()
            peak = max(peak, int(frame.max()) if frame.size else 0)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if acc is None:
                acc = np.zeros(gray.shape, dtype=np.float32)
            acc += gray.astype(np.float32)
            count += 1
        acc /= count
        self.last_max = peak
        return acc

    def snapshot(self, path):
        '''Save the current raw frame to *path*.'''
        frame = self._read_frame()
        if not cv2.imwrite(path, frame):
            raise GapCameraError('Failed to write ' + path)
        return path

    @property
    def actual_resolution(self):
        '''Return (width, height) actually provided, or None when closed.'''
        if self.width is None or self.height is None:
            return None
        return self.width, self.height


if __name__ == '__main__':
    import sys

    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if arg and os.path.isdir(arg):
        cam = GapCamera.from_files(arg)
    else:
        cam = GapCamera(index=int(arg) if arg else 0)

    cam.open()
    try:
        print('Resolution:', cam.actual_resolution,
              'mismatch' if cam.resolution_mismatch else 'ok')
        img = cam.grab(5)
        print('grab:', img.shape, img.dtype,
              'min=%.1f max=%.1f' % (img.min(), img.max()),
              'last_max=%s' % cam.last_max)
        cam.snapshot('gapcamera_test.png')
        print('Saved gapcamera_test.png')
    finally:
        cam.close()
