'''State and logic of the "Фокус" tab without Qt (testable without hardware).

FocusSession keeps the configuration, the reference geometry and the focus
reference d0, and implements:

* measurement of one (averaged) frame with tracking hints;
* fixing the focus: by geometry (distance d0 along the lens axis) or by the
  glow (the glowing area itself, wherever it is relative to the lens axis);
* calibration of the scale by a 5 mm lens shift;
* the scan along the fiber with a summary;
* glow tracking (lighting off, laser on);
* the check before shots during burning.

Hardware is passed in as callables, so tests use fakes:
``grab()`` -> gray frame, ``move_to(x)`` -> None.
'''

import csv
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from im_classes import GapMeasure as GM


DEFAULT_CONFIG = dict(
    camera_index=0,
    n_avg=5,
    settle_s=0.5,
    tol_um=50.0,
    step_mm=0.5,
    test_pos_mm=None,        # stage coordinate of the glow "test point"
    stop_on_out_of_tol=False,
    template_jump_um=30.0,
    d0_mm=None,              # focus reference; None -> bfl_mm
    beam_point=None,         # (x, y) where the beam hits the fiber (from glow)
    stage_axis=None,         # direction of the stage motion relative to the template (from a scan)
    focus_spot=None,         # focus area from the glow, relative to the template (see glow_fix)
    k_lens_shift=None,       # mm/px from the 5 mm lens shift calibration
    lens_shift_mm=5.0,
    cv_enabled=True,         # image processing in the live preview
    template_area=None,      # (x0, y0, x1, y1), px: search for the template only there
    glow_area=None,          # (x0, y0, x1, y1), px: search for the glowing spot only there
    no_fiber=False,          # no fiber in the frame (focus on small objects): it is not searched for
    glow_avg_s=1.0,          # glow: G is the median over the last glow_avg_s seconds of frames
    glow_area_level=0.3,     # glow: spot size N = pixels above this fraction of the peak contrast
    scale_avg_n=30,          # scale from the prong tips: median of the last N frames (0 = per frame)
    scale_jump_rel=0.005,    # a steady change of the scale by more than this restarts the median
    params=dict(GM.DEFAULT_PARAMS),
)


def _num(v):
    '''"0.12" -> 0.12, "True"/"False" -> bool, anything else stays a string.'''
    if v in ('True', 'False'):
        return v == 'True'
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load_scan_csv(path):
    '''Read a CSV written by FocusSession.save_scan.

    Returns dict(x, d_mm, delta_um, resid_px, note: lists of points;
    summary: dict of the key;value lines after the table; name).'''
    out = dict(x=[], d_mm=[], delta_um=[], resid_px=[], note=[], summary={},
               name=os.path.basename(path))
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.reader(f, delimiter=';'))
    if not rows or rows[0][:3] != ['x_mm', 'd_mm', 'delta_um']:
        raise ValueError('%s: это не файл прогона фокуса' % out['name'])
    i = 1
    while i < len(rows) and any(c.strip() for c in rows[i]):
        r = rows[i] + [''] * 7
        try:
            out['x'].append(float(r[0]))
            out['d_mm'].append(float(r[1]))
            out['delta_um'].append(float(r[2]))
            out['resid_px'].append(float(r[3]) if r[3] else float('nan'))
            out['note'].append(r[6])
        except ValueError:
            pass
        i += 1
    for r in rows[i:]:
        if len(r) >= 2 and r[0].strip():
            out['summary'][r[0].strip()] = _num(r[1].strip())
    return out


def load_config(path):
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path and os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            user = json.load(f)
        params = dict(cfg['params'], **user.pop('params', {}))
        cfg.update(user)
        cfg['params'] = params
    return cfg


def save_config(cfg, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


@dataclass
class ScanPoint:
    x: float
    ok: bool
    d_mm: float = float('nan')
    delta_mm: float = float('nan')
    resid_px: float = float('nan')
    n_valid: int = 0
    t: float = 0.0
    note: str = ''
    t_px: float = float('nan')       # lens centre -> fiber, px
    t_spot_px: float = float('nan')  # the same at the focus spot (parallel to the lens axis), px
    k_tips: float = float('nan')     # scale of this frame from the prong tips, mm/px
    k_mm_per_px: float = float('nan')  # scale used
    tips: tuple = ()
    fiber_deg: float = float('nan')  # fiber to the lens plane, see FocusSession.fiber_deg


@dataclass
class GlowState:
    G: float = 0.0
    G_max: float = 0.0
    percent: float = 0.0
    s_mm: float = float('nan')
    d_mm: float = float('nan')       # spot -> lens along the lens axis
    saturated: bool = False
    spot: tuple = None               # (x, y), median over the averaging window
    spots: list = field(default_factory=list)     # recent (t, x, y)
    history: list = field(default_factory=list)   # (t, G, N)
    n_avg: int = 0                   # frames in the median
    N: float = 0.0                   # spot size, px (median), see glow_metric n_px
    N_min: float = float('inf')
    ref_level: float = None          # frame brightness outside the glow area at the (re)start
    low_level: float = None          # and its minimum since then
    recent_from: int = 0             # history before this index was taken with the lighting on


class FocusSession:
    def __init__(self, config=None, config_path=None):
        self.config_path = config_path
        self.cfg = config if config is not None else load_config(config_path)
        self.last = None             # last good MeasureResult
        self.last_template = None    # last MeasureResult with the template found, fiber or not
        self.last_template_time = None
        self.glow_fix_info = {}
        self.last_frame = None
        self.axis_hint = None        # (mid, axis) from a two-prong frame
        self.scan_points = []
        self.scan_frames = {}        # x -> frame of the worst points (kept small)
        self.summary = None
        self.glow = GlowState()
        self._glow_t0 = None
        self._calib_ref = None
        self._k_hist = []            # recent scales from the prong tips
        self._k_jumps = 0

    # -- parameters ------------------------------------------------------

    @property
    def params(self):
        p = dict(self.cfg['params'])
        p['no_fiber'] = bool(self.cfg.get('no_fiber'))
        if self.cfg.get('template_area') is not None:
            p['template_roi'] = self.cfg['template_area']
        if p.get('scale_source') == 'lens_shift':
            if self.cfg.get('k_lens_shift'):
                p['scale_source'] = 'manual'
                p['manual_scale_mm_per_px'] = self.cfg['k_lens_shift']
            else:
                p['scale_source'] = 'tips'
        return p

    @property
    def d0(self):
        d0 = self.cfg.get('d0_mm')
        return float(d0) if d0 is not None else float(self.cfg['params']['bfl_mm'])

    @property
    def tol_mm(self):
        return float(self.cfg['tol_um']) / 1000.0

    def save(self):
        if self.config_path:
            save_config(self.cfg, self.config_path)

    # -- measurement -----------------------------------------------------

    def measure(self, gray, use_beam_point=True):
        '''Measure one frame; returns (result, delta_mm).'''
        hint = self.last.fiber if self.last is not None else None
        bp = self._beam_point() if use_beam_point else None
        res = GM.measure(gray, self.params, hint=hint, beam_point=bp, axis_hint=self.axis_hint)
        self.last_frame = gray
        if res.template_ok:
            # the template is tracked also without a fiber in the frame
            self._smooth_scale(res)
            self.last_template = res
            self.last_template_time = time.time()
            if len(res.tips) == 2:
                self.axis_hint = (res.mid.copy(), res.axis.copy())
        if res.ok:
            self.last = res
            self._measure_at_spot(res)
            return res, self.delta(res)
        return res, float('nan')

    # -- focus area from the glow ------------------------------------------

    @staticmethod
    def _across(tmpl):
        '''Unit vector across the lens axis (+ to the right in the frame).'''
        a = np.array([-tmpl.axis[1], tmpl.axis[0]])
        return -a if a[0] < 0 else a

    def _spot_scale(self, k):
        '''Factor for the stored pixel coordinates of the spot at the scale k.
        Within scale_jump_rel the camera has not moved and pixels are used as
        they are: noise of the scale does not move the spot.'''
        k0 = float(self.cfg['focus_spot']['k_mm_per_px'])
        if not np.isfinite(k) or abs(k - k0) <= float(self.cfg.get('scale_jump_rel', 0.005)) * k0:
            return 1.0
        return k0 / k

    def focus_spot_px(self, tmpl=None):
        '''(x, y, r) of the focus area in the frame where the template is *tmpl*
        (default: the last one seen), or None. The area is bound to the
        template: it follows the lens and stays right if the camera moves.'''
        sp = self.cfg.get('focus_spot')
        tmpl = tmpl if tmpl is not None else self.last_template
        if not sp or tmpl is None or not tmpl.template_ok:
            return None
        m = self._spot_scale(tmpl.k_mm_per_px)
        q = tmpl.mid + m * (sp['t_px'] * tmpl.axis + sp['s_px'] * self._across(tmpl))
        return float(q[0]), float(q[1]), float(sp['r_px'] * m)

    def _beam_point(self):
        if self.cfg.get('focus_spot'):
            sp = self.focus_spot_px()
            return None if sp is None else sp[:2]
        return self.cfg.get('beam_point')

    def _measure_at_spot(self, res):
        '''res.t_spot_px: from the tip line to the fiber, parallel to the lens
        axis but through the focus area (not through the lens centre).'''
        sp = self.focus_spot_px(res)
        if sp is None:
            return
        den = float(np.dot(res.axis, res.fiber.normal))
        if abs(den) > 1e-9:
            q = np.array(sp[:2])
            res.t_spot_px = float(np.dot(q - res.mid, res.axis)) - res.fiber.distance(q) / den

    def in_spot(self, res):
        '''True/False: the fiber line passes through the focus area; None: no
        area is fixed or there is no measurement.'''
        sp = self.focus_spot_px(res) if res is not None and res.ok else None
        return None if sp is None else abs(res.fiber.distance(sp[:2])) <= sp[2]

    def _smooth_scale(self, res):
        '''Use the median scale of recent frames instead of this frame's one.

        The scale comes from the separation of the prong tips (~1000 px). The
        x of a rounded tip jitters by a few 0.1 px from frame to frame, which
        alone moves d by ~5-10 um (t ~ 800 px times the relative jitter);
        the template does not move relative to the camera, so its scale can
        be averaged over frames. A steady change (the microscope moved)
        restarts the median.'''
        n = int(self.cfg.get('scale_avg_n') or 0)
        k = res.k_tips
        if n <= 1 or not np.isfinite(k) or not np.isfinite(res.k_mm_per_px) \
                or abs(res.k_mm_per_px - k) > 1e-12:      # scale not from the tips
            return
        hist = self._k_hist
        if hist:
            med = float(np.median(hist))
            if abs(k - med) > float(self.cfg.get('scale_jump_rel', 0.005)) * med:
                self._k_jumps += 1
                if self._k_jumps < 3:
                    # a single odd frame: measure it with the median scale
                    res.d_mm += res.t_px * (med - res.k_mm_per_px)
                    res.k_mm_per_px = med
                    res.warnings.append('scale of this frame differs from the recent ones')
                    return
                hist.clear()
            self._k_jumps = 0
        hist.append(k)
        del hist[:-n]
        k_use = float(np.median(hist))
        res.d_mm += res.t_px * (k_use - res.k_mm_per_px)
        res.k_mm_per_px = k_use

    def reset_scale(self):
        self._k_hist.clear()
        self._k_jumps = 0

    def delta(self, res):
        '''With a focus area fixed by the glow: distance from the area to the
        fiber, parallel to the lens axis (+ the fiber is too far from the lens).
        Otherwise delta = d - d0. When d0 was fixed with the same camera position
        (scale within scale_jump_rel), it is computed as (t - t0) * k: an
        error of the scale at the moment of fixing then does not shift delta.'''
        t0, k0 = self.cfg.get('d0_t_px'), self.cfg.get('d0_k_mm_per_px')
        k = res.k_mm_per_px
        sp, t_spot = self.cfg.get('focus_spot'), getattr(res, 't_spot_px', float('nan'))
        if sp and np.isfinite(t_spot) and np.isfinite(k):
            return (t_spot - float(sp['t_px']) * self._spot_scale(k)) * k
        if t0 is not None and k0 and np.isfinite(k) and np.isfinite(res.t_px) \
                and abs(k - k0) <= float(self.cfg.get('scale_jump_rel', 0.005)) * k0:
            return (res.t_px - float(t0)) * k
        return res.d_mm - self.d0

    def _store_d0(self, res):
        self.cfg['d0_mm'] = float(res.d_mm)
        self.cfg['d0_t_px'] = float(res.t_px)
        self.cfg['d0_k_mm_per_px'] = float(res.k_mm_per_px)

    def measure_avg(self, grab, n=None):
        '''Measure an averaged frame: grab(n) must return a float gray image.'''
        n = int(n or self.cfg['n_avg'])
        return self.measure(grab(n))

    def fix_focus(self, res=None):
        res = res or self.last
        if res is None or not res.ok:
            raise ValueError('нет достоверного измерения' + self._why(res))
        self._store_d0(res)
        self._clear_glow_record()     # d0 is no longer the glow focus
        self.save()
        return self.cfg['d0_mm']

    @staticmethod
    def _why(res):
        if res is not None and res.template_ok:
            return ': шаблон найден, но в кадре нет волокна'
        return ''

    def reset_focus(self):
        self.cfg['d0_mm'] = None
        self.cfg['d0_t_px'] = None
        self.cfg['d0_k_mm_per_px'] = None
        self._clear_glow_record()
        self.save()

    def _clear_glow_record(self):
        for key in ('glow_G', 'glow_G_max', 'glow_saturated', 'glow_time', 'glow_N', 'glow_N_min'):
            self.cfg.pop(key, None)
        self.cfg['focus_spot'] = None

    # -- scale calibration by a known lens shift -------------------------

    def lens_calib_start(self, res=None):
        res = res or self.last_template
        if res is None or not res.template_ok or len(res.tips) != 2:
            raise ValueError('нужен кадр с обоими выступами')
        self._calib_ref = res
        return res.mid.copy()

    def lens_calib_finish(self, res=None, shift_mm=None):
        res = res or self.last_template
        ref = self._calib_ref
        if ref is None:
            raise ValueError('калибровка не начата')
        if res is None or not res.template_ok or len(res.tips) != 2:
            raise ValueError('нужен кадр с обоими выступами')
        shift_mm = float(shift_mm or self.cfg['lens_shift_mm'])
        dv = res.mid - ref.mid
        px = float(np.linalg.norm(dv))
        if px < 5:
            raise ValueError('выступы почти не сдвинулись (%.1f px)' % px)
        k = shift_mm / px
        # angle between the actual motion and the lens axis from the template
        ang = math.atan2(dv[0] * ref.axis[1] - dv[1] * ref.axis[0], abs(np.dot(dv, ref.axis)))
        self.cfg['k_lens_shift'] = k
        self.cfg['params']['scale_source'] = 'lens_shift'
        self._calib_ref = None
        self.save()
        return dict(k_mm_per_px=k, px=px, angle_mrad=ang * 1000.0,
                    k_tips=ref.k_tips, ratio=k / ref.k_tips if np.isfinite(ref.k_tips) else float('nan'))

    # -- scan --------------------------------------------------------------

    def scan_positions(self, start, stop, step=None):
        step = abs(float(step or self.cfg['step_mm']))
        lo, hi = sorted((float(start), float(stop)))
        if step <= 0 or hi - lo < 1e-9:
            return [lo]
        n = int(math.floor((hi - lo) / step + 1e-9))
        xs = [lo + i * step for i in range(n + 1)]
        if hi - xs[-1] > 1e-6:
            xs.append(hi)
        return xs

    # -- angle of the fiber to the motion of the stage ----------------------

    def fiber_deg(self, res):
        '''Fiber to the lens plane, degrees; > 0: the right end of the fiber (in
        the frame) is farther from the lens.'''
        u, e = self._across(res), res.fiber.e
        t = math.degrees(math.atan2(float(np.dot(e, res.axis)), float(np.dot(e, u))))
        return (t + 90.0) % 180.0 - 90.0

    def fiber_vs_stage_deg(self, res):
        '''The same relative to the motion of the stage; None before a scan.'''
        ax = self.cfg.get('stage_axis')
        if not ax or ax.get('deg') is None or res is None or not res.ok:
            return None
        return self.fiber_deg(res) - float(ax['deg'])

    def _stage_angle(self, side):
        '''Angle of the fiber to the stage motion from the finished scan.

        A fiber parallel to the motion gives a constant delta whatever the lens
        and the beam are; otherwise delta(x) has the slope b = sin(psi) / cos(phi)
        with phi = fiber to the lens plane. The sign of psi in the frame needs to
        know where the fiber goes when x grows: *side* (+1 right, -1 left,
        0 unknown). If unknown, it is taken from an earlier scan, or found from
        two scans with different tilts: the stage axis must come out the same.
        '''
        good = [p for p in self.scan_points if p.ok and np.isfinite(p.fiber_deg)]
        x, d = np.array([p.x for p in good]), np.array([p.delta_mm for p in good])
        if len(good) < 5 or np.ptp(x) < 1.0:
            return
        b, a = np.polyfit(x, d, 1)
        phi = float(np.median([p.fiber_deg for p in good]))
        psi = math.degrees(math.asin(float(np.clip(b * math.cos(math.radians(phi)), -1, 1))))
        noise = float(np.sqrt(np.sum((d - a - b * x) ** 2) / (len(x) - 2)))
        # scatter of the points, and glints on the fiber: they shift its visible
        # centre by up to ~0.5 px, smoothly, so the scatter does not show them
        glints = 0.5 * float(np.median([p.k_mm_per_px for p in good])) / float(np.ptp(x))
        err = math.degrees(math.hypot(noise / math.sqrt(float(np.sum((x - x.mean()) ** 2))), glints))
        s = self.summary
        s['stage_angle_deg'], s['stage_angle_err_deg'] = abs(psi), err
        if err > 0.3:
            return      # a bent fiber, a short or noisy scan: not a reference for the live angle
        old = self.cfg.get('stage_axis') or {}
        if not side:
            side = old.get('side') or 0
        if not side and old.get('phi') is not None and abs(old['phi'] - phi) > 0.3:
            # stage axis = phi + side * psi must be the same in both scans
            miss = {q: abs((phi + q * psi) - (old['phi'] + q * old['psi'])) for q in (1, -1)}
            q = min(miss, key=miss.get)
            if miss[-q] > 0.2 and miss[-q] > 3 * miss[q]:
                side = q
        self.cfg['stage_axis'] = dict(deg=phi + side * psi if side else None, side=side, phi=phi, psi=psi)
        if side:
            s['stage_angle_deg'] = -side * psi      # > 0: the right end is farther from the lens
            s['stage_side'] = side
        self.save()

    def run_scan(self, xs, move_to, grab, stop_event=None, on_point=None, sleep=time.sleep,
                 log=None, real_motion=True):
        '''Move through xs, measure each point. Returns the summary dict.
        *real_motion* False: no stage is connected, nothing to learn about it.'''
        prev, sides = None, []
        self.scan_points = []
        self.scan_frames = {}
        ref_mid = None
        tol = self.tol_mm
        for x in xs:
            if stop_event is not None and stop_event.is_set():
                if log:
                    log('Прогон остановлен оператором', True)
                break
            move_to(x)
            sleep(float(self.cfg['settle_s']))
            gray = grab(int(self.cfg['n_avg']))
            res, delta = self.measure(gray)
            pt = ScanPoint(x=x, ok=res.ok, t=time.time())
            if not res.ok:
                # one retry
                gray = grab(int(self.cfg['n_avg']))
                res, delta = self.measure(gray)
                pt.ok = res.ok
            if res.ok:
                pt.d_mm, pt.delta_mm = res.d_mm, delta
                pt.resid_px, pt.n_valid = res.fiber.resid_px, res.fiber.n_valid
                pt.t_px, pt.k_tips, pt.k_mm_per_px = res.t_px, res.k_tips, res.k_mm_per_px
                pt.t_spot_px = res.t_spot_px
                pt.fiber_deg = self.fiber_deg(res)
                if real_motion and prev is not None and x != prev[0]:
                    sides.append(float(np.sign(x - prev[0])) * GM.motion_side(
                        prev[1], gray, res, abs(x - prev[0]) / res.k_mm_per_px, self._across(res)))
                prev = (x, gray)
                pt.tips = tuple(tuple(map(float, q)) for q in res.tips)
                if ref_mid is None:
                    ref_mid = res.mid.copy()
                else:
                    jump = abs(np.dot(res.mid - ref_mid, res.axis)) * res.k_mm_per_px * 1000.0
                    if jump > self.cfg['template_jump_um']:
                        pt.note = 'шаблон сдвинулся на %.0f мкм' % jump
                        if log:
                            log('Шаблон сдвинулся на %.0f мкм в точке %.3f мм: зафиксируйте фокус заново'
                                % (jump, x), True)
                self._keep_worst(x, gray, abs(delta))
            else:
                pt.note = 'недостоверно: ' + res.reason
            self.scan_points.append(pt)
            if on_point:
                on_point(pt)
            if res.ok and abs(delta) > tol and self.cfg['stop_on_out_of_tol']:
                if log:
                    log('Вне допуска в точке %.3f мм, прогон остановлен' % x, True)
                break
        self._rescale_scan()
        good = [p for p in self.scan_points if p.ok]
        self.summary = GM.scan_summary([p.x for p in good], [p.delta_mm for p in good], tol)
        self.summary['n_total'] = len(self.scan_points)
        if real_motion:
            v = np.array(sides)
            clear = len(v) >= 3 and abs(np.median(v)) > 0.1 and np.mean(np.sign(v) == np.sign(np.median(v))) >= 0.8
            self._stage_angle(int(np.sign(np.median(v))) if clear else 0)
        return self.summary

    def _rescale_scan(self):
        '''Recompute d of all scan points with one scale: the median of the
        tip scales over the scan. At the start of a scan the running median
        may hold only a few frames (e.g. after the fast preview), so the
        first points would be noisier than the rest.'''
        good = [p for p in self.scan_points if p.ok and np.isfinite(p.k_tips)
                and np.isfinite(p.k_mm_per_px) and np.isfinite(p.t_px)]
        if len(good) < 3 or int(self.cfg.get('scale_avg_n') or 0) <= 1:
            return
        ks = np.array([p.k_tips for p in good])
        k = float(np.median(ks))
        rel = float(self.cfg.get('scale_jump_rel', 0.005))
        if np.any(np.abs(ks - k) > 4 * rel * k):
            return      # the camera moved during the scan: keep per-point values
        for p in good:
            p.d_mm += p.t_px * (k - p.k_mm_per_px)
            p.k_mm_per_px = k
            fake = type('R', (), dict(k_mm_per_px=k, t_px=p.t_px, d_mm=p.d_mm,
                                        t_spot_px=p.t_spot_px))()
            p.delta_mm = self.delta(fake)

    def _keep_worst(self, x, gray, err, keep=1):
        self.scan_frames[x] = (err, gray)
        if len(self.scan_frames) > keep:
            worst = sorted(self.scan_frames.items(), key=lambda kv: -kv[1][0])[:keep]
            self.scan_frames = dict(worst)

    def save_scan(self, folder, stamp=None):
        '''Write the scan CSV and the frame of the worst point; returns paths.'''
        stamp = stamp or time.strftime('%Y%m%d_%H%M%S')
        os.makedirs(folder, exist_ok=True)
        csv_path = os.path.join(folder, 'focus_scan_%s.csv' % stamp)
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f, delimiter=';')
            w.writerow(['x_mm', 'd_mm', 'delta_um', 'resid_px', 'n_valid', 'time', 'note',
                        't_px', 'k_frame_um_px', 'k_used_um_px', 'tip1_x', 'tip1_y', 'tip2_x', 'tip2_y'])
            for p in self.scan_points:
                tips = [v for q in sorted(p.tips) for v in q] if len(p.tips) == 2 else [float('nan')] * 4
                w.writerow(['%.4f' % p.x, '%.4f' % p.d_mm, '%.1f' % (p.delta_mm * 1000),
                            '%.3f' % p.resid_px, p.n_valid,
                            time.strftime('%H:%M:%S', time.localtime(p.t)), p.note,
                            '%.2f' % p.t_px, '%.3f' % (p.k_tips * 1000), '%.3f' % (p.k_mm_per_px * 1000)]
                           + ['%.2f' % v for v in tips])
            if self.summary:
                w.writerow([])
                for k, v in self.summary.items():
                    w.writerow([k, v])
                w.writerow(['d0_mm', self.d0])
                w.writerow(['tol_um', '%g' % float(self.cfg['tol_um'])])
                # focus by glow, if it was fixed that way: delta is counted from this area
                sp = self.cfg.get('focus_spot')
                if sp:
                    w.writerow(['focus_spot_s_mm', '%.3f' % (sp['s_px'] * sp['k_mm_per_px'])])
                    w.writerow(['focus_spot_r_mm', '%.3f' % (sp['r_px'] * sp['k_mm_per_px'])])
                if self.cfg.get('glow_G') is not None:
                    w.writerow(['glow_G', '%.0f' % self.cfg['glow_G']])
                    w.writerow(['glow_G_max', '%.0f' % self.cfg.get('glow_G_max', float('nan'))])
                    if self.cfg.get('glow_N') is not None:
                        w.writerow(['glow_N_px', '%.0f' % self.cfg['glow_N']])
                    if self.cfg.get('glow_N_min') is not None:
                        w.writerow(['glow_N_min_px', '%.0f' % self.cfg['glow_N_min']])
                    w.writerow(['glow_saturated', self.cfg.get('glow_saturated', '')])
                    w.writerow(['glow_time', self.cfg.get('glow_time', '')])
        paths = [csv_path]
        if self.scan_frames:
            import cv2
            x, (err, gray) = next(iter(self.scan_frames.items()))
            res = GM.measure(gray, self.params, beam_point=self._beam_point())
            img = GM.draw_overlay(gray, res, tol_ok=err <= self.tol_mm, spot=self.focus_spot_px(res))
            png = os.path.join(folder, 'focus_scan_%s_worst_x%.3f.png' % (stamp, x))
            cv2.imwrite(png, img)
            paths.append(png)
        return paths

    # -- glow ------------------------------------------------------------

    def set_area(self, key, area, shape, restart_glow=False):
        '''Set (or remove: None) 'template_area' / 'glow_area'; False if it is
        too small. *restart_glow*: the glow mode is on, start its maxima anew.'''
        if area is not None:
            area = GM.clip_roi(area, shape)
            if area is None:
                return False
            area = list(area)
        self.cfg[key] = area
        if key == 'template_area':
            self.reset_scale()
            t = self.last_template
            if area is not None and t is not None and not all(
                    area[0] <= x <= area[2] and area[1] <= y <= area[3] for x, y in t.tips):
                # it was found somewhere else: not the template the user means
                self.last_template = self.last_template_time = self.axis_hint = None
        elif restart_glow:
            self.glow_start()
        self.save()
        return True

    def _spot_frame(self, gray, area):
        '''False for a frame whose brightest place says nothing about the hot
        spot, because the microscope lighting is on.

        With a glow area the lighting of the room may stay on, so a bright
        frame is not enough: the brightness outside the area is compared with
        that during the glow mode. When it falls, the lighting has just been
        switched off, and the maxima start anew.'''
        if area is None:
            return not GM.is_lit(gray)
        st = self.glow
        x0, y0, x1, y1 = area
        g = np.asarray(gray, float)[::8, ::8].copy()
        g[(y0 + 7) // 8:(y1 + 7) // 8, (x0 + 7) // 8:(x1 + 7) // 8] = np.nan
        if not np.isfinite(g).any():
            return True
        level = float(np.nanmean(g))
        if st.ref_level is None or level < st.ref_level - 8:
            if st.ref_level is not None:
                st.G_max, st.N_min, st.spot, st.spots = 0.0, float('inf'), None, []
                st.recent_from = len(st.history)
            st.ref_level = st.low_level = level
        st.low_level = min(st.low_level, level)
        return level <= st.low_level + 8 or not GM.is_lit(gray)

    def glow_start(self):
        '''Start the glow mode. A lit measurement is not required: without it
        G is still measured, only the spot position relative to the lens axis
        is unknown. The lit frame needs only the template, not a fiber.'''
        self.glow = GlowState()
        self._glow_t0 = time.time()

    def glow_update(self, gray, window_s=1.0):
        '''Process one dark frame; returns (GlowState, GlowResult). G is the
        median of the frames of the last window_s seconds: single outliers
        (a flicker, a jump of the fiber) do not move it.

        d_mm (spot to lens) is measured from the last seen template; if that
        frame had no fiber (a small object is heated instead), s_mm is too.
        Frames with the lighting on do not change the spot.'''
        gray = GM.to_gray(gray)
        area = GM.clip_roi(self.cfg.get('glow_area'), gray.shape)
        dark = self._spot_frame(gray, area)
        ref = self.last
        tmpl = self.last_template
        no_fiber = tmpl is not None and (not tmpl.ok or bool(self.cfg.get('no_fiber')))
        if no_fiber:
            ref = tmpl                   # an older fiber line is not valid any more
        fiber = ref.fiber if ref is not None and not self.cfg.get('no_fiber') else None
        cross = ref.cross if ref is not None and ref.ok and fiber is not None else None
        gl = GM.glow_metric(gray, fiber, ref_point=cross,
                            template=(tmpl.mid, tmpl.axis) if tmpl is not None else None,
                            area_level=float(self.cfg.get('glow_area_level', 0.3)), roi=area)
        now = time.time()
        st = self.glow
        st.history.append((now - (self._glow_t0 or now), gl.G if gl.ok else 0.0,
                           gl.n_px if gl.ok else float('nan')))
        t_last = st.history[-1][0]
        recent = [h for h in st.history[st.recent_from:] if h[0] >= t_last - window_s]
        st.G = float(np.median([h[1] for h in recent])) if recent else 0.0
        ns = [h[2] for h in recent if np.isfinite(h[2])]
        st.N = float(np.median(ns)) if ns else float('nan')
        # with the lighting on inside a glow area the values are not of the glow
        counts = dark or area is None
        if ns and gl.ok and counts:
            st.N_min = min(st.N_min, st.N)
        st.n_avg = len(recent)
        if counts:
            st.G_max = max(st.G_max, st.G)
        st.percent = 100.0 * st.G / st.G_max if st.G_max > 0 else 0.0
        st.saturated = gl.saturated
        if gl.ok and dark:
            st.spots = [q for q in st.spots if q[0] >= t_last - window_s] + [(t_last, gl.x, gl.y)]
            st.spot = tuple(float(v) for v in np.median([q[1:] for q in st.spots], axis=0))
            st.s_mm = gl.s_px * ref.k_mm_per_px if cross is not None or no_fiber else float('nan')
            if tmpl is not None:
                st.d_mm = self._spot_distance(st.spot, tmpl)[2]
        if len(st.history) > 5000:
            cut = len(st.history) - 5000
            st.history = st.history[cut:]
            st.recent_from = max(0, st.recent_from - cut)
        return st, gl

    def glow_stop(self):
        '''Glow mode switched off: remember G at that moment and its maximum
        (they are written with d0 by glow_fix).'''
        st = self.glow
        if st is None or not st.history:
            self._glow_final = None
            return
        self._glow_final = dict(G=float(st.G), G_max=float(st.G_max), saturated=bool(st.saturated),
                                N=float(st.N), N_min=float(st.N_min) if np.isfinite(st.N_min) else float('nan'),
                                time=time.strftime('%Y-%m-%d %H:%M:%S'))

    def _spot_distance(self, spot, tmpl):
        '''(t_px, s_px, d_mm) of an image point relative to the lens: t along
        the lens axis from the tip line, s across it (+ to the right).'''
        v = np.asarray(spot, float) - tmpl.mid
        across = self._across(tmpl)
        t = float(np.dot(v, tmpl.axis))
        p = self.cfg['params']
        return t, float(np.dot(v, across)), t * tmpl.k_mm_per_px + p['prong_offset_mm'] + p['lens_offset_mm']

    def glow_fix(self, res=None):
        '''The focus is the glowing area seen in the dark, where it is in the
        frame: it need not lie on the lens axis (the beam may come tilted or
        off centre). It is stored in ``focus_spot`` relative to the template:
        t_px along the lens axis, s_px across, r_px radius (of the area N).
        d0 is its distance from the lens, for information.

        The spot comes from the glow mode, the lens (axis, scale) from the
        template: in *res*, a frame taken now, if the template is visible in
        it, otherwise in the last frame where it was. A fiber is not needed.
        Details are left in ``glow_fix_info``.'''
        spot = self.glow.spot if self.glow is not None else None
        if spot is None:
            raise ValueError('нет светящейся точки: включите «Свечение» при выключенной подсветке')
        current = res is not None and res.template_ok
        tmpl = res if current else self.last_template
        if tmpl is None:
            raise ValueError('шаблон ещё ни разу не был найден: нужен хотя бы один кадр с подсветкой')
        t_px, s_px, d_mm = self._spot_distance(spot, tmpl)
        if t_px <= 0:
            raise ValueError('светящаяся точка не перед линзой: это не то пятно или шаблон сдвинулся')
        self.glow_fix_info = dict(
            template_now=current, template_time=time.time() if current else self.last_template_time,
            s_mm=s_px * tmpl.k_mm_per_px, d_fiber_mm=res.d_mm if current and res.ok else float('nan'))
        self.cfg['d0_mm'] = float(d_mm)
        self.cfg['d0_t_px'] = t_px
        self.cfg['d0_k_mm_per_px'] = float(tmpl.k_mm_per_px)
        fin = getattr(self, '_glow_final', None)
        if fin is None and self.glow is not None and self.glow.history:
            self.glow_stop()
            fin = self._glow_final
        self._clear_glow_record()
        n = fin['N'] if fin is not None and np.isfinite(fin.get('N', float('nan'))) else 0.0
        r_px = max(3.0, math.sqrt(n / math.pi))
        self.cfg['focus_spot'] = dict(t_px=t_px, s_px=s_px, r_px=r_px, k_mm_per_px=float(tmpl.k_mm_per_px))
        self.glow_fix_info['r_mm'] = r_px * tmpl.k_mm_per_px
        if current and res.ok:
            self._measure_at_spot(res)
            self.glow_fix_info.update(fiber_in_spot=self.in_spot(res), delta_mm=self.delta(res))
        if fin is not None:
            self.cfg.update(glow_G=fin['G'], glow_G_max=fin['G_max'],
                            glow_saturated=fin['saturated'], glow_time=fin['time'])
            if np.isfinite(fin.get('N', float('nan'))):
                self.cfg.update(glow_N=fin['N'], glow_N_min=fin['N_min'] if np.isfinite(fin['N_min']) else None)
        self.cfg['beam_point'] = [float(spot[0]), float(spot[1])]
        self.save()
        return self.cfg['d0_mm'], self.cfg['d0_mm'] - float(self.cfg['params']['bfl_mm'])

    # -- check before shots -------------------------------------------------

    def check(self, res, delta):
        '''Return (ok, text) for the check during burning.'''
        if res is None or not res.ok:
            return False, 'фокус не измерен: ' + (res.reason if res is not None else 'нет кадра')
        ok = abs(delta) <= self.tol_mm
        text = 'δ = %+.0f мкм' % (delta * 1000)
        hit = self.in_spot(res)
        if hit is not None:
            text += ', волокно %s зоны фокуса' % 'вне' if not hit else ', волокно в зоне фокуса'
        return ok, text
