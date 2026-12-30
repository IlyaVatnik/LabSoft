'''Tests for im_classes/FocusSession.py with a simulated camera and stage.'''
import os
import sys
import threading

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from im_classes import GapMeasure as GM  # noqa: E402
from im_classes.FocusSession import FocusSession, load_config, save_config  # noqa: E402

DATA = os.path.join(ROOT, 'tests', 'data')


@pytest.fixture(scope='module')
def lit():
    return GM.to_gray(cv2.imread(os.path.join(DATA, 'lit_template_dark_bg.jpg')))


def shift_rows(gray, row_from, dy, dx=0.0):
    '''Shift the part of the frame below row_from (fiber, fork) by (dx, dy).'''
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    sh = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = gray.copy()
    out[row_from:] = sh[row_from:]
    return out


class FakeRig:
    '''Stage moving the fiber; the fiber is tilted, so it shifts across.'''

    def __init__(self, lit, tilt_px_per_mm=0.0, offset_px=0.0):
        self.lit, self.x = lit, 0.0
        self.tilt, self.offset = tilt_px_per_mm, offset_px
        self.moves = []

    def move_to(self, x):
        self.x = x
        self.moves.append(x)

    def grab(self, n=1):
        return shift_rows(self.lit, 600, self.offset + self.tilt * self.x)


def test_config_roundtrip(tmp_path):
    path = str(tmp_path / 'focus_config.json')
    cfg = load_config(path)
    cfg['tol_um'] = 40
    cfg['params']['lens_offset_mm'] = 1.9
    save_config(cfg, path)
    cfg2 = load_config(path)
    assert cfg2['tol_um'] == 40 and cfg2['params']['lens_offset_mm'] == 1.9
    assert cfg2['params']['prong_sep_mm'] == 33.0     # defaults kept


def test_fix_focus_and_delta(lit):
    s = FocusSession(config=load_config(None))
    res, delta = s.measure(lit)
    assert res.ok
    assert abs(delta - (res.d_mm - 22.1)) < 1e-9       # d0 defaults to the BFL
    s.fix_focus(res)
    res2, delta2 = s.measure(lit)
    assert abs(delta2) < 0.003


def test_scan_positions():
    s = FocusSession(config=load_config(None))
    assert s.scan_positions(10, 12, 0.5) == [10, 10.5, 11, 11.5, 12]
    assert s.scan_positions(12, 10, 0.7)[-1] == 12
    assert s.scan_positions(5, 5, 0.5) == [5]


def test_scan_detects_tilt(lit):
    s = FocusSession(config=load_config(None))
    s.cfg['settle_s'] = 0
    rig = FakeRig(lit, tilt_px_per_mm=0.6)            # 0.6 px/mm ~ 17 um/mm
    s.fix_focus(s.measure(rig.grab())[0])
    pts = []
    summary = s.run_scan(s.scan_positions(0, 4, 1.0), rig.move_to, rig.grab,
                         on_point=pts.append, sleep=lambda t: None)
    assert rig.moves == [0, 1, 2, 3, 4]
    assert len(pts) == 5 and all(p.ok for p in pts)
    # fiber moves down = away from the lens: delta grows ~0.6 px * 28 um per mm
    k = s.last.k_mm_per_px
    assert abs(summary['R'] - 4 * 0.6 * k) < 0.012
    assert summary['tilt_mrad'] > 0
    assert summary['lens_shift'] > 0                 # move the lens toward the fiber


def test_scan_stop(lit):
    s = FocusSession(config=load_config(None))
    s.cfg['settle_s'] = 0
    rig = FakeRig(lit)
    stop = threading.Event()

    def on_point(p):
        if len(s.scan_points) == 2:
            stop.set()
    s.run_scan(s.scan_positions(0, 10, 1.0), rig.move_to, rig.grab, stop_event=stop,
               on_point=on_point, sleep=lambda t: None)
    assert len(s.scan_points) == 2


def test_lens_shift_calibration(lit):
    s = FocusSession(config=load_config(None))
    r0, _ = s.measure(lit)
    s.lens_calib_start(r0)
    # template moved 20 px up (away from the fiber) = "5 mm" in this test
    moved = lit.copy()
    M = np.float32([[1, 0, 0], [0, 1, -20]])
    up = cv2.warpAffine(lit, M, (lit.shape[1], lit.shape[0]), borderMode=cv2.BORDER_REFLECT)
    moved[:500] = up[:500]
    r1, _ = s.measure(moved)
    out = s.lens_calib_finish(r1, shift_mm=5.0)
    assert abs(out['px'] - 20) < 1.0
    assert abs(out['k_mm_per_px'] - 0.25) < 0.015
    assert s.params['scale_source'] == 'manual'


def test_glow_fix(lit):
    s = FocusSession(config=load_config(None))
    res, _ = s.measure(lit)
    s.glow_start()
    for name in ('glow_2.jpg', 'glow_1.jpg', 'glow_3.jpg'):
        st, gl = s.glow_update(cv2.imread(os.path.join(DATA, name)), window_s=0.0)
    assert st.G_max >= st.G > 0
    assert abs(st.s_mm) < 0.1
    d0, corr = s.glow_fix(res)
    # d0 is the distance to the glowing spot, not to the fiber line of the lit frame
    assert d0 == pytest.approx(st.d_mm)
    assert s.glow_fix_info['d_fiber_mm'] == pytest.approx(res.d_mm)
    assert s.cfg['beam_point'] is not None
    # with the beam point the next measurement fits the fiber around the spot
    res2, delta = s.measure(lit)
    # delta shows how far the fiber is from the place of the spot
    assert res2.ok and delta == pytest.approx(res.d_mm - d0, abs=0.01)


def test_save_scan(lit, tmp_path):
    s = FocusSession(config=load_config(None))
    s.cfg['settle_s'] = 0
    rig = FakeRig(lit, tilt_px_per_mm=0.3)
    s.run_scan([0, 1, 2], rig.move_to, rig.grab, sleep=lambda t: None)
    paths = s.save_scan(str(tmp_path), stamp='t')
    assert os.path.exists(paths[0]) and paths[0].endswith('.csv')
    assert len(paths) == 2 and os.path.exists(paths[1])


def test_glow_G_written_to_scan_csv(lit, tmp_path):
    s = FocusSession(config=load_config(None))
    res, _ = s.measure(lit)
    s.glow_start()
    for name in ('glow_1.jpg', 'glow_3.jpg'):
        st, gl = s.glow_update(cv2.imread(os.path.join(DATA, name)), window_s=0.0)
    s.glow_stop()
    s.glow_fix(res)
    assert s.cfg['glow_G'] == pytest.approx(st.G) and s.cfg['glow_G_max'] == pytest.approx(st.G_max)
    s.run_scan([0.0, 1.0], move_to=lambda x: None, grab=lambda n: lit, sleep=lambda t: None)
    path = s.save_scan(str(tmp_path))[0]
    text = open(path, encoding='utf-8').read()
    assert 'glow_G;%.0f' % st.G in text and 'glow_G_max;' in text
    # a geometric fix of d0 drops the glow record
    s.fix_focus(res)
    assert 'glow_G' not in s.cfg


def test_load_scan_csv_roundtrip(lit, tmp_path):
    from im_classes.FocusSession import load_scan_csv
    s = FocusSession(config=load_config(None))
    s.measure(lit)
    s.fix_focus()
    s.run_scan([70.0, 70.5, 71.0], move_to=lambda x: None, grab=lambda n: lit, sleep=lambda t: None)
    path = s.save_scan(str(tmp_path))[0]
    sc = load_scan_csv(path)
    assert sc['x'] == [70.0, 70.5, 71.0]
    assert len(sc['delta_um']) == 3
    assert sc['summary']['n'] == 3.0
    assert sc['summary']['in_tol'] is True
    assert sc['summary']['tol_um'] == 50.0
    assert isinstance(sc['summary']['verdict'], str)


def test_load_scan_csv_old_format(tmp_path):
    '''Files saved before tol_um was added (e.g. focus_scan_20261208_165315.csv).'''
    from im_classes.FocusSession import load_scan_csv
    p = tmp_path / 'focus_scan_old.csv'
    p.write_text('x_mm;d_mm;delta_um;resid_px;n_valid;time;note\r\n'
                 '77.0000;21.0371;4.3;0.221;54;16:52:14;\r\n'
                 '78.0000;21.0404;7.6;0.244;54;16:52:16;\r\n\r\n'
                 'n;2\r\nR;0.0033\r\nin_tol;True\r\nverdict;в допуске\r\nd0_mm;21.03\r\n', encoding='utf-8')
    sc = load_scan_csv(str(p))
    assert sc['x'] == [77.0, 78.0] and sc['delta_um'] == [4.3, 7.6]
    assert sc['summary']['d0_mm'] == 21.03 and 'tol_um' not in sc['summary']


def test_load_scan_csv_rejects_other_files(tmp_path):
    from im_classes.FocusSession import load_scan_csv
    p = tmp_path / 'x.csv'
    p.write_text('a;b\n1;2\n', encoding='utf-8')
    with pytest.raises(ValueError):
        load_scan_csv(str(p))


def test_scale_median_over_frames():
    '''The scale from the prong tips is the median of recent frames; a steady
    change (microscope moved) restarts it, a single odd frame does not.'''
    from types import SimpleNamespace as NS
    s = FocusSession(config=load_config(None))

    def res(k, t=800.0):
        return NS(k_tips=k, k_mm_per_px=k, t_px=t, d_mm=t * k + 4.7, warnings=[])
    ks = [0.03200, 0.03202, 0.03198, 0.03201, 0.03199]
    for k in ks:
        r = res(k)
        s._smooth_scale(r)
    assert r.k_mm_per_px == pytest.approx(np.median(ks))
    # one odd frame: measured with the median, history kept
    r = res(0.0330)
    s._smooth_scale(r)
    assert r.k_mm_per_px == pytest.approx(np.median(ks)) and len(s._k_hist) == 5
    # a steady new scale (third frame in a row): history restarts
    for _ in range(2):
        r = res(0.0330)
        s._smooth_scale(r)
    assert r.k_mm_per_px == pytest.approx(0.0330) and len(s._k_hist) == 1
    assert r.d_mm == pytest.approx(800 * 0.0330 + 4.7)


def test_delta_from_pixels_and_scan_rescale():
    '''delta = (t - t0) * k when d0 was fixed with the same camera position;
    after a scan all points use one median scale.'''
    from types import SimpleNamespace as NS
    s = FocusSession(config=load_config(None))
    r0 = NS(ok=True, d_mm=800 * 0.03500 + 4.7, t_px=800.0, k_mm_per_px=0.03500)
    s._store_d0(r0)
    # the same t with a slightly different (noisy) scale: delta stays 0
    r = NS(ok=True, d_mm=800 * 0.03505 + 4.7, t_px=800.0, k_mm_per_px=0.03505)
    assert s.delta(r) == pytest.approx(0.0, abs=1e-12)
    r = NS(ok=True, d_mm=0, t_px=810.0, k_mm_per_px=0.03505)
    assert s.delta(r) == pytest.approx(10 * 0.03505)
    # camera moved (scale 3 % off): back to d - d0
    r = NS(ok=True, d_mm=900 * 0.0340 + 4.7, t_px=900.0, k_mm_per_px=0.0340)
    assert s.delta(r) == pytest.approx(r.d_mm - s.d0)
    # scan rescale: first point measured with a poor scale
    from im_classes.FocusSession import ScanPoint
    ks = [0.03530, 0.03500, 0.03501, 0.03499, 0.03500]
    s.scan_points = [ScanPoint(x=i, ok=True, d_mm=800 * ks[i] + 4.7, delta_mm=0.0, t_px=800.0,
                               k_tips=ks[i], k_mm_per_px=ks[i]) for i in range(5)]
    s._rescale_scan()
    assert all(p.k_mm_per_px == pytest.approx(0.03500) for p in s.scan_points)
    assert all(abs(p.delta_mm) < 1e-9 for p in s.scan_points)


def test_glow_median_ignores_single_outlier():
    s = FocusSession(config=load_config(None))
    s.glow_start()

    def frame(level):
        img = np.full((200, 300), 5, np.float32)
        img[100:104, 150:156] = level
        return img
    for level in (100, 100, 240, 100, 100):      # one frame flickers
        st, _ = s.glow_update(frame(level), window_s=10.0)
    ref = FocusSession(config=load_config(None))
    ref.glow_start()
    for _ in range(5):
        st_ref, _ = ref.glow_update(frame(100), window_s=10.0)
    assert st.n_avg == 5
    assert st.G == pytest.approx(st_ref.G)


def test_glow_of_object_without_fiber(lit):
    '''Template in the lit frame, no fiber: the glowing object is located
    relative to the lens; a fiber line from earlier frames is not used.'''
    s = FocusSession(config=load_config(None))
    full, _ = s.measure(lit)
    assert full.ok
    dark = lit.copy()
    dark[600:] = 5                       # fiber and forks removed
    res, delta = s.measure(dark)
    assert res.template_ok and not res.ok and np.isnan(delta)
    s.glow_start()
    img = np.full(lit.shape, 5, np.float32)
    x, y = full.mid + 500 * full.axis + 100 * np.array([-full.axis[1], full.axis[0]]) * -1
    cv2.circle(img, (int(round(x)), int(round(y))), 3, 200, -1)
    st, gl = s.glow_update(img)
    k = full.k_mm_per_px
    assert abs(st.d_mm - (500 * k + 4.7)) < 0.1
    assert abs(abs(st.s_mm) - 100 * k) < 0.1 and np.sign(st.s_mm) == np.sign(x - (full.mid + 500 * full.axis)[0])
    d0, _ = s.glow_fix(res)
    assert d0 == pytest.approx(st.d_mm)


def test_lens_calibration_without_fiber(lit):
    s = FocusSession(config=load_config(None))
    a = lit.copy()
    a[600:] = 5
    M = np.float32([[1, 0, 0], [0, 1, 40]])
    b = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    s.lens_calib_start(s.measure(a)[0])
    out = s.lens_calib_finish(s.measure(b)[0], shift_mm=1.0)
    assert abs(out['px'] - 40) < 0.5


def _spot_frame(shape, xy, level=200):
    img = np.full(shape, 5, np.float32)
    cv2.circle(img, (int(round(xy[0])), int(round(xy[1]))), 3, level, -1)
    return img


def test_glow_fix_template_not_visible_now(lit):
    '''d0 from the spot in the dark and the template seen before; a fiber at
    the place of the spot then has delta = 0.'''
    s = FocusSession(config=load_config(None))
    full, _ = s.measure(lit)
    s.glow_start()
    s.glow_update(_spot_frame(lit.shape, full.cross))
    dark, _ = s.measure(np.full(lit.shape, 5, np.float32))
    assert not dark.template_ok
    d0, _ = s.glow_fix(dark)
    assert not s.glow_fix_info['template_now']
    assert abs(d0 - full.d_mm) < 0.02
    assert abs(s.measure(lit)[1]) < 0.02


def test_glow_fix_uses_template_visible_now(lit):
    '''The lens moved during the glow mode: the template of the frame taken
    afterwards counts, not the one from before.'''
    s = FocusSession(config=load_config(None))
    full, _ = s.measure(lit)
    s.glow_start()
    s.glow_update(_spot_frame(lit.shape, full.cross))
    M = np.float32([[1, 0, 0], [0, 1, 20]])
    moved = cv2.warpAffine(lit, M, (lit.shape[1], lit.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    moved[600:] = 5
    d0, _ = s.glow_fix(s.measure(moved)[0])
    assert s.glow_fix_info['template_now']
    assert abs((full.d_mm - d0) - 20 * abs(full.axis[1]) * full.k_mm_per_px) < 0.03


def test_glow_fix_errors(lit):
    s = FocusSession(config=load_config(None))
    s.measure(lit)
    s.glow_start()
    with pytest.raises(ValueError, match='нет светящейся точки'):
        s.glow_fix()
    s = FocusSession(config=load_config(None))
    s.glow_start()
    s.glow_update(_spot_frame(lit.shape, (600, 800)))
    with pytest.raises(ValueError, match='шаблон'):
        s.glow_fix()
    assert s.cfg['d0_mm'] is None


@pytest.mark.parametrize('name', ['lit_template_dark_bg.jpg', 'lit_template_fork_20261223.png',
                                  'lit_template_pink_bg.jpg'])
def test_lit_frame_does_not_replace_spot(name):
    '''Lighting switched on or laser off before the glow mode is left.'''
    s = FocusSession(config=load_config(None))
    s.glow_start()
    for i in (1, 2, 3):
        img = cv2.imread(os.path.join(DATA, 'glow_%d.jpg' % i))
        assert not GM.is_lit(img)
        s.glow_update(img)
    spot = s.glow.spot
    s.glow_update(cv2.imread(os.path.join(DATA, name)))
    s.glow_update(np.full((1024, 1280), 5, np.float32))
    assert s.glow.spot == spot


def _fix_off_axis(lit, s, side_px=60, t_off=0.0):
    '''Glow at side_px across the lens axis, t_off px beyond the fiber line.'''
    full, _ = s.measure(lit)
    e = full.fiber.e if full.fiber.e[0] > 0 else -full.fiber.e
    xy = full.cross + side_px * e + t_off * full.axis
    s.glow_start()
    s.glow_update(_spot_frame(lit.shape, xy))
    s.glow_fix(full)
    return full, xy


def test_focus_area_off_axis(lit):
    '''The glowing area itself is the focus, not its distance along the axis.'''
    s = FocusSession(config=load_config(None))
    full, xy = _fix_off_axis(lit, s)
    assert abs(s.cfg['focus_spot']['s_px']) > 50
    assert np.hypot(*np.subtract(s.focus_spot_px(full)[:2], xy)) < 1.0
    res, delta = s.measure(lit)
    assert abs(delta) < 0.03 and s.in_spot(res)
    ok, text = s.check(res, delta)
    assert ok and 'волокно в зоне' in text


def test_focus_area_miss_and_sign(lit):
    s = FocusSession(config=load_config(None))
    full, _ = _fix_off_axis(lit, s, t_off=-20)       # the area is nearer to the lens than the fiber
    res, delta = s.measure(lit)
    assert delta == pytest.approx(20 * full.k_mm_per_px, abs=0.03)
    assert s.in_spot(res) is False
    assert not s.check(res, delta)[0]


def test_focus_area_tilted_fiber(lit):
    '''A fiber through the area but tilted: delta = 0 at the area although the
    distance along the lens axis differs from d0.'''
    s = FocusSession(config=load_config(None))
    full, xy = _fix_off_axis(lit, s, side_px=100)
    off = []
    for a in (np.radians(3), np.radians(-3)):
        res = _tilted(full, xy, a)
        s._measure_at_spot(res)
        assert abs(s.delta(res)) < 0.03 and s.in_spot(res)
        t_axis = -res.fiber.distance(res.mid) / np.dot(res.axis, res.fiber.normal)
        off.append(abs(t_axis - s.cfg['focus_spot']['t_px']))
    assert max(off) > 4


def _tilted(full, xy, angle):
    import copy
    res = copy.deepcopy(full)
    e = full.fiber.e
    c, q = np.cos(angle), np.sin(angle)
    res.fiber.e = np.array([c * e[0] - q * e[1], q * e[0] + c * e[1]])
    res.fiber.c = np.asarray(xy, float)
    return res


def test_focus_area_follows_camera(lit):
    '''The whole picture shifted and scaled: delta stays, the area moves along.'''
    s = FocusSession(config=load_config(None))
    full, xy = _fix_off_axis(lit, s)
    M = np.float32([[0.97, 0, 25], [0, 0.97, 18]])
    b = cv2.warpAffine(lit, M, (lit.shape[1], lit.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    s.reset_scale()
    res, delta = s.measure(b)
    assert res.ok and abs(delta) < 0.06
    assert np.hypot(*np.subtract(s.focus_spot_px(res)[:2], M @ np.array([*xy, 1]))) < 3


def test_focus_area_scan_saved_and_dropped(lit, tmp_path):
    path = str(tmp_path / 'focus_config.json')
    s = FocusSession(config=load_config(None), config_path=path)
    _fix_off_axis(lit, s)
    assert load_config(path)['focus_spot'] == s.cfg['focus_spot']      # survives a restart
    out = s.run_scan([0, 1, 2, 3], lambda x: None, lambda n: lit, sleep=lambda t: None)
    assert out['n_total'] == 4 and all(abs(p.delta_mm) < 0.03 for p in s.scan_points)
    text = open(s.save_scan(str(tmp_path), 't')[0], encoding='utf-8').read()
    assert 'focus_spot_s_mm' in text
    res, _ = s.measure(lit)
    s.fix_focus(res)                      # a focus by geometry replaces the area
    assert s.cfg['focus_spot'] is None and s.in_spot(res) is None and abs(s.measure(lit)[1]) < 0.01


def test_focus_area_with_search_rectangles(lit):
    '''Fixed on an object with "no fiber" and both rectangles; the fiber is
    brought in afterwards.'''
    s = FocusSession(config=load_config(None))
    full, _ = s.measure(lit)
    (xa, ya), (xb, yb) = full.tips
    x, y = full.cross
    assert s.set_area('template_area', (min(xa, xb) - 90, min(ya, yb) - 120, max(xa, xb) + 90, max(ya, yb) + 90), lit.shape)
    assert s.set_area('glow_area', (x - 150, y - 80, x + 150, y + 80), lit.shape)
    s.cfg['no_fiber'] = True
    res, _ = s.measure(lit)
    assert res.template_ok and not res.ok
    s.glow_start()
    s.glow_update(_spot_frame(lit.shape, full.cross + 60 * full.fiber.e))
    s.glow_fix(res)
    s.cfg['no_fiber'] = False
    res, delta = s.measure(lit)
    assert res.ok and s.in_spot(res) and abs(delta) < 0.05


class TiltedRig:
    '''A fiber with a fork carried by the stage along the direction *stage_deg*
    (in the frame), +x to the right (side = 1) or to the left (-1); *turn_deg*:
    the fiber is turned. *bare*: only the fiber is seen, no fork.'''

    def __init__(self, lit, stage_deg, side=1, turn_deg=0.0, bare=False):
        s = FocusSession(config=load_config(None))
        r, _ = s.measure(lit)
        self.lit, self.x = lit, 0.0
        # a straight fiber instead of the real one, whose glints shift its visible centre by ~1 px
        e = r.fiber.e if r.fiber.e[0] > 0 else -r.fiber.e
        img = lit.copy()
        x_fork = 1280 if bare else 890
        img[620:, :x_fork] = float(np.median(lit[620:800, 100:800]))
        p, q = r.cross - 1500 * e, r.cross + (1500 if bare else (x_fork - r.cross[0]) / e[0]) * e
        cv2.line(img, tuple(int(round(16 * v)) for v in p), tuple(int(round(16 * v)) for v in q), 190., 4,
                 cv2.LINE_AA, 4)
        self.lit = img
        self.c = tuple(float(v) for v in r.cross)
        a = np.radians(stage_deg)
        self.v = side * np.array([np.cos(a), np.sin(a)]) / r.k_mm_per_px     # px per mm
        self.turn = turn_deg

    def move_to(self, x):
        self.x = x

    def grab(self, n=1):
        M = cv2.getRotationMatrix2D(self.c, -self.turn, 1.0)      # + : the right end goes down, away from the lens
        M[:, 2] += self.v * (self.x - 2)
        sh = cv2.warpAffine(self.lit, M, self.lit.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = self.lit.copy()
        out[640:] = sh[640:]
        return out


def _scan(s, rig):
    s.cfg['settle_s'] = 0
    return s.run_scan(s.scan_positions(0, 4, 0.5), rig.move_to, rig.grab, sleep=lambda t: None)


@pytest.mark.parametrize('side', [1, -1])
def test_fiber_angle_to_the_stage(lit, side):
    '''The scan gives the true angle, and the live value follows the fiber when
    it is turned; the angle to the lens plane does not matter.'''
    fiber = FocusSession(config=load_config(None)).measure(lit)[0].fiber.angle_deg()
    s = FocusSession(config=load_config(None))
    out = _scan(s, TiltedRig(lit, stage_deg=fiber - 2.0, side=side))      # the right end is 2 deg farther
    assert out['stage_side'] == side
    assert out['stage_angle_deg'] == pytest.approx(2.0, abs=0.15)
    live = TiltedRig(lit, fiber - 2.0, side, turn_deg=-2.0)
    live.x = 2
    assert s.fiber_vs_stage_deg(s.measure(live.grab())[0]) == pytest.approx(0.0, abs=0.2)
    out = _scan(s, live)                                                  # and a new scan agrees
    assert abs(out['stage_angle_deg']) < 0.15


def test_fiber_angle_side_from_two_scans(lit):
    '''Nothing but the fiber in the frame: the side comes from the second scan.'''
    fiber = FocusSession(config=load_config(None)).measure(lit)[0].fiber.angle_deg()
    s = FocusSession(config=load_config(None))
    rig = TiltedRig(lit, fiber - 2.0, side=-1, bare=True)
    out = _scan(s, rig)
    assert 'stage_side' not in out and out['stage_angle_deg'] == pytest.approx(2.0, abs=0.2)
    assert s.fiber_vs_stage_deg(s.last) is None
    rig.turn = -1.0
    out = _scan(s, rig)
    assert out['stage_side'] == -1 and out['stage_angle_deg'] == pytest.approx(1.0, abs=0.2)
    assert s.fiber_vs_stage_deg(s.last) == pytest.approx(1.0, abs=0.2)


def test_no_stage_no_axis(lit):
    s = FocusSession(config=load_config(None))
    s.cfg['settle_s'] = 0
    out = s.run_scan([0, 1, 2, 3, 4, 5], lambda x: None, lambda n: lit, sleep=lambda t: None, real_motion=False)
    assert s.cfg['stage_axis'] is None and 'stage_angle_deg' not in out
