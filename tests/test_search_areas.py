'''Search rectangles for the template and the glowing spot, and drawing them with the mouse.'''
import os
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from im_classes import GapMeasure as G  # noqa: E402
from im_classes.FocusSession import FocusSession, load_config  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
# frame: true tips (checked by eye)
TIPS = {'lit_template_dark_bg.jpg': [(26.3, 347.7), (1207.6, 249.5)],
        'lit_template_fork_20261223.png': [(86.9, 217.4), (1121.0, 262.6)],
        'lit_prongs_only_20261228.png': [(155.4, 217.3), (1203.7, 153.6)]}


def load(name):
    return G.to_gray(cv2.imread(os.path.join(DATA, name)))


def error(tips, truth):
    assert len(tips) == 2
    return max(np.hypot(*np.subtract(a, b)) for a, b in zip(sorted(tips), truth))


@pytest.mark.parametrize('name', TIPS)
def test_any_rectangle_around_the_prongs(name):
    img, t = load(name), TIPS[name]
    rng = np.random.default_rng(5)
    top, low = min(p[1] for p in t), max(p[1] for p in t)
    for _ in range(25):
        roi = [rng.integers(0, max(1, int(t[0][0]) - 18)), rng.integers(0, int(top) - 50),
               rng.integers(int(t[1][0]) + 18, 1281), rng.integers(int(low) + 18, 700)]
        r = G.measure(img, dict(template_roi=[int(v) for v in roi], no_fiber=True))
        assert r.template_ok and r.fiber is None, roi
        assert error(r.tips, t) < 3, roi      # translucent prong: the steepest edge is ~2.6 px beyond the marked 50 % level
        assert r.axis[1] > 0.9


def test_cut_prong_is_refused():
    img = load('lit_prongs_only_20261228.png')
    for roi in ((0, 0, 1280, 200), (170, 0, 1280, 300), (0, 0, 1190, 300)):
        r = G.measure(img, dict(template_roi=roi))
        assert not r.template_ok and not r.ok, roi


def glow_frame(shape=(1024, 1280), spot=(700, 850), glare=((40, 900), (1240, 950)), level=5):
    img = np.full(shape, level, np.float32)
    cv2.circle(img, spot, 4, 120, -1)
    for q in glare:
        cv2.circle(img, q, 25, 255, -1)
    return img


def test_glare_outside_the_area_does_not_matter():
    img = glow_frame()
    assert np.hypot(*np.subtract((G.glow_metric(img).x, G.glow_metric(img).y), (700, 850))) > 300
    a = G.glow_metric(img, roi=(600, 750, 800, 950))
    b = G.glow_metric(glow_frame(glare=()), roi=(600, 750, 800, 950))
    assert abs(a.x - 700) < 0.5 and abs(a.y - 850) < 0.5
    assert a.G == b.G and a.n_px == b.n_px and not a.at_edge
    # no spot in the area: none is reported; glare cut by the border is marked
    assert not G.glow_metric(img, roi=(300, 300, 500, 500)).ok
    assert G.glow_metric(img, roi=(600, 700, 1222, 1000)).at_edge


def session(**cfg):
    s = FocusSession(config=load_config(None))
    s.cfg.update(cfg)
    return s


def test_focus_by_glow_with_room_light_on():
    '''The whole way: template, then the spot, with glare and a lit background.'''
    name = 'lit_prongs_only_20261228.png'
    lit = load(name)
    s = session(no_fiber=True)
    assert s.set_area('template_area', (0, 0, 1280, 320), lit.shape)
    assert s.set_area('glow_area', (560, 700, 780, 1000), lit.shape)
    res, _ = s.measure(lit)
    assert res.template_ok
    s.glow_start()
    s.glow_update(lit)                                    # microscope lighting still on
    room = np.clip(lit * 0.45, 0, 255)                    # room light: dimmer, but not dark
    room[700:, 560:780] = 8
    assert G.is_lit(room)
    cv2.circle(room, (668, 860), 4, 200, -1)
    for _ in range(3):
        st, gl = s.glow_update(room)
    assert gl.ok and abs(st.spot[0] - 668) < 1 and abs(st.spot[1] - 860) < 1
    assert st.G_max == pytest.approx(st.G)                # the lit frame does not count
    spot = st.spot
    s.glow_update(lit)                                    # lighting on again
    assert s.glow.spot == spot and s.glow.G_max == st.G_max
    d0, _ = s.glow_fix(s.measure(lit)[0])
    mid = np.mean(TIPS[name], axis=0)
    expect = np.dot(np.subtract(spot, mid), res.axis) * res.k_mm_per_px + 4.7
    assert d0 == pytest.approx(expect, abs=0.05)


def test_new_template_area_drops_a_wrong_template():
    lit = load('lit_prongs_only_20261228.png')
    s = session(no_fiber=True)
    s.measure(lit)
    s.set_area('template_area', (0, 0, 1280, 320), lit.shape)
    assert s.measure(lit)[0].template_ok
    kept = s.last_template
    s.set_area('template_area', (0, 0, 1280, 400), lit.shape)
    assert s.last_template is kept
    s.set_area('template_area', (0, 500, 1280, 900), lit.shape)
    assert s.last_template is None
    assert not s.set_area('glow_area', (5, 5, 8, 8), lit.shape) and s.cfg['glow_area'] is None


def test_draw_rectangle_with_the_mouse():
    pytest.importorskip('PyQt5')
    from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
    from im_classes.AreaPicker import AreaPicker
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(['test'])
    lab = QtWidgets.QLabel()
    lab.setAlignment(QtCore.Qt.AlignCenter)
    lab.resize(700, 512)                                  # picture 640 x 512, 30 px bars at the sides
    lab.setPixmap(QtGui.QPixmap(640, 512))
    lab.show()
    app.processEvents()
    picker, got = AreaPicker(lambda: (1024, 1280)), []
    picker.add(lab)

    def drag(a, b):
        left = QtCore.Qt.LeftButton
        QtTest.QTest.mousePress(lab, left, pos=QtCore.QPoint(*a))
        move = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(*b), QtCore.Qt.NoButton, left,
                                 QtCore.Qt.NoModifier)
        app.sendEvent(lab, move)
        QtTest.QTest.mouseRelease(lab, left, pos=QtCore.QPoint(*b))
    drag((130, 100), (230, 200))
    assert got == []                                      # not asked for
    picker.start(got.append)
    drag((230, 200), (130, 100))                          # any direction
    assert np.allclose(got[0], (200, 200, 400, 400), atol=4)
    picker.start(got.append)
    drag((130, 100), (699, 600))                          # beyond the picture: clipped
    assert np.allclose(got[1], (200, 200, 1280, 1024), atol=4)
    assert not picker.active
