'''Tests for im_classes/GapMeasure.py on frames from the setup (08.12.2026).

Run from the repository root:  python -m pytest tests
'''
import os
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from im_classes import GapMeasure as G  # noqa: E402

DATA = os.path.join(ROOT, 'tests', 'data')


def load(name):
    img = cv2.imread(os.path.join(DATA, name))
    assert img is not None, name
    return img


def shifted(gray, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


@pytest.fixture(scope='module')
def lit():
    return G.to_gray(load('lit_template_dark_bg.jpg'))


@pytest.fixture(scope='module')
def ref(lit):
    r = G.measure(lit)
    assert r.ok, r.reason
    return r


def test_geometry_found(ref):
    # two prong tips near the frame edges, fiber at the bottom
    (x1, y1), (x2, y2) = ref.tips
    assert x1 < 100 and 300 < y1 < 400
    assert x2 > 1150 and 200 < y2 < 300
    assert abs(ref.fiber.angle_deg() - (-7.8)) < 0.5
    assert ref.fiber.resid_px < 0.5
    # scale from the 33 mm prong separation: ~28 um/px
    assert 0.026 < ref.k_mm_per_px < 0.030
    # lens axis hits the fiber near (670, 894)
    assert np.hypot(*(ref.cross - np.array([670, 894]))) < 5
    # focal distance close to the 22.1 mm back focal length (template drops add ~0.7 mm)
    assert 20.5 < ref.d_mm < 22.5


@pytest.mark.parametrize('dx,dy', [(0, 0.25), (0, 0.5), (0.37, 0.61), (1.3, -0.8), (3, 2)])
def test_translation_invariance(lit, ref, dx, dy):
    r = G.measure(shifted(lit, dx, dy))
    assert r.ok
    assert abs(r.d_mm - ref.d_mm) < 0.012  # 12 um, tolerance is 50 um


def test_noise_repeatability(lit):
    rng = np.random.default_rng(1)
    ds = [G.measure(lit + rng.normal(0, 3, lit.shape).astype(np.float32)).d_mm for _ in range(8)]
    assert np.std(ds) < 0.006   # < 6 um


@pytest.mark.parametrize('px', [1.0, 2.0, 5.0])
def test_lens_move_is_seen(lit, ref, px):
    '''Move only the template (upper part of the frame) away from the fiber.'''
    g = lit.copy()
    g[:500] = shifted(lit, 0, -px)[:500]
    r = G.measure(g)
    expected = px * abs(ref.axis[1]) * ref.k_mm_per_px
    assert abs((r.d_mm - ref.d_mm) - expected) < 0.2 * expected + 0.005


def test_tracking_with_hint(lit, ref):
    r = G.measure(shifted(lit, 0.5, 0.5), hint=ref.fiber)
    assert r.ok and abs(r.d_mm - ref.d_mm) < 0.012


def test_no_template_on_pink_background():
    r = G.measure(load('lit_template_pink_bg.jpg'))
    assert not r.ok
    assert r.fiber is not None           # the fiber is still found
    assert 'prong' in r.reason


@pytest.mark.parametrize('name', ['glow_1.jpg', 'glow_2.jpg', 'glow_3.jpg'])
def test_glow_spot_at_lens_axis(ref, name):
    gl = G.glow_metric(load(name), ref.fiber, ref_point=ref.cross)
    assert gl.ok and not gl.saturated
    assert gl.G > 500
    # the spot is where the template predicts the lens axis (within 0.1 mm)
    assert abs(gl.s_px * ref.k_mm_per_px) < 0.1


def test_glow_ordering(ref):
    Gs = [G.glow_metric(load(n), ref.fiber).G for n in ('glow_1.jpg', 'glow_2.jpg', 'glow_3.jpg')]
    assert Gs[2] > Gs[0] > Gs[1]


def test_scan_summary():
    xs = np.linspace(0, 10, 21)
    deltas = 0.02 + 0.003 * xs          # 20 um offset + 3 mrad tilt
    s = G.scan_summary(xs, deltas, 0.05)
    assert s['n'] == 21
    assert abs(s['R'] - 0.03) < 1e-9
    assert abs(s['lens_shift'] - 0.035) < 1e-9
    assert abs(s['tilt_mrad'] - 3.0) < 0.01
    assert s['bow'] < 1e-9
    assert s['in_tol'] is False or s['max_abs'] <= 0.05
    big = G.scan_summary(xs, 0.02 * xs, 0.05)
    assert not big['fits_one_position']


def test_overlay_runs(ref):
    img = G.draw_overlay(load('lit_template_dark_bg.jpg'), ref, tol_ok=True)
    assert img.shape == (1024, 1280, 3)


def test_glow_far_from_fiber_line(ref):
    '''The fiber line from a lit frame may be off (camera moved): the spot is
    still found and G > 0.'''
    img = load('glow_3.jpg')
    shifted = np.roll(img, 120, axis=0)
    gl = G.glow_metric(shifted, ref.fiber, ref_point=ref.cross)
    assert gl.ok and gl.G > 0
    assert gl.dist_px > 60


def test_glow_without_fiber():
    img = np.full((200, 300), 4, np.float32)
    img[100:104, 150:156] = 250
    img[10, 10] = 255  # hot pixel must not win
    gl = G.glow_metric(img)
    assert gl.ok and abs(gl.x - 152.5) < 1 and abs(gl.y - 101.5) < 1


def test_dim_prongs_below_bright_saddle():
    '''Dim prongs separated by a dark seam from an over-exposed template body
    (setup of 2026-12-08): both tips are found.'''
    img = np.full((1024, 1280), 18, np.float32)
    img[:200] = 235                      # over-exposed template body
    img[200:240] = 6                     # dark seam (mount edge)
    for cx in (60, 1220):                # dim prongs hanging below the seam
        yy, xx = np.mgrid[0:1024, 0:1280]
        img[(np.abs(xx - cx) < 45) & (yy >= 240) & (yy < 330)] = 110
        img[((xx - cx) ** 2 + (yy - 330) ** 2) < 45 ** 2] = 110
    img[900:904, :] = 70                 # fiber, horizontal
    e = np.array([1.0, 0.0])
    f = G.FiberLine(c=np.array([640.0, 901.5]), e=e)
    tips, info = G.find_tips(img, f)
    assert len(tips) == 2
    for (x, y), cx in zip(sorted(tips), (60, 1220)):
        assert abs(x - cx) < 3 and abs(y - 375) < 3


def _template_frame(prong_half_base, tip_rows=(380, 380), centers=(60, 1220), tilt=0.0,
                    body=True, prong_len=150):
    '''Synthetic lit frame: bright template body (optional, tilted) with two
    triangular prongs pointing down to a horizontal fiber.'''
    h, w = 1024, 1280
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w), 18, np.float32)
    edge = 200 + tilt * (xx - w / 2)
    if body:
        img[yy < edge] = 200
    for cx, tip in zip(centers, tip_rows):
        base = tip - prong_len
        # triangle: half width falls linearly from prong_half_base at the base to 0 at the tip
        half = prong_half_base * (tip - yy) / prong_len
        tri = (yy >= base - 60) & (yy <= tip) & (np.abs(xx - cx) <= np.where(yy < base, prong_half_base, half))
        img[tri] = 200
    img[900:904, :] = 70
    f = G.FiberLine(c=np.array([640.0, 901.5]), e=np.array([1.0, 0.0]))
    return img, f


@pytest.mark.parametrize('half_base,length', [(27, 54), (60, 100), (120, 150), (200, 220)])
def test_prongs_any_size(half_base, length):
    '''Triangles from the old size (1.5 x 1.5 mm, 54 px) to ~11 mm wide at the
    base: wider than the old 300 px baseline window and at the frame edges.'''
    img, f = _template_frame(half_base, centers=(40, 1240), prong_len=length)
    tips, info = G.find_tips(img, f)
    assert len(tips) == 2, info
    for (x, y), cx in zip(sorted(tips), (40, 1240)):
        assert abs(x - cx) < 3 and abs(y - 380) < 3.5      # a sharp wedge is blunted by the averaging


def test_prongs_tilted_body():
    img, f = _template_frame(80, tip_rows=(380, 410), tilt=0.03)
    tips, info = G.find_tips(img, f)
    assert len(tips) == 2, info
    (x1, y1), (x2, y2) = sorted(tips)
    assert abs(x1 - 60) < 3 and abs(y1 - 380) < 3 and abs(x2 - 1220) < 3 and abs(y2 - 410) < 3


def test_prongs_without_body():
    '''Only the prongs in the frame, the template body above it.'''
    img, f = _template_frame(60, body=False, centers=(200, 1100))
    tips, info = G.find_tips(img, f)
    assert len(tips) == 2, info


def test_faint_bent_fiber_between_bright_forks():
    '''Frame of 2026-12-23: a faint, slightly bent fiber between two bright
    fork holders. The fork edge used to be taken for the fiber, and the right
    prong was then searched relative to a wrong line.'''
    img = cv2.imread(os.path.join(DATA, 'lit_template_fork_20261223.png'))
    res = G.measure(G.to_gray(img))
    assert res.ok, res.reason
    assert abs(res.fiber.angle_deg() - 2.7) < 1.0
    (x1, y1), (x2, y2) = sorted(res.tips)
    assert abs(x1 - 87) < 4 and abs(y1 - 217) < 4
    assert abs(x2 - 1122) < 4 and abs(y2 - 262) < 4
    assert not any('local fiber fit failed' in w for w in res.warnings)


def test_glow_spot_area():
    '''n_px: area of the spot at half of its peak contrast; independent of
    the brightness scale, grows with the spot size.'''
    yy, xx = np.mgrid[0:300, 0:400].astype(np.float32)

    def spot(sx, sy, amp):
        return 5 + amp * np.exp(-((xx - 200) ** 2 / (2 * sx ** 2) + (yy - 150) ** 2 / (2 * sy ** 2)))
    a = G.glow_metric(spot(4, 2, 100)).n_px
    b = G.glow_metric(spot(4, 2, 200)).n_px           # brighter, same size
    c = G.glow_metric(spot(8, 2, 100)).n_px           # twice longer
    # area at half max of a 2D Gaussian: pi * 2 ln2 * sx * sy
    assert abs(a - np.pi * 2 * np.log(2) * 8) < 6
    assert abs(a - b) <= 2
    assert 1.7 < c / a < 2.3
    # a separate bright speck elsewhere is not counted
    img = spot(4, 2, 100)
    img[20:23, 20:23] = 105
    assert abs(G.glow_metric(img).n_px - a) <= 2


def test_glow_area_real_frames():
    for name in ('glow_1.jpg', 'glow_2.jpg', 'glow_3.jpg'):
        gl = G.glow_metric(G.to_gray(cv2.imread(os.path.join(DATA, name))))
        assert gl.ok and gl.n_px > 0


# -- template without a fiber ----------------------------------------------

FRAMES = ['lit_template_dark_bg.jpg', 'lit_template_fork_20261223.png']


def without_fiber(name):
    '''A real frame with the fiber painted over.'''
    img = load(name)
    f = G.find_fiber(G.to_gray(img))
    a, b = G._line_extent(f.c, f.e, img.shape[:2])
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.line(mask, tuple(int(v) for v in f.c + a * f.e), tuple(int(v) for v in f.c + b * f.e), 255, 17)
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)


def _same_tips(a, b, tol):
    assert len(a) == len(b) == 2
    return all(np.hypot(*np.subtract(p, q)) < tol for p, q in zip(sorted(a), sorted(b)))


@pytest.mark.parametrize('name', FRAMES)
def test_template_without_fiber(name):
    full = G.measure(load(name))
    img = without_fiber(name)
    r = G.measure(img)
    assert not r.ok and r.fiber is None and r.template_ok
    assert _same_tips(r.tips, full.tips, 0.5)
    assert abs(r.k_mm_per_px / full.k_mm_per_px - 1) < 0.001
    assert np.dot(r.axis, full.axis) > 0.9999          # toward the focus, not away
    assert G.draw_overlay(img, r).shape == img.shape


@pytest.mark.parametrize('name', FRAMES)
@pytest.mark.parametrize('kind', ['pin', 'side', 'bright', 'black'])
def test_template_with_objects_near_focus(name, kind):
    full = G.measure(load(name))
    img = without_fiber(name)
    if kind == 'pin':
        cv2.line(img, (640, 1023), (650, 870), (180, 180, 180), 14)
        cv2.circle(img, (650, 860), 14, (230, 230, 230), -1)
    elif kind == 'side':
        cv2.line(img, (0, 700), (640, 850), (200, 200, 200), 10)
    elif kind == 'bright':
        img[840:] = np.random.default_rng(0).integers(120, 250, img[840:].shape)
    else:
        img[600:] = 5
    r = G.measure(img)
    assert r.template_ok and not r.ok
    assert _same_tips(r.tips, full.tips, 5)


def test_template_flipped_camera_not_forks():
    '''The fork holders on the other side are not taken for the prongs.'''
    r = G.measure(without_fiber(FRAMES[1])[::-1].copy())
    assert r.template_ok and r.axis[1] < -0.9
    assert all(y > 700 for _, y in r.tips)


def test_forks_alone_are_not_a_template():
    img = load(FRAMES[1])
    img[:500] = 10
    assert not G.measure(img).template_ok


def _exposed(img, gain, gamma=2.2):
    '''The frame as if exposed *gain* times longer, with clipping.'''
    return np.round(np.clip((img / 255.0) ** gamma * gain, 0, 1) ** (1 / gamma) * 255).astype(np.float32)


def test_tips_do_not_move_with_exposure():
    '''Translucent prongs, normal and over-exposed: the 50 % level moved the
    tip line by 15-25 um here.'''
    for name, gains in (('lit_template_dark_bg.jpg', (0.25, 0.5, 1.5)),
                        ('lit_template_fork_20261223.png', (0.5, 2, 4))):
        img = G.to_gray(cv2.imread(os.path.join(DATA, name)))
        ref = G.measure(img)
        for gain in gains:
            r = G.measure(_exposed(img, gain))
            assert r.ok
            assert abs(r.t_px - ref.t_px) * ref.k_mm_per_px * 1000 < 5, (name, gain)
