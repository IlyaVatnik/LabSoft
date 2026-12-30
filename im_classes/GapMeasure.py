'''Image processing for the lens-fiber focus module (ImpulseMaker "Фокус" tab).

No Qt and no hardware: every function takes a grayscale frame (numpy array)
and returns plain data, so the module is tested on saved microscope frames.

Geometry (see the ТЗ, sections «Фокусное расстояние и центр линзы» and
«Алгоритм обработки изображения»):

* The fiber is a thin straight line in the frame (bright glint or dark line,
  the sign of contrast may change along the fiber).
* A printed template sits on the lens mount (Thorlabs RSP1/M). Two prongs at
  the optical-axis height stick out toward the fiber, 33 mm apart, their tips
  ``prong_offset_mm`` in front of the smooth face of the mount.
* The lens centre projects to the midpoint M of the two prong tips; the lens
  axis (beam direction) is the normal to the tip line.
* The template is searched for on its own (``find_template``), so its tips,
  the lens axis and the scale are known also without a fiber in the frame
  (e.g. when the focus is adjusted on small heated objects).
* Focal distance d = distance from M along the lens axis to the fiber line,
  converted to mm, plus ``prong_offset_mm + lens_offset_mm`` (flat surface of
  the lens is recessed by ``lens_offset_mm`` = s behind the smooth face).
  It is compared with the back focal length (``bfl_mm``, 22.1 mm).

Main entry points
-----------------
``measure(gray, params, hint=None)``  -> ``MeasureResult``
``find_template(gray, params)``       -> (tips, info), no fiber needed
``glow_metric(gray, fiber=None, ...)``     -> ``GlowResult``
``scan_summary(xs, deltas, tol_mm)``  -> dict
``draw_overlay(frame, result)``       -> BGR image for preview
'''

from dataclasses import dataclass, field
import dataclasses
import math

import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter1d

try:
    import cv2
except ImportError as exc:  # pragma: no cover - depends on environment
    raise ImportError('GapMeasure requires OpenCV: pip install opencv-python-headless') from exc


DEFAULT_PARAMS = dict(
    prong_sep_mm=33.0,      # distance between the two prong tips (template)
    prong_offset_mm=3.0,    # prong tip in front of the smooth face of the mount
    lens_offset_mm=1.7,     # s: flat lens surface behind the smooth face (measured 08.12.2026)
    bfl_mm=22.1,            # back focal length of the lens
    fiber_d_um=125.0,       # fiber diameter for the width-based scale check
    local_half_mm=1.5,      # half-length of the fiber segment used for the local fit
    profile_half_px=12,     # half-length of profiles across the fiber
    bg_blur_px=31,          # box size for background subtraction
    template_side='auto',   # 'auto', 'up', 'down' (side of the fiber where the template is)
    template_polarity='bright',  # 'bright' (white print on dark background), 'dark', 'auto'
    scale_source='tips',    # 'tips', 'fiber', 'manual'
    manual_scale_mm_per_px=None,
    template_roi=None,      # (x0, y0, x1, y1): search for the prongs only there
    no_fiber=False,         # there is no fiber in the frame: do not search for it
)


# --------------------------------------------------------------------------
# data classes

@dataclass
class FiberLine:
    c: np.ndarray            # point on the line (x, y), px
    e: np.ndarray            # unit direction along the fiber
    resid_px: float = float('nan')
    n_valid: int = 0
    n_total: int = 0
    contrast: float = 0.0
    width_px: float = float('nan')

    @property
    def normal(self):
        return np.array([-self.e[1], self.e[0]])

    def distance(self, p):
        '''Signed distance of point p to the line (along ``normal``).'''
        return float(np.dot(np.asarray(p, float) - self.c, self.normal))

    def angle_deg(self):
        return math.degrees(math.atan2(self.e[1], self.e[0]))


@dataclass
class MeasureResult:
    ok: bool = False
    reason: str = ''
    fiber: FiberLine = None
    tips: list = field(default_factory=list)       # [(x, y), (x, y)], left to right along the fiber
    mid: np.ndarray = None                          # projection of the lens centre
    axis: np.ndarray = None                         # unit vector from mid toward the fiber
    cross: np.ndarray = None                        # lens axis ∩ fiber line, px
    t_px: float = float('nan')                      # |mid -> cross|, px
    t_spot_px: float = float('nan')                 # tip line -> fiber along the axis at the focus spot, px
    k_mm_per_px: float = float('nan')               # scale used
    k_tips: float = float('nan')                    # scale from the prong separation
    k_fiber: float = float('nan')                   # scale from the apparent fiber width
    d_mm: float = float('nan')                      # focal distance from the flat lens surface
    fiber_vs_lens_deg: float = float('nan')         # fiber direction vs lens plane
    warnings: list = field(default_factory=list)

    @property
    def template_ok(self):
        '''Lens axis and scale are known (with or without a fiber).'''
        return self.mid is not None and self.axis is not None and bool(np.isfinite(self.k_mm_per_px))


@dataclass
class GlowResult:
    ok: bool = False
    G: float = 0.0              # integrated brightness of the spot above background
    peak: float = 0.0           # brightest raw value in the spot
    x: float = float('nan')
    y: float = float('nan')
    s_px: float = float('nan')  # position along the fiber relative to the reference point, px
    dist_px: float = float('nan')  # distance of the spot from the fiber line, px
    t_px: float = float('nan')  # distance of the spot from the tip line along the lens axis, px
    saturated: bool = False
    n_px: int = 0               # pixels of the spot above area_level of its peak contrast
    at_edge: bool = False       # at the border of the search rectangle: may be a part of something outside


# --------------------------------------------------------------------------
# helpers

def to_gray(frame):
    '''uint8/float BGR or gray -> float32 gray.'''
    a = np.asarray(frame)
    if a.ndim == 3:
        a = cv2.cvtColor(a.astype(np.uint8) if a.dtype != np.uint8 else a, cv2.COLOR_BGR2GRAY)
    return a.astype(np.float32)


def _background(gray, size):
    size = int(size) | 1
    return cv2.blur(gray, (size, size))


def bright_objects_mask(gray, margin_px=15):
    '''Large bright objects (the fork, foil) plus a margin. The fiber next to
    them is lit by their reflections and shows side glints that shift its
    apparent position, so profiles there are not used for the fiber.'''
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    opened = cv2.morphologyEx(g8, cv2.MORPH_OPEN, k)   # thin fiber removed
    med = float(np.median(g8))
    hi = float(np.percentile(g8, 99.5))
    thr = max(40.0, med + 0.35 * (hi - med))
    mask = (opened > thr).astype(np.uint8)
    if margin_px > 0:
        d = 2 * int(margin_px) + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    return mask.astype(bool)


def _subpixel_peak(arr, i):
    if 0 < i < len(arr) - 1:
        a, b, c = arr[i - 1], arr[i], arr[i + 1]
        den = a - 2 * b + c
        if den != 0:
            return i + 0.5 * (a - c) / den
    return float(i)


def _robust_line(t, o, w=None, n_iter=4):
    '''Fit o = a + b t, dropping outliers > 3 sigma. Returns (a, b, mask, std).'''
    mask = np.isfinite(o)
    a = b = 0.0
    std = float('nan')
    for _ in range(n_iter):
        if mask.sum() < 3:
            return a, b, mask, std
        b, a = np.polyfit(t[mask], o[mask], 1)
        r = o - (a + b * t)
        std = float(np.std(r[mask]))
        new = np.isfinite(o) & (np.abs(r) <= 3 * std + 0.3)
        if np.array_equal(new, mask):
            break
        mask = new
    return a, b, mask, std


# --------------------------------------------------------------------------
# fiber

def _fit_fiber_along(dev, c, e, t_range, half, step=2.0, fix_direction=False, exclude=None):
    '''Sample profiles across the line (c, e) for t in t_range, refit the line.'''
    n = np.array([-e[1], e[0]])
    ts = np.arange(t_range[0], t_range[1], step)
    offs = np.arange(-half, half + 1, 1.0)
    pts = c[None, None, :] + ts[:, None, None] * e[None, None, :] + offs[None, :, None] * n[None, None, :]
    h, w = dev.shape
    inside = ((pts[..., 0] >= 0) & (pts[..., 0] <= w - 1) & (pts[..., 1] >= 0) & (pts[..., 1] <= h - 1)).all(1)
    if exclude is not None:
        ctr = c[None, :] + ts[:, None] * e[None, :]
        xi = np.clip(np.round(ctr[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(ctr[:, 1]).astype(int), 0, h - 1)
        inside &= ~exclude[yi, xi]
    prof = map_coordinates(dev, [pts[..., 1].ravel(), pts[..., 0].ravel()], order=1, mode='nearest')
    prof = prof.reshape(len(ts), len(offs))
    # smooth across and along the fiber before taking |.|: a 2-4 px wide
    # fiber in a compressed frame has pixel-scale bright/dark artefacts
    prof = gaussian_filter1d(prof, 1.5, axis=1)
    prof = gaussian_filter1d(prof, 1.5, axis=0)
    prof = np.abs(prof)
    o = np.full(len(ts), np.nan)
    amp = np.zeros(len(ts))
    for i in range(len(ts)):
        if not inside[i]:
            continue
        p = prof[i]
        j = int(np.argmax(p))
        tails = np.concatenate([p[:3], p[-3:]])
        # noise from the profile outside the peak: for a short profile and a
        # wide (defocused) fiber the peak would inflate it
        rest = np.concatenate([p[:max(0, j - 4)], p[j + 5:]])
        if len(rest) < 6:
            rest = p
        noise = np.median(np.abs(rest - np.median(rest))) * 1.4826 + 1e-3
        base = np.median(tails)
        if 4 <= j <= len(p) - 5 and p[j] - base > 4 * noise:
            # centre of mass of the peak: unlike a parabola it does not lock
            # to whole pixels when the fiber is only 2-4 px wide
            win = slice(j - 4, j + 5)
            wts = np.clip(p[win] - base - 0.25 * (p[j] - base), 0, None)
            o[i] = offs[0] + float((np.arange(j - 4, j + 5) * wts).sum() / wts.sum())
            amp[i] = p[j] - base
    if fix_direction:
        mask = np.isfinite(o)
        a, b, std = 0.0, 0.0, float('nan')
        for _ in range(4):
            if mask.sum() < 3:
                return None
            a = float(np.median(o[mask]))
            r = o - a
            std = float(np.std(r[mask]))
            new_mask = np.isfinite(o) & (np.abs(r) <= 3 * std + 0.3)
            if np.array_equal(new_mask, mask):
                break
            mask = new_mask
        a = float(np.mean(o[mask]))
    else:
        a, b, mask, std = _robust_line(ts, o)
    if mask.sum() < 3:
        return None
    # new line: points c + t e + (a + b t) n
    p0 = c + ts[0] * e + (a + b * ts[0]) * n
    p1 = c + ts[-1] * e + (a + b * ts[-1]) * n
    e_new = (p1 - p0) / np.linalg.norm(p1 - p0)
    c_new = c + (a) * n  # point at t = 0 shifted onto the fitted line
    # width: FWHM of the mean aligned profile
    width = float('nan')
    good = np.where(mask)[0]
    if len(good) >= 5:
        sh = []
        for i in good:
            sh.append(np.interp(offs, offs - (o[i] - 0.0), prof[i]))
        mp = np.mean(sh, axis=0)
        base = np.median(np.concatenate([mp[:3], mp[-3:]]))
        top = mp.max()
        above = np.where(mp - base >= 0.5 * (top - base))[0]
        if len(above):
            width = float(above[-1] - above[0] + 1)
    return FiberLine(c=c_new, e=e_new, resid_px=std, n_valid=int(mask.sum()),
                     n_total=int(inside.sum()), contrast=float(np.median(amp[mask])) if mask.any() else 0.0,
                     width_px=width)


def _line_extent(c, e, shape):
    '''t-range of the line (c, e) inside the frame.'''
    h, w = shape
    ts = []
    for k, lim in ((0, w - 1), (1, h - 1)):
        if abs(e[k]) > 1e-9:
            ts += [(0 - c[k]) / e[k], (lim - c[k]) / e[k]]
    ts = sorted(ts)
    if len(ts) == 2:
        return ts[0], ts[1]
    return ts[1], ts[2]  # middle two intersections bound the inside segment


def fit_fiber(gray, c, e, params=None, t_range=None, fix_direction=False, exclude=None):
    '''Refine a fiber line near (c, e). Returns FiberLine or None.'''
    p = dict(DEFAULT_PARAMS, **(params or {}))
    dev = gray - _background(gray, p['bg_blur_px'])
    c = np.asarray(c, float)
    e = np.asarray(e, float) / np.linalg.norm(e)
    if e[0] < 0 or (e[0] == 0 and e[1] < 0):
        e = -e
    if t_range is None:
        t_range = _line_extent(c, e, gray.shape)
    line = None
    half = p['profile_half_px']
    for _ in range(3):
        new = _fit_fiber_along(dev, c, e, t_range, half, fix_direction=fix_direction, exclude=exclude)
        if new is None:
            break
        # keep the same parametrisation origin: project old c onto the new line
        shift = np.dot(c - new.c, new.e)
        c = new.c + shift * new.e
        e = new.e
        line = FiberLine(c=c, e=e, resid_px=new.resid_px, n_valid=new.n_valid,
                         n_total=new.n_total, contrast=new.contrast, width_px=new.width_px)
        half = max(9, int(round(half * 0.75)))
    return line


def fiber_candidates(gray, max_candidates=8, low=False):
    '''Long thin straight structures (Hough on top-hat/black-hat), longest first.

    low=False: thresholds at high percentiles of the ridge image. low=True:
    thresholds set by its noise -- bright textured objects in the frame (the
    fork, the foil) push the percentiles up, and a faint fiber shows up only
    there (slower: more pixels go to Hough).'''
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    ridge = np.maximum(cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, k),
                       cv2.morphologyEx(g8, cv2.MORPH_BLACKHAT, k)).astype(np.float32)
    h, w = gray.shape
    med = float(np.median(ridge))
    mad = float(np.median(np.abs(ridge - med))) + 0.5
    if not low:
        thresholds = [max(6.0, float(np.percentile(ridge, q))) for q in (99.5, 99.0, 98.0)]
    else:
        thresholds = [max(6.0, med + 8 * mad), max(6.0, med + 5 * mad)]
    out = []
    for thr in sorted(set(thresholds), reverse=True):
        mask = (ridge > thr).astype(np.uint8) * 255
        lines = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=60,
                                minLineLength=int(0.2 * max(h, w)), maxLineGap=25)
        if lines is None:
            continue
        L = lines.reshape(-1, 4).astype(float)
        lens = np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1])
        n_here = 0
        for i in np.argsort(-lens):
            x0, y0, x1, y1 = L[i]
            c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            e = np.array([x1 - x0, y1 - y0]) / lens[i]
            # skip near-duplicates
            if any(abs(np.dot(c - cc, np.array([-ee[1], ee[0]]))) < 8 and abs(np.dot(e, ee)) > 0.995
                   for cc, ee in out):
                continue
            out.append((c, e))
            n_here += 1
            if n_here >= max_candidates:
                break
    return out


def find_fiber(gray, params=None, hint=None):
    '''Find the fiber line. *hint* = previous FiberLine (tracked first).'''
    p = dict(DEFAULT_PARAMS, **(params or {}))
    if hint is not None:
        line = fit_fiber(gray, hint.c, hint.e, p)
        if line is not None and line.n_valid >= 0.5 * max(1, line.n_total) and line.resid_px < 3.0:
            return line
    best, best_score = None, -1.0
    cands = fiber_candidates(gray)
    tried_low = False
    while True:
        best, best_score = _best_fiber(gray, cands, p)
        if best is not None or tried_low:
            return best
        cands = fiber_candidates(gray, low=True)
        tried_low = True


def _best_fiber(gray, cands, p):
    best, best_score = None, -1.0
    for c, e in cands:
        line = fit_fiber(gray, c, e, p)
        if line is None or not np.isfinite(line.resid_px):
            continue
        # a fiber is seen along most of its length; an edge of the fork or a
        # scratch fits only over a short piece
        if line.n_valid < 0.4 * max(1, line.n_total):
            continue
        thin = 1.0 if not np.isfinite(line.width_px) else 1.0 / max(1.0, line.width_px / 6.0)
        score = line.n_valid * line.contrast * thin / (0.2 + line.resid_px)
        if score > best_score:
            best, best_score = line, score
    return best, best_score


# --------------------------------------------------------------------------
# template prongs

def _template_side(gray, fiber, p):
    '''+1 if the template is on the +normal side of the fiber, -1 otherwise.'''
    side = p.get('template_side', 'auto')
    if side in ('up', 'down'):
        # image 'up' = smaller y
        return 1 if (fiber.normal[1] < 0) == (side == 'up') else -1
    if side in ('left', 'right'):
        return 1 if (fiber.normal[0] < 0) == (side == 'left') else -1
    # auto: the template (lens) is on the side with the larger part of the frame
    h, w = gray.shape
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    d = [fiber.distance(q) for q in corners]
    return 1 if max(d) > -min(d) else -1


def _tip_subpixel(rot, front, i, thr, sign, half_cols=80, depth_px=6.0, area_depth_px=8.0):
    '''Sub-pixel tip of a prong in the rotated frame (fiber below, rows grow
    toward the fiber). Per column, the 50 % crossing of the edge is found by
    linear interpolation; y of the tip is the vertex of a parabola fitted to
    the front edge near its extreme, x is the centroid of the prong area
    within area_depth_px of its end.'''
    h, w = rot.shape
    cols = np.arange(max(1, i - half_cols), min(w - 1, i + half_cols + 1))
    edges = np.full(len(cols), np.nan)
    for j, col in enumerate(cols):
        if not np.isfinite(front[col]):
            continue
        prof = sign * (rot[:, col - 1:col + 2].mean(1) - thr)
        r0 = int(front[col])
        for k in range(min(h - 2, r0 + 3), max(0, r0 - 8), -1):
            if prof[k] >= 0 > prof[k + 1]:
                edges[j] = k + prof[k] / (prof[k] - prof[k + 1])
                break
    ok = np.isfinite(edges)
    if ok.sum() < 3:
        return None
    emax = np.nanmax(edges)
    # y: vertex of a parabola through the edge near its extreme
    sel = ok & (edges >= emax - depth_px)
    x, y = cols[sel].astype(float), edges[sel]
    y_tip = None
    if sel.sum() >= 5:
        c2, c1, c0 = np.polyfit(x - x.mean(), y, 2)
        if c2 < -1e-3:
            xv = -c1 / (2 * c2)
            if abs(xv) <= (x.max() - x.min()) / 2 + 1:
                y_tip = float(c0 - c1 * c1 / (4 * c2))
    if y_tip is None:
        y_tip = float(edges[ok & (edges >= emax - 1.5)].mean())
    # x: centroid of the prong area within area_depth_px of its end. The
    # extreme point of a rounded or blunt prong is ill-defined along the
    # fiber (it jitters by ~1 px), the area centroid averages many columns.
    # For an asymmetric prong it is off its extreme point by a constant,
    # which does not change delta.
    wts = np.where(ok, np.clip(edges - (emax - area_depth_px), 0, None), 0.0)
    if wts.sum() <= 0:
        return None
    x_tip = float((cols * wts).sum() / wts.sum())
    return x_tip, y_tip


def _tip_steepest(rot, front, i, sign, y0, half_cols=80, depth_px=6.0):
    '''y of the tip near y0 from the steepest place of the edge, or None.

    The edge of a translucent prong fades out over several px, so a level (50 %
    of the brightness) moves outward by 1-2 px when the frame gets brighter
    and the prong saturates. The place of the steepest fall does not move.
    Per column it is the outermost fall of at least 35 % of the strongest
    one (glints and seams inside the prong are farther in).'''
    h, w = rot.shape
    cols = np.arange(max(1, i - half_cols), min(w - 1, i + half_cols + 1))
    edges = np.full(len(cols), np.nan)
    for j, col in enumerate(cols):
        if not np.isfinite(front[col]):
            continue
        r0 = int(front[col])
        a, b = max(0, r0 - 14), min(h - 1, r0 + 9)
        prof = rot[a:b, col - 1:col + 2].mean(1)
        if len(prof) < 12 or prof.min() < 0:        # outside the frame
            continue
        fall = -sign * np.diff(gaussian_filter1d(prof, 1.0))
        peaks = np.where((fall[1:-1] >= fall[:-2]) & (fall[1:-1] > fall[2:]) & (fall[1:-1] > 0))[0] + 1
        if len(peaks):
            k = peaks[fall[peaks] >= 0.35 * fall[peaks].max()][-1]
            edges[j] = a + _subpixel_peak(fall, k) + 0.5
    edges[np.abs(edges - y0) > 14] = np.nan
    ok = np.isfinite(edges)
    if ok.sum() < 7:
        return None
    med = np.full(len(edges), np.nan)       # outline without single glints
    for j in range(len(edges)):
        part = edges[max(0, j - 3):j + 4]
        part = part[np.isfinite(part)]
        if len(part) >= 3:
            med[j] = np.median(part)
    if not np.isfinite(med).any():
        return None
    sel = ok & np.isfinite(med)
    sel[sel] = (med[sel] >= np.nanmax(med) - depth_px) & (np.abs(edges[sel] - med[sel]) < 2)
    if sel.sum() < 7:
        return None
    x, y = cols[sel].astype(float), edges[sel]
    x -= x.mean()
    m = np.ones(len(x), bool)
    for _ in range(3):
        c = np.polyfit(x[m], y[m], 2)
        r = y - np.polyval(c, x)
        m = np.abs(r) < max(0.5, 2.5 * float(np.std(r[m])))
        if m.sum() < 5:
            return None
    if c[0] < -1e-3:
        xv = -c[1] / (2 * c[0])
        if abs(xv) <= np.ptp(x) / 2 + 1:
            return float(np.polyval(c, xv))
    return float(np.median(y))


def find_tips(gray, fiber, params=None):
    '''Find the prong tips of the template. Returns (tips, info).

    The frame is rotated so that the fiber is horizontal and the template is
    above it. The template is the foreground component attached to the far
    (top) edge; its front toward the fiber, per column, gives a profile whose
    two strongest protrusions are the prongs.
    '''
    p = dict(DEFAULT_PARAMS, **(params or {}))
    info = {}
    sgn = _template_side(gray, fiber, p)
    # rotation: fiber direction -> +x, template side -> -y (up)
    ang = math.degrees(math.atan2(fiber.e[1], fiber.e[0]))
    h0, w0 = gray.shape
    cx, cy = fiber.c
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), ang, 1.0)
    # expand the canvas so that no part of the frame is cut off by the rotation
    corners = np.array([[0, 0, 1], [w0 - 1, 0, 1], [0, h0 - 1, 1], [w0 - 1, h0 - 1, 1]], float)
    rc = corners @ M.T
    M[:, 2] -= rc.min(0)
    w = int(math.ceil(np.ptp(rc[:, 0]))) + 1
    h = int(math.ceil(np.ptp(rc[:, 1]))) + 1
    rot = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    valid = cv2.warpAffine(np.ones_like(gray), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0.5
    cx, cy = M @ np.array([fiber.c[0], fiber.c[1], 1.0])
    # after rotation the fiber is the row y = cy; is the template above (y < cy)?
    toward = sgn * fiber.normal
    test = M @ np.array([fiber.c[0] + 50 * toward[0], fiber.c[1] + 50 * toward[1], 1.0])
    template_above = test[1] < cy
    if not template_above:
        rot = rot[::-1]
        valid = valid[::-1]
        fiber_row = h - 1 - cy
    else:
        fiber_row = cy
    fiber_row = int(round(fiber_row))
    info['flip'] = not template_above

    # background level: band between template and fiber, and foreground mask
    band = rot[max(0, fiber_row - int(0.45 * fiber_row)):max(1, fiber_row - 20)]
    vband = valid[max(0, fiber_row - int(0.45 * fiber_row)):max(1, fiber_row - 20)]
    vals = band[vband]
    if vals.size < 100:
        return [], dict(info, reason='no background band')
    bg = float(np.median(vals))
    mad = float(np.median(np.abs(vals - bg))) * 1.4826 + 1.0
    hi = float(np.percentile(rot[valid & (np.arange(h)[:, None] < fiber_row - 20)], p.get('hi_pct', 99.5)))
    lo = float(np.percentile(rot[valid & (np.arange(h)[:, None] < fiber_row - 20)], 0.5))
    contrast_up, contrast_dn = hi - bg, bg - lo
    pol = p.get('template_polarity', 'bright')
    if pol == 'bright':
        contrast_dn = -1.0
    elif pol == 'dark':
        contrast_up = -1.0
    if max(contrast_up, contrast_dn) < max(25.0, 6 * mad):
        return [], dict(info, reason='template not contrasted against background', bg=bg)
    # a low threshold keeps the template connected (printed legs are less
    # bright than the saddle); the tip edge is located at the 50 % level
    # The threshold is low on purpose: the prongs may be much dimmer than
    # other parts of the template (e.g. an over-exposed saddle). The tip edge
    # itself is located later at 50 % of the *local* contrast of each prong.
    floor = max(20.0, 6 * mad)
    if contrast_up >= contrast_dn:
        fg = rot > bg + max(floor, 0.12 * contrast_up)
        thr = bg + 0.5 * contrast_up
        sign = 1.0
    else:
        fg = (rot < bg - max(floor, 0.12 * contrast_dn)) & valid
        thr = bg - 0.5 * contrast_dn
        sign = -1.0
    fg[fiber_row - 15:] = False                       # ignore the fiber and below
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    # the template (and its prongs, which may be separated from the rest of
    # it by a dark seam) lies in the far part of the frame; the fork and dirt
    # stay near the fiber
    far_row = int(np.argmax(valid.any(1)))            # first row with image data
    reach = fiber_row - far_row
    top_labels = set(i for i in range(1, n)
                     if st[i, cv2.CC_STAT_TOP] <= fiber_row - 0.6 * reach
                     and st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] <= fiber_row - 0.25 * reach
                     and st[i, cv2.CC_STAT_AREA] > 60)
    if not top_labels:
        return [], dict(info, reason='no template component far from the fiber', bg=bg)
    tmpl = np.isin(lab, list(top_labels))
    # attach small pieces separated from the template by a thin seam
    # (e.g. a drop at the very end of a printed prong)
    for _ in range(3):
        grown = cv2.dilate(tmpl.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        touching = set(np.unique(lab[grown & (lab > 0)])) - top_labels
        touching = {i for i in touching if st[i, cv2.CC_STAT_AREA] >= 20}
        if not touching:
            break
        top_labels |= touching
        tmpl = np.isin(lab, list(top_labels))
    rows = np.arange(h)[:, None]
    front = np.where(tmpl, rows, -1).max(0).astype(float)    # lowest template row per column
    front[front < 0] = np.nan
    info.update(bg=bg, thr=thr, sign=sign)
    cols = np.where(np.isfinite(front))[0]
    if cols.size < 10:
        return [], dict(info, reason='template front not found')
    # protrusions: front minus the edge of the template body. The body edge
    # is a straight line (possibly tilted) fitted robustly to the columns that
    # do not stick out, so the prongs may be of any width, also at the frame
    # edge, as long as together they take less than about half of the front.
    # columns with image but no template (body above the frame, only the
    # prongs visible) count as the top of the template front
    prot = np.full(w, -1e9)
    vc = np.where(valid.any(0))[0]
    vc = vc[(vc > 0) & (vc < w - 1)]
    xc = vc.astype(float)
    yc = np.where(np.isfinite(front[vc]), front[vc], np.nanmin(front))
    keep = np.ones(len(vc), bool)
    a, b = 0.0, float(np.median(yc))
    for _ in range(8):
        if keep.sum() >= 2 and np.ptp(xc[keep]) > 0:
            a, b = np.polyfit(xc[keep], yc[keep], 1)
        else:
            a, b = 0.0, float(np.median(yc[keep])) if keep.any() else b
        r = yc - (a * xc + b)
        new = r <= np.median(r[keep]) + 3.0
        if np.array_equal(new, keep):
            break
        keep = new
    prot[vc] = yc - (a * xc + b)
    prot[~np.isfinite(front)] = -1e9
    peaks = []
    work = prot.copy()
    zones = p.get('tip_zones')      # one prong in each: parts (from, to) of the width
    for q in range(2):
        if zones is not None:
            work = np.full(w, -1e9)
            xa, xb = int(zones[q][0] * w), int(zones[q][1] * w)
            work[xa:xb] = prot[xa:xb]
        i = int(np.argmax(work))
        if work[i] < 8:          # prongs must stick out at least 8 px
            break
        peaks.append(i)
        work[max(0, i - int(0.25 * w)):i + int(0.25 * w)] = -1e9
    if len(peaks) < 1:
        return [], dict(info, reason='prongs not found')
    tips_rot = []
    near_edge = []
    vcols = np.where(valid.any(0))[0]
    for i in sorted(peaks):
        # local level of this prong: its own brightness near the tip
        r0 = int(front[i])
        win = rot[max(0, r0 - 60):r0 + 1, max(0, i - 30):i + 31]
        wm = tmpl[max(0, r0 - 60):r0 + 1, max(0, i - 30):i + 31]
        local_thr = thr
        if wm.sum() >= 10:
            level = float(np.percentile(win[wm], 90 if sign > 0 else 10))
            local_thr = bg + 0.5 * (level - bg)
        tip = _tip_subpixel(rot, front, i, local_thr, sign)
        if tip is not None:
            y = _tip_steepest(rot, front, i, sign, tip[1])
            if y is not None:
                tip = (tip[0], y)
            tips_rot.append(tip)
            # a prong cut by the frame edge gives a biased tip
            rowv = np.where(valid[int(round(tip[1]))])[0] if 0 <= int(round(tip[1])) < h else vcols
            if rowv.size and min(tip[0] - rowv[0], rowv[-1] - tip[0]) < 25:
                near_edge.append(len(tips_rot) - 1)
    info['near_edge'] = near_edge
    # back to image coordinates
    Minv = cv2.invertAffineTransform(M)
    tips = []
    for x, y in tips_rot:
        if info['flip']:
            y = h - 1 - y
        q = Minv @ np.array([x, y, 1.0])
        tips.append((float(q[0]), float(q[1])))
    info['coverage'] = cols.size / float(max(1, len(vc)))     # part of the front taken by the template
    info['protrusion_px'] = [float(prot[i]) for i in sorted(peaks)]
    # how far the front falls back beside each tip, on the side where it falls
    # less: large for a prong, small for a bend of the template body
    info['drop_px'] = []
    d = int(0.07 * w)
    for i in sorted(peaks):
        sides = [prot[i] - max(float(prot[j]), 0.0) for j in (i - d, i + d) if vc[0] <= j <= vc[-1]]
        info['drop_px'].append(float(min(sides)) if sides else 0.0)
    return tips, info


def _nominal_fiber_px(sep_px, p):
    '''Tip line -> focus (a fiber at d = bfl), px, scale from the prongs.'''
    gap_mm = p['bfl_mm'] - p['prong_offset_mm'] - p['lens_offset_mm']
    return max(50.0, gap_mm * sep_px / p['prong_sep_mm'])


def clip_roi(roi, shape, min_px=20):
    '''(x0, y0, x1, y1) as ints inside the frame, or None if nothing usable is left.'''
    if roi is None or len(roi) != 4:
        return None
    h, w = shape[:2]
    x0, x1 = sorted((int(round(roi[0])), int(round(roi[2]))))
    y0, y1 = sorted((int(round(roi[1])), int(round(roi[3]))))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    return (x0, y0, x1, y1) if x1 - x0 >= min_px and y1 - y0 >= min_px else None


def _find_template_in(gray, roi, p, edge_px=16):
    '''Prong tips inside the rectangle given by the user; the same result as
    ``find_template``, but nothing outside the rectangle matters.

    The cut-out is extended toward the focus with plain background, so that
    ``find_tips`` sees a usual frame with the template in its far part.
    A tip at the border of the rectangle is refused: the prong goes on outside.
    '''
    x0, y0, x1, y1 = roi
    h, w = gray.shape
    crop = gray[y0:y1, x0:x1]
    ch, cw = crop.shape
    # the user has framed the two prongs: they are at the two ends of the
    # rectangle; reflections of the lens mount between them do not count
    p = dict(p, tip_zones=((0.0, 0.4), (0.6, 1.0)), hi_pct=99.9)
    side = p.get('template_side', 'auto')
    if side not in ('up', 'down'):
        if cw >= ch:
            side = 'up' if (y0 + y1) / 2 <= h / 2 else 'down'
        else:
            side = 'left' if (x0 + x1) / 2 <= w / 2 else 'right'
    # the strip nearest to the focus: plain background in front of the tips
    n = max(4, (ch if side in ('up', 'down') else cw) // 20)
    strip = dict(up=crop[-n:], down=crop[:n], left=crop[:, -n:], right=crop[:, :n])[side]
    bg = float(np.median(strip))
    noise = 1.4826 * float(np.median(np.abs(strip - bg)))
    vertical = side in ('up', 'down')
    pad = int(0.75 * (ch if vertical else cw)) + 80
    ph, pw = (pad, cw) if vertical else (ch, pad)
    tile = (bg + noise * np.random.default_rng(0).standard_normal((61, 67))).astype(crop.dtype)
    fill = np.tile(tile, (ph // 61 + 1, pw // 67 + 1))[:ph, :pw]
    before = side in ('down', 'right')
    canvas = np.concatenate([fill, crop] if before else [crop, fill], axis=0 if vertical else 1)
    H, W = canvas.shape
    shift = np.array([x0 - (pad if side == 'right' else 0), y0 - (pad if side == 'down' else 0)], float)
    c, e = dict(up=((W / 2, 0.98 * H), (1.0, 0.0)), down=((W / 2, 0.02 * H), (1.0, 0.0)),
                left=((0.98 * W, H / 2), (0.0, 1.0)), right=((0.02 * W, H / 2), (0.0, 1.0)))[side]
    line = FiberLine(c=np.array(c), e=np.array(e))
    tips, info = find_tips(canvas, line, dict(p, template_side=side))
    if len(tips) != 2:
        return [], dict(info, reason=info.get('reason') or 'only one prong in the template area')
    t1, t2 = np.array(tips[0]), np.array(tips[1])
    sep = float(np.linalg.norm(t2 - t1))
    u = (t2 - t1) / sep
    if np.dot(u, line.e) < 0:
        u = -u
    if sep < 0.3 * (cw if vertical else ch) or np.dot(u, line.e) < math.cos(math.radians(25)):
        return [], dict(info, reason='no two prongs in the template area')
    # second pass: along the tip line, as in find_template
    mid = (t1 + t2) / 2
    ahead = np.array([-u[1], u[0]])
    if np.dot(line.c - mid, ahead) < 0:
        ahead = -ahead
    c2 = mid + 0.9 * abs(np.dot(line.c - mid, ahead)) * ahead
    tips2, info2 = find_tips(canvas, FiberLine(c=c2, e=u), dict(p, template_side=side))
    if len(tips2) == 2 and max(np.linalg.norm(np.subtract(a, b))
                               for a, b in zip(sorted(tips), sorted(tips2))) < 0.03 * max(h, w):
        tips, info = tips2, info2
    tips = [tuple(float(v) for v in np.array(t) + shift) for t in tips]
    for x, y in tips:
        # borders of the rectangle that are not borders of the frame
        if (x0 > 0 and x - x0 < edge_px) or (x1 < w and x1 - x < edge_px) \
                or (y0 > 0 and y - y0 < edge_px) or (y1 < h and y1 - y < edge_px):
            return [], dict(info, reason='prong at the border of the template area')
    if min(info['drop_px']) < 0.25 * max(info['drop_px']):
        return [], dict(info, reason='only one prong in the template area')
    info['near_edge'] = [i for i, (x, y) in enumerate(tips) if min(x, w - 1 - x) < 25]
    return tips, info


def find_template(gray, params=None):
    '''Find the prong tips without a fiber. Returns (tips, info).

    ``find_tips`` needs a line in front of the template: it sets the rotation
    of the frame and the region to search. Here it is the frame edge opposite
    to the template at first (moved closer if bright objects or a dark area
    near that edge spoil the background level), then the line parallel to the found tip line
    through the nominal focus, i.e. where a fiber would be. Nothing that
    actually lies in the frame near the focus is used.

    The fork holders also look like two prongs, from the opposite edge. With
    template_side='auto' the template is told from them by its body, which
    must be seen along most of the frame edge; if only the prongs are in the
    frame, set template_side to 'up' or 'down', or give template_roi.
    '''
    p = dict(DEFAULT_PARAMS, **(params or {}))
    roi = clip_roi(p.get('template_roi'), gray.shape)
    if roi is not None:
        return _find_template_in(gray, roi, p)
    h, w = gray.shape
    # template side: a point of the line at a depth f of the frame, direction, side for find_tips
    lines = dict(up=(lambda f: (w / 2, f * h), (1.0, 0.0), 'up'),
                 down=(lambda f: (w / 2, (1 - f) * h), (1.0, 0.0), 'down'),
                 left=(lambda f: (f * w, h / 2), (0.0, 1.0), 'left'),
                 right=(lambda f: ((1 - f) * w, h / 2), (0.0, 1.0), 'right'))
    side = p.get('template_side', 'auto')
    groups = [(side,)] if side in ('up', 'down') else [('up', 'down'), ('left', 'right')]
    reason = ''
    for group in groups:
        best = None
        for name in group:
            point, e, tside = lines[name]
            for depth in (0.98, 0.75, 0.6):
                line = FiberLine(c=np.array(point(depth), float), e=np.array(e, float))
                tips, info = find_tips(gray, line, dict(p, template_side=tside))
                if len(tips) != 2:
                    reason = reason or info.get('reason', '') or 'only one prong found'
                    continue
                t1, t2 = np.array(tips[0]), np.array(tips[1])
                sep = float(np.linalg.norm(t2 - t1))
                u = (t2 - t1) / sep
                # two prongs of one template: far apart, about parallel to the frame edge
                if sep < 0.3 * abs(np.dot(line.e, (w, h))) or abs(np.dot(u, line.e)) < math.cos(math.radians(25)):
                    reason = reason or 'protrusions do not look like two prongs'
                    continue
                if side == 'auto' and info['coverage'] < 0.8:   # forks: up to 0.6, template: 1.0
                    reason = reason or 'template body not visible'
                    continue
                if best is None or info['coverage'] > best[0]:
                    best = (info['coverage'], tips, info, line, u, sep)
                break
        if best is None:
            continue
        _, tips, info, line, u, sep = best
        mid = (np.array(tips[0]) + np.array(tips[1])) / 2
        n = np.array([-u[1], u[0]])
        if np.dot(line.c - mid, n) < 0:
            n = -n
        # second pass: frame rotated along the tip line, search region up to the nominal focus
        c2 = mid + _nominal_fiber_px(sep, p) * n
        if 0 <= c2[0] <= w - 1 and 0 <= c2[1] <= h - 1:
            u2 = u if (u[0] > 0 or (u[0] == 0 and u[1] > 0)) else -u
            nominal = FiberLine(c=c2, e=u2)
            nside = 'up' if n[1] > 0 else 'down'
            tips2, info2 = find_tips(gray, nominal, dict(p, template_side=nside))
            if len(tips2) == 2 and max(np.linalg.norm(np.subtract(a, b))
                                       for a, b in zip(sorted(tips), sorted(tips2))) < 0.03 * max(h, w):
                tips, info = tips2, info2
        return tips, info
    return [], dict(reason=reason or 'prongs not found')


# --------------------------------------------------------------------------
# measurement

def _toward_focus(shape, mid, axis):
    '''Direction along +-axis with more of the frame in front of the tips.'''
    h, w = shape
    return axis * np.dot(np.array([(w - 1) / 2, (h - 1) / 2]) - np.asarray(mid, float), axis)


def _in_front_of_template(fiber, tips, p, max_angle_deg=30.0, min_gap=0.05):
    '''False for a line that cannot be the fiber: strongly inclined to the
    tip line, or touching the template (closer than min_gap of the prong
    separation).'''
    t1, t2 = np.array(tips[0]), np.array(tips[1])
    sep = float(np.linalg.norm(t2 - t1))
    if abs(np.dot((t2 - t1) / sep, fiber.e)) < math.cos(math.radians(max_angle_deg)):
        return False
    d1, d2 = fiber.distance(t1), fiber.distance(t2)
    return d1 * d2 > 0 and min(abs(d1), abs(d2)) > min_gap * sep


def measure(gray, params=None, hint=None, beam_point=None, axis_hint=None):
    '''Full measurement of one frame.

    hint       -- previous FiberLine for tracking;
    beam_point -- (x, y) where the beam actually hits the fiber (from the glow
                  mode); the local fiber fit is centred there if given;
    axis_hint  -- (mid, axis) from an earlier two-prong frame, used when only
                  one prong is visible.
    '''
    p = dict(DEFAULT_PARAMS, **(params or {}))
    gray = to_gray(gray)
    res = MeasureResult()
    tips, info = find_template(gray, p)
    fiber = None if p.get('no_fiber') else find_fiber(gray, p, hint)
    if len(tips) != 2 and fiber is not None and clip_roi(p.get('template_roi'), gray.shape) is None:
        # e.g. one prong visible, or a strongly rotated camera
        tips, info = find_tips(gray, fiber, p)
    if fiber is not None and len(tips) == 2 and not _in_front_of_template(fiber, tips, p):
        fiber = None        # an edge of the template or of some object
    res.fiber = fiber
    res.tips = tips
    if info.get('near_edge'):
        res.warnings.append('prong at the frame edge: move the microscope so both prongs are fully visible')
    if len(tips) == 2:
        t1, t2 = np.array(tips[0]), np.array(tips[1])
        sep = float(np.linalg.norm(t2 - t1))
        mid = (t1 + t2) / 2
        u = (t2 - t1) / sep
        axis = np.array([-u[1], u[0]])
        # point from the template toward the fiber
        if fiber is not None:
            if np.dot(axis, fiber.normal) * fiber.distance(mid) > 0:
                axis = -axis
        elif np.dot(axis, _toward_focus(gray.shape, mid, axis)) < 0:
            axis = -axis
        res.k_tips = p['prong_sep_mm'] / sep
        if fiber is not None:
            res.fiber_vs_lens_deg = math.degrees(math.atan2(u[0] * fiber.e[1] - u[1] * fiber.e[0], np.dot(u, fiber.e)))
    elif len(tips) == 1 and axis_hint is not None:
        mid, axis = np.asarray(axis_hint[0], float), np.asarray(axis_hint[1], float)
        res.warnings.append('one prong visible: lens axis taken from an earlier frame')
    else:
        res.reason = ('fiber not found; ' if fiber is None else '') + 'prong tips not found' + (': ' + info.get('reason', '') if info.get('reason') else '')
        return res
    res.mid, res.axis = mid, axis
    if fiber is None:
        # template only: lens axis and scale, no distance to a fiber
        manual = p.get('manual_scale_mm_per_px')
        if manual and (p['scale_source'] == 'manual' or not np.isfinite(res.k_tips)):
            res.k_mm_per_px = float(manual)
        else:
            res.k_mm_per_px = res.k_tips
        res.reason = 'fiber not found'
        return res

    # intersection of the lens axis with the fiber line
    def cross_with(line):
        den = np.dot(axis, line.normal)
        if abs(den) < 1e-9:
            return None, float('nan')
        t = -line.distance(mid) / den
        return mid + t * axis, t

    cross, t = cross_with(fiber)
    if cross is None:
        res.reason = 'lens axis parallel to the fiber'
        return res

    # scale
    if np.isfinite(fiber.width_px) and fiber.width_px > 0:
        res.k_fiber = p['fiber_d_um'] / 1000.0 / fiber.width_px
    src = p['scale_source']
    if src == 'manual' and p.get('manual_scale_mm_per_px'):
        k = float(p['manual_scale_mm_per_px'])
    elif src == 'fiber' and np.isfinite(res.k_fiber):
        k = res.k_fiber
    elif np.isfinite(res.k_tips):
        k = res.k_tips
    elif p.get('manual_scale_mm_per_px'):
        k = float(p['manual_scale_mm_per_px'])
        res.warnings.append('scale from settings (prong separation not available)')
    else:
        res.reason = 'no scale'
        return res
    res.k_mm_per_px = k

    # local refit of the fiber around the beam point
    centre = np.asarray(beam_point, float) if beam_point is not None else cross
    # profiles next to bright objects (the fork) are not used; if too few
    # are left near the centre, the window is widened
    tc = float(np.dot(centre - fiber.c, fiber.e))
    excl = bright_objects_mask(gray) if p.get('exclude_bright', True) else None
    local = None
    for widen in (1, 2, 4):
        half_px = widen * p['local_half_mm'] / k
        local = fit_fiber(gray, fiber.c, fiber.e, p, t_range=(tc - half_px, tc + half_px),
                          fix_direction=True, exclude=excl)
        if local is not None and local.n_valid >= 20:
            if widen > 1:
                res.warnings.append('fiber near a bright object: fitted over +-%.1f mm'
                                    % (widen * p['local_half_mm']))
            break
    if local is not None and local.n_valid >= 10:
        res.fiber = local
        cross2, t2 = cross_with(local)
        if cross2 is not None:
            cross, t = cross2, t2
    else:
        res.warnings.append('local fiber fit failed, global line used')

    res.cross, res.t_px = cross, float(t)
    res.d_mm = float(t) * k + p['prong_offset_mm'] + p['lens_offset_mm']
    if res.fiber.resid_px > 1.0:
        res.warnings.append('fiber fit residual %.2f px' % res.fiber.resid_px)
    res.ok = True
    return res


# --------------------------------------------------------------------------
# glow

def is_lit(gray, level=40, max_part=0.03):
    '''True if a large part of the frame is bright: the microscope lighting is
    on, and the brightest place is the template or the fork, not a hot spot.'''
    gray = to_gray(gray)[::4, ::4]
    return bool(np.mean(gray > min(float(np.median(gray)), 60.0) + level) > max_part)


def glow_metric(gray, fiber=None, ref_point=None, band_px=60, win=15, sat_level=250, min_contrast=15,
                area_level=0.5, area_half_px=60, template=None, roi=None, bg=None):
    '''Brightness of the glowing spot on the fiber (lighting off, laser on).

    The brightest spot is searched in the whole frame (lightly smoothed, so a
    single hot pixel does not win). The fiber line, if known, is used only
    as a preference: a spot within +-band_px of it is taken if it is bright
    enough, otherwise the global maximum is used (the line from a lit frame
    may be off, or the camera may have moved). G is the sum of
    (I - background) over a win x win window around the spot; s_px is the
    spot position along the fiber relative to *ref_point*. n_px is the size
    of the spot: pixels of the connected region around the peak that are
    above area_level of the peak contrast (0.5: area at half maximum).
    *template* = (mid, axis) of the lens from a lit frame: t_px is then the
    distance of the spot from the tip line along the lens axis, and without
    a fiber s_px is its distance from the lens axis (+ to the right).
    *roi* = (x0, y0, x1, y1): only this rectangle is looked at; the
    background level is then taken along its border.
    '''
    gray = to_gray(gray)
    roi = clip_roi(roi, gray.shape)
    if roi is not None:
        x0, y0, x1, y1 = roi
        fh, fw = gray.shape
        shift = np.array([x0, y0], float)
        crop = gray[y0:y1, x0:x1]
        border = np.concatenate([crop[:3].ravel(), crop[-3:].ravel(), crop[:, :3].ravel(), crop[:, -3:].ravel()])
        out = glow_metric(
            crop, None if fiber is None else dataclasses.replace(fiber, c=np.asarray(fiber.c, float) - shift),
            None if ref_point is None else np.asarray(ref_point, float) - shift, band_px, win, sat_level,
            min_contrast, area_level, area_half_px,
            None if template is None else (np.asarray(template[0], float) - shift, template[1]),
            bg=float(np.median(border)))
        out.x += x0
        out.y += y0
        out.at_edge = bool(out.ok and ((x0 > 0 and out.x - x0 < 6) or (x1 < fw and x1 - 1 - out.x < 6)
                                       or (y0 > 0 and out.y - y0 < 6) or (y1 < fh and y1 - 1 - out.y < 6)))
        return out
    h, w = gray.shape
    out = GlowResult()
    if h < 3 or w < 3:
        return out
    if bg is None:
        bg = float(np.median(gray))
    sm = cv2.GaussianBlur(gray, (0, 0), 1.5) if cv2 is not None else gray
    iy, ix = np.unravel_index(int(np.argmax(sm)), sm.shape)
    if fiber is not None:
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.abs((xx - fiber.c[0]) * fiber.normal[0] + (yy - fiber.c[1]) * fiber.normal[1])
        band = dist <= band_px
        if band.any():
            by, bx = np.unravel_index(int(np.argmax(np.where(band, sm, -1))), sm.shape)
            # keep the band maximum if it is comparable to the global one
            if sm[by, bx] - bg >= 0.5 * (sm[iy, ix] - bg):
                iy, ix = by, bx
    r = win // 2
    y0, x0 = max(0, iy - r), max(0, ix - r)
    sub = gray[y0:iy + r + 1, x0:ix + r + 1]
    wts = np.clip(sub - bg, 0, None)
    out.G = float(wts.sum())
    out.peak = float(sub.max())
    if wts.sum() > 0:
        gy, gx = np.mgrid[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]]
        out.x = float((gx * wts).sum() / wts.sum())
        out.y = float((gy * wts).sum() / wts.sum())
    else:
        out.x, out.y = float(ix), float(iy)
    if fiber is not None and ref_point is not None:
        out.s_px = float(np.dot(np.array([out.x, out.y]) - np.asarray(ref_point, float), fiber.e))
    if fiber is not None:
        out.dist_px = float(abs((out.x - fiber.c[0]) * fiber.normal[0] + (out.y - fiber.c[1]) * fiber.normal[1]))
    if template is not None:
        mid, axis = np.asarray(template[0], float), np.asarray(template[1], float)
        v = np.array([out.x, out.y]) - mid
        out.t_px = float(np.dot(v, axis))
        if fiber is None:
            across = np.array([-axis[1], axis[0]])
            if across[0] < 0 or (across[0] == 0 and across[1] < 0):
                across = -across
            out.s_px = float(np.dot(v, across))
    out.saturated = out.peak >= sat_level
    out.ok = out.peak - bg >= min_contrast
    if not out.ok:
        out.G = 0.0
        return out
    # spot area: connected pixels above area_level of the peak contrast
    ry0, rx0 = max(0, iy - area_half_px), max(0, ix - area_half_px)
    roi = gray[ry0:iy + area_half_px + 1, rx0:ix + area_half_px + 1]
    pk = float(roi.max())
    mask = (roi - bg >= area_level * (pk - bg)).astype(np.uint8)
    n, lab = cv2.connectedComponents(mask, connectivity=8)
    seed = lab[iy - ry0, ix - rx0]
    if seed == 0:       # the smoothed maximum fell just outside: take the brightest pixel's region
        py, px = np.unravel_index(int(np.argmax(roi)), roi.shape)
        seed = lab[py, px]
    out.n_px = int((lab == seed).sum()) if seed > 0 else 0
    return out


# --------------------------------------------------------------------------
# motion of the stage in the frame

def motion_side(prev, cur, res, shift_px, across):
    '''Which way the things carried by the stage (the fork, dust on the fiber)
    went between two frames of a scan: > 0 along *across*, < 0 against it.

    The frames are compared shifted by +shift_px and by -shift_px; the value is
    the difference of the two correlations (about -1..1). Only the side of the
    fiber is used: the template does not move. 0 if there is nothing to compare.
    '''
    h, w = np.shape(prev)[:2]
    if not (4 <= shift_px <= 0.4 * w) or res.axis is None or res.fiber is None:
        return 0.0
    a, b = (cv2.GaussianBlur(np.asarray(g, np.float32), (0, 0), 1.5) for g in (prev, cur))
    a, b = (g - cv2.GaussianBlur(g, (0, 0), 12) for g in (a, b))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx - res.mid[0]) * res.axis[0] + (yy - res.mid[1]) * res.axis[1]
    f = (xx - res.fiber.c[0]) * res.fiber.normal[0] + (yy - res.fiber.c[1]) * res.fiber.normal[1]
    area = ((t > 0.6 * res.t_px) & (np.abs(f) > 12)).astype(np.float32)      # the fiber itself says nothing
    best = []
    spread = 0.08 * shift_px
    for side in (1, -1):
        scores = [0.0]
        for d in np.arange(-spread, spread + 2, 2.0):
            v = side * (shift_px + d) * np.asarray(across)
            M = np.float32([[1, 0, v[0]], [0, 1, v[1]]])
            m = cv2.warpAffine(area, M, (w, h)) * area > 0.99
            if m.sum() < 5000:
                continue
            p, q = cv2.warpAffine(a, M, (w, h))[m], b[m]
            n = float(np.sqrt((p * p).sum() * (q * q).sum()))
            if n > 0:
                scores.append(float((p * q).sum()) / n)
        best.append(max(scores))
    return best[0] - best[1]


# --------------------------------------------------------------------------
# scan summary

def scan_summary(xs, deltas, tol_mm):
    '''Summary of a scan: deltas (mm) at stage coordinates xs (mm).

    Returns a dict with range R, verdict, recommended lens shift (positive =
    lens toward the fiber), tilt of the fiber relative to the stage axis (mrad)
    and the residual bow after removing the tilt.
    '''
    x = np.asarray(xs, float)
    d = np.asarray(deltas, float)
    ok = np.isfinite(x) & np.isfinite(d)
    x, d = x[ok], d[ok]
    out = dict(n=int(ok.sum()))
    if out['n'] == 0:
        return dict(out, verdict='no data')
    dmax, dmin = float(d.max()), float(d.min())
    R = dmax - dmin
    out.update(R=R, max=dmax, min=dmin, max_abs=float(np.abs(d).max()),
               in_tol=bool(np.abs(d).max() <= tol_mm))
    # delta > 0: fiber is farther than the focus -> move the lens toward the fiber
    out['lens_shift'] = (dmax + dmin) / 2.0
    out['fits_one_position'] = bool(R <= 2 * tol_mm)
    if out['n'] >= 2 and np.ptp(x) > 0:
        b, a = np.polyfit(x, d, 1)
        out['tilt_mrad'] = float(math.atan(b) * 1000.0)
        out['bow'] = float(np.abs(d - (a + b * x)).max())
    if out['in_tol']:
        out['verdict'] = 'в допуске'
    elif out['fits_one_position']:
        out['verdict'] = 'вне допуска, исправляется сдвигом линзы'
    else:
        out['verdict'] = 'вне допуска, одной позицией линзы не исправить'
    return out


# --------------------------------------------------------------------------
# overlay

def draw_overlay(frame, res=None, glow=None, tol_ok=None, template_roi=None, glow_roi=None, spot=None):
    '''Return a BGR copy of *frame* with the detected geometry and the search
    rectangles (template: light blue, glow: green) drawn on it. *spot* =
    (x, y, r) in px: the focus area remembered from the glow.'''
    img = np.asarray(frame)
    if img.ndim == 2:
        img = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        img = img.copy()
    h, w = img.shape[:2]
    th = max(1, w // 640)
    for roi, colour in ((template_roi, (255, 200, 80)), (glow_roi, (80, 220, 80))):
        roi = clip_roi(roi, img.shape)
        if roi is not None:
            cv2.rectangle(img, roi[:2], (roi[2] - 1, roi[3] - 1), colour, th)
    if res is not None and res.fiber is not None:
        f = res.fiber
        t0, t1 = _line_extent(f.c, f.e, (h, w))
        a = tuple(int(v) for v in f.c + t0 * f.e)
        b = tuple(int(v) for v in f.c + t1 * f.e)
        cv2.line(img, a, b, (255, 200, 0), th)
    if res is not None:
        for tx, ty in res.tips:
            cv2.drawMarker(img, (int(tx), int(ty)), (0, 255, 255), cv2.MARKER_CROSS, 24, th + 1)
        if res.mid is not None and res.cross is not None:
            colour = (0, 200, 0) if tol_ok else ((0, 0, 255) if tol_ok is False else (0, 200, 255))
            cv2.line(img, tuple(int(v) for v in res.mid), tuple(int(v) for v in res.cross), colour, th)
            cv2.circle(img, tuple(int(v) for v in res.cross), 6 * th, colour, th)
        elif res.mid is not None and res.axis is not None:
            # no fiber: the lens axis up to the frame edge
            t1 = _line_extent(res.mid, res.axis, (h, w))[1]
            cv2.line(img, tuple(int(v) for v in res.mid),
                     tuple(int(v) for v in res.mid + t1 * res.axis), (0, 200, 255), th)
    if spot is not None:
        colour = (0, 200, 0) if tol_ok else ((0, 0, 255) if tol_ok is False else (0, 165, 255))
        c, r = (int(round(spot[0])), int(round(spot[1]))), int(round(max(spot[2], 3 * th)))
        cv2.circle(img, c, r, colour, th)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):     # ticks outside, so that the fiber is not hidden
            cv2.line(img, (c[0] + dx * (r + 4 * th), c[1] + dy * (r + 4 * th)),
                     (c[0] + dx * (r + 14 * th), c[1] + dy * (r + 14 * th)), colour, th)
    if glow is not None and glow.ok:
        cv2.circle(img, (int(glow.x), int(glow.y)), 10 * th, (0, 0, 255) if glow.saturated else (255, 0, 255), th)
    return img
