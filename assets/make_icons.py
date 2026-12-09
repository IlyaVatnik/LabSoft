"""Generate application icons (ImpulseMaker, TaperMaker).

Run:  python assets/make_icons.py
Produces PNG masters and multi-resolution .ico files in this directory.
"""

import os
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
SS = 2                 # supersampling factor
BASE = 1024            # logical canvas size
S = BASE * SS          # working canvas size


def _c(color):
    """Scale a color tuple by supersampling only where geometry needs it."""
    return color


def vertical_gradient(size, top, bottom):
    img = Image.new("RGB", (1, size), top)
    top_r, top_g, top_b = top
    bot_r, bot_g, bot_b = bottom
    px = img.load()
    for y in range(size):
        t = y / max(size - 1, 1)
        px[0, y] = (
            int(top_r + (bot_r - top_r) * t),
            int(top_g + (bot_g - top_g) * t),
            int(top_b + (bot_b - top_b) * t),
        )
    return img.resize((size, size))


def rounded_mask(size, radius):
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    return mask


def radial_glow(size, center, radius, color, strength=255):
    """Soft radial gradient sprite (RGBA)."""
    w = h = radius * 2
    grad = Image.new("L", (w, h), 0)
    px = grad.load()
    cx = cy = radius
    for y in range(h):
        for x in range(w):
            dx = x - cx
            dy = y - cy
            dist = (dx * dx + dy * dy) ** 0.5
            if dist >= radius:
                continue
            v = int(strength * (1.0 - dist / radius) ** 1.6)
            px[x, y] = v
    layer = Image.new("RGBA", (w, h), color + (0,))
    layer.putalpha(grad)
    canvas_w, canvas_h = size if isinstance(size, (tuple, list)) else (size, size)
    out = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    out.paste(layer, (int(center[0] - radius), int(center[1] - radius)), layer)
    return out


def base_canvas(top=(27, 42, 74), bottom=(10, 18, 32)):
    bg = vertical_gradient(S, top, bottom).convert("RGBA")
    mask = rounded_mask(S, int(150 * SS))
    canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    canvas.paste(bg, (0, 0), mask)
    # subtle inner border
    border = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border)
    bd.rounded_rectangle(
        [4 * SS, 4 * SS, S - 4 * SS, S - 4 * SS],
        radius=int(148 * SS),
        outline=(120, 170, 255, 90),
        width=4 * SS,
    )
    canvas = Image.alpha_composite(canvas, border)
    return canvas


def _interp_color(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def cylindrical_gradient(size, axis, r):
    """Vertical light->dark gradient giving a glass-cylinder look."""
    stops = [
        (-1.00, (190, 225, 255)),
        (-0.62, (150, 200, 245)),
        (-0.18, (95, 150, 215)),
        (0.18, (70, 120, 190)),
        (0.62, (45, 85, 150)),
        (1.00, (22, 50, 105)),
    ]
    column = Image.new("RGB", (1, size))
    px = column.load()
    for yy in range(size):
        dy = (yy - axis) / r
        dy = max(-1.0, min(1.0, dy))
        col = stops[-1][1]
        for i in range(len(stops) - 1):
            a, ca = stops[i]
            b, cb = stops[i + 1]
            if a <= dy <= b:
                t = (dy - a) / (b - a)
                col = _interp_color(ca, cb, t)
                break
        px[0, yy] = col
    return column.resize((size, size))


def draw_fiber(img, y, x0, x1, r_end, r_mid=None, waist_frac=0.0, core=True):
    """Horizontal optical-fiber cylinder with bright core.

    r_mid is the radius of the waist (centre); waist_frac is the half-width of
    the constant-diameter waist region (0 => pure biconical / uniform).
    """
    d = ImageDraw.Draw(img, "RGBA")
    if r_mid is None:
        r_mid = r_end
    steps = 220

    def radius(t):
        u = abs(2 * t - 1)                 # 0 at centre, 1 at ends
        if u <= waist_frac:
            return r_mid
        f = (u - waist_frac) / max(1e-6, 1.0 - waist_frac)
        return r_mid + (r_end - r_mid) * f

    top_pts, bot_pts = [], []
    for i in range(steps + 1):
        t = i / steps
        x = x0 + (x1 - x0) * t
        r = radius(t)
        top_pts.append((x, y - r))
        bot_pts.append((x, y + r))

    # silhouette mask (body polygon + rounded end caps)
    mask = Image.new("L", img.size, 0)
    md = ImageDraw.Draw(mask)
    md.polygon(top_pts + bot_pts[::-1], fill=255)
    md.ellipse([x0 - r_end, y - r_end, x0 + r_end, y + r_end], fill=255)
    md.ellipse([x1 - r_end, y - r_end, x1 + r_end, y + r_end], fill=255)

    # glass body with cylindrical shading
    shade = cylindrical_gradient(img.size[0], y, r_end).convert("RGBA")
    body = Image.new("RGBA", img.size, (0, 0, 0, 0))
    body.paste(shade, (0, 0), mask)
    img.alpha_composite(body)

    # subtle upper sheen
    sh_top, sh_bot = [], []
    for i in range(steps + 1):
        t = i / steps
        x = x0 + (x1 - x0) * t
        r = radius(t)
        sh_top.append((x, y - r * 0.62))
        sh_bot.append((x, y - r * 0.34))
    d.polygon(sh_top + sh_bot[::-1], fill=(210, 235, 255, 45))

    # silhouette outline
    d.line(top_pts, fill=(190, 225, 255, 235), width=3 * SS, joint="curve")
    d.line(bot_pts, fill=(190, 225, 255, 235), width=3 * SS, joint="curve")
    d.arc([x0 - r_end, y - r_end, x0 + r_end, y + r_end], 90, 270,
          fill=(190, 225, 255, 235), width=3 * SS)
    d.arc([x1 - r_end, y - r_end, x1 + r_end, y + r_end], 270, 90,
          fill=(190, 225, 255, 235), width=3 * SS)

    # bright core
    if core:
        core_top, core_bot = [], []
        for i in range(steps + 1):
            t = i / steps
            x = x0 + (x1 - x0) * t
            cr = max(radius(t) * 0.22, 2.0 * SS)
            core_top.append((x, y - cr))
            core_bot.append((x, y + cr))
        d.polygon(core_top + core_bot[::-1], fill=(225, 248, 255, 150))
        d.line([(x, y) for (x, _y) in core_top], fill=(255, 255, 255, 220), width=2 * SS)


def make_impulse():
    img = base_canvas()
    axis_y = int(BASE * 0.70 * SS)
    r_fiber = int(68 * SS)
    # fiber body
    draw_fiber(img, axis_y, int(150 * SS), int(874 * SS), r_fiber, r_fiber)

    cx = int(BASE * 0.5 * SS)
    beam_top = int(BASE * 0.12 * SS)
    fiber_top = axis_y - r_fiber

    # soft glow around the beam
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon(
        [
            (cx - int(120 * SS), beam_top),
            (cx + int(120 * SS), beam_top),
            (cx + int(22 * SS), fiber_top),
            (cx - int(22 * SS), fiber_top),
        ],
        fill=(255, 40, 40, 90),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(14 * SS))
    img.alpha_composite(glow)

    # beam cone (outer -> inner)
    def cone(w_top, w_bot, alpha, color):
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dd = ImageDraw.Draw(layer)
        dd.polygon(
            [
                (cx - int(w_top * SS), beam_top),
                (cx + int(w_top * SS), beam_top),
                (cx + int(w_bot * SS), fiber_top),
                (cx - int(w_bot * SS), fiber_top),
            ],
            fill=color + (alpha,),
        )
        img.alpha_composite(layer)

    cone(70, 10, 90, (255, 60, 60))
    cone(38, 6, 150, (255, 90, 90))
    cone(16, 3, 220, (255, 170, 170))

    # bright beam core
    d = ImageDraw.Draw(img, "RGBA")
    d.line([(cx, beam_top + 2 * SS), (cx, fiber_top)], fill=(255, 245, 200, 255), width=7 * SS)
    d.line([(cx, beam_top + 2 * SS), (cx, fiber_top)], fill=(255, 255, 255, 255), width=3 * SS)

    # impact glow on fiber
    img.alpha_composite(radial_glow(img.size, (cx, fiber_top), int(120 * SS), (255, 80, 40), 210))
    img.alpha_composite(radial_glow(img.size, (cx, fiber_top), int(55 * SS), (255, 245, 210), 255))
    d.ellipse(
        [cx - 10 * SS, fiber_top - 10 * SS, cx + 10 * SS, fiber_top + 10 * SS],
        fill=(255, 255, 255, 255),
    )

    # laser source hint at the top
    d.rounded_rectangle(
        [cx - int(55 * SS), beam_top - int(34 * SS), cx + int(55 * SS), beam_top - int(2 * SS)],
        radius=int(14 * SS),
        fill=(60, 70, 90, 255),
        outline=(150, 180, 220, 255),
        width=3 * SS,
    )
    d.rounded_rectangle(
        [cx - int(30 * SS), beam_top - int(26 * SS), cx + int(30 * SS), beam_top - int(10 * SS)],
        radius=int(8 * SS),
        fill=(255, 120, 120, 255),
    )
    return img


def make_taper():
    img = base_canvas()
    axis_y = int(BASE * 0.5 * SS)
    cx = int(BASE * 0.5 * SS)

    # biconical fiber: thick ends, thin waist with a short waist region
    draw_fiber(
        img,
        axis_y,
        int(150 * SS),
        int(874 * SS),
        r_end=int(95 * SS),
        r_mid=int(16 * SS),
        waist_frac=0.11,
    )

    # heat glow at the waist drawn on top of the glass so it reads as hot
    img.alpha_composite(radial_glow(img.size, (cx, axis_y), int(150 * SS), (255, 95, 20), 150))
    img.alpha_composite(radial_glow(img.size, (cx, axis_y), int(70 * SS), (255, 205, 110), 200))

    # glowing hot waist segment
    d = ImageDraw.Draw(img, "RGBA")
    d.line(
        [(cx, axis_y - int(14 * SS)), (cx, axis_y + int(14 * SS))],
        fill=(255, 245, 210, 255),
        width=5 * SS,
    )
    d.ellipse(
        [cx - int(9 * SS), axis_y - int(9 * SS), cx + int(9 * SS), axis_y + int(9 * SS)],
        fill=(255, 255, 245, 235),
    )
    # small heat sparks around the waist
    for dx, dy, r in [(-30, -26, 4), (28, -24, 3), (-24, 28, 3), (26, 26, 4)]:
        d.ellipse(
            [
                (cx + dx * SS - r * SS, axis_y + dy * SS - r * SS),
                (cx + dx * SS + r * SS, axis_y + dy * SS + r * SS),
            ],
            fill=(255, 175, 70, 220),
        )
    return img


def save(img, name):
    master = img.resize((BASE, BASE), Image.LANCZOS)
    png_path = os.path.join(HERE, name + ".png")
    ico_path = os.path.join(HERE, name + ".ico")
    master.save(png_path)
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    master.save(ico_path, format="ICO", sizes=sizes)
    print("wrote", png_path)
    print("wrote", ico_path)


if __name__ == "__main__":
    save(make_impulse(), "impulsemaker")
    save(make_taper(), "tapermaker")
