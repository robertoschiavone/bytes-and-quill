"""
Full engraved weather scenes: paper, sky hatching, sun, clouds, tree line, water.
Single file; needs only numpy + Pillow (Python 3.8+).

Clouds: a hex grid of tiny jittered circles inside a silhouette ("frame") made of
stacked, sphere-shaded lobes. Noise + shading set each circle's radius (big =
white, mid = rings, small/dropped = dark froth). Drawn in two passes: outlines
with no fill, then the same circles with paper fill and no outline, so only the
union's edge and the rims of gaps stay inked.

Everything is drawn as INK or PAPER onto one mask (ink = 255, paper = 0), so
"paper" strokes genuinely erase - that's what lets the two-pass clouds cut
cleanly through hatching. The mask is then composited onto a paper texture
with a grainy ink colour. An SVG with the same drawing order is written too.

    python scene.py                       # all four presets
    python scene.py --preset storm --seed 4
    python scene.py --preset rain --svg   # also write SVG

Presets: clear (sun + horizontal dashes), rain (vertical streaks under clouds),
storm (dark diagonal crosshatch fading to the trees), showers (sparse slanted
patches).
"""
import argparse
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw


W, H = 1650, 2300                      # canvas, same proportions as the references
PANEL = (410, 420, 1240, 1830)         # x0, y0, x1, y1 - sky window; y1 = ground line
PAPER = (244, 240, 221)
INK = (46, 44, 32)


# ----------------------------------------------------------------------------- noise
class Noise:
    """Small 2D value-noise + fBm, vectorised over numpy arrays."""

    def __init__(self, rng: np.random.Generator, size: int = 256):
        self.size = size
        self.grid = rng.random((size, size))

    def _value(self, x, y):
        s = self.size
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - x0, y - y0
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)  # smoothstep
        g = self.grid
        a = g[x0 % s, y0 % s]
        b = g[(x0 + 1) % s, y0 % s]
        c = g[x0 % s, (y0 + 1) % s]
        d = g[(x0 + 1) % s, (y0 + 1) % s]
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy

    def fbm(self, x, y, octaves=4, lacunarity=2.0, gain=0.5):
        """Returns values roughly in [-1, 1]."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        total, amp, freq, norm = 0.0, 1.0, 1.0, 0.0
        for i in range(octaves):
            total = total + amp * (self._value(x * freq + 17.3 * i, y * freq + 31.7 * i) * 2 - 1)
            norm += amp
            amp *= gain
            freq *= lacunarity
        return total / norm


# ----------------------------------------------------------------------------- params
@dataclass
class CloudParams:
    width: float = 520.0          # px, overall span including tails
    height: float = 210.0         # px, peak height above the base
    spacing: float = 3.2          # grid pitch of the tiny circles
    jitter: float = 0.55          # "wiggle" as a fraction of spacing
    r_min: float = 0.18           # radius (x spacing) in the darkest gaps
    r_max: float = 0.78           # radius (x spacing) in fully lit areas
    edge_boost: float = 0.5       # how much fatter circles get at the rim
    gap_scale: float = 0.035      # frequency of the gap noise (lower = bigger pockets)
    gap_amount: float = 1.2       # contrast of the gap noise
    base_tone: float = 0.30        # overall brightness before shading
    darkness: float = 0.0         # shifts everything darker (+) or lighter (-)
    peak: Optional[float] = None     # 0..1 where the summit sits; None = random
    sharpness: float = 1.6        # >1 = pointier mountain, <1 = flatter loaf
    lumpiness: float = 0.45       # amplitude of bumps along the top
    warp: float = 9.0             # px of domain warp on the silhouette
    base_wobble: float = 4.0      # px of wobble on the flat base
    tail: float = 0.18            # fraction of width that tapers into wisps
    lobe_size: float = 1.0        # size of the cauliflower billows
    volume: float = 1.1           # strength of per-billow light/shadow
    rim_froth: float = 2.2        # size variation of circles along the edge
    strays: int = 40              # loose bubbles above the top
    stroke: float = 1.3           # ink stroke width (px at 1x); fill pass hides the inner half
    drop: float = 0.05            # circles with brightness below this vanish (holes)
    fill_scale: float = 1.0       # fill-pass radius multiplier (<1 shows more ink)
    fill_shift: float = 0.35      # fill-pass offset toward the light, x radius, in shadow
    light: Tuple[float, float] = (-0.5, 0.85)   # direction the light comes from (x right, y up)


@dataclass
class Circle:
    x: float
    y: float
    r: float
    w: float           # stroke width (pass 1)
    fx: float = 0.0    # fill-pass offset (pass 2)
    fy: float = 0.0
    fr: float = 0.0    # fill-pass radius (pass 2)


@dataclass
class Cloud:
    circles: List[Circle] = field(default_factory=list)


# ----------------------------------------------------------------------------- cloud frame
class Frame:
    """Silhouette in local coords: x in [0, W], y up from the base (y=0).

    The shape is a pile of overlapping discs ("lobes") stacked under a mountain-
    shaped envelope, cut flat at the bottom. Each lobe is also shaded like a lit
    sphere, which is what gives the billows their volume.
    """

    def __init__(self, p: CloudParams, rng: np.random.Generator, noise: Noise):
        self.p, self.noise = p, noise
        self.peak = p.peak if p.peak is not None else rng.uniform(0.3, 0.7)
        self.ox, self.oy = rng.uniform(0, 200, 2)
        self.lobes = self._make_lobes(rng)

    def envelope(self, u):
        p = self.p
        u = np.asarray(u, float)
        left = np.clip(u / self.peak, 0, 1)
        right = np.clip((1 - u) / (1 - self.peak), 0, 1)
        env = np.where(u < self.peak, left, right)
        env = np.sin(env * math.pi / 2) ** p.sharpness
        bumps = 1 + p.lumpiness * self.noise.fbm(u * 7 + self.ox, self.oy, octaves=4)
        return p.height * np.clip((0.05 + 0.95 * env) * bumps, 0.03, None)

    def _make_lobes(self, rng):
        p = self.p
        lobes = []  # (cx, cy, R); later entries sit in FRONT
        x = 0.0
        while x < p.width:
            u = x / p.width
            h = float(self.envelope(u))
            # stack lobes from the top of the envelope downward
            R_top = max(p.spacing * 2.5, h * rng.uniform(0.25, 0.45) * p.lobe_size)
            y = h - R_top
            R = R_top
            while y > -R * 0.5:
                lobes.append((x + rng.normal(0, R * 0.25), y, R))
                R = max(p.spacing * 2.5, R * rng.uniform(0.9, 1.4))
                y -= R * rng.uniform(0.7, 1.1)
            x += R_top * rng.uniform(0.6, 1.1)
        # draw high lobes first so lower billows overlap them (as in engravings)
        lobes.sort(key=lambda L: -L[1])
        return np.array(lobes)

    def bottom(self, u):
        p = self.p
        u = np.asarray(u, float)
        wob = p.base_wobble * self.noise.fbm(u * 6 + self.oy, self.ox + 50, octaves=3)
        t = p.tail
        lift = np.clip((t - np.minimum(u, 1 - u)) / t, 0, 1) ** 2 * p.height * 0.05
        return wob + lift

    def top(self, u):
        """Approx. top of the silhouette (used for strays / relative height)."""
        return self.envelope(u)

    def evaluate(self, x, y):
        """Returns (signed distance, lambert shading) for each point."""
        p = self.p
        wx = x + p.warp * self.noise.fbm(x * 0.03 + 5, y * 0.03 + self.ox, octaves=3)
        wy = y + p.warp * self.noise.fbm(x * 0.03 + 91, y * 0.03 + self.oy, octaves=3)

        sdf = np.full(x.shape, -1e9)
        shade = np.zeros(x.shape)
        lx, ly = p.light
        L = np.array([lx, ly, 0.7])
        L = L / np.linalg.norm(L)
        for cx, cy, R in self.lobes:
            dx, dy = (wx - cx) / R, (wy - cy) / R
            d2 = dx * dx + dy * dy
            sdf = np.maximum(sdf, R * (1 - np.sqrt(d2)))
            inside = d2 < 1
            nz = np.sqrt(np.clip(1 - d2, 0, 1))
            lam = dx * L[0] + dy * L[1] + nz * L[2]
            shade = np.where(inside, lam, shade)  # frontmost lobe wins
        sdf = np.minimum(sdf, wy - self.bottom(wx / p.width))
        return sdf, shade


# ----------------------------------------------------------------------------- cloud generator
def generate_cloud(p: CloudParams, seed: int = 0) -> Cloud:
    rng = np.random.default_rng(seed)
    noise = Noise(rng)
    frame = Frame(p, rng, noise)
    s = p.spacing

    # hex grid covering the bounding box
    xs = np.arange(-2 * s, p.width + 2 * s, s)
    ys = np.arange(-2 * s, p.height * 1.4, s * math.sqrt(3) / 2)
    gx, gy = np.meshgrid(xs, ys)
    gx = gx + (np.arange(len(ys))[:, None] % 2) * s / 2
    gx, gy = gx.ravel(), gy.ravel()

    # wiggle
    gx = gx + rng.uniform(-1, 1, gx.size) * p.jitter * s
    gy = gy + rng.uniform(-1, 1, gy.size) * p.jitter * s

    d, lam = frame.evaluate(gx, gy)
    keep = d > 0
    gx, gy, d, lam = gx[keep], gy[keep], d[keep], lam[keep]

    # brightness field: noise pockets + lit top/rim, shadowed lower interior
    n = noise.fbm(gx * p.gap_scale + 300, gy * p.gap_scale + 300, octaves=4)
    n2 = noise.fbm(gx * p.gap_scale * 3 + 700, gy * p.gap_scale * 3, octaves=2)
    light = p.volume * (lam - 0.45)                         # per-billow sphere shading
    edge = np.exp(-d / (2.2 * s))                           # 1 at rim, ->0 inside
    b = p.base_tone + p.gap_amount * (0.5 * n + 0.3 * n2) + light - p.darkness
    b = np.clip(b + p.edge_boost * edge, 0, 1.6)

    b = np.clip((b - 0.2) / 0.75, 0, 1.4)

    # gaps: dimmest circles disappear entirely -> outlined holes
    keep = b > p.drop
    gx, gy, d, b, edge = gx[keep], gy[keep], d[keep], b[keep], edge[keep]

    r = s * (p.r_min + (p.r_max - p.r_min) * b)
    # rim bubbles vary a lot in size -> the frothy outline
    r = r * rng.uniform(0.85, 1.15, r.size) * (1 + p.rim_froth * edge * rng.random(r.size) ** 3)
    w = np.full_like(r, p.stroke) * (1 + 0.8 * edge)        # heavier line at the rim

    # fill pass: shift toward the light where it's dark -> ink crescents on the
    # shadow side; lit circles stay centred so they read as clean white
    lx, ly = p.light
    ln = math.hypot(lx, ly)
    shade = np.clip(1 - b, 0, 1)
    shift = p.fill_shift * shade * r
    fx = lx / ln * shift
    fy = ly / ln * shift
    fr = r * p.fill_scale * (1 - 0.15 * shade * rng.random(r.size))

    order = np.argsort(-gy)
    cloud = Cloud()
    cloud.circles = [Circle(gx[i], gy[i], r[i], w[i], fx[i], fy[i], fr[i]) for i in order]

    # stray bubbles fizzing off the top
    if p.strays:
        u = rng.random(p.strays * 6)
        weight = frame.top(u) / p.height
        u = u[rng.random(u.size) < weight ** 2][: p.strays]
        top = frame.top(u)
        sx = u * p.width + rng.normal(0, s, u.size)
        sy = top + rng.exponential(3 * s, u.size)
        sr = s * rng.uniform(0.5, 1.4, u.size)
        for x, y, rr in sorted(zip(sx, sy, sr), key=lambda t: -t[1]):
            cloud.circles.insert(0, Circle(x, y, rr, p.stroke * 1.4, 0, 0, rr))
    return cloud


def place(cloud: Cloud, x: float, y_base: float, scale: float = 1.0):
    """Return circles in canvas coords (y down), base sitting at y_base."""
    f = lambda c: Circle(x + c.x * scale, y_base - c.y * scale, c.r * scale, c.w * scale,
                         c.fx * scale, -c.fy * scale, c.fr * scale)
    return [f(c) for c in cloud.circles]


def paper(w: int, h: int, rng: np.random.Generator, ss: int) -> Image.Image:
    img = Image.new("RGB", (w * ss, h * ss), PAPER)
    dr = ImageDraw.Draw(img)
    fiber = (228, 222, 190)
    for _ in range(int(w * h / 900)):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        a, L = rng.uniform(0, math.tau), rng.uniform(20, 90)
        pts = [(x * ss, y * ss)]
        for _ in range(4):
            a += rng.normal(0, 0.4)
            x, y = x + math.cos(a) * L / 4, y + math.sin(a) * L / 4
            pts.append((x * ss, y * ss))
        dr.line(pts, fill=fiber, width=max(1, ss // 2))
    return img


# ----------------------------------------------------------------------------- canvas
class Canvas:
    """Draws ink/paper onto a supersampled mask and mirrors it into SVG."""

    def __init__(self, w=W, h=H, ss=2, svg=False):
        self.w, self.h, self.ss = w, h, ss
        self.mask = Image.new("L", (w * ss, h * ss), 0)
        self.d = ImageDraw.Draw(self.mask)
        self.svg = [] if svg else None

    def _c(self, ink):
        return 255 if ink else 0

    def _hex(self, ink):
        return "#%02x%02x%02x" % (INK if ink else PAPER)

    def line(self, x0, y0, x1, y1, w, ink=True, cap=True):
        s, c = self.ss, self._c(ink)
        lw = max(1, round(w * s))
        self.d.line([(x0 * s, y0 * s), (x1 * s, y1 * s)], fill=c, width=lw)
        if cap and w * s >= 2.5:      # round caps
            r = lw / 2
            for x, y in ((x0, y0), (x1, y1)):
                self.d.ellipse([x * s - r, y * s - r, x * s + r, y * s + r], fill=c)
        if self.svg is not None:
            self.svg.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                            f'stroke="{self._hex(ink)}" stroke-width="{w:.2f}" stroke-linecap="round"/>')

    def disc(self, x, y, r, ink=True):
        s = self.ss
        self.d.ellipse([(x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s], fill=self._c(ink))
        if self.svg is not None:
            self.svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.2f}" fill="{self._hex(ink)}"/>')

    def ring(self, x, y, r, w):
        s = self.ss
        lw = max(1, round(w * s))
        R = r * s + lw / 2          # PIL strokes inward - centre it like SVG
        self.d.ellipse([x * s - R, y * s - R, x * s + R, y * s + R], outline=255, width=lw)
        if self.svg is not None:
            self.svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.2f}" fill="none" '
                            f'stroke="{self._hex(True)}" stroke-width="{w:.2f}"/>')

    # ---- output
    def render(self, path, seed=0):
        rng = np.random.default_rng(seed + 99)
        m = np.asarray(self.mask.resize((self.w, self.h), Image.LANCZOS), np.float32)[..., None] / 255

        bg = np.asarray(paper(self.w, self.h, rng, 1), np.float32)

        # ink: base colour + soft grain + faint light fibres (visible in big dark areas)
        grain = rng.normal(0, 1, (self.h // 4, self.w // 4)).astype(np.float32)
        grain = np.asarray(Image.fromarray(((grain * 30) + 128).clip(0, 255).astype(np.uint8))
                           .resize((self.w, self.h), Image.BICUBIC), np.float32)[..., None]
        ink = np.array(INK, np.float32) + (grain - 128) * 0.35
        fib = Image.new("L", (self.w, self.h), 0)
        fd = ImageDraw.Draw(fib)
        for _ in range(int(self.w * self.h / 1400)):
            x, y = rng.uniform(0, self.w), rng.uniform(0, self.h)
            a, L = rng.uniform(0, math.tau), rng.uniform(30, 120)
            pts = [(x, y)]
            for _ in range(5):
                a += rng.normal(0, 0.35)
                x, y = x + math.cos(a) * L / 5, y + math.sin(a) * L / 5
                pts.append((x, y))
            fd.line(pts, fill=int(rng.uniform(40, 110)), width=1)
        fib = np.asarray(fib, np.float32)[..., None] / 255
        ink = ink * (1 - fib) + np.array((120, 112, 80), np.float32) * fib

        out = bg * (1 - m) + ink * m
        Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(path)
        return path

    def save_svg(self, path, size=(3600, 5400)):
        """Write SVG at `size` px. Artwork is scaled uniformly to fit and centred;
        any leftover aspect-ratio difference becomes extra paper margin."""
        ow, oh = size
        k = min(ow / self.w, oh / self.h)
        vw, vh = ow / k, oh / k
        vx, vy = -(vw - self.w) / 2, -(vh - self.h) / 2
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{ow}" height="{oh}" '
                f'viewBox="{vx:.2f} {vy:.2f} {vw:.2f} {vh:.2f}">'
                f'<rect x="{vx:.2f}" y="{vy:.2f}" width="{vw:.2f}" height="{vh:.2f}" '
                f'fill="{self._hex(False)}"/>')
        with open(path, "w") as fh:
            fh.write(head + "\n" + "\n".join(self.svg) + "\n</svg>")
        return path


# ----------------------------------------------------------------------------- hatching
def hatch(cv, rng, noise, *, angle, spacing, width, density, rect=PANEL,
          dash_freq=0.02, ragged=25, step=1.5, width_by_density=True, fill=None):
    """Parallel dashed lines across `rect`.

    angle    - degrees, 0 = horizontal, 90 = vertical, 45 = '/' , -45 = '\\'
    density  - f(x, y) -> 0..1 arrays; where a dash is "on" (vs. noise)
    dash_freq- how often dashes break (higher = shorter dashes)
    ragged   - random per-line overshoot/undershoot of the rect edges
    """
    x0, y0, x1, y1 = rect
    a = math.radians(-angle)                       # screen y points down
    ux, uy = math.cos(a), math.sin(a)              # along the line
    nx, ny = -uy, ux                               # across lines
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = math.hypot(x1 - x0, y1 - y0) / 2 + ragged
    t = np.arange(-half, half, step)
    n_lines = int(2 * half / spacing)
    for i in range(n_lines):
        o = -half + (i + rng.uniform(-0.15, 0.15)) * spacing
        px, py = cx + nx * o + ux * t, cy + ny * o + uy * t
        e = rng.uniform(-ragged, ragged * 0.6, 4)
        inside = (px > x0 - e[0]) & (px < x1 + e[1]) & (py > y0 - e[2]) & (py < y1 + e[3])
        if not inside.any():
            continue
        d = np.where(inside, density(px, py), 0.0)
        v = noise.fbm(t * dash_freq + 13.1 * i, i * 7.77 + 0.5, octaves=3)
        on = (np.clip(0.5 + v * 1.4, 0, 1) < d) & inside
        if not on.any():
            continue
        # turn runs of "on" samples into segments
        edges = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0] - 1
        for s0, s1 in zip(starts, ends):
            w = width * (0.35 + 0.65 * d[s0:s1 + 1].mean()) if width_by_density else width
            if s1 == s0:
                cv.disc(px[s0], py[s0], w / 2)
            else:
                cv.line(px[s0], py[s0], px[s1], py[s1], w)


# ----------------------------------------------------------------------------- sun
def sun(cv, rng, x, y, r=36, rays=70):
    for k in range(rays):
        a = (k + rng.uniform(-0.4, 0.4)) / rays * math.tau
        r0 = r + rng.uniform(6, 40)
        L = r * (0.5 + rng.exponential(1.8)) * (1.6 if k % 5 == 0 else 1)
        w = rng.uniform(2.0, 5.0)
        cv.line(x + math.cos(a) * r0, y + math.sin(a) * r0,
                x + math.cos(a) * (r0 + L), y + math.sin(a) * (r0 + L), w)
    cv.disc(x, y, r)


# ----------------------------------------------------------------------------- trees + ground
def conifer(cv, rng, x, ground, h, slim=0.13):
    w = h * slim * rng.uniform(0.8, 1.2)
    lean = rng.normal(0, 0.01)
    cv.line(x, ground, x + lean * h, ground - h, 1.6)
    y = ground - h * rng.uniform(0.02, 0.1)
    while y > ground - h:
        t = (ground - y) / h                         # 0 at base, 1 at tip
        xx = x + lean * (ground - y)
        half = w * (1 - t) ** 0.85 * rng.uniform(0.55, 1.15) + 2
        droop = half * rng.uniform(0.45, 0.75)
        lw = rng.uniform(1.4, 2.4)
        cv.line(xx, y, xx - half, y + droop, lw, cap=False)
        cv.line(xx, y, xx + half * rng.uniform(0.8, 1.2), y + droop, lw, cap=False)
        y -= rng.uniform(3.5, 6.5)


def treeline(cv, rng, noise, rect=PANEL, count=80, tall=8):
    x0, _, x1, g = rect
    xs = []
    # undergrowth: many small trees, clumped by noise
    while len(xs) < count:
        x = rng.uniform(x0 + 8, x1 - 8)
        if rng.random() < 0.5 + 0.5 * noise.fbm(x * 0.01, 3.3):
            xs.append(x)
    trees = [(x, rng.uniform(25, 85) * (1 + 0.5 * rng.random() ** 3)) for x in xs]
    trees += [(rng.uniform(x0 + 30, x1 - 30), rng.uniform(140, 290)) for _ in range(tall)]
    trees += [(rng.uniform(x0 + 20, x1 - 20), rng.uniform(85, 150)) for _ in range(tall * 2)]
    trees.sort(key=lambda t: -t[1])                # tall ones behind
    for x, h in trees:
        conifer(cv, rng, x, g + rng.uniform(-2, 6), h, slim=0.13 if h > 120 else 0.2)
    return trees


def water(cv, rng, trees, rect=PANEL):
    x0, _, x1, g = rect
    # reflections: short dark bars under the trees
    for x, h in trees:
        L = min(40, h * rng.uniform(0.12, 0.3))
        cv.line(x, g + 2, x, g + L, rng.uniform(2.5, 5) if h > 60 else 2, cap=False)
    # heavy shore band
    for k, (dy, w) in enumerate([(0, 6), (9, 4), (17, 3), (25, 2.2)]):
        cv.line(x0, g + dy, x1 + (rng.uniform(0, 60) if k == 0 else 0), g + dy, w, cap=False)
    # ripples cut back through the reflections (paper strokes)
    for dy in np.arange(4.5, 40, 4.2):
        cv.line(x0, g + dy, x1, g + dy, 1.1, ink=False, cap=False)
    # thin water lines fading out
    for k, dy in enumerate(np.arange(44, 82, 5.5)):
        cv.line(x0, g + dy, x1, g + dy, max(0.6, 1.4 - k * 0.12), cap=False)


# ----------------------------------------------------------------------------- clouds
def cloud(cv, x, base_y, width, height, seed, **kw):
    """Generate a cloud with x = left edge, base_y = bottom, and draw it (two passes)."""
    p = CloudParams(width=width, height=height, spacing=4.4, stroke=1.7, warp=12,
                      base_wobble=5, **kw)
    circles = place(generate_cloud(p, seed), x, base_y)
    # pass 0: knock the silhouette out of whatever is behind (hatching, rays...)
    for c in circles:
        cv.disc(c.x, c.y, max(c.fr, p.spacing * 0.7), ink=False)
    for c in circles:
        cv.ring(c.x, c.y, c.r, c.w)
    for c in circles:
        cv.disc(c.x + c.fx, c.y + c.fy, c.fr, ink=False)
    return (x, base_y, width, height)


# ----------------------------------------------------------------------------- presets
def _setup(seed, svg):
    rng = np.random.default_rng(seed)
    return Canvas(svg=svg), rng, Noise(rng), lambda: int(rng.integers(1e9))


def scene_clear(seed=0, svg=False):
    cv, rng, nz, s = _setup(seed, svg)
    x0, y0, x1, y1 = PANEL
    dens = lambda x, y: np.clip(0.78 + 0.25 * nz.fbm(x * 0.004, y * 0.004 + 9), 0, 1)
    hatch(cv, rng, nz, angle=0, spacing=16, width=5.5, density=dens, dash_freq=0.025,
          rect=(x0, y0 + 10, x1 + 20, y1 - 30), width_by_density=False)
    sun(cv, rng, 455, 470)
    cloud(cv, 425, 525, 1010, 200, s(), peak=0.3, sharpness=1.0, lumpiness=0.6, strays=20)
    cloud(cv, 880, 610, 300, 45, s(), strays=6)
    cloud(cv, 990, 655, 70, 30, s(), strays=0)
    cloud(cv, 350, 1100, 1000, 300, s(), peak=0.45, sharpness=1.7)
    cloud(cv, 600, 1205, 115, 45, s(), strays=3)
    cloud(cv, 840, 1310, 490, 140, s(), peak=0.5)
    trees = treeline(cv, rng, nz)
    water(cv, rng, trees)
    return cv


def scene_rain(seed=0, svg=False):
    cv, rng, nz, s = _setup(seed, svg)
    x0, y0, x1, y1 = PANEL
    specs = [(20, 610, 1110, 560, dict(peak=0.4, sharpness=1.1)),
             (540, 745, 900, 180, dict(peak=0.6, sharpness=0.9)),
             (800, 1065, 660, 230, dict(peak=0.4)),
             (570, 1215, 530, 130, dict(peak=0.35))]
    # rain starts at the base of the highest cloud covering each column
    xs = np.arange(0, W, 4.0)
    start = np.full(xs.shape, y0 + 600.0)
    for cx, by, cw, ch, _ in specs:
        cov = (xs > cx + cw * 0.08) & (xs < cx + cw * 0.92)
        start = np.where(cov, np.minimum(start, by - ch * 0.4), start)
    start += nz.fbm(xs * 0.02, 1.0) * 60
    def dens(x, y):
        st = np.interp(x, xs, start)
        return np.where(y > st, np.clip(0.75 + 0.3 * nz.fbm(x * 0.01, y * 0.003), 0, 1), 0)
    hatch(cv, rng, nz, angle=90, spacing=13, width=4.2, density=dens, dash_freq=0.012,
          rect=(x0, y0 - 80, x1, y1 + 60), ragged=0, width_by_density=False)
    for cx, by, cw, ch, kw in specs:
        cloud(cv, cx, by, cw, ch, s(), **kw)
    trees = treeline(cv, rng, nz)
    water(cv, rng, trees)
    return cv


def scene_storm(seed=0, svg=False, cap=False):
    cv, rng, nz, s = _setup(seed, svg)
    x0, y0, x1, y1 = PANEL
    top = y0 + (130 if cap else -60)
    span = y1 - top

    def heavy(x, y):     # near-solid at the top, falling off toward the trees
        f = 1 - np.clip((y - top) / (span * 0.78), 0, 1) ** 2.2
        return np.clip(f * (1.05 + 0.35 * nz.fbm(x * 0.006, y * 0.006 + 4)), 0, 1)

    def light(x, y):     # fine crosshatch band that takes over lower down
        t = (y - top) / span
        return np.clip(1.25 - 2.2 * abs(t - 0.62), 0, 1) * 0.9

    r = (x0 - 20, top, x1 + 50, y1 - 40)
    hatch(cv, rng, nz, angle=45, spacing=7.5, width=6, density=heavy, rect=r, dash_freq=0.03)
    hatch(cv, rng, nz, angle=-45, spacing=9, width=3, density=lambda x, y: heavy(x, y) * 0.8,
          rect=r, dash_freq=0.04)
    hatch(cv, rng, nz, angle=45, spacing=5, width=1.1, density=light, rect=r, dash_freq=0.05)
    hatch(cv, rng, nz, angle=-45, spacing=5, width=1.1, density=light, rect=r, dash_freq=0.05)
    if cap:
        cloud(cv, 300, 560, 1150, 400, s(), peak=0.45, sharpness=1.2, strays=50)
        cloud(cv, 530, 900, 620, 170, s(), peak=0.5, strays=0, volume=1.4)
        cloud(cv, 160, 1440, 520, 420, s(), peak=0.75, sharpness=1.6, strays=10)
        cloud(cv, 700, 1240, 380, 130, s(), strays=0)
    else:
        cloud(cv, 450, 580, 260, 110, s(), strays=10)
        cloud(cv, 760, 870, 560, 420, s(), peak=0.55, sharpness=1.2, strays=20)
        cloud(cv, 540, 950, 380, 130, s(), strays=0)
        cloud(cv, 520, 1200, 760, 140, s(), peak=0.4, sharpness=0.8, strays=0)
        cloud(cv, 360, 1480, 560, 190, s(), peak=0.3, strays=0)
        cloud(cv, 880, 1420, 450, 170, s(), peak=0.45, strays=0)
    trees = treeline(cv, rng, nz)
    water(cv, rng, trees)
    return cv


def scene_showers(seed=0, svg=False):
    cv, rng, nz, s = _setup(seed, svg)
    x0, y0, x1, y1 = PANEL

    def blobs(spec):
        def f(x, y):
            v = 0
            for bx, by, sx, sy, a in spec:
                v = v + a * np.exp(-(((x - bx) / sx) ** 2 + ((y - by) / sy) ** 2))
            return np.clip(v + 0.2 * nz.fbm(x * 0.01, y * 0.01), 0, 1)
        return f

    upper = blobs([(530, 470, 140, 100, 1.1), (1200, 520, 160, 150, 1.2),
                   (950, 900, 240, 140, 1.1)])
    hatch(cv, rng, nz, angle=-45, spacing=14, width=3.4, density=upper, dash_freq=0.035,
          rect=(x0, y0 - 20, x1 + 120, y0 + 720))
    lower = blobs([(720, 1450, 380, 230, 1.2)])
    hatch(cv, rng, nz, angle=45, spacing=10, width=1.3, density=lower, dash_freq=0.04,
          rect=(x0, y0 + 780, x1 - 60, y1 - 40), width_by_density=False)
    cloud(cv, 690, 270, 460, 30, s(), strays=0)
    cloud(cv, 560, 715, 900, 330, s(), peak=0.45, sharpness=1.5, strays=20)
    cloud(cv, 480, 600, 130, 30, s(), strays=2)
    cloud(cv, 620, 815, 220, 55, s(), strays=0)
    cloud(cv, 360, 1055, 960, 110, s(), sharpness=0.7, lumpiness=0.7, strays=8)
    cloud(cv, 290, 1135, 760, 70, s(), sharpness=0.7, strays=0)
    cloud(cv, 1000, 1400, 80, 22, s(), strays=0)
    trees = treeline(cv, rng, nz, tall=10)
    water(cv, rng, trees)
    return cv


PRESETS = {"clear": scene_clear, "rain": scene_rain, "storm": scene_storm,
           "storm_cap": lambda seed=0, svg=False: scene_storm(seed, svg, cap=True),
           "showers": scene_showers}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--svg", action="store_true")
    ap.add_argument("--size", default="3600x5400", help="SVG output size WxH in px")
    a = ap.parse_args()
    for name in ([a.preset] if a.preset else PRESETS):
        cv = PRESETS[name](a.seed, svg=a.svg)
        print("wrote", cv.render(f"scene_{name}.png", a.seed))
        if a.svg:
            size = tuple(int(v) for v in a.size.lower().split("x"))
            print("wrote", cv.save_svg(f"scene_{name}.svg", size))
