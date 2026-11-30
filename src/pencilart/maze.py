#!/usr/bin/env python3
"""
lighthouse_maze.py - procedurally generate an isometric "seaside town" maze
with a lighthouse, in the style of a cozy night-time illustrated maze.

Features
  * Perfect maze (recursive backtracker) carved on raised white walkways
  * Walkways change elevation; height changes are drawn as staircases
    with little glowing golden railings
  * Gaps between paths are sunken gardens: trees, bushes, flowers, and
    small houses with red roofs and lit windows
  * Night sky with stars, crescent moon, clouds, ocean, and a striped
    lighthouse sweeping its beam across the sky

Output: a single SVG file. Requires only the Python standard library.

Usage
  python lighthouse_maze.py                      # maze.svg, 3600x5400, random seed
  python lighthouse_maze.py --seed 42 -o m.svg   # reproducible
  python lighthouse_maze.py --tile 90            # smaller tiles = bigger maze
"""

import argparse
import math
import random
from collections import deque


# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
PATH_TOP = (246, 240, 244)
PATH_LEFT = (196, 190, 236)     # face toward +y (lower-left on screen)
PATH_RIGHT = (164, 156, 222)    # face toward +x (lower-right on screen)
STEP_EDGE = (222, 214, 236)

GROUND_TOP = (62, 140, 88)
GROUND_LEFT = (92, 84, 160)
GROUND_RIGHT = (74, 66, 140)

TREE_DARK = [(34, 110, 104), (40, 124, 112), (30, 98, 96)]
TREE_LIGHT = [(64, 160, 128), (72, 170, 120)]
BUSH = [(70, 160, 80), (88, 176, 86), (56, 146, 78)]
FLOWERS = [(250, 180, 200), (255, 255, 255), (255, 210, 225), (250, 240, 200)]

HOUSE_LEFT = (122, 104, 178)
HOUSE_RIGHT = (96, 80, 152)
ROOF_A = (236, 104, 76)
ROOF_B = (204, 78, 62)
ROOF_C = (246, 130, 96)
WINDOW = (255, 214, 120)

GOLD = (246, 196, 92)
GOLD_DARK = (206, 150, 60)

SKY_TOP = (36, 38, 108)
SKY_BOTTOM = (54, 58, 140)
CLOUD_1 = (124, 118, 210)
CLOUD_2 = (150, 146, 228)
SEA = (54, 64, 150)
SEA_LIGHT = (84, 96, 178)
MOON = (255, 226, 140)



def lerp(a, b, t):
    return a + (b - a) * t


def lerp_col(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))


def shade(c, f):
    return tuple(max(0, min(255, int(v * f))) for v in c)


# --------------------------------------------------------------------------
# Maze generation
# --------------------------------------------------------------------------
class Maze:
    """Cells live at odd tile coordinates in a (2n+1) tile grid.

    tile_kind[(i, j)] in {"path", "stair"} for walkable tiles; everything
    else is garden.  tile_z gives the walkway height; stairs carry a
    (z_from, z_to, axis, sign) record.
    """

    def __init__(self, cells, rng, max_level=2, climb_prob=0.18):
        self.cells = cells                  # set of (ci, cj) cell coords
        self.rng = rng
        self.max_level = max_level
        self.climb_prob = climb_prob
        self.level = {}
        self.parent = {}
        self.tile_kind = {}
        self.tile_z = {}
        self.stairs = {}

    @staticmethod
    def level_z(level):
        return 0.5 + 0.38 * level

    @staticmethod
    def cell_tile(c):
        return (2 * c[0] + 1, 2 * c[1] + 1)

    def carve(self, start):
        rng = self.rng
        self.level[start] = rng.randint(0, self.max_level)
        self.parent[start] = None
        self._mark_cell(start)
        stack = [start]
        while stack:
            cur = stack[-1]
            nbrs = []
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (cur[0] + d[0], cur[1] + d[1])
                if n in self.cells and n not in self.level:
                    nbrs.append((n, d))
            if not nbrs:
                stack.pop()
                continue
            n, d = rng.choice(nbrs)
            lv = self.level[cur]
            if rng.random() < self.climb_prob:
                lv += rng.choice((-1, 1))
                lv = max(0, min(self.max_level, lv))
            self.level[n] = lv
            self.parent[n] = cur
            self._mark_cell(n)
            self._mark_passage(cur, n, d)
            stack.append(n)

    def _mark_cell(self, c):
        t = self.cell_tile(c)
        self.tile_kind[t] = "path"
        self.tile_z[t] = self.level_z(self.level[c])

    def _mark_passage(self, a, b, d):
        ta = self.cell_tile(a)
        t = (ta[0] + d[0], ta[1] + d[1])
        za, zb = self.level_z(self.level[a]), self.level_z(self.level[b])
        if abs(za - zb) < 1e-6:
            self.tile_kind[t] = "path"
            self.tile_z[t] = za
        else:
            self.tile_kind[t] = "stair"
            self.tile_z[t] = max(za, zb)
            axis = 0 if d[0] != 0 else 1
            sign = d[0] if axis == 0 else d[1]
            # z at the low-coordinate end and at the high-coordinate end
            z_lo, z_hi = (za, zb) if sign > 0 else (zb, za)
            self.stairs[t] = (axis, z_lo, z_hi)


def hexc(c):
    return "#%02x%02x%02x" % tuple(int(v) for v in c[:3])


def fmt(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


class SVGDraw:
    """Tiny stand-in for PIL.ImageDraw that records SVG elements."""

    def __init__(self):
        self.out = []

    def raw(self, s):
        self.out.append(s)

    def polygon(self, pts, fill=None, outline=None):
        p = " ".join(f"{fmt(x)},{fmt(y)}" for x, y in pts)
        st = f' stroke="{hexc(outline)}"' if outline else ""
        self.out.append(f'<polygon points="{p}" fill="{hexc(fill)}"{st}/>')

    def ellipse(self, box, fill=None):
        x0, y0, x1, y1 = box
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2
        if abs(rx - ry) < 1e-6:
            self.out.append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(rx)}" fill="{hexc(fill)}"/>')
        else:
            self.out.append(f'<ellipse cx="{fmt(cx)}" cy="{fmt(cy)}" rx="{fmt(rx)}" ry="{fmt(ry)}" '
                            f'fill="{hexc(fill)}"/>')

    def rectangle(self, box, fill=None):
        x0, y0, x1, y1 = box
        self.out.append(f'<rect x="{fmt(min(x0, x1))}" y="{fmt(min(y0, y1))}" width="{fmt(abs(x1 - x0))}" '
                        f'height="{fmt(abs(y1 - y0))}" fill="{hexc(fill)}"/>')

    def line(self, pts, fill=None, width=1):
        p = " ".join(f"{fmt(x)},{fmt(y)}" for x, y in pts)
        self.out.append(f'<polyline points="{p}" fill="none" stroke="{hexc(fill)}" '
                        f'stroke-width="{fmt(width)}" stroke-linecap="round" stroke-linejoin="round"/>')


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------
class Renderer:
    def __init__(self, width, height, tile, seed):
        self.W, self.H = width, height
        self.ss = width / 1080             # detail scale (design was made at 1080 px wide)
        self.tw = tile                     # tile diamond width (px)
        self.th = tile / 2                 # tile diamond height
        self.zh = tile / 2                 # px per unit of height
        self.rng = random.Random(seed)
        self.seed = seed
        self.size = (width, height)

        W, H = width, height
        # leave enough sky for the lighthouse to stand tall
        self.horizon = int(max(H * 0.115, tile * 5.4))
        self.land_top = int(self.horizon + H * 0.02)

        # grid big enough that its diamond covers the canvas
        self.N = int(math.ceil(W / self.tw + H / self.th)) + 6
        if self.N % 2 == 0:
            self.N += 1
        self.ox = W / 2
        self.oy = H / 2 - (self.N / 2) * self.th + self.land_top * 0.35

        self.defs = []
        self.d = SVGDraw()                 # main painting, in painter's order
        self.gd = SVGDraw()                # glow sources (blurred + screen-blended)

    # --- projection --------------------------------------------------------
    def P(self, x, y, z=0.0):
        return (self.ox + (x - y) * self.tw / 2,
                self.oy + (x + y) * self.th / 2 - z * self.zh)

    def tile_center(self, i, j, z=0.0):
        return self.P(i + 0.5, j + 0.5, z)

    # --- primitives --------------------------------------------------------
    def box(self, x0, y0, x1, y1, z0, z1, top, left, right, outline=None):
        P, d = self.P, self.d
        d.polygon([P(x0, y1, z0), P(x1, y1, z0), P(x1, y1, z1), P(x0, y1, z1)], fill=left)
        d.polygon([P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)], fill=right)
        d.polygon([P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)],
                  fill=top, outline=outline)

    def circle(self, draw, cx, cy, r, fill):
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)

    # --- background --------------------------------------------------------
    def draw_sky(self, lamp):
        W, H = self.size
        d, ss, rng = self.d, self.ss, self.rng
        self.defs.append(
            f'<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{hexc(SKY_TOP)}"/>'
            f'<stop offset="1" stop-color="{hexc(SKY_BOTTOM)}"/></linearGradient>')
        d.raw(f'<rect x="0" y="0" width="{W}" height="{self.horizon + 1}" fill="url(#sky)"/>')

        for _ in range(int(45 * W / 1080)):
            x, y = rng.uniform(0, W), rng.uniform(0, self.horizon * 0.85)
            r = rng.choice((1, 1, 1, 2)) * ss * 0.6
            self.circle(d, x, y, r, (230, 230, 255))
        for _ in range(6):  # a few twinkles
            x, y = rng.uniform(0, W), rng.uniform(0, self.horizon * 0.8)
            s = 5 * ss
            d.line([(x - s, y), (x + s, y)], fill=(240, 240, 255), width=ss)
            d.line([(x, y - s), (x, y + s)], fill=(240, 240, 255), width=ss)

        # crescent moon (circle minus offset circle, via a mask)
        mx, my, mr = W * 0.13, self.horizon * 0.26, 13 * ss
        self.circle(self.gd, mx, my, mr * 2.2, (70, 60, 30))
        self.defs.append(
            f'<mask id="moonmask"><rect x="0" y="0" width="{W}" height="{H}" fill="#fff"/>'
            f'<circle cx="{fmt(mx + mr * 0.45)}" cy="{fmt(my - mr * 0.35)}" r="{fmt(mr * 0.9)}" fill="#000"/></mask>')
        d.raw(f'<circle cx="{fmt(mx)}" cy="{fmt(my)}" r="{fmt(mr)}" fill="{hexc(MOON)}" mask="url(#moonmask)"/>')

        # lighthouse beam, fading out away from the lamp
        if lamp:
            lx, ly = lamp
            # Aimed straight left, level with the horizon (90 degrees from
            # the tower), spreading evenly above and below that line.
            edge = 0
            dist = max(1.0, lx)
            half = 0.09 * dist                                 # beam spread
            # keep the lower edge above the clouds so it never reaches the land
            y_low = min(ly + half, self.horizon - 12 * ss)
            y_up = ly - half
            self.defs.append(
                f'<linearGradient id="beam" gradientUnits="userSpaceOnUse" '
                f'x1="{fmt(edge)}" y1="0" x2="{fmt(lx)}" y2="0">'
                f'<stop offset="0" stop-color="#ffe2a0" stop-opacity="0.12"/>'
                f'<stop offset="1" stop-color="#ffe2a0" stop-opacity="0.6"/></linearGradient>'
                f'<filter id="beamblur" filterUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}">'
                f'<feGaussianBlur stdDeviation="{fmt(3 * ss)}"/></filter>')
            pts = [(lx, ly - 4 * ss), (lx, ly + 4 * ss), (edge, y_low), (edge, y_up)]
            p = " ".join(f"{fmt(x)},{fmt(y)}" for x, y in pts)
            d.raw(f'<polygon points="{p}" fill="url(#beam)" filter="url(#beamblur)"/>')

        # sea
        d.rectangle([0, self.horizon, W, H], fill=SEA)
        for _ in range(int(W / (25 * ss))):
            y = rng.uniform(self.horizon + 6 * ss, self.land_top + 60 * ss)
            x = rng.uniform(0, W)
            L = rng.uniform(6, 22) * ss
            d.line([(x, y), (x + L, y)], fill=SEA_LIGHT, width=ss)
        for k in range(10):  # moon reflection
            y = self.horizon + 6 * ss + k * 3.5 * ss
            L = rng.uniform(3, 9) * ss
            d.line([(mx - L, y), (mx + L, y)], fill=(200, 190, 160), width=ss)

        # clouds along the horizon
        x = -20 * ss
        while x < W + 40 * ss:
            r = rng.uniform(14, 30) * ss
            self.circle(d, x, self.horizon - r * 0.15, r, CLOUD_1)
            x += r * 1.1
        x = -10 * ss
        while x < W + 40 * ss:
            r = rng.uniform(8, 16) * ss
            self.circle(d, x, self.horizon + r * 0.15, r, CLOUD_2)
            x += r * 1.3
        d.rectangle([0, self.horizon + 6 * ss, W, self.horizon + 12 * ss], fill=SEA)

    def to_svg(self):
        W, H = self.size
        ss = self.ss
        filt = lambda fid, sd: (f'<filter id="{fid}" filterUnits="userSpaceOnUse" x="0" y="0" '
                                f'width="{W}" height="{H}"><feGaussianBlur stdDeviation="{fmt(sd)}"/></filter>')
        defs = self.defs + [filt("glowbig", 6 * ss), filt("glowsmall", 2 * ss),
                            '<g id="glowsrc">' + "".join(self.gd.out) + "</g>"]
        return "\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
            "<defs>" + "".join(defs) + "</defs>",
            f'<clipPath id="frame"><rect x="0" y="0" width="{W}" height="{H}"/></clipPath>',
            '<g clip-path="url(#frame)">',
            *self.d.out,
            '<use href="#glowsrc" xlink:href="#glowsrc" filter="url(#glowbig)" style="mix-blend-mode:screen"/>',
            '<use href="#glowsrc" xlink:href="#glowsrc" filter="url(#glowsmall)" style="mix-blend-mode:screen"/>',
            "</g>",
            "</svg>",
        ])

    # --- decorations -------------------------------------------------------
    def flowers(self, i, j, n):
        rng = self.rng
        for _ in range(n):
            x, y = self.P(i + rng.uniform(0.1, 0.9), j + rng.uniform(0.1, 0.9), 0)
            self.circle(self.d, x, y, rng.uniform(0.8, 1.6) * self.ss, rng.choice(FLOWERS))

    def tree(self, x, y, size):
        """Round canopy tree at world position (x, y) on the ground."""
        rng, d = self.rng, self.d
        cx, cy = self.P(x, y, 0)
        r = self.tw * 0.24 * size
        d.line([(cx, cy), (cx, cy - r * 0.6)], fill=(70, 52, 60), width=max(1, int(self.ss * 1.5)))
        cy -= r * 0.9
        base = rng.choice(TREE_DARK)
        for k in range(3):
            a = k * 2.1 + rng.random()
            self.circle(d, cx + math.cos(a) * r * 0.35, cy + math.sin(a) * r * 0.25, r * 0.75, base)
        self.circle(d, cx - r * 0.2, cy - r * 0.25, r * 0.45, rng.choice(TREE_LIGHT))
        if rng.random() < 0.4:
            self.circle(d, cx + r * 0.25, cy - r * 0.1, r * 0.12, rng.choice(FLOWERS))

    def bush(self, x, y, size):
        rng = self.rng
        cx, cy = self.P(x, y, 0)
        r = self.tw * 0.13 * size
        c = rng.choice(BUSH)
        for k in range(3):
            self.circle(self.d, cx + (k - 1) * r * 0.7, cy - r * 0.6 - (k == 1) * r * 0.3, r, c)
        self.circle(self.d, cx - r * 0.3, cy - r * 1.1, r * 0.4, shade(c, 1.2))
        if rng.random() < 0.6:
            for _ in range(2):
                self.circle(self.d, cx + rng.uniform(-r, r), cy - rng.uniform(0.3, 1.3) * r,
                            0.9 * self.ss, rng.choice(FLOWERS))

    def house(self, i, j):
        rng = self.rng
        m = 0.06
        x0, y0, x1, y1 = i + m, j + m, i + 1 - m, j + 1 - m
        hz = rng.uniform(0.75, 1.0)
        self.box(x0, y0, x1, y1, 0, hz, HOUSE_RIGHT, HOUSE_LEFT, HOUSE_RIGHT)
        P = self.P
        # lit windows, drawn flat on the wall so they follow its slant
        za, zb = hz * 0.35, hz * 0.62
        for t in (0.3, 0.68):
            for face in ("L", "R"):
                if rng.random() >= 0.8:
                    continue
                if face == "L":      # wall at y = y1, runs along x
                    u0, u1 = lerp(x0, x1, t) - 0.06, lerp(x0, x1, t) + 0.06
                    quad = [P(u0, y1, za), P(u1, y1, za), P(u1, y1, zb), P(u0, y1, zb)]
                else:                # wall at x = x1, runs along y
                    u0, u1 = lerp(y0, y1, t) - 0.06, lerp(y0, y1, t) + 0.06
                    quad = [P(x1, u0, za), P(x1, u1, za), P(x1, u1, zb), P(x1, u0, zb)]
                self.d.polygon(quad, fill=WINDOW)
                cx = sum(p[0] for p in quad) / 4
                cy = sum(p[1] for p in quad) / 4
                self.circle(self.gd, cx, cy, 4 * self.ss, (120, 80, 20))
        # hip roof with a ridge along a random axis
        e = 0.07
        rx0, ry0, rx1, ry1 = x0 - e, y0 - e, x1 + e, y1 + e
        rz = hz + rng.uniform(0.45, 0.6)
        if rng.random() < 0.5:
            r1, r2 = P(lerp(rx0, rx1, 0.3), (ry0 + ry1) / 2, rz), P(lerp(rx0, rx1, 0.7), (ry0 + ry1) / 2, rz)
            faces = [
                ([P(rx0, ry0, hz), P(rx1, ry0, hz), r2, r1], ROOF_C),   # back
                ([P(rx0, ry0, hz), r1, P(rx0, ry1, hz)], ROOF_C),       # back end
                ([P(rx0, ry1, hz), P(rx1, ry1, hz), r2, r1], ROOF_A),   # front-left
                ([P(rx1, ry0, hz), r2, P(rx1, ry1, hz)], ROOF_B),       # front-right end
            ]
        else:
            r1, r2 = P((rx0 + rx1) / 2, lerp(ry0, ry1, 0.3), rz), P((rx0 + rx1) / 2, lerp(ry0, ry1, 0.7), rz)
            faces = [
                ([P(rx0, ry0, hz), P(rx0, ry1, hz), r2, r1], ROOF_C),
                ([P(rx0, ry0, hz), r1, P(rx1, ry0, hz)], ROOF_C),
                ([P(rx1, ry0, hz), P(rx1, ry1, hz), r2, r1], ROOF_B),
                ([P(rx0, ry1, hz), r2, P(rx1, ry1, hz)], ROOF_A),
            ]
        for poly, col in faces:
            self.d.polygon(poly, fill=col)
        self.d.line([r1, r2], fill=shade(ROOF_C, 1.1), width=self.ss)

    def garden(self, i, j, is_house):
        rng = self.rng
        self.flowers(i, j, rng.randint(1, 4))
        if is_house:
            self.house(i, j)
            return
        roll = rng.random()
        spots = [(0.3, 0.3), (0.7, 0.35), (0.35, 0.72), (0.72, 0.72), (0.5, 0.5)]
        rng.shuffle(spots)
        n = 1 if roll < 0.45 else 2 if roll < 0.85 else 0
        items = sorted(spots[: n + 1], key=lambda s: s[0] + s[1])
        for k, (u, v) in enumerate(items):
            if k < n and rng.random() < 0.65:
                self.tree(i + u, j + v, rng.uniform(0.8, 1.15))
            else:
                self.bush(i + u, j + v, rng.uniform(0.8, 1.2))

    def stair(self, i, j, axis, z_lo, z_hi, steps=4):
        for s in range(steps):
            t0, t1 = s / steps, (s + 1) / steps
            h = lerp(z_lo, z_hi, (s + 0.5) / steps)
            if axis == 0:
                self.box(i + t0, j, i + t1, j + 1, 0, h, PATH_TOP, PATH_LEFT, STEP_EDGE)
            else:
                self.box(i, j + t0, i + 1, j + t1, 0, h, PATH_TOP, STEP_EDGE, PATH_RIGHT)
        # golden railing posts at the top of the stairs
        top_t = 0.85 if z_hi > z_lo else 0.15
        zt = max(z_lo, z_hi)
        for side in (0.08, 0.92):
            if axis == 0:
                a = (i + top_t, j + side)
                b = (i + 0.5, j + side)
            else:
                a = (i + side, j + top_t)
                b = (i + side, j + 0.5)
            pa0, pa1 = self.P(a[0], a[1], zt - 0.05), self.P(a[0], a[1], zt + 0.42)
            pb0, pb1 = self.P(b[0], b[1], lerp(z_lo, z_hi, 0.5) - 0.05), self.P(b[0], b[1], lerp(z_lo, z_hi, 0.5) + 0.4)
            w = max(1, int(self.ss * 1.6))
            self.d.line([pa0, pa1], fill=GOLD, width=w)
            self.d.line([pb0, pb1], fill=GOLD, width=w)
            self.d.line([pa1, pb1], fill=GOLD, width=w)
            mid = self.P(a[0], a[1], zt + 0.22)
            self.d.line([mid, self.P(b[0], b[1], lerp(z_lo, z_hi, 0.5) + 0.2)], fill=GOLD_DARK, width=w)
            self.circle(self.gd, pa1[0], pa1[1], 6 * self.ss, (110, 80, 30))

    def lighthouse(self, i, j, z):
        """Draw a striped lighthouse standing on tile (i, j). Returns lamp xy."""
        d, ss = self.d, self.ss
        self.box(i - 0.15, j - 0.15, i + 1.15, j + 1.15, 0, z, PATH_TOP, PATH_LEFT, PATH_RIGHT)
        bx, by = self.tile_center(i, j, z)
        rb, rt = self.tw * 0.62, self.tw * 0.46
        height = self.tower_height(by)
        bands = 6
        ell = 0.5  # ellipse squash for iso cylinder
        for k in range(bands):
            y0 = by - height * k / bands
            y1 = by - height * (k + 1) / bands
            r0 = lerp(rb, rt, k / bands)
            r1 = lerp(rb, rt, (k + 1) / bands)
            col = (238, 92, 84) if k % 2 else (246, 242, 248)
            dark = shade(col, 0.82)
            # body of the band: polygon with curved bottom
            pts_l, pts_r = [], []
            for a in range(0, 181, 15):
                t = math.radians(a)
                pts_l.append((bx - r0 * math.cos(t), y0 + r0 * ell * math.sin(t)))
            top_pts = [(bx + r1, y1), (bx - r1, y1)]
            poly = pts_l + top_pts
            d.polygon(poly, fill=col)
            # shaded right third
            shade_pts = [(bx + r0 * 0.35, y0 + r0 * ell * 0.94)]
            for a in range(70, -1, -10):
                t = math.radians(a)
                shade_pts.append((bx + r0 * math.cos(t), y0 + r0 * ell * math.sin(t)))
            shade_pts += [(bx + r1, y1), (bx + r1 * 0.35, y1)]
            d.polygon(shade_pts, fill=dark)
        # windows
        for k in (1, 3, 4):
            wy = by - height * (k + 0.5) / bands
            d.rectangle([bx - 3 * ss, wy - 5 * ss, bx + 3 * ss, wy + 5 * ss], fill=WINDOW)
            self.circle(self.gd, bx, wy, 7 * ss, (120, 90, 30))
        topy = by - height
        # gallery
        d.ellipse([bx - rt * 1.35, topy - rt * 0.5, bx + rt * 1.35, topy + rt * 0.5], fill=(70, 64, 120))
        d.ellipse([bx - rt * 1.3, topy - rt * 0.55, bx + rt * 1.3, topy + rt * 0.4], fill=(110, 104, 170))
        # lamp room
        lr = rt * 0.95
        lh = self.tw * 0.85
        d.rectangle([bx - lr, topy - lh, bx + lr, topy], fill=(255, 230, 140))
        d.rectangle([bx + lr * 0.35, topy - lh, bx + lr, topy], fill=(240, 196, 96))
        for xk in (-0.35, 0.35):
            d.line([(bx + lr * xk, topy - lh), (bx + lr * xk, topy)], fill=(200, 150, 70), width=ss)
        lamp = (bx, topy - lh * 0.5)
        self.circle(self.gd, lamp[0], lamp[1], 34 * ss, (200, 160, 70))
        self.circle(self.gd, lamp[0], lamp[1], 16 * ss, (255, 220, 140))
        # roof
        d.polygon([(bx - lr * 1.3, topy - lh), (bx + lr * 1.3, topy - lh), (bx, topy - lh - self.tw * 0.65)],
                  fill=ROOF_A)
        d.polygon([(bx, topy - lh), (bx + lr * 1.3, topy - lh), (bx, topy - lh - self.tw * 0.65)],
                  fill=ROOF_B)
        d.ellipse([bx - 3 * ss, topy - lh - self.tw * 0.65 - 5 * ss, bx + 3 * ss,
                   topy - lh - self.tw * 0.65 + 1 * ss], fill=GOLD)
        return lamp

    def tower_height(self, base_y):
        # as tall as looks right, but keep the roof tip inside the picture
        room = base_y - self.H * 0.035 - self.tw * (0.85 + 0.65)
        return max(self.tw * 2.5, min(self.tw * 5.2, room))

    def lamp_position(self, i, j, z):
        bx, by = self.tile_center(i, j, z)
        return (bx, by - self.tower_height(by) - self.tw * 0.85 * 0.5)


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------
def generate(width, height, tile, seed, house_prob, climb_prob, levels):
    R = Renderer(width, height, tile, seed)
    rng = R.rng
    W, H = R.size
    N = R.N
    ncell = (N - 1) // 2
    margin = R.tw * 0.5

    def on_canvas(i, j, pad):
        x, y = R.tile_center(i, j, 0)
        return -pad <= x <= W + pad and R.land_top - pad * 0.2 <= y <= H + pad

    # Coastline: jagged land edge just below the horizon
    coast = {}
    def is_land(i, j):
        x, y = R.tile_center(i, j, 0)
        k = (i - j)
        if k not in coast:
            coast[k] = rng.uniform(0, 2.5) * R.th
        return y >= R.land_top + coast[k]

    # Maze cells: everything whose tile sits on visible land
    cells = set()
    for ci in range(ncell):
        for cj in range(ncell):
            ti, tj = 2 * ci + 1, 2 * cj + 1
            x, y = R.tile_center(ti, tj, 0)
            if (margin * 0.3 <= x <= W - margin * 0.3 and
                    R.land_top + 2.2 * R.th <= y <= H - R.th * 0.5 and is_land(ti, tj)):
                cells.add((ci, cj))

    # Lighthouse: a cell near the top, to the right of centre
    def score_lh(c):
        x, y = R.tile_center(*Maze.cell_tile(c))
        return abs(x - W * 0.72) / W + abs(y - (R.land_top + 4 * R.th)) / H * 3
    lh_cell = min(cells, key=score_lh)
    blocked = {(lh_cell[0] + a, lh_cell[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
               if abs(a) + abs(b) <= 1}
    maze_cells = cells - blocked

    # Keep only the largest connected component
    def component(seed_c):
        seen, q = {seed_c}, deque([seed_c])
        while q:
            c = q.popleft()
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c[0] + d[0], c[1] + d[1])
                if n in maze_cells and n not in seen:
                    seen.add(n)
                    q.append(n)
        return seen
    best, todo = set(), set(maze_cells)
    while todo:
        comp = component(next(iter(todo)))
        todo -= comp
        if len(comp) > len(best):
            best = comp
    maze_cells = best

    # Maze is carved from the bottom; the lighthouse plaza height matches
    # the cell nearest to it.
    def screen(c):
        return R.tile_center(*Maze.cell_tile(c))
    start = max(maze_cells, key=lambda c: screen(c)[1] - abs(screen(c)[0] - W * 0.33) * 0.8)
    lx, ly = screen(lh_cell)
    finish = min(maze_cells, key=lambda c: (screen(c)[0] - (lx - R.tw * 2.5)) ** 2 + (screen(c)[1] - ly) ** 2)

    maze = Maze(maze_cells, rng, max_level=levels - 1, climb_prob=climb_prob)
    maze.carve(start)
    lh_tile = Maze.cell_tile(lh_cell)
    lh_z = maze.tile_z[Maze.cell_tile(finish)]

    # ------------------------------------------------------------- draw
    R.draw_sky(R.lamp_position(*lh_tile, lh_z))

    tiles = []
    for i in range(N):
        for j in range(N):
            if on_canvas(i, j, R.tw * 2) and is_land(i, j):
                tiles.append((i + j, i, j))
    tiles.sort()

    lamp = None
    for _, i, j in tiles:
        kind = maze.tile_kind.get((i, j))
        if (i, j) == lh_tile:
            R.box(i, j, i + 1, j + 1, -0.6, 0, GROUND_TOP, GROUND_LEFT, GROUND_RIGHT)
            lamp = R.lighthouse(i, j, lh_z)
        elif kind == "path":
            R.box(i, j, i + 1, j + 1, -0.6, maze.tile_z[(i, j)], PATH_TOP, PATH_LEFT, PATH_RIGHT)
        elif kind == "stair":
            R.box(i, j, i + 1, j + 1, -0.6, 0, PATH_TOP, PATH_LEFT, PATH_RIGHT)
            R.stair(i, j, *maze.stairs[(i, j)])
        else:
            R.box(i, j, i + 1, j + 1, -0.6, 0, GROUND_TOP, GROUND_LEFT, GROUND_RIGHT)
            near_lh = abs(i - lh_tile[0]) <= 1 and abs(j - lh_tile[1]) <= 1
            R.garden(i, j, (not near_lh) and rng.random() < house_prob)

    return R.to_svg(), len(maze_cells)


def main():
    ap = argparse.ArgumentParser(description="Generate an isometric lighthouse maze.")
    ap.add_argument("-o", "--output", default="maze.svg")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--width", type=int, default=3600)
    ap.add_argument("--height", type=int, default=5400)
    ap.add_argument("--tile", type=float, default=None,
                    help="tile width in px; smaller = bigger maze (default: width / 27)")
    ap.add_argument("--houses", type=float, default=0.07, help="chance a garden tile gets a house")
    ap.add_argument("--climb", type=float, default=0.2, help="chance a corridor changes level")
    ap.add_argument("--levels", type=int, default=3, help="number of walkway height levels")
    a = ap.parse_args()

    seed = a.seed if a.seed is not None else random.randrange(1 << 30)
    tile = a.tile or a.width / 27
    svg, ncells = generate(a.width, a.height, tile, seed,
                            a.houses, a.climb, max(1, a.levels))
    with open(a.output, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"seed {seed}: {ncells} cells -> {a.output}")


if __name__ == "__main__":
    main()
