#!/usr/bin/env python3
"""
Procedural "engraved orbits" poster generator -- SVG version with texture presets.

Painted in layers, back to front:

    1. background
    2. sun            orange disc + dark blotch shapes
    3. orbits         plain stroked circles around the sun's centre
    4. planets        each one: a background-coloured halo disc (hides the orbits
                      behind it), a base disc in the planet's colour, then its
                      texture preset, clipped to the disc. Ringed planets also
                      draw the back half of their ring before the planet and the
                      front half after it.

Every planet gets a random texture preset (see PRESETS) and a muted palette
inspired by a real planet or moon (see PALETTES). The ink is always the dark
background colour, so everything reads as one print.

Requires: numpy

    python orbits_svg.py                     # random seed (printed) -> orbits_<seed>.svg
    python orbits_svg.py --seed 42           # numbers are used as-is
    python orbits_svg.py --seed "hello world"   # any text / emoji is hashed to a number
    python orbits_svg.py --seed "🪐🌕"
    python orbits_svg.py --count 10
    python orbits_svg.py --preset swirl      # force one preset on every planet
    python orbits_svg.py --catalog           # one sample of every preset
"""
import argparse
import hashlib
import math
import random
import re
import unicodedata
from types import SimpleNamespace

import numpy as np

# --------------------------------------------------------------------------- colours
BG = "#2e2f29"        # dark olive background; also the ink of every engraving
CREAM = "#dad6b2"     # orbit lines
SUN = "#d94f22"
SUN_SPOT = "#5a2a1c"

# (name, base fill, accent, weight). Muted / sepia takes on real bodies.
PALETTES = [
    ("moon",    "#dad6b2", "#a9a17f", 4),   # the classic cream
    ("mercury", "#c2baa7", "#8a8170", 1),
    ("venus",   "#e0cb94", "#b8955c", 1),
    ("earth",   "#9fb2a2", "#c9bf98", 1),   # sea-grey with sandy accent
    ("mars",    "#c46a43", "#7e3a24", 1),
    ("jupiter", "#d9bf95", "#a9714a", 1),
    ("saturn",  "#dfc78e", "#b4935c", 1),
    ("uranus",  "#adc4ba", "#7f9c92", 1),
    ("neptune", "#7d96a0", "#4f6a77", 1),
    ("io",      "#d6c46b", "#a7793b", 1),
    ("europa",  "#ddd3bd", "#9a6a4c", 1),   # pale ice, rusty accent
    ("pluto",   "#d6b496", "#9c6f55", 1),
]


# --------------------------------------------------------------------------- noise
class ValueNoise3D:
    """Smooth 3D value noise + fBm."""

    def __init__(self, rng, size=64):
        self.size = size
        self.table = rng.random((size, size, size))

    def __call__(self, x, y, z):
        s, T = self.size, self.table
        xi, yi, zi = (np.floor(a).astype(int) for a in (x, y, z))
        u, v, w = ((a - i) ** 2 * (3 - 2 * (a - i)) for a, i in ((x, xi), (y, yi), (z, zi)))
        x0, y0, z0 = xi % s, yi % s, zi % s
        x1, y1, z1 = (x0 + 1) % s, (y0 + 1) % s, (z0 + 1) % s

        def lerp(a, b, t):
            return a + t * (b - a)

        return lerp(
            lerp(lerp(T[x0, y0, z0], T[x1, y0, z0], u), lerp(T[x0, y1, z0], T[x1, y1, z0], u), v),
            lerp(lerp(T[x0, y0, z1], T[x1, y0, z1], u), lerp(T[x0, y1, z1], T[x1, y1, z1], u), v),
            w,
        )

    def fbm(self, x, y, z, octaves=4):
        total, amp, freq, norm = 0.0, 1.0, 1.0, 0.0
        for i in range(octaves):
            total = total + amp * self(x * freq + 17.1 * i, y * freq + 3.7 * i, z * freq + 9.3 * i)
            norm += amp
            amp *= 0.5
            freq *= 2.0
        return total / norm

    def at(self, p, freq=1.0, offset=0.0, octaves=4):
        """fBm sampled at 3D points p (n, 3)."""
        p = np.atleast_2d(p) * freq + offset
        return self.fbm(p[:, 0], p[:, 1], p[:, 2], octaves)


# --------------------------------------------------------------------------- small helpers
def fmt(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def path_d(points, close=True):
    pts = " ".join(f"{fmt(x)},{fmt(y)}" for x, y in points)
    return f"M{pts}{'Z' if close else ''}"


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def unit_rows(p):
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def perp_basis(a):
    helper = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(a, helper))
    return u, np.cross(a, u)


def random_axis(rng, zmin, zmax):
    """Unit vector pointing 'up-ish' with a z (towards viewer) in [zmin, zmax]."""
    z = rng.uniform(zmin, zmax)
    ang = -math.pi / 2 + rng.uniform(-0.5, 0.5)          # mostly up in the image
    k = math.sqrt(1 - z * z)
    return np.array([k * math.cos(ang), k * math.sin(ang), z])


def project(b, p):
    """Sphere-surface points (n,3) -> image points. Back-facing ones snap to the outline."""
    p = np.array(p, dtype=float)
    back = p[:, 2] < 0
    if back.any():
        xy = p[back, :2]
        p[back, :2] = xy / np.maximum(np.linalg.norm(xy, axis=1, keepdims=True), 1e-9)
    return np.stack([b["x"] + b["r"] * p[:, 0], b["y"] + b["r"] * p[:, 1]], axis=1)


def shade(p, light):
    return np.clip(p @ light, 0, 1)


def tone(p, light, gamma=1.3, gain=0.95, bias=0.06):
    """Standard engraving darkness: 0 = full light, 1 = solid ink."""
    return (1 - shade(p, light)) ** gamma * gain + bias


def n_lines_for(r, period_px, span=math.pi):
    return max(5, int(span * r / period_px))


def group(paths, fill, extra=""):
    if not paths:
        return ""
    return f'<g fill="{fill}" fill-rule="evenodd"{extra}>' + "".join(f'<path d="{d}"/>' for d in paths) + "</g>"


# --------------------------------------------------------------------------- line families
class Family:
    """A family of curves on the unit sphere: point(s, t) with s = which line, t = along it."""

    def __init__(self, point, t0, t1, closed, length, smin=-1e9, smax=1e9):
        self.point, self.t0, self.t1, self.closed = point, t0, t1, closed
        self.length, self.smin, self.smax = length, smin, smax


def latitude_family(axis, closed=True):
    """Circles of constant angle s from axis (latitudes / contour rings)."""
    A = unit(axis)
    u, v = perp_basis(A)

    def point(s, t):
        return np.cos(s)[:, None] * A + np.sin(s)[:, None] * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)

    return Family(point, 0.0, 2 * math.pi, closed, lambda s: 2 * math.pi * max(abs(math.sin(s)), 0.05),
                  0.0, math.pi)


def engrave(b, fam, s_vals, ds, darkness, warp=None, min_samples=24, step_px=1.5):
    """
    Turn a line family into filled SVG band shapes. Each line k sits at s_vals[k];
    its width (in s units) is darkness(point, k) * ds and can vary along the line.
    warp(points, t) shifts lines sideways, in units of ds.
    Only the front half of the sphere (z >= 0) is kept.
    """
    r = b["r"]
    paths = []
    for k, s0 in enumerate(s_vals):
        n = int(min(2500, max(min_samples, fam.length(s0) * r / step_px)))
        t = np.linspace(fam.t0, fam.t1, n, endpoint=not fam.closed)
        s = np.full(n, float(s0))
        if warp is not None:
            s = s + warp(fam.point(s, t), t) * ds
        c = fam.point(s, t)
        w = np.clip(darkness(c, k), 0, 1) * ds
        key = np.minimum.reduce([c[:, 2], w / ds - 0.03, s - fam.smin, fam.smax - s])
        if (key < 0).all():
            continue

        def edges(ss, tt, ww):
            o = fam.point(np.clip(ss + ww / 2, fam.smin, fam.smax), tt)
            i = fam.point(np.clip(ss - ww / 2, fam.smin, fam.smax), tt)
            return o, i

        if fam.closed and (key >= 0).all():
            o, i = edges(s, t, w)
            paths.append(path_d(project(b, o)) + path_d(project(b, i)))
            continue

        vis = key >= 0
        order = np.arange(n)
        if fam.closed:
            order = np.roll(order, -int(np.argmin(vis)))
        runs, cur = [], []
        for idx in order:
            if vis[idx]:
                cur.append(idx)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)

        def cross(i_in, i_out):
            f = key[i_in] / (key[i_in] - key[i_out])
            ti, to = t[i_in], t[i_out]
            if fam.closed and abs(to - ti) > math.pi:
                to += 2 * math.pi if to < ti else -2 * math.pi
            return edges(np.array([s[i_in] + f * (s[i_out] - s[i_in])]),
                         np.array([ti + f * (to - ti)]),
                         np.array([w[i_in] + f * (w[i_out] - w[i_in])]))

        for run in runs:
            if len(run) < 2:
                continue
            o, i = edges(s[run], t[run], w[run])
            first, last = run[0], run[-1]
            if fam.closed or first > 0:
                a_o, a_i = cross(first, (first - 1) % n)
                o, i = np.vstack([a_o, o]), np.vstack([a_i, i])
            if fam.closed or last < n - 1:
                b_o, b_i = cross(last, (last + 1) % n)
                o, i = np.vstack([o, b_o]), np.vstack([i, b_i])
            paths.append(path_d(np.vstack([project(b, o), project(b, i)[::-1]])))
    return paths


# --------------------------------------------------------------------------- shapes on the surface
def blob(centre, size, noise, nrng, wobble=1.7, freq=2.5, n=64):
    """Wobbly closed shape laid on the sphere around `centre` (3D points)."""
    c = unit(centre)
    e1, e2 = perp_basis(c)
    phi = np.linspace(0, 2 * math.pi, n, endpoint=False)
    if wobble:
        seed = nrng.uniform(0, 50, size=3)
        wob = noise.fbm(np.cos(phi) * freq + seed[0], np.sin(phi) * freq + seed[1], seed[2] + 0 * phi)
        q = size * (1 - wobble / 2 + wobble * wob)
    else:
        q = np.full(n, size)
    p = c + q[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    return unit_rows(p)


def terminator_hatch(b, ctx, threshold=None, period=None):
    """Contour lines that only appear on the shadow side -- shading for flat-fill presets."""
    L, rng = ctx.light, ctx.rng
    thr = threshold or rng.uniform(0.45, 0.6)
    period = period or rng.uniform(4.5, 7.0)
    n = n_lines_for(b["r"], period)
    ctx.info.update(shadow_lines=n, shadow_threshold=thr)
    ds = math.pi / n

    def dark(p, k):
        return np.clip((thr - shade(p, L)) / thr, 0, 1) ** 0.8 * 1.0

    return engrave(b, latitude_family(L), (np.arange(n) + 0.5) * ds, ds, dark)


# =========================================================================== presets
# Each preset returns dict(back=[...], body=[...], front=[...]) of SVG strings.
# body is drawn inside the planet's clip, on top of its base colour.

def p_contour(b, ctx):
    """Contour rings around the highlight."""
    L, rng, noise = ctx.light, ctx.rng, ctx.noise
    n = n_lines_for(b["r"], rng.uniform(5.5, 8.0))
    ds = math.pi / n
    off, wob = rng.uniform(0, 50), rng.uniform(0.2, 1.0)
    ctx.info.update(lines=n, wobble=wob)

    def warp(p, t):
        return (noise.at(p, 2.0, off, 2) - 0.5) * wob

    paths = engrave(b, latitude_family(L), (np.arange(n) + 0.5) * ds, ds,
                    lambda p, k: tone(p, L, 1.2, 1.05, 0.05), warp)
    return dict(body=[group(paths, BG)])


def _bands(b, ctx, pole, turb_range=(1.5, 6.0)):
    """Used by the ringed preset: optional coloured belts + wavy ink lines."""
    L, rng, noise = ctx.light, ctx.rng, ctx.noise
    fam = latitude_family(pole)
    body = []
    off = rng.uniform(0, 50)
    turb = rng.uniform(*turb_range)

    if rng.random() < 0.7:                                   # broad coloured belts
        nb = rng.randint(5, 10)
        dsb = math.pi / nb
        width = rng.uniform(0.3, 0.6)

        def belt_warp(p, t):
            return (noise.at(p, 1.3, off + 7, 3) - 0.5) * 1.2 * turb / 3.75

        belts = engrave(b, fam, (np.arange(nb) + rng.random()) * dsb, dsb,
                        lambda p, k: np.full(len(p), width), belt_warp)
        body.append(group(belts, b["accent"]))
        ctx.info.update(belts=nb, belt_width=width)

    n = n_lines_for(b["r"], rng.uniform(3.2, 4.6))
    ds = math.pi / n
    band = noise.fbm(np.linspace(0, 6, n) + off, np.zeros(n), np.ones(n), 3)
    contrast = rng.uniform(0.3, 0.6)
    ctx.info.update(lines=n, turbulence=turb, band_contrast=contrast)

    def dark(p, k):
        return tone(p, L) + (band[k] - 0.5) * contrast + 0.02

    def warp(p, t):
        return (noise.fbm(p[:, 0] * 1.6 + off, p[:, 1] * 3.0, p[:, 2] * 1.6, 3) - 0.5) * turb

    body.append(group(engrave(b, fam, (np.arange(n) + 0.5) * ds, ds, dark, warp), BG))
    return body


def p_ringed(b, ctx):
    """Planet with an elliptical ring: back half behind the planet, front half over it."""
    rng = ctx.rng
    incl = math.asin(rng.uniform(0.18, 0.42))
    roll = rng.uniform(-0.5, 0.5)
    N = np.array([math.cos(incl) * math.sin(roll), -math.cos(incl) * math.cos(roll), math.sin(incl)])
    body = _bands(b, ctx, N, (0.6, 1.6))         # bands share the ring's axis, kept calm

    e1, e2 = perp_basis(N)
    delta = math.atan2(e2[2], e1[2])                     # ring point is nearest the viewer here
    R0, R1 = rng.uniform(1.3, 1.45), rng.uniform(1.9, b.get("ring_out", 2.3))
    gap = rng.uniform(R0 + 0.15, R1 - 0.2)
    colour = b["fill"] if rng.random() < 0.6 else b["accent"]
    scale = min(max(b["r"] / 60, 0.6), 1.6)
    ctx.info.update(inclination_deg=math.degrees(incl), roll_deg=math.degrees(roll), ring_inner=R0,
                    ring_outer=R1, ring_gap=gap, ring_colour="fill" if colour == b["fill"] else "accent")

    def arc(R, t0, t1, n=160):
        t = np.linspace(t0, t1, n)
        p = R * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)
        return np.stack([b["x"] + b["r"] * p[:, 0], b["y"] + b["r"] * p[:, 1]], axis=1)

    back, front = [], []
    # clean dark band behind the whole ring so orbits don't show through
    ann = path_d(arc(R1 + 0.1, 0, 2 * math.pi)) + path_d(arc(R0 - 0.1, 0, 2 * math.pi))
    back.append(f'<path d="{ann}" fill="{BG}" fill-rule="evenodd"/>')

    R = R0
    while R < R1:
        if not (gap <= R <= gap + 0.12):
            w = rng.uniform(0.6, 2.4) * scale
            for lst, t0 in ((front, delta - math.pi / 2), (back, delta + math.pi / 2)):
                lst.append(f'<path d="{path_d(arc(R, t0, t0 + math.pi), close=False)}" fill="none" '
                           f'stroke="{colour}" stroke-width="{w:.2f}"/>')
        R += rng.uniform(0.045, 0.09)
    return dict(back=back, body=body, front=front)


def p_swirl(b, ctx):
    """Lines that spiral around a pole facing the viewer."""
    L, rng, noise = ctx.light, ctx.rng, ctx.noise
    pole = random_axis(rng, 0.5, 0.85)
    n = n_lines_for(b["r"], rng.uniform(3.6, 6.0))
    ds = math.pi / n
    twist = rng.randint(1, 3) * rng.choice([-1, 1])
    off, wob = rng.uniform(0, 50), rng.uniform(0.5, 2.0)
    ctx.info.update(lines=n, twist=twist, pole_tilt_deg=math.degrees(math.acos(pole[2])), wobble=wob)

    def warp(p, t):
        return twist * t / (2 * math.pi) + (noise.at(p, 1.8, off, 3) - 0.5) * wob

    fam = latitude_family(pole, closed=False)
    s_vals = (np.arange(-abs(twist) - 1, n + abs(twist) + 1) + 0.5) * ds
    paths = engrave(b, fam, s_vals, ds, lambda p, k: tone(p, L, 1.2, 0.95, 0.07), warp)
    return dict(body=[group(paths, BG)])


def p_crosshatch(b, ctx):
    """Latitude lines plus a second, crossing set that only appears in shadow."""
    L, rng = ctx.light, ctx.rng
    pole = random_axis(rng, 0.2, 0.5)
    n = n_lines_for(b["r"], rng.uniform(4.0, 6.5))
    ds = math.pi / n
    first = engrave(b, latitude_family(pole), (np.arange(n) + 0.5) * ds, ds,
                    lambda p, k: tone(p, L, 1.4, 0.75, 0.04))

    perp = unit(np.cross(pole, [0.3, 0.2, 1.0]))
    a1, a2 = math.radians(rng.uniform(50, 75)), math.radians(rng.uniform(50, 75))
    axis2 = unit(math.cos(a1) * pole + math.sin(a2) * perp)
    thr = rng.uniform(0.45, 0.65)
    ctx.info.update(lines=n, cross_angle_deg=math.degrees(math.acos(np.clip(axis2 @ pole, -1, 1))),
                    shadow_threshold=thr)
    second = engrave(b, latitude_family(axis2), (np.arange(n) + 0.5) * ds, ds,
                     lambda p, k: np.clip((thr - shade(p, L)) / thr, 0, 1) ** 0.9 * 0.85)
    return dict(body=[group(first, BG), group(second, BG)])


def p_spotted(b, ctx):
    """Flat colour with irregular blotches, shaded at the edge (like the sun, but lit)."""
    rng, noise, nrng = ctx.rng, ctx.noise, ctx.nrng
    colour = b["accent"] if rng.random() < 0.6 else BG
    big = rng.random() < 0.5
    spots = []
    n_spots = rng.randint(40, 90) if big else rng.randint(90, 160)
    ctx.info.update(spots=n_spots, spot_size="large" if big else "small",
                    spot_colour="accent" if colour == b["accent"] else "ink")
    for _ in range(n_spots):
        c = unit(nrng.normal(size=3))
        if c[2] < -0.2:
            continue
        size = rng.uniform(0.06, 0.2) if big else rng.uniform(0.03, 0.12)
        spots.append(path_d(project(b, blob(c, size, noise, nrng))))
    return dict(body=[group(spots, colour), group(terminator_hatch(b, ctx), BG)])


def p_stipple(b, ctx):
    """Dots whose density follows the shading."""
    L, rng, nrng = ctx.light, ctx.rng, ctx.nrng
    g = rng.uniform(2.0, 2.8) * min(max(b["r"] / 80, 0.8), 1.3)
    xs = np.arange(-b["r"], b["r"], g)
    X, Y = np.meshgrid(xs, xs)
    X = X.ravel() + nrng.uniform(-0.45, 0.45, X.size) * g
    Y = Y.ravel() + nrng.uniform(-0.45, 0.45, Y.size) * g
    nx, ny = X / b["r"], Y / b["r"]
    inside = nx * nx + ny * ny < 1
    nx, ny, X, Y = nx[inside], ny[inside], X[inside], Y[inside]
    p = np.stack([nx, ny, np.sqrt(1 - nx * nx - ny * ny)], axis=1)
    d = np.clip(tone(p, L, 1.15, 1.0, 0.03), 0, 1)
    keep = nrng.random(len(d)) < d
    ctx.info.update(grid=g, dots=int(keep.sum()))
    rad = g * (0.25 + 0.3 * d[keep])
    dots = "".join(f'<circle cx="{fmt(b["x"] + x)}" cy="{fmt(b["y"] + y)}" r="{rr:.2f}"/>'
                   for x, y, rr in zip(X[keep], Y[keep], rad))
    return dict(body=[f'<g fill="{BG}">{dots}</g>'])


def bayer(n):
    """n x n ordered-dither threshold matrix (n a power of 2), values in (0, 1)."""
    m = np.zeros((1, 1))
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / m.size


def p_dither(b, ctx):
    """Shading as round dots on a grid, in an ordered (Bayer) dither pattern."""
    L, rng, noise = ctx.light, ctx.rng, ctx.noise
    size = rng.choice([4, 8, 8])                                   # matrix size
    px = rng.choice([2.5, 3, 3.5]) if b["r"] > 40 else rng.choice([2, 2.5])  # grid spacing
    texture = rng.choice([0.0, 0.0, rng.uniform(0.15, 0.4)])      # optional surface noise
    off = rng.uniform(0, 50)
    M = bayer(size)
    ctx.info.update(matrix=f"{size}x{size}", grid=px, surface_noise=texture)

    n = int(math.ceil(2 * b["r"] / px)) + 1
    x0, y0 = b["x"] - n * px / 2, b["y"] - n * px / 2
    j, i = np.meshgrid(np.arange(n), np.arange(n))                 # i = row, j = col
    nx = (x0 + (j + 0.5) * px - b["x"]) / b["r"]
    ny = (y0 + (i + 0.5) * px - b["y"]) / b["r"]
    rr = nx * nx + ny * ny
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    p = np.stack([nx.ravel(), ny.ravel(), nz.ravel()], axis=1)
    d = tone(p, L, 1.25, 0.92, 0.02).reshape(n, n)
    if texture:
        d = d + (noise.at(p, 2.2, off, 4).reshape(n, n) - 0.5) * 2 * texture
    ink = (d > M[i % size, j % size]) & (rr < 1.08)

    # one round dot per inked cell; radius just over half the diagonal so that
    # fully inked areas close up solid while isolated dots stay round
    rad = px * 0.72
    rows, cols = np.nonzero(ink)
    dots = "".join(f'<circle cx="{fmt(x0 + (c + 0.5) * px)}" cy="{fmt(y0 + (r_ + 0.5) * px)}" r="{rad:.2f}"/>'
                   for r_, c in zip(rows, cols))
    return dict(body=[f'<g fill="{BG}">{dots}</g>'])


PRESETS = {
    "contour": p_contour,
    "ringed": p_ringed,
    "swirl": p_swirl,
    "crosshatch": p_crosshatch,
    "spotted": p_spotted,
    "stipple": p_stipple,
    "dither": p_dither,
}
# which presets suit which size of body
BIG = ["ringed", "swirl", "crosshatch", "stipple", "spotted", "dither"]
MEDIUM = list(PRESETS)
SMALL = ["contour", "spotted", "stipple", "crosshatch", "swirl", "dither"]
TINY = ["contour", "spotted", "stipple", "swirl", "dither"]


# --------------------------------------------------------------------------- drawing
def draw_planet(b, ctx, cid):
    res = PRESETS[b["preset"]](b, ctx)
    b["texture"] = getattr(ctx, "info", {})
    cx, cy, r = fmt(b["x"]), fmt(b["y"]), b["r"]
    out = [f'<g id="planet-{cid}" data-preset="{b["preset"]}" data-palette="{b["palette"]}">']
    out += res.get("back", [])
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{fmt(r + b["halo"])}" fill="{BG}"/>')
    out.append(f'<clipPath id="clip-{cid}"><circle cx="{cx}" cy="{cy}" r="{fmt(r)}"/></clipPath>')
    out.append(f'<g clip-path="url(#clip-{cid})">')
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{fmt(r - 0.6)}" fill="{b["fill"]}"/>')
    out += res.get("body", [])
    out.append("</g>")
    out += res.get("front", [])
    out.append("</g>")
    return out


def draw_sun(b, ctx):
    cx, cy, r = fmt(b["x"]), fmt(b["y"]), fmt(b["r"])
    spots = []
    for _ in range(b["n_spots"]):
        c = unit(ctx.nrng.normal(size=3))
        if c[2] < -0.15:
            continue
        spots.append(path_d(project(b, blob(c, ctx.rng.uniform(0.03, 0.13), ctx.noise, ctx.nrng))))
    return [f'<g id="sun"><clipPath id="clip-sun"><circle cx="{cx}" cy="{cy}" r="{r}"/></clipPath>',
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{SUN}"/>',
            f'<g clip-path="url(#clip-sun)">{group(spots, SUN_SPOT)}</g></g>']


def draw_orbits(sun, o, W):
    def smooth(e0, e1, x):
        t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
        return t * t * (3 - 2 * t)

    dx, dy = math.cos(o["fade_dir"]), math.sin(o["fade_dir"])
    out = [f'<linearGradient id="orbit-fade" gradientUnits="userSpaceOnUse" '
           f'x1="{fmt(sun["x"] - dx * W * 0.3)}" y1="{fmt(sun["y"] - dy * W * 0.3)}" '
           f'x2="{fmt(sun["x"] + dx * W * 1.3)}" y2="{fmt(sun["y"] + dy * W * 1.3)}">'
           f'<stop offset="0" stop-color="{CREAM}" stop-opacity="0.55"/>'
           f'<stop offset="0.45" stop-color="{CREAM}" stop-opacity="1"/>'
           f'<stop offset="1" stop-color="{CREAM}" stop-opacity="0.35"/></linearGradient>',
           '<g id="orbits" fill="none" stroke="url(#orbit-fade)" stroke-width="1.1">']
    rad = o["r_in"]
    while rad < o["r_out"]:
        a = smooth(o["r_in"], o["r_in"] + o["spacing"] * 2, rad) * (1 - smooth(o["r_out"] * 0.55, o["r_out"], rad))
        if a > 0.02:
            out.append(f'<circle cx="{fmt(sun["x"])}" cy="{fmt(sun["y"])}" r="{fmt(rad)}" stroke-opacity="{a * 0.9:.2f}"/>')
        rad += o["spacing"]
    out.append("</g>")
    return out


# --------------------------------------------------------------------------- seeds
# Works like Minecraft / Terraria world seeds:
#   * a whole number (fits in 64 bits) is used as-is:      "42"  -> 42
#   * anything else is hashed to a 64-bit number:          "hello", "🪐 my band", "ölçü"
#   * no seed -> a random number, which is printed so you can reuse it
# The number then drives everything. Each feature (sun, orbits, light, each planet...)
# gets its own random stream derived from (number, feature name), the way Minecraft
# derives chunk/feature seeds from the world seed. So changing one part of the
# generator later doesn't reshuffle the rest of an old seed's image.

INT64 = 2 ** 63


def seed_from_text(text):
    """Any text (or nothing) -> 64-bit seed number."""
    text = unicodedata.normalize("NFC", (text or "").strip())
    if not text:
        return random.SystemRandom().randrange(-INT64, INT64)
    if re.fullmatch(r"[+-]?\d+", text) and -INT64 <= int(text) < INT64:
        return int(text)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big", signed=True)


class Seed:
    """A seed number plus named sub-streams derived from it."""

    def __init__(self, number):
        self.number = number
        self.streams = {}                    # name -> derived seed, in order of first use

    def sub(self, name):
        value = int.from_bytes(hashlib.sha256(f"{self.number}/{name}".encode()).digest()[:8], "big")
        self.streams.setdefault(name, value)
        return value

    def rng(self, name):
        return random.Random(self.sub(name))

    def nrng(self, name):
        return np.random.default_rng(self.sub(name))


# --------------------------------------------------------------------------- layout
def pick_palette(rng, forced=None):
    if forced:
        name, fill, accent, _ = next(p for p in PALETTES if p[0] == forced)
        return dict(palette=name, fill=fill, accent=accent)
    name, fill, accent, _ = rng.choices(PALETTES, weights=[p[3] for p in PALETTES])[0]
    return dict(palette=name, fill=fill, accent=accent)


class Bag:
    """Pick presets without repeats until the options run out (more variety per image)."""

    def __init__(self, forced=None):
        self.used, self.forced = set(), forced

    def pick(self, options, rng):
        if self.forced:
            return self.forced
        fresh = [o for o in options if o not in self.used] or options
        choice = rng.choice(fresh)
        self.used.add(choice)
        return choice


def extent(b):
    return b["r"] * (b.get("ring_out", 2.3) + 0.1) if b["preset"] == "ringed" else b["r"]


def overlaps(b, bodies, pad):
    return any(math.hypot(b["x"] - o["x"], b["y"] - o["y"]) < extent(b) + extent(o) + pad for o in bodies)


def make_layout(seed, W, overrides):
    bag = Bag(overrides.get("preset"))
    forced_palette = overrides.get("palette")

    rng = seed.rng("sun")
    corner = rng.choice([(1, 0), (0, 0), (1, 1), (0, 1)])
    sx = W * (0.76 + 0.18 * rng.random() if corner[0] else 0.06 + 0.18 * rng.random())
    sy = W * (0.76 + 0.18 * rng.random() if corner[1] else 0.06 + 0.18 * rng.random())
    sun = dict(kind="sun", preset="sun", x=sx, y=sy, r=W * rng.uniform(0.09, 0.13), n_spots=rng.randint(110, 160),
               corner=("bottom" if corner[1] else "top") + "-" + ("right" if corner[0] else "left"))
    bodies = [sun]
    toward_centre = math.atan2(W / 2 - sy, W / 2 - sx)
    place_rng = seed.rng("placement")

    def place(b, tries=120):
        """Best-candidate placement: of many random spots, keep the one farthest from
        everything already placed (and not jammed against the frame), so planets spread
        evenly over the canvas instead of bunching up."""
        for _ in range(6):                                # shrink and retry if crowded
            best, best_score = None, -1e9
            for _ in range(tries):
                e = min(extent(b), W * 0.3)                       # rings count too
                x, y = place_rng.uniform(e, W - e), place_rng.uniform(b["r"], W - b["r"])
                b["x"], b["y"] = x, y
                gap = min(math.hypot(x - o["x"], y - o["y"]) - extent(b) - extent(o) for o in bodies)
                if gap < W * 0.03:
                    continue
                edge = min(min(x, W - x) - e, min(y, W - y) - b["r"])
                score = min(gap, 1.5 * edge)
                if score > best_score:
                    best, best_score = (x, y), score
            if best:
                b["x"], b["y"] = best
                b["clearance"] = best_score
                bodies.append(b)
                return
            b["r"] *= 0.85

    # 2-4 planets: one big, the rest medium or small. Each planet has its own stream.
    n_planets = seed.rng("planet-count").randint(2, 4)
    for i in range(n_planets):
        rng = seed.rng(f"planet{i}")
        if i == 0:
            r, presets, size = W * rng.uniform(0.13, 0.18), BIG, "big"
        elif rng.random() < 0.5:
            r, presets, size = W * rng.uniform(0.055, 0.09), MEDIUM, "medium"
        else:
            r = W * rng.uniform(0.022, 0.045)
            presets, size = (TINY, "tiny") if r < W * 0.026 else (SMALL, "small")
        b = dict(kind="planet", id=i, size=size, r=r, preset=bag.pick(presets, rng),
                 **pick_palette(rng, forced_palette))
        if i == 0 and b["preset"] == "ringed":
            b["r"] *= 0.6
        place(b)

    for b in bodies[1:]:
        b["halo"] = b["r"] * 0.04 + 3

    rng = seed.rng("orbits")
    orbits = dict(spacing=W * rng.uniform(0.011, 0.016), r_in=sun["r"] * 1.15 + 6,
                  r_out=W * rng.uniform(1.1, 1.45), fade_dir=toward_centre + rng.uniform(-0.5, 0.5))
    return bodies, orbits


# --------------------------------------------------------------------------- render
def make_ctx(seed):
    rng = seed.rng("light")
    lx, ly = -0.55 + rng.uniform(-0.2, 0.2), -0.6 + rng.uniform(-0.2, 0.2)
    light = unit([lx, ly, math.sqrt(max(0.05, 1 - lx * lx - ly * ly))])
    return SimpleNamespace(seed=seed, light=light, noise=ValueNoise3D(seed.nrng("noise")))


def stream_ctx(ctx, name):
    """Context for one body, with its own random streams."""
    return SimpleNamespace(light=ctx.light, noise=ctx.noise, rng=ctx.seed.rng(name), nrng=ctx.seed.nrng(name),
                           info={})


def svg_header(W, H, seed, label):
    safe = (label or "").replace("&", "&amp;").replace("<", "&lt;").replace("--", "- -")
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
            f'<!-- seed: {seed.number}{"  (from: " + safe + ")" if safe else ""} -->',
            f'<title>orbits {seed.number}</title>']


def render(seed, W=1024, overrides=None, label=None, margin=0.02):
    overrides = overrides or {}
    bodies, orbits = make_layout(seed, W, overrides)
    ctx = make_ctx(seed)
    sun = bodies[0]

    m = W * margin
    svg = svg_header(W, W, seed, label) + [
        f'<clipPath id="frame"><rect x="{fmt(m)}" y="{fmt(m)}" width="{fmt(W - 2 * m)}" height="{fmt(W - 2 * m)}"/></clipPath>',
        f'<rect id="background" width="{W}" height="{W}" fill="{BG}"/>',
        '<g clip-path="url(#frame)">']
    svg += draw_sun(sun, stream_ctx(ctx, "sun-spots"))
    svg += draw_orbits(sun, orbits, W)
    for b in sorted(bodies[1:], key=lambda b: b["r"]):
        svg += draw_planet(b, stream_ctx(ctx, f"planet{b['id']}-texture"), b["id"])
    svg += ["</g>", "</svg>"]
    report = dict(W=W, sun=sun, light=ctx.light, orbits=orbits, planets=bodies[1:],
                  n_rings=sum(1 for line in svg if line.startswith('<circle') and 'stroke-opacity' in line))
    return "\n".join(svg), report


def render_catalog(seed, cell=256, cols=4, label=None):
    """One sample of every preset in a grid, labelled."""
    ctx = make_ctx(seed)
    names = list(PRESETS)
    rows = math.ceil(len(names) / cols)
    W, H = cell * cols, cell * rows
    svg = svg_header(W, H, seed, label) + [f'<rect width="{W}" height="{H}" fill="{BG}"/>']
    for i, name in enumerate(names):
        cx, cy = (i % cols + 0.5) * cell, (i // cols + 0.46) * cell
        r = cell * (0.17 if name == "ringed" else 0.32)
        b = dict(kind="planet", preset=name, x=cx, y=cy, r=r, halo=3,
                 **pick_palette(seed.rng(f"catalog-{name}-palette")))
        svg += draw_planet(b, stream_ctx(ctx, f"catalog-{name}"), i)
        svg.append(f'<text x="{fmt(cx)}" y="{fmt(cy + cell * 0.46)}" fill="{CREAM}" font-family="monospace" '
                   f'font-size="14" text-anchor="middle" opacity="0.8">{name} · {b["palette"]}</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def describe(seed, text, report):
    """Human-readable breakdown of everything a seed decided."""
    W = report["W"]
    u64 = seed.number % 2 ** 64
    hx = f"{u64:016X}"
    out = []

    def row(k, v="", width=11):
        out.append(f"  {k:<{width}}{v}")

    def pos(b):
        return f"({b['x']:.0f}, {b['y']:.0f})  = {b['x'] / W:.0%} across, {b['y'] / W:.0%} down"

    def val(v):
        if isinstance(v, float):
            return f"{v:.2f}"
        return str(v)

    out.append("SEED")
    if text is not None:
        row("input", repr(text) + ("  (hashed: sha256 -> first 8 bytes)" if text != str(seed.number) else "  (used as-is)"))
    row("number", f"{seed.number}")
    row("hex", " ".join(hx[i:i + 4] for i in range(0, 16, 4)) + "  (as unsigned 64-bit)")

    out.append("")
    out.append("DERIVED STREAMS   each feature's own seed = sha256(\"<number>/<name>\")")
    order = ["sun", "sun-spots", "light", "orbits", "noise", "planet-count", "placement"]

    def key(name):
        if name in order:
            return (0, order.index(name), name)
        m = re.match(r"planet(\d+)(-texture)?$", name)
        return (1, int(m.group(1)), name) if m else (2, 0, name)

    for name in sorted(seed.streams, key=key):
        row(name, f"{seed.streams[name]:016x}", width=17)

    sun, L, o = report["sun"], report["light"], report["orbits"]
    out.append("")
    out.append("SCENE")
    row("sun", f"{sun['corner']} corner, centre {pos(sun)}, radius {sun['r']:.0f}, {sun['n_spots']} spots")
    az = math.degrees(math.atan2(-L[1], L[0])) % 360
    el = math.degrees(math.asin(L[2]))
    row("light", f"from {az:.0f}° (0 = right, 90 = up), {el:.0f}° above the picture plane")
    row("orbits", f"{report['n_rings']} rings, spacing {o['spacing']:.1f}, "
                  f"fading out by radius {o['r_out']:.0f}, brightest towards {math.degrees(-o['fade_dir']) % 360:.0f}°")

    out.append("")
    out.append(f"PLANETS ({len(report['planets'])})")
    for b in report["planets"]:
        out.append(f"  #{b['id']}  {b['size']:<7}{b['preset']:<11}{b['palette']:<8} fill {b['fill']}  accent {b['accent']}")
        out.append(f"      radius {b['r']:.0f}, centre {pos(b)}, clearance {b.get('clearance', 0):.0f}")
        tex = ", ".join(f"{k[:-4].replace('_', ' ')} {v:.0f}°" if k.endswith("_deg")
                        else f"{k.replace('_', ' ')} {val(v)}" for k, v in b.get("texture", {}).items())
        if tex:
            out.append(f"      {tex}")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", default=None,
                   help="any text, number or emoji (default: random). Same seed -> same image.")
    p.add_argument("--size", type=int, default=1024, help="canvas size in SVG units")
    p.add_argument("--count", type=int, default=1, help="number of images (seed, seed+1, ...)")
    p.add_argument("--preset", choices=list(PRESETS), help="force this texture on every planet")
    p.add_argument("--catalog", action="store_true", help="draw one sample of every preset")
    p.add_argument("--out", default=None, help="output filename pattern, e.g. art_{seed}.svg")
    p.add_argument("--debug", action="store_true", help="print everything the seed decided")
    a = p.parse_args()

    base = seed_from_text(a.seed)
    overrides = {"preset": a.preset} if a.preset else {}
    is_text = a.seed and str(base) != a.seed.strip().lstrip("+")
    print(f'seed "{a.seed}" -> {base}' if is_text else f"seed {base}")

    for i in range(a.count):
        number = (base + i + INT64) % (2 * INT64) - INT64            # wraps like a 64-bit long
        seed = Seed(number)
        label = a.seed if (i == 0 and is_text) else None
        if a.catalog:
            fn = (a.out or "catalog_{seed}.svg").format(seed=number)
            svg, report = render_catalog(seed, label=label), None
        else:
            fn = (a.out or "orbits_{seed}.svg").format(seed=number)
            svg, report = render(seed, a.size, overrides, label)
        with open(fn, "w", encoding="utf-8") as f:
            f.write(svg)
        if report is None:
            print("wrote", fn)
        elif a.debug:
            print()
            print(describe(seed, a.seed.strip() if (i == 0 and a.seed) else None, report))
            print(f"\n  -> wrote {fn}\n")
        else:
            print("wrote", fn, " ".join(f"{b['preset']}/{b['palette']}" for b in report["planets"]))


if __name__ == "__main__":
    main()
