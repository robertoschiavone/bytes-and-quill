#!/usr/bin/env python3
"""
Procedural engraved sea, in the style of a two-colour woodcut.

The sea is carved, not drawn: every layer of water starts as solid ink and
cream lines are cut into it, like a woodcut or linocut.

Model
-----
The sea is a stack of ribbons (layers of water) painted from the horizon
(back) to the viewer (front). Each nearer ribbon covers the ones behind it.
Each ribbon has:
  * a top edge built from one big leaning swell (sharp crest at the back,
    a broad hump nearer the viewer, gentle on one side and steep on the
    other), rolling swells, and foam caps;
  * a bright cream highlight cut along that edge;
  * cream lines cut into the dark body below. They follow the edge, wander,
    bunch, and thin out with depth. Where they swell into short flecks you
    get glints of sunlight;
  * foam caps: lumps on the edge filled with pale foam, dotted with spray.

Usage
-----
    python wave_engraving.py                       # closest match to the original -> waves.png
    python wave_engraving.py --random              # a new random sea
    python wave_engraving.py --seed 7 --palette rust
    python wave_engraving.py --drama 1.5           # taller crest
    python wave_engraving.py --width 2400 --height 3600

Requires numpy and Pillow.
"""
import argparse
import math

import numpy as np
from PIL import Image, ImageDraw

PALETTES = {
    #          ink              cream (cut)      foam / paper     sky tint
    "navy":  ((44, 74, 108),  (238, 230, 207), (222, 210, 178), (158, 170, 170)),
    "rust":  ((150, 62, 48),  (244, 232, 214), (232, 214, 194), (214, 168, 150)),
    "ink":   ((32, 34, 40),   (242, 238, 228), (226, 220, 206), (170, 170, 168)),
    "teal":  ((24, 88, 94),   (238, 232, 210), (222, 214, 186), (160, 184, 178)),
}


# --------------------------------------------------------------------- noise
def noise1d(n, rng, period, octaves=2):
    """Smooth 1D value noise in about [-1, 1]; `period` = feature size in samples."""
    out = np.zeros(n, dtype=np.float32)
    amp, total = 1.0, 0.0
    for _ in range(octaves):
        pts = int(n / period) + 3
        v = rng.uniform(-1, 1, pts).astype(np.float32)
        x = np.arange(n, dtype=np.float32) / period + rng.uniform(0, 1)
        i = x.astype(int)
        f = x - i
        f = f * f * (3 - 2 * f)
        out += amp * (v[i] * (1 - f) + v[i + 1] * f)
        total += amp
        amp *= 0.5
        period /= 2.3
    return out / total


def noise2d(H, W, rng, cell_y, cell_x, octaves=2):
    """Smooth anisotropic 2D noise in [0, 1]."""
    out = np.zeros((H, W), dtype=np.float32)
    amp, total = 1.0, 0.0
    for _ in range(octaves):
        gh, gw = max(2, int(H / cell_y) + 2), max(2, int(W / cell_x) + 2)
        g = rng.random((gh, gw)).astype(np.float32)
        out += amp * np.asarray(Image.fromarray(g, mode="F").resize((W, H), Image.BICUBIC))
        total += amp
        amp *= 0.5
        cell_y /= 2
        cell_x /= 2
    return np.clip(out / total, 0, 1)


# ---------------------------------------------------------------- rasteriser
def stroke(A, y, w):
    """Anti-aliased line with per-column y and width, max-composited into A."""
    H, W = A.shape
    xs = np.arange(W)
    slope = np.minimum(np.abs(np.gradient(y)), 20)
    w = w * np.sqrt(1 + slope * slope)
    half = w / 2
    reach = int(math.ceil(half.max())) + 1
    base = np.floor(y).astype(int)
    for k in range(-reach, reach + 1):
        r = base + k
        cov = np.clip(half + 0.5 - np.abs(r + 0.5 - y), 0, 1)
        ok = (cov > 0.01) & (r >= 0) & (r < H)
        if ok.any():
            rr, xx = r[ok], xs[ok]
            A[rr, xx] = np.maximum(A[rr, xx], cov[ok])


def below(y, rows):
    """Coverage of the region below curve y (anti-aliased)."""
    return np.clip(rows - y[None, :] + 0.5, 0, 1)


# ------------------------------------------------------------------- the sea
class Sea:
    def __init__(self, W, H, rng, drama, style="swell"):
        self.x = np.linspace(0, 1, W, dtype=np.float32)
        self.H = H
        self.style = style
        # the big swell: crest position drifts left as it comes forward
        self.cx0 = rng.uniform(0.50, 0.58)
        self.cx_shift = rng.uniform(-0.16, -0.08)
        self.cx_wander = noise1d(256, rng, 70) * 0.05
        self.wl = rng.uniform(0.40, 0.55)       # long gentle slope (left)
        self.wr = rng.uniform(0.20, 0.30)       # steep slope (right)
        if rng.random() < 0.2:
            self.wl, self.wr = self.wr, self.wl
        self.power = rng.uniform(1.2, 1.6)
        # left flank: ~1 = straight ramp, >1.6 = concave sweep up into the crest
        self.lcurve = rng.uniform(1.6, 2.6) if drama > 1.3 else rng.uniform(1.1, 2.0)
        self.lreach = 2.0 if drama <= 1.3 else 1.4
        # how far down the picture the ridge persists
        self.decay = rng.uniform(0.6, 0.95)
        self.height = rng.uniform(0.17, 0.21) * H * drama
        if style == "ridge":
            # ridge style: the crease stays sharp and tall all the way down
            self.decay = rng.uniform(0.5, 0.8)
            self.wl = rng.uniform(0.20, 0.28)
            self.wr = rng.uniform(0.10, 0.14)
            self.lcurve = rng.uniform(1.3, 1.8)
            self.lreach = 1.6
            self.cx_shift = rng.uniform(-0.18, -0.10)
        # secondary ridges that rise beside the main one and fade
        n_minor = rng.integers(1, 3) if style == "ridge" else rng.integers(0, 2)
        self.minor = []
        for _ in range(n_minor):
            side = rng.choice([-1, 1])
            self.minor.append(dict(dx=side * rng.uniform(0.2, 0.35), z0=rng.uniform(0.0, 0.25),
                                   span=rng.uniform(0.35, 0.7),
                                   h=rng.uniform(0.035, 0.07) * H,
                                   wl=rng.uniform(0.16, 0.26), wr=rng.uniform(0.10, 0.16)))
        self.swells = [dict(kx=rng.uniform(1.0, 3.5) * 2 * math.pi,
                            kz=rng.uniform(3, 9) * 2 * math.pi,
                            ph=rng.uniform(0, 2 * math.pi),
                            amp=rng.uniform(0.003, 0.008) * H)
                       for _ in range(5)]
        self.humps = [dict(cx=rng.uniform(-0.1, 1.1), cz=rng.uniform(0.1, 1.0),
                           wx=rng.uniform(0.10, 0.28), wz=rng.uniform(0.03, 0.07),
                           amp=rng.uniform(0.006, 0.014) * H,
                           skew=rng.uniform(-0.6, 0.6))
                      for _ in range(18)]

    def crest_x(self, z):
        return self.cx0 + self.cx_shift * z + self.cx_wander[int(z * 255)]

    def body(self, z, rng):
        """Upward displacement (px) of the ribbon edge at depth z (0 back, 1 front)."""
        x = self.x
        dx = x - (self.crest_x(z) + rng.normal(0, 0.018 if self.style == "ridge" else 0.006))
        # sharp crest at the back, a rounded hump nearer the viewer
        r = (0.008 + 0.03 * z) if self.style == "ridge" else (0.002 + 0.09 * z)
        dxs = np.sign(dx) * (np.sqrt(dx * dx + r * r) - r)
        # long, almost straight rise on one side; steep concave fall on the other
        left = np.clip(1 + dxs / (self.wl * self.lreach * (1 + 0.3 * z)), 0, 1) ** self.lcurve
        if self.style == "ridge":
            # rounded apex, fairly straight upper flank tapering out at the foot
            right = np.clip(1 - np.maximum(dxs, 0) / (self.wr * 2.4 * (1 + 0.4 * z)), 0, 1) ** 1.7
        else:
            right = 1.0 / (1.0 + np.maximum(dxs, 0) / (self.wr * (1 + 0.6 * z))) ** self.power
        shape = np.where(dxs < 0, left, right)
        floor = 0.38 if self.style == "ridge" else 0.10
        env = floor + (1 - floor) * (1 - z) ** self.decay
        d = self.height * env * shape * rng.uniform(0.92, 1.06)
        for m in self.minor:
            if m["z0"] < z < m["z0"] + m["span"]:
                t = (z - m["z0"]) / m["span"]
                mdx = x - (self.crest_x(z) + m["dx"])
                rr = 0.003 + 0.02 * t
                mdx = np.sign(mdx) * (np.sqrt(mdx * mdx + rr * rr) - rr)
                u = np.where(mdx < 0, -mdx / m["wl"], mdx / m["wr"])
                d += m["h"] * math.sin(math.pi * t) ** 0.8 / (1 + u) ** 1.6
        for s in self.swells:
            d += s["amp"] * np.sin(s["kx"] * x + s["kz"] * z + s["ph"]) * (0.4 + 0.3 * z)
        for h in self.humps:
            dz = (z - h["cz"]) / h["wz"]
            if abs(dz) < 3:
                v = (x - h["cx"]) / h["wx"]
                d += h["amp"] * np.exp(-v * v) * (1 + h["skew"] * np.tanh(2 * v)) * math.exp(-dz * dz)
        return d


def foam_lump(Ws, rng, cx, wx, amp, ss):
    """Irregular foam cap profile: a few overlapping bumps with a ragged top."""
    xs = np.arange(Ws, dtype=np.float32)
    prof = np.zeros(Ws, np.float32)
    for _ in range(rng.integers(1, 3)):
        c = cx + rng.normal(0, wx * 0.3)
        w = wx * rng.uniform(0.4, 0.9)
        a = amp * rng.uniform(0.6, 1.0)
        v = (xs - c) / w
        prof = np.maximum(prof, a * np.exp(-np.abs(v) ** 1.8) * (1 + rng.uniform(-0.5, 0.5) * np.tanh(2 * v)))
    prof *= 1 + 0.12 * noise1d(Ws, rng, 7 * ss)
    return prof


# ------------------------------------------------------------------ render
def render(W=1080, H=1620, seed=None, n_layers=None, ss=2, palette="navy",
           drama=1.0, style="swell", out="waves.png"):
    rng = np.random.default_rng(seed)
    if n_layers is None:
        n_layers = 18 if style == "ridge" else 40
    ink, cream, foam_c, sky_c = (np.array(c, np.float32) for c in PALETTES[palette])
    paper = foam_c
    Ws, Hs = W * ss, H * ss
    rows = np.arange(Hs, dtype=np.float32)[:, None]
    xs = np.arange(Ws)

    frame = 0.036 * W * ss
    ceiling = frame + 0.03 * Hs
    horizon = min(rng.uniform(0.22, 0.26) * (1 + 0.45 * max(0.0, drama - 1)), 0.42) * Hs

    sea = Sea(Ws, Hs, rng, drama, style)
    sea.height = min(sea.height, (horizon - ceiling) / 1.08)   # crest stays inside the frame

    SEA = np.zeros((Hs, Ws), np.float32)    # 1 where water is
    C = np.zeros((Hs, Ws), np.float32)      # cream cut into the ink
    F = np.zeros((Hs, Ws), np.float32)      # foam fill
    D = np.zeros((Hs, Ws), np.float32)      # ink dots (spray inside foam)
    SH = np.zeros((Hs, Ws), np.float32)     # per-pixel shadow amount (from each ribbon's slope)

    def rescale(a, lo_q, hi_q):
        lo, hi = np.quantile(a[::7, ::7], [lo_q, hi_q])
        return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)

    def smooth(a):
        return a * a * (3 - 2 * a)

    # sun glints: clustered patches (crisp-edged), mostly on lit slopes
    glint_region = rescale(noise2d(Hs, Ws, rng, cell_y=Hs / 5, cell_x=Ws / 3), 0.15, 0.85)
    patch = rescale(noise2d(Hs, Ws, rng, cell_y=6 * ss, cell_x=28 * ss), 0.70, 0.94)
    glint = smooth(np.clip((patch * (0.15 + 0.85 * glint_region) - 0.2) / 0.35, 0, 1))

    inc = rng.gamma(4.0, 1.0, n_layers)
    zs = np.concatenate([[0], np.cumsum(inc[:-1])])
    zs /= zs[-1]
    zs = zs ** 1.35          # bunch the back layers up near the crest

    # ---- shape all layers first, so each knows how deep it must be carved
    layers = []
    for i in range(n_layers):
        z = float(zs[i])
        base = horizon + z ** 1.15 * (Hs * 1.04 - horizon)
        spacing = (Hs - horizon) / n_layers * (0.6 + 0.8 * z)
        wob = noise1d(Ws, rng, rng.uniform(300, 700) * ss) * spacing * rng.uniform(0.15, 0.55)
        body = base - sea.body(z, rng) + wob
        body = np.maximum(body, ceiling + 10 * ss)
        caps = np.zeros(Ws, np.float32)
        rate = (0.25 + 0.8 * z) * (48.0 / n_layers if style == "swell" else 1.15)
        n_caps = rng.poisson(rate) if z > 0.08 else 0
        if i < 3:   # foamy cap riding the main crest
            cxi = float(np.argmin(body))
            caps = np.maximum(caps, foam_lump(Ws, rng, cxi + rng.normal(0, 6 * ss), rng.uniform(18, 34) * ss,
                                              rng.uniform(6, 12) * ss, ss))
        # foam prefers the lit flanks (slopes rising to the right)
        sl = np.convolve(np.gradient(body), np.ones(40 * ss) / (40 * ss), mode="same")
        pw = 1.0 + 3.0 * (sl < -0.05)
        pw /= pw.sum()
        for _ in range(n_caps):
            cx = float(rng.choice(Ws, p=pw))
            big = 1.35 if style == "ridge" else 1.0
            wx = rng.uniform(70, 160) * ss * (0.5 + 0.6 * z) * big
            amp = rng.uniform(30, 55) * ss * (0.5 + 0.6 * z) * big
            caps = np.maximum(caps, foam_lump(Ws, rng, cx, wx, amp, ss))
        top = np.maximum(body - caps, ceiling)
        layers.append(dict(z=z, body=body, top=top, caps=caps))

    # ---- carve, back to front
    for i, L in enumerate(layers):
        z, body, top, caps = L["z"], L["body"], L["top"], L["caps"]
        cover = below(top, rows)
        SEA = np.maximum(SEA, cover)
        keep = 1 - cover
        C *= keep
        F *= keep
        D *= keep
        SH *= keep

        # foam: pale fill between the raised cap edge and the water surface
        if caps.max() > 0:
            fm = cover * np.clip(body[None, :] + 2 * ss - rows + 0.5, 0, 1)
            fm *= (caps > 0.5)[None, :]
            F = np.maximum(F, fm)
            # a few ink spray dots inside the foam
            cols = np.where(caps > 4 * ss)[0]
            if len(cols):
                img = Image.fromarray(np.zeros((Hs, Ws), np.uint8))
                dr = ImageDraw.Draw(img)
                for _ in range(int(len(cols) / (30 * ss))):
                    c = rng.choice(cols)
                    yy = rng.uniform(top[c] + 3 * ss, body[c])
                    r = rng.uniform(0.6, 1.3) * ss
                    dr.ellipse([c - r, yy - r, c + r, yy + r], fill=255)
                D = np.maximum(D, np.asarray(img, np.float32) / 255 * fm)
                bub = Image.fromarray(np.zeros((Hs, Ws), np.uint8))
                db = ImageDraw.Draw(bub)
                for _ in range(int(len(cols) / (12 * ss))):
                    c = rng.choice(cols)
                    yy = rng.uniform(top[c] + 3 * ss, body[c])
                    r = rng.uniform(1.0, 2.6) * ss
                    db.ellipse([c - r, yy - r, c + r, yy + r], fill=255)
                C = np.maximum(C, np.asarray(bub, np.float32) / 255 * fm)

        # bright highlight cut along the ribbon edge
        ow = (1.3 + 0.6 * z) * ss
        hw = (4.0 + 1.5 * z) * ss * np.clip(1 + 0.45 * noise1d(Ws, rng, 90 * ss), 0.35, None)
        stroke(C, top + ow * 0.5 + hw * 0.5, hw)
        # thicker ink outline where the edge rides over foam (smooth ramp in and out)
        on_foam = np.clip(caps / (5 * ss), 0, 1)
        on_foam = np.convolve(on_foam, np.ones(9 * ss) / (9 * ss), mode="same")
        stroke(D, top, ow * (1 + 0.9 * on_foam))

        # how deep this ribbon must be carved before the next one covers it
        nxt = layers[i + 1]["top"] if i + 1 < len(layers) else np.full(Ws, float(Hs))
        need = np.clip(nxt - body, 0, None).max() + 6 * ss

        # light from the left: slopes falling to the right are in shadow
        slope = np.gradient(body)
        k = int(50 * ss)
        slope = np.convolve(slope, np.ones(k) / k, mode="same")
        shade = 0.5 + 0.5 * np.tanh(slope * 1.0)            # 0 lit .. 1 shadow
        lit = (1.4 - 1.0 * shade) if style == "ridge" else (1.25 - 0.5 * shade)
        SH += cover * shade[None, :]

        # cream lines cut into the body; lighter near the edge, darker deeper
        pitch = (5.4 + 1.0 * z) * ss
        y = body + (4.5 + 5 * np.clip(noise1d(Ws, rng, 90 * ss) + 0.3, 0, None)) * ss
        j = 0
        while (y - body).min() < need and j < 400:
            if j:
                step = pitch * (0.85 + 0.3 * noise1d(Ws, rng, 220 * ss) ** 2
                                + 0.12 * noise1d(Ws, rng, 80 * ss))
                y = y + np.clip(step, 0.45 * pitch, None)
            depth = np.clip((y - body) / (28 * ss * (0.6 + 0.8 * z)), 0, 1)
            wob = 0.35 * ss * noise1d(Ws, rng, 50 * ss)              # gentle hand-cut wobble
            yi = np.clip((y).astype(int), 0, Hs - 1)
            g = glint[yi, xs]
            w = (2.6 - 1.1 * depth) * ss * lit * (1 + 0.5 * noise1d(Ws, rng, 45 * ss))
            w = w * np.clip(1.4 + 1.2 * noise1d(Ws, rng, 60 * ss, 2), 0, 1)     # rare breaks
            w = w + g * 3.2 * ss * (1 - 0.95 * shade)                # glints swell the cuts
            stroke(C, y + wob, np.clip(w, 0, None))
            j += 1

    # ---- heavier border along the topmost wave (the sea's silhouette against the sky)
    skyline = np.min(np.stack([L["top"] for L in layers]), axis=0)
    stroke(D, skyline + 0.6 * ss, np.full(Ws, 3.2 * ss))

    # ---- soft sun glints: smudges spanning several lines, mostly on lit slopes
    dash = smooth(rescale(noise2d(Hs, Ws, rng, cell_y=2.2 * ss, cell_x=8 * ss, octaves=1), 0.42, 0.62))
    C = np.maximum(C, glint * dash * 0.95 * (1 - 0.95 * SH) * (1 - F) * SEA)

    # ---- spray: cream flecks above caps and around the crest
    sp = Image.fromarray((C * 255).astype(np.uint8))
    dr = ImageDraw.Draw(sp)
    for L in layers:
        caps, top = L["caps"], L["top"]
        cols = np.where(caps > 6 * ss)[0]
        for _ in range(int(len(cols) / (10 * ss))):
            c = rng.choice(cols)
            yy = top[c] - abs(rng.normal(0, 6 * ss))
            r = rng.uniform(0.6, 1.8) * ss
            dr.ellipse([c - r, yy - r, c + r, yy + r], fill=255)
    crest_row = min(L["top"].min() for L in layers)
    crest_l = min(layers, key=lambda L: L["top"].min())
    cx = int(np.argmin(crest_l["top"]))
    for _ in range(70):
        px = cx + rng.normal(0, 20 * ss)
        py = crest_row + abs(rng.normal(0, 40 * ss)) + 2 * ss
        r = rng.uniform(0.6, 2.0) * ss
        dr.ellipse([px - r, py - r, px + r, py + r], fill=255)
    C = np.asarray(sp, np.float32) / 255.0

    # ---- sky: tinted gradient and a fine dot screen
    cols_f = np.arange(Ws, dtype=np.float32)[None, :]
    t = np.clip(1 - rows / (horizon * 1.1), 0, 1)
    cell = 6.5 * ss
    a = (cols_f + rows) / (cell * math.sqrt(2))
    b = (cols_f - rows) / (cell * math.sqrt(2))
    fx, fy = a - np.floor(a) - 0.5, b - np.floor(b) - 0.5
    dots = np.clip(cell * (0.11 + 0.17 * t) - np.sqrt(fx * fx + fy * fy) * cell + 0.5, 0, 1) * 0.6
    tint = (0.04 + 0.5 * t ** 1.3)[..., None]
    sky = paper * (1 - tint) + sky_c * tint
    sky = sky * (1 - dots[..., None]) + ink * dots[..., None]

    # ---- compose the sea: ink -> foam -> cream cuts -> ink spray dots
    sea_rgb = np.broadcast_to(ink, (Hs, Ws, 3)).astype(np.float32)
    sea_rgb = sea_rgb * (1 - F[..., None]) + foam_c * F[..., None]
    sea_rgb = sea_rgb * (1 - C[..., None]) + cream * C[..., None]
    sea_rgb = sea_rgb * (1 - D[..., None]) + ink * D[..., None]
    rgb = sky * (1 - SEA[..., None]) + sea_rgb * SEA[..., None]

    pic = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").resize((W, H), Image.LANCZOS)
    m = int(0.036 * W)
    canvas = Image.new("RGB", (W, H), tuple(int(c) for c in paper))
    canvas.paste(pic.crop((m, m, W - m, H - m)), (m, m))
    ImageDraw.Draw(canvas).rectangle([m, m, W - m - 1, H - m - 1],
                                     outline=tuple(int(c) for c in ink), width=3)
    canvas.save(out)
    print(f"saved {out} (seed={seed}, palette={palette}, style={style}, drama={drama})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Procedural engraved-sea poster")
    ap.add_argument("-o", "--out", default="waves.png")
    ap.add_argument("--seed", type=int, default=2,
                    help="default 2 is the closest match to the navy reference print")
    ap.add_argument("--random", action="store_true", help="ignore --seed and make a new random sea")
    ap.add_argument("--palette", choices=sorted(PALETTES), default="navy")
    ap.add_argument("--style", choices=["swell", "ridge"], default="swell",
                    help="swell: broad leaning swell; ridge: sharp chevron ridges all the way down")
    ap.add_argument("--drama", type=float, default=1.0,
                    help="crest height (capped so it always stays inside the frame)")
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1620)
    ap.add_argument("--layers", type=int, default=None, help="number of water ribbons")
    ap.add_argument("--supersample", type=int, default=2)
    a = ap.parse_args()
    if a.random:
        a.seed = int(np.random.SeedSequence().entropy % 1_000_000)
    render(a.width, a.height, a.seed, a.layers, a.supersample, a.palette, a.drama, a.style, a.out)
