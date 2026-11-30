#!/usr/bin/env python3
"""
cube_mosaic.py - turn a photo into a 3D cube mosaic with a pencil-sketch finish.

How it works
  1. A depth relief is built from the photo, like a sculpture: the photo is
     split into features (hair, face, lips, hand...) that each get a base depth,
     so depth steps where features meet, and smoothed brightness is added on top
     so forehead, nose and cheeks bulge while eyes and mouth sink into trenches.
     Then a layered quadtree makes the cubes: a square that straddles a feature
     boundary splits into four smaller cubes stacked in front of the bigger one,
     so small cubes gather along feature edges and big cubes fill flat areas.
  2. Cubes are drawn in perspective from the image centre, far ones first.
  3. Layering cues: recessed cubes are darker, cubes cast shadows down-right
     onto the layers behind them, and pockets between tall cubes are darkened.
  4. Pencil pass: sketchy overshooting outlines, then tapered hatching strokes
     that follow each face's direction, with more cross-hatching in shadows.

Requirements: Python 3, numpy, Pillow, scikit-image
  (pip install numpy pillow scikit-image)

Usage
  python cube_mosaic.py photo.jpg out.png
  python cube_mosaic.py photo.jpg out.png --width 2000 --min-size 8 --max-size 64 --detail 14

Tuning
  --features   how finely the photo is split into features that each get their
               own depth; lower = more, smaller features (default 300)
  --steps      0 = smooth sculpted relief, 1 = one flat plane per feature (default 0.45)
  --slope      lower = more small cubes on slopes and feature edges (default 0.06)
  --detail     lower = more small cubes inside features too (default 22)
  --min-size   smallest cube in pixels (default 12)
  --max-size   biggest cube in pixels (default 64)
  --mix        chance that flat areas still get a few stacked small cubes (default 0.12)
  --shadow     strength of shadows and depth darkening, 0-1+ (default 1.0)
  --depth      how far bright cubes stick out (default 1.0)
  --jitter     random tilt/size wobble, 0 = perfectly aligned (default 0.6)
  --hatch      strength of the pencil strokes, 0-1 (default 1.0)
  --invert     dark areas stick out instead of bright ones
  --no-hatch   clean shaded cubes, no pencil effect
"""
import argparse
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


# ---------------------------------------------------------------- quadtree
def feature_regions(gray, scale, min_cube):
    """Split the photo into features (hair, face, lips, hand...). Returns a label
    per pixel. Uses scikit-image if installed, else a simple brightness-band split."""
    H, W = gray.shape
    f = 700 / max(H, W)                                # segment a small copy: fast
    small = np.asarray(Image.fromarray((gray * 255).astype(np.uint8))
                       .resize((max(1, round(W * f)), max(1, round(H * f))), Image.LANCZOS),
                       dtype=np.float32) / 255
    try:
        from skimage.segmentation import felzenszwalb
        lab = felzenszwalb(small, scale=scale, sigma=1.5, min_size=int((min_cube * f * 3) ** 2))
    except ImportError:
        print("scikit-image not found: using simple brightness bands (pip install scikit-image)")
        lab = np.floor(blur(small, 3) * 6).clip(0, 5).astype(np.int32)
    return np.asarray(Image.fromarray(lab.astype(np.int32), mode="I").resize((W, H), Image.NEAREST))


def region_depths(gray, labels, invert):
    """One depth per feature, 0..1, from its average brightness (rank-spread so
    features land on clearly separate depth steps)."""
    n = labels.max() + 1
    cnt = np.bincount(labels.ravel(), minlength=n)
    mean = np.bincount(labels.ravel(), gray.ravel(), minlength=n) / np.maximum(cnt, 1)
    if invert:
        mean = 1 - mean
    order = np.argsort(np.argsort(mean))               # rank of each region
    ranked = order / max(n - 1, 1)
    return 0.5 * ranked + 0.5 * mean                   # mix rank + actual brightness


def relief_map(gray, labels, rdepth, args):
    """Depth 0..1 per pixel, like a sculpted relief of the photo:
    - feature steps: each feature (hair, face, lips...) has its own base depth
    - shape: smoothed brightness makes forehead/nose/cheeks bulge and
      eyes/mouth sink, so depth also flows inside a feature."""
    H, W = gray.shape
    g = 1 - gray if args.invert else gray
    steps = rdepth[labels]
    shape = blur(g, max(2, args.max_size // 6))
    broad = blur(g, max(4, args.max_size))
    d = args.steps * steps + (1 - args.steps) * (0.6 * shape + 0.4 * broad)
    d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
    return d ** 1.2          # push the dark areas back further -> deeper trenches


def build_layers(gray, labels, dmap, x, y, size, parent_z, args, rng, max_z, out):
    """Quadtree over the relief. A square splits where features meet, where depth
    changes quickly, or where the photo is detailed, so small cubes gather on edges
    and slopes and big cubes fill flat areas. A split square leaves its big cube
    behind, at its farthest depth, with the smaller cubes stacked in front."""
    patch = gray[y:y + size, x:x + size]
    if patch.size == 0:
        return
    dp = dmap[y:y + size, x:x + size]
    lp = labels[y:y + size, x:x + size].ravel()
    purity = np.bincount(lp).max() / lp.size
    b = float(patch.mean())
    b = 1 - b if args.invert else b

    split = size > args.min_size and (
        purity < 0.9
        or float(dp.max() - dp.min()) > args.slope
        or patch.std() * 255 > args.detail
        or (size >= args.min_size * 4 and rng.random() < args.mix))

    z = (float(dp.min()) if split else float(dp.mean())) * max_z
    if parent_z is not None:
        z = max(z, parent_z + size * 0.25)
    z += rng.normal(0, 0.08 * args.jitter * size)
    out.append(dict(x=x + size / 2, y=y + size / 2, s=size, z=z, b=b, leaf=not split))
    if split:
        h = size // 2
        for dx in (0, h):
            for dy in (0, h):
                build_layers(gray, labels, dmap, x + dx, y + dy, h, z, args, rng, max_z, out)


# ---------------------------------------------------------------- pencil
def _hash(a, b, seed):
    """Cheap deterministic per-cell random numbers in [0,1)."""
    x = (a.astype(np.int64) * 73856093) ^ (b.astype(np.int64) * 19349663) ^ (seed * 83492791)
    x = (x ^ (x >> 13)) * 1274126177
    return ((x ^ (x >> 16)) & 0xFFFF).astype(np.float32) / 65536.0


def strokes(h, w, angle_deg, spacing, length, seed, gap=0.15):
    """A field of individual pencil strokes at one angle. Returns ink 0..1."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = math.radians(angle_deg)
    u = xx * math.cos(a) + yy * math.sin(a)          # across the strokes
    v = -xx * math.sin(a) + yy * math.cos(a)         # along the strokes
    line = np.floor(u / spacing)
    # each line is cut into strokes of slightly different length / start
    off = _hash(line, line * 0 + 7, seed) * length
    seg = np.floor((v + off) / length)
    t = ((v + off) / length) - seg                   # 0..1 along this stroke
    r1 = _hash(line, seg, seed + 1)
    r2 = _hash(line, seg, seed + 2)
    r3 = _hash(line, seg, seed + 3)
    # strokes curve a little and drift sideways
    centre = spacing * (0.5 + 0.25 * (r3 - 0.5)) + 0.6 * np.sin(t * math.pi + r1 * 6)
    d = np.abs((u - line * spacing) - centre)
    width = 0.15 + 0.35 * r2                         # px, varies per stroke
    profile = np.clip(1 - d / (width + 0.5), 0, 1)
    taper = np.clip(np.sin(t * math.pi) * 1.6, 0, 1)  # pressure fades at both ends
    present = (r1 > gap).astype(np.float32)
    pressure = 0.45 + 0.55 * r2
    return profile * taper * present * pressure


def pencil(tone, labels, strength, seed):
    """tone: 0..1 shading. labels: face id per pixel. Returns a pencil drawing 0..1."""
    h, w = tone.shape
    k = w / 1400.0                                   # scale stroke size with image
    # base hatch direction per face: background, front, top, right, bottom, left
    face_angle = {0: 50, 1: 35, 2: 4, 3: 82, 4: -4, 5: 98}
    # (angle offset, spacing, tone where this layer starts, gap)
    layers = [
        (0,   2.8, 1.05, 0.10),   # everything gets one light layer
        (-70, 3.0, 0.72, 0.15),   # cross-hatch in mid tones
        (25,  2.8, 0.50, 0.15),
        (-35, 2.6, 0.32, 0.10),   # dense in shadows
    ]
    smooth_tone = np.array(Image.fromarray((tone * 255).astype(np.uint8))
                           .filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255
    ink = np.zeros_like(tone)
    for li, (doff, sp, thr, gap) in enumerate(layers):
        weight = np.clip((thr - smooth_tone) / 0.22, 0, 1)
        if weight.max() == 0:
            continue
        layer = np.zeros_like(tone)
        for lab, ang in face_angle.items():
            m = labels == lab
            if not m.any():
                continue
            st = strokes(h, w, ang + doff, sp * k, 40 * k, seed + li * 17 + lab, gap)
            layer[m] = st[m]
        ink = 1 - (1 - ink) * (1 - layer * weight * 0.55)   # strokes build up like graphite

    # soft graphite wash underneath, much lighter than the shading
    wash = 0.22 + 0.78 * np.clip(tone, 0, 1) ** 0.85
    rng = np.random.default_rng(seed)
    paper = rng.normal(0, 0.025, (h, w)).astype(np.float32)
    blot = rng.random((h // 64 + 2, w // 64 + 2)).astype(np.float32)
    blot = np.array(Image.fromarray((blot * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC),
                    dtype=np.float32) / 255
    out = wash * (1 - ink * 0.8 * strength) * (0.97 + 0.03 * blot) + paper
    return np.clip(out, 0, 1)


# ---------------------------------------------------------------- render
FACE_ID = {"front": 1, "top": 2, "right": 3, "bottom": 4, "left": 5}


def shift(a, dx, dy):
    """Shift an image by whole pixels, repeating the edge."""
    h, w = a.shape
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return a[ys][:, xs]


def blur(a, r):
    """Approximate Gaussian blur (three box blurs) in pure numpy."""
    r = max(1, int(r))
    out = a.astype(np.float32)
    for _ in range(3):
        for axis in (0, 1):
            p = np.pad(out, [(r + 1, r) if ax == axis else (0, 0) for ax in (0, 1)], mode="edge")
            c = np.cumsum(p, axis=axis)
            if axis == 0:
                out = (c[2 * r + 1:] - c[:-2 * r - 1]) / (2 * r + 1)
            else:
                out = (c[:, 2 * r + 1:] - c[:, :-2 * r - 1]) / (2 * r + 1)
    return out


def render(gray, args):
    H, W = gray.shape
    rng = np.random.default_rng(args.seed)
    max_z = max(W, H) * 0.22 * args.depth            # deep relief -> strong perspective

    labels_f = feature_regions(gray, args.features, args.min_size)
    rdepth = region_depths(gray, labels_f, args.invert)
    dmap = relief_map(gray, labels_f, rdepth, args)
    cubes = []
    for y in range(0, H, args.max_size):
        for x in range(0, W, args.max_size):
            build_layers(gray, labels_f, dmap, x, y, args.max_size, None, args, rng, max_z, cubes)
    cubes.sort(key=lambda c: c["z"])                   # far first (painter's algorithm)
    z_top = max(c["z"] for c in cubes)

    SS = 2                                             # supersample for smooth edges
    canvas = Image.new("L", (W * SS, H * SS), 20)
    draw = ImageDraw.Draw(canvas)
    labels = Image.new("L", (W * SS, H * SS), 0)
    ldraw = ImageDraw.Draw(labels)
    zbuf = Image.new("I", (W * SS, H * SS), 0)         # depth of what is visible, for shadows
    zdraw = ImageDraw.Draw(zbuf)

    cx, cy = W / 2, H / 2
    focal = max(W, H) * 0.95

    def proj(px, py, z):
        sc = focal / (focal - z)
        return ((cx + (px - cx) * sc) * SS, (cy + (py - cy) * sc) * SS)

    face_light = {"front": 1.0, "top": 0.9, "left": 0.75, "right": 0.5, "bottom": 0.38}

    def sketchy_outline(pts, ink):
        if args.no_hatch:
            draw.line(pts + [pts[0]], fill=ink, width=1)
            return
        n = len(pts)
        for i in range(n):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
            dx, dy = x1 - x0, y1 - y0
            for _ in range(2):
                o = rng.uniform(0.02, 0.10)
                jx, jy = rng.normal(0, 0.6, 2)
                draw.line([(x0 - dx * o + jx, y0 - dy * o + jy),
                           (x1 + dx * o + jx, y1 + dy * o + jy)],
                          fill=int(ink + rng.uniform(0, 50)), width=1)

    for c in cubes:
        j = args.jitter
        s = c["s"] * (0.86 + 0.1 * rng.random() * (1 - 0.5 * j)) * (0.92 if not c["leaf"] else 1)
        rot = rng.normal(0, 0.06 * j)
        half = s / 2
        cr, sr = math.cos(rot), math.sin(rot)
        mx, my, z = c["x"], c["y"], c["z"]
        corners = [(mx + ox * cr - oy * sr, my + ox * sr + oy * cr)
                   for ox, oy in ((-half, -half), (half, -half), (half, half), (-half, half))]
        back_z = z - s
        back = [proj(px, py, back_z) for px, py in corners]
        front = [proj(px, py, z) for px, py in corners]
        base = 95 + 110 * c["b"] + 50 * min(1.0, c["z"] / max(z_top, 1)) ** 2

        for name, i, k in (("top", 0, 1), ("right", 1, 2), ("bottom", 2, 3), ("left", 3, 0)):
            poly = [back[i], back[k], front[k], front[i]]
            draw.polygon(poly, fill=int(face_light[name] * base))
            ldraw.polygon(poly, fill=FACE_ID[name])
            zdraw.polygon(poly, fill=int((z - s / 2) * 16))
            sketchy_outline(poly, 25)
        draw.polygon(front, fill=int(base))
        ldraw.polygon(front, fill=FACE_ID["front"])
        zdraw.polygon(front, fill=int(z * 16))
        sketchy_outline(front, 25)

    tone = np.asarray(canvas.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255
    lab = np.asarray(labels.resize((W, H), Image.NEAREST))
    zmap = np.asarray(zbuf, dtype=np.float32)[::SS, ::SS] / 16

    # ---- layering cues
    # 1. recessed layers are darker (depth fog)
    zn = np.clip(zmap / max(z_top, 1), 0, 1)
    tone *= 0.35 + 0.65 * zn ** 0.9
    # 2. cubes cast shadows down-right onto the layers behind them
    shadow = np.zeros_like(zmap)
    for d in range(2, int(args.max_size * 1.2), 2):
        diff = shift(zmap, d, d) - zmap - d * 1.1
        shadow = np.maximum(shadow, np.clip(diff / 10, 0, 1))
    shadow = blur(shadow, 1.5)
    tone *= 1 - 0.5 * shadow * args.shadow
    # 3. ambient occlusion: pockets between taller cubes get darker
    ao = np.clip((blur(zmap, 8) - zmap) / (max_z * 0.15), 0, 1)
    tone *= 1 - 0.55 * ao * args.shadow
    tone = np.clip(tone, 0, 1)

    if args.no_hatch or args.hatch <= 0:
        return Image.fromarray((tone * 255).astype(np.uint8))
    out = pencil(tone, lab, args.hatch, args.seed)
    return Image.fromarray((out * 255).astype(np.uint8))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--width", type=int, default=1800, help="output width in px")
    ap.add_argument("--min-size", type=int, default=12)
    ap.add_argument("--max-size", type=int, default=64)
    ap.add_argument("--detail", type=float, default=22)
    ap.add_argument("--steps", type=float, default=0.45,
                    help="0 = smooth sculpted relief, 1 = flat plane per feature")
    ap.add_argument("--slope", type=float, default=0.06,
                    help="split cubes where depth changes more than this (lower = more small cubes)")
    ap.add_argument("--features", type=float, default=300,
                    help="feature size for depth regions: lower = more, smaller features")
    ap.add_argument("--depth", type=float, default=1.0)
    ap.add_argument("--jitter", type=float, default=0.6)
    ap.add_argument("--hatch", type=float, default=1.0)
    ap.add_argument("--shadow", type=float, default=1.0, help="strength of shadows/depth darkening")
    ap.add_argument("--mix", type=float, default=0.12, help="chance flat areas still split into smaller layers")
    ap.add_argument("--contrast", type=float, default=1.0, help="autocontrast cutoff %%")
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--no-hatch", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    im = ImageOps.exif_transpose(Image.open(args.input)).convert("L")
    h = round(im.height * args.width / im.width)
    im = im.resize((args.width, h), Image.LANCZOS)
    im = ImageOps.autocontrast(im, cutoff=args.contrast)
    im = im.filter(ImageFilter.GaussianBlur(1))          # calmer quadtree decisions
    gray = np.asarray(im, dtype=np.float32) / 255

    out = render(gray, args)
    out.save(args.output)
    print(f"saved {args.output}  ({out.width}x{out.height})")


if __name__ == "__main__":
    main()
