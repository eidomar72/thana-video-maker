"""Motion templates for the Thana Bullions video maker.

Instead of zooming over finished pictures, the product is cut out of its photo and animated in a lit
scene: a 3D turn into place, a light sweep across the metal, a floor reflection, floating gold dust,
words that slide up into place, quick cuts with a flash, film grain and a vignette.

render_spotlight(recipe, files, out_path) makes a 1080 x 1920 MP4 (H.264 + AAC).
"""
import math
import random
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

W, H, FPS = 1080, 1920, 30


# ---------------------------------------------------------------- easing

def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_in_out(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def back_out(t, s=1.6):
    t = clamp(t) - 1
    return t * t * ((s + 1) * t + s) + 1


def seg(t, a, b):
    """0..1 progress of t inside [a, b]."""
    return clamp((t - a) / max(1e-6, b - a))


# ---------------------------------------------------------------- the product cut out of its photo

def cutout(path, max_dim=1800):
    im = Image.open(path)
    im.load()
    if im.mode in ('RGBA', 'LA') and im.getchannel('A').getextrema()[0] < 250:
        im = im.convert('RGBA')
    else:
        rgb = im.convert('RGB')
        a = np.asarray(rgb).astype(np.int16)
        near = (a.min(axis=2) >= 232) & ((a.max(axis=2) - a.min(axis=2)) <= 22)
        m = Image.fromarray((near * 255).astype(np.uint8)).convert('L').copy()  # a writable copy for flood fill
        w, h = m.size
        for x, y in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)]:
            if m.getpixel((x, y)) == 255:
                ImageDraw.floodfill(m, (x, y), 128)
        bg = np.asarray(m) == 128
        if bg.mean() < 0.03:  # not a catalog photo on white: show the whole photo as a card
            im = rgb
            if max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.LANCZOS)
            r = int(min(im.size) * 0.05)
            alpha = Image.new('L', im.size, 0)
            ImageDraw.Draw(alpha).rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=r, fill=255)
            im = im.convert('RGBA')
            im.putalpha(alpha)
            return im
        alpha = Image.fromarray(np.where(bg, 0, 255).astype(np.uint8)).convert('L')
        alpha = alpha.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(1.4))
        im = rgb.convert('RGBA')
        im.putalpha(alpha)
    bbox = im.getchannel('A').point(lambda v: 255 if v > 10 else 0).getbbox()
    if bbox:
        im = im.crop(bbox)
    if max(im.size) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.LANCZOS)
    return im


def enhance(im, target=1800):
    """Makes a catalog photo read as HD: enlarges small photos (Lanczos), lifts local contrast so the
    metal stops looking hazy, sharpens fine detail and warms up the colour a little. Alpha is kept."""
    if max(im.size) < target:
        f = target / max(im.size)
        im = im.resize((int(im.width * f), int(im.height * f)), Image.LANCZOS)
    a = im.getchannel('A')
    rgb = im.convert('RGB')
    arr = np.asarray(rgb, dtype=np.float32)
    al = np.asarray(a, dtype=np.float32)[..., None] / 255.0
    mean = (arr * al).sum(axis=(0, 1)) / max(1.0, float(al.sum()))
    filled = Image.fromarray((arr * al + mean * (1 - al)).astype(np.uint8))  # no white halo when sharpening
    filled = filled.filter(ImageFilter.UnsharpMask(radius=28, percent=38, threshold=0))   # clarity
    filled = filled.filter(ImageFilter.UnsharpMask(radius=1.6, percent=140, threshold=2))  # detail
    filled = ImageEnhance.Contrast(filled).enhance(1.06)
    filled = ImageEnhance.Color(filled).enhance(1.10)
    out = filled.convert('RGBA')
    out.putalpha(a)
    return out


class Mips:
    """The product at a few sizes, so every shot samples from a properly downscaled copy (crisp lines,
    no shimmer) instead of squeezing a big photo with plain bicubic sampling."""
    def __init__(self, im):
        self.levels = [im]
        w = im.width
        while w > 500:
            w = int(w * 0.7)
            self.levels.append(im.resize((w, int(im.height * w / im.width)), Image.LANCZOS))
        self.width, self.height, self.size = im.width, im.height, im.size

    def pick(self, width):
        best = self.levels[0]
        for lv in self.levels:
            if lv.width >= width * 1.15:
                best = lv
        return best


def find_coeffs(dst, src):
    """PIL perspective coefficients that map output points dst to input points src."""
    m = []
    for (x, y), (u, v) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        m.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    A = np.array(m, dtype=np.float64)
    B = np.array([c for p in src for c in p], dtype=np.float64)
    return np.linalg.solve(A, B).tolist()


def place(img, cx, cy, width, tilt=0.0, roll=0.0, flip=False):
    """The cut-out product drawn on a full frame: centred at (cx, cy), `width` px wide, turned `tilt`
    degrees around its vertical axis (with perspective) and `roll` degrees in the picture plane.
    Returns (rgb float32 H x W x 3, alpha float32 H x W) or None when off screen."""
    if isinstance(img, Mips):
        img = img.pick(width)
    w, h = img.size
    s = width / w
    th = math.radians(tilt)
    ro = math.radians(roll)
    d = 2.6 * w
    pts = []
    for X, Y in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]:
        z = X * math.sin(th)
        f = d / (d + z)
        x, y = X * math.cos(th) * f, Y * f
        if flip:
            y = -y
        x, y = x * math.cos(ro) - y * math.sin(ro), x * math.sin(ro) + y * math.cos(ro)
        pts.append((cx + x * s, cy + y * s))
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    co = find_coeffs(pts, src)
    layer = img.transform((W, H), Image.PERSPECTIVE, co, resample=Image.BICUBIC)
    a = np.asarray(layer, dtype=np.float32) / 255.0
    return a[..., :3], a[..., 3]


# ---------------------------------------------------------------- scene pieces

class Scene:
    def __init__(self, pal, seed=7):
        self.pal = {k: np.array(v, dtype=np.float32) / 255.0 for k, v in pal.items()}
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        top, bot = self.pal['bg'], self.pal['bg2']
        self.base = (top[None, None, :] * (1 - yy[..., None] ** 0.8) + bot[None, None, :] * (yy[..., None] ** 0.8)) * np.ones((H, W, 1), np.float32)
        Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
        self.X, self.Y = X, Y
        r = np.sqrt(((X - W / 2) / W) ** 2 + ((Y - H * 0.46) / H) ** 2)
        self.vignette = np.clip(1.08 - 0.95 * r ** 1.6, 0.25, 1.0)[..., None]
        rng = np.random.default_rng(seed)
        self.grain = [rng.normal(0, 0.010, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]
        self.parts = [dict(x=random.Random(seed + i).uniform(0, W), y=random.Random(seed * 3 + i).uniform(0, H),
                           v=random.Random(seed * 5 + i).uniform(18, 70), r=random.Random(seed * 7 + i).uniform(1.2, 4.2),
                           ph=random.Random(seed * 11 + i).uniform(0, 6.28)) for i in range(70)]
        self.sprites = {}

    def background(self, t, gx, gy, glow):
        out = self.base.copy()
        g = np.exp(-(((self.X - gx) / (W * 0.42)) ** 2 + ((self.Y - gy) / (W * 0.42)) ** 2))[..., None]
        out += g * self.pal['glow'] * glow * 0.55
        # slow drifting light blobs (bokeh)
        for i in range(3):
            bx = W * (0.2 + 0.3 * i) + 60 * math.sin(t * 0.4 + i)
            by = H * (0.25 + 0.22 * i) + 40 * math.cos(t * 0.3 + i * 2)
            b = np.exp(-(((self.X - bx) / 260) ** 2 + ((self.Y - by) / 260) ** 2))[..., None]
            out += b * self.pal['glow'] * 0.05
        return out

    def floor(self, out, y0, strength=0.5):
        """A soft glossy floor line where the product stands."""
        band = np.exp(-((self.Y - y0) / 6.0) ** 2)[..., None] * np.exp(-((self.X - W / 2) / (W * 0.33)) ** 2)[..., None]
        out += band * self.pal['glow'] * strength * 0.35
        below = (self.Y > y0)[..., None]
        out[:] = np.where(below, out * 0.82, out)

    def shadow(self, out, cx, y, wd, k=0.75):
        s = np.exp(-(((self.X - cx) / (wd * 0.42)) ** 2 + ((self.Y - y) / 22.0) ** 2))[..., None]
        out *= 1 - s * k

    def over(self, out, rgb, a, k=1.0):
        a = (a * k)[..., None]
        out *= 1 - a
        out += rgb * a

    def sweep(self, out, a, p, angle=62, width=90, k=0.55):
        """A band of light crossing the metal (only on the product)."""
        th = math.radians(angle)
        u = self.X * math.cos(th) + self.Y * math.sin(th)
        band = np.exp(-((u - p) / width) ** 2) * a * k
        hot = np.clip(self.pal['glow'] * 0.45 + 0.62, 0, 1)
        out += band[..., None] * hot * (1 - out)

    def dust(self, out, t, k=1.0):
        for p in self.parts:
            y = (p['y'] - p['v'] * t) % (H + 40) - 20
            x = p['x'] + 14 * math.sin(t * 0.8 + p['ph'])
            tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 3.1 + p['ph'] * 2))
            r = p['r']
            R = int(r * 4) + 1
            x0, y0 = int(x) - R, int(y) - R
            if x0 < 0 or y0 < 0 or x0 + 2 * R + 1 > W or y0 + 2 * R + 1 > H:
                continue
            key = round(r, 1)
            if key not in self.sprites:
                yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
                self.sprites[key] = np.exp(-(xx ** 2 + yy ** 2) / (2 * (r * 0.9) ** 2))
            spr = self.sprites[key]
            out[y0:y0 + spr.shape[0], x0:x0 + spr.shape[1]] += (spr * tw * k * 0.55)[..., None] * self.pal['glow'] * 1.4

    def finish(self, out, n, flash=0.0, fade=1.0):
        g = self.grain[n % len(self.grain)]
        g = np.repeat(np.repeat(g, 2, axis=0), 2, axis=1)[:H, :W, None]
        out += g
        out *= self.vignette
        if flash > 0:
            out += (1 - out) * flash
        out *= fade
        return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------- words

class Text:
    def __init__(self, text, font, size, color, tracking=0, shadow=True, max_width=W - 110):
        f = ImageFont.truetype(font, size)
        full = self._width(f, text, tracking)
        if full > max_width and size > 20:  # too wide for the screen: smaller type, never cut off
            size = max(20, int(size * max_width / full))
            tracking = tracking * max_width / full
            f = ImageFont.truetype(font, size)
        self.words = []
        x = 0
        for word in ([text] if tracking else text.split(' ')):  # spaced-out labels stay one piece
            bw = self._width(f, word, tracking)
            self.words.append((word, x, bw))
            x += bw + self._width(f, ' ', tracking) + size * 0.06
        self.width = int(x - (self._width(f, ' ', tracking) + size * 0.06)) if self.words else 0
        asc, desc = f.getmetrics()
        self.height = asc + desc
        self.f, self.size, self.tracking = f, size, tracking
        self.color = tuple(int(c) for c in color)
        self.layers = [self._word(w) for w, _, _ in self.words]
        self.shadow = shadow

    @staticmethod
    def _width(f, s, tracking):
        if not tracking:
            return f.getlength(s)
        return sum(f.getlength(ch) + tracking for ch in s) - (tracking if s else 0)

    def _word(self, word):
        w = int(self._width(self.f, word, self.tracking)) + 8
        im = Image.new('RGBA', (w, self.height + 8), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        if self.tracking:
            x = 2
            for ch in word:
                d.text((x, 2), ch, font=self.f, fill=self.color + (255,))
                x += self.f.getlength(ch) + self.tracking
        else:
            d.text((2, 2), word, font=self.f, fill=self.color + (255,))
        return np.asarray(im, dtype=np.float32) / 255.0

    def draw(self, out, cx, y, t, stagger=0.09, dur=0.5, mode='rise', alpha=1.0):
        """Words slide up into place from behind a line, one after another (t = seconds since start)."""
        x0 = cx - self.width / 2
        for i, ((word, wx, ww), lay) in enumerate(zip(self.words, self.layers)):
            p = ease_out(seg(t, i * stagger, i * stagger + dur))
            if p <= 0:
                continue
            h, w = lay.shape[:2]
            px = int(x0 + wx)
            if mode == 'rise':
                off = int((1 - p) * h * 0.95)
                rows = slice(0, h - off)
                ty = int(y) + off
                src = lay[rows]
            else:
                src = lay
                ty = int(y)
            a = src[..., 3:4] * alpha * (p if mode != 'rise' else min(1.0, p * 1.4))
            hh, ww2 = src.shape[:2]
            if ty < 0 or px < 0 or ty + hh > H or px + ww2 > W or hh <= 0:
                continue
            region = out[ty:ty + hh, px:px + ww2]
            if self.shadow:
                region *= 1 - a * 0.35
            region *= 1 - a
            region += src[..., :3] * a


def pill(text, font, size, fg, bg, pad=(34, 16)):
    f = ImageFont.truetype(font, size)
    tw = int(sum(f.getlength(ch) + 4 for ch in text))
    asc, desc = f.getmetrics()
    w, h = tw + pad[0] * 2, asc + pad[1] * 2
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=tuple(bg) + (255,))
    x = pad[0]
    for ch in text:
        d.text((x, pad[1] - 2), ch, font=f, fill=tuple(fg) + (255,))
        x += f.getlength(ch) + 4
    return np.asarray(im, dtype=np.float32) / 255.0


def blit(out, lay, cx, cy, scale=1.0, alpha=1.0):
    if scale != 1.0:
        im = Image.fromarray((lay * 255).astype(np.uint8), 'RGBA')
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
        lay = np.asarray(im, dtype=np.float32) / 255.0
    h, w = lay.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
        return
    a = lay[..., 3:4] * alpha
    region = out[y0:y0 + h, x0:x0 + w]
    region *= 1 - a
    region += lay[..., :3] * a


# ---------------------------------------------------------------- the product spotlight

def render_spotlight(r, files, out_path, music=None):
    """r: recipe with palette, kicker, title, line, sale, end_line, cta, fonts (local paths)."""
    pal = r['palette']
    fonts = r['fonts']
    prod = Mips(enhance(cutout(files['product'], max_dim=2400)))
    logo = Image.open(files['logo']).convert('RGBA') if files.get('logo') else None
    sc = Scene(pal)
    ink = pal.get('title', (250, 242, 224))
    acc = pal.get('accent', (232, 190, 96))
    kick = Text(r.get('kicker', ''), fonts['semi'], 36, acc, tracking=10, shadow=False)
    tsize = 118
    for tsize in (118, 104, 92, 82):
        title_lines = wrap_title(r.get('title', '').upper(), fonts['display'], tsize, W - 150, max_lines=99)
        if len(title_lines) <= 3:
            break
    title_lines = balanced_title(r.get('title', '').upper(), fonts['display'], tsize, W - 150)
    lh = int(tsize * 1.085)
    titles = [Text(t, fonts['display'], tsize, ink) for t in title_lines]
    line = Text(r.get('line', ''), fonts['med'], 46, pal.get('sub', (220, 205, 180)), shadow=False)
    sale = r.get('sale', '')
    badge = pill(sale, fonts['bold'], 48, (255, 255, 255), (206, 28, 46)) if sale else None
    endl = Text(r.get('end_line', 'Shop it at thanabullions.com'), fonts['semi'], 60, ink, shadow=False)
    cta = pill(r.get('cta', 'LINK IN BIO'), fonts['bold'], 38, (17, 17, 17), acc)
    logo_lay = None
    if logo:
        lw = 600
        lh = int(logo.height * lw / logo.width)
        lg = logo.resize((lw, lh), Image.LANCZOS)
        card = Image.new('RGBA', (lw + 80, lh + 56), (0, 0, 0, 0))
        ImageDraw.Draw(card).rounded_rectangle((0, 0, card.width - 1, card.height - 1), radius=28, fill=(250, 247, 240, 255))
        card.alpha_composite(lg, (40, 28))
        logo_lay = np.asarray(card, dtype=np.float32) / 255.0

    pw = W * 0.74  # product width in the hero shot
    aspect = prod.height / prod.width
    S1, S2, S3, S4, END = 0.0, 2.4, 4.6, 7.2, 9.6
    frames = int(END * FPS)
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-']
    if music:
        cmd += ['-stream_loop', '-1', '-i', music]
    else:
        cmd += ['-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=44100']
    cmd += ['-map', '0:v', '-map', '1:a', '-t', '%.3f' % END, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
            '-maxrate', '10M', '-bufsize', '20M', '-profile:v', 'high', '-level', '4.1', '-pix_fmt', 'yuv420p', '-g', str(FPS * 2),
            '-af', 'afade=t=in:d=0.3,afade=t=out:st=%.2f:d=1.2' % (END - 1.2), '-c:a', 'aac', '-b:a', '160k', '-ar', '44100', '-ac', '2',
            '-movflags', '+faststart', out_path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for n in range(frames):
            t = n / FPS
            flash = 0.0
            for cut in (S2, S3, S4):
                if 0 <= t - cut < 0.14:
                    flash = 0.28 * (1 - (t - cut) / 0.14)
            if t < S2:  # 1. reveal: the product turns into place, light sweeps across
                k = ease_out(seg(t, 0.0, 1.6))
                cx, cy = W / 2, H * 0.43 + (1 - k) * 60
                width = pw * (0.84 + 0.16 * k)
                out = sc.background(t, cx, cy, 0.4 + 0.6 * k)
                fy = cy + width * aspect / 2
                sc.floor(out, fy + 4, 0.6 * k)
                rgb, a = place(prod, cx, fy + width * aspect / 2 + 8, width, tilt=-24 * (1 - k), flip=True)
                sc.over(out, rgb, a, 0.22 * k * np.clip((sc.Y - fy) / -260 + 1, 0, 1))
                sc.shadow(out, cx, fy + 6, width, 0.8 * k)
                rgb, a = place(prod, cx, cy, width, tilt=-24 * (1 - k))
                sc.over(out, rgb, a)
                sc.sweep(out, a, -900 + 3400 * ease_in_out(seg(t, 0.7, 1.9)))
                sc.dust(out, t, 0.8)
                kick.draw(out, W / 2, H * 0.78, t - 1.0, stagger=0.05, dur=0.45)
                fade = ease_out(seg(t, 0.0, 0.35))
            elif t < S3:  # 2. macro: a slow close-up drift over the metal
                u = seg(t, S2, S3)
                width = min(pw * (1.75 + 0.15 * u), prod.width * 1.45)
                cx = W / 2 + (0.08 - 0.16 * u) * width
                cy = H * 0.50 + (0.10 - 0.06 * u) * width * aspect
                out = sc.background(t, W / 2, H / 2, 1.0)
                rgb, a = place(prod, cx, cy, width, tilt=6 * (1 - u), roll=-2 + 3 * u)
                sc.over(out, rgb, a)
                sc.sweep(out, a, -600 + 3200 * ease_in_out(seg(t, S2 + 0.5, S3)), angle=70, width=140, k=0.75)
                sc.dust(out, t, 0.6)
                fade = 1.0
            elif t < S4:  # 3. the name: product up top, words slide up into place
                u = seg(t, S3, S4)
                width = pw * (0.80 + 0.05 * u)
                cx, cy = W / 2, H * 0.33
                out = sc.background(t, cx, cy, 0.9)
                fy = cy + width * aspect / 2
                sc.floor(out, fy + 4, 0.5)
                sc.shadow(out, cx, fy + 6, width, 0.7)
                rgb, a = place(prod, cx, cy, width, tilt=8 - 10 * u)
                sc.over(out, rgb, a)
                sc.sweep(out, a, -800 + 3200 * ease_in_out(seg(t, S3 + 0.9, S4)), k=0.6)
                sc.dust(out, t, 0.7)
                y = H * 0.615
                kick.draw(out, W / 2, y - 78, t - S3 - 0.05, stagger=0.0, dur=0.35, mode='fade')
                for i, tx in enumerate(titles):
                    tx.draw(out, W / 2, y + i * lh, t - S3 - 0.15 - i * 0.18)
                ly = y + len(titles) * lh + 26
                line.draw(out, W / 2, ly, t - S3 - 0.8, stagger=0.04, dur=0.4, mode='fade')
                if badge is not None:
                    b = back_out(seg(t, S3 + 1.0, S3 + 1.4))
                    if b > 0:
                        blit(out, badge, W / 2, ly + 130, scale=max(0.05, b), alpha=min(1.0, b * 1.5))
                fade = 1.0
            else:  # 4. end: brand, where to buy
                u = seg(t, S4, END)
                k = ease_out(seg(t, S4, S4 + 0.6))
                width = pw * (0.62 - 0.04 * u)
                cx, cy = W / 2, H * 0.30
                out = sc.background(t, cx, cy, 0.8)
                rgb, a = place(prod, cx, cy, width, tilt=-6 + 12 * u)
                sc.over(out, rgb, a)
                sc.dust(out, t, 1.0)
                if logo_lay is not None:
                    blit(out, logo_lay, W / 2, H * 0.60, scale=0.85 + 0.15 * back_out(seg(t, S4 + 0.1, S4 + 0.6)), alpha=k)
                endl.draw(out, W / 2, H * 0.675, t - S4 - 0.45, stagger=0.06, dur=0.45)
                c = back_out(seg(t, S4 + 0.9, S4 + 1.3))
                if c > 0:
                    blit(out, cta, W / 2, H * 0.775, scale=max(0.05, c), alpha=min(1.0, c * 1.5))
                fade = 1.0 - 0.0 * u
            p.stdin.write(sc.finish(out, n, flash, fade).tobytes())
    finally:
        p.stdin.close()
        rc = p.wait()
    if rc != 0:
        raise RuntimeError('ffmpeg failed (code %d)' % rc)
    return END


def balanced_title(text, font, size, width, max_lines=3):
    """Wraps into as few lines as fit, with the lines about the same length (no lonely last word)."""
    n = len(wrap_title(text, font, size, width, max_lines=99))
    if n <= 1 or n > max_lines:
        return wrap_title(text, font, size, width, max_lines)
    lo, hi = width * 0.4, float(width)
    for _ in range(16):
        mid = (lo + hi) / 2
        if len(wrap_title(text, font, size, mid, max_lines=99)) <= n:
            hi = mid
        else:
            lo = mid
    return wrap_title(text, font, size, hi, max_lines)


def wrap_title(text, font, size, width, max_lines=3):
    f = ImageFont.truetype(font, size)
    words, lines, cur = text.split(), [], ''
    for w in words:
        test = (cur + ' ' + w).strip()
        if f.getlength(test) <= width or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip('.,') + '...'
    return lines
