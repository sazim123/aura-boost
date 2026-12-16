"""AuraCam - effect toolkit (numpy + OpenCV only, no mediapipe here)."""
import math
from functools import lru_cache

import cv2
import numpy as np

F32 = np.float32


@lru_cache(maxsize=8)
def grid(W, H):
    X, Y = np.meshgrid(np.arange(W, dtype=F32), np.arange(H, dtype=F32))
    return X, Y


@lru_cache(maxsize=8)
def vignette(W, H):
    X, Y = grid(W, H)
    r = np.sqrt(((X - W / 2) / (W / 2)) ** 2 + ((Y - H / 2) / (H / 2)) ** 2) / 1.4142
    return np.clip(1.0 - 0.75 * r ** 2, 0, 1).astype(F32)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(F32)


def blur(img, sx, sy=None):
    """Gaussian blur; big sigmas run on a downscaled copy (fast)."""
    if sy is None:
        sy = sx
    sx, sy = max(float(sx), 0.01), max(float(sy), 0.01)
    f = 1
    while max(sx, sy) / f > 7:
        f *= 2
    if f > 1:
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=sx / f, sigmaY=sy / f)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sx, sigmaY=sy)


def gray(img):
    return img[..., 0] * 0.114 + img[..., 1] * 0.587 + img[..., 2] * 0.299


def over(bg, fg, a):
    return bg + (fg - bg) * a[..., None]


def rim_of(mask, s=5.0):
    """inner edge band of a soft mask"""
    return np.clip(mask * (1.0 - blur(mask, s)) * 2.2, 0, 1)


def outer_of(mask, s=8.0):
    return np.clip(blur(mask, s) * (1.0 - mask) * 2.0, 0, 1)


def bloom(layer, k=1.0, radii=(3, 9, 24, 60), w=(1.0, 0.8, 0.6, 0.45)):
    h, wd = layer.shape[:2]
    small = cv2.resize(layer, (max(1, wd // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    acc = np.zeros_like(small)
    for r, wi in zip(radii, w):
        acc += blur(small, r / 2.0) * (wi * k)
    return layer + cv2.resize(acc, (wd, h), interpolation=cv2.INTER_LINEAR)


def hsv2bgr(h, s=1.0, v=1.0):
    h = np.asarray(h, F32)
    s = np.broadcast_to(np.asarray(s, F32), h.shape)
    v = np.broadcast_to(np.asarray(v, F32), h.shape)
    hsv = np.dstack([(h % 1.0) * 360.0, s, v]).astype(F32)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def make_cmap(stops):
    pos = [s[0] for s in stops]
    cols = np.array([s[1] for s in stops], np.float64)
    x = np.linspace(0, 1, 256)
    return np.stack([np.interp(x, pos, cols[:, c]) for c in range(3)], 1).astype(F32)


class Noise:
    """Seamless fBm noise texture; get() returns it scrolled."""

    def __init__(self, W, H, seed=0, octaves=5):
        rng = np.random.default_rng(seed)
        acc = np.zeros((H, W), F32)
        amp, tot = 1.0, 0.0
        for o in range(octaves):
            gw = 2 ** (o + 2)
            gh = max(2, int(round(gw * H / W)))
            g = rng.random((gh, gw)).astype(F32)
            gp = np.pad(g, 2, mode="wrap")
            rw, rh = int(round((gw + 4) * W / gw)), int(round((gh + 4) * H / gh))
            big = cv2.resize(gp, (rw, rh), interpolation=cv2.INTER_CUBIC)
            px, py = int(round(2 * W / gw)), int(round(2 * H / gh))
            big = big[py:py + H, px:px + W]
            if big.shape != (H, W):
                big = cv2.resize(big, (W, H))
            acc += big * amp
            tot += amp
            amp *= 0.5
        acc /= tot
        acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-6)
        self.tex = acc.astype(F32)
        self.H, self.W = H, W

    def get(self, dx=0.0, dy=0.0):
        return np.roll(self.tex, (int(dy) % self.H, int(dx) % self.W), axis=(0, 1))


class Particles:
    def __init__(self, n, seed=1):
        self.rng = np.random.default_rng(seed)
        self.p = np.zeros((n, 2), F32)
        self.v = np.zeros((n, 2), F32)
        self.life = np.zeros(n, F32)
        self.mx = np.ones(n, F32)
        self.size = np.ones(n, F32)
        self.col = np.zeros(n, F32)

    def emit(self, pts, count, vel=(0, -60), spread=30.0, life=(0.8, 2.0), size=(1.0, 3.0), col=(0.0, 1.0)):
        if pts is None or len(pts) == 0 or count <= 0:
            return
        dead = np.flatnonzero(self.life <= 0)[:int(count)]
        k = len(dead)
        if k == 0:
            return
        r = self.rng
        idx = r.integers(0, len(pts), k)
        self.p[dead] = pts[idx] + r.normal(0, 2.0, (k, 2)).astype(F32)
        self.v[dead] = np.array(vel, F32) + r.normal(0, spread, (k, 2)).astype(F32)
        lf = r.uniform(life[0], life[1], k).astype(F32)
        self.life[dead] = lf
        self.mx[dead] = lf
        self.size[dead] = r.uniform(size[0], size[1], k)
        self.col[dead] = r.uniform(col[0], col[1], k)

    def step(self, dt, turb=30.0, t=0.0):
        a = self.life > 0
        if not a.any():
            return
        self.life[a] -= dt
        self.v[a, 0] += np.sin(self.p[a, 1] * 0.015 + t * 2.3 + self.col[a] * 6.0) * turb * dt * 4.0
        self.p[a] += self.v[a] * dt

    def draw(self, layer, cmap=None, gain=1.0):
        H, W = layer.shape[:2]
        three = layer.ndim == 3
        for i in np.flatnonzero(self.life > 0):
            x, y = float(self.p[i, 0]), float(self.p[i, 1])
            if x < 0 or y < 0 or x >= W or y >= H:
                continue
            f = float((self.life[i] / self.mx[i]) ** 0.7) * gain
            r = max(1, int(self.size[i] * (0.4 + 0.6 * f)))
            if three:
                c = cmap[int(self.col[i] * 255)] * f
                cv2.circle(layer, (int(x), int(y)), r, (float(c[0]), float(c[1]), float(c[2])), -1, cv2.LINE_AA)
            else:
                cv2.circle(layer, (int(x), int(y)), r, f, -1, cv2.LINE_AA)


def edge_points(mask, thr=0.3, step=3):
    ys, xs = np.nonzero(mask[::step, ::step] > thr)
    if len(xs) == 0:
        return None
    return np.stack([xs * step, ys * step], 1).astype(F32)


def wisps(mask, X, Y, nz, nz2, t, layers=3, amp=26.0, rise=1.0, strength=1.0, scale=1.0):
    """Smoke-like upward-drifting, torn copies of a mask."""
    acc = np.zeros_like(mask)
    for i in range(layers):
        k = i + 1
        ox = nz.get(37 * k + t * 25, -t * (40.0 + 20 * k) * rise)
        oy = nz2.get(91 * k, -t * (30.0 + 25 * k) * rise)
        mx = X + (ox - 0.5) * 3.0 * amp * k
        my = Y + (14.0 + 30.0 * k) * rise * scale * (0.4 + 1.2 * oy)
        w = cv2.remap(mask, mx.astype(F32), my.astype(F32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        n = nz.get(53 * k + t * 18, -t * 70 * rise - 120 * k)
        w = w * smooth(0.30, 0.62, n)
        acc = np.maximum(acc, w * (1.0 - 0.22 * i) * strength)
    return blur(np.clip(acc, 0, 1), 3.0)


def eye_list(T):
    if not T.has_face:
        return []
    return [(float(e[0]), float(e[1]), float(o)) for e, o in zip(T.eyes, T.eye_open)]


def draw_slit_eyes(layer, T, color=(1, 1, 1), core=(1, 1, 1), scale=1.0, flare=0.0):
    ang = math.degrees(T.roll)
    for (x, y, o) in eye_list(T):
        if o < 0.08:
            continue
        ax = max(2, int(T.eye_w * 0.6 * scale))
        ay = max(1, int(T.eye_w * 0.2 * scale * (0.2 + 0.8 * o)))
        c = (int(x), int(y))
        cv2.ellipse(layer, c, (int(ax * 1.7), int(ay * 2.3)), ang, 0, 360,
                    tuple(float(v) * 0.35 * o for v in color), -1, cv2.LINE_AA)
        cv2.ellipse(layer, c, (ax, ay), ang, 0, 360, tuple(float(v) * o for v in color), -1, cv2.LINE_AA)
        cv2.ellipse(layer, c, (max(1, int(ax * 0.6)), max(1, int(ay * 0.6))), ang, 0, 360,
                    tuple(float(v) * o for v in core), -1, cv2.LINE_AA)
        if flare > 0:
            d = (math.cos(T.roll), math.sin(T.roll))
            L = T.face_w * 0.9
            cv2.line(layer, (int(x - d[0] * L), int(y - d[1] * L)), (int(x + d[0] * L), int(y + d[1] * L)),
                     tuple(float(v) * flare * o for v in color), 2, cv2.LINE_AA)


def crack_tile(size=256, seed=3, n=46):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), F32)

    def branch(x, y, ang, length, depth):
        pts = [(x, y)]
        for _ in range(length):
            ang += rng.normal(0, 0.45)
            x += math.cos(ang) * 5
            y += math.sin(ang) * 5
            pts.append((x, y))
            if depth < 3 and rng.random() < 0.07:
                branch(x, y, ang + rng.choice([-1, 1]) * rng.uniform(0.5, 1.1), int(length * 0.55), depth + 1)
        cv2.polylines(img, [np.array(pts, np.int32).reshape(-1, 1, 2)], False,
                      1.0 if depth == 0 else 0.7, 1, cv2.LINE_AA)

    for _ in range(n):
        branch(rng.uniform(0, size), rng.uniform(0, size), rng.uniform(0, 6.28), int(rng.integers(8, 26)), 0)
    return img


def anchor_tile(tile, T, W, H, scale=1.9, dy=0.3):
    """Map a square tile onto the head (follows position, size, tilt)."""
    ts = tile.shape[0]
    s = (T.face_h * scale) / ts
    c, sn = math.cos(T.roll) * s, math.sin(T.roll) * s
    cx = T.face_c[0] - math.sin(T.roll) * (-dy * T.face_h)
    cy = T.face_c[1] + math.cos(T.roll) * (dy * T.face_h)
    h = ts / 2.0
    M = np.array([[c, -sn, cx - (c * h - sn * h)], [sn, c, cy - (sn * h + c * h)]], np.float64)
    return cv2.warpAffine(tile, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)


def paste_patch(dst, src, ex, ey, tx, ty, hw, hh, sc):
    H, W = dst.shape[:2]
    x0, x1, y0, y1 = int(ex - hw), int(ex + hw), int(ey - hh), int(ey + hh)
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H or x1 - x0 < 6 or y1 - y0 < 6:
        return
    w2, h2 = max(2, int((x1 - x0) * sc)), max(2, int((y1 - y0) * sc))
    patch = cv2.resize(src[y0:y1, x0:x1], (w2, h2), interpolation=cv2.INTER_LINEAR)
    yy, xx = np.mgrid[0:h2, 0:w2].astype(F32)
    a = np.clip(1.7 * (1.0 - np.hypot((xx - w2 / 2) / (w2 / 2), (yy - h2 / 2) / (h2 / 2))), 0, 1)
    bx0, by0 = int(tx - w2 / 2), int(ty - h2 / 2)
    cx0, cy0, cx1, cy1 = max(0, bx0), max(0, by0), min(W, bx0 + w2), min(H, by0 + h2)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    pa = patch[cy0 - by0:cy1 - by0, cx0 - bx0:cx1 - bx0]
    aa = a[cy0 - by0:cy1 - by0, cx0 - bx0:cx1 - bx0, None]
    roi = dst[cy0:cy1, cx0:cx1]
    dst[cy0:cy1, cx0:cx1] = roi + (pa - roi) * aa
