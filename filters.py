"""AuraCam - the filters. Each filter: apply(frame_f32_bgr, Track, time, Opt) -> f32 bgr."""
import math

import cv2
import numpy as np

from fx import (F32, grid, vignette, smooth, blur, gray, over, rim_of, outer_of, bloom, hsv2bgr,
                make_cmap, Noise, Particles, edge_points, wisps, eye_list, draw_slit_eyes,
                crack_tile, anchor_tile, paste_patch)


class Opt:
    def __init__(self):
        self.intensity = 1.0
        self.hide = 1.0
        self.bg = "auto"
        self.mirror = False
        self.filter = 0
        self.preview = True
        self.compare = False
        self.record = False
        self.mic = None
        self.virt = False


def arr(*v):
    return np.array(v, F32)


class Filter:
    title = "Base"
    hide = 0.0

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.s = H / 540.0
        self.X, self.Y = grid(W, H)
        self.rng = np.random.default_rng()
        self.nz = Noise(W, H, 7)
        self.nz2 = Noise(W, H, 11)
        self.vig = vignette(W, H)
        self._grain = [self.rng.normal(0, 1, (H, W, 1)).astype(F32) for _ in range(3)]
        self._gi = 0
        self._lt = None
        self.setup()

    def setup(self):
        pass

    def dt(self, t):
        d = 0.033 if self._lt is None else min(0.1, max(0.001, t - self._lt))
        self._lt = t
        return d

    def grain(self, amt):
        self._gi = (self._gi + 1) % 3
        return np.roll(self._grain[self._gi], int(self.rng.integers(0, self.H)), axis=0) * amt

    def bgsel(self, frame, opt, auto):
        m = opt.bg
        if m == "keep":
            return blur(frame, 2.0) * 0.5
        if m == "black":
            return np.zeros_like(frame)
        if m == "white":
            return np.full_like(frame, 0.94)
        return auto()

    def vis(self, T, opt):
        """how much of the real face shows through (H,W,1)"""
        return (T.face * (1.0 - opt.hide))[..., None]

    def apply(self, frame, T, t, opt):
        return frame


class Original(Filter):
    title = "Original (no filter)"


# ---------------------------------------------------------------- 1. Cosmic
class Cosmic(Filter):
    title = "Cosmic Galaxy + Code"
    hide = 1.0

    def setup(self):
        W, H, s = self.W, self.H, self.s
        rng = np.random.default_rng(5)
        n1, n2 = Noise(W, H, 21).tex, Noise(W, H, 22).tex
        neb = np.clip((n1 - 0.38) * 2.2, 0, 1) ** 1.4
        k = smooth(0.3, 0.7, n2)[..., None]
        col = arr(0.8, 0.32, 0.05) * (1 - k) + arr(0.08, 0.40, 1.0) * k
        col = col + arr(0.6, 0.1, 0.5) * (smooth(0.55, 0.85, n1)[..., None] * 0.6)
        self.nebula = (col * neb[..., None] * 1.25).astype(F32)
        r = rng.random((H, W)).astype(F32)
        st = (r > 0.9975) * rng.uniform(0.4, 1.0, (H, W)).astype(F32)
        st = np.maximum(st, cv2.dilate((r > 0.9996).astype(F32), np.ones((3, 3), np.uint8)))
        self.sy, self.sx = np.nonzero(st > 0)
        self.sv = st[self.sy, self.sx]
        self.sph = rng.uniform(0, 6.28, len(self.sx)).astype(F32)
        code = np.zeros((H, W, 3), np.uint8)
        chars = list("(){}[];=+-*/<>_.,:abcdefghijklmnopqrstuvwxyz0123456789")
        pal = [(1.0, 0.9, 0.2), (0.2, 0.6, 1.0), (1.0, 0.3, 0.8), (1, 1, 1), (1.0, 0.55, 0.2)]
        step = max(10, int(14 * s))
        for y in range(step, H, step):
            x = int(rng.integers(0, W // 3))
            while x < W:
                n = int(rng.integers(5, 22))
                txt = "".join(rng.choice(chars, n))
                cv2.putText(code, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, max(0.25, 0.34 * s),
                            tuple(int(v * 255) for v in pal[int(rng.integers(0, len(pal)))]), 1, cv2.LINE_AA)
                x += n * max(4, int(7 * s)) + int(rng.integers(10, 80))
        self.code = code.astype(F32) / 255.0
        self.pt = Particles(140, 4)

    def apply(self, frame, T, t, opt):
        k, H, W, s = opt.intensity, self.H, self.W, self.s
        P = T.person
        lay = np.zeros((H, W), F32)
        lay[self.sy, self.sx] = self.sv * (0.55 + 0.45 * np.sin(self.sph + t * 3.0))
        neb = np.roll(self.nebula, (int(t * 6) % H, int(t * 10) % W), axis=(0, 1))
        gal = neb * (0.85 + 0.4 * k) + blur(lay, 0.9)[..., None] * 3.0 * arr(1.0, 0.93, 0.85)
        code = np.roll(self.code, int(t * 25) % H, axis=0)
        fill = gal + code * (0.55 + 0.6 * T.face[..., None]) * 0.9
        fill = fill + (frame * 0.8 - fill) * self.vis(T, opt) * 0.85
        rim = rim_of(P, 4 * s)
        fill = fill + arr(1.0, 0.65, 0.25) * rim[..., None] * 0.9 * k
        bg = self.bgsel(frame, opt, lambda: arr(0.83, 0.90, 0.94) * (0.93 + 0.07 * self.nz.get(0, 0))[..., None])
        out = over(bg, fill, P)
        self.pt.emit(edge_points(rim * (0.4 + T.hair), 0.3, 3), int(2 * k), (-30 * s, -25 * s), 40 * s,
                     (1.0, 2.5), (2 * s, 5 * s))
        self.pt.step(self.dt(t), 20 * s, t)
        pl = np.zeros((H, W, 3), F32)
        self.pt.draw(pl, np.tile(arr(0.55, 0.35, 0.1), (256, 1)) * 0.9)
        out = out - pl * 0.4
        eyes = np.zeros((H, W, 3), F32)
        for (x, y, o) in eye_list(T):
            if o < 0.1:
                continue
            R = max(3.0, T.eye_w * 0.75 * (0.4 + 0.6 * o))
            c = (int(x), int(y))
            cv2.circle(eyes, c, int(R * 1.5), (0.5, 0.25, 0.08), -1, cv2.LINE_AA)
            cv2.circle(eyes, c, int(R), (1.0, 0.85, 0.55), -1, cv2.LINE_AA)
            cv2.circle(eyes, c, max(1, int(R * 0.55)), (1, 1, 1), -1, cv2.LINE_AA)
            for a in range(3):
                th = np.linspace(0, 4.2, 26) + a * 2.094 + t * 1.5
                rr = R * 2.1 * np.linspace(0.2, 1.0, 26)
                p = np.stack([x + rr * np.cos(th), y + rr * np.sin(th)], 1).astype(np.int32)
                cv2.polylines(eyes, [p.reshape(-1, 1, 2)], False, (1.0, 0.6, 0.25), 1, cv2.LINE_AA)
        return out + bloom(eyes, 0.9 * k)


# ---------------------------------------------------------------- 2. Prism
class Prism(Filter):
    title = "Prism Silhouette"
    hide = 1.0

    def setup(self):
        g = ((self.Y / self.H) ** 1.6)[..., None]
        self.bg0 = ((arr(0.30, 0.12, 0.05) * (1 - g) + arr(0.20, 0.45, 0.80) * g) * 0.8
                    * (0.35 + 0.65 * self.vig)[..., None]).astype(F32)

    def apply(self, frame, T, t, opt):
        k, s = opt.intensity, self.s
        P = T.person
        bg = self.bgsel(frame, opt, lambda: self.bg0)
        body = arr(0.02, 0.015, 0.015) + 0.10 * frame
        col = body + (frame * 0.8 - body) * self.vis(T, opt)
        out = over(bg, col, P)
        n = self.nz.get(t * 20, t * 12)
        hue = self.X / self.W * 0.7 + self.Y / self.H * 0.5 + t * 0.12 + n * 0.6
        irid = hsv2bgr(hue, 0.9, 1.0)
        rim = rim_of(P, 4.5 * s) * (1.0 + 1.4 * T.hair)
        rf = rim_of(T.face, 3.5 * s) * P * opt.hide * 0.8
        e = irid * ((rim + rf) * (0.8 + 0.5 * n))[..., None]
        sh = max(2, int(3 * s))
        e[..., 0] = np.roll(e[..., 0], sh, axis=1)
        e[..., 2] = np.roll(e[..., 2], -sh, axis=1)
        out = out + bloom(e, 0.9 * k) + irid * outer_of(P, 10 * s)[..., None] * 0.22 * k
        return out + self.grain(0.03)


# ---------------------------------------------------------------- 3/4. Smoke
class Smoke(Filter):
    title = "Shadow Smoke (white eyes)"
    hide = 1.0
    eye = (1.0, 1.0, 1.0)
    core = (1.0, 1.0, 1.0)
    gold = False

    def setup(self):
        self.pt = Particles(300, 2)
        self.sp = Particles(120, 5)
        self.cm = make_cmap([(0, (0.15, 0.62, 1.0)), (1, (0.55, 0.92, 1.0))])

    def apply(self, frame, T, t, opt):
        k, H, W, s = opt.intensity, self.H, self.W, self.s
        dt = self.dt(t)
        P = T.person

        def paper():
            return arr(0.94, 0.95, 0.96) * (0.92 + 0.08 * self.nz.get(t * 4, t * 2))[..., None] \
                * (0.75 + 0.25 * self.vig)[..., None]

        bg = self.bgsel(frame, opt, paper)
        src = np.clip(T.hair + T.face * 0.6 + P * 0.22, 0, 1)
        wl = wisps(src, self.X, self.Y, self.nz, self.nz2, t, 3, 22 * s, 1.0, 0.95 * k, s)
        rim = rim_of(P, 6 * s) * (0.35 + 1.2 * T.hair)
        self.pt.emit(edge_points(rim, 0.3, 3), int(7 * k), (0, -75 * s), 38 * s, (0.9, 2.2), (2 * s, 6 * s))
        self.pt.step(dt, 34 * s, t)
        lay = np.zeros((H, W), F32)
        self.pt.draw(lay)
        lay = blur(lay, 3 * s)
        ink = np.clip(np.maximum(P, wl) + lay * 0.85, 0, 1)
        base = (0.03 + 0.11 * gray(frame) * P)[..., None] * arr(1.0, 1.0, 1.05)
        col = base + (frame * 0.7 - base) * self.vis(T, opt)
        out = over(bg, col, ink)
        e = np.zeros((H, W, 3), F32)
        draw_slit_eyes(e, T, self.eye, self.core, 1.0, 0.0)
        if self.gold:
            ep = np.array([[x, y] for (x, y, o) in eye_list(T) if o > 0.3], F32)
            self.sp.emit(ep if len(ep) else None, int(3 * k), (0, -45 * s), 55 * s, (0.5, 1.4), (1, 2.6))
            self.sp.step(dt, 40 * s, t)
            self.sp.draw(e, self.cm)
        return out + bloom(e, 1.0 * k)


class SmokeGold(Smoke):
    title = "Shadow Smoke (golden eyes)"
    eye = (0.25, 0.78, 1.0)
    core = (0.8, 0.97, 1.0)
    gold = True


# ---------------------------------------------------------------- 5. Sparkle
class Sparkle(Filter):
    title = "Diamond Sparkle"
    hide = 1.0

    def setup(self):
        rng = np.random.default_rng(9)
        self.rnd = rng.random((self.H, self.W)).astype(F32)
        g = (self.Y / self.H)[..., None]
        bg = (arr(0.16, 0.04, 0.03) * (1 - g) + arr(0.10, 0.02, 0.02) * g) * (0.5 + 0.5 * self.vig)[..., None]
        st = (rng.random((self.H, self.W)) > 0.9985).astype(F32) * rng.uniform(0.3, 1, (self.H, self.W)).astype(F32)
        self.bg0 = (bg + blur(st, 0.8)[..., None] * 2.0).astype(F32)

    def apply(self, frame, T, t, opt):
        k, H, W, s = opt.intensity, self.H, self.W, self.s
        P = T.person
        bg = self.bgsel(frame, opt, lambda: self.bg0)
        col = arr(0.01, 0.01, 0.02) + 0.05 * frame
        col = col + (frame * 0.7 - col) * self.vis(T, opt)
        out = over(bg, col, P)
        rim = np.clip(rim_of(P, 4 * s) * (1.0 + 0.8 * T.hair) + rim_of(T.face, 3 * s) * P * opt.hide * 0.6, 0, 1)
        tw = (self.rnd * 7.0 + t * 1.3) % 1.0
        spark = np.clip(1.0 - tw / 0.18, 0, 1) * rim
        e = (blur(rim, 2.5 * s) * 0.45 + blur(spark, 0.8) * 2.2 * k)[..., None] * arr(1.0, 0.88, 0.85)
        e = e.astype(F32)
        ys, xs = np.nonzero(spark[::2, ::2] > 0.9)
        if len(xs):
            sel = self.rng.choice(len(xs), min(int(10 * k) + 1, len(xs)), replace=False)
            for i in sel:
                x, y = int(xs[i] * 2), int(ys[i] * 2)
                L = int(self.rng.integers(14, 46) * s)
                dx, dy = int(L * 0.87), int(L * 0.5)
                for off, c in ((-2, (1.0, 0.2, 0.2)), (0, (1.0, 1.0, 1.0)), (2, (0.2, 0.3, 1.0))):
                    cv2.line(e, (x - dx, y + dy + off), (x + dx, y - dy + off), c, 1, cv2.LINE_AA)
                cv2.line(e, (x - L // 3, y), (x + L // 3, y), (1, 1, 1), 1, cv2.LINE_AA)
                cv2.line(e, (x, y - L // 3), (x, y + L // 3), (1, 1, 1), 1, cv2.LINE_AA)
        g = np.zeros((H, W, 3), F32)
        draw_slit_eyes(g, T, (1.0, 0.95, 0.9), (1, 1, 1), 0.45, 0.0)
        return out + bloom(e, 0.8 * k) + bloom(g, 0.8 * k)


# ---------------------------------------------------------------- 6. Rainbow liquid
class Rainbow(Filter):
    title = "Rainbow Liquid + Blind Eyes"
    hide = 0.0

    def setup(self):
        self.tile = crack_tile(256, 3, 46)
        self.hw, self.hh = self.W // 2, self.H // 2
        self.hX, self.hY = grid(self.hw, self.hh)
        self.hn1, self.hn2 = Noise(self.hw, self.hh, 7), Noise(self.hw, self.hh, 11)

    def apply(self, frame, T, t, opt):
        k, H, W, s = opt.intensity, self.H, self.W, self.s
        hw, hh = self.hw, self.hh
        P = T.person
        g = np.clip((gray(frame) - 0.12) * 1.25, 0, 1) * 0.85
        gc = g[..., None] * arr(0.95, 0.95, 1.0) + rim_of(P, 4 * s)[..., None] * 0.3
        gc = gc + (gc * 0.35 - gc) * (T.face * opt.hide)[..., None]
        n = self.hn1.get(t * 12, -t * 15)
        n2 = self.hn2.get(-t * 10, t * 8)
        hue = n * 2.4 + n2 * 0.8 + t * 0.12 + self.hX / hw * 0.25
        liq = cv2.resize(hsv2bgr(hue, 1.0, 1.0), (W, H), interpolation=cv2.INTER_LINEAR)
        liq = liq * (0.45 + 0.9 * g)[..., None]
        shirt = (P * T.below).astype(F32)
        out = over(np.zeros_like(frame), gc + (liq - gc) * shirt[..., None], P)
        if T.has_face:
            face_m = P * (1.0 - T.hair) * (1.0 - T.below)
            cr = anchor_tile(self.tile, T, W, H, 1.6, 0.15) * face_m * (0.65 + 0.35 * self.nz.get(t * 15, 0))
            out = out + cr[..., None] * 0.9
            X, Y, sc = self.hX, self.hY, 0.5
            cx = (T.eyes[0][0] + T.eyes[1][0]) / 2 * sc
            cy = (T.eyes[0][1] + T.eyes[1][1]) / 2 * sc
            ux, uy = math.cos(T.roll), math.sin(T.roll)
            dx, dy = X - cx, Y - cy
            sp = dx * ux + dy * uy
            dp = -dx * uy + dy * ux
            asp = np.abs(sp)
            wave = np.sin(sp * 0.036 + t * 3.0) * 6 * s * smooth(0, 150 * s, asp)
            cw = max(1.5, T.eye_w * 0.45 * sc)
            wd = cw * (1.3 - 0.7 * np.clip(asp / (0.5 * hw), 0, 1))
            band = np.exp(-(((dp - wave) / wd) ** 2)) * np.exp(-np.maximum(0, asp - T.face_w * 0.4 * sc) / (0.35 * hw))
            core = np.exp(-((dp / (cw * 1.1)) ** 2)) * np.exp(-((sp / (T.face_w * 0.45 * sc)) ** 2))
            op = 0.3 + 0.7 * float(np.mean(T.eye_open))
            e = hsv2bgr(n * 3.0 + t * 0.3 - sp / hw, 1.0, 1.0) * (band * 1.4 * k * op)[..., None] \
                + (core * 1.2 * op)[..., None]
            e = bloom(e.astype(F32), 0.7)
            out = out + cv2.resize(e, (W, H), interpolation=cv2.INTER_LINEAR)
        return out


# ---------------------------------------------------------------- 7. Red demon
def horn_mask(T, W, H):
    m = np.zeros((H, W), F32)
    if not T.has_face:
        return m
    u = np.array([math.cos(T.roll), math.sin(T.roll)], F32)
    n = np.array([math.sin(T.roll), -math.cos(T.roll)], F32)
    top = np.array(T.top, F32)
    ts = np.linspace(0, 1, 14).astype(F32)
    for side in (-1, 1):
        base = top + u * side * 0.27 * T.face_w - n * 0.02 * T.face_h
        L, Wd = T.face_h * 0.62, T.face_w * 0.19
        cl = base[None] + n[None] * (L * ts)[:, None] + u[None] * (side * 0.50 * L * ts ** 1.8)[:, None]
        tg = np.gradient(cl, axis=0)
        tg = tg / (np.linalg.norm(tg, axis=1, keepdims=True) + 1e-6)
        perp = np.stack([-tg[:, 1], tg[:, 0]], 1)
        w = (Wd * (1 - ts) ** 0.9 + 1.0)[:, None]
        poly = np.concatenate([cl + perp * w, (cl - perp * w)[::-1]], 0).astype(np.int32)
        cv2.fillPoly(m, [poly], 1.0)
    return m


class Demon(Filter):
    title = "Red Demon"
    hide = 1.0

    def setup(self):
        rng = np.random.default_rng(13)
        sp = np.clip((blur(rng.random((self.H, self.W)).astype(F32), 0.8) - 0.3) * 2.2, 0, 1)
        self.red = (arr(0.05, 0.03, 0.92) * (0.30 + 0.70 * sp)[..., None]
                    * (0.35 + 0.65 * self.vig)[..., None]).astype(F32)
        self.pt = Particles(240, 6)
        self.cm = make_cmap([(0, (0.05, 0.1, 0.9)), (1, (0.2, 0.6, 1.0))])

    def apply(self, frame, T, t, opt):
        k, H, W, s = opt.intensity, self.H, self.W, self.s
        P = T.person
        red = np.roll(self.red, (int(self.rng.integers(0, 6)), int(self.rng.integers(0, 6))), axis=(0, 1))
        bg = self.bgsel(frame, opt, lambda: red)
        hm = horn_mask(T, W, H)
        PH = np.maximum(P, hm)
        col = arr(0.01, 0.0, 0.01) + 0.06 * frame
        col = col + (frame * 0.6 - col) * self.vis(T, opt)
        out = over(bg, col, PH)
        n = self.nz.get(t * 40, -t * 60)
        rim = rim_of(PH, 5 * s) * smooth(0.35, 0.6, n)
        out = out + arr(0.1, 0.25, 1.0) * rim[..., None] * 1.3 * k
        out = out + arr(0.05, 0.12, 0.7) * (outer_of(PH, 8 * s) * smooth(0.3, 0.7, n))[..., None] * 0.8 * k
        wl = wisps(np.clip(T.hair + hm + T.face * 0.5 + P * 0.15, 0, 1), self.X, self.Y, self.nz, self.nz2, t, 2, 18 * s, 1.2, 0.8 * k, s)
        out = over(out, arr(0.0, 0.0, 0.02) + 0 * out, np.clip(wl - PH, 0, 1) * 0.8)
        self.pt.emit(edge_points(rim_of(PH, 6 * s), 0.3, 3), int(6 * k), (0, -90 * s), 45 * s, (0.6, 1.6), (1, 3 * s))
        self.pt.step(self.dt(t), 25 * s, t)
        pl = np.zeros((H, W, 3), F32)
        self.pt.draw(pl, self.cm)
        e = np.zeros((H, W, 3), F32)
        draw_slit_eyes(e, T, (0.35, 0.3, 1.0), (0.9, 0.9, 1.0), 0.9, 0.3)
        return out + pl + bloom(e, 1.0 * k) + self.grain(0.04)


# ---------------------------------------------------------------- 8. Glitch
class Glitch(Filter):
    title = "Cyber Glitch Hood"
    hide = 1.0

    def setup(self):
        nb = self.W // 6 + 1
        self.bh = np.zeros(nb, F32)
        self.bc = self.rng.integers(0, 4, nb)
        self.pal = [(0.2, 0.2, 1.0), (0.3, 1.0, 0.3), (1.0, 0.9, 0.2), (1.0, 0.4, 0.2)]
        nr = self.H // 6 + 1
        self.rh = np.zeros(nr, F32)
        self.rc = self.rng.integers(0, 4, nr)

    def apply(self, frame, T, t, opt):
        k, H, W, s = opt.intensity, self.H, self.W, self.s
        P = T.person
        bg = self.bgsel(frame, opt, lambda: np.zeros_like(frame) + 0.015)
        col = arr(0.015, 0.015, 0.02) + 0.09 * frame
        col = col + (frame * 0.6 - col) * self.vis(T, opt)
        out = over(bg, col, P)
        lay = np.zeros((H, W, 3), F32)
        Pb = P > 0.5
        if Pb.any():
            self.bh = np.clip(self.bh + self.rng.normal(0, 7, len(self.bh)), 0, 110 * s * k).astype(F32)
            self.rh = np.clip(self.rh + self.rng.normal(0, 5, len(self.rh)), 0, 60 * s * k).astype(F32)
            top, has = Pb.argmax(axis=0), Pb.any(axis=0)
            for i, x in enumerate(range(0, W, 6)):
                if has[x] and self.bh[i] > 2:
                    y0 = int(top[x])
                    cv2.rectangle(lay, (x, int(y0 - self.bh[i])), (x + 3, y0 + 6), self.pal[self.bc[i]], -1)
                    cv2.line(lay, (x + 1, int(y0 - self.bh[i] * 1.25)), (x + 1, y0 + 6), self.pal[self.bc[i]], 1)
            left, right = Pb.argmax(axis=1), W - 1 - Pb[:, ::-1].argmax(axis=1)
            rows = Pb.any(axis=1)
            for i, y in enumerate(range(0, H, 6)):
                if rows[y] and self.rh[i] > 2:
                    cv2.rectangle(lay, (int(left[y] - self.rh[i]), y), (int(left[y]) + 4, y + 3), self.pal[self.rc[i]], -1)
                    cv2.rectangle(lay, (int(right[y]) - 4, y), (int(right[y] + self.rh[i]), y + 3), self.pal[self.rc[i]], -1)
        if T.has_face:
            n = 170
            a = np.linspace(0, 6.283, n) + t * 0.3
            r = T.face_h * 0.98 + self.rng.normal(0, T.face_h * 0.035, n)
            cx = T.face_c[0] + math.sin(T.roll) * T.face_h * 0.1
            cy = T.face_c[1] - math.cos(T.roll) * T.face_h * 0.1
            for ai, ri in zip(a, r):
                cv2.circle(lay, (int(cx + ri * math.cos(ai)), int(cy + ri * math.sin(ai))), 1, (0.9, 0.9, 0.9), -1)
        out = out + lay * 0.85 + bloom(lay, 0.35)
        out = np.clip(out, 0, 1)
        burst = self.rng.random() < 0.22
        for _ in range(int(self.rng.integers(1, 5)) if burst else 0):
            y0, h = int(self.rng.integers(0, H - 12)), int(self.rng.integers(4, max(6, int(36 * s))))
            out[y0:y0 + h] = np.roll(out[y0:y0 + h], int(self.rng.integers(-40, 40)), axis=1)
        sh = int(2 * s + (6 * s if burst else 0))
        out[..., 0] = np.roll(out[..., 0], sh, axis=1)
        out[..., 2] = np.roll(out[..., 2], -sh, axis=1)
        out[::2] *= 0.88
        return out


# ---------------------------------------------------------------- 9/10. Neon & Mystic eyes
class Neon(Filter):
    title = "Neon Eyes (cyan)"
    hide = 1.0
    color = (1.0, 0.95, 0.15)

    def setup(self):
        sh = np.exp(-(((self.X - self.W * 0.78) / (self.W * 0.10)) ** 2)) * (1 - 0.5 * self.Y / self.H)
        self.shaft = sh.astype(F32)

    def eyes(self, out, T, t, k):
        e = np.zeros_like(out)
        draw_slit_eyes(e, T, self.color, (1, 1, 1), 1.0, 0.5)
        return out + bloom(e, 1.1 * k) + blur(e, 40 * self.s, 2.0 * self.s) * 0.6 * k

    def apply(self, frame, T, t, opt):
        k, s = opt.intensity, self.s
        P = T.person
        fog = self.nz.get(t * 14, t * 5)

        def auto():
            v = 0.10 + 0.10 * fog + self.shaft * 0.35 * (0.7 + 0.3 * fog)
            return v[..., None] * arr(0.95, 1.0, 1.02)

        bg = self.bgsel(frame, opt, auto)
        col = arr(0.012, 0.012, 0.016) + 0.05 * frame
        col = col + (frame * 0.55 - col) * self.vis(T, opt)
        out = over(bg, col, P)
        cx = T.face_c[0] if T.has_face else self.W / 2
        side = np.clip((self.X - cx) / (0.25 * self.W) + 0.35, 0, 1)
        out = out + (rim_of(P, 6 * s) * side)[..., None] * arr(0.7, 0.8, 0.9) * 0.6
        return self.eyes(out, T, t, k)


class Mystic(Neon):
    title = "Mystic Eyes (red + purple)"
    hide = 0.0

    def eyes(self, out, T, t, k):
        H, W = self.H, self.W
        ov, oa, lay = np.zeros((H, W, 3), F32), np.zeros((H, W), F32), np.zeros((H, W, 3), F32)
        cols = [(0.95, 0.35, 0.75), (0.12, 0.2, 0.95)]
        for j, (x, y, o) in enumerate(eye_list(T)):
            if o < 0.15:
                continue
            R = max(3, int(T.eye_w * 0.55))
            c, col = (int(x), int(y)), cols[j % 2]
            cv2.circle(oa, c, R, min(1.0, o * 1.5), -1, cv2.LINE_AA)
            cv2.circle(ov, c, R, col, -1, cv2.LINE_AA)
            for rr in (0.78, 0.55, 0.32):
                cv2.circle(ov, c, max(1, int(R * rr)), tuple(v * 0.35 for v in col), 1, cv2.LINE_AA)
            nsp = 6 if j == 0 else 3
            for a in range(nsp):
                ang = t * (1.2 if j == 0 else -1.6) + a * 6.283 / nsp
                cv2.line(ov, c, (int(x + R * 0.8 * math.cos(ang)), int(y + R * 0.8 * math.sin(ang))),
                         (0.03, 0.0, 0.03), 1, cv2.LINE_AA)
            cv2.circle(ov, c, max(1, int(R * 0.16)), (0.02, 0.0, 0.02), -1, cv2.LINE_AA)
            cv2.circle(lay, c, R, tuple(v * 0.9 for v in col), 2, cv2.LINE_AA)
        out = over(out, ov, blur(oa, 0.8))
        return out + bloom(lay, 1.2 * k)


# ---------------------------------------------------------------- 11. Golden lava
class Lava(Filter):
    title = "Golden Lava Cracks"
    hide = 0.0

    def setup(self):
        self.lut = make_cmap([(0, (0.01, 0.02, 0.05)), (0.35, (0.02, 0.12, 0.45)),
                              (0.7, (0.05, 0.5, 1.0)), (1.0, (0.55, 0.95, 1.0))])
        self.tile = crack_tile(256, 4, 60)
        self.pt = Particles(220, 3)

    def apply(self, frame, T, t, opt):
        k, H, W, s = opt.intensity, self.H, self.W, self.s
        P = T.person
        g = np.clip((gray(frame) - 0.08) * 1.25, 0, 1) * 0.85
        look = self.lut[(g * 255).astype(np.uint8)]
        dark = look * 0.18
        col = look + (dark - look) * (T.face * opt.hide)[..., None]
        def lava_bg():
            sm = cv2.resize(frame, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
            lo = self.lut[(np.clip(gray(sm), 0, 1) * 0.55 * 255).astype(np.uint8)]
            return cv2.resize(lo, (W, H), interpolation=cv2.INTER_CUBIC) * 0.55 * (0.4 + 0.6 * self.vig)[..., None]

        bg = self.bgsel(frame, opt, lava_bg)
        out = over(bg, col, P)
        out = out + rim_of(P, 5 * s)[..., None] * arr(0.1, 0.55, 1.0) * 1.1 * k
        if T.has_face:
            m = P * (1.0 - T.hair) * (1.0 - T.below)
            cr = anchor_tile(self.tile, T, W, H, 1.5, 0.12) * m * (0.6 + 0.4 * self.nz.get(t * 20, t * 10))
            out = out + bloom((cr[..., None] * arr(0.1, 0.5, 1.0) * 1.5 * k).astype(F32), 0.7, (4, 14, 40), (1.0, 0.8, 0.6))
        self.pt.emit(edge_points(P * (0.4 + T.hair), 0.5, 4), int(4 * k), (0, -80 * s), 40 * s,
                     (1.0, 2.6), (1, 3 * s))
        self.pt.step(self.dt(t), 25 * s, t)
        pl = np.zeros((H, W, 3), F32)
        self.pt.draw(pl, self.lut)
        e = np.zeros((H, W, 3), F32)
        draw_slit_eyes(e, T, (0.5, 0.9, 1.0), (1, 1, 1), 0.8, 0.0)
        return out + pl + bloom(e, 1.2 * k) + self.grain(0.04)


# ---------------------------------------------------------------- 12. Halftone
class Halftone(Filter):
    title = "Halftone Dots (mono)"
    hide = 0.0

    def setup(self):
        c = self.cell = max(5, int(8 * self.s))
        yy, xx = np.mgrid[0:c, 0:c].astype(F32)
        d = np.hypot(xx - (c - 1) / 2, yy - (c - 1) / 2) / (c / 2)
        self.rows, self.cols = -(-self.H // c), -(-self.W // c)
        self.dist = np.tile(d, (self.rows, self.cols))[:self.H, :self.W].astype(F32)

    def apply(self, frame, T, t, opt):
        c, H, W = self.cell, self.H, self.W
        lum = np.clip((gray(frame) - 0.10) * 1.5, 0, 1) * T.person
        lum = lum * (1.0 - 0.85 * opt.hide * T.face)
        sm = cv2.resize(lum, (self.cols, self.rows), interpolation=cv2.INTER_AREA)
        up = cv2.resize(sm, (self.cols * c, self.rows * c), interpolation=cv2.INTER_NEAREST)[:H, :W]
        dots = np.clip((np.sqrt(up) * 0.95 - self.dist) * (c * 0.6), 0, 1)
        out = (dots + blur(dots, 2.0) * 0.35 * opt.intensity)[..., None] * arr(1.0, 1.0, 1.0)
        if opt.bg == "keep":
            out = out + blur(frame, 2.0) * 0.3
        elif opt.bg == "white":
            out = 0.94 - out * 0.9
        return out


# ---------------------------------------------------------------- 13. Many eyes
class ManyEyes(Filter):
    title = "Many Eyes (sketch)"
    hide = 0.0
    OFFS = [(0.0, -0.95, 0.9), (-0.2, 0.95, 0.9), (0.45, 1.8, 0.7), (-0.35, -1.75, 0.65)]

    def setup(self):
        d = max(24, int(64 * self.s))
        a, b = (self.X % d) - d / 2, (self.Y % d) - d / 2
        pat = np.where((np.abs(a) + np.abs(b)) < d / 2, 0.80, 0.90).astype(F32)
        self.bgp = (blur(pat, 0.8) * (0.7 + 0.3 * self.vig))[..., None] * np.ones(3, F32)

    def apply(self, frame, T, t, opt):
        s = self.s
        g = np.clip((gray(frame) - 0.5) * 1.25 + 0.5, 0, 1)
        look = np.clip(g * 0.95 + (g - blur(g, 5 * s)) * 1.8, 0, 1)
        look = look * (1.0 - 0.7 * opt.hide * T.face * 0.0)
        look3 = np.dstack([look, look, look]).astype(F32)
        bg = self.bgsel(frame, opt, lambda: self.bgp)
        out = over(bg, look3, T.person)
        if T.has_face:
            src = out.copy()
            u = np.array([math.cos(T.roll), math.sin(T.roll)])
            n = np.array([-math.sin(T.roll), math.cos(T.roll)])
            for j, (ex, ey) in enumerate(T.eyes):
                sgn = -1 if j == 0 else 1
                for (ox, oy, sc) in self.OFFS:
                    tx = ex + (u * ox * sgn + n * oy) [0] * T.eye_w
                    ty = ey + (u * ox * sgn + n * oy) [1] * T.eye_w
                    paste_patch(out, src, ex, ey, tx, ty, T.eye_w * 0.95, T.eye_w * 0.55, sc * opt.intensity ** 0.3)
        return out + self.grain(0.02)


ALL = [Original, Cosmic, Prism, Smoke, SmokeGold, Sparkle, Rainbow, Demon, Glitch,
       Neon, Mystic, Lava, Halftone, ManyEyes]
