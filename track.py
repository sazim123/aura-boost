"""Turns raw landmarks + person mask into the 'Track' info the filters use."""
import math

import cv2
import numpy as np

from fx import grid, blur, smooth

F32 = np.float32
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


class Track:
    pass


def _d(a, b):
    return float(np.linalg.norm(a - b))


def build_track(W, H, person, pts):
    X, Y = grid(W, H)
    y1 = Y[:, 0]
    T = Track()
    T.W, T.H = W, H
    T.person = person.astype(F32)
    T.has_face = pts is not None
    T.face = np.zeros((H, W), F32)
    T.hair = np.zeros((H, W), F32)
    T.eyes, T.eye_open = [], []
    T.eye_w, T.roll = 0.0, 0.0
    T.face_c, T.face_w, T.face_h = (W / 2, H / 3), 0.0, 0.0
    T.top = T.chin = None

    if pts is None:
        rows = np.flatnonzero(person.max(axis=1) > 0.5)
        if len(rows):
            top, bot = float(rows[0]), float(rows[-1])
            T.hair = (person * smooth(top + 0.22 * (bot - top), top + 0.10 * (bot - top), y1)[:, None]).astype(F32)
            T.below = smooth(top + 0.30 * (bot - top), top + 0.45 * (bot - top), y1)[:, None]
        else:
            T.below = np.ones((H, 1), F32)
        return T

    oval = pts[OVAL]
    c = oval.mean(0)
    fw, fh = _d(pts[234], pts[454]), _d(pts[10], pts[152])
    poly = ((oval - c) * 1.04 + c).astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [poly], 255)
    face = blur(m.astype(F32) / 255.0, 2.0)

    ea, eb = (pts[468], _d(pts[159], pts[145]) / (_d(pts[33], pts[133]) + 1e-6)), \
             (pts[473], _d(pts[386], pts[374]) / (_d(pts[362], pts[263]) + 1e-6))
    eyes = sorted([ea, eb], key=lambda e: e[0][0])
    T.eyes = [e[0] for e in eyes]
    T.eye_open = [float(np.clip((e[1] - 0.10) / 0.14, 0, 1)) for e in eyes]
    T.eye_w = 0.5 * (_d(pts[33], pts[133]) + _d(pts[362], pts[263]))
    d = T.eyes[1] - T.eyes[0]
    T.roll = float(math.atan2(d[1], d[0]))
    T.face_c = (float(c[0]), float(c[1]))
    T.face_w, T.face_h = fw, fh
    T.top, T.chin = pts[10], pts[152]
    T.face = face.astype(F32)

    ycut = float(pts[[234, 454], 1].mean()) + 0.12 * fh
    k = max(3, int(fw * 0.12)) | 1
    dil = cv2.dilate(T.face, np.ones((k, k), np.uint8))
    T.hair = (person * (1.0 - dil) * smooth(ycut, ycut - 0.15 * fh, y1)[:, None]).astype(F32)
    T.below = smooth(float(T.chin[1]) + 0.15 * fh, float(T.chin[1]) + 0.65 * fh, y1)[:, None]
    return T
