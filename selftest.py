import sys, time, math
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from track import build_track, OVAL
import filters as F

W, H = 854, 480

def scene(shift=0.0, roll=0.0):
    cx, cy = int(427 + shift), 190
    # background room
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = np.dstack([0.45 + 0.1 * xx / W, 0.42 + 0.1 * yy / H, 0.40 + 0.0 * xx]).astype(np.float32)
    rng = np.random.default_rng(1)
    bg += rng.normal(0, 0.02, bg.shape).astype(np.float32)
    mask8 = np.zeros((H, W), np.uint8)
    img = (bg * 255).astype(np.uint8).copy()
    # shoulders / shirt
    sh = np.array([[cx - 260, H], [cx - 230, 340], [cx - 120, 300], [cx + 120, 300], [cx + 230, 340], [cx + 260, H]], np.int32)
    cv2.fillPoly(img, [sh], (150, 110, 80)); cv2.fillPoly(mask8, [sh], 255)
    cv2.rectangle(img, (cx - 35, 270), (cx + 35, 320), (140, 170, 215), -1); cv2.rectangle(mask8, (cx - 35, 270), (cx + 35, 320), 255, -1)
    # hair + head
    cv2.ellipse(img, (cx, cy - 15), (88, 112), 0, 0, 360, (30, 40, 55), -1); cv2.ellipse(mask8, (cx, cy - 15), (88, 112), 0, 0, 360, 255, -1)
    cv2.ellipse(img, (cx, cy + 10), (75, 105), 0, 0, 360, (140, 170, 215), -1); cv2.ellipse(mask8, (cx, cy + 10), (75, 105), 0, 0, 360, 255, -1)
    for ex in (-30, 30):
        cv2.ellipse(img, (cx + ex, cy), (18, 7), 0, 0, 360, (240, 240, 240), -1)
        cv2.circle(img, (cx + ex, cy), 6, (60, 40, 30), -1)
    cv2.ellipse(img, (cx, cy + 70), (20, 6), 0, 0, 360, (90, 90, 170), -1)
    mask = cv2.GaussianBlur(mask8.astype(np.float32) / 255, (0, 0), 1.5)
    # fake landmarks
    pts = np.zeros((478, 2), np.float32)
    a, b = 75, 105
    for i, idx in enumerate(OVAL):
        ang = math.radians(-90 + i * 10)
        pts[idx] = [cx + a * math.cos(ang), cy + 10 + b * math.sin(ang)]
    pts[468] = [cx - 30, cy]; pts[473] = [cx + 30, cy]
    pts[33] = [cx - 48, cy]; pts[133] = [cx - 12, cy]; pts[362] = [cx + 12, cy]; pts[263] = [cx + 48, cy]
    pts[159] = [cx - 30, cy - 6]; pts[145] = [cx - 30, cy + 6]; pts[386] = [cx + 30, cy - 6]; pts[374] = [cx + 30, cy + 6]
    return img.astype(np.float32) / 255, mask, pts


frame, mask, pts = scene()
opt = F.Opt()
tiles = []
for cls in F.ALL:
    f = cls(W, H); opt.hide = cls.hide
    for i in range(6):
        fr, m, p = scene(shift=math.sin(i * 0.5) * 10)
        out = f.apply(fr, build_track(W, H, m, p), i * 0.1, opt)
    o8 = cv2.resize((np.clip(out, 0, 1) * 255).astype(np.uint8), (427, 240))
    cv2.putText(o8, cls.title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(o8)
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite("selftest_sheet.jpg", np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
print("saved selftest_sheet.jpg")
