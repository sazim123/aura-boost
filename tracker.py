"""MediaPipe wrapper: person mask + 478 face landmarks -> Track (see track.py)."""
import cv2
import numpy as np

from track import build_track


class Tracker:
    def __init__(self, W, H):
        import mediapipe as mp  # imported here so the GUI starts fast
        self.W, self.H = W, H
        self.seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.prev = None
        self.pts = None
        self.lost = 0

    def process(self, bgr):
        W, H = self.W, self.H
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        sm = self.seg.process(rgb).segmentation_mask
        if sm is None:
            sm = np.zeros((H, W), np.float32)
        m = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 1.2)
        m = np.clip((m - 0.40) / 0.25, 0, 1)
        if self.prev is not None:
            m = 0.7 * m + 0.3 * self.prev
        self.prev = m

        res = self.mesh.process(rgb)
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            arr = np.array([(p.x * W, p.y * H) for p in lm], np.float32)
            self.pts = arr if self.pts is None else self.pts * 0.45 + arr * 0.55
            self.lost = 0
        else:
            self.lost += 1
            if self.lost > 12:
                self.pts = None
        return build_track(W, H, m, self.pts)
