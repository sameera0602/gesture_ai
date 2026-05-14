"""
hand_tracker.py
---------------
Hand detection using MediaPipe 0.10.x Tasks API (HandLandmarker).
Falls back to legacy solutions API for older versions.
"""

import cv2
import numpy as np
import urllib.request
import os

# ── Try new Tasks API (mediapipe 0.10+) ──────────────────────────────────────
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
    USE_TASKS_API = True
except Exception:
    USE_TASKS_API = False

# ── Try legacy solutions API (mediapipe < 0.10) ───────────────────────────────
if not USE_TASKS_API:
    try:
        import mediapipe as mp
        _hands_sol   = mp.solutions.hands
        _drawing_sol = mp.solutions.drawing_utils
        _styles_sol  = mp.solutions.drawing_styles
        USE_LEGACY_API = True
    except Exception:
        raise RuntimeError("Could not load MediaPipe.")
else:
    USE_LEGACY_API = False

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


def _download_model():
    if not os.path.exists(_MODEL_PATH):
        print("[HandTracker] Downloading hand landmarker model (~9 MB)...")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("[HandTracker] Model downloaded.")


class HandTracker:
    TIP_IDS = [4, 8, 12, 16, 20]
    PIP_IDS = [3, 6, 10, 14, 18]
    MCP_IDS = [2, 5,  9, 13, 17]

    def __init__(self, max_hands=1, detection_confidence=0.7, tracking_confidence=0.7):
        self.landmarks = []
        self._use_tasks = USE_TASKS_API

        if USE_TASKS_API:
            _download_model()
            base_opts = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
            opts = HandLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_confidence,
                min_hand_presence_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
            )
            self._detector = HandLandmarker.create_from_options(opts)
            self._mp = mp
            self._frame_ts = 0
            print("[HandTracker] Using MediaPipe Tasks API (0.10+)")
        else:
            self._hands = _hands_sol.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
            )
            self._drawing  = _drawing_sol
            self._styles   = _styles_sol
            self._mp_hands = _hands_sol
            self._results  = None
            print("[HandTracker] Using MediaPipe Legacy API")

    def find_hands(self, frame, draw=True):
        if self._use_tasks:
            return self._find_tasks(frame, draw)
        return self._find_legacy(frame, draw)

    def hand_detected(self):
        return bool(self.landmarks)

    def get_landmark(self, index):
        if self.landmarks and 0 <= index < len(self.landmarks):
            return self.landmarks[index]
        return None

    def index_tip(self):   return self.get_landmark(8)
    def middle_tip(self):  return self.get_landmark(12)
    def thumb_tip(self):   return self.get_landmark(4)

    def fingers_up(self):
        if not self.landmarks:
            return [0, 0, 0, 0, 0]
        fingers = []
        tip = self.landmarks[self.TIP_IDS[0]]
        mcp = self.landmarks[self.MCP_IDS[0]]
        fingers.append(1 if tip[0] < mcp[0] else 0)
        for i in range(1, 5):
            tip = self.landmarks[self.TIP_IDS[i]]
            pip = self.landmarks[self.PIP_IDS[i]]
            fingers.append(1 if tip[1] < pip[1] else 0)
        return fingers

    def distance_between(self, lm_a, lm_b):
        if not self.landmarks:
            return float("inf")
        ax, ay = self.landmarks[lm_a]
        bx, by = self.landmarks[lm_b]
        return float(np.hypot(ax - bx, ay - by))

    def midpoint(self, lm_a, lm_b):
        if not self.landmarks:
            return None
        ax, ay = self.landmarks[lm_a]
        bx, by = self.landmarks[lm_b]
        return (int((ax + bx) / 2), int((ay + by) / 2))

    def _find_tasks(self, frame, draw):
        h, w = frame.shape[:2]
        self.landmarks = []
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._frame_ts += 33
        result = self._detector.detect_for_video(mp_image, self._frame_ts)
        if result.hand_landmarks:
            lms = result.hand_landmarks[0]
            for lm in lms:
                self.landmarks.append((int(lm.x * w), int(lm.y * h)))
            if draw:
                CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                        (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
                        (15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
                pts = self.landmarks
                for a, b in CONN:
                    cv2.line(frame, pts[a], pts[b], (0,200,160), 2, cv2.LINE_AA)
                for i, (x, y) in enumerate(pts):
                    r = 5 if i in self.TIP_IDS else 3
                    cv2.circle(frame, (x,y), r, (0,220,180), -1, cv2.LINE_AA)
        return frame

    def _find_legacy(self, frame, draw):
        h, w = frame.shape[:2]
        self.landmarks = []
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        self._results = self._hands.process(rgb)
        rgb.flags.writeable = True
        if self._results.multi_hand_landmarks:
            hand_lms = self._results.multi_hand_landmarks[0]
            for lm in hand_lms.landmark:
                self.landmarks.append((int(lm.x * w), int(lm.y * h)))
            if draw:
                self._drawing.draw_landmarks(
                    frame, hand_lms, self._mp_hands.HAND_CONNECTIONS,
                    self._styles.get_default_hand_landmarks_style(),
                    self._styles.get_default_hand_connections_style(),
                )
        return frame