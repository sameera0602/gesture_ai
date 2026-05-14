"""
gesture_controller.py
---------------------
Classifies the current finger-up pattern into a named GestureState,
with temporal debouncing so transient frames don't trigger false events.
"""

from __future__ import annotations
from enum import Enum, auto
import time
from hand_tracker import HandTracker


class GestureState(Enum):
    NONE          = auto()   # No hand / undetermined
    DRAW          = auto()   # ☝️  Index only
    CURSOR        = auto()   # ✌️  Index + Middle (move / pause)
    CLEAR         = auto()   # ✊  Closed fist
    PINCH         = auto()   # 👌  Thumb + Index pinch (thickness)
    PALETTE       = auto()   # 🖐  Open palm (color picker)
    UNDO          = auto()   # Pinky only (bonus)


# Human-readable label shown on the HUD
GESTURE_LABELS: dict[GestureState, str] = {
    GestureState.NONE:    "",
    GestureState.DRAW:    "✏️  Draw Mode",
    GestureState.CURSOR:  "✌️  Cursor / Pause",
    GestureState.CLEAR:   "✊  Clear Canvas",
    GestureState.PINCH:   "👌  Pinch → Thickness",
    GestureState.PALETTE: "🖐  Color Palette",
    GestureState.UNDO:    "🔙  Undo",
}

# Emoji only (compact)
GESTURE_EMOJI: dict[GestureState, str] = {
    GestureState.NONE:    "—",
    GestureState.DRAW:    "☝️",
    GestureState.CURSOR:  "✌️",
    GestureState.CLEAR:   "✊",
    GestureState.PINCH:   "👌",
    GestureState.PALETTE: "🖐",
    GestureState.UNDO:    "🔙",
}


class GestureController:
    """
    Debounces raw finger-up readings into stable GestureState transitions.

    Args:
        tracker:         shared HandTracker instance
        debounce_secs:   seconds a gesture must hold before it is "confirmed"
        pinch_threshold: pixel distance below which thumb-index = pinch
    """

    def __init__(self,
                 tracker: HandTracker,
                 debounce_secs: float = 0.12,
                 pinch_threshold: float = 40.0):
        self.tracker         = tracker
        self.debounce_secs   = debounce_secs
        self.pinch_threshold = pinch_threshold

        self._current_gesture  = GestureState.NONE
        self._candidate        = GestureState.NONE
        self._candidate_start  = 0.0

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def update(self) -> GestureState:
        """
        Call once per frame after tracker.find_hands().
        Returns the (debounced) current GestureState.
        """
        raw = self._classify_raw()

        now = time.monotonic()
        if raw != self._candidate:
            # New candidate — restart timer
            self._candidate       = raw
            self._candidate_start = now
        elif now - self._candidate_start >= self.debounce_secs:
            # Candidate has held long enough → promote
            self._current_gesture = raw

        return self._current_gesture

    @property
    def state(self) -> GestureState:
        return self._current_gesture

    @property
    def label(self) -> str:
        return GESTURE_LABELS.get(self._current_gesture, "")

    @property
    def emoji(self) -> str:
        return GESTURE_EMOJI.get(self._current_gesture, "")

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _classify_raw(self) -> GestureState:
        """Instant (non-debounced) classification of the current frame."""
        if not self.tracker.hand_detected():
            return GestureState.NONE

        fingers = self.tracker.fingers_up()  # [thumb, idx, mid, ring, pinky]
        thumb, idx, mid, ring, pinky = fingers

        total_up = sum(fingers)

        # --- Pinch check (takes priority over finger count) ---
        pinch_dist = self.tracker.distance_between(4, 8)  # thumb tip ↔ index tip
        if pinch_dist < self.pinch_threshold and not (mid or ring or pinky):
            return GestureState.PINCH

        # --- Open palm ---
        if total_up == 5:
            return GestureState.PALETTE

        # --- Closed fist ---
        if total_up == 0:
            return GestureState.CLEAR

        # --- Undo: pinky only ---
        if pinky and not (idx or mid or ring or thumb):
            return GestureState.UNDO

        # --- Cursor: index + middle ---
        if idx and mid and not ring and not pinky:
            return GestureState.CURSOR

        # --- Draw: index only ---
        if idx and not mid and not ring and not pinky:
            return GestureState.DRAW

        return GestureState.NONE
