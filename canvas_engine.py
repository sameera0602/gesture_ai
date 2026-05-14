"""
canvas_engine.py
----------------
Manages the drawing canvas:
  - Smooth stroke rendering (Catmull-Rom spline interpolation)
  - Undo / Redo stack
  - Save as PNG / JPG
  - Brush colour & thickness management
"""

from __future__ import annotations
import cv2
import numpy as np
import time
from pathlib import Path


# ------------------------------------------------------------------
# Palette definition
# ------------------------------------------------------------------

COLORS: list[tuple[str, tuple[int, int, int]]] = [
    ("White",   (255, 255, 255)),
    ("Cyan",    (0,   255, 255)),
    ("Green",   (57,  255, 20 )),
    ("Yellow",  (255, 255, 0  )),
    ("Orange",  (255, 165, 0  )),
    ("Red",     (255, 60,  60 )),
    ("Magenta", (255, 0,   255)),
    ("Blue",    (100, 149, 237)),
    ("Pink",    (255, 182, 193)),
    ("Eraser",  (0,   0,   0  )),  # black = eraser on dark canvas
]

DEFAULT_COLOR_IDX  = 0   # White
DEFAULT_THICKNESS  = 5
MIN_THICKNESS      = 2
MAX_THICKNESS      = 40


class CanvasEngine:
    """
    All drawing state lives here.  The main loop feeds finger positions;
    this class handles strokes, history, and export.
    """

    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height

        # Primary canvas (black background = dark mode)
        self._canvas: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)

        # Undo / Redo stacks — each entry is a full canvas snapshot
        self._undo_stack: list[np.ndarray] = []
        self._redo_stack: list[np.ndarray] = []
        self._MAX_HISTORY = 30

        # Brush state
        self.color_index: int          = DEFAULT_COLOR_IDX
        self.thickness:   int          = DEFAULT_THICKNESS
        self._drawing:    bool         = False
        self._last_pt:    tuple | None = None
        self._stroke_pts: list[tuple[int, int]] = []   # buffer for current stroke

        # Debounce for clear / undo triggers (avoid repeated fires)
        self._last_clear_time = 0.0
        self._last_undo_time  = 0.0
        self._ACTION_COOLDOWN = 0.6   # seconds

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def canvas(self) -> np.ndarray:
        return self._canvas

    @property
    def color(self) -> tuple[int, int, int]:
        return COLORS[self.color_index][1]

    @property
    def color_name(self) -> str:
        return COLORS[self.color_index][0]

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def start_stroke(self) -> None:
        """Call when entering DRAW mode."""
        if not self._drawing:
            self._push_undo()
            self._drawing   = True
            self._last_pt   = None
            self._stroke_pts = []

    def end_stroke(self) -> None:
        """Call when leaving DRAW mode."""
        self._drawing   = False
        self._last_pt   = None
        self._stroke_pts = []

    def draw_point(self, x: int, y: int) -> None:
        """
        Feed index-fingertip position while in DRAW mode.
        Applies Catmull-Rom smoothing over a small point buffer.
        """
        if not self._drawing:
            return

        self._stroke_pts.append((x, y))

        if len(self._stroke_pts) < 2:
            return

        p0 = self._stroke_pts[-2]
        p1 = self._stroke_pts[-1]

        # Simple stroke: draw line between consecutive points
        # For smoothing: if we have 4 points, draw a Catmull-Rom segment
        if len(self._stroke_pts) >= 4:
            pts = self._stroke_pts[-4:]
            self._draw_catmull_rom(pts)
        else:
            cv2.line(self._canvas, p0, p1, self.color, self.thickness,
                     lineType=cv2.LINE_AA)

        self._last_pt = p1

    def _draw_catmull_rom(self, pts: list[tuple[int, int]],
                          steps: int = 10) -> None:
        """Draw a smooth Catmull-Rom spline through 4 control points."""
        p0, p1, p2, p3 = [np.array(p, dtype=float) for p in pts]
        prev = None
        for i in range(steps + 1):
            t  = i / steps
            t2 = t * t
            t3 = t2 * t
            # Catmull-Rom formula
            pt = 0.5 * (
                (2 * p1) +
                (-p0 + p2) * t +
                (2*p0 - 5*p1 + 4*p2 - p3) * t2 +
                (-p0 + 3*p1 - 3*p2 + p3) * t3
            )
            curr = (int(pt[0]), int(pt[1]))
            if prev is not None:
                cv2.line(self._canvas, prev, curr, self.color,
                         self.thickness, lineType=cv2.LINE_AA)
            prev = curr

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def clear(self, force: bool = False) -> bool:
        """
        Clear the canvas (with cooldown to prevent repeated triggers).
        Returns True if clear was executed.
        """
        now = time.monotonic()
        if force or (now - self._last_clear_time > self._ACTION_COOLDOWN):
            self._push_undo()
            self._canvas[:] = 0
            self._last_clear_time = now
            return True
        return False

    def undo(self) -> bool:
        """Restore the previous canvas state."""
        now = time.monotonic()
        if (now - self._last_undo_time > self._ACTION_COOLDOWN and
                self._undo_stack):
            self._redo_stack.append(self._canvas.copy())
            self._canvas = self._undo_stack.pop()
            self._last_undo_time = now
            return True
        return False

    def redo(self) -> bool:
        """Re-apply an undone canvas state."""
        if self._redo_stack:
            self._undo_stack.append(self._canvas.copy())
            self._canvas = self._redo_stack.pop()
            return True
        return False

    def adjust_thickness(self, delta: int) -> None:
        """Clamp-safe thickness adjustment (+/- integer)."""
        self.thickness = int(
            np.clip(self.thickness + delta, MIN_THICKNESS, MAX_THICKNESS)
        )

    def set_thickness_from_pinch(self, pinch_dist: float) -> None:
        """
        Map pinch distance (pixels) → brush thickness.
        Larger gap → thicker brush; very close → thin.
        """
        # Pinch range roughly 0–150 px
        t = int(np.interp(pinch_dist, [0, 150], [MIN_THICKNESS, MAX_THICKNESS]))
        self.thickness = int(np.clip(t, MIN_THICKNESS, MAX_THICKNESS))

    def next_color(self) -> None:
        self.color_index = (self.color_index + 1) % len(COLORS)

    def set_color_by_index(self, idx: int) -> None:
        self.color_index = int(np.clip(idx, 0, len(COLORS) - 1))

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(self, directory: str = "screenshots",
             fmt: str = "png") -> str:
        """
        Save canvas to `directory` with a timestamp filename.
        Returns the saved filepath string.
        """
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts   = time.strftime("%Y%m%d_%H%M%S")
        name = f"gestureboard_{ts}.{fmt.lower()}"
        path = out_dir / name
        cv2.imwrite(str(path), self._canvas)
        return str(path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _push_undo(self) -> None:
        """Push a copy of the current canvas to the undo stack."""
        self._undo_stack.append(self._canvas.copy())
        if len(self._undo_stack) > self._MAX_HISTORY:
            self._undo_stack.pop(0)
        # Any new action clears the redo stack
        self._redo_stack.clear()
