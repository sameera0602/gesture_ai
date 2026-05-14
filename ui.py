"""
ui.py
-----
Renders all OpenCV overlay elements:
  - Loading / splash screen
  - Top toolbar (colors, save, clear, undo)
  - HUD: gesture label, FPS, brush preview, mode text
  - Color palette panel
  - Toast notifications
  - Cursor ghost
"""

from __future__ import annotations
import cv2
import numpy as np
import time
from canvas_engine import COLORS, CanvasEngine

# ------------------------------------------------------------------
# Design tokens
# ------------------------------------------------------------------
TOOLBAR_H      = 80          # pixels
FONT           = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD      = cv2.FONT_HERSHEY_DUPLEX
ACCENT         = (0, 220, 180)       # cyan-green
DIM_OVERLAY    = (20, 20, 28)        # near-black panel bg
WHITE          = (255, 255, 255)
GRAY           = (150, 150, 150)
RED_ACCENT     = (80,  80,  220)


class Toast:
    """Brief on-screen notification that fades out."""
    def __init__(self, message: str, duration: float = 1.8):
        self.message  = message
        self.born_at  = time.monotonic()
        self.duration = duration

    @property
    def alive(self) -> bool:
        return time.monotonic() - self.born_at < self.duration

    @property
    def alpha(self) -> float:
        age = time.monotonic() - self.born_at
        if age < self.duration * 0.7:
            return 1.0
        fade = (age - self.duration * 0.7) / (self.duration * 0.3)
        return max(0.0, 1.0 - fade)


class UI:
    """
    Stateless renderer.  Call draw_frame() every loop iteration.
    """

    def __init__(self, width: int, height: int, canvas: CanvasEngine):
        self.w      = width
        self.h      = height
        self.canvas = canvas

        self._toasts: list[Toast]  = []
        self._palette_open: bool   = False
        self._palette_anim: float  = 0.0   # 0→1 open/close animation progress
        self._last_time: float     = time.monotonic()

        # Colour swatch geometry
        self._swatch_size = 44
        self._swatch_gap  = 8

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def notify(self, msg: str, duration: float = 1.8) -> None:
        """Push a toast notification."""
        self._toasts.append(Toast(msg, duration))

    def set_palette_open(self, state: bool) -> None:
        self._palette_open = state

    def draw_frame(self,
                   frame: np.ndarray,
                   fps: float,
                   gesture_label: str,
                   gesture_emoji: str,
                   index_tip: tuple[int, int] | None,
                   drawing: bool,
                   ocr_text: str = "") -> np.ndarray:
        """
        Composite everything onto `frame` and return the result.
        Order: canvas blend → toolbar → palette → HUD → cursor → toasts
        """
        dt = time.monotonic() - self._last_time
        self._last_time = time.monotonic()

        # 1. Blend drawing canvas onto the webcam frame
        out = self._blend_canvas(frame)

        # 2. Toolbar
        out = self._draw_toolbar(out)

        # 3. Palette panel (slides in from left when open)
        if self._palette_open or self._palette_anim > 0:
            self._palette_anim = min(1.0, self._palette_anim + dt * 6)
            out = self._draw_palette(out)
        else:
            self._palette_anim = max(0.0, self._palette_anim - dt * 6)

        # 4. HUD strip on the right
        out = self._draw_hud(out, fps, gesture_label, gesture_emoji, drawing, ocr_text)

        # 5. Cursor ghost at fingertip
        if index_tip:
            out = self._draw_cursor(out, index_tip, drawing)

        # 6. Toasts
        self._toasts = [t for t in self._toasts if t.alive]
        for i, toast in enumerate(self._toasts):
            out = self._draw_toast(out, toast, i)

        return out

    def draw_loading(self, frame: np.ndarray, progress: float) -> np.ndarray:
        """Splash/loading screen drawn over blank frame."""
        out = frame.copy()
        h, w = out.shape[:2]

        # Dark overlay
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (10, 10, 18), -1)
        cv2.addWeighted(overlay, 0.92, out, 0.08, 0, out)

        # Logo text
        title = "GestureBoard AI"
        sub   = "Air Writing  |  OpenCV + MediaPipe"
        ts    = cv2.getTextSize(title, FONT_BOLD, 1.6, 2)[0]
        tx    = (w - ts[0]) // 2
        ty    = h // 2 - 60
        _shadow(out, title, (tx+2, ty+2), FONT_BOLD, 1.6, (0,0,0), 2)
        cv2.putText(out, title, (tx, ty), FONT_BOLD, 1.6, ACCENT, 2, cv2.LINE_AA)

        ss  = cv2.getTextSize(sub, FONT, 0.55, 1)[0]
        sx  = (w - ss[0]) // 2
        cv2.putText(out, sub, (sx, ty + 40), FONT, 0.55, GRAY, 1, cv2.LINE_AA)

        # Progress bar
        bar_w, bar_h = 400, 6
        bx = (w - bar_w) // 2
        by = h // 2 + 30
        cv2.rectangle(out, (bx, by), (bx + bar_w, by + bar_h), (40, 40, 50), -1)
        filled = int(bar_w * min(progress, 1.0))
        if filled > 0:
            cv2.rectangle(out, (bx, by), (bx + filled, by + bar_h), ACCENT, -1)

        pct_txt = f"{int(progress * 100)}%"
        cv2.putText(out, pct_txt, (bx + bar_w + 10, by + bar_h), FONT, 0.5, ACCENT, 1)

        hint = "Initialising camera & hand model..."
        hs   = cv2.getTextSize(hint, FONT, 0.45, 1)[0]
        cv2.putText(out, hint, ((w - hs[0]) // 2, by + 40),
                    FONT, 0.45, GRAY, 1, cv2.LINE_AA)
        return out

    def toolbar_click(self, x: int, y: int) -> str | None:
        """
        Check if (x,y) hit a toolbar button.
        Returns action string or None.
        """
        if y > TOOLBAR_H:
            return None

        # Colour swatches start at x=10
        for i, (name, _) in enumerate(COLORS):
            sx = 10 + i * (self._swatch_size + self._swatch_gap)
            sy = (TOOLBAR_H - self._swatch_size) // 2
            if sx <= x <= sx + self._swatch_size and sy <= y <= sy + self._swatch_size:
                return f"color:{i}"

        # Right-side buttons
        btn_w, btn_h = 80, 38
        btn_y = (TOOLBAR_H - btn_h) // 2
        btns = [
            ("SAVE",  self.w - 10 - btn_w),
            ("UNDO",  self.w - 10 - 2*(btn_w + 8)),
            ("REDO",  self.w - 10 - 3*(btn_w + 8)),
            ("CLEAR", self.w - 10 - 4*(btn_w + 8)),
            ("OCR",   self.w - 10 - 5*(btn_w + 8)),
        ]
        for label, bx in btns:
            if bx <= x <= bx + btn_w and btn_y <= y <= btn_y + btn_h:
                return label.lower()

        return None

    def palette_click(self, x: int, y: int) -> int | None:
        """Return colour index if a palette swatch is clicked, else None."""
        if not self._palette_open:
            return None
        panel_w = 160
        if x > panel_w:
            return None
        sw = 56
        gap = 8
        for i, _ in enumerate(COLORS):
            row = i // 2
            col = i % 2
            sx = 10 + col * (sw + gap)
            sy = TOOLBAR_H + 10 + row * (sw + gap)
            if sx <= x <= sx + sw and sy <= y <= sy + sw:
                return i
        return None

    # ------------------------------------------------------------------
    # Private renderers
    # ------------------------------------------------------------------

    def _blend_canvas(self, frame: np.ndarray) -> np.ndarray:
        """Overlay the drawing canvas: black pixels = transparent."""
        mask_3 = self.canvas.canvas.astype(bool)          # True where drawn
        out    = frame.copy()
        # Darken the webcam background slightly for dark-mode feel
        out    = (out * 0.45).astype(np.uint8)
        np.copyto(out, self.canvas.canvas, where=mask_3)
        return out

    def _draw_toolbar(self, img: np.ndarray) -> np.ndarray:
        """Render the top toolbar panel."""
        overlay = img.copy()
        # Panel background
        cv2.rectangle(overlay, (0, 0), (self.w, TOOLBAR_H), (18, 18, 26), -1)
        cv2.addWeighted(overlay, 0.88, img, 0.12, 0, img)

        # Subtle bottom border
        cv2.line(img, (0, TOOLBAR_H), (self.w, TOOLBAR_H), ACCENT, 1)

        # Colour swatches
        sw   = self._swatch_size
        gap  = self._swatch_gap
        sy   = (TOOLBAR_H - sw) // 2
        for i, (name, bgr) in enumerate(COLORS):
            sx = 10 + i * (sw + gap)
            # Active swatch: brighter border + larger
            border_col  = ACCENT if i == self.canvas.color_index else (60, 60, 70)
            border_thick = 3     if i == self.canvas.color_index else 1
            cv2.rectangle(img, (sx, sy), (sx + sw, sy + sw), bgr, -1)
            cv2.rectangle(img, (sx, sy), (sx + sw, sy + sw), border_col, border_thick)

        # Brush preview circle
        bx = 10 + len(COLORS) * (sw + gap) + 30
        by = TOOLBAR_H // 2
        r  = max(4, self.canvas.thickness)
        cv2.circle(img, (bx, by), r, self.canvas.color, -1)
        cv2.putText(img, f"Ø{self.canvas.thickness}",
                    (bx + r + 6, by + 5), FONT, 0.45, GRAY, 1)

        # Right-side action buttons
        btn_w, btn_h = 80, 38
        btn_y = (TOOLBAR_H - btn_h) // 2
        buttons = [
            ("SAVE",  ACCENT,       self.w - 10 - btn_w),
            ("UNDO",  (80,120,200), self.w - 10 - 2*(btn_w+8)),
            ("REDO",  (80,120,200), self.w - 10 - 3*(btn_w+8)),
            ("CLEAR", (200,80,80),  self.w - 10 - 4*(btn_w+8)),
            ("OCR",   (180,100,220),self.w - 10 - 5*(btn_w+8)),
        ]
        for label, col, bx2 in buttons:
            cv2.rectangle(img, (bx2, btn_y), (bx2+btn_w, btn_y+btn_h), col, -1, cv2.LINE_AA)
            ts = cv2.getTextSize(label, FONT, 0.5, 1)[0]
            tx = bx2 + (btn_w - ts[0]) // 2
            ty = btn_y + (btn_h + ts[1]) // 2
            cv2.putText(img, label, (tx, ty), FONT, 0.5, (10, 10, 18), 1, cv2.LINE_AA)

        # Title
        cv2.putText(img, "GestureBoard AI", (self.w//2 - 80, 26),
                    FONT_BOLD, 0.65, ACCENT, 1, cv2.LINE_AA)

        return img

    def _draw_palette(self, img: np.ndarray) -> np.ndarray:
        """Left-side colour palette panel."""
        anim   = self._palette_anim
        panel_w = 160
        ox     = int((anim - 1.0) * panel_w)   # slide in from left

        overlay = img.copy()
        cv2.rectangle(overlay,
                      (ox, TOOLBAR_H),
                      (ox + panel_w, self.h),
                      (22, 22, 32), -1)
        cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)
        cv2.line(img, (ox + panel_w, TOOLBAR_H), (ox + panel_w, self.h), ACCENT, 1)

        cv2.putText(img, "COLOURS", (ox + 10, TOOLBAR_H + 24),
                    FONT, 0.5, ACCENT, 1, cv2.LINE_AA)

        sw = 56; gap = 8
        for i, (name, bgr) in enumerate(COLORS):
            row = i // 2
            col_idx = i % 2
            sx = ox + 10 + col_idx * (sw + gap)
            sy = TOOLBAR_H + 36 + row * (sw + gap)
            border = ACCENT if i == self.canvas.color_index else (50, 50, 60)
            thick  = 3      if i == self.canvas.color_index else 1
            cv2.rectangle(img, (sx, sy), (sx+sw, sy+sw), bgr, -1)
            cv2.rectangle(img, (sx, sy), (sx+sw, sy+sw), border, thick)
            # Name label
            cv2.putText(img, name[:6], (sx + 2, sy + sw - 4),
                        FONT, 0.3, (200,200,200), 1)

        return img

    def _draw_hud(self, img: np.ndarray, fps: float,
                  gesture_label: str, gesture_emoji: str,
                  drawing: bool, ocr_text: str) -> np.ndarray:
        """Right-side HUD strip."""
        hud_w  = 220
        hx     = self.w - hud_w - 8
        hy     = TOOLBAR_H + 10

        overlay = img.copy()
        cv2.rectangle(overlay, (hx-8, hy), (self.w - 4, self.h - 4),
                      (15, 15, 22), -1)
        cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)

        line = hy + 20
        gap  = 28

        # FPS
        fps_col = (80,200,80) if fps >= 25 else (200,120,80) if fps >= 15 else (200,80,80)
        cv2.putText(img, f"FPS: {fps:.0f}", (hx, line), FONT, 0.55, fps_col, 1, cv2.LINE_AA)
        line += gap

        # Gesture
        cv2.putText(img, "GESTURE", (hx, line), FONT, 0.4, GRAY, 1)
        line += 18
        cv2.putText(img, gesture_label or "None", (hx, line),
                    FONT, 0.5, ACCENT, 1, cv2.LINE_AA)
        line += gap

        # Mode indicator
        mode_txt = "● DRAWING" if drawing else "○ STANDBY"
        mode_col = (0,220,120)  if drawing else GRAY
        cv2.putText(img, mode_txt, (hx, line), FONT_BOLD, 0.5, mode_col, 1, cv2.LINE_AA)
        line += gap

        # Brush info
        cv2.putText(img, "BRUSH", (hx, line), FONT, 0.4, GRAY, 1)
        line += 18
        cv2.putText(img, f"{self.canvas.color_name}  Ø{self.canvas.thickness}",
                    (hx, line), FONT, 0.5, self.canvas.color, 1, cv2.LINE_AA)
        line += gap

        # Undo depth
        cv2.putText(img, f"Undo depth: {len(self.canvas._undo_stack)}",
                    (hx, line), FONT, 0.38, GRAY, 1)
        line += gap

        # Gesture guide mini
        guide = [
            ("☝ Index",   "Draw"),
            ("✌ 2 Fingers", "Cursor"),
            ("✊ Fist",    "Clear"),
            ("🖐 Palm",   "Palette"),
            ("👌 Pinch",  "Thickness"),
            ("🤙 Pinky",  "Undo"),
        ]
        line += 4
        cv2.putText(img, "— GESTURE GUIDE —", (hx, line), FONT, 0.36, ACCENT, 1)
        line += 18
        for emoji_txt, action in guide:
            cv2.putText(img, f"{emoji_txt}: {action}", (hx, line),
                        FONT, 0.38, (180,180,180), 1, cv2.LINE_AA)
            line += 18

        # OCR result
        if ocr_text:
            line += 6
            cv2.putText(img, "OCR OUTPUT", (hx, line), FONT, 0.4, (180,100,220), 1)
            line += 18
            # Word-wrap at ~22 chars
            words  = ocr_text.split()
            row    = ""
            for w in words:
                if len(row) + len(w) + 1 <= 22:
                    row += (" " if row else "") + w
                else:
                    cv2.putText(img, row, (hx, line), FONT, 0.38, WHITE, 1)
                    line += 16
                    row = w
            if row:
                cv2.putText(img, row, (hx, line), FONT, 0.38, WHITE, 1)

        return img

    def _draw_cursor(self, img: np.ndarray,
                     tip: tuple[int, int],
                     drawing: bool) -> np.ndarray:
        """Draw a ghost cursor at the fingertip."""
        x, y = tip
        col  = self.canvas.color if drawing else ACCENT
        r    = max(6, self.canvas.thickness // 2 + 4)
        # Outer ring
        cv2.circle(img, (x, y), r + 4, col, 1, cv2.LINE_AA)
        # Inner dot
        cv2.circle(img, (x, y), 3, col, -1, cv2.LINE_AA)
        if drawing:
            cv2.circle(img, (x, y), r, col, 2, cv2.LINE_AA)
        return img

    def _draw_toast(self, img: np.ndarray, toast: Toast, slot: int) -> np.ndarray:
        """Render a floating notification at the bottom-centre."""
        alpha = toast.alpha
        text  = toast.message
        ts    = cv2.getTextSize(text, FONT, 0.65, 1)[0]
        box_w = ts[0] + 30
        box_h = 36
        bx    = (self.w - box_w) // 2
        by    = self.h - 60 - slot * (box_h + 8)

        overlay = img.copy()
        cv2.rectangle(overlay, (bx, by), (bx+box_w, by+box_h),
                      (30, 30, 40), -1)
        cv2.addWeighted(overlay, alpha * 0.85, img, 1 - alpha * 0.85, 0, img)

        col = tuple(int(c * alpha) for c in ACCENT)
        cv2.putText(img, text,
                    (bx + 15, by + 24),
                    FONT, 0.65, col, 1, cv2.LINE_AA)
        return img


# ------------------------------------------------------------------
# Utility
# ------------------------------------------------------------------

def _shadow(img, text, pos, font, scale, color, thick):
    cv2.putText(img, text, pos, font, scale, color, thick, cv2.LINE_AA)
