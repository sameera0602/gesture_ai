"""
main.py
-------
GestureBoard AI – Air Writing using OpenCV + MediaPipe
=====================================================
Entry point.  Orchestrates the capture loop, delegates to:
  - HandTracker       : MediaPipe hand detection
  - GestureController : debounced gesture classification
  - CanvasEngine      : drawing, undo/redo, save
  - UI                : overlay rendering
  - OCREngine         : Tesseract handwriting recognition
  - VoiceListener     : optional speech commands

Run:
    python main.py [--cam 0] [--width 1280] [--height 720] [--no-mirror]
"""

from __future__ import annotations
import argparse
import time
import sys

import cv2

from hand_tracker       import HandTracker
from gesture_controller import GestureController, GestureState
from canvas_engine      import CanvasEngine
from ui                 import UI
from ocr                import OCREngine, VoiceListener


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GestureBoard AI")
    p.add_argument("--cam",       type=int,  default=0,    help="Camera index")
    p.add_argument("--width",     type=int,  default=1280, help="Capture width")
    p.add_argument("--height",    type=int,  default=720,  help="Capture height")
    p.add_argument("--no-mirror", action="store_true",     help="Disable horizontal flip")
    p.add_argument("--no-voice",  action="store_true",     help="Disable voice commands")
    p.add_argument("--fps-cap",   type=int,  default=60,   help="Target FPS cap")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

class FPSCounter:
    """Rolling-average FPS calculator."""
    def __init__(self, window: int = 30):
        self._times: list[float] = []
        self._window = window

    def tick(self) -> float:
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0


def open_camera(cam_idx: int, width: int, height: int) -> cv2.VideoCapture:
    """Open webcam with requested resolution; fall back gracefully."""
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {cam_idx}")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS,          60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # reduce latency
    return cap


# ─────────────────────────────────────────────────────────────────────────────
# Main application
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    mirror = not args.no_mirror

    # ── Camera ───────────────────────────────────────────────────────────────
    cap    = open_camera(args.cam, args.width, args.height)
    W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera opened: {W}×{H}")

    # ── Loading splash ────────────────────────────────────────────────────────
    # Show loading screen while modules initialise
    tracker    = HandTracker()
    gesture    = GestureController(tracker)
    canvas     = CanvasEngine(W, H)
    ui         = UI(W, H, canvas)
    ocr_engine = OCREngine()
    voice      = VoiceListener() if not args.no_voice else None

    # Fake a short loading animation (model loads on first inference)
    ret, splash_frame = cap.read()
    if not ret:
        splash_frame = __import__("numpy").zeros((H, W, 3), dtype=__import__("numpy").uint8)
    if mirror:
        splash_frame = cv2.flip(splash_frame, 1)
    for pct in range(0, 101, 5):
        loading_frame = ui.draw_loading(splash_frame, pct / 100.0)
        cv2.namedWindow("GestureBoard AI", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("GestureBoard AI", W, H)
        cv2.imshow("GestureBoard AI", loading_frame)
        cv2.waitKey(30)

    # ── Application state ─────────────────────────────────────────────────────
    fps_counter    = FPSCounter()
    ocr_text       = ""
    prev_state     = GestureState.NONE
    was_drawing    = False
    frame_interval = 1.0 / args.fps_cap
    last_frame_t   = 0.0

    # Mouse click handler for toolbar / palette
    click_data: dict = {"x": -1, "y": -1, "clicked": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_data["x"]       = x
            click_data["y"]       = y
            click_data["clicked"] = True

    cv2.setMouseCallback("GestureBoard AI", on_mouse)

    # ── Main loop ─────────────────────────────────────────────────────────────
    print("[INFO] GestureBoard AI running.  Press Q to quit, S to save, U to undo.")

    while True:
        loop_start = time.monotonic()

        # --- Capture frame ---
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame capture failed – retrying...")
            time.sleep(0.05)
            continue
        if mirror:
            frame = cv2.flip(frame, 1)

        # --- Hand tracking ---
        frame = tracker.find_hands(frame, draw=True)
        fps   = fps_counter.tick()

        # --- Gesture classification ---
        state = gesture.update()

        # --- Mouse click on toolbar/palette ---
        if click_data["clicked"]:
            cx, cy           = click_data["x"], click_data["y"]
            click_data["clicked"] = False

            # Palette swatch
            pal_idx = ui.palette_click(cx, cy)
            if pal_idx is not None:
                canvas.set_color_by_index(pal_idx)
                ui.notify(f"Color: {canvas.color_name}")
            else:
                action = ui.toolbar_click(cx, cy)
                if action:
                    _handle_action(action, canvas, ui, ocr_engine, ocr_text)
                    if action.startswith("color:"):
                        ocr_text = ""

        # --- Voice commands (non-blocking, sampled every ~2 s) ---
        if voice and voice.available:
            vc_action = voice.listen_once()
            if vc_action:
                _handle_action(vc_action, canvas, ui, ocr_engine, ocr_text)
                ui.notify(f"Voice: {vc_action}", 2.0)

        # --- State machine ---
        index_tip = tracker.index_tip()

        if state == GestureState.DRAW:
            canvas.start_stroke()
            if index_tip:
                canvas.draw_point(*index_tip)
            was_drawing = True

        else:
            if was_drawing:
                canvas.end_stroke()
                was_drawing = False

            if state == GestureState.CLEAR:
                if canvas.clear():
                    ocr_text = ""
                    ui.notify("Canvas Cleared ✊")

            elif state == GestureState.UNDO:
                if canvas.undo():
                    ui.notify("Undo ↩")

            elif state == GestureState.PALETTE:
                ui.set_palette_open(True)

            elif state == GestureState.PINCH:
                # Map thumb-index gap to thickness
                dist = tracker.distance_between(4, 8)
                canvas.set_thickness_from_pinch(dist)

        # Close palette when not holding palm
        if state != GestureState.PALETTE:
            ui.set_palette_open(False)

        # Gesture transition notification
        if state != prev_state and state != GestureState.NONE:
            ui.notify(gesture.label, 1.2)
        prev_state = state

        # --- Compose final frame ---
        out = ui.draw_frame(
            frame,
            fps,
            gesture.label,
            gesture.emoji,
            index_tip,
            was_drawing,
            ocr_text,
        )

        cv2.imshow("GestureBoard AI", out)

        # --- Keyboard shortcuts ---
        key = cv2.waitKey(1) & 0xFF
        if   key == ord('q'):
            print("[INFO] Quit.")
            break
        elif key == ord('s'):
            path = canvas.save()
            ui.notify(f"Saved: {path}")
            print(f"[INFO] Saved → {path}")
        elif key == ord('u'):
            if canvas.undo():
                ui.notify("Undo ↩")
        elif key == ord('r'):
            if canvas.redo():
                ui.notify("Redo ↪")
        elif key == ord('c'):
            canvas.clear(force=True)
            ocr_text = ""
            ui.notify("Canvas Cleared")
        elif key == ord('o'):
            ocr_text = ocr_engine.recognise(canvas.canvas)
            if ocr_text:
                ui.notify(f"OCR: {ocr_text[:30]}")
                print(f"[OCR] {ocr_text}")
            else:
                ui.notify("OCR: nothing detected")
        elif key == ord(']'):
            canvas.adjust_thickness(+2)
        elif key == ord('['):
            canvas.adjust_thickness(-2)
        elif key == ord('n'):
            canvas.next_color()
            ui.notify(f"Color → {canvas.color_name}")

        # FPS cap
        elapsed = time.monotonic() - loop_start
        wait    = frame_interval - elapsed
        if wait > 0:
            time.sleep(wait)

    cap.release()
    cv2.destroyAllWindows()


def _handle_action(action: str, canvas: CanvasEngine,
                   ui: UI, ocr: OCREngine, ocr_text: str) -> str:
    """Dispatch a string action to the appropriate handler."""
    if action.startswith("color:"):
        idx = int(action.split(":")[1])
        canvas.set_color_by_index(idx)
        ui.notify(f"Color: {canvas.color_name}")
    elif action == "save":
        path = canvas.save()
        ui.notify(f"Saved ✅")
        print(f"[INFO] Saved → {path}")
    elif action == "clear":
        canvas.clear(force=True)
        ui.notify("Cleared ✊")
    elif action == "undo":
        if canvas.undo():
            ui.notify("Undo ↩")
    elif action == "redo":
        if canvas.redo():
            ui.notify("Redo ↪")
    elif action == "ocr":
        result = ocr.recognise(canvas.canvas)
        if result:
            ui.notify(f"OCR: {result[:25]}")
        else:
            ui.notify("OCR: nothing found")
        return result
    elif action == "next_color":
        canvas.next_color()
        ui.notify(f"Color → {canvas.color_name}")
    return ocr_text


if __name__ == "__main__":
    main()
