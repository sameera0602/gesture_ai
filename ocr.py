"""
ocr.py
------
Wraps pytesseract to recognise handwriting on the canvas,
and optionally provides voice command listening via SpeechRecognition.
"""

from __future__ import annotations
import cv2
import numpy as np
from pathlib import Path
import time

# ── Tesseract import (graceful fallback) ─────────────────────────────────────
try:
    import pytesseract
    from pytesseract import Output
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("[OCR] pytesseract not found – OCR disabled.  Install with: pip install pytesseract")

# ── SpeechRecognition import (optional) ──────────────────────────────────────
try:
    import speech_recognition as sr
    SPEECH_AVAILABLE = True
except ImportError:
    SPEECH_AVAILABLE = False
    # Not printing a warning here – it's optional


class OCREngine:
    """
    Runs Tesseract on a canvas frame and returns recognised text.
    Applies pre-processing to improve accuracy on white-on-black drawings.
    """

    def __init__(self, lang: str = "eng", save_results: bool = True):
        self.lang         = lang
        self.save_results = save_results
        self._last_text   = ""
        self._last_run    = 0.0
        self._COOLDOWN    = 2.0   # minimum seconds between OCR calls

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def recognise(self, canvas: np.ndarray) -> str:
        """
        Run OCR on `canvas` (BGR, black background, coloured strokes).
        Returns recognised text string (may be empty).
        Enforces a cooldown to avoid hammering Tesseract.
        """
        if not TESSERACT_AVAILABLE:
            return "[pytesseract not installed]"

        now = time.monotonic()
        if now - self._last_run < self._COOLDOWN:
            return self._last_text   # return cached result

        self._last_run = now
        processed = self._preprocess(canvas)

        try:
            config   = "--psm 6 --oem 3"   # assume uniform text block
            raw_text = pytesseract.image_to_string(processed,
                                                    lang=self.lang,
                                                    config=config)
            text = raw_text.strip()
        except Exception as exc:
            text = f"[OCR error: {exc}]"

        self._last_text = text

        if text and self.save_results:
            self._save_to_file(text)

        return text

    @property
    def last_result(self) -> str:
        return self._last_text

    @staticmethod
    def available() -> bool:
        return TESSERACT_AVAILABLE

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _preprocess(canvas: np.ndarray) -> np.ndarray:
        """
        Convert canvas to a form Tesseract handles well:
        1. Grayscale
        2. Invert (white bg, dark strokes) – Tesseract prefers this
        3. Threshold to clean binary image
        4. Upscale × 2 for better OCR accuracy
        """
        gray    = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(gray)

        # Binarise
        _, binary = cv2.threshold(inverted, 30, 255, cv2.THRESH_BINARY)

        # Upscale
        upscaled = cv2.resize(binary, None, fx=2, fy=2,
                              interpolation=cv2.INTER_CUBIC)

        # Slight denoise
        denoised = cv2.medianBlur(upscaled, 3)
        return denoised

    @staticmethod
    def _save_to_file(text: str) -> None:
        """Append recognised text to ocr_results.txt with timestamp."""
        ts   = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {text}\n"
        with open("ocr_results.txt", "a", encoding="utf-8") as f:
            f.write(line)


# ─────────────────────────────────────────────────────────────────────────────
# Voice Command Listener
# ─────────────────────────────────────────────────────────────────────────────

class VoiceListener:
    """
    Runs in the main thread (non-blocking via a simple flag).
    Supported commands:
      "clear canvas"   → action="clear"
      "save image"     → action="save"
      "change color"   → action="next_color"
      "undo"           → action="undo"
    """

    COMMANDS = {
        "clear canvas" : "clear",
        "clear"        : "clear",
        "save image"   : "save",
        "save"         : "save",
        "change color" : "next_color",
        "next color"   : "next_color",
        "undo"         : "undo",
    }

    def __init__(self):
        self._available = SPEECH_AVAILABLE
        if SPEECH_AVAILABLE:
            self._recogniser = sr.Recognizer()
            self._mic        = sr.Microphone()
            # Calibrate once at startup
            try:
                with self._mic as source:
                    self._recogniser.adjust_for_ambient_noise(source, duration=0.5)
            except Exception:
                self._available = False

        self._pending_action: str | None = None

    @property
    def available(self) -> bool:
        return self._available

    def listen_once(self) -> str | None:
        """
        Non-blocking: attempt to capture ~1 s of audio and recognise a command.
        Returns action string or None.  Call from main loop if desired.
        """
        if not self._available:
            return None
        try:
            with self._mic as source:
                audio = self._recogniser.listen(source, timeout=0.5,
                                                phrase_time_limit=2)
            text = self._recogniser.recognize_google(audio).lower().strip()
            for phrase, action in self.COMMANDS.items():
                if phrase in text:
                    return action
        except (sr.WaitTimeoutError, sr.UnknownValueError):
            pass
        except Exception:
            pass
        return None
