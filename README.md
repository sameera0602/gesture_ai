# 🖐 GestureBoard AI – Air Writing with OpenCV & MediaPipe

> **Touch-free, AI-powered air canvas.  Write in the air with your bare hand.**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📸 Screenshots

> _Place your screenshots in the `screenshots/` folder._
> Run the app, draw something awesome, press **S** to save it.

---

## ✨ Features

### Core Gestures
| Gesture | Action |
|---|---|
| ☝️ Index finger only | **Draw Mode** – paint on the air canvas |
| ✌️ Index + Middle fingers | **Cursor / Pause** – move without drawing |
| ✊ Closed fist | **Clear canvas** |
| 👌 Thumb + Index pinch | **Adjust brush thickness** (gap = size) |
| 🖐 Open palm | **Open colour palette** |
| 🤙 Pinky only | **Undo** last stroke |

### Drawing
- Catmull-Rom spline interpolation for **buttery smooth strokes**
- **10 brush colours** + eraser
- Adjustable thickness (2–40 px) via pinch gesture or `[` `]` keys
- **30-step undo / redo** stack

### Premium UI
- Dark-mode elegant overlay (no external GUI library needed)
- Animated colour palette (slides in/out with palm gesture)
- Right-side HUD: FPS, gesture label, brush info, undo depth, gesture guide
- On-screen toast notifications
- Ghost cursor follows your fingertip in real-time

### AI / Recognition
- **Tesseract OCR** – recognise handwritten text from the canvas
- Saves recognised text to `ocr_results.txt` with timestamp
- **Voice commands** (optional, via SpeechRecognition):
  - _"clear canvas"_ → clears
  - _"save image"_ → saves PNG
  - _"change color"_ → next colour
  - _"undo"_ → undo

### Export
- Save artwork as **PNG** into `screenshots/` folder
- Timestamped filenames (`gestureboard_YYYYMMDD_HHMMSS.png`)

---

## 🛠 Tech Stack

| Component | Library |
|---|---|
| Hand detection & tracking | MediaPipe Hands |
| Frame capture & rendering | OpenCV |
| Numerical ops | NumPy |
| OCR recognition | pytesseract (Tesseract 5) |
| Voice commands | SpeechRecognition + PyAudio |

---

## ⚡ Installation

### 1. Clone the repository
```bash
git clone https://github.com/sameera0602/GestureBoard-AI.git
cd GestureBoard-AI
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. Install Tesseract OCR (system-level)

**Windows:**
- Download installer from https://github.com/UB-Mannheim/tesseract/wiki
- Install, then add to PATH (e.g. `C:\Program Files\Tesseract-OCR`)

**macOS:**
```bash
brew install tesseract
```

**Ubuntu / Debian:**
```bash
sudo apt install tesseract-ocr
```

### 5. (Optional) PyAudio for voice commands

**Windows:**
```bash
pip install pipwin
pipwin install pyaudio
```

**macOS:**
```bash
brew install portaudio
pip install pyaudio
```

**Linux:**
```bash
sudo apt install portaudio19-dev python3-pyaudio
pip install pyaudio
```

---

## ▶️ How to Run

```bash
python main.py
```

**With options:**
```bash
# Different camera, higher resolution
python main.py --cam 1 --width 1920 --height 1080

# Disable mirroring
python main.py --no-mirror

# Disable voice commands
python main.py --no-voice
```

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `Q` | Quit |
| `S` | Save canvas as PNG |
| `U` | Undo |
| `R` | Redo |
| `C` | Clear canvas |
| `O` | Run OCR on current canvas |
| `N` | Next brush colour |
| `[` | Decrease brush size |
| `]` | Increase brush size |

---

## 🚦 Common Errors & Fixes

| Error | Fix |
|---|---|
| `Camera index 0 not found` | Try `--cam 1` or check webcam drivers |
| `ModuleNotFoundError: mediapipe` | `pip install mediapipe` |
| `TesseractNotFoundError` | Install Tesseract binary and add to PATH |
| `PyAudio install fails on Windows` | Use `pipwin install pyaudio` instead |
| `Low FPS (< 15)` | Lower resolution: `--width 640 --height 480` |
| `Hand not detected` | Ensure good lighting; keep hand within frame |
| `Gestures fire too fast` | Adjust `debounce_secs` in `GestureController.__init__` |
| `Strokes look jagged` | Ensure `--width 1280` or higher; slow down hand movement |

---

## 📁 Project Structure

```
GestureBoard-AI/
│── main.py               # Entry point & main loop
│── hand_tracker.py       # MediaPipe wrapper & landmark utils
│── gesture_controller.py # Debounced gesture classification
│── canvas_engine.py      # Drawing, undo/redo, save, colours
│── ui.py                 # All OpenCV overlay rendering
│── ocr.py                # Tesseract OCR + voice commands
│── assets/               # Logo, sounds (optional)
│── screenshots/          # Auto-saved artworks
│── requirements.txt
│── README.md
```

---

## 🚀 Future Upgrades

- [ ] Multi-hand support (draw with both hands simultaneously)
- [ ] Gesture-recorded macros (replay a gesture sequence)
- [ ] Shape recognition (detect circles, squares drawn in air)
- [ ] Export to SVG vector format
- [ ] Cloud sync via Firebase
- [ ] 3D canvas using depth estimation (MediaPipe Objectron)
- [ ] Custom gesture training with TFLite classifier
- [ ] Real-time collaborative canvas over WebRTC

---

## 💼 LinkedIn-Ready Description

> **GestureBoard AI** is a computer vision project built with Python, OpenCV, and MediaPipe that enables touchless air writing using real-time hand gesture recognition. Users can draw, erase, change colours, adjust brush thickness, and clear the canvas purely through hand gestures detected via webcam – no touch or controller required. The system features Catmull-Rom stroke smoothing for natural handwriting, a 30-step undo/redo history, Tesseract OCR for converting air-drawn text to digital text, optional voice command control, and a dark-mode premium UI built entirely in OpenCV. This project demonstrates proficiency in real-time computer vision pipelines, MediaPipe landmark processing, custom gesture state machines with debouncing, and production-quality Python architecture.

---

## 📄 License

MIT © 2026  
Made with ❤️ using Python, OpenCV & MediaPipe
