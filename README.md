# Dr. Strange Shield AI Webcam

Overlays spinning mystic shields on your hands in real time using OpenCV +
MediaPipe hand tracking. The shield graphic is generated procedurally — no
image assets to download.

## Setup

```bash
cd D:\claude\webcam_proj
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> MediaPipe currently supports Python 3.8–3.12. If `pip install` complains
> about `mediapipe`, make sure you are on a supported Python version.

## Run

```bash
python main.py
```

## Controls

| Key | Action |
| --- | --- |
| `q` / `Esc` | Quit |
| `m` | Toggle mirror (selfie) view |
| `h` | Toggle hand landmark debug overlay |
| `+` | Larger shields |
| `-` | Smaller shields |

## Preview the shield texture only

```bash
python shield.py
```

## Files

- `main.py` — webcam loop, hand tracking, overlay compositing
- `shield.py` — procedural Dr. Strange shield generator (BGRA with glow)
- `requirements.txt` — opencv-python, mediapipe, numpy

## Tuning

Edit the config block at the top of `main.py`:

- `CAM_INDEX` — change if you have multiple cameras
- `SHIELD_SCALE` — shield size relative to detected palm width
- `ROTATION_DEG_PER_SEC` — spin speed
- `MAX_HANDS` — up to 2
