# AirCanvas

Draw in the air using your hand and a webcam. AirCanvas tracks your index fingertip in real time and turns it into a virtual brush.

## Requirements

- Python 3.11+
- Webcam

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

### Gestures

| Gesture                    | Tool     |
|----------------------------|----------|
| Index finger only (point)  | Pencil   |
| Index + middle fingers up  | Eraser   |
| Any other hand pose        | Idle     |

### Controls

| Key | Action         |
|-----|----------------|
| Q   | Quit           |
| C   | Clear canvas   |

## How it works

- **MediaPipe Hands** provides 21 hand landmarks per frame at ~30 FPS.
- The index fingertip position is smoothed with a moving-average filter to reduce jitter.
- Strokes are stored on a transparent overlay canvas that blends with the live camera feed.
- Gesture recognition switches between pencil (blue strokes) and eraser (removes strokes by painting black on the overlay).

## Project structure

```
AirCanvas/
├── main.py           # Entry point, webcam loop, gesture logic
├── hand_tracker.py   # MediaPipe wrapper, landmark extraction
├── drawing.py        # Overlay canvas, point smoothing, compositing
├── config.py         # All tunable constants
├── requirements.txt
└── README.md
```
