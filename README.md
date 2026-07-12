# Real-Time Object Detection and Tracking

A complete pipeline that reads live video (webcam or file), detects objects
with a pre-trained **YOLOv8** model, tracks them frame-to-frame with **SORT**
(Kalman filter + Hungarian assignment), and displays bounding boxes, labels,
and stable tracking IDs in real time.

```
Video input (webcam/file)  →  YOLO detection  →  SORT tracking  →  live display
```

## Project structure

| File | Purpose |
|---|---|
| `detector.py` | Wraps a pre-trained YOLOv8 model; turns a frame into a list of detections |
| `sort.py` | SORT tracker: per-object Kalman filter + IoU/Hungarian matching, assigns/keeps track IDs |
| `main.py` | Ties it together — video I/O, the detect→track loop, drawing, and the live window |
| `make_test_video.py` | Optional helper that generates a synthetic video if you don't have a webcam/video file handy |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install -r requirements.txt
```

The first run will auto-download the YOLOv8 nano weights (`yolov8n.pt`, ~6MB)
from Ultralytics. No manual model download needed.

## Usage

**Webcam (default, device 0):**
```bash
python main.py
```

**A specific webcam or a video file:**
```bash
python main.py --source 1
python main.py --source path/to/video.mp4
```

**Save the annotated output to a file:**
```bash
python main.py --source video.mp4 --output tracked.mp4
```

**Restrict detection to specific object classes** (any COCO class name, e.g.
`person`, `car`, `dog`, `bicycle`, ...):
```bash
python main.py --classes person car
```

**Use a larger/more accurate model, tune confidence:**
```bash
python main.py --model yolov8s.pt --conf 0.5
```

**All options:**
```bash
python main.py --help
```

Press **`q`** in the video window to quit at any time.

### No webcam/video handy?
Generate a synthetic clip to exercise the video I/O and tracking loop:
```bash
python make_test_video.py
python main.py --source test_video.mp4 --classes ""   # shapes aren't COCO
```
Note: the synthetic video only contains colored shapes, not real COCO objects,
so YOLO won't detect anything in it — it's just useful for confirming the
video read/write/display plumbing works. For an actual detection+tracking
demo, point `--source` at a real webcam or a video containing people/vehicles/etc.

## How each requirement is implemented

- **Real-time video input** — `cv2.VideoCapture` in `main.py` opens a webcam
  index or a video file path.
- **Pre-trained detection model** — `detector.py` loads a YOLOv8 checkpoint via
  Ultralytics (drop-in swappable for other YOLO/Faster R-CNN checkpoints).
- **Per-frame processing + bounding boxes** — each frame is run through
  `detector.detect()`, returning `[x1, y1, x2, y2]` boxes, confidence, and class.
- **Object tracking (SORT)** — `sort.py` implements the classic SORT algorithm:
  a constant-velocity Kalman filter predicts each track's next position, and
  the Hungarian algorithm assigns new detections to existing tracks by IoU,
  spawning new IDs or retiring stale tracks as needed.
- **Real-time display with labels + IDs** — `main.py` draws a colored box,
  `ID <n> <class_name>` label, and an FPS counter on every frame and shows it
  live with `cv2.imshow` (and optionally saves it with `cv2.VideoWriter`).

## Notes / tuning tips

- `yolov8n.pt` (nano) is fastest and best for real-time on CPU; `yolov8s/m/l/x`
  trade speed for accuracy if you have a GPU.
- `--max-age` controls how many frames a track survives occlusion/missed
  detections before its ID is dropped.
- `--min-hits` controls how many consecutive detections are needed before a
  new track is confirmed and displayed (reduces flicker from spurious detections).
- `--iou-threshold` controls how much overlap is required to match a detection
  to an existing track.
