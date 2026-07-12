"""
main.py
-------
Real-time object detection and tracking pipeline.

    Video input (webcam or file)  -->  YOLO detection  -->  SORT tracking
        -->  draw boxes + labels + tracking IDs  -->  live display

Usage:
    python main.py                       # webcam (device 0)
    python main.py --source 1            # a different webcam index
    python main.py --source video.mp4    # a video file
    python main.py --source video.mp4 --output tracked.mp4  # also save result
    python main.py --classes person car  # restrict to certain COCO classes
    python main.py --model yolov8s.pt --conf 0.5
"""

import argparse
import time
import colorsys

import cv2
import numpy as np

from detector import ObjectDetector
from sort import Sort


def make_color_palette(n=1000):
    """Distinct-ish colors so each tracking ID keeps a stable, recognizable color."""
    colors = []
    for i in range(n):
        h = (i * 0.61803398875) % 1.0  # golden-ratio hue spacing
        r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
        colors.append((int(b * 255), int(g * 255), int(r * 255)))  # BGR for OpenCV
    return colors


PALETTE = make_color_palette()


def color_for_id(track_id):
    return PALETTE[track_id % len(PALETTE)]


def draw_tracks(frame, tracks):
    for trk in tracks:
        x1, y1, x2, y2 = [int(v) for v in trk['bbox']]
        color = color_for_id(trk['id'])
        label = f"ID {trk['id']} {trk['class_name']}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - text_h - baseline - 4), (x1 + text_w + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time object detection and tracking")
    parser.add_argument("--source", default="0",
                         help="Webcam index (e.g. 0) or path to a video file")
    parser.add_argument("--model", default="yolov8n.pt",
                         help="Path/name of the YOLO checkpoint (auto-downloaded if standard)")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    parser.add_argument("--classes", nargs="*", default=None,
                         help="Restrict detection to these COCO class names, e.g. --classes person car")
    parser.add_argument("--max-age", type=int, default=15,
                         help="Frames a track survives without a matching detection")
    parser.add_argument("--min-hits", type=int, default=3,
                         help="Consecutive matches required before a track ID is displayed")
    parser.add_argument("--iou-threshold", type=float, default=0.3,
                         help="Minimum IoU for a detection-track match")
    parser.add_argument("--output", default=None, help="Optional path to save the annotated video")
    parser.add_argument("--no-display", action="store_true",
                         help="Don't open a live window (useful for headless runs)")
    return parser.parse_args()


def resolve_class_filter(detector, class_names):
    """Map human-readable class names (e.g. 'person') to COCO class ids for YOLO."""
    if not class_names:
        return None
    name_to_id = {v: k for k, v in detector.class_names.items()}
    ids = []
    for name in class_names:
        if name in name_to_id:
            ids.append(name_to_id[name])
        else:
            print(f"Warning: class '{name}' not found in model classes, skipping.")
    return ids or None


def main():
    args = parse_args()

    # --- Set up video input (webcam or file) ---
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # --- Load the pre-trained detection model ---
    detector = ObjectDetector(model_path=args.model, conf_threshold=args.conf)
    class_filter = resolve_class_filter(detector, args.classes)
    detector.classes = class_filter

    # --- Initialize the SORT tracker ---
    tracker = Sort(max_age=args.max_age, min_hits=args.min_hits, iou_threshold=args.iou_threshold)

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps_in, (width, height))

    prev_time = time.time()
    frame_idx = 0

    print("Starting real-time detection & tracking. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of stream / cannot read frame.")
                break
            frame_idx += 1

            # 1) Detect objects in this frame
            detections = detector.detect(frame)

            # 2) Update tracker with this frame's detections
            tracks = tracker.update(detections)

            # 3) Draw bounding boxes + labels + tracking IDs
            annotated = draw_tracks(frame, tracks)

            # FPS overlay
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(annotated, f"FPS: {fps:.1f}  Frame: {frame_idx}  Tracks: {len(tracks)}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

            # 4) Display / save output in real time
            if writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("Object Detection & Tracking", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Quit key pressed.")
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
