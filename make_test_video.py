"""
make_test_video.py
-------------------
Generates a short synthetic .mp4 with a few moving colored shapes, so you can
try the pipeline (`python main.py --source test_video.mp4`) even without a
webcam or a real video file on hand.
"""

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480
FPS = 20
DURATION_SEC = 8
OUT_PATH = "test_video.mp4"


def main():
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_PATH, fourcc, FPS, (WIDTH, HEIGHT))

    n_frames = FPS * DURATION_SEC
    for i in range(n_frames):
        frame = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)

        # A circle moving left-to-right
        cx = int((i / n_frames) * (WIDTH + 100)) - 50
        cv2.circle(frame, (cx, 150), 30, (60, 200, 60), -1)

        # A rectangle moving right-to-left
        rx = WIDTH - int((i / n_frames) * (WIDTH + 100))
        cv2.rectangle(frame, (rx, 300), (rx + 60, 360), (60, 60, 220), -1)

        # A rectangle bouncing vertically
        by = int(abs(np.sin(i / 15.0)) * (HEIGHT - 80))
        cv2.rectangle(frame, (300, by), (360, by + 50), (220, 160, 40), -1)

        writer.write(frame)

    writer.release()
    print(f"Wrote {n_frames} frames to {OUT_PATH}")


if __name__ == "__main__":
    main()
