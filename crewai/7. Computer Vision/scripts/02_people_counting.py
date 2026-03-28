"""
People Counting - Real-time people counter using YOLOv8.

Detects all objects, filters for the "person" class (COCO class 0),
and displays a live count overlay on the video feed.

Controls: Press ESC to exit.
"""

from ultralytics import YOLO
import cv2
import time

ESC_KEY = 27
PERSON_CLASS_ID = 0
DEFAULT_CAMERA = 0


class FPSCounter:
    """Tracks and displays frames per second."""

    def __init__(self):
        self.prev_time = time.time()

    def update(self, frame):
        current_time = time.time()
        fps = 1.0 / max(current_time - self.prev_time, 1e-6)
        self.prev_time = current_time
        label = f"FPS: {fps:.1f}"
        (w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        x = frame.shape[1] - w - 15
        cv2.putText(frame, label, (x, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return frame


def main():
    model = YOLO("yolov8s.pt")
    cap = cv2.VideoCapture(DEFAULT_CAMERA)

    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return

    print("Starting People Counter... Press ESC to exit")
    fps = FPSCounter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            results = model(frame)
            boxes = results[0].boxes

            person_count = sum(
                1 for box in boxes if int(box.cls[0]) == PERSON_CLASS_ID
            )

            annotated_frame = results[0].plot()
            cv2.putText(
                annotated_frame,
                f"People Count: {person_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3,
            )
            annotated_frame = fps.update(annotated_frame)

            cv2.imshow("People Counter", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ESC_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("People Counter stopped")


if __name__ == "__main__":
    main()
