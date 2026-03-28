
# The pip install commands (as written) should be removed because:
#  - %pip is not valid Python syntax for scripts (.py files); it only works in Jupyter notebooks.
#  - Standard convention for dependencies is to document them in requirements.txt, or in comments, not to install runtime in scripts.
#  - 'time' is a Python standard library module and should not be installed.

# Correct: Just add a comment describing dependencies.
# Required packages: ultralytics, opencv-python



"""
Object Detection - Real-time object detection using YOLOv8.

Identifies and localizes multiple objects in webcam video with bounding boxes,
labels, and confidence scores. Uses the COCO dataset (80 object classes).

Controls: Press ESC to exit.
"""

from ultralytics import YOLO
import cv2
import time

ESC_KEY = 27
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

    print("Starting Object Detection... Press ESC to exit")
    fps = FPSCounter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            results = model(frame)
            annotated = results[0].plot()
            annotated = fps.update(annotated)

            cv2.imshow("YOLO Object Detection", annotated)

            if cv2.waitKey(1) & 0xFF == ESC_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Object Detection stopped")


if __name__ == "__main__":
    main()
