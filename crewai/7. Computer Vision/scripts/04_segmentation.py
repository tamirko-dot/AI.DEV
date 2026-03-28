"""
Image Segmentation - Real-time instance segmentation using YOLOv8-Seg.

Creates pixel-perfect masks for each detected object, going beyond bounding
boxes to identify the exact pixels belonging to each object instance.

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
    model = YOLO("yolov8s-seg.pt")
    cap = cv2.VideoCapture(DEFAULT_CAMERA)

    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return

    print("Starting Segmentation... Press ESC to exit")
    print("Watch as objects get precise masks instead of just boxes!")
    fps = FPSCounter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            results = model(frame)
            annotated_frame = results[0].plot()
            annotated_frame = fps.update(annotated_frame)

            cv2.imshow("YOLO Segmentation", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ESC_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Segmentation stopped")


if __name__ == "__main__":
    main()
