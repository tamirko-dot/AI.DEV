"""
Object Tracking - Follow objects across video frames with persistent IDs.

Uses YOLOv8 + ByteTrack to assign unique IDs to detected objects and maintain
them across frames. Also extracts and prints tracking IDs programmatically,
and displays a count of total unique objects seen.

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
    unique_ids = set()

    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return

    print("Starting Object Tracking... Press ESC to exit")
    print("Each object gets a unique ID number that persists across frames")
    fps = FPSCounter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            results = model.track(
                frame, persist=True, tracker="bytetrack.yaml", verbose=False
            )

            if results[0].boxes.id is not None:
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                classes = results[0].boxes.cls.cpu().numpy().astype(int)
                names = results[0].names

                for tid, cls in zip(track_ids, classes):
                    unique_ids.add(tid)
                    print(
                        f"  Track ID: {tid:3d} | "
                        f"Class: {names[cls]:15s} | "
                        f"Class ID: {cls}"
                    )

            frame_tracked = results[0].plot()
            cv2.putText(
                frame_tracked,
                f"Unique objects seen: {len(unique_ids)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            frame_tracked = fps.update(frame_tracked)

            cv2.imshow("YOLO Object Tracking", frame_tracked)

            if cv2.waitKey(1) & 0xFF == ESC_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Tracking stopped. Total unique objects seen: {len(unique_ids)}")


if __name__ == "__main__":
    main()
