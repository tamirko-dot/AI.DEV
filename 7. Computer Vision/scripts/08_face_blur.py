"""
Face Privacy Blur - Real-time face detection and blurring using YOLOv8-Pose.

Uses the pose model's nose keypoint to locate faces, then applies Gaussian blur
for privacy. Estimates face size from ear-to-ear distance when available.

Controls: Press ESC to exit.
"""

from ultralytics import YOLO
import cv2
import numpy as np
import time

ESC_KEY = 27
DEFAULT_CAMERA = 0
NOSE_INDEX = 0
LEFT_EAR_INDEX = 3
RIGHT_EAR_INDEX = 4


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


def blur_face_region(frame, keypoints_xy):
    """Blur the face area estimated from pose keypoints."""
    h, w = frame.shape[:2]
    nose = keypoints_xy[NOSE_INDEX]
    left_ear = keypoints_xy[LEFT_EAR_INDEX]
    right_ear = keypoints_xy[RIGHT_EAR_INDEX]

    if nose[0] < 1 and nose[1] < 1:
        return frame

    if left_ear[0] > 1 and right_ear[0] > 1:
        face_width = int(np.linalg.norm(left_ear - right_ear) * 1.3)
    else:
        face_width = 80

    face_height = int(face_width * 1.3)

    cx, cy = int(nose[0]), int(nose[1])
    x1 = max(0, cx - face_width // 2)
    y1 = max(0, cy - face_height // 2)
    x2 = min(w, cx + face_width // 2)
    y2 = min(h, cy + face_height // 2)

    if x2 > x1 and y2 > y1:
        roi = frame[y1:y2, x1:x2]
        blurred = cv2.GaussianBlur(roi, (99, 99), 30)
        result = frame.copy()
        result[y1:y2, x1:x2] = blurred
        return result
    return frame


def main():
    model = YOLO("yolov8s-pose.pt")
    cap = cv2.VideoCapture(DEFAULT_CAMERA)

    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return

    print("Starting Face Blur... Press ESC to exit")
    fps_counter = FPSCounter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            results = model(frame, verbose=False)

            display_frame = frame.copy()
            if len(results[0].keypoints) > 0:
                all_keypoints = results[0].keypoints.xy.cpu().numpy()
                for person_kps in all_keypoints:
                    display_frame = blur_face_region(display_frame, person_kps)

            num_people = (
                len(results[0].keypoints)
                if results[0].keypoints is not None
                else 0
            )
            cv2.putText(
                display_frame,
                f"Faces blurred: {num_people}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            display_frame = fps_counter.update(display_frame)

            cv2.imshow("Face Privacy Blur", display_frame)

            if cv2.waitKey(1) & 0xFF == ESC_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Face Blur stopped")


if __name__ == "__main__":
    main()
