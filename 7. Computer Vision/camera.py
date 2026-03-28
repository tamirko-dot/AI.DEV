"""
Camera manager with YOLOv8 pose detection and exercise analysis.
Thread-safe singleton that provides MJPEG frames and exercise metrics.
"""

import threading
import time

import cv2
from ultralytics import YOLO  # noqa: reportPrivateImportUsage

from config import (
    CAMERA_INDEX,
    EXERCISE_NAMES_HE,
    FEEDBACK_HE,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    JPEG_QUALITY,
    MODEL_PATH,
    QUALITY_LABELS_HE,
)
from exercises import (
    classify_exercise,
    compute_all_angles,
    evaluate_form,
    make_initial_state,
    update_rep_state,
)


class PoseCamera:
    """Webcam capture with YOLOv8 pose estimation and exercise tracking."""

    def __init__(self):
        self._model = YOLO(MODEL_PATH)
        self._cap = None
        self._lock = threading.Lock()
        self._state = make_initial_state()
        self._metrics = _empty_metrics()
        self._prev_time = time.time()

    def _open(self):
        if self._cap is not None and self._cap.isOpened():
            return True
        self._cap = cv2.VideoCapture(CAMERA_INDEX)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        return self._cap.isOpened()

    def get_frame(self):
        """
        Capture one frame, run pose detection, update exercise state.
        Returns (jpeg_bytes, metrics_dict) or (None, metrics_dict) on failure.
        """
        if not self._open():
            return None, self._metrics

        ret, frame = self._cap.read()
        if not ret:
            return None, self._metrics

        results = self._model(frame, verbose=False)
        annotated = results[0].plot()

        # Calculate FPS
        now = time.time()
        fps = 1.0 / max(now - self._prev_time, 1e-6)
        self._prev_time = now

        # Extract keypoints and run exercise analysis
        metrics = self._analyze(results, frame.shape[0])
        metrics = {**metrics, "fps": round(fps, 1)}

        with self._lock:
            self._metrics = metrics

        _, buf = cv2.imencode(
            ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )
        return buf.tobytes(), metrics

    def _analyze(self, results, frame_height):
        """Extract keypoints from results and run exercise pipeline."""
        try:
            kp_data = results[0].keypoints
            if kp_data is None or len(kp_data) == 0:
                return _empty_metrics()

            keypoints = kp_data.xy[0].cpu().numpy()
            confidences = kp_data.conf[0].cpu().numpy()

            angles = compute_all_angles(keypoints, confidences)
            exercise = classify_exercise(
                angles, keypoints, confidences, frame_height
            )
            quality, _feedback_en = evaluate_form(exercise, angles)

            with self._lock:
                self._state = update_rep_state(self._state, exercise, angles)
                reps = self._state.get("reps", 0)

            exercise_he = EXERCISE_NAMES_HE.get(exercise, "")
            quality_he = QUALITY_LABELS_HE.get(quality, "")
            feedback_he = ""
            if exercise and exercise in FEEDBACK_HE:
                feedback_he = FEEDBACK_HE[exercise].get(quality, "")
            if not feedback_he and not exercise:
                feedback_he = "עמדו מול המצלמה כדי להתחיל"

            return {
                "exercise": exercise or "",
                "exercise_he": exercise_he,
                "reps": reps,
                "quality": quality,
                "quality_he": quality_he,
                "feedback_he": feedback_he,
                "fps": 0,
            }
        except Exception:
            return _empty_metrics()

    def get_metrics(self):
        """Return latest metrics (thread-safe read)."""
        with self._lock:
            return dict(self._metrics)

    def reset(self):
        """Reset rep counter and exercise state."""
        with self._lock:
            self._state = make_initial_state()
            self._metrics = _empty_metrics()

    def release(self):
        """Release camera resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def _empty_metrics():
    return {
        "exercise": "",
        "exercise_he": "",
        "reps": 0,
        "quality": "neutral",
        "quality_he": "ממתין",
        "feedback_he": "עמדו מול המצלמה כדי להתחיל",
        "fps": 0,
    }
