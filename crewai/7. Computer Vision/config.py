"""
Configuration constants for the AI Gym Coach application.
Keypoint indices, exercise thresholds, and camera settings.
"""

import os

# YOLO COCO 17-keypoint indices
KEYPOINTS = {
    "NOSE": 0,
    "LEFT_EYE": 1,
    "RIGHT_EYE": 2,
    "LEFT_EAR": 3,
    "RIGHT_EAR": 4,
    "LEFT_SHOULDER": 5,
    "RIGHT_SHOULDER": 6,
    "LEFT_ELBOW": 7,
    "RIGHT_ELBOW": 8,
    "LEFT_WRIST": 9,
    "RIGHT_WRIST": 10,
    "LEFT_HIP": 11,
    "RIGHT_HIP": 12,
    "LEFT_KNEE": 13,
    "RIGHT_KNEE": 14,
    "LEFT_ANKLE": 15,
    "RIGHT_ANKLE": 16,
}

# Exercise angle thresholds
# down_angle: target angle at the bottom/contracted position
# up_angle: angle when fully extended / standing
# good_angle: acceptable depth
# poor_angle: needs improvement
EXERCISE_THRESHOLDS = {
    "bicep_curl": {
        "down_angle": 50,
        "up_angle": 160,
        "good_angle": 70,
        "poor_angle": 90,
    },
    "squat": {
        "down_angle": 90,
        "up_angle": 165,
        "good_angle": 110,
        "poor_angle": 140,
    },
    "shoulder_press": {
        "down_angle": 80,
        "up_angle": 170,
        "good_angle": 150,
        "poor_angle": 120,
    },
    "lunge": {
        "down_angle": 90,
        "up_angle": 165,
        "good_angle": 110,
        "poor_angle": 140,
    },
    "push_up": {
        "down_angle": 70,
        "up_angle": 160,
        "good_angle": 90,
        "poor_angle": 110,
    },
}

# Feedback messages per exercise and quality tier
EXERCISE_FEEDBACK = {
    "bicep_curl": {
        "perfect": "Perfect curl! Squeeze at the top!",
        "good": "Good curl - go a bit deeper",
        "poor": "Curl more! Bend your elbow further",
    },
    "squat": {
        "perfect": "Excellent depth! Thighs parallel!",
        "good": "Good squat - try going a bit lower",
        "poor": "Go lower! Bend your knees more",
    },
    "shoulder_press": {
        "perfect": "Full lockout - perfect press!",
        "good": "Good extension - press a bit higher",
        "poor": "Press higher! Extend your arms fully",
    },
    "lunge": {
        "perfect": "Perfect lunge! Knee at 90 degrees!",
        "good": "Good lunge depth - drop a bit lower",
        "poor": "Drop your knee lower!",
    },
    "push_up": {
        "perfect": "Chest to floor - perfect form!",
        "good": "Good range of motion - go a bit lower",
        "poor": "Go lower to the ground!",
    },
}

# Display names for exercises
EXERCISE_DISPLAY = {
    "bicep_curl": {"name": "Bicep Curl", "icon": "bicep"},
    "squat": {"name": "Squat", "icon": "squat"},
    "shoulder_press": {"name": "Shoulder Press", "icon": "press"},
    "lunge": {"name": "Lunge", "icon": "lunge"},
    "push_up": {"name": "Push-up", "icon": "pushup"},
}

# Hebrew exercise names
EXERCISE_NAMES_HE = {
    "bicep_curl": "כפיפת מרפק",
    "squat": "סקוואט",
    "shoulder_press": "לחיצת כתפיים",
    "lunge": "מכרע",
    "push_up": "שכיבות סמיכה",
}

# Hebrew quality labels
QUALITY_LABELS_HE = {
    "perfect": "מושלם",
    "good": "טוב",
    "poor": "לשפר",
    "neutral": "ממתין",
}

# Hebrew feedback messages
FEEDBACK_HE = {
    "bicep_curl": {
        "perfect": "כפיפה מושלמת! לחצו למעלה!",
        "good": "כפיפה טובה - רדו קצת יותר",
        "poor": "כופפו יותר! כופפו את המרפק",
    },
    "squat": {
        "perfect": "עומק מעולה! ירכיים מקבילות!",
        "good": "סקוואט טוב - נסו לרדת יותר",
        "poor": "רדו יותר! כופפו את הברכיים",
    },
    "shoulder_press": {
        "perfect": "נעילה מלאה - לחיצה מושלמת!",
        "good": "מתיחה טובה - לחצו גבוה יותר",
        "poor": "לחצו גבוה יותר! ישרו את הידיים",
    },
    "lunge": {
        "perfect": "מכרע מושלם! ברך ב-90 מעלות!",
        "good": "עומק טוב - רדו קצת יותר",
        "poor": "הורידו את הברך יותר!",
    },
    "push_up": {
        "perfect": "חזה לרצפה - ביצוע מושלם!",
        "good": "טווח תנועה טוב - רדו קצת יותר",
        "poor": "רדו יותר לכיוון הרצפה!",
    },
}

# Camera settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
JPEG_QUALITY = 80

# Model path (relative to app directory)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "yolov8s-pose.pt")

# Minimum keypoint confidence to consider valid
MIN_KEYPOINT_CONFIDENCE = 0.3

# Knee asymmetry threshold to distinguish lunge from squat (degrees)
LUNGE_ASYMMETRY_THRESHOLD = 30

# Body orientation threshold for push-up detection
# If abs(nose_y - hip_y) / frame_height < this, body is horizontal
HORIZONTAL_BODY_THRESHOLD = 0.25
