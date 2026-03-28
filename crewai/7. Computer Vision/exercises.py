"""
Exercise detection, angle calculation, form evaluation, and rep counting.
All functions are pure (no side effects). The rep state machine returns
new state dicts instead of mutating.
"""

import numpy as np

from config import (
    KEYPOINTS,
    EXERCISE_THRESHOLDS,
    EXERCISE_FEEDBACK,
    MIN_KEYPOINT_CONFIDENCE,
    LUNGE_ASYMMETRY_THRESHOLD,
    HORIZONTAL_BODY_THRESHOLD,
)

# Shorthand keypoint indices
_LS = KEYPOINTS["LEFT_SHOULDER"]
_RS = KEYPOINTS["RIGHT_SHOULDER"]
_LE = KEYPOINTS["LEFT_ELBOW"]
_RE = KEYPOINTS["RIGHT_ELBOW"]
_LW = KEYPOINTS["LEFT_WRIST"]
_RW = KEYPOINTS["RIGHT_WRIST"]
_LH = KEYPOINTS["LEFT_HIP"]
_RH = KEYPOINTS["RIGHT_HIP"]
_LK = KEYPOINTS["LEFT_KNEE"]
_RK = KEYPOINTS["RIGHT_KNEE"]
_LA = KEYPOINTS["LEFT_ANKLE"]
_RA = KEYPOINTS["RIGHT_ANKLE"]
_NOSE = KEYPOINTS["NOSE"]


def calculate_angle(a, b, c):
    """
    Calculate angle at point b formed by points a-b-c.
    Returns angle in degrees (0-180).
    """
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    c = np.array(c, dtype=np.float64)

    ba = a - b
    bc = c - b

    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))

    return float(angle)


def _is_valid(confidences, *indices):
    """Check if all keypoint indices have sufficient confidence."""
    return all(confidences[i] >= MIN_KEYPOINT_CONFIDENCE for i in indices)


def compute_all_angles(keypoints, confidences):
    """
    Compute all relevant joint angles from keypoints.
    Returns a dict of angle name -> value. Only includes angles
    where all three keypoints are confident enough.
    """
    angles = {}

    # Left elbow angle (shoulder-elbow-wrist)
    if _is_valid(confidences, _LS, _LE, _LW):
        angles["left_elbow"] = calculate_angle(
            keypoints[_LS], keypoints[_LE], keypoints[_LW]
        )

    # Right elbow angle
    if _is_valid(confidences, _RS, _RE, _RW):
        angles["right_elbow"] = calculate_angle(
            keypoints[_RS], keypoints[_RE], keypoints[_RW]
        )

    # Left knee angle (hip-knee-ankle)
    if _is_valid(confidences, _LH, _LK, _LA):
        angles["left_knee"] = calculate_angle(
            keypoints[_LH], keypoints[_LK], keypoints[_LA]
        )

    # Right knee angle
    if _is_valid(confidences, _RH, _RK, _RA):
        angles["right_knee"] = calculate_angle(
            keypoints[_RH], keypoints[_RK], keypoints[_RA]
        )

    # Left shoulder angle (elbow-shoulder-hip)
    if _is_valid(confidences, _LE, _LS, _LH):
        angles["left_shoulder"] = calculate_angle(
            keypoints[_LE], keypoints[_LS], keypoints[_LH]
        )

    # Right shoulder angle
    if _is_valid(confidences, _RE, _RS, _RH):
        angles["right_shoulder"] = calculate_angle(
            keypoints[_RE], keypoints[_RS], keypoints[_RH]
        )

    return angles


def _avg_angle(angles, left_key, right_key):
    """Average of left and right side angles, if available."""
    left = angles.get(left_key)
    right = angles.get(right_key)
    if left is not None and right is not None:
        return (left + right) / 2
    return left if left is not None else right


def _is_body_horizontal(keypoints, confidences, frame_height):
    """
    Check if the body is roughly horizontal (push-up position).
    Compares nose/shoulder Y to hip Y.
    """
    if not _is_valid(confidences, _NOSE, _LH, _RH):
        return False

    nose_y = keypoints[_NOSE][1]
    hip_y = (keypoints[_LH][1] + keypoints[_RH][1]) / 2

    if frame_height <= 0:
        return False

    return abs(nose_y - hip_y) / frame_height < HORIZONTAL_BODY_THRESHOLD


def _wrists_above_shoulders(keypoints, confidences):
    """Check if both wrists are above (lower Y value) their shoulders."""
    left_ok = (
        _is_valid(confidences, _LW, _LS)
        and keypoints[_LW][1] < keypoints[_LS][1]
    )
    right_ok = (
        _is_valid(confidences, _RW, _RS)
        and keypoints[_RW][1] < keypoints[_RS][1]
    )
    return left_ok and right_ok


def _knee_asymmetry(angles):
    """Return difference between left and right knee angles."""
    left = angles.get("left_knee")
    right = angles.get("right_knee")
    if left is None or right is None:
        return 0
    return abs(left - right)


def classify_exercise(angles, keypoints, confidences, frame_height=480):
    """
    Determine which exercise is being performed.
    Returns exercise key string or None for standing/unknown.
    """
    avg_elbow = _avg_angle(angles, "left_elbow", "right_elbow")
    avg_knee = _avg_angle(angles, "left_knee", "right_knee")
    avg_shoulder = _avg_angle(angles, "left_shoulder", "right_shoulder")

    # 1. PUSH-UP: horizontal body + bent elbows
    if _is_body_horizontal(keypoints, confidences, frame_height):
        if avg_elbow is not None and avg_elbow < 150:
            return "push_up"

    # 2. LUNGE: upright, asymmetric knees, at least one bent
    knee_asym = _knee_asymmetry(angles)
    if knee_asym > LUNGE_ASYMMETRY_THRESHOLD:
        if avg_knee is not None and avg_knee < 155:
            return "lunge"

    # 3. SQUAT: upright, both knees bent symmetrically
    if avg_knee is not None and avg_knee < 160:
        if knee_asym <= LUNGE_ASYMMETRY_THRESHOLD:
            if avg_elbow is None or avg_elbow > 120:
                return "squat"

    # 4. SHOULDER PRESS: wrists above shoulders, knees straight
    if _wrists_above_shoulders(keypoints, confidences):
        if avg_shoulder is not None and avg_shoulder > 90:
            if avg_knee is None or avg_knee > 150:
                return "shoulder_press"

    # 5. BICEP CURL: elbows bent, wrists below shoulders, knees straight
    if avg_elbow is not None and avg_elbow < 130:
        if not _wrists_above_shoulders(keypoints, confidences):
            if avg_knee is None or avg_knee > 150:
                return "bicep_curl"

    return None


def get_primary_angle(exercise, angles):
    """
    Get the primary angle used for rep counting for a given exercise.
    Returns the averaged angle or None.
    """
    angle_map = {
        "bicep_curl": ("left_elbow", "right_elbow"),
        "squat": ("left_knee", "right_knee"),
        "shoulder_press": ("left_shoulder", "right_shoulder"),
        "lunge": ("left_knee", "right_knee"),
        "push_up": ("left_elbow", "right_elbow"),
    }
    if exercise is None or exercise not in angle_map:
        return None

    left_key, right_key = angle_map[exercise]
    return _avg_angle(angles, left_key, right_key)


def evaluate_form(exercise, angles, thresholds=None):
    """
    Evaluate form quality for the detected exercise.
    Returns (quality_str, feedback_str).
    quality_str is one of: "perfect", "good", "poor", "neutral"
    """
    if exercise is None:
        return "neutral", "Stand in front of the camera to begin"

    thresholds = thresholds or EXERCISE_THRESHOLDS
    thresh = thresholds.get(exercise)
    if thresh is None:
        return "neutral", "Performing exercise..."

    primary = get_primary_angle(exercise, angles)
    if primary is None:
        return "neutral", "Move so all joints are visible"

    feedback_map = EXERCISE_FEEDBACK.get(exercise, {})

    # For push-up and bicep curl: lower angle = deeper = better
    # For squat and lunge: lower knee angle = deeper = better
    # For shoulder press: higher angle = more extended = better
    if exercise == "shoulder_press":
        if primary >= thresh["good_angle"]:
            quality = "perfect" if primary >= thresh["up_angle"] - 10 else "good"
        elif primary >= thresh["poor_angle"]:
            quality = "good"
        else:
            quality = "poor"
    else:
        if primary <= thresh["down_angle"]:
            quality = "perfect"
        elif primary <= thresh["good_angle"]:
            quality = "good"
        else:
            quality = "poor"

    feedback = feedback_map.get(quality, "Keep going!")
    angle_info = f" ({primary:.0f}deg)"

    return quality, feedback + angle_info


def make_initial_state():
    """Create a fresh rep counting state."""
    return {"phase": "up", "reps": 0, "current_exercise": None}


def update_rep_state(state, exercise, angles):
    """
    Update the rep counting state machine. Returns a NEW state dict.
    Never mutates the input state.

    A rep is counted when the user goes from "up" to "down" and back to "up".
    """
    if exercise is None:
        return {**state, "current_exercise": None}

    primary = get_primary_angle(exercise, angles)
    if primary is None:
        return state

    thresh = EXERCISE_THRESHOLDS.get(exercise)
    if thresh is None:
        return state

    # Reset reps if exercise changed
    if state.get("current_exercise") != exercise:
        return {
            "phase": "up",
            "reps": 0,
            "current_exercise": exercise,
        }

    phase = state.get("phase", "up")
    reps = state.get("reps", 0)

    # Shoulder press: "down" is when angle is LOW (arms at sides),
    # "up" is when angle is HIGH (arms overhead)
    if exercise == "shoulder_press":
        if phase == "up" and primary <= thresh["down_angle"]:
            return {**state, "phase": "down"}
        if phase == "down" and primary >= thresh["up_angle"]:
            return {**state, "phase": "up", "reps": reps + 1}
    else:
        # For curl, squat, lunge, push-up: "down" is contracted (low angle)
        if phase == "up" and primary <= thresh["down_angle"]:
            return {**state, "phase": "down"}
        if phase == "down" and primary >= thresh["up_angle"]:
            return {**state, "phase": "up", "reps": reps + 1}

    return state
