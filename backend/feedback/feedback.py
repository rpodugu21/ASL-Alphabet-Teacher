"""Turn measured sign errors into deterministic correction instructions.

This module deliberately does not recalculate geometry.  The caller must first
normalize the hand and call :func:`compute_errors`; this module then applies
ordered, calibrated thresholds to that result.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from .normalize import load_ground_truth, normalize_payload
from .signage_err import compute_errors

# Suppress small pose-estimation differences. These are starting thresholds;
# tune them against labeled webcam samples before making accuracy claims.
PALM_ROLL_THRESHOLD_DEG = 35.0
PALM_TILT_THRESHOLD_DEG = 40.0
JOINT_THRESHOLD_DEG = 40.0
DISTANCE_THRESHOLD = 0.35
SPREAD_THRESHOLD_DEG = 30.0
MEAN_POSITION_THRESHOLD = 0.18


def evaluate_feedback(
    payload: Mapping[str, Any],
    letter: str,
    ground_truth=None,
    *,
    sample_image_size=None,
    reference_image_size=None,
    user_world=None,
    ref_world=None,
) -> dict[str, Any]:
    """Run the complete feedback pipeline for one captured hand.

    The returned object contains the normalized measurements and the
    deterministic correction output.  Keeping this orchestration here prevents
    API callers from accidentally calculating errors against unnormalized
    landmarks.
    """
    if ground_truth is None:
        ground_truth = load_ground_truth(letter)
    elif not isinstance(ground_truth, Mapping):
        # A pre-classified sample often stores source_ground_truth as only a
        # landmark list. Recover the reference metadata so handedness is not
        # silently discarded during normalization.
        reference_metadata = load_ground_truth(letter)
        ground_truth = {
            **reference_metadata,
            "normalized_landmarks": ground_truth,
        }
    normalized = normalize_payload(
        payload,
        letter,
        ground_truth,
        sample_image_size=sample_image_size,
        reference_image_size=reference_image_size,
    )
    errors = compute_errors(
        normalized,
        ground_truth,
        user_world=user_world,
        ref_world=ref_world,
    )
    return {
        "normalized": normalized,
        "errors": errors,
        "feedback": build_feedback(errors),
    }


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number.")
    return value


def _measurement(errors: Mapping[str, Any], *path: str) -> Mapping[str, Any]:
    value: Any = errors
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(f"Missing error measurement: {'.'.join(path)}.")
        value = value[key]
    if not isinstance(value, Mapping):
        raise ValueError(f"Error measurement is not an object: {'.'.join(path)}.")
    return value


def _correction(
    correction_type: str,
    message: str,
    magnitude: float,
    threshold: float,
    measurement: str,
    *,
    priority: int,
) -> dict[str, Any]:
    return {
        "type": correction_type,
        "priority": priority,
        "score": round(abs(magnitude) / threshold, 4),
        "measurement": measurement,
        "error": round(magnitude, 4),
        "message": message,
    }


def _effort(magnitude: float, threshold: float) -> str:
    ratio = abs(magnitude) / threshold
    if ratio < 1.5:
        return "a little"
    if ratio < 2.5:
        return "noticeably"
    return "a lot"


def _finger_name(name: str) -> str:
    return {
        "THUMB": "thumb",
        "INDEX": "index finger",
        "MIDDLE": "middle finger",
        "RING": "ring finger",
        "PINKY": "pinky",
    }.get(name, name.lower().replace("_", " "))


def _pair_name(name: str) -> str:
    return " and ".join(_finger_name(part) for part in name.split("_"))


def _joint_finger(name: str) -> str:
    return _finger_name(name.split("_", 1)[0])


def build_feedback(
    errors: Mapping[str, Any],
    *,
    max_corrections: int = 3,
) -> dict[str, Any]:
    """Choose the highest-priority deterministic corrections.

    Palm orientation is always evaluated before finger shape.  When the palm
    makes finger measurements unreliable, only palm corrections are returned.
    """
    if not isinstance(errors, Mapping):
        raise ValueError("errors must be an object.")
    if isinstance(max_corrections, bool) or not isinstance(max_corrections, int):
        raise ValueError("max_corrections must be a positive integer.")
    if max_corrections < 1:
        raise ValueError("max_corrections must be a positive integer.")

    reliability = errors.get("meas_reliable")
    if not isinstance(reliability, Mapping):
        raise ValueError("Missing error measurement: meas_reliable.")
    palm = errors.get("palm_rot")
    if not isinstance(palm, Mapping):
        raise ValueError("Missing error measurement: palm_rot.")

    corrections: list[dict[str, Any]] = []

    if reliability.get("palm_flipped"):
        corrections.append(_correction(
            "palm_orientation",
            "Turn your palm to match the example's orientation.",
            1.0, 1.0, "meas_reliable.palm_flipped", priority=0,
        ))

    roll = _number(_measurement(errors, "palm_rot", "roll").get("user_minus_ref"),
                   "palm_rot.roll.user_minus_ref")
    if abs(roll) >= PALM_ROLL_THRESHOLD_DEG:
        corrections.append(_correction(
            "palm_roll",
            f"Turn your hand {_effort(roll, PALM_ROLL_THRESHOLD_DEG)} "
            f"{'counterclockwise' if roll > 0 else 'clockwise'}.",
            roll, PALM_ROLL_THRESHOLD_DEG, "palm_rot.roll",
            priority=1,
        ))

    for name, positive, negative in (
        ("pitch", "away from the camera", "toward the camera"),
        ("yaw", "so the pinky side moves away from the camera",
         "so the pinky side moves toward the camera"),
    ):
        measurement = _measurement(errors, "palm_rot", name)
        value = _number(measurement.get("user_minus_ref"),
                        f"palm_rot.{name}.user_minus_ref")
        confidence = _number(measurement.get("confidence", 1.0),
                             f"palm_rot.{name}.confidence")
        if abs(value) >= PALM_TILT_THRESHOLD_DEG and confidence >= 0.5:
            corrections.append(_correction(
                f"palm_{name}",
                f"Tilt your palm {_effort(value, PALM_TILT_THRESHOLD_DEG)} "
                f"{positive if value > 0 else negative}.",
                value, PALM_TILT_THRESHOLD_DEG, f"palm_rot.{name}",
                priority=1,
            ))

    finger_measurements_allowed = (
        reliability.get("joint_angle_ok") is True
        and reliability.get("bone_angle_ok") is True
    )
    if finger_measurements_allowed:
        for joint, measurement in errors.get("joint_angle", {}).items():
            if not isinstance(measurement, Mapping):
                raise ValueError(f"Invalid joint measurement: {joint}.")
            for axis, positive, negative in (
                ("roll", "sideways", "sideways"),
                ("pitch", "away from the camera", "toward the camera"),
            ):
                part = measurement.get(axis)
                if not isinstance(part, Mapping):
                    raise ValueError(f"Invalid joint measurement: {joint}.{axis}.")
                value = _number(part.get("user_minus_ref"),
                                f"joint_angle.{joint}.{axis}.user_minus_ref")
                confidence = _number(part.get("confidence", 1.0),
                                     f"joint_angle.{joint}.{axis}.confidence")
                if abs(value) >= JOINT_THRESHOLD_DEG and (
                    axis == "roll" or confidence >= 0.5
                ):
                    corrections.append(_correction(
                        "joint_bend",
                        (
                            f"Adjust the sideways bend in your {_joint_finger(joint)} "
                            f"{_effort(value, JOINT_THRESHOLD_DEG)} to match the example."
                            if axis == "roll"
                            else f"Move your {_joint_finger(joint)} "
                            f"{_effort(value, JOINT_THRESHOLD_DEG)} "
                            f"{positive if value > 0 else negative}."
                        ),
                        value, JOINT_THRESHOLD_DEG,
                        f"joint_angle.{joint}.{axis}", priority=2,
                    ))

        for group, measurements in (
            ("fingertip_dist_err", errors.get("fingertip_dist_err")),
            ("thumb_joint_dist_err", errors.get("thumb_joint_dist_err")),
        ):
            if not isinstance(measurements, Mapping):
                raise ValueError(f"Missing error measurement: {group}.")
            for name, measurement in measurements.items():
                value = _number(
                    _measurement(errors, group, name).get("user_minus_ref"),
                    f"{group}.{name}.user_minus_ref",
                )
                if abs(value) >= DISTANCE_THRESHOLD:
                    action = "closer together" if value > 0 else "farther apart"
                    corrections.append(_correction(
                        "finger_spacing",
                        f"Move your {_pair_name(name)} "
                        f"{_effort(value, DISTANCE_THRESHOLD)} {action}.",
                        value, DISTANCE_THRESHOLD, f"{group}.{name}", priority=3,
                    ))

        spreads = errors.get("finger_spread_angle_err")
        if not isinstance(spreads, Mapping):
            raise ValueError("Missing error measurement: finger_spread_angle_err.")
        for name, measurement in spreads.items():
            value = _number(
                _measurement(errors, "finger_spread_angle_err", name).get("user_minus_ref"),
                f"finger_spread_angle_err.{name}.user_minus_ref",
            )
            if abs(value) >= SPREAD_THRESHOLD_DEG:
                corrections.append(_correction(
                    "finger_spread",
                    f"Move your {_pair_name(name)} "
                    f"{_effort(value, SPREAD_THRESHOLD_DEG)} "
                    + ("closer together." if value > 0 else "farther apart."),
                    value, SPREAD_THRESHOLD_DEG,
                    f"finger_spread_angle_err.{name}", priority=3,
                ))

    mean_position = _number(
        _measurement(errors, "landmark_pos_err", "MEAN").get("dist_from_ref"),
        "landmark_pos_err.MEAN.dist_from_ref",
    )
    if mean_position >= MEAN_POSITION_THRESHOLD:
        corrections.append(_correction(
            "overall_hand_shape",
            f"Adjust your hand shape {_effort(mean_position, MEAN_POSITION_THRESHOLD)} "
            "to better match the example.",
            mean_position, MEAN_POSITION_THRESHOLD,
            "landmark_pos_err.MEAN", priority=4,
        ))

    corrections.sort(key=lambda item: (item["priority"], -item["score"], item["type"]))
    selected = corrections[:max_corrections]
    return {
        "status": "needs_correction" if selected else "correct",
        "corrections": selected,
        "lines": [item["message"] for item in selected]
        or ["Perfect! Hold this hand position."],
    }