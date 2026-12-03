"""Turn measured sign errors into deterministic correction instructions.

This module deliberately does not recalculate geometry.  The caller must first
normalize the hand and call :func:`compute_errors`; this module then applies
pose tolerances to that result.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from .normalize import load_ground_truth, normalize_payload
from .signage_err import FINGERS, compute_errors

# Suppress small pose-estimation differences. These are starting thresholds;
# tune them against labeled webcam samples before making accuracy claims.
PALM_ROLL_THRESHOLD_DEG = 35.0
PALM_TILT_THRESHOLD_DEG = 40.0
JOINT_THRESHOLD_DEG = 40.0
DISTANCE_THRESHOLD = 0.35
SPREAD_THRESHOLD_DEG = 30.0
MEAN_POSITION_THRESHOLD = 0.18
REACH_THRESHOLD = 0.25
# U reach and thumb gap are in palm lengths. The signed index/middle gap
# is in units of the spacing between those fingers' base knuckles.
U_RAISED_TOLERANCE = 0.45
U_FOLDED_TOLERANCE = 0.30
U_SPREAD_TOLERANCE = 0.55
U_CROSS_TOLERANCE = 0.20
U_THUMB_TOLERANCE = 0.55
# A dangling tip must clear both margins: toward the wrist (palm lengths)
# and outside the thumb's coverage at the distal knuckle (palm widths).
U_TUCK_DROP_TOLERANCE = 0.22
U_TUCK_SIDE_TOLERANCE = 0.05


def evaluate_feedback(
    payload: Mapping[str, Any],
    letter: str,
    ground_truth=None,
    *,
    sample_image_size=None,
    reference_image_size=None,
    user_world=None,
    ref_world=None,
    mirrored_view: bool = False,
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
            "handedness": reference_metadata.get("handedness"),
            "normalized_landmarks": ground_truth,
        }
    normalized = normalize_payload(
        payload,
        letter,
        ground_truth,
        sample_image_size=sample_image_size,
        reference_image_size=reference_image_size,
    )
    if user_world is None and ref_world is None:
        user_world = payload.get("world_landmarks") or None
        ref_world = ground_truth.get("world_landmarks") or None
    errors = compute_errors(
        normalized,
        ground_truth,
        user_world=user_world,
        ref_world=ref_world,
    )
    return {
        "normalized": normalized,
        "errors": errors,
        "feedback": build_feedback(errors, mirrored_view=mirrored_view),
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


def _palm_corrections(errors, mirrored_view):
    reliability = errors["meas_reliable"]
    if reliability.get("palm_flipped"):
        message = ("Turn your hand so your palm faces the camera." if "u_handshape" in errors
                   else "Turn your hand over so the other side faces the camera.")
        return [_correction("palm_orientation", message, 1.0, 1.0,
                            "meas_reliable.palm_flipped", priority=0)]

    corrections = []
    part = _measurement(errors, "palm_rot", "roll")
    roll = _number(part.get("user_minus_ref"), "palm_rot.roll.user_minus_ref")
    display_roll = _number(part.get("capture_user_minus_ref", roll), "palm_rot.roll.capture_user_minus_ref")
    if mirrored_view:
        display_roll = -display_roll
    if abs(roll) >= PALM_ROLL_THRESHOLD_DEG and part.get("confidence", 1.0) >= 0.5:
        corrections.append(_correction(
            "palm_roll",
            f"Turn your hand {_effort(roll, PALM_ROLL_THRESHOLD_DEG)} "
            f"{'counterclockwise' if display_roll > 0 else 'clockwise'}.",
            roll, PALM_ROLL_THRESHOLD_DEG, "palm_rot.roll", priority=1,
        ))

    for name, action in (("pitch", "Tip your knuckles"), ("yaw", "Turn the pinky side of your hand")):
        part = _measurement(errors, "palm_rot", name)
        value = _number(part.get("user_minus_ref"), f"palm_rot.{name}.user_minus_ref")
        confidence = _number(part.get("confidence", 1.0), f"palm_rot.{name}.confidence")
        if abs(value) >= PALM_TILT_THRESHOLD_DEG and confidence >= 0.5:
            direction = "away from" if value > 0 else "toward"
            corrections.append(_correction(
                f"palm_{name}", f"{action} {direction} the camera.",
                value, PALM_TILT_THRESHOLD_DEG, f"palm_rot.{name}", priority=1,
            ))
    return corrections


def _supported_bend(part):
    # When world and image landmarks are both available, require agreement
    # on the direction and some visible evidence of the bend in both.
    delta = part["user_minus_ref"]
    image_delta = part.get("image_user_minus_ref", delta)
    return (part["reliable"] and delta * image_delta > 0
            and abs(image_delta) >= JOINT_THRESHOLD_DEG / 2)


def _u_corrections(errors):
    """Grade the defining features of U. Folded fingers may rest at different depths."""
    shape = errors["u_handshape"]
    if shape is None:
        return [], False

    corrections = []
    can_assess = True
    raised_pair_ready = True
    folded_pair_ready = True
    for finger, reach in shape["reach"].items():
        raised = finger in ("INDEX", "MIDDLE")
        # A raised fingertip projects about one palm length beyond its base.
        # For a folded finger, only protrusion beyond the base matters.
        error = reach - 1.0 if raised else reach
        threshold = U_RAISED_TOLERANCE if raised else U_FOLDED_TOLERANCE
        name = _finger_name(finger)
        if (raised and error <= -threshold) or (not raised and error >= threshold):
            message = f"Lift and straighten your {name}." if raised else f"Fold your {name} into your palm."
            corrections.append(_correction("finger_extension", message, error, threshold,
                                           f"u_handshape.reach.{finger}", priority=2))
            if raised:
                raised_pair_ready = False
            else:
                folded_pair_ready = False
        elif raised:
            # Catch a hooked tip even if the finger still projects upward.
            for hinge in ("PIP", "DIP"):
                joint = f"{finger}_{hinge}"
                bend = _measurement(errors, "joint_angle", joint, "flexion")
                if not bend["reliable"]:
                    can_assess = False
                    raised_pair_ready = False
                elif bend["user_minus_ref"] >= JOINT_THRESHOLD_DEG and _supported_bend(bend):
                    corrections.append(_correction(
                        "joint_bend", f"Straighten your {name}.", bend["user_minus_ref"],
                        JOINT_THRESHOLD_DEG, f"joint_angle.{joint}.flexion", priority=2,
                    ))
                    raised_pair_ready = False
                    break

    if raised_pair_ready:
        gap = shape["index_middle_gap_ratio"]
        if gap is None:
            can_assess = False
        elif gap - 1.0 >= U_SPREAD_TOLERANCE:
            corrections.append(_correction(
                "finger_spacing", "Bring your index and middle fingers together.",
                gap - 1.0, U_SPREAD_TOLERANCE, "u_handshape.index_middle_gap_ratio", priority=2,
            ))
        elif gap <= -U_CROSS_TOLERANCE:
            corrections.append(_correction(
                "finger_spacing", "Uncross your index and middle fingers and hold them side by side.",
                gap, U_CROSS_TOLERANCE, "u_handshape.index_middle_gap_ratio", priority=2,
            ))
    if folded_pair_ready and shape["thumb_gap"] >= U_THUMB_TOLERANCE:
        corrections.append(_correction(
            "thumb_placement", "Rest your thumb across your folded fingers.", shape["thumb_gap"],
            U_THUMB_TOLERANCE, "u_handshape.thumb_gap", priority=3,
        ))
    elif folded_pair_ready:
        folded = shape.get("folded_fingers")
        if not folded:
            can_assess = False
        else:
            loose = [
                name for name in ("RING", "PINKY")
                if folded[name]["tip_below_thumb"] >= U_TUCK_DROP_TOLERANCE
                and folded[name]["knuckle_past_thumb"] >= U_TUCK_SIDE_TOLERANCE
            ]
            if loose:
                primary = max(loose, key=lambda name: folded[name]["tip_below_thumb"])
                fingers = " and ".join(_finger_name(name) for name in loose)
                cue = _correction(
                    "finger_tuck", f"Curl your {fingers} under your thumb.",
                    folded[primary]["tip_below_thumb"], U_TUCK_DROP_TOLERANCE,
                    f"u_handshape.folded_fingers.{primary}.tip_below_thumb", priority=2,
                )
                cue["fingers"] = loose
                corrections.append(cue)
    return corrections, can_assess


def _sideways_cue(name, part):
    # A signed difference by itself cannot tell whether to reduce a bend,
    # increase it, or reverse it. Older measurement packets can lack the angles.
    if "user_value" not in part or "ref_value" not in part:
        return None
    actual = _number(part["user_value"], "joint roll user_value")
    target = _number(part["ref_value"], "joint roll ref_value")
    if actual * target < 0 and abs(target) >= JOINT_THRESHOLD_DEG / 2:
        return f"Angle your {name} to the opposite side."
    if abs(actual) > abs(target):
        return f"Reduce the sideways bend in your {name}."
    return f"Bend your {name} a little farther to the side."


def _finger_corrections(errors):
    corrections = []
    can_assess = True
    reference_bends = {}
    for joint, measurement in errors.get("joint_angle", {}).items():
        if not isinstance(measurement, Mapping):
            raise ValueError(f"Invalid joint measurement: {joint}.")
        finger, knuckle = joint.split("_")
        name = _finger_name(finger)
        if "flexion" in measurement:
            # At a finger's base the angle also includes sideways spread.
            # Only the hinges let us infer an unambiguous curl or straighten.
            if knuckle not in ("PIP", "DIP", "IP"):
                continue
            part = measurement["flexion"]
            if knuckle == "PIP":
                reference_bends[finger] = part["ref_value"]
            value = _number(part.get("user_minus_ref"), f"joint_angle.{joint}.flexion")
            if abs(value) >= JOINT_THRESHOLD_DEG and _supported_bend(part):
                location = "near the tip" if knuckle in ("DIP", "IP") else "at the middle knuckle"
                action = "Straighten" if value > 0 else "Curl"
                corrections.append(_correction(
                    "joint_bend", f"{action} your {name} {location}.", value,
                    JOINT_THRESHOLD_DEG, f"joint_angle.{joint}.flexion", priority=2,
                ))
        else:
            # Older saved measurements only describe the image-plane and depth bends.
            for axis in ("roll", "pitch"):
                part = _measurement(errors, "joint_angle", joint, axis)
                value = _number(part.get("user_minus_ref"), f"joint_angle.{joint}.{axis}")
                if axis == "roll":
                    value = (value + 180.0) % 360.0 - 180.0
                if abs(value) < JOINT_THRESHOLD_DEG or part.get("confidence", 1.0) < 0.5:
                    continue
                if axis == "roll":
                    message = _sideways_cue(name, part)
                    if message is None:
                        can_assess = False
                        continue
                else:
                    amount = _effort(value, JOINT_THRESHOLD_DEG)
                    direction = "away from" if value > 0 else "toward"
                    message = f"Move your {name} {amount} {direction} the camera."
                corrections.append(_correction("joint_bend", message, value, JOINT_THRESHOLD_DEG,
                                               f"joint_angle.{joint}.{axis}", priority=2))

    for finger, part in errors.get("finger_reach", {}).items():
        value = part["user_minus_ref"]
        tip_offset = _measurement(errors, "landmark_pos_err", f"{finger}_TIP")["dist_from_ref"]
        if abs(value) >= REACH_THRESHOLD and tip_offset >= REACH_THRESHOLD:
            name = _finger_name(finger)
            message = (f"Extend your {name} farther." if value < 0
                       else f"Draw the tip of your {name} closer to its base.")
            corrections.append(_correction("finger_extension", message, value, REACH_THRESHOLD,
                                           f"finger_reach.{finger}", priority=2))

    # A gap between a straight and a folded finger mostly measures the fold.
    # Give the bend or reach cue instead of telling the learner to spread them.
    for group in ("fingertip_dist_err", "thumb_joint_dist_err", "finger_spread_angle_err"):
        for pair, part in _measurement(errors, group).items():
            value = _number(part.get("user_minus_ref"), f"{group}.{pair}.user_minus_ref")
            is_spread = group == "finger_spread_angle_err"
            threshold = SPREAD_THRESHOLD_DEG if is_spread else DISTANCE_THRESHOLD
            if abs(value) < threshold or not part.get("reliable", True):
                continue
            if group == "thumb_joint_dist_err":
                _, _, finger, joint = pair.split("_")
                target = "base" if joint == "MCP" else "middle knuckle"
                direction = "closer to" if value > 0 else "farther from"
                message = f"Move your thumb tip {direction} the {target} of your {_finger_name(finger)}."
                kind = "thumb_placement"
            else:
                first, second = pair.split("_")
                if first in reference_bends and second in reference_bends:
                    bends = (reference_bends[first], reference_bends[second])
                    if min(bends) < 35.0 and max(bends) > 65.0:
                        continue
                direction = "closer together" if value > 0 else "farther apart"
                message = f"Move your {_pair_name(pair)} {direction}."
                kind = "finger_spread" if is_spread else "finger_spacing"
            corrections.append(_correction(kind, message, value, threshold, f"{group}.{pair}", priority=3))
    return corrections, can_assess


def build_feedback(
    errors: Mapping[str, Any],
    *,
    max_corrections: int = 3,
    mirrored_view: bool = False,
) -> dict[str, Any]:
    """Return actionable corrections, a good match, or a request for a clearer view."""
    if not isinstance(errors, Mapping):
        raise ValueError("errors must be an object.")
    if isinstance(max_corrections, bool) or not isinstance(max_corrections, int) or max_corrections < 1:
        raise ValueError("max_corrections must be a positive integer.")

    reliability = _measurement(errors, "meas_reliable")
    corrections = _palm_corrections(errors, mirrored_view)
    can_assess = (not reliability.get("palm_flipped") and reliability.get("joint_angle_ok") is True
                  and reliability.get("bone_angle_ok") is True)
    if can_assess:
        if "u_handshape" in errors:
            shape_cues, can_assess = _u_corrections(errors)
            corrections.extend(shape_cues)
        else:
            finger_cues, can_assess = _finger_corrections(errors)
            corrections.extend(finger_cues)
            mean = _measurement(errors, "landmark_pos_err", "MEAN").get("dist_from_ref")
            can_assess = _number(mean, "landmark_pos_err.MEAN") < MEAN_POSITION_THRESHOLD and can_assess

    selected = []
    used_fingers = set()
    for cue in sorted(corrections, key=lambda c: (c["priority"], -c["score"], c["measurement"])):
        # A joint, the fingertip gap and reach can all flag the same finger.
        # Give one instruction for it before suggesting an independent change.
        fingers = FINGERS.keys() & cue["measurement"].upper().replace(".", "_").split("_")
        fingers.update(cue.get("fingers", ()))
        if fingers & used_fingers:
            continue
        used_fingers.update(fingers)
        selected.append(cue)
        if len(selected) == max_corrections:
            break

    if selected:
        return {"status": "needs_correction", "corrections": selected,
                "lines": [cue["message"] for cue in selected]}
    if not can_assess:
        return {"status": "retry", "corrections": [],
                "lines": ["Keep your whole hand and wrist in the frame and hold still for a moment."]}
    message = ("Good U. Your index and middle fingers are up and together." if "u_handshape" in errors
               else "Good match. Hold this hand position.")
    return {"status": "correct", "corrections": [], "lines": [message]}
