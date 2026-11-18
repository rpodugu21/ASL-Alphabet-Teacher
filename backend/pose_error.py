"""Compare normalized user landmarks with a letter's ground-truth landmarks.

Input is the output of normalize.py (step 3b): the user's 21 landmarks after
translation, uniform scaling, and mirroring into the ground truth's coordinate
frame. Three error measures are reported, each overall and per finger:

1. euclidean: distance between corresponding landmarks, in reference palm
   lengths (wrist -> middle MCP), the same unit normalize.py uses.
2. cosine: cosine similarity between corresponding bone directions
   (1 = same direction, 0 = perpendicular, -1 = opposite).
3. weighted: joint-angle differences combined with fingertip distance ratios.
   Neither depends on hand position, size, or in-plane rotation.

Signed per-joint and per-pair differences are included so the feedback step
can tell which way to correct: a positive angle difference means the user's
joint is more bent than the reference, and a positive distance difference
means the two fingertips are farther apart. No pass/fail thresholds are chosen
here; calibrate them on labeled correct and incorrect examples.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


LANDMARK_COUNT = 21
AXES = ("x", "y", "z")
FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
JOINT_NAMES = {
    "thumb": ("CMC", "MCP", "IP"),
    "index": ("MCP", "PIP", "DIP"),
    "middle": ("MCP", "PIP", "DIP"),
    "ring": ("MCP", "PIP", "DIP"),
    "pinky": ("MCP", "PIP", "DIP"),
}
TIP_FINGER = {ids[-1]: name for name, ids in FINGERS.items()}
# Thumb tip to each fingertip (contact and thumb placement), then neighbouring
# fingertips (spread).
TIP_PAIRS = ((4, 8), (4, 12), (4, 16), (4, 20), (8, 12), (12, 16), (16, 20))
DEFAULT_WEIGHTS = {"angle": 0.5, "distance": 0.5}


def _points(landmarks, factors) -> list[tuple[float, float, float]]:
    if isinstance(landmarks, Mapping):
        landmarks = landmarks.get("normalized_landmarks") or landmarks.get("landmarks")
    if (
        not isinstance(landmarks, Sequence)
        or isinstance(landmarks, (str, bytes))
        or len(landmarks) != LANDMARK_COUNT
    ):
        raise ValueError("Expected exactly 21 landmark objects.")
    if any("id" in point for point in landmarks):
        landmarks = sorted(landmarks, key=lambda point: point["id"])
    return [
        tuple(float(point[axis]) * factor for axis, factor in zip(AXES, factors))
        for point in landmarks
    ]


def _vector(points, start: int, end: int) -> tuple[float, float, float]:
    return tuple(points[end][axis] - points[start][axis] for axis in range(3))


def _cosine(u, v) -> float:
    length = max(math.hypot(*u) * math.hypot(*v), 1e-12)
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(u, v)) / length))


def _bones(ids) -> list[tuple[int, int]]:
    chain = (0, *ids)
    return list(zip(chain, chain[1:]))


def _bend_angle(points, previous: int, joint: int, following: int) -> float:
    """Degrees between the bone into a joint and the bone out of it (0 = straight)."""
    incoming = _vector(points, previous, joint)
    outgoing = _vector(points, joint, following)
    return math.degrees(math.acos(_cosine(incoming, outgoing)))


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def compute_errors(
    normalized,
    ground_truth,
    *,
    axis_factors=None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return euclidean, cosine, and weighted errors between two hands.

    ``normalized`` is a normalize_payload() result or a list of 21 landmarks in
    the ground truth's coordinate frame; ``ground_truth`` is a ground-truth
    payload or landmark list. Axis factors default to the normalization
    metadata's reference_axis_factors, so image landmarks use equal x/y units.
    """
    if axis_factors is None and isinstance(normalized, Mapping):
        axis_factors = normalized.get("normalization", {}).get("reference_axis_factors")
    factors = tuple(axis_factors) if axis_factors else (1.0, 1.0, 1.0)
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    user = _points(normalized, factors)
    reference = _points(ground_truth, factors)
    user_palm = math.dist(user[0], user[9])
    reference_palm = math.dist(reference[0], reference[9])
    if min(user_palm, reference_palm) <= 1e-8:
        raise ValueError("Palm size is zero or too small to compare.")

    # 1. Euclidean distance per landmark
    landmark_errors = [
        math.dist(user[i], reference[i]) / reference_palm for i in range(LANDMARK_COUNT)
    ]

    # 2. Cosine similarity per bone
    bones = {
        finger: [
            {
                "bone": [start, end],
                "similarity": _cosine(
                    _vector(user, start, end), _vector(reference, start, end)
                ),
            }
            for start, end in _bones(ids)
        ]
        for finger, ids in FINGERS.items()
    }

    # 3. Joint angles and fingertip distance ratios
    joint_angles = {}
    for finger, ids in FINGERS.items():
        chain = (0, *ids)
        joints = []
        for position, name in enumerate(JOINT_NAMES[finger], start=1):
            previous, joint, following = chain[position - 1 : position + 2]
            user_angle = _bend_angle(user, previous, joint, following)
            reference_angle = _bend_angle(reference, previous, joint, following)
            joints.append({
                "joint": name,
                "landmark": joint,
                "user": user_angle,
                "reference": reference_angle,
                "difference": user_angle - reference_angle,
            })
        joint_angles[finger] = joints

    tip_distances = []
    for a, b in TIP_PAIRS:
        user_ratio = math.dist(user[a], user[b]) / user_palm
        reference_ratio = math.dist(reference[a], reference[b]) / reference_palm
        tip_distances.append({
            "pair": [a, b],
            "fingers": [TIP_FINGER[a], TIP_FINGER[b]],
            "user": user_ratio,
            "reference": reference_ratio,
            "difference": user_ratio - reference_ratio,
        })

    def weighted(angle_error: float, distance_error: float) -> dict[str, float]:
        return {
            "angle_error": angle_error,
            "distance_error": distance_error,
            "error": weights["angle"] * angle_error + weights["distance"] * distance_error,
        }

    # Angles are scaled to 0-1 by dividing by 180 degrees; distances are
    # already in palm lengths.
    all_joints = [joint for joints in joint_angles.values() for joint in joints]
    weighted_per_finger = {
        finger: weighted(
            _mean(abs(joint["difference"]) / 180 for joint in joint_angles[finger]),
            _mean(abs(pair["difference"]) for pair in tip_distances if finger in pair["fingers"]),
        )
        for finger in FINGERS
    }

    return {
        "euclidean": {
            "units": "reference_palm_lengths",
            "mean_error": _mean(landmark_errors),
            "per_finger": {
                finger: _mean(landmark_errors[i] for i in ids)
                for finger, ids in FINGERS.items()
            },
            "per_landmark": landmark_errors,
        },
        "cosine": {
            "mean_similarity": _mean(
                bone["similarity"] for finger_bones in bones.values() for bone in finger_bones
            ),
            "per_finger": {
                finger: _mean(bone["similarity"] for bone in finger_bones)
                for finger, finger_bones in bones.items()
            },
            "per_bone": bones,
        },
        "weighted": {
            **weighted(
                _mean(abs(joint["difference"]) / 180 for joint in all_joints),
                _mean(abs(pair["difference"]) for pair in tip_distances),
            ),
            "weights": weights,
            "per_finger": weighted_per_finger,
            "joint_angles": joint_angles,
            "tip_distances": tip_distances,
        },
    }
