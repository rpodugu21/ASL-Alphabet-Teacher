"""Signage error: how a user's hand differs from a letter's ground-truth hand.

Pipeline position (step 3c)
---------------------------
    3a. Classification picks the letter -> its ground-truth landmarks (David).
    3b. normalize.py moves, uniformly scales, and (if the left/right labels
        differ) mirrors the user's landmarks into the ground truth's frame (David).
    3c. THIS FILE measures every difference between the two hands.
    3d. The feedback step reads these measurements and writes advice.

Nothing here runs on its own or reads files. The feedback step calls:

    from signage_err import compute_errors
    errors = compute_errors(user_landmarks, ref_landmarks)

and gets back a plain dict that can go straight into json.dumps().

Inputs
------
user_landmarks : the user's 21 MediaPipe landmarks AFTER normalize.py
                 (a normalize_payload() result, or a list of {x, y, z}).
ref_landmarks  : the classified letter's 21 ground-truth landmarks
                 (a ground_truth_<LETTER>.json payload, or a list).
user_world / ref_world : optional MediaPipe world_landmarks (meters). When
                 given they are used for every depth (z) measurement, because
                 their x, y and z share one unit.

Coordinate conventions (MediaPipe)
----------------------------------
x : left -> right on the screen      y : top -> bottom on the screen
z : depth. NEGATIVE z = closer to the camera.
Directions such as "clockwise" are as seen in the saved, unmirrored photo.
The live preview is mirrored, so the user sees the opposite rotation there.

Rotation vocabulary (used for the palm, joints, and bones)
----------------------------------------------------------
roll  : rotation ACROSS the flat image, like a clock hand on the screen.
        Nothing moves closer or farther. Uses x, y only -> reliable.
pitch : rotation TOWARD or AWAY from the camera, like a nod.
        Uses z, which MediaPipe estimates from one photo -> less reliable.
yaw   : twisting around the forearm, like turning a doorknob; the camera sees
        more of the palm's edge or back. Only measured for the palm, because a
        single bone (two points) cannot show twisting.

Units
-----
deg            : degrees.
palm_len_ratio : a distance divided by palm length (WRIST -> MIDDLE_MCP, the
                 same length normalize.py scales by). Using a ratio means hand
                 size and distance from the camera do not matter, only shape.
                 0.25 = a quarter of a palm length.

Fields inside every measurement
-------------------------------
landmark_ids   : MediaPipe landmark indices the measurement uses.
user_value     : the measurement on the user's hand.
ref_value      : the same measurement on the ground-truth hand.
user_minus_ref : the error, always user_value - ref_value; its sign says
                 which way the user is off (see "conventions" in the output).
user_vs_ref    : the same error as a short phrase, e.g. "fingertips 0.40 palm
                 lengths closer together than ref". Built only from the sign
                 and size of user_minus_ref; removed when include_labels=False.
confidence     : 0-1, only on depth-based (pitch / yaw) values and the palm
                 roll fit. It is the agreement between two independent
                 estimates of the same quantity (see each section). 1 = they
                 agree, 0 = they disagree by 90 degrees or more.

Sections in the output
----------------------
palm_rot                : roll, pitch, yaw of the whole palm.
joint_angle             : roll and pitch bend at each of the 15 joints.
bone_angle_err          : how far each of the 20 bones must rotate to point
                          like the ground-truth bone.
fingertip_dist_err      : gaps between fingertips (contact, closed circles).
thumb_joint_dist_err    : where the thumb tip rests on the index/middle finger.
finger_spread_angle_err : fanning between neighbouring fingers.
finger_reach            : base-to-tip distance in palm lengths.
u_handshape              : visible features of U, when U is the target.
landmark_pos_err        : leftover distance of every landmark from the ref.
meas_reliable           : whether the finger sections can be trusted.

No pass/fail thresholds are applied here (except the two placeholder flags in
meas_reliable). Deciding which errors are big enough to mention belongs to the
feedback step and is calibrated on labeled examples.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


AXES = ("x", "y", "z")

# MediaPipe hand landmark names (HandLandmark enum) with "_FINGER" dropped.
LANDMARK_NAMES = (
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
)
LANDMARK_COUNT = len(LANDMARK_NAMES)
FINGERS = {
    "THUMB": (1, 2, 3, 4),
    "INDEX": (5, 6, 7, 8),
    "MIDDLE": (9, 10, 11, 12),
    "RING": (13, 14, 15, 16),
    "PINKY": (17, 18, 19, 20),
}
# Wrist plus the four finger bases: the near-rigid part of the hand that does
# not move when fingers bend. Used to fit the palm's roll.
PALM_IDS = (0, 5, 9, 13, 17)
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17


def _short(index: int) -> str:
    """'INDEX_PIP' -> 'PIP' (joint part of a landmark name)."""
    return LANDMARK_NAMES[index].split("_", 1)[1]


# Each joint: (previous landmark, joint, next landmark). The joint's bend is
# the turn from the bone coming in to the bone going out.
JOINTS: dict[str, tuple[int, int, int]] = {}
# Each bone: (start landmark, end landmark), named "START_END".
BONES: dict[str, tuple[int, int]] = {}
for _finger, _ids in FINGERS.items():
    _chain = (WRIST, *_ids)
    for _i in range(1, 4):
        JOINTS[LANDMARK_NAMES[_chain[_i]]] = (_chain[_i - 1], _chain[_i], _chain[_i + 1])
    BONES[f"WRIST_{LANDMARK_NAMES[_ids[0]]}"] = (WRIST, _ids[0])
    for _a, _b in zip(_ids, _ids[1:]):
        BONES[f"{_finger}_{_short(_a)}_{_short(_b)}"] = (_a, _b)

# Thumb tip to every fingertip (contact, e.g. O and F), then neighbouring
# fingertips (fingers held together vs. apart).
FINGERTIP_PAIRS = {
    "THUMB_INDEX": (4, 8), "THUMB_MIDDLE": (4, 12),
    "THUMB_RING": (4, 16), "THUMB_PINKY": (4, 20),
    "INDEX_MIDDLE": (8, 12), "MIDDLE_RING": (12, 16), "RING_PINKY": (16, 20),
}
# Where the thumb tip rests: separates A, S, T, M, N, which differ mainly in
# thumb placement against the index and middle fingers.
THUMB_JOINT_PAIRS = {
    "THUMB_TIP_INDEX_MCP": (4, 5),
    "THUMB_TIP_INDEX_PIP": (4, 6),
    "THUMB_TIP_MIDDLE_PIP": (4, 10),
}
# Base bones (MCP -> PIP) of neighbouring fingers. Base bones are used so the
# spread is not changed by curling the rest of the finger.
SPREAD_PAIRS = {
    "INDEX_MIDDLE": ((5, 6), (9, 10)),
    "MIDDLE_RING": ((9, 10), (13, 14)),
    "RING_PINKY": ((13, 14), (17, 18)),
}

# Placeholder limits for meas_reliable. Beyond these, the palm is tipped or
# twisted enough that on-screen finger measurements are distorted. To be
# calibrated on the natural variation of correct signs.
LARGE_PITCH_DEG = 30.0
LARGE_YAW_DEG = 30.0

# Sign meaning of user_minus_ref in each section, also returned in the output
# so numbers-only callers (include_labels=False) can interpret them.
CONVENTIONS = {
    "user_minus_ref": "user_value - ref_value",
    "roll": "positive = user turned more clockwise on screen than ref",
    "pitch": "positive = user tipped/bent more toward the camera than ref",
    "yaw": "positive = user's pinky side twisted more toward the camera than ref",
    "len_ratio": "positive = bone looks longer on screen than ref",
    "fingertip_dist_err": "positive = fingertips farther apart than ref",
    "thumb_joint_dist_err": "positive = thumb tip farther from the joint than ref",
    "finger_spread_angle_err": "positive = fingers spread wider apart than ref "
                               "(values: positive = angled apart, negative = angled together/crossed)",
    "landmark_pos_err": "distance only (no sign), in palm_len_ratio",
}


# --------------------------------------------------------------------------
# Small geometry helpers
# --------------------------------------------------------------------------

def _points(landmarks, factors, keys) -> list[tuple[float, float, float]]:
    """21 (x, y, z) tuples from a payload or list, sorted by id if present."""
    if isinstance(landmarks, Mapping):
        for key in keys:
            if key in landmarks:
                landmarks = landmarks[key]
                break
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


def _vec(points, start: int, end: int) -> tuple[float, float, float]:
    return tuple(points[end][axis] - points[start][axis] for axis in range(3))


def _len2(v) -> float:
    """Length on the screen (x, y only)."""
    return math.hypot(v[0], v[1])


def _len3(v) -> float:
    return math.hypot(v[0], v[1], v[2])


def _turn(u, v) -> float:
    """Signed on-screen angle (deg) from direction u to direction v.

    Image y points down, so a positive angle is clockwise on the screen.
    """
    cross = u[0] * v[1] - u[1] * v[0]
    dot = u[0] * v[0] + u[1] * v[1]
    return math.degrees(math.atan2(cross, dot))


def _angle3(u, v) -> float:
    """Unsigned 3D angle (deg) between two directions, from the dot product."""
    length = max(_len3(u) * _len3(v), 1e-12)
    cosine = sum(a * b for a, b in zip(u, v)) / length
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _u_handshape(points, palm_length):
    """Measure U in the palm's image plane after aspect and handedness correction."""
    palm = _vec(points, WRIST, MIDDLE_MCP)
    length = _len2(palm)
    if length < 0.4 * palm_length:
        return None  # the wrist-to-knuckle axis points nearly into the camera

    reach = {}
    for name, (base, _, _, tip) in FINGERS.items():
        if name != "THUMB":
            dx, dy, _ = _vec(points, base, tip)
            reach[name] = _r((dx * palm[0] + dy * palm[1]) / length**2)

    # Measure side-to-side separation, ignoring the middle finger's extra
    # length. Divide by the same two fingers' knuckle spacing. Crossing
    # reverses their order and produces a negative ratio on either hand.
    index, middle = _vec(points, 5, 8), _vec(points, 9, 12)
    dx, dy = index[0] + middle[0], index[1] + middle[1]
    bases, tips = _vec(points, 5, 9), _vec(points, 8, 12)
    base_cross = dx * bases[1] - dy * bases[0]
    gap_ratio = None
    if abs(base_cross) > 0.08 * length * max(math.hypot(dx, dy), 1e-8):
        gap_ratio = _r((dx * tips[1] - dy * tips[0]) / base_cross)

    # Check the two folded fingers separately. A thumb near a ring knuckle
    # can still leave both fingertips hanging below it. Use palm-relative
    # axes so the measurements survive camera roll and either signing hand.
    width = _vec(points, INDEX_MCP, PINKY_MCP)
    width_cross = palm[0] * width[1] - palm[1] * width[0]
    folded_fingers = {}
    if abs(width_cross) > 0.20 * length**2:  # enough visible palm width
        for name in ("RING", "PINKY"):
            _, _, distal_knuckle, tip = FINGERS[name]
            to_thumb = _vec(points, tip, 4)
            to_knuckle = _vec(points, 4, distal_knuckle)
            folded_fingers[name] = {
                "tip_below_thumb": _r((to_thumb[0] * palm[0] + to_thumb[1] * palm[1]) / length**2),
                "knuckle_past_thumb": _r((palm[0] * to_knuckle[1] - palm[1] * to_knuckle[0]) / width_cross),
            }
    thumb_gap = min(_len2(_vec(points, 4, i)) for i in (*FINGERS["RING"], *FINGERS["PINKY"]))
    return {"reach": reach, "index_middle_gap_ratio": gap_ratio,
            "thumb_gap": _r(thumb_gap / length), "folded_fingers": folded_fingers}


def _tilt(v) -> float:
    """How far a bone tips out of the screen (deg); positive = its end is
    closer to the camera. atan2(depth change, on-screen length)."""
    return math.degrees(math.atan2(-v[2], _len2(v)))


def _implied_tilt(cos_value: float) -> float:
    """Tilt (deg) implied by on-screen shortening: a bone tipped by t looks
    cos(t) times its full length on screen."""
    return math.degrees(math.acos(max(0.0, min(1.0, cos_value))))


def _agreement(depth_deg: float, shape_deg: float) -> float:
    """Confidence 0-1: how closely the depth-based and the 2D-shape-based
    tilt sizes agree. Off by 90 deg or more -> 0."""
    return max(0.0, 1.0 - abs(abs(depth_deg) - abs(shape_deg)) / 90.0)


def _centroid2(points, ids) -> tuple[float, float]:
    return (
        sum(points[i][0] for i in ids) / len(ids),
        sum(points[i][1] for i in ids) / len(ids),
    )


def _rotate2(points, center, degrees_cw: float) -> list[tuple[float, float, float]]:
    """Rotate points on the screen around center; positive = clockwise."""
    a = math.radians(degrees_cw)
    cos_a, sin_a = math.cos(a), math.sin(a)
    rotated = []
    for x, y, z in points:
        dx, dy = x - center[0], y - center[1]
        rotated.append((
            center[0] + dx * cos_a - dy * sin_a,
            center[1] + dx * sin_a + dy * cos_a,
            z,
        ))
    return rotated


def _phrase(diff: float, unit: str, more: str, less: str, template: str) -> str:
    """Fill a sentence template with the size of the error and the wording
    for its sign, e.g. '{n} deg more toward camera than ref'."""
    size = f"{abs(diff):.2f}" if unit == "palm_len_ratio" else f"{abs(diff):.1f}"
    if float(size) == 0.0:
        return template.split("{n}")[0] + "same as ref"
    unit_text = "palm lengths" if unit == "palm_len_ratio" else "deg"
    return template.format(n=f"{size} {unit_text}", way=more if diff > 0 else less)


def _r(value: float) -> float:
    return round(value, 4)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

def compute_errors(
    user_landmarks,
    ref_landmarks,
    *,
    user_world=None,
    ref_world=None,
    axis_factors=None,
    include_labels: bool = True,
) -> dict[str, Any]:
    """Measure every difference between the user's hand and the ground truth.

    axis_factors: (x, y, z) multipliers that put MediaPipe image coordinates in
    equal units (x and z are width-relative, y is height-relative). Defaults
    to normalize_payload()'s "reference_axis_factors", else (1, 1, 1).
    include_labels: False drops every user_vs_ref phrase, leaving numbers only.
    """
    normalization = user_landmarks.get("normalization", {}) if isinstance(user_landmarks, Mapping) else {}
    if axis_factors is None:
        axis_factors = normalization.get("reference_axis_factors")
    factors = tuple(axis_factors) if axis_factors else (1.0, 1.0, 1.0)
    image_keys = ("normalized_landmarks", "landmarks")
    world_keys = ("world_landmarks", "landmarks")

    user = _points(user_landmarks, factors, image_keys)
    ref = _points(ref_landmarks, factors, image_keys)
    # Depth (z) source: world landmarks when both are given, else image ones.
    if user_world is not None and ref_world is not None:
        user_d = _points(user_world, (1.0, 1.0, 1.0), world_keys)
        ref_d = _points(ref_world, (1.0, 1.0, 1.0), world_keys)
    else:
        user_d, ref_d = user, ref

    # Palm length (WRIST -> MIDDLE_MCP, 3D) in each coordinate source.
    palm_user = _len3(_vec(user, WRIST, MIDDLE_MCP))
    palm_ref = _len3(_vec(ref, WRIST, MIDDLE_MCP))
    palm_user_d = _len3(_vec(user_d, WRIST, MIDDLE_MCP))
    palm_ref_d = _len3(_vec(ref_d, WRIST, MIDDLE_MCP))
    if min(palm_user, palm_ref, palm_user_d, palm_ref_d) <= 1e-8:
        raise ValueError("Palm length is zero or too small to compare.")

    def label(entry: dict, diff: float, unit: str, more: str, less: str, template: str) -> dict:
        if include_labels:
            entry["user_vs_ref"] = _phrase(diff, unit, more, less, template)
        return entry

    def compare(ids, user_value, ref_value, unit, more, less, template, **extra) -> dict:
        diff = user_value - ref_value
        entry = {
            "landmark_ids": list(ids),
            "user_value": _r(user_value),
            "ref_value": _r(ref_value),
            "user_minus_ref": _r(diff),
            "unit": unit,
            **extra,
        }
        return label(entry, diff, unit, more, less, template)

    # ------------------------------------------------------------------
    # palm_rot: how the whole palm is turned compared with the ground truth.
    # ------------------------------------------------------------------
    # ROLL (on-screen clock-hand rotation). Technique: 2D Kabsch / Procrustes
    # fit - the single rotation that best lines up the user's 5 palm points
    # with the ref's palm points after centering both. Only palm points are
    # used, so bent fingers cannot pull the fit and hide their own errors.
    # Closed form in 2D: angle = atan2(sum of cross products, sum of dots).
    # Confidence: how well the palm points line up after removing that roll
    # (mean leftover distance in palm lengths, subtracted from 1).
    center_user = _centroid2(user, PALM_IDS)
    center_ref = _centroid2(ref, PALM_IDS)
    cross_sum = dot_sum = 0.0
    for i in PALM_IDS:
        rx, ry = ref[i][0] - center_ref[0], ref[i][1] - center_ref[1]
        ux, uy = user[i][0] - center_user[0], user[i][1] - center_user[1]
        cross_sum += rx * uy - ry * ux
        dot_sum += rx * ux + ry * uy
    palm_roll = math.degrees(math.atan2(cross_sum, dot_sum))

    # The user's hand with the palm roll removed. Used wherever absolute
    # on-screen directions or positions are compared (bone_angle_err,
    # landmark_pos_err), so a tilted hand is reported ONCE here instead of as
    # an error in every finger. Joint angles, distances, and spreads do not
    # change with roll, so they use the original points.
    aligned = _rotate2(user, center_user, -palm_roll)

    def centered_gap(i: int) -> float:
        """On-screen distance of landmark i from its ref position, with both
        palms centered, in palm lengths."""
        return math.hypot(
            (aligned[i][0] - center_user[0]) - (ref[i][0] - center_ref[0]),
            (aligned[i][1] - center_user[1]) - (ref[i][1] - center_ref[1]),
        ) / palm_ref

    roll_misfit = sum(centered_gap(i) for i in PALM_IDS) / len(PALM_IDS)
    mirrored = normalization.get("handedness", {}).get("mirrored", False)
    roll_entry = {
        "landmark_ids": list(PALM_IDS),
        "user_minus_ref": _r(palm_roll),
        "capture_user_minus_ref": _r(-palm_roll if mirrored else palm_roll),
        "unit": "deg",
        "confidence": _r(max(0.0, 1.0 - roll_misfit)),
    }
    label(roll_entry, palm_roll, "deg", "clockwise", "counterclockwise",
          "palm rotated {n} {way} vs ref")

    # PITCH (fingers tip toward / away from the camera). Technique: tilt of
    # the palm's length line WRIST -> MIDDLE_MCP out of the screen,
    # atan2(-depth change, on-screen length). Positive = fingers closer to
    # the camera.
    # 2D cross-check: a pitched palm looks SHORTER on screen relative to its
    # width, so len_vs_width_ratio (on-screen length / on-screen width) drops.
    # Confidence: the user's tilt implied by that shortening, using the ref's
    # true 3D length/width as the hand's proportions, vs. the depth-based tilt.
    def palm_tilt(axis_start: int, axis_end: int, other_start: int, other_end: int,
                  ratio_name: str, more: str, less: str, template: str) -> dict:
        tilt_user = _tilt(_vec(user_d, axis_start, axis_end))
        tilt_ref = _tilt(_vec(ref_d, axis_start, axis_end))
        ratio_user = _len2(_vec(user, axis_start, axis_end)) / max(_len2(_vec(user, other_start, other_end)), 1e-12)
        ratio_ref = _len2(_vec(ref, axis_start, axis_end)) / max(_len2(_vec(ref, other_start, other_end)), 1e-12)
        true_ratio = _len3(_vec(ref_d, axis_start, axis_end)) / max(_len3(_vec(ref_d, other_start, other_end)), 1e-12)
        shape_tilt = _implied_tilt(ratio_user / true_ratio)
        return compare(
            (axis_start, axis_end), tilt_user, tilt_ref, "deg", more, less, template,
            confidence=_r(_agreement(tilt_user, shape_tilt)),
            **{ratio_name: {
                "user_value": _r(ratio_user),
                "ref_value": _r(ratio_ref),
                "user_minus_ref": _r(ratio_user - ratio_ref),
            }},
        )

    pitch_entry = palm_tilt(
        WRIST, MIDDLE_MCP, INDEX_MCP, PINKY_MCP, "len_vs_width_ratio",
        "toward", "away from", "fingers tipped {n} more {way} camera than ref",
    )

    # YAW (forearm twist, doorknob motion). Technique: tilt of the palm's
    # width line INDEX_MCP -> PINKY_MCP out of the screen. Positive = pinky
    # side closer to the camera. 2D cross-check: a twisted palm looks
    # NARROWER, so width_vs_len_ratio drops. Confidence as for pitch.
    yaw_entry = palm_tilt(
        INDEX_MCP, PINKY_MCP, WRIST, MIDDLE_MCP, "width_vs_len_ratio",
        "pinky side", "thumb side", "palm twisted {n}, {way} more toward camera than ref",
    )

    # ------------------------------------------------------------------
    # joint_angle: bend at each of the 15 joints, split into roll and pitch.
    # ------------------------------------------------------------------
    # A joint's bend is the turn from the bone coming into it to the bone
    # going out (0 deg = straight). It is relative to the hand's own bones,
    # so moving, scaling, or rolling the whole hand does not change it.
    # roll  : the turn as seen on the flat image (signed, x/y only). Catches
    #         bending across the screen, e.g. a finger hooked sideways.
    # pitch : out-going bone's tilt toward the camera minus in-coming bone's
    #         tilt. Catches curling a finger into a palm that faces the camera,
    #         which on screen mostly just makes the finger look shorter.
    #         Confidence: out-going bone's depth-based tilt vs. the tilt implied
    #         by how short it looks on screen (on-screen length / palm length,
    #         compared with the ref bone's true 3D length / palm length).
    joint_angle = {}
    for name, (prev, joint, nxt) in JOINTS.items():
        roll_user = _turn(_vec(user, prev, joint), _vec(user, joint, nxt))
        roll_ref = _turn(_vec(ref, prev, joint), _vec(ref, joint, nxt))
        pitch_user = _tilt(_vec(user_d, joint, nxt)) - _tilt(_vec(user_d, prev, joint))
        pitch_ref = _tilt(_vec(ref_d, joint, nxt)) - _tilt(_vec(ref_d, prev, joint))
        out_tilt = _tilt(_vec(user_d, joint, nxt))
        shape_tilt = _implied_tilt(
            (_len2(_vec(user, joint, nxt)) / palm_user)
            / max(_len3(_vec(ref_d, joint, nxt)) / palm_ref_d, 1e-12)
        )
        # +179 and -179 degrees are only two degrees apart.
        roll_diff = (roll_user - roll_ref + 180.0) % 360.0 - 180.0
        pitch_diff = pitch_user - pitch_ref
        roll_part = {"user_value": _r(roll_user), "ref_value": _r(roll_ref), "user_minus_ref": _r(roll_diff)}
        pitch_part = {
            "user_value": _r(pitch_user), "ref_value": _r(pitch_ref), "user_minus_ref": _r(pitch_diff),
            "confidence": _r(_agreement(out_tilt, shape_tilt)),
        }
        label(roll_part, roll_diff, "deg", "clockwise", "counterclockwise",
              "bent {n} more {way} on screen than ref")
        label(pitch_part, pitch_diff, "deg", "toward", "away from",
              "bent {n} more {way} camera than ref")
        # Unsigned 3D bend is invariant to rolling the hand or changing the
        # camera angle. Positive means the user's joint is more bent.
        user_in, user_out = _vec(user_d, prev, joint), _vec(user_d, joint, nxt)
        ref_in, ref_out = _vec(ref_d, prev, joint), _vec(ref_d, joint, nxt)
        flexion = compare(
            (prev, joint, nxt), _angle3(user_in, user_out), _angle3(ref_in, ref_out),
            "deg", "more", "less", "joint bent {n} {way} than ref",
            reliable=(min(_len3(user_in), _len3(user_out)) > 0.04 * palm_user_d and
                      min(_len3(ref_in), _len3(ref_out)) > 0.04 * palm_ref_d),
        )
        if user_d is not user:
            image_bend = _angle3(_vec(user, prev, joint), _vec(user, joint, nxt))
            ref_image_bend = _angle3(_vec(ref, prev, joint), _vec(ref, joint, nxt))
            flexion["image_user_minus_ref"] = _r(image_bend - ref_image_bend)
        joint_angle[name] = {
            "landmark_ids": [prev, joint, nxt],
            "unit": "deg",
            "roll": roll_part,
            "pitch": pitch_part,
            "flexion": flexion,
        }

    # ------------------------------------------------------------------
    # bone_angle_err: how far each of the 20 bones must rotate to point the
    # same way as the same bone in the ground truth.
    # ------------------------------------------------------------------
    # Each bone is an arrow from one landmark to the next. Compared AFTER the
    # palm roll is removed, so only the bone's own misdirection is counted.
    # Measuring per bone (instead of per point) keeps an error where it
    # starts: a wrong knuckle shows up in the bone after it, not in every
    # point further down the finger.
    # total_deg_off : full 3D angle between the two arrows (dot product).
    # roll          : the on-screen part of that rotation (signed).
    # pitch         : difference in the bone's tilt toward the camera.
    # len_ratio     : the bone's on-screen length / palm length. A bone tipped
    #                 toward or away from the camera looks shorter; this needs
    #                 no z, so it backs up pitch when depth is noisy.
    bone_angle_err = {}
    for name, (a, b) in BONES.items():
        user_vec = _vec(aligned, a, b)
        ref_vec = _vec(ref, a, b)
        roll_diff = _turn(ref_vec, user_vec)
        pitch_diff = _tilt(_vec(user_d, a, b)) - _tilt(_vec(ref_d, a, b))
        roll_part = {"user_minus_ref": _r(roll_diff)}
        pitch_part = {"user_minus_ref": _r(pitch_diff)}
        label(roll_part, roll_diff, "deg", "clockwise", "counterclockwise",
              "bone rotated {n} {way} vs ref")
        label(pitch_part, pitch_diff, "deg", "toward", "away from",
              "bone tipped {n} more {way} camera than ref")
        len_part = compare(
            (a, b),
            _len2(_vec(user, a, b)) / palm_user,
            _len2(_vec(ref, a, b)) / palm_ref,
            "palm_len_ratio", "longer", "shorter",
            "bone looks {n} {way} on screen than ref",
        )
        del len_part["landmark_ids"]
        bone_angle_err[name] = {
            "landmark_ids": [a, b],
            "unit": "deg",
            "total_deg_off": _r(_angle3(user_vec, ref_vec)),
            "roll": roll_part,
            "pitch": pitch_part,
            "len_ratio": len_part,
        }

    # ------------------------------------------------------------------
    # fingertip_dist_err and thumb_joint_dist_err: gaps between two points.
    # ------------------------------------------------------------------
    # Ratio = on-screen distance / palm length, so the gap means the same for
    # big or small hands and near or far from the camera; only shape counts.
    # On-screen (x, y) distances are used because MediaPipe's z is estimated.
    def gap(i: int, j: int, points, palm: float) -> float:
        return _len2(_vec(points, i, j)) / palm

    fingertip_dist_err = {
        name: compare(
            (i, j), gap(i, j, user, palm_user), gap(i, j, ref, palm_ref),
            "palm_len_ratio", "farther apart", "closer together",
            "fingertips {n} {way} than ref",
        )
        for name, (i, j) in FINGERTIP_PAIRS.items()
    }
    thumb_joint_dist_err = {
        name: compare(
            (i, j), gap(i, j, user, palm_user), gap(i, j, ref, palm_ref),
            "palm_len_ratio", "farther from", "closer to",
            "thumb tip {n} {way} " + LANDMARK_NAMES[j] + " than ref",
        )
        for name, (i, j) in THUMB_JOINT_PAIRS.items()
    }
    finger_reach = {
        name: compare(
            (base, tip), _len3(_vec(user_d, base, tip)) / palm_user_d,
            _len3(_vec(ref_d, base, tip)) / palm_ref_d, "palm_len_ratio",
            "farther from", "closer to", "tip {n} {way} its base than ref",
        )
        for name, (base, _, _, tip) in FINGERS.items()
    }

    # ------------------------------------------------------------------
    # finger_spread_angle_err: fanning between neighbouring fingers.
    # ------------------------------------------------------------------
    # The on-screen angle between two neighbouring fingers' base bones
    # (MCP -> PIP). Base bones are used so curling a finger does not change
    # its spread, e.g. U (fingers together, ~0 deg) vs. V (spread, ~20-30 deg).
    # Signed: positive = the fingers angle away from each other, negative =
    # they angle toward each other or cross (e.g. R). The side is taken from
    # the line between the two knuckles, so it works for either hand.
    def spread(points, a1, a2, b1, b2) -> float:
        across = _vec(points, a1, b1)

        def outward_lean(direction):
            dot = direction[0] * across[0] + direction[1] * across[1]
            cross = direction[0] * across[1] - direction[1] * across[0]
            return math.degrees(math.atan2(dot, abs(cross)))

        return outward_lean(_vec(points, b1, b2)) - outward_lean(_vec(points, a1, a2))

    finger_spread_angle_err = {}
    for name, ((a1, a2), (b1, b2)) in SPREAD_PAIRS.items():
        first, second = name.split("_")
        finger_spread_angle_err[name] = compare(
            (a1, a2, b1, b2),
            spread(user, a1, a2, b1, b2),
            spread(ref, a1, a2, b1, b2),
            "deg", "wider apart", "closer together",
            f"{first} and {second} spread " + "{n} {way} than ref",
            reliable=all(
                min(_len2(_vec(p, a1, a2)), _len2(_vec(p, b1, b2)), _len2(_vec(p, a1, b1)))
                > 0.08 * size for p, size in ((user, palm_user), (ref, palm_ref))
            ),
        )

    # ------------------------------------------------------------------
    # landmark_pos_err: leftover position error of every landmark.
    # ------------------------------------------------------------------
    # On-screen distance between each user landmark (palm roll removed, palm
    # centers matched) and the same ref landmark, in palm lengths. A
    # catch-all for anything the sections above miss. Distance only, no sign.
    landmark_pos_err = {
        LANDMARK_NAMES[i]: {"landmark_ids": [i], "dist_from_ref": _r(centered_gap(i)), "unit": "palm_len_ratio"}
        for i in range(LANDMARK_COUNT)
    }
    landmark_pos_err["MEAN"] = {
        "dist_from_ref": _r(sum(centered_gap(i) for i in range(LANDMARK_COUNT)) / LANDMARK_COUNT),
        "unit": "palm_len_ratio",
    }

    # ------------------------------------------------------------------
    # meas_reliable: can the finger sections be trusted?
    # ------------------------------------------------------------------
    # palm_flipped: the back of the hand faces the camera instead of the palm
    #   (or vice versa). Turning the hand around reverses the on-screen order
    #   of INDEX_MCP and PINKY_MCP around the WRIST, which flips the sign of
    #   their 2D cross product. Needs no z, so it is reliable.
    # large_pitch / large_yaw: the palm is tipped or twisted past a placeholder
    #   limit, so on-screen finger shapes are distorted by perspective.
    # joint_angle_ok / bone_angle_ok: False when any flag above is True; the
    #   feedback step should then correct the palm before the fingers.
    def palm_side(points) -> float:
        u, v = _vec(points, WRIST, INDEX_MCP), _vec(points, WRIST, PINKY_MCP)
        return u[0] * v[1] - u[1] * v[0]

    user_side = palm_side(user) / palm_user**2
    ref_side = palm_side(ref) / palm_ref**2
    opposite_sides = user_side * ref_side < 0
    # A nearly edge-on palm can change cross-product sign with a few pixels
    # of jitter. Only prescribe turning the hand over when both sides are clear.
    palm_flipped = opposite_sides and min(abs(user_side), abs(ref_side)) >= 0.10
    ambiguous_side = opposite_sides and not palm_flipped and max(abs(user_side), abs(ref_side)) >= 0.10
    large_pitch = abs(pitch_entry["user_minus_ref"]) > LARGE_PITCH_DEG
    large_yaw = abs(yaw_entry["user_minus_ref"]) > LARGE_YAW_DEG
    fingers_ok = not (palm_flipped or ambiguous_side or large_pitch or large_yaw)

    result = {
        "palm_rot": {"roll": roll_entry, "pitch": pitch_entry, "yaw": yaw_entry},
        "joint_angle": joint_angle,
        "bone_angle_err": bone_angle_err,
        "fingertip_dist_err": fingertip_dist_err,
        "thumb_joint_dist_err": thumb_joint_dist_err,
        "finger_spread_angle_err": finger_spread_angle_err,
        "finger_reach": finger_reach,
        "landmark_pos_err": landmark_pos_err,
        "meas_reliable": {
            "palm_flipped": palm_flipped,
            "ambiguous_palm_side": ambiguous_side,
            "large_pitch": large_pitch,
            "large_yaw": large_yaw,
            "joint_angle_ok": fingers_ok,
            "bone_angle_ok": fingers_ok,
        },
        "conventions": CONVENTIONS,
    }
    if normalization.get("letter") == "U":
        result["u_handshape"] = _u_handshape(user, palm_user)
    return result
