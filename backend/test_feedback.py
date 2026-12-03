import argparse
import html
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate_feedback import _threshold_metrics
from feedback.feedback import build_feedback, evaluate_feedback
from feedback.normalize import load_ground_truth
from make_edge_samples import make_sample, make_severe_sample

BACKEND_DIR = Path(__file__).resolve().parent
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def _errors(**overrides):
    result = {
        "palm_rot": {
            "roll": {"user_minus_ref": 0.0},
            "pitch": {"user_minus_ref": 0.0, "confidence": 1.0},
            "yaw": {"user_minus_ref": 0.0, "confidence": 1.0},
        },
        "joint_angle": {},
        "fingertip_dist_err": {"THUMB_INDEX": {"user_minus_ref": 0.0}},
        "thumb_joint_dist_err": {"THUMB_TIP_INDEX_MCP": {"user_minus_ref": 0.0}},
        "finger_spread_angle_err": {"INDEX_MIDDLE": {"user_minus_ref": 0.0}},
        "landmark_pos_err": {"MEAN": {"dist_from_ref": 0.0}},
        "meas_reliable": {
            "palm_flipped": False,
            "joint_angle_ok": True,
            "bone_angle_ok": True,
        },
    }
    for section, values in overrides.items():
        if isinstance(values, dict) and isinstance(result.get(section), dict):
            for key, value in values.items():
                if isinstance(value, dict) and isinstance(result[section].get(key), dict):
                    result[section][key].update(value)
                else:
                    result[section][key] = value
        else:
            result[section] = values
    return result


def _points(payload):
    landmarks = (
        payload.get("normalized_landmarks", payload)
        if isinstance(payload, dict)
        else payload
    )
    return [(float(point["x"]), float(point["y"])) for point in landmarks]


def _rotate_about_joint(hand, ids, degrees):
    points = hand["normalized_landmarks"]
    pivot = points[ids[0]]
    angle = math.radians(degrees)
    for index in ids[1:]:
        point = points[index]
        x, y = point["x"] - pivot["x"], point["y"] - pivot["y"]
        point["x"] = pivot["x"] + x * math.cos(angle) - y * math.sin(angle)
        point["y"] = pivot["y"] + x * math.sin(angle) + y * math.cos(angle)


def _hand_panel(points, x_offset, title, color):
    minimum_x = min(point[0] for point in points)
    maximum_x = max(point[0] for point in points)
    minimum_y = min(point[1] for point in points)
    maximum_y = max(point[1] for point in points)
    span = max(maximum_x - minimum_x, maximum_y - minimum_y, 0.01)

    def project(point):
        x = x_offset + 210 + (point[0] - minimum_x) / span * 260
        y = 55 + (point[1] - minimum_y) / span * 260
        return x, y

    elements = [
        f'<text x="{x_offset + 20}" y="30" class="panel-title">'
        f"{html.escape(title)}</text>",
    ]
    for start, end in CONNECTIONS:
        x1, y1 = project(points[start])
        x2, y2 = project(points[end])
        elements.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
        )
    for index, point in enumerate(points):
        x, y = project(point)
        elements.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>')
        elements.append(
            f'<text x="{x + 7:.1f}" y="{y - 7:.1f}" class="landmark">{index}</text>'
        )
    return elements


def write_feedback_report(sample, result, destination):
    """Write one visual feedback report as a dependency-free SVG image."""
    sample_points = _points(sample)
    reference_points = _points(sample["source_ground_truth"])
    letter = str(sample.get("classification", "?")).upper()
    errors = result["errors"]
    feedback = result["feedback"]
    lines = [
        f"Letter: {letter}",
        f"Sample: {sample.get('edge_case', sample.get('image', 'unknown'))}",
        f"Status: {feedback['status']}",
        "",
        "Errors:",
        f"Palm roll: {errors['palm_rot']['roll']['user_minus_ref']:.1f} deg",
        f"Palm pitch: {errors['palm_rot']['pitch']['user_minus_ref']:.1f} deg",
        f"Palm yaw: {errors['palm_rot']['yaw']['user_minus_ref']:.1f} deg",
        f"Mean landmark distance: "
        f"{errors['landmark_pos_err']['MEAN']['dist_from_ref']:.3f} palm lengths",
        "",
        "Feedback:",
        *feedback["lines"],
    ]
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="430" '
        'viewBox="0 0 1500 430">',
        "<style>"
        "text{font-family:Arial,sans-serif;fill:#172033}"
        ".panel-title{font-size:20px;font-weight:bold}"
        ".landmark{font-size:10px;fill:#566}"
        ".info{font-size:17px}"
        ".feedback{font-size:18px;fill:#064e3b}"
        ".error{font-size:16px;fill:#7f1d1d}"
        "</style>",
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<rect x="10" y="10" width="540" height="400" rx="12" fill="white" '
        'stroke="#cbd5e1"/>',
        '<rect x="560" y="10" width="540" height="400" rx="12" fill="white" '
        'stroke="#cbd5e1"/>',
        '<rect x="1110" y="10" width="380" height="400" rx="12" fill="white" '
        'stroke="#cbd5e1"/>',
    ]
    elements.extend(_hand_panel(sample_points, 10, "Input hand", "#2563eb"))
    elements.extend(_hand_panel(reference_points, 560, f"Reference hand ({letter})", "#d97706"))
    elements.append('<text x="1135" y="35" class="panel-title">Errors and feedback</text>')
    y = 65
    for line in lines:
        if not line:
            y += 12
            continue
        css_class = "feedback" if line in feedback["lines"] else "info"
        if line.startswith(("Palm ", "Mean ")):
            css_class = "error"
        elements.append(
            f'<text x="1135" y="{y}" class="{css_class}">'
            f"{html.escape(line)}</text>"
        )
        y += 25
    elements.append("</svg>")
    Path(destination).write_text("\n".join(elements), encoding="utf-8")


def generate_feedback_reports(
    sample_dirs=None,
    output_dir=BACKEND_DIR / "feedback_reports",
):
    """Run every pre-classified sample and create one SVG image per sample."""
    directories = sample_dirs or (
        BACKEND_DIR / "edge_samples",
        BACKEND_DIR / "severe_samples",
    )
    samples = sorted(
        path for directory in directories if directory.exists()
        for path in directory.glob("*.json")
    )
    if not samples:
        raise FileNotFoundError("No pre-classified feedback sample JSON files found.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for sample_path in samples:
        with sample_path.open(encoding="utf-8") as file:
            sample = json.load(file)
        letter = sample.get("classification") or sample.get("letter")
        if not isinstance(letter, str):
            raise ValueError(f"Missing classification in {sample_path}.")
        result = evaluate_feedback(sample, letter, sample["source_ground_truth"])
        destination = output_dir / f"{sample_path.stem}.svg"
        write_feedback_report(sample, result, destination)
        reports.append(destination)
    return reports


class FeedbackTests(unittest.TestCase):
    def test_palm_correction_precedes_finger_correction(self):
        errors = _errors(
            palm_rot={"roll": {"user_minus_ref": 45.0}},
            fingertip_dist_err={"THUMB_INDEX": {"user_minus_ref": 0.4}},
        )
        feedback = build_feedback(errors)
        self.assertEqual(feedback["status"], "needs_correction")
        self.assertEqual(feedback["corrections"][0]["type"], "palm_roll")

    def test_signed_spacing_error_selects_closer_instruction(self):
        feedback = build_feedback(_errors(
            fingertip_dist_err={"THUMB_INDEX": {"user_minus_ref": 0.45}},
        ))
        self.assertIn("closer together", feedback["lines"][0])

    def test_small_pose_differences_are_accepted(self):
        feedback = build_feedback(_errors(
            palm_rot={
                "roll": {"user_minus_ref": 10.0},
                "pitch": {"user_minus_ref": 12.0, "confidence": 1.0},
                "yaw": {"user_minus_ref": -12.0, "confidence": 1.0},
            },
            joint_angle={
                "INDEX_PIP": {
                    "roll": {"user_minus_ref": 12.0},
                    "pitch": {"user_minus_ref": 12.0, "confidence": 1.0},
                },
            },
            fingertip_dist_err={"THUMB_INDEX": {"user_minus_ref": 0.10}},
            finger_spread_angle_err={"INDEX_MIDDLE": {"user_minus_ref": 10.0}},
            landmark_pos_err={"MEAN": {"dist_from_ref": 0.05}},
        ))
        self.assertEqual(feedback["status"], "correct")
        self.assertEqual(feedback["lines"], ["Good match. Hold this hand position."])

    def test_moderate_pose_differences_are_accepted(self):
        feedback = build_feedback(_errors(
            palm_rot={
                "roll": {"user_minus_ref": 25.0},
                "pitch": {"user_minus_ref": 30.0, "confidence": 1.0},
                "yaw": {"user_minus_ref": -30.0, "confidence": 1.0},
            },
            joint_angle={
                "INDEX_PIP": {
                    "roll": {"user_minus_ref": 30.0},
                    "pitch": {"user_minus_ref": 30.0, "confidence": 1.0},
                },
            },
            fingertip_dist_err={"THUMB_INDEX": {"user_minus_ref": 0.25}},
            finger_spread_angle_err={"INDEX_MIDDLE": {"user_minus_ref": 25.0}},
            landmark_pos_err={"MEAN": {"dist_from_ref": 0.12}},
        ))
        self.assertEqual(feedback["status"], "correct")
        self.assertEqual(feedback["lines"], ["Good match. Hold this hand position."])

    def test_feedback_triggers_only_at_larger_thresholds(self):
        feedback = build_feedback(_errors(
            palm_rot={
                "roll": {"user_minus_ref": 35.0},
                "pitch": {"user_minus_ref": 40.0, "confidence": 1.0},
                "yaw": {"user_minus_ref": -40.0, "confidence": 1.0},
            },
            joint_angle={
                "INDEX_PIP": {
                    "roll": {"user_minus_ref": 40.0},
                    "pitch": {"user_minus_ref": 40.0, "confidence": 1.0},
                },
            },
            fingertip_dist_err={"THUMB_INDEX": {"user_minus_ref": 0.35}},
            finger_spread_angle_err={"INDEX_MIDDLE": {"user_minus_ref": 30.0}},
            landmark_pos_err={"MEAN": {"dist_from_ref": 0.18}},
        ))
        self.assertEqual(feedback["status"], "needs_correction")
        self.assertTrue(feedback["corrections"])

    def test_joint_feedback_uses_plain_language_and_corrective_direction(self):
        feedback = build_feedback(_errors(
            joint_angle={
                "INDEX_PIP": {
                    "roll": {"user_minus_ref": 0.0},
                    "pitch": {"user_minus_ref": 60.0, "confidence": 1.0},
                },
            },
        ))
        self.assertEqual(
            feedback["lines"][0],
            "Move your index finger noticeably away from the camera.",
        )
        self.assertNotIn("degrees", feedback["lines"][0])

    def test_larger_errors_use_stronger_plain_language(self):
        feedback = build_feedback(_errors(
            joint_angle={
                "INDEX_PIP": {
                    "roll": {"user_minus_ref": 0.0},
                    "pitch": {"user_minus_ref": -120.0, "confidence": 1.0},
                },
            },
        ))
        self.assertEqual(
            feedback["lines"][0],
            "Move your index finger a lot toward the camera.",
        )

    def test_palm_roll_uses_plain_language(self):
        feedback = build_feedback(_errors(
            palm_rot={"roll": {"user_minus_ref": 45.0}},
        ))
        self.assertEqual(feedback["lines"][0], "Turn your hand a little counterclockwise.")

    def test_unreliable_finger_measurements_are_ignored(self):
        feedback = build_feedback(_errors(
            joint_angle={
                "RING_PIP": {
                    "roll": {"user_minus_ref": 45.0},
                    "pitch": {"user_minus_ref": 45.0, "confidence": 1.0},
                },
            },
            meas_reliable={"joint_angle_ok": False, "bone_angle_ok": False},
        ))
        self.assertEqual(feedback["status"], "retry")
        self.assertEqual(feedback["corrections"], [])

    def test_correct_example_has_stable_positive_message(self):
        feedback = build_feedback(_errors())
        self.assertEqual(feedback, {
            "status": "correct",
            "corrections": [],
            "lines": ["Good match. Hold this hand position."],
        })

    def test_near_reference_samples_preserve_left_and_right_reference_hands(self):
        reference = load_ground_truth("E")
        for sample in (
            make_sample(reference, "E"),
            make_sample(reference, "E", left=True),
        ):
            result = evaluate_feedback(sample, "E", reference)
            self.assertEqual(result["feedback"]["status"], "correct")

    def test_webcam_u_folded_fingers(self):
        panels = json.loads((BACKEND_DIR / "testdata/u_webcam_landmarks.json").read_text())
        expected = {
            "left": ("correct", "Good U. Your index and middle fingers are up and together."),
            "right": ("needs_correction", "Curl your ring finger and pinky under your thumb."),
        }
        self.assertCountEqual([p["panel"] for p in panels], expected)
        for panel in panels:
            status, message = expected[panel["panel"]]
            for reflected in (False, True):
                with self.subTest(panel=panel["panel"], reflected=reflected):
                    hand = {"handedness": {"category": panel["handedness"]}}
                    for key in ("normalized_landmarks", "world_landmarks"):
                        hand[key] = [dict(zip("xyz", xyz)) for xyz in panel[key]]
                    if reflected:
                        hand["handedness"]["category"] = (
                            "Left" if panel["handedness"] == "Right" else "Right")
                        for point in hand["normalized_landmarks"]:
                            point["x"] = 1 - point["x"]
                        for point in hand["world_landmarks"]:
                            point["x"] = -point["x"]
                    result = evaluate_feedback(hand, "U", sample_image_size=panel["image_size"],
                                               reference_image_size=(200, 200))
                    self.assertEqual(result["feedback"]["status"], status)
                    self.assertEqual(result["feedback"]["lines"], [message])
                    if panel["panel"] == "right":
                        self.assertEqual(result["feedback"]["corrections"][0]["fingers"], ["RING", "PINKY"])

    def test_tucking_one_finger_clears_only_its_cue(self):
        panels = json.loads((BACKEND_DIR / "testdata/u_webcam_landmarks.json").read_text())
        panel = next(p for p in panels if p["panel"] == "right")
        sample = {"handedness": {"category": panel["handedness"]},
                  "normalized_landmarks": [dict(zip("xyz", xyz)) for xyz in panel["normalized_landmarks"]]}
        cases = (
            ((16,), ["Curl your pinky under your thumb."]),
            ((20,), ["Curl your ring finger under your thumb."]),
            ((16, 20), ["Good U. Your index and middle fingers are up and together."]),
        )
        for tips, expected in cases:
            with self.subTest(tips=tips):
                hand = {**sample, "normalized_landmarks": [p.copy() for p in sample["normalized_landmarks"]]}
                points = hand["normalized_landmarks"]
                for tip in tips:
                    # Place the fingertip just under the thumb along the palm axis.
                    for axis in ("x", "y"):
                        points[tip][axis] = points[4][axis] - 0.15 * (points[9][axis] - points[0][axis])
                result = evaluate_feedback(hand, "U", sample_image_size=panel["image_size"],
                                           reference_image_size=(200, 200))
                self.assertEqual(result["feedback"]["lines"], expected)

    def test_sideways_and_retry_cues_stand_on_their_own(self):
        for actual, target, expected in (
            (70, 10, "Reduce the sideways bend in your index finger."),
            (10, 70, "Bend your index finger a little farther to the side."),
            (35, -35, "Angle your index finger to the opposite side."),
        ):
            errors = _errors(joint_angle={"INDEX_PIP": {
                "roll": {"user_value": actual, "ref_value": target, "user_minus_ref": actual - target},
                "pitch": {"user_minus_ref": 0},
            }})
            self.assertEqual(build_feedback(errors)["lines"], [expected])
        errors = _errors(joint_angle={"INDEX_PIP": {
            "roll": {"user_minus_ref": -60}, "pitch": {"user_minus_ref": 0}}})
        feedback = build_feedback(errors)
        self.assertEqual(feedback["status"], "retry")
        self.assertEqual(feedback["lines"], ["Keep your whole hand and wrist in the frame and hold still for a moment."])
        self.assertEqual(build_feedback(_errors(meas_reliable={"palm_flipped": True}))["lines"],
                         ["Turn your hand over so the other side faces the camera."])

    def test_u_cues_describe_the_changed_feature(self):
        # Rotate only the named joints of a U. Keep each bone's length.
        cases = (
            ((5, 6, 7, 8), 20, "Bring your index and middle fingers together."),
            ((7, 8), 95, "Straighten your index finger."),
            ((10, 11, 12), 135, "Lift and straighten your middle finger."),
            ((2, 3, 4), 130, "Rest your thumb across your folded fingers."),
        )
        for ids, angle, message in cases:
            with self.subTest(ids=ids):
                hand = load_ground_truth("U")
                del hand["world_landmarks"]  # this perturbation uses the image landmarks
                _rotate_about_joint(hand, ids, angle)
                feedback = evaluate_feedback(hand, "U")["feedback"]
                self.assertEqual(feedback["lines"], [message])

    def test_u_with_only_ring_finger_raised(self):
        hand = load_ground_truth("U")
        del hand["world_landmarks"]
        points = hand["normalized_landmarks"]
        for offset in (1, 2, 3):
            for axis in "xyz":
                # Give the ring finger the direction of the extended middle one.
                points[13 + offset][axis] = points[13][axis] + 0.8 * (
                    points[9 + offset][axis] - points[9][axis])
        self.assertEqual(evaluate_feedback(hand, "U")["feedback"]["lines"],
                         ["Fold your ring finger into your palm."])

    def test_other_handshapes_compared_to_u(self):
        expected = {
            "R": ["Uncross your index and middle fingers and hold them side by side."],
            "B": ["Fold your ring finger into your palm.", "Fold your pinky into your palm."],
        }
        for letter, lines in expected.items():
            with self.subTest(letter=letter):
                feedback = evaluate_feedback(load_ground_truth(letter), "U")["feedback"]
                self.assertEqual(feedback["status"], "needs_correction")
                self.assertCountEqual(feedback["lines"], lines)

    def test_reversed_and_unreadable_u_do_not_earn_a_match(self):
        hand = load_ground_truth("U")
        for point in hand["normalized_landmarks"]:
            point["x"] = 1 - point["x"]
        self.assertEqual(evaluate_feedback(hand, "U")["feedback"]["lines"],
                         ["Turn your hand so your palm faces the camera."])

        hand = load_ground_truth("U")
        del hand["world_landmarks"]
        points = hand["normalized_landmarks"]
        points[7].update({axis: points[6][axis] for axis in "xyz"})
        self.assertEqual(evaluate_feedback(hand, "U")["feedback"]["status"], "retry")

    def test_clock_direction_matches_photo_and_mirrored_preview_for_either_hand(self):
        for opposite_hand in (False, True):
            hand = load_ground_truth("U")
            del hand["world_landmarks"]
            if opposite_hand:
                hand["handedness"]["category"] = "Left"
                for point in hand["normalized_landmarks"]:
                    point["x"] = 1 - point["x"]
            # Rotate clockwise in the capture's frame, AFTER choosing the hand.
            _rotate_about_joint(hand, range(21), 50)
            for mirrored, action in ((False, "counterclockwise"), (True, "clockwise")):
                with self.subTest(opposite_hand=opposite_hand, mirrored=mirrored):
                    feedback = evaluate_feedback(hand, "U", mirrored_view=mirrored)["feedback"]
                    self.assertEqual(feedback["lines"], [f"Turn your hand a little {action}."])

    def test_small_variations_across_an_angle_boundary(self):
        for letter in ("P", "Y"):
            gt = load_ground_truth(letter)
            result = evaluate_feedback(make_sample(gt, letter), letter, gt)
            with self.subTest(letter=letter):
                self.assertEqual(result["feedback"]["status"], "correct")
                for joint in result["errors"]["joint_angle"].values():
                    self.assertLessEqual(abs(joint["roll"]["user_minus_ref"]), 180)

    def test_localizes_shortened_finger_and_avoids_incidental_spacing_cues(self):
        reference = load_ground_truth("H")
        hand = make_severe_sample(reference, "H", left=False, bent_finger="index")
        feedback = evaluate_feedback(hand, "H", reference)["feedback"]
        self.assertEqual(feedback["lines"], ["Extend your index finger farther."])

    def test_b_sample_names_the_bend_direction_once_per_finger(self):
        hand = json.loads((BACKEND_DIR / "sample_payload.json").read_text())
        feedback = evaluate_feedback(hand, "B")["feedback"]
        self.assertEqual(feedback["status"], "needs_correction")
        self.assertTrue(all(line.startswith("Straighten your ") for line in feedback["lines"]))
        fingers = [cue["measurement"].split(".")[1].split("_")[0] for cue in feedback["corrections"]]
        self.assertEqual(len(fingers), len(set(fingers)))

    def test_gap_between_a_folded_and_straight_finger_is_not_a_spread_cue(self):
        errors = evaluate_feedback(load_ground_truth("H"), "H")["errors"]
        errors["fingertip_dist_err"]["MIDDLE_RING"]["user_minus_ref"] = 0.8
        errors["finger_spread_angle_err"]["MIDDLE_RING"]["user_minus_ref"] = 65.0
        self.assertEqual(build_feedback(errors)["status"], "correct")

    def test_conflicting_depth_estimates_do_not_prescribe_a_bend(self):
        errors = evaluate_feedback(load_ground_truth("B"), "B")["errors"]
        bend = errors["joint_angle"]["INDEX_PIP"]["flexion"]
        bend.update(user_minus_ref=65, image_user_minus_ref=-45)
        self.assertEqual(build_feedback(errors)["corrections"], [])

    def test_threshold_sweep_counts_retries_separately(self):
        retry = _errors(meas_reliable={"joint_angle_ok": False, "bone_angle_ok": False})
        corrected = evaluate_feedback(load_ground_truth("R"), "U")["errors"]
        samples = [
            {"errors": retry, "candidate_correct": True},
            {"errors": corrected, "candidate_correct": False},
            {"errors": None, "candidate_correct": False},
        ]
        row, = _threshold_metrics(samples, (1.0,))
        self.assertEqual((row["feedback_eligible_hands"], row["triggered"], row["retry"]), (2, 1, 1))
        self.assertEqual(row["trigger_rate"], 0.5)

    def test_all_supported_static_reference_poses_pass(self):
        for letter in "ABCDEFGHIKLMNOPQRSTUVWXY":
            with self.subTest(letter=letter):
                self.assertEqual(evaluate_feedback(load_ground_truth(letter), letter)["feedback"]["status"],
                                 "correct")

    def test_thumb_placement_names_a_target_knuckle(self):
        feedback = build_feedback(_errors(thumb_joint_dist_err={
            "THUMB_TIP_INDEX_MCP": {"user_minus_ref": 0.6},
        }))
        self.assertEqual(feedback["lines"], ["Move your thumb tip closer to the base of your index finger."])

    def test_tagged_edge_sample_runs_through_driver(self):
        payload = make_sample(load_ground_truth("C"), "C", bent_finger="ring")
        result = evaluate_feedback(
            payload,
            "C",
            payload["source_ground_truth"],
        )
        self.assertIn(result["feedback"]["status"], {"correct", "needs_correction"})
        self.assertIsInstance(result["errors"]["palm_rot"], dict)
        self.assertTrue(result["normalized"]["normalization"]["handedness"]["mirrored"] is False)

    def test_left_preclassified_sample_is_mirrored_to_right_reference(self):
        payload = make_sample(load_ground_truth("C"), "C", left=True)
        result = evaluate_feedback(
            payload,
            "C",
            payload["source_ground_truth"],
        )
        handedness = result["normalized"]["normalization"]["handedness"]
        self.assertEqual(handedness["sample"], "left")
        self.assertEqual(handedness["reference"], "right")
        self.assertTrue(handedness["mirrored"])

    def test_preclassified_sample_creates_visual_report(self):
        with TemporaryDirectory() as temporary_directory:
            sample_path = Path(temporary_directory) / "C_bent_ring.json"
            sample = make_sample(load_ground_truth("C"), "C", bent_finger="ring")
            sample_path.write_text(json.dumps(sample), encoding="utf-8")
            reports = generate_feedback_reports(
                sample_dirs=(sample_path.parent,),
                output_dir=temporary_directory,
            )
            report_names = {path.name for path in reports}
            self.assertIn(sample_path.name.replace(".json", ".svg"), report_names)
            report = Path(temporary_directory) / sample_path.name.replace(".json", ".svg")
            content = report.read_text(encoding="utf-8")
            self.assertIn("Input hand", content)
            self.assertIn("Reference hand (C)", content)
            self.assertIn("Errors and feedback", content)
            self.assertNotIn("Handedness", content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports-dir",
        type=Path,
        help="Generate SVG reports for all edge/severe samples in this directory.",
    )
    args, unittest_args = parser.parse_known_args()
    if args.reports_dir:
        reports = generate_feedback_reports(output_dir=args.reports_dir)
        print(f"Wrote {len(reports)} feedback reports to {args.reports_dir}")
    else:
        unittest.main(argv=["test_feedback.py", *unittest_args])
