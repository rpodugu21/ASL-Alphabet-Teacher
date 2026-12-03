import argparse
import html
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from feedback.feedback import build_feedback, evaluate_feedback
from feedback.normalize import load_ground_truth
from make_edge_samples import make_sample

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
        css_class = "feedback" if line.startswith(
            ("Adjust", "Perfect!", "Move", "Tilt", "Turn")
        ) else "info"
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
            palm_rot={"roll": {"user_minus_ref": 15.0}},
            fingertip_dist_err={"THUMB_INDEX": {"user_minus_ref": 0.4}},
        )
        feedback = build_feedback(errors)
        self.assertEqual(feedback["status"], "needs_correction")
        self.assertEqual(feedback["corrections"][0]["type"], "palm_roll")

    def test_signed_spacing_error_selects_closer_instruction(self):
        feedback = build_feedback(_errors(
            fingertip_dist_err={"THUMB_INDEX": {"user_minus_ref": 0.2}},
        ))
        self.assertIn("closer together", feedback["lines"][0])

    def test_moderate_pose_differences_still_earn_perfect(self):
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
        self.assertEqual(feedback["lines"], ["Perfect! Hold this hand position."])

    def test_moderate_pose_differences_still_earn_perfect(self):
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
        self.assertEqual(feedback["lines"], ["Perfect! Hold this hand position."])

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
        self.assertEqual(feedback["status"], "correct")

    def test_correct_example_has_stable_positive_message(self):
        feedback = build_feedback(_errors())
        self.assertEqual(feedback, {
            "status": "correct",
            "corrections": [],
            "lines": ["Perfect! Hold this hand position."],
        })

    def test_near_reference_samples_preserve_left_and_right_reference_hands(self):
        reference = load_ground_truth("E")
        for sample in (
            make_sample(reference, "E"),
            make_sample(reference, "E", left=True),
        ):
            result = evaluate_feedback(sample, "E", reference)
            self.assertEqual(result["feedback"]["status"], "correct")

    def test_tagged_edge_sample_runs_through_driver(self):
        sample_path = BACKEND_DIR / "edge_samples" / "C_bent_ring.json"
        with sample_path.open(encoding="utf-8") as file:
            payload = json.load(file)
        result = evaluate_feedback(
            payload,
            "C",
            payload["source_ground_truth"],
        )
        self.assertIn(result["feedback"]["status"], {"correct", "needs_correction"})
        self.assertIsInstance(result["errors"]["palm_rot"], dict)
        self.assertTrue(result["normalized"]["normalization"]["handedness"]["mirrored"] is False)

    def test_left_preclassified_sample_is_mirrored_to_right_reference(self):
        sample_path = BACKEND_DIR / "edge_samples" / "C_left.json"
        with sample_path.open(encoding="utf-8") as file:
            payload = json.load(file)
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
        sample_path = BACKEND_DIR / "edge_samples" / "C_bent_ring.json"
        with TemporaryDirectory() as temporary_directory:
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
