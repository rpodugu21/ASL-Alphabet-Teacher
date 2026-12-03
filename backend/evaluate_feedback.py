"""Measure real-image feedback trigger rates across threshold multipliers."""

from __future__ import annotations

import argparse
import csv
import math
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import feedback.feedback as feedback_module
from evaluation_common import (
    ImageAnalysis,
    analyze_images,
    parse_float_list,
    sample_labeled_images,
    write_svg_chart,
)
from feedback.feedback import build_feedback, evaluate_feedback
from feedback.normalize import load_ground_truth


BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = Path.home() / "computer-vision" / "datasets" / "test-sets"
DEFAULT_SCALES = (0.25, 0.35, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
GROUND_TRUTH_IMAGE_SIZE = (200, 200)
FEEDBACK_THRESHOLDS = (
    "PALM_ROLL_THRESHOLD_DEG",
    "PALM_TILT_THRESHOLD_DEG",
    "JOINT_THRESHOLD_DEG",
    "DISTANCE_THRESHOLD",
    "SPREAD_THRESHOLD_DEG",
    "MEAN_POSITION_THRESHOLD",
    "REACH_THRESHOLD",
    "U_RAISED_TOLERANCE",
    "U_FOLDED_TOLERANCE",
    "U_SPREAD_TOLERANCE",
    "U_CROSS_TOLERANCE",
    "U_THUMB_TOLERANCE",
    "U_TUCK_DROP_TOLERANCE",
    "U_TUCK_SIDE_TOLERANCE",
)


def _feedback_samples(analyses: list[ImageAnalysis], dataset: Path) -> list[dict]:
    references = {
        label: load_ground_truth(label)
        for label in sorted({analysis.label for analysis in analyses})
    }
    samples = []
    for analysis in analyses:
        result = analysis.result
        has_landmarks = bool(result["normalized_landmarks"])
        feedback = None
        errors = None
        if has_landmarks:
            hand = {
                "handedness": result["handedness"],
                "normalized_landmarks": result["normalized_landmarks"],
                "world_landmarks": result["world_landmarks"],
            }
            evaluated = evaluate_feedback(
                hand,
                analysis.label,
                references[analysis.label],
                sample_image_size=(analysis.width, analysis.height),
                reference_image_size=GROUND_TRUTH_IMAGE_SIZE,
                user_world=result["world_landmarks"],
                ref_world=references[analysis.label].get("world_landmarks"),
            )
            feedback = evaluated["feedback"]
            errors = evaluated["errors"]

        candidate = result["candidate_letter"]
        samples.append({
            "path": str(analysis.path.relative_to(dataset)),
            "true_label": analysis.label,
            "candidate": candidate,
            "candidate_correct": candidate == analysis.label,
            "classification_score": result["classification_score"],
            "inference_status": result["status"],
            "has_landmarks": has_landmarks,
            "feedback_status": feedback["status"] if feedback else "not_evaluated",
            "correction_types": (
                ",".join(item["type"] for item in feedback["corrections"])
                if feedback else ""
            ),
            "errors": errors,
        })
    return samples


def _threshold_metrics(samples: list[dict], scales: tuple[float, ...]) -> list[dict]:
    eligible = [sample for sample in samples if sample["errors"] is not None]
    base_thresholds = {
        name: getattr(feedback_module, name) for name in FEEDBACK_THRESHOLDS
    }
    metrics = []
    for scale in scales:
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Feedback threshold scales must be finite and positive.")
        with ExitStack() as stack:
            for name, value in base_thresholds.items():
                stack.enter_context(
                    patch.object(feedback_module, name, value * scale)
                )
            statuses = [build_feedback(sample["errors"])["status"] for sample in eligible]
            triggered = [status == "needs_correction" for status in statuses]

        correct_predictions = [
            (sample, did_trigger)
            for sample, did_trigger in zip(eligible, triggered)
            if sample["candidate_correct"]
        ]
        wrong_predictions = [
            (sample, did_trigger)
            for sample, did_trigger in zip(eligible, triggered)
            if not sample["candidate_correct"]
        ]
        metrics.append({
            "threshold_scale": scale,
            "images": len(samples),
            "feedback_eligible_hands": len(eligible),
            "triggered": sum(triggered),
            "retry": statuses.count("retry"),
            "trigger_rate": sum(triggered) / len(eligible) if eligible else None,
            "classifier_correct_hands": len(correct_predictions),
            "trigger_rate_when_classifier_correct": (
                sum(trigger for _, trigger in correct_predictions)
                / len(correct_predictions)
                if correct_predictions else None
            ),
            "classifier_wrong_or_missing_hands": len(wrong_predictions),
            "trigger_rate_when_classifier_wrong_or_missing": (
                sum(trigger for _, trigger in wrong_predictions)
                / len(wrong_predictions)
                if wrong_predictions else None
            ),
        })
    return metrics


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def _write_outputs(
    output_dir: Path,
    samples: list[dict],
    metrics: list[dict],
    dataset: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "feedback_predictions.csv",
        samples,
        [
            "path", "true_label", "candidate", "candidate_correct",
            "classification_score", "inference_status", "has_landmarks",
            "feedback_status", "correction_types",
        ],
    )
    _write_csv(
        output_dir / "feedback_threshold_metrics.csv",
        metrics,
        list(metrics[0]),
    )
    write_svg_chart(
        output_dir / "feedback_evaluation.svg",
        title="Real-image feedback threshold behavior",
        subtitle=(
            f"{len(samples)} real color images from {dataset}; "
            "rates use images with detected landmarks only"
        ),
        x_label="Multiplier on current feedback thresholds",
        x_values=[row["threshold_scale"] for row in metrics],
        series=[
            ("All feedback-eligible hands", [
                row["trigger_rate"] for row in metrics
            ], "#2563eb"),
            ("Classifier prediction correct", [
                row["trigger_rate_when_classifier_correct"] for row in metrics
            ], "#16a34a"),
            ("Classifier wrong or missing", [
                row["trigger_rate_when_classifier_wrong_or_missing"]
                for row in metrics
            ], "#9333ea"),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--yolo", type=Path, default=BACKEND_DIR / "models" / "asl_yolo.pt"
    )
    parser.add_argument(
        "--hand-model",
        type=Path,
        default=BACKEND_DIR / "models" / "hand_landmarker.task",
    )
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--threshold-scales",
        type=parse_float_list,
        default=DEFAULT_SCALES,
        metavar="S,...",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BACKEND_DIR / "output" / "feedback-real",
    )
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be zero or a positive integer.")
    if any(scale <= 0 for scale in args.threshold_scales):
        parser.error("Threshold scales must be greater than zero.")

    selected = sample_labeled_images(args.dataset, args.samples, args.seed)
    analyses = analyze_images(selected, args.yolo, args.hand_model)
    samples = _feedback_samples(analyses, args.dataset)
    eligible = [sample for sample in samples if sample["errors"] is not None]
    if not eligible:
        raise RuntimeError(
            "No selected real images produced usable hand landmarks; "
            "feedback thresholds could not be evaluated."
        )

    metrics = _threshold_metrics(samples, args.threshold_scales)
    baseline = _threshold_metrics(samples, (1.0,))[0]
    _write_outputs(args.output_dir, samples, metrics, args.dataset)

    print(
        f"Feedback score: {baseline['triggered']}/{baseline['feedback_eligible_hands']} "
        f"hands triggered a correction at x1.00 "
        f"({baseline['trigger_rate']:.1%}); this is a trigger rate, not accuracy."
    )
    print(
        f"Real data: {len(samples)} images, "
        f"{baseline['feedback_eligible_hands']} with usable landmarks "
        f"({baseline['feedback_eligible_hands'] / len(samples):.1%} coverage)."
    )
    for row in metrics:
        rate = row["trigger_rate"]
        print(
            f"thresholds x{row['threshold_scale']:.2f}: "
            f"{row['triggered']}/{row['feedback_eligible_hands']} corrections "
            f"({rate:.1%}), {row['retry']} asked for a clearer view"
        )
    print(
        "No optimal threshold is inferred: the folder labels identify letters, "
        "not whether each image should receive a correction."
    )
    print(f"Saved real-data feedback chart and CSV files to {args.output_dir}")


if __name__ == "__main__":
    main()
