"""Evaluate real-image ASL classification accuracy and confidence coverage."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from evaluation_common import (
    ImageAnalysis,
    analyze_images,
    parse_float_list,
    sample_labeled_images,
    write_svg_chart,
)


BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = Path.home() / "computer-vision" / "datasets" / "test-sets"
DEFAULT_THRESHOLDS = (0.25, 0.4, 0.55, 0.7, 0.8, 0.9, 0.95)
PRODUCTION_THRESHOLD = 0.7


def _prediction_rows(
    analyses: list[ImageAnalysis],
    dataset: Path,
) -> list[dict]:
    rows = []
    for analysis in analyses:
        result = analysis.result
        candidate = result["candidate_letter"]
        rows.append({
            "path": str(analysis.path.relative_to(dataset)),
            "true_label": analysis.label,
            "candidate": candidate,
            "candidate_correct": candidate == analysis.label,
            "confidence": result["classification_score"],
            "status": result["status"],
            "has_landmarks": bool(result["normalized_landmarks"]),
        })
    return rows


def _classification_metrics(
    predictions: list[dict],
    thresholds: tuple[float, ...],
) -> list[dict]:
    total = len(predictions)
    candidate_correct = sum(row["candidate_correct"] for row in predictions)
    metrics = []
    for threshold in thresholds:
        accepted = [
            row for row in predictions
            if row["candidate"] is not None
            and row["confidence"] is not None
            and row["confidence"] >= threshold
        ]
        correct_accepted = sum(row["candidate_correct"] for row in accepted)
        metrics.append({
            "confidence_threshold": threshold,
            "images": total,
            "accepted": len(accepted),
            "coverage": len(accepted) / total,
            "accepted_correct": correct_accepted,
            "accepted_accuracy": (
                correct_accepted / len(accepted) if accepted else None
            ),
            "candidate_correct": candidate_correct,
            "candidate_accuracy": candidate_correct / total,
        })
    return metrics


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
        "--confidence-thresholds",
        type=parse_float_list,
        default=DEFAULT_THRESHOLDS,
        metavar="T,...",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BACKEND_DIR / "output" / "classification-real",
    )
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be zero or a positive integer.")
    if any(not 0.25 <= threshold <= 1 for threshold in args.confidence_thresholds):
        parser.error("Confidence thresholds must be between 0.25 and 1.")

    selected = sample_labeled_images(args.dataset, args.samples, args.seed)
    analyses = analyze_images(selected, args.yolo, args.hand_model)
    predictions = _prediction_rows(analyses, args.dataset)
    metrics = _classification_metrics(predictions, args.confidence_thresholds)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "classification_predictions.csv", predictions)
    _write_csv(args.output_dir / "classification_metrics.csv", metrics)
    write_svg_chart(
        args.output_dir / "classification_evaluation.svg",
        title="Real-image classification results",
        subtitle=(
            f"{len(predictions)} real color images; balanced across available "
            "letter folders; no-hand predictions count as incorrect"
        ),
        x_label="Minimum YOLO confidence score",
        x_values=[row["confidence_threshold"] for row in metrics],
        series=[
            ("Accepted accuracy", [
                row["accepted_accuracy"] for row in metrics
            ], "#2563eb"),
            ("Coverage", [row["coverage"] for row in metrics], "#16a34a"),
            ("All-candidate accuracy", [
                row["candidate_accuracy"] for row in metrics
            ], "#9333ea"),
        ],
    )

    baseline = _classification_metrics(predictions, (PRODUCTION_THRESHOLD,))[0]
    print(
        f"Classification score: {baseline['candidate_correct']}/{len(predictions)} "
        f"top guesses correct ({baseline['candidate_accuracy']:.1%})."
    )
    accuracy = (
        f"{baseline['accepted_accuracy']:.1%}"
        if baseline["accepted_accuracy"] is not None else "n/a"
    )
    print(
        f"At confidence >= {PRODUCTION_THRESHOLD:.2f}: accepted accuracy "
        f"{accuracy} ({baseline['accepted_correct']}/{baseline['accepted']}), "
        f"coverage {baseline['coverage']:.1%}."
    )
    print(f"Saved real-data classification chart and CSV files to {args.output_dir}")


if __name__ == "__main__":
    main()
