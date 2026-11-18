"""Test pose_error.py on David's synthetic samples and print a summary.

Generates edge_samples/ and severe_samples/ with make_edge_samples.py,
normalizes each sample with normalize.py, and compares it to its letter's
ground truth with the three error methods.

Run:  python backend/test_pose_error.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import make_edge_samples
from normalize import load_ground_truth, normalize_payload
from pose_error import FINGERS, compute_errors


BACKEND = Path(__file__).resolve().parent
LETTERS = [chr(code) for code in range(ord("A"), ord("Z") + 1)]
STATIC_LETTERS = [letter for letter in LETTERS if letter not in "JZ"]
METHODS = ("euclidean", "cosine", "weighted")


def overall(result: dict) -> dict[str, float]:
    return {
        "euclidean": result["euclidean"]["mean_error"],
        "cosine": result["cosine"]["mean_similarity"],
        "weighted": result["weighted"]["error"],
    }


def worst_finger(result: dict, method: str) -> str:
    if method == "cosine":
        per_finger = result["cosine"]["per_finger"]
        return min(per_finger, key=per_finger.get)
    if method == "weighted":
        per_finger = {f: v["error"] for f, v in result["weighted"]["per_finger"].items()}
    else:
        per_finger = result["euclidean"]["per_finger"]
    return max(per_finger, key=per_finger.get)


def rotated(payload: dict, degrees: float) -> dict:
    """Rotate a hand in the image plane about its wrist."""
    points = payload["normalized_landmarks"]
    cx, cy = points[0]["x"], points[0]["y"]
    angle = math.radians(degrees)
    return {**payload, "normalized_landmarks": [
        {**p,
         "x": cx + (p["x"] - cx) * math.cos(angle) - (p["y"] - cy) * math.sin(angle),
         "y": cy + (p["x"] - cx) * math.sin(angle) + (p["y"] - cy) * math.cos(angle)}
        for p in points
    ]}


def main() -> None:
    make_edge_samples.main()
    ground_truth = {letter: load_ground_truth(letter) for letter in LETTERS}

    # Sanity checks
    same = overall(compute_errors(ground_truth["B"], ground_truth["B"]))
    assert same == {"euclidean": 0.0, "cosine": 1.0, "weighted": 0.0}, same
    turned = overall(compute_errors(rotated(ground_truth["B"], 11), ground_truth["B"]))
    assert turned["weighted"] < 1e-9, turned
    print("\nGround truth vs itself:", {k: round(v, 4) for k, v in same.items()})
    print("Ground truth rotated 11 degrees:", {k: round(v, 4) for k, v in turned.items()})

    # Synthetic samples, grouped by case
    for folder in ("edge_samples", "severe_samples"):
        groups: dict[str, list[tuple[str, dict]]] = {}
        for path in sorted((BACKEND / folder).glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            letter = payload["classification"]
            result = compute_errors(normalize_payload(payload, letter), ground_truth[letter])
            groups.setdefault(path.stem.split("_", 1)[1], []).append((letter, result))

        print(f"\n{folder}")
        for case, items in groups.items():
            means = {m: sum(overall(r)[m] for _, r in items) / len(items) for m in METHODS}
            line = f"  {case:26s} " + "  ".join(f"{m} {v:.3f}" for m, v in means.items())
            bent = "index" if "index" in case else "ring" if "ring" in case else None
            if bent:
                hits = {m: sum(worst_finger(r, m) == bent for _, r in items) for m in METHODS}
                line += f"  | {bent} ranked worst: " + ", ".join(
                    f"{m} {n}/{len(items)}" for m, n in hits.items()
                )
            print(line)

    # Nearest ground-truth letter for each natural-pose sample
    correct = dict.fromkeys(METHODS, 0)
    for letter in STATIC_LETTERS:
        payload = json.loads((BACKEND / "edge_samples" / f"{letter}_pose.json").read_text(encoding="utf-8"))
        scores = {
            other: overall(compute_errors(normalize_payload(payload, other), ground_truth[other]))
            for other in STATIC_LETTERS
        }
        correct["euclidean"] += min(scores, key=lambda o: scores[o]["euclidean"]) == letter
        correct["cosine"] += max(scores, key=lambda o: scores[o]["cosine"]) == letter
        correct["weighted"] += min(scores, key=lambda o: scores[o]["weighted"]) == letter
    print(f"\nNearest letter correct (of {len(STATIC_LETTERS)}):", correct)

    # Example breakdown for one sample
    payload = json.loads((BACKEND / "edge_samples" / "B_bent_ring.json").read_text(encoding="utf-8"))
    result = compute_errors(normalize_payload(payload, "B"), ground_truth["B"])
    print("\nB_bent_ring per finger:")
    for finger in FINGERS:
        print(f"  {finger:6s} euclidean {result['euclidean']['per_finger'][finger]:.3f}"
              f"  cosine {result['cosine']['per_finger'][finger]:.3f}"
              f"  weighted {result['weighted']['per_finger'][finger]['error']:.3f}")
    for joint in result["weighted"]["joint_angles"]["ring"]:
        print(f"  ring {joint['joint']}: user {joint['user']:.1f} deg, "
              f"reference {joint['reference']:.1f} deg, difference {joint['difference']:+.1f}")


if __name__ == "__main__":
    main()
