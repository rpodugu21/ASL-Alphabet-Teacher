"""Local server for the ASL Alphabet Teacher.

Serves the frontend. For each captured photo it runs classification/ (YOLO
predicts the letter and crops the hand, then MediaPipe Hand Landmarker finds
the 21 landmarks) and stores the photo with the result in backend/data/raw/ as
<name>.png + <name>.json. Compares a saved capture with the predicted letter's
ground truth through feedback/.

Run:  python backend/server.py   then open http://localhost:5000
"""

import io
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_from_directory
from PIL import Image

from classification.asl_classification import HandAnalyzer
from feedback.feedback import evaluate_feedback
from feedback.normalize import NormalizationError, load_ground_truth

BACKEND_DIR = Path(__file__).resolve().parent
ROOT = BACKEND_DIR.parent
FRONTEND_DIR = ROOT / "frontend"
RAW_DIR = BACKEND_DIR / "data" / "raw"
MODEL_PATH = BACKEND_DIR / "models" / "hand_landmarker.task"
YOLO_PATH = BACKEND_DIR / "models" / "asl_yolo.pt"

# Capture names look like 2026-10-28_14-03-22-512
NAME_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d{3}")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# (width, height) of the Kaggle ASL Alphabet images the ground truth came from
GROUND_TRUTH_IMAGE_SIZE = (200, 200)

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

# Loaded once when the server starts: loading YOLO and MediaPipe takes seconds.
# HandAnalyzer has its own lock, so requests on different threads take turns.
# min_score 0.7: picked from 25 webcam photos (11/29). Correct hand-crop
# letters scored about 0.68-0.91; most wrong guesses scored under 0.7.
# Re-check with more labeled webcam photos.
analyzer = HandAnalyzer(YOLO_PATH, MODEL_PATH, min_score=0.7)
name_lock = threading.Lock()


def annotate(image_path):
    """Classify the letter and find the hand's landmarks in a saved photo.

    Keeps the original annotation format ("width", "height", "model", "hands"),
    so the photo viewer and /api/errors work unchanged, and adds the
    classification fields from classification/asl_classification.py.
    """
    with Image.open(image_path) as image:
        # The browser sends RGBA PNGs; YOLO and MediaPipe both need plain RGB.
        rgb = np.asarray(image.convert("RGB"))
    return annotate_rgb(rgb, image_path.name)


def annotate_rgb(rgb, image_name):
    """annotate() for an image already in memory (used by live mode too)."""
    height, width = rgb.shape[:2]
    result = analyzer.analyze(rgb, image_name=image_name)

    # HandAnalyzer returns landmarks only when it found exactly one hand.
    # Each hand uses the same format as the ground-truth files in
    # data/ground_truth/, so it can be passed straight to feedback/normalize.py.
    # Landmarks are relative to the whole photo (the YOLO crop is undone).
    # MediaPipe assumes a mirrored (selfie) image. Our photos are not mirrored,
    # so the handedness label is the opposite of the signer's actual hand. The
    # ground truth was labeled the same way (unmirrored photos), so the labels
    # stay consistent for normalize.py's left/right check.
    hands = []
    if result["normalized_landmarks"]:
        hands.append({
            "handedness": result["handedness"],
            "normalized_landmarks": result["normalized_landmarks"],
            "world_landmarks": result["world_landmarks"],
        })

    return {
        "width": width,
        "height": height,
        "image": image_name,
        "model": [YOLO_PATH.name, MODEL_PATH.name],
        "hands": hands,
        # "ok" = a letter was accepted. Otherwise no feedback should be given:
        # "no_hand", "landmarks_unavailable", "multiple_hands", "uncertain_letter".
        "status": result["status"],
        "predicted_letter": result["predicted_letter"],
        # YOLO's best guess even when it was not accepted (only for display)
        "candidate_letter": result.get("candidate_letter"),
        "classification_score": result["classification_score"],
        "classified_from": result.get("classified_from"),
        "hand_box_xyxy": result["hand_box_xyxy"],
    }


def new_name():
    with name_lock:
        while True:
            now = datetime.now()
            name = now.strftime("%Y-%m-%d_%H-%M-%S-") + f"{now.microsecond // 1000:03d}"
            if not (RAW_DIR / f"{name}.png").exists():
                return name


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.post("/api/capture")
def capture():
    """Save a PNG photo to backend/data/raw/, annotate it, and return the annotation."""
    data = request.get_data()
    if not data.startswith(PNG_SIGNATURE):
        abort(400, "Expected a PNG image")

    name = new_name()
    image_path = RAW_DIR / f"{name}.png"
    image_path.write_bytes(data)

    annotation = {"image": image_path.name, **annotate(image_path)}
    (RAW_DIR / f"{name}.json").write_text(json.dumps(annotation, indent=2))
    return jsonify(name=name, annotation=annotation)


@app.get("/api/captures")
def list_captures():
    """Names of saved photos, oldest first."""
    names = sorted(p.stem for p in RAW_DIR.glob("*.png") if NAME_PATTERN.fullmatch(p.stem))
    return jsonify(names)


@app.get("/api/captures/<filename>")
def get_capture(filename):
    """A saved photo (<name>.png) or its annotation (<name>.json)."""
    name, _, ext = filename.rpartition(".")
    if not NAME_PATTERN.fullmatch(name) or ext not in ("png", "json"):
        abort(404)
    return send_from_directory(RAW_DIR, filename, max_age=0)


@app.get("/api/errors/<name>")
def capture_errors(name):
    """Compare a saved capture's hand with the predicted letter's ground truth.

    Usage: /api/errors/<name>. The letter comes from the classifier's
    "predicted_letter". For testing, /api/errors/<name>?letter=B overrides it.
    Runs feedback.py (normalize.py, signage_err.py, text corrections), saves the result next to the
    capture as <name>_errors.json, and returns it.
    """
    path = RAW_DIR / f"{name}.json"
    if not NAME_PATTERN.fullmatch(name) or not path.exists():
        abort(404)
    capture = json.loads(path.read_text())
    if not capture["hands"]:
        abort(422, "No hand detected in this capture")
    # Only one hand is saved now; max() still works if older captures have two
    hand = max(capture["hands"], key=lambda h: h["handedness"]["confidence"])

    letter = request.args.get("letter", "").strip()
    if not letter:
        # Captures saved before the classifier was added have no "status"
        if capture.get("status") != "ok":
            abort(422, f"No letter was recognized ({capture.get('status', 'not classified')})")
        letter = capture["predicted_letter"]
    try:
        evaluated = measure_errors(capture, hand, letter)
    except NormalizationError as error:
        abort(400, str(error))

    # normalized landmarks, errors, and feedback (text corrections)
    result = {"name": name, "letter": letter.strip().upper(), **evaluated}
    # Saved only when feedback is requested; a later request replaces it
    (RAW_DIR / f"{name}_errors.json").write_text(json.dumps(result, indent=2))
    return jsonify(result)


def measure_errors(capture, hand, letter):
    """feedback.py (normalize.py, then signage_err.py, then text corrections):
    how the hand differs from the letter's ground truth. Returns
    { normalized, errors, feedback }. Raises NormalizationError if the letter
    or hand is unusable."""
    ground_truth = load_ground_truth(letter)
    return evaluate_feedback(
        hand,
        letter,
        ground_truth,
        sample_image_size=(capture["width"], capture["height"]),
        reference_image_size=GROUND_TRUTH_IMAGE_SIZE,
        user_world=hand["world_landmarks"],
        ref_world=ground_truth["world_landmarks"],
    )


@app.post("/api/live")
def live():
    """Live mode: analyze one camera frame without saving anything.

    Takes a PNG or JPEG frame and returns { annotation, letter, errors, feedback }.
    errors and feedback are null unless a letter was accepted (annotation.status == "ok").
    """
    try:
        with Image.open(io.BytesIO(request.get_data())) as image:
            rgb = np.asarray(image.convert("RGB"))
    except (OSError, ValueError):
        abort(400, "Expected a PNG or JPEG image")

    annotation = annotate_rgb(rgb, "live")
    letter, errors, feedback = annotation["predicted_letter"], None, None
    if annotation["status"] == "ok":
        try:
            evaluated = measure_errors(annotation, annotation["hands"][0], letter)
            errors, feedback = evaluated["errors"], evaluated["feedback"]
        except NormalizationError:
            pass  # e.g. no ground truth for this letter yet; still show the letter
    return jsonify(annotation=annotation, letter=letter, errors=errors, feedback=feedback)


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # macOS uses port 5000 for AirPlay Receiver; run with PORT=5001 there
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")))
