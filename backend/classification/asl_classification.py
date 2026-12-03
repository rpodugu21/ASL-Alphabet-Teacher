"""Analyze a still image for the Sign Language Teacher capture pipeline."""

from __future__ import annotations

import argparse
import json
from math import ceil, floor
from pathlib import Path
from string import ascii_uppercase
from threading import Lock

import numpy as np


STATIC_LETTERS = set(ascii_uppercase) - {"J", "Z"}


class HandAnalyzer:
    """Load local model assets once, then analyze unmirrored RGB captures."""

    def __init__(self, yolo_weights, hand_model, *, min_score=0.75, image_size=416,
                 crop_margin=0.25, landmark_crop=0.7):
        if not 0.25 <= min_score <= 1:
            raise ValueError("min_score must be between 0.25 and 1")
        if image_size < 32 or image_size % 32:
            raise ValueError("image_size must be a positive multiple of 32")
        if crop_margin < 0:
            raise ValueError("crop_margin cannot be negative")

        yolo_weights = Path(yolo_weights).resolve(strict=True)
        hand_model = Path(hand_model).resolve(strict=True)
        import mediapipe as mp
        from ultralytics import YOLO

        self._mp = mp
        self._detector = YOLO(str(yolo_weights), task="detect")
        names = self._detector.names
        if isinstance(names, dict):
            names = names.values()
        if not STATIC_LETTERS.issubset(str(name).strip().upper() for name in names):
            raise ValueError("The YOLO weights must recognize ASL letters A–Y, excluding J.")

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(hand_model), delegate=mp.tasks.BaseOptions.Delegate.CPU
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._lock = Lock()
        self._min_score = min_score
        self._image_size = image_size
        self._crop_margin = crop_margin
        # Second-try crop: half its side = landmark extent × landmark_crop
        self._landmark_crop = landmark_crop

    def close(self):
        """Release the MediaPipe model when the process no longer needs it."""
        with self._lock:
            self._landmarker.close()

    def _detect_landmarks(self, rgb):
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        return self._landmarker.detect(image)

    def analyze(self, rgb: np.ndarray, *, image_name: str) -> dict:
        """Return the existing capture fields and a predicted letter, if accepted."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("Expected a nonempty H × W × 3 RGB uint8 image")
        height, width = rgb.shape[:2]
        left, top, right, bottom = 0, 0, width, height
        letter, score, hand_box = None, None, None

        with self._lock:
            letter, score, hand_box = self._classify(rgb)
            if hand_box is not None:
                x1, y1, x2, y2 = hand_box
                pad_x = (x2 - x1) * self._crop_margin
                pad_y = (y2 - y1) * self._crop_margin
                left = max(0, floor(x1 - pad_x))
                top = max(0, floor(y1 - pad_y))
                right = min(width, ceil(x2 + pad_x))
                bottom = min(height, ceil(y2 + pad_y))
                if right <= left or bottom <= top:
                    raise ValueError("The detected hand box has no usable image area")

            landmarks = self._detect_landmarks(rgb[top:bottom, left:right])
            cropped = (left, top, right, bottom) != (0, 0, width, height)
            if cropped and not landmarks.hand_landmarks:
                full = self._detect_landmarks(rgb)
                if len(full.hand_landmarks) > 1:
                    landmarks = full
                elif len(full.hand_landmarks) == 1:
                    points = full.hand_landmarks[0]
                    center_x = width * sum(p.x for p in points) / len(points)
                    center_y = height * sum(p.y for p in points) / len(points)
                    if left <= center_x < right and top <= center_y < bottom:
                        landmarks = full
                        left, top, right, bottom = 0, 0, width, height

        payload = {
            "image": image_name,
            "predicted_letter": None,
            "candidate_letter": letter,
            "classification_score": score,
            "classified_from": "frame" if letter else None,
            "status": "no_hand",
            "hand_box_xyxy": hand_box,
            "handedness": None,
            "normalized_landmarks": [],
            "world_landmarks": [],
        }
        if not landmarks.hand_landmarks:
            if hand_box is not None:
                payload["status"] = "landmarks_unavailable"
            return payload
        if len(landmarks.hand_landmarks) != 1:
            payload["status"] = "multiple_hands"
            return payload

        category = landmarks.handedness[0][0]
        crop_width, crop_height = right - left, bottom - top
        payload["handedness"] = {
            "category": category.category_name,
            "confidence": float(category.score),
            "index": int(category.index),
        }
        payload["normalized_landmarks"] = [
            {
                "id": i,
                "x": (left + float(point.x) * crop_width) / width,
                "y": (top + float(point.y) * crop_height) / height,
                "z": float(point.z) * crop_width / width,
            }
            for i, point in enumerate(landmarks.hand_landmarks[0])
        ]
        payload["world_landmarks"] = [
            {"id": i, "x": float(point.x), "y": float(point.y), "z": float(point.z)}
            for i, point in enumerate(landmarks.hand_world_landmarks[0])
        ]
        payload["classified_from"] = "frame"
        # Classify again on the hand alone. In a webcam frame the hand is
        # small (often under a fifth of the width), and YOLO shrinks the whole
        # frame to image_size pixels, so it barely sees the fingers and often
        # guesses Q or J with high confidence. Cut a square around the
        # landmarks MediaPipe just found and classify that.
        xs = [p["x"] * width for p in payload["normalized_landmarks"]]
        ys = [p["y"] * height for p in payload["normalized_landmarks"]]
        half = max(max(xs) - min(xs), max(ys) - min(ys)) * self._landmark_crop
        center_x, center_y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        x0, y0 = max(0, floor(center_x - half)), max(0, floor(center_y - half))
        x1, y1 = min(width, ceil(center_x + half)), min(height, ceil(center_y + half))
        with self._lock:
            crop_letter, crop_score, crop_box = self._classify(rgb[y0:y1, x0:x1])
        # Trust the hand crop whenever YOLO finds something in it; keep the
        # whole-frame result only when the crop gives nothing.
        if crop_score is not None:
            letter, score = crop_letter, crop_score
            # Box back in whole-photo pixels
            payload["hand_box_xyxy"] = [crop_box[0] + x0, crop_box[1] + y0,
                                        crop_box[2] + x0, crop_box[3] + y0]
            payload["classification_score"] = score
            payload["classified_from"] = "hand_crop"

        # Best guess even when it is not accepted, so the UI can say what it saw
        payload["candidate_letter"] = letter
        if self._accepted(letter, score):
            payload["status"] = "ok"
            payload["predicted_letter"] = letter
        else:
            payload["status"] = "uncertain_letter"
        return payload

    def _accepted(self, letter, score):
        return letter in STATIC_LETTERS and score is not None and score >= self._min_score

    def _classify(self, rgb):
        """YOLO's most confident (letter, score, box) in an RGB image, or Nones."""
        # Ultralytics treats a NumPy image as BGR. MediaPipe expects RGB.
        result = self._detector.predict(
            rgb[..., ::-1].copy(), imgsz=self._image_size,
            conf=0.25, iou=0.45, verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or not len(boxes):
            return None, None, None
        index = int(boxes.conf.argmax().item())
        letter = str(result.names[int(boxes.cls[index].item())]).strip().upper()
        return letter, float(boxes.conf[index].item()), boxes.xyxy[index].tolist()


def main():
    import sys

    from PIL import Image, ImageOps

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="JPEG or PNG capture")
    parser.add_argument("--yolo", required=True, type=Path, help="Local ASL YOLO weights")
    parser.add_argument("--hand-model", required=True, type=Path, help="MediaPipe .task file")
    parser.add_argument("--min-score", default=0.75, type=float)
    parser.add_argument("--image-size", default=416, type=int)
    parser.add_argument("--output", type=Path, help="Path for the capture JSON")
    args = parser.parse_args()

    with Image.open(args.image) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    analyzer = HandAnalyzer(
        args.yolo, args.hand_model, min_score=args.min_score, image_size=args.image_size
    )
    try:
        result = analyzer.analyze(rgb, image_name=args.image.name)
    finally:
        analyzer.close()

    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
        print(f"{args.image.name}: {result['status']} {result['predicted_letter'] or ''}".rstrip())
    else:
        sys.stdout.write(output)


if __name__ == "__main__":
    main()
