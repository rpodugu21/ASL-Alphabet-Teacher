# Backend
start backend server: 
* cd into main Project folder
* install once: `python -m pip install -r backend/requirements.txt` (Python 3.12)
* run: 
  * Windows: `.venv\Scripts\python backend\server.py`
  * macOS: `.venv/bin/python backend/server.py`

Each capture goes through `classification/` (YOLO letter + MediaPipe landmarks,
models in `models/`), then `/api/errors/<name>` compares it with the predicted
letter's ground truth through `feedback/`. Add `?letter=B` to test another letter.

The backend contains the hand-landmark comparison pipeline for the ASL
Alphabet Teacher:

```text
captured/pre-classified hand
        |
        v
normalize.py       align position, scale, and handedness
        |
        v
signage_err.py     calculate signed geometric differences
        |
        v
feedback.py        choose deterministic, human-readable corrections
```

The normalizer uses handedness internally. If the sample and reference have
opposite handedness, it mirrors the sample before calculating errors. This
prevents left/right differences from being reported as incorrect finger
placement. Handedness is not included in learner-facing feedback.

## Requirements

### Feedback tests and SVG reports

- Python 3.10 or newer
- The canonical reference files in `ground_truth_letters/`
- No third-party packages

### Camera server

The camera server additionally requires the packages in
[requirements.txt](./requirements.txt):

```bash
python3 -m pip install -r requirements.txt
```

The server also needs the MediaPipe model at:

```text
backend/models/hand_landmarker.task
```

The model is intentionally not committed to Git.

On Windows, WSL is recommended. Run commands from the repository root using
the Linux path:

```bash
cd /home/david/computer-vision/project
```

## Run the feedback report generator

Pre-classified JSON samples are already available in:

- `edge_samples/`
- `severe_samples/`

Generate one SVG report for every sample:

```bash
cd /home/david/computer-vision/project
python3 backend/test_feedback.py \
  --reports-dir backend/feedback_reports
```

Each report contains:

- The input hand
- The reference hand for the classified letter
- Palm roll, pitch, and yaw errors
- Mean landmark distance
- Human-readable feedback corrections

Open an individual report in a browser, for example:

```text
backend/feedback_reports/C_bent_ring.svg
```

Generated reports are ignored by Git. To use a different output directory:

```bash
python3 backend/test_feedback.py --reports-dir /tmp/asl-feedback-reports
```

To process only a selected sample directory from Python:

```python
from pathlib import Path
from test_feedback import generate_feedback_reports

generate_feedback_reports(
    sample_dirs=(Path("backend/edge_samples"),),
    output_dir=Path("backend/feedback_reports"),
)
```

## Run tests

From the repository root:

```bash
python3 -m unittest discover \
  -s backend \
  -p 'test*.py'
```

The tests cover:

- Deterministic correction priority
- Signed correction direction
- Suppression of unreliable finger measurements
- Correct/no-correction output
- Left-hand mirroring against a right-hand reference
- End-to-end processing of a pre-classified sample
- SVG report generation

## Generate sample inputs

The sample generator creates five regular cases and two severe cases for each
letter:

```bash
cd /home/david/computer-vision/project/backend
python3 make_edge_samples.py
```

This writes:

- `edge_samples/`: pose, scale, handedness, and bent-finger variations
- `severe_samples/`: larger pose and finger deviations

Generated samples use the selected hand side relative to each reference's
recorded handedness. The E reference is left-handed, so right-hand E samples
are mirrored while left-hand E samples retain the reference orientation.

The generated samples are pre-classified. Their `classification` field selects
the reference letter, and `source_ground_truth` contains the reference
landmarks used by the test driver.

## Normalize-only visual comparisons

The older normalization visualization can be run for one sample:

```bash
python3 backend/test_normalize.py \
  --input backend/edge_samples/B_bent_ring.json \
  --save B_bent_ring_normalization.svg
```

The SVG shows the original input, normalized input, and ground-truth hand.

## Evaluate real images

Both evaluators use the local test set at
`~/computer-vision/datasets/test-sets` by default. They read only `color_*`
images in letter-named folders; depth images are ignored. The default sample
contains 100 images balanced across the available classes. Use `--samples 0`
to process every color image, or `--dataset /path/to/test-sets` to select a
different local dataset.

Evaluate classifier accuracy and confidence coverage:

```bash
python3 backend/evaluate_classification.py
python3 backend/evaluate_classification.py --samples 1000 --seed 42
python3 backend/evaluate_classification.py \
  --confidence-thresholds 0.4,0.55,0.7,0.8
```

The classification score counts every image, including images where no
candidate was found. The report also shows accepted accuracy and coverage at
the server's `0.70` confidence threshold. Results are saved under
`backend/output/classification-real/`.

Evaluate feedback behavior on those real images:

```bash
python3 backend/evaluate_feedback.py
python3 backend/evaluate_feedback.py --samples 1000 --seed 42
python3 backend/evaluate_feedback.py \
  --threshold-scales 0.5,0.75,1,1.5,2
```

This runs the feedback pipeline using each image folder's letter as its
reference, then plots correction trigger rates at different threshold
multipliers. Images without usable hand landmarks are reported as unavailable
and excluded from feedback trigger-rate denominators. Results are saved under
`backend/output/feedback-real/`.

The letter folders do not label whether a correction is actually warranted.
Therefore the feedback report measures trigger rates and detection coverage;
it cannot compute feedback accuracy or identify an optimal threshold. The
previous generated near-reference/severe cases are synthetic and are not used
by either real-image evaluator.

The Makefile can regenerate and compare all sample sets:

```bash
cd /home/david/computer-vision/project/backend
make all
```

Targets:

```bash
make samples          # Generate edge_samples/ and severe_samples/
make normalize        # Normalize sample_sets/
make normalize-edge   # Normalize edge_samples/
make normalize-severe # Normalize severe_samples/
make clean-output     # Remove generated samples and normalization SVGs
```

The Makefile's normalization output is written to:

- `output/`
- `output/edge/`
- `output/severe/`

The feedback report generator is separate from `make all`; run the
`test_feedback.py --reports-dir ...` command above when feedback reports are
needed.

## Input payload format

A pre-classified payload contains 21 MediaPipe landmarks:

```json
{
  "classification": "B",
  "handedness": {
    "category": "Right",
    "confidence": 1.0,
    "index": 1
  },
  "normalized_landmarks": [
    {"id": 0, "x": 0.54, "y": 0.91, "z": 0.00}
  ]
}
```

The example is abbreviated. A real payload must contain all landmarks with
IDs `0` through `20`, or 21 landmarks in MediaPipe order.

Captured server annotations use the same structure inside each entry of the
`hands` array and additionally contain `world_landmarks`.

## Normalization

`feedback.normalize.normalize_payload()` aligns the input with the selected
reference:

1. Validates all 21 landmarks and finite `x`, `y`, and `z` values.
2. Corrects unequal image-axis units when image dimensions are supplied.
3. Calculates the palm center from landmarks `0, 5, 9, 13, 17`.
4. Mirrors the sample horizontally when handedness differs.
5. Uniformly scales using wrist-to-middle-MCP distance (`0` to `9`).
6. Translates the sample into the reference coordinate frame.

It does not force the user's joints to match the reference and does not remove
rotation. Rotation is measured by the error calculator.

For image landmarks, pass both image sizes:

```python
from feedback.normalize import normalize_payload

normalized = normalize_payload(
    hand,
    "B",
    ground_truth,
    sample_image_size=(1280, 720),
    reference_image_size=(200, 200),
)
```

Do not mix image landmarks and world landmarks. Omit image sizes when the
coordinates already use equal axis units.

## Error calculation

`feedback.signage_err.compute_errors()` compares normalized input landmarks
with the reference. Every signed measurement uses:

```text
user_minus_ref = user_value - ref_value
```

The output includes:

- `palm_rot`: palm roll, pitch, and yaw
- `joint_angle`: bend differences at the 15 joints
- `bone_angle_err`: direction and length differences for 20 bones
- `fingertip_dist_err`: fingertip gaps
- `thumb_joint_dist_err`: thumb placement
- `finger_spread_angle_err`: neighboring finger spread
- `landmark_pos_err`: residual landmark distances
- `meas_reliable`: whether palm/finger measurements are trustworthy

Distances are normalized to palm length. Angles are in degrees. Depth-based
measurements include a confidence value because MediaPipe depth is estimated
from one image.

Example:

```python
from feedback.signage_err import compute_errors

errors = compute_errors(
    normalized,
    ground_truth,
    user_world=hand.get("world_landmarks"),
    ref_world=ground_truth.get("world_landmarks"),
)
```

## Deterministic feedback

`feedback.feedback.build_feedback()` consumes only the calculated error object.
It does not recalculate geometry or use a language model.

Corrections are selected by priority:

1. Palm orientation reliability
2. Palm roll, pitch, and yaw
3. Finger bending and reach
4. Fingertip spacing, thumb placement and finger spread

Only the highest-ranked corrections are returned, with a default maximum of
three, with one instruction per affected finger. U uses raised-finger
alignment, folded-finger reach and thumb placement after the palm check.
If the measurements give too little evidence to choose a correction or
confirm a match, the result uses `status: "retry"` and a line asking for
another view.

Example:

```python
from feedback.feedback import build_feedback

feedback = build_feedback(errors)
```

The result has this shape:

```json
{
  "status": "needs_correction",
  "corrections": [
    {
      "type": "finger_spacing",
      "priority": 3,
      "score": 1.5,
      "measurement": "fingertip_dist_err.RING_PINKY",
      "error": -0.525,
      "message": "Move your ring finger and pinky farther apart."
    }
  ],
  "lines": [
    "Move your ring finger and pinky farther apart."
  ]
}
```

For a good match:

```json
{
  "status": "correct",
  "corrections": [],
  "lines": ["Good match. Hold this hand position."]
}
```

The thresholds are defined at the top of
[feedback.py](./feedback/feedback.py). They are initial values and should be
calibrated against labeled correct and incorrect samples.

## Complete Python driver

Use `evaluate_feedback()` when the caller should always perform normalization,
error calculation, and feedback in the correct order:

```python
from feedback.feedback import evaluate_feedback

result = evaluate_feedback(
    hand,
    "B",
    ground_truth,
    sample_image_size=(1280, 720),
    reference_image_size=(200, 200),
    user_world=hand.get("world_landmarks"),
    ref_world=ground_truth.get("world_landmarks"),
)

print(result["feedback"]["lines"])
```

The returned object contains:

- `normalized`
- `errors`
- `feedback`

## Camera server

Start the local Flask server from the repository root:

```bash
python3 backend/server.py
```

Then open:

```text
http://localhost:5000
```

The server:

- Serves the frontend
- Captures PNG images
- Runs MediaPipe Hand Landmarker
- Saves captures under `backend/data/raw/`
- Compares a capture with a selected letter

Relevant endpoints:

```text
POST /api/capture
GET  /api/captures
GET  /api/captures/<timestamp>.png
GET  /api/captures/<timestamp>.json
GET  /api/errors/<timestamp>?letter=B
```

The error endpoint runs the complete driver and returns:

```json
{
  "name": "2026-10-28_14-03-22-512",
  "letter": "B",
  "errors": {},
  "feedback": {}
}
```

The exact capture name is returned by `POST /api/capture` and can also be
listed with `GET /api/captures`.

## Ground-truth and generated-data policy

The canonical letter references are:

```text
backend/ground_truth_letters/ground_truth_A.json
...
backend/ground_truth_letters/ground_truth_Z.json
```

The following are local/generated data and are ignored by Git:

- MediaPipe model files
- Source datasets and archives
- Captured photos and annotations
- Generated edge/severe samples
- Normalization output
- Feedback SVG reports

If a generated directory is missing, recreate it with
`make_edge_samples.py` or the report command described above.
