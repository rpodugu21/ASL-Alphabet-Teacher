# Feedback

Compares a user's hand with the ground-truth hand of a letter and measures
every difference, so the feedback step can explain what to fix.

| File | Step | What it does |
|---|---|---|
| `normalize.py` | 3b (David) | Moves, scales, and (if needed) mirrors the user's landmarks onto the ground truth |
| `signage_err.py` | 3c (Raghav) | Measures how the normalized hand differs from the ground truth |

Ground truth lives in `backend/data/ground_truth/ground_truth_<LETTER>.json`.

## How it is called

```python
from feedback.normalize import load_ground_truth, normalize_payload
from feedback.signage_err import compute_errors

gt = load_ground_truth("B")
normalized = normalize_payload(hand, "B", sample_image_size=(1280, 720),
                               reference_image_size=(200, 200))
errors = compute_errors(normalized, gt,
                        user_world=hand["world_landmarks"],
                        ref_world=gt["world_landmarks"])
```

`hand` is one entry of a capture's `"hands"` list (saved by `server.py` in
`backend/data/raw/`). The server does the same thing at
`GET /api/errors/<capture name>?letter=B`.

`compute_errors` reads no files and runs only when called. It returns a plain
dict that can go straight into `json.dumps`. Pass `include_labels=False` to get
numbers only.

## Basics

**Normalization (`normalize.py`).** Before comparing, the user's hand is put
in the ground truth's frame:
- **Position:** the palm center (wrist + four finger bases) is moved onto the ground truth's.
- **Size:** the hand is scaled uniformly so wrist → middle-finger base matches.
  Every point is scaled by the same amount, so the hand's shape is unchanged.
- **Hand side:** mirrored left/right if MediaPipe's left/right labels differ.

It does **not** rotate the hand. `signage_err.py` measures rotation itself.

**Axes (MediaPipe).** x = left–right on screen, y = up–down on screen,
z = depth (negative = closer to the camera). z is estimated by MediaPipe from
one photo, so anything using z is less reliable than x/y.

**Rotations.**
- **Roll:** turning across the flat image, like a clock hand. Nothing moves
  closer or farther. Uses x/y only, so it is reliable.
- **Pitch:** tipping toward or away from the camera, like a nod. Uses z.
- **Yaw:** twisting around the forearm, like a doorknob, so the camera sees more
  of the palm's edge or back. Palm only: a single bone can't show twisting.

**Ratio.** A distance divided by palm length (wrist → middle-finger base).
Using ratios means hand size and distance from the camera don't matter, only
shape. `0.25` = a quarter of a palm length.

## Fields in every measurement

| Field | Meaning |
|---|---|
| `landmark_ids` | MediaPipe landmark indices used |
| `user_value` | Measurement on the user's hand |
| `ref_value` | Same measurement on the ground truth |
| `user_minus_ref` | The error. Its sign says which way the user is off |
| `user_vs_ref` | The error as a phrase, e.g. `"fingertips 0.40 palm lengths closer together than ref"` |
| `unit` | `deg` or `palm_len_ratio` |
| `confidence` | 0–1, on depth-based values only (see below) |

The output's `conventions` block lists what a positive sign means in each section.

## Sections

### `palm_rot`: how the whole palm is turned
**Error type:** rotation-angle difference (degrees). Roll comes from a 2D
Kabsch / Procrustes rotation fit; pitch and yaw come from tilt angles
(`atan2` of depth vs. on-screen length), checked against 2D shape ratios.
- **`roll`:** the single rotation that best lines up the user's 5 palm points
  (wrist + finger bases) with the ground truth's. This is a 2D Kabsch / Procrustes
  fit. Only palm points are used, so bent fingers can't distort it. The user's
  hand is then **un-rolled** before the bone and position sections, so a tilted
  hand is reported once here instead of as an error in every finger.
- **`pitch`:** how much the palm's length line (wrist → middle-finger base) tips
  out of the screen. It also reports the palm's on-screen length-to-width ratio,
  because a pitched palm looks shorter.
- **`yaw`:** the same calculation using the palm's width line (index base →
  pinky base). A twisted palm looks narrower.

### `joint_angle`: bend at each of the 15 joints
**Error type:** joint-angle difference (degrees), the joint-angle part of the
weighted method. The angle between two bone vectors is computed with `atan2`.

Each joint uses three landmarks: the joint and its two neighbours. The bend is
the turn from the bone coming in to the bone going out (0° = straight). Joint
bends don't depend on where the hand is, its size, or its roll.
- **`roll`:** the bend as seen on the flat image, e.g. a finger hooked sideways.
- **`pitch`:** the bend toward or away from the camera, e.g. curling a finger into
  a palm that faces the camera. On screen that mostly just makes the finger look
  shorter, so this part needs z.
- **`flexion`** measures the unsigned 3D angle between the bones. A larger
  angle in the sample means the joint is more bent than in the reference.
  The feedback uses this at finger hinges to choose “curl” or “straighten.”
  With world landmarks it checks that the image landmarks support the direction.
  The signed image-plane roll difference uses the shortest turn across ±180°.

### `bone_angle_err`: how far each of the 20 bones must rotate
**Error type:** cosine similarity between bone vectors, reported as an angle
(degrees): `arccos` of the normalized dot product. `len_ratio` is a distance ratio.

Each bone is an arrow from one landmark to the next, compared after the palm
roll is removed. Measuring per bone keeps an error where it starts: a wrong
knuckle shows up in the bone after it, not in every point further down.
- **`total_deg_off`:** full angle between the user's and the ground-truth arrow (dot product).
- **`roll` / `pitch`:** the on-screen part and the toward/away-from-camera part of that turn.
- **`len_ratio`:** the bone's on-screen length as a ratio. A bone tipped toward or
  away from the camera looks shorter. This needs no z, so it backs up `pitch`.

### `fingertip_dist_err`: gaps between fingertips
**Error type:** Euclidean distance ratio (palm lengths), the finger-distance-ratio
part of the weighted method.

On-screen distance between two fingertips, as a ratio. Covers thumb to each
fingertip (contact, e.g. O and F) and neighbouring fingertips (held together vs. apart).

### `thumb_joint_dist_err`: where the thumb rests
**Error type:** Euclidean distance ratio (palm lengths), the same method as
`fingertip_dist_err`.

On-screen distance from the thumb tip to the index base, index middle knuckle,
and middle-finger middle knuckle, as a ratio. Separates A, S, T, M and N, which
differ mainly in thumb placement.

### `finger_spread_angle_err`: fanning between neighbouring fingers
**Error type:** signed angle difference (degrees) between two bone vectors,
computed with `atan2`.

On-screen angle between two neighbouring fingers' base bones (knuckle → middle
knuckle). Base bones are used so curling doesn't change the spread. Positive =
angled apart (V), about 0 = together (U), negative = angled together or crossed (R).

### `landmark_pos_err`: leftover position error
**Error type:** Euclidean distance (palm lengths) between matching landmarks,
the baseline method, applied after Procrustes palm alignment.

On-screen distance of every landmark from its ground-truth position, as a ratio,
after the palms are centered and the roll is removed. Plus `MEAN`. A catch-all
for anything the sections above miss. Distance only, no direction.

### `meas_reliable`: can the finger sections be trusted?
**Error type:** none; these are true/false checks. A 2D cross-product sign
test, plus thresholds on the palm pitch and yaw errors.
- **`palm_flipped`:** the back of the hand faces the camera. Detected because the
  on-screen order of the index and pinky bases around the wrist flips. Needs no z.
- **`large_pitch` / `large_yaw`:** the palm is tipped or twisted past 30° (a
  placeholder limit), which distorts on-screen finger shapes.
- **`joint_angle_ok` / `bone_angle_ok`:** false when any flag above is true. The
  feedback step should then correct the palm first.

A nearly edge-on palm can reverse its apparent side with a few pixels of
movement. A reversal needs clear palm projections on both hands to trigger a
turn-over instruction. An ambiguous reversal between a clear and an edge-on
view sets `ambiguous_palm_side`.

## Confidence

Depth-based values (`pitch`, `yaw`) get a `confidence` from 0 to 1. It compares
two independent estimates of the same tilt:
1. **From z:** MediaPipe's depth estimate.
2. **From 2D shape:** how much shorter something looks on screen (a part tipped
   by angle *t* looks cos(*t*) times its full length).

If they agree, confidence is near 1. If they differ by 90° or more, it's 0.
The palm `roll` confidence is how well the palm points line up after the fit.

## Learner-facing feedback

The feedback builder suppresses small differences before suggesting a
correction. Its current starting thresholds are:

| Measurement | Minimum difference |
|---|---:|
| Palm roll | 35° |
| Palm pitch or yaw | 40° |
| Finger-joint bend | 40° |
| Base-to-tip reach and aligned fingertip displacement | 0.25 palm lengths each |
| Fingertip or thumb spacing | 0.35 palm lengths |
| Finger spread | 30° |
| Overall landmark position | 0.18 palm lengths |

These are initial values, not validated accuracy guarantees; tune them using
labeled webcam examples. Corrections use qualitative amounts ("a little",
"noticeably", or "a lot") instead of exposing angle measurements to learners.
Depth-based finger feedback still requires adequate measurement confidence.

For **U**, the palm check is followed by four handshape checks. The index
and middle fingers should extend along the palm, lie side by side, and have
no pronounced hook. The ring finger and pinky should be folded, with the
thumb resting across them. The signed side-to-side distance between the
raised fingertips is divided by their base-knuckle spacing, so the middle
finger can be longer. For each folded finger, the system checks whether
the tip hangs toward the wrist below the thumb and the last knuckle extends
past the thumb on the pinky side. If both fingers need to curl farther, the
learner gets one instruction covering both. [HandSpeak's U reference](https://www.handspeak.com/word/2480/)

Both capture and live responses return `feedback.lines`. Each instruction
should describe a movement the learner can make while looking at their own hand.
A `correct` result
means the pose met the checks within tolerance. A `retry` result requests a
clearer view if the system cannot identify a reliable correction. Live mode
uses the mirrored preview for clockwise and counterclockwise cues. The
percentage shown on a saved photo is the classifier's recognition score.
