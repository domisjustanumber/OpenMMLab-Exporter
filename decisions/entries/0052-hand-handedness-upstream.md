# 0052 — The MediaPipe hand label `Right` names the right hand of the person in an image that is not mirrored

**Status:** evidence, 2026-10-25 · **Script:** `scripts/hand_handedness_upstream.py` · **Data:**
COCO-WholeBody v1.0 val, COCO val2017 images · Extends question Qd (H3) of
[0041](0041-rtmw-wrist-gate.md).

This entry uses ASD-STE100 Simplified Technical English.

## Question

The MediaPipe-Exporter sidecar proposal `landmark-extra-outputs` states the physical side of the
handedness output `Identity_2` of the hand landmark model: "`Right` names the right hand of the
person in an image that is not mirrored, and the left hand of the person in a mirrored image."
OpenMMLab-Exporter 0041 measured this with the exported ONNX hand chain and the crop code of the
exporter. This entry measures it with the upstream MediaPipe library and no exporter code. It also
records the upstream files that give the label of each class.

## Result

The upstream `HandLandmarker` of `mediapipe` 1.1.1 runs end to end: the upstream palm detector, crop
and TFLite runtime. It runs on the 417 images of 0041, as is and mirrored left to right.

| Run | GT right, `q_right > 0.5` | GT left, `q_right > 0.5` | Difference |
|---|---|---|---|
| Not mirrored | 109 / 121 | 4 / 101 | +0.861 |
| Mirrored | 7 / 118 | 94 / 102 | −0.862 |

- The gate is the committed gate of 0041: `>= 0.6` not mirrored and `<= -0.6` mirrored. It passes.
- `q_right` is the score of `Right` (the top score when the top category is `Right`, else 1 minus
  it). It is equal to the raw `Identity_2`.
- The run with the hand landmark model of `holistic_landmarker.task` in place of the model of
  `hand_landmarker.task` (`--bundle holistic`) gives the same numbers. That file is the model of the
  proposal (SHA-256 `11c272b891e1a99a…`). It is byte-equal to MediaPipe-Exporter
  `model_cache/assets/hand_landmark_full.tflite`, the source of the ONNX probe, and to the
  `hand_landmark_full.tflite` of the legacy `mediapipe` 0.10.14 package. The model of
  `hand_landmarker.task` differs in 32 bytes of metadata. Its 103 constant tensors, 165 operators,
  inputs and outputs are equal (`models` part). The holistic run is the result that this entry uses.
- 191 GT hands match in both passes. The label flips for 176 of them.
- A detected hand matches the nearer GT hand root when the distance from its wrist landmark is
  `< 0.5 *` the long side of its landmark box, and the other root is `> 2 *` that distance. A
  review on 2026-10-25 tried the factors 0.25 to no limit and 2, 1 and none. The difference stays
  between +0.81 and +0.87 (not mirrored) and between −0.81 and −0.89 (mirrored).
- The COCO-WholeBody hand sides are the sides of the person. 3011 of 3118 hand roots are nearer the
  COCO body wrist of the same side (`left_wrist`, `right_wrist`).

## The upstream labels

The legacy MediaPipe documentation does not contradict the result. The legacy API and the Tasks API
run the same model file with opposite label maps:

1. The model metadata holds one associated file, `handedness.txt`, with `Left` at item 0 and `Right`
   at item 1 (a read of `hand_landmark_full.tflite` with `zipfile`). The legacy package has the same
   file (`mediapipe/modules/hand_landmark/handedness.txt:1-2`, `mediapipe` 0.10.14).
2. The legacy API "determines handedness assuming the input image is mirrored" and tells the
   application to flip the image otherwise (`mediapipe/python/solutions/hands.py:79-83`, 0.10.14).
   So with the legacy map, item 0 (`Left`) is the left hand of the person in a mirrored image.
3. The Tasks graph does not read the metadata ("TODO: use model Metadata to set label_items") and
   sets item 0 to `Right` and item 1 to `Left`
   (`tasks/cc/vision/hand_landmarker/hand_landmarks_detector_graph.cc:133-141`, MediaPipe `e9794ef`).
4. The single score is the probability of the first label
   (`calculators/tensor/tensors_to_classification_calculator.proto:61-63`).
5. The image is not flipped before the model (`image_to_tensor_calculator.cc:180`,
   `flip_horizontally=false`).

Item 0 is the left hand of the person in a mirrored image. That is the right hand of the person in an
image that is not mirrored. Tasks calls it `Right`. A review session also ran the legacy
`mp.solutions.hands` 0.10.14 on the same images (scratch, not committed). In the images that are not
mirrored, it gave `Left` for 113 of 123 right hands of the person.

The model metadata label file and the Tasks graph name item 0 differently. A host must not take the
labels from the model metadata.

## Limits

- The measurement is secondary evidence under the skellytracker exporter guide
  (`specs/exporter-guide/sidecars/rules.md`, "Rules"): it is an upstream library output on a labelled
  dataset, not a file and line. Items 3 and 4 are primary for the names of the labels. The
  physical side comes from the legacy docstring (item 2) and from the measurements.
- The result is about the class, not about each value: 12 of 121 right hands and 4 of 101 left hands
  get the other label in the images that are not mirrored.
- The images are large single persons of COCO val2017. Only 160 of the 417 images give a matched hand.
  26 of 248 and 24 of 244 detected hands do not match.
- The crop is the palm-detector crop of `HandLandmarker`, not the pose crop of the sidecar path. 0041
  covers the sidecar path. Both share the images, the GT and the mirror control.

## Commands

```text
uv run --script notes/decisions/scripts/hand_handedness_upstream.py models --mpx <MediaPipe-Exporter> --out <R>
uv run --script notes/decisions/scripts/hand_handedness_upstream.py run --bundle hand --subset <R0041>/data/subset.json --coco-root <D>/coco_data/coco_val2017 --mpx <MediaPipe-Exporter> --out <R>
uv run --script notes/decisions/scripts/hand_handedness_upstream.py run --bundle holistic --subset <R0041>/data/subset.json --coco-root <D>/coco_data/coco_val2017 --mpx <MediaPipe-Exporter> --out <R>
```

Versions: Python 3.12.13, `mediapipe` 1.1.1, OpenCV 5.0.0, NumPy 2.5.4.

| File | SHA-256 |
|---|---|
| `subset.json` (0041) | `db8d9b470ecd3a4828d1b05645e8c87aac779b549804b1b5fff27457cf389414` |
| `hand_landmarker.task` | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| `holistic_landmarker.task` | `e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8` |
| `hand_landmarker_holistic_model.task` (built) | `de8ec937c7132db32bf843d4808bc4c7256a5eed08e565f310c0ddcdcbcdc400` |
| `models.json` | `333443ca3069e2ce4bcd1f56993f0e1723bba4203637dbc9c57621c082551084` |
| `handedness_upstream_hand.json` | `cef808e819609c9cdc4e279232fb77df265b0971048a7ab72729d930252a1fb4` |
| `handedness_upstream_holistic.json` | `3b669b94af595c5626c15d766e2bcdef998bc683c62b2752213245b907133b4b` |

## Not repeated

- Do not read the legacy MediaPipe sentence "assumes the input image is mirrored" against the Tasks
  labels. It applies to the legacy label map, which has `Left` at item 0.
- Do not take the handedness labels from the model metadata. The Tasks graph ignores them.
- A mirrored control does not catch a flip inside the pipeline. Read the source for a flip (item 5).
