# 0041 — The RTMW wrist score is a suitable gate value for the hand ROI refiner; the RTMW visibility is not

**Status:** evidence, 2026-10-24 · **Scripts:** `scripts/rtmw_wrist_gate_data.py`,
`scripts/rtmw_wrist_gate_measure.py`, `scripts/rtmw_wrist_gate_blazepose.py`,
`scripts/rtmw_wrist_gate_handedness.py`, `scripts/rtmw_wrist_gate_analyse.py` · **Data:**
COCO-WholeBody v1.0 val, COCO val2017 images.

This entry uses ASD-STE100 Simplified Technical English.

## Questions

The skellytracker refiner proposal (MediaPipe-Exporter `plans/sidecar-proposal-roi-refiner-role.md`)
declares `roi_source.score_gate: {point, value, score_threshold_default}`. A hand gets an ROI only
when the gate value of its wrist is `> t`. MediaPipe Holistic gates on the BlazePose wrist
visibility, `> 0.1`. An RTMW parent gates on its body wrist (`left_wrist`, point 9; `right_wrist`,
point 10). It has the raw SimCC score for every size. It has the decoded visibility only where the
upstream config turns it on (the two 384x288 sizes).

- Qa: does the RTMW score separate valid hands from hands that are not valid at least as well as
  the RTMW visibility and the BlazePose wrist visibility?
- Qb: which score threshold, for each size, gives the Holistic gate recall?
- Qc: are the thresholds stable across fp32 and fp16?
- Qe: is the visibility (each size's own config `sigma`, `beta` 150.0) useful enough to enable for
  all five sizes, or is it to be dropped for all sizes?
- Qd: does the hand landmark label `Right` name the person's right hand (H3)?

## Decision

- **Qa:** the RTMW wrist score `s_w` is a suitable substitute for the wrist visibility, for all five
  sizes, in fp32 and in fp16 (rules S1, S2 and S3 pass for each size). The family verdict is
  "suitable". For an RTMW parent, `score_gate.value` is `score`.
- **S4:** the 384x288 sizes also use `score`. Their decoded visibility ranks valid hands worse than
  the score (AUC difference −0.091 and −0.094).
- **Qb:** one threshold cannot serve every size, because the score scale differs by size. The
  thresholds are in the table "Thresholds" below. They go in this entry and in the proposals only,
  not in a sidecar field (U4). The refiner sidecar default stays the Holistic value (0.1).
- **Qc:** the fp32 threshold of each size also serves its fp16 artifact. At most 0.24 % of the hands
  change their gate.
- **Qe (S7):** drop the visibility for all sizes. Every size fails the ranking test, the 256x192
  sizes fail the saturation test, and four of the five sizes fail the fp16 test. This selects option
  E of the visibility proposal (`plans/sidecar-proposal-keypoint-visibility.md`, local only):
  BlazePose stays its only consumer. The interim state A1 (T33, `pose.decode.visibility` only on the
  two 384x288 sizes) is replaced by "no RTMW size declares `pose.decode.visibility`". The RTMW intake
  row K8a records this entry.
- **S5:** the hand root (point 91 or 112) is not better than the body wrist. The T27 order of the
  wrist list (`[left_wrist, left_hand_root]`) stays.
- **S6:** the RTMW gate decides differently from Holistic (kappa 0.16 to 0.19, below 0.4). The main
  cause: once Holistic has a pose, its gate opens 96 % of the hands. See "Observations".
- **Qd:** H3 is confirmed on COCO-WholeBody.

The verdict applies only to the persons that Holistic can track (decision W7 of the study plan; see
"Limits").

## Method

The study plan is `plans/rtmw-wrist-gate-PLAN.md` (local only, decision 0038). Its section 5 set the
metrics and the rules before the full pass. The decisions W1 to W8 in the plan header record the
changes made before the full pass.

- Unit: one hand (one person and one side). Persons: every val person that is not a crowd, with
  `num_keypoints > 0` and a box with `w > 1` and `h > 1`: 6352 persons, 12704 hands. Every one of them
  has COCO `area >= 32 * 32`, so the primary set is the whole set. 5382 hands are of large persons
  (`area >= 96 * 96`).
- Labels: `Lh` (primary) is `lefthand_valid` or `righthand_valid` (3956 of 12704 hands are valid).
  `Lv` is body wrist `v = 2`. `Ll` is body wrist `v >= 1`.
- Crop: the GT person box, the mmpose rotation-0 top-down affine (padding 1.25, aspect fix), flip
  test off. The crop check (median body point error over the box long side) is 0.0147 to 0.0166 for
  the five fp32 models (the gate is `<= 0.02`; the V-check gave 0.0147 to 0.0166).
- RTMW: the ten static batch-3 artifacts, the old ids in
  `exports/detectors/keypoint_detectors/rtmw/wholebody/` (the new-id exports of 0039 do not exist yet;
  U8). `s_w` is the smaller of the two raw SimCC peaks at the body wrist. `vis_w` is the softmax peak
  of `(simcc * 150.0) * sigma` for each axis, then the smaller of the two, with the size's own
  config `sigma` ((4.9, 5.66) at 256x192, (6.0, 6.93) at 384x288).
- BlazePose: `HolisticLandmarker` of `mediapipe` 1.1.1, `holistic_landmarker.task` (SHA-256
  `e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8`), IMAGE mode, a new landmarker
  for each crop. The input is a square crop of side `1.25 * max(w, h)` around the box centre, with
  zero padding. A pose is matched when the COCO OKS of its 17 mapped points is `>= 0.5`. `b_w` is the
  wrist visibility (landmark 15 or 16). `G_H = b_w > 0.1`. The common set is the hands of the matched
  persons: 4656 of 12704 hands (36.6 %).
- Splits: the fit split is the even `image_id` values (2364 common hands), the test split the odd
  ones (2292). The 95 % intervals come from a cluster bootstrap of images (2000 resamples, seed 0).
- Rules (fp32 first): S1, the lower bound of `AUC(s_w, Lh) - AUC(b_w, Lh)` is `>= -0.02`; S2, at
  `t_recall` (the `s_w` threshold with the `G_H` recall on `Lh`, fit split), the test-split recall is
  within 0.02 of the `G_H` recall and the false-open rate is at most the `G_H` rate plus 0.02; S3, at
  most 1.0 % of the hands change their gate in fp16 at the fp32 `t_recall`, and the fp16 AUC is at
  most 0.005 lower.

## Provider evidence

- RTMW ran on TensorRT RTX (`onnxruntime` 1.31.0, `onnxruntime-ep-nv-tensorrt-rtx-cu13` 0.4.0,
  `tensorrt_rtx_1_6.dll`), CUDA device 0 `GPU-23465ec5-1fad-462f-0ca0-f27b67213a4b` (RTX 3070).
- Placement probe: every model creates a session with `session.disable_cpu_ep_fallback = 1`. The
  ONNX Runtime profile shows one fused `nv_tensorrt_rtx` node for each graph, and no CPU node.
- Session create time: 3.5 to 5.2 s with an empty runtime cache, 1.2 to 2.0 s with the cache.
  Inference: 0.73 to 6.87 ms per crop (median, batch 3; m fp16 to x-384 fp32).
- Parity with CUDA (first 300 persons by annotation id): the median wrist-score difference is 0.01 to
  0.03 % (fp32) and 0.18 to 0.28 % (fp16), against the 1 % limit. Nine models change at most 2 of 600
  gate decisions at the pilot thresholds. `l-384_fp16` changes 5 at `t_agree` (the limit is 2). Thus
  `l-384_fp16` ran its full pass on CUDA (TF32 on). Its fp16 against fp32 comparison crosses the two
  providers.
- On CUDA, every fp16 RTMW graph gets "6 Memcpy nodes are added to the graph" (ORT warning). The fp32
  graphs get none. TensorRT RTX has no such nodes.

## Results

### Ranking (AUC against `Lh`, common set)

`b_w`: 0.719 [0.704, 0.736].

| Model | `s_w` | `s_w - b_w` | `vis_w - s_w` | `s_r - s_w` | `s_h` |
|---|---|---|---|---|---|
| m fp32 | 0.817 [0.803, 0.830] | +0.097 [0.080, 0.114] | −0.046 [−0.056, −0.035] | +0.001 [−0.005, 0.007] | 0.852 |
| l-256 fp32 | 0.813 [0.799, 0.827] | +0.094 [0.076, 0.111] | −0.050 [−0.061, −0.039] | +0.004 [−0.003, 0.010] | 0.858 |
| x-256 fp32 | 0.838 [0.825, 0.850] | +0.119 [0.101, 0.135] | −0.055 [−0.066, −0.044] | −0.009 [−0.016, −0.002] | 0.858 |
| l-384 fp32 | 0.822 [0.809, 0.835] | +0.103 [0.084, 0.120] | −0.091 [−0.105, −0.077] | +0.007 [−0.001, 0.015] | 0.883 |
| x-384 fp32 | 0.840 [0.828, 0.852] | +0.121 [0.104, 0.138] | −0.094 [−0.106, −0.080] | +0.002 [−0.005, 0.008] | 0.882 |

`s_w` against the wrist labels (common set): `Lv` 0.887 to 0.919, `Ll` 0.918 to 0.946. `b_w`: `Lv`
0.787, `Ll` 0.824. On all hands, `s_w` against `Lh` is 0.855 to 0.872. The left and the right side
alone are within 0.010 of each other. The fp16 AUCs of `s_w` are within 0.0004 of fp32.

### The Holistic gate

| Set | Open | Recall on `Lh` | False open |
|---|---|---|---|
| Common set, test split | 0.962 | 0.990 | 0.934 |
| All hands ("no pose" = closed) | 0.352 | 0.580 | 0.249 |

### Thresholds (fit split; gate on the test split of the common set)

| Size | `t_recall` [95 %] | recall | false open | `t_J` [95 %] | recall | false open | `t_agree` | kappa |
|---|---|---|---|---|---|---|---|---|
| m | 0.256 [0.050, 0.344] | 0.998 | 0.912 | 0.686 [0.668, 0.710] | 0.819 | 0.352 | 0.497 | 0.163 |
| l-256 | 0.290 [0.057, 0.360] | 0.997 | 0.899 | 0.724 [0.676, 0.751] | 0.775 | 0.312 | 0.513 | 0.167 |
| x-256 | 0.276 [0.062, 0.325] | 0.996 | 0.907 | 0.726 [0.687, 0.752] | 0.790 | 0.284 | 0.414 | 0.179 |
| l-384 | 1.912 [0.451, 2.308] | 0.996 | 0.866 | 3.702 [3.505, 3.859] | 0.821 | 0.318 | 2.589 | 0.191 |
| x-384 | 2.974 [0.567, 4.134] | 0.997 | 0.889 | 7.198 [6.709, 7.400] | 0.785 | 0.263 | 4.732 | 0.189 |

The fp16 thresholds are within 0.04 of the fp32 thresholds (all inside the fp32 intervals). On all
hands, `t_recall` opens 81 to 84 % of the hands (recall 0.986 to 0.990, false open 0.727 to 0.771);
`t_J` opens 28 to 34 % (recall 0.640 to 0.723, false open 0.112 to 0.170, kappa against `G_H` 0.38 to
0.44).

### fp16 against fp32 (`s_w`, all hands)

| Size | max | p99 | gate change at fp32 `t_recall` | AUC difference |
|---|---|---|---|---|
| m | 0.016 | 0.006 | 0.24 % | +0.0002 |
| l-256 | 0.016 | 0.005 | 0.17 % | +0.0000 |
| x-256 | 0.015 | 0.006 | 0.16 % | +0.0004 |
| l-384 | 0.096 | 0.027 | 0.18 % | +0.0002 |
| x-384 | 0.206 | 0.054 | 0.23 % | +0.0001 |

### Verdicts

| Size | S1 | S2 | S3 | S4 visibility better | S5 root better | Verdict |
|---|---|---|---|---|---|---|
| m | pass | pass | pass | — | no | suitable |
| l-256 | pass | pass | pass | — | no | suitable |
| x-256 | pass | pass | pass | — | no | suitable |
| l-384 | pass | pass | pass | no | no | suitable |
| x-384 | pass | pass | pass | no | no | suitable |

### S7: visibility for all sizes

The pooled visibility `t_recall` is 0.190. The share of `v = 0` among all wrists is 0.374.

| Size | (1) ranking, Lh and Lv lower bounds | (2) one threshold: recall, false open | (3) wrists with `vis_w >= 0.995`: n, `v = 0` share | (4) fp16: gate change, AUC difference | Result |
|---|---|---|---|---|---|
| m | fail (−0.056, −0.042) | pass (0.995, 0.889) | fail (306, 0.954) | fail (3.95 %, −0.009) | fail |
| l-256 | fail (−0.061, −0.046) | pass (0.996, 0.929) | fail (310, 0.961) | fail (3.31 %, −0.007) | fail |
| x-256 | fail (−0.066, −0.031) | pass (0.993, 0.892) | fail (254, 0.953) | fail (3.39 %, −0.007) | fail |
| l-384 | fail (−0.105, −0.075) | fail (1.000, 0.997) | pass (2510, 0.157) | pass (0.63 %, −0.000) | fail |
| x-384 | fail (−0.106, −0.102) | fail (1.000, 1.000) | pass (2713, 0.121) | fail (0.33 %, −0.051) | fail |

At 256x192 the visibility saturates on wrists that are not labelled: 95 % of the wrists with
`vis_w >= 0.995` have `v = 0`. At 384x288 the visibility saturates on most wrists, so one threshold
opens almost every hand.

### Calibration (information only)

ECE against `Lh`: `b_w` 0.229, `vis_w` 0.083 to 0.091 (256x192) and 0.328 to 0.340 (384x288). Against
`Lv`: `b_w` 0.067, `vis_w` 0.210 to 0.221 (256x192) and 0.082 to 0.093 (384x288). The share of valid
hands increases in each decile of `s_w` for every size (Spearman 1.0; from 0.03–0.06 in the lowest
decile to 0.86–0.90 in the highest).

### H3 (Qd)

417 single-person images (`num_keypoints >= 12`, at least one valid hand), each plain and mirrored.
The hand chain (BlazePose pose, loose ROI, `hand_roi_refinement.onnx`, `hand_landmark_full.onnx`)
ran on CUDA. A landmark hand matches the nearer GT hand root of COCO-WholeBody.

| Images | `q_right > 0.5` given GT right | given GT left | difference |
|---|---|---|---|
| Not mirrored | 184 / 197 | 23 / 181 | +0.807 |
| Mirrored | 26 / 199 | 156 / 174 | −0.766 |

Both pass (`>= 0.6` and `<= -0.6`). The earlier check with COCO body wrists gave +0.80 and −0.80.

### Data checks

- `coco_wholebody_val_v1.0.json`: 132,970,317 bytes, SHA-256
  `f8272e9c12f3a42457033ebc75da1167546edf1be5e2ffaf586d6ee97541ff6e` (no checksum is published;
  downloaded 2026-10-24 with `gdown` 6.4.2 from the Google Drive link of the project README at
  commit `76f3b63`). Licence: research and non-commercial use only (CC BY-NC 4.0). It is in
  `../_datasets/coco_wholebody/annotations/`, not in this repo.
- All 5000 image ids and file names are in `person_keypoints_val2017.json`, and every file is on
  disk. All 11,004 annotations are in both files, with the same `image_id`, `bbox`, `iscrowd`,
  `num_keypoints` and body `keypoints`. The body `v` values are the integers 0, 1 and 2. The hand
  lists also have float `v` values.
- A valid hand root is nearer its own body wrist than the other body wrist in 97.3 % (left, 1492
  hands) and 95.9 % (right, 1626 hands). Every valid hand has a non-zero box. Every hand that is not
  valid has a zero box and zero points.

## Observations

- Once Holistic has a pose, its wrist gate opens 96 % of the hands, also 93 % of the hands that are
  not valid. Thus `t_recall` copies a gate that closes almost nothing: it opens 81 to 84 % of all
  hands. The large selection in Holistic comes from the pose itself: 63 % of the COCO persons have no
  matched pose. A host that wants a selective RTMW gate can use `t_J` (recall 0.64 to 0.72, false
  open 0.11 to 0.17 on all hands).
- The mean score of the 21 hand points `s_h` ranks valid hands better than `s_w` (AUC 0.852 to
  0.883). The `score_gate` reads one point, so `s_h` is not a gate option today.
- The 300 persons with the lowest annotation ids are easier than the whole set: 54 % matched there,
  36.7 % in the whole set.

## Limits

- The BlazePose match gate of the plan (step 5a: match rate `>= 0.9` on large persons) failed at
  every pad: 0.587 at 1.25, 0.573 at 1.5, 0.513 at 2.0. In the 300 pilot persons, 31 % got no pose
  and 15 % got the pose of another person (35 of 45 in images with more than one person). The user
  chose to go on with pad 1.25 (W7). Thus S1 and S2 compare on the common set, the 36.6 % of the hands
  that Holistic can track. These are the clear, mostly whole persons. The all-hands numbers above are
  information only.
- Holistic saw a crop, not the full frame. On the 921 persons of single-person images, 488 match in
  both runs. Their wrist visibilities agree at the 0.1 gate in 96.6 % of the hands (Spearman 0.876).
- IMAGE mode only. Holistic smooths the pose in video. This study measures single images.
- GT person boxes. A person detector can change the RTMW crops. The `rtmdet-person` pass was not run
  (U6).
- `Lh` is an annotator's judgment of image clarity, not of visibility. No gate predicts it fully.
- RTMW trains on `coco_wholebody_train_v1.0.json`, not on val. The BlazePose training data was not
  read.

## Run

| Part | Time |
|---|---|
| RTMW, 9 models on TensorRT RTX | 406 s |
| RTMW, `l-384_fp16` on CUDA | 68 s |
| BlazePose crops (6352) and the full-image control (921), CPU (XNNPACK) | 789 s and 116 s |
| H3 pose (834 runs, CPU) and hand chain (CUDA) | 106 s and 8 s |

Commands (`<R>` is a scratch folder, `<D>` is `../_datasets`, `<X>` is MediaPipe-Exporter, `<V>` is a
Python 3.12 environment with `mediapipe` 1.1.1, OpenCV and numpy):

```text
uv run python -I notes/decisions/scripts/rtmw_wrist_gate_data.py --wholebody-ann <D>/coco_wholebody/annotations/coco_wholebody_val_v1.0.json --coco-root <D>/coco_data/coco_val2017 --out <R>/data
uv run --group benchmark python notes/decisions/scripts/rtmw_wrist_gate_measure.py --probe --provider tensorrt_rtx --subset <R>/data/subset.json --coco-root <D>/coco_data/coco_val2017 --artifacts-dir exports/detectors/keypoint_detectors/rtmw --cache-root <R>/cache --out <R>/probe_trt
<V>/Scripts/python.exe -I notes/decisions/scripts/rtmw_wrist_gate_blazepose.py --persons parity --pad 1.25 --subset <R>/data/subset.json --coco-root <D>/coco_data/coco_val2017 --task <X>/model_cache/assets/holistic_landmarker.task --out <R>/pilot_bp_pad1.25
uv run --group benchmark python notes/decisions/scripts/rtmw_wrist_gate_measure.py --persons parity --provider cuda ... --out <R>/parity_cuda
uv run --group benchmark python notes/decisions/scripts/rtmw_wrist_gate_measure.py --persons parity --provider tensorrt_rtx --cache-root <R>/cache ... --out <R>/parity_trt
uv run python notes/decisions/scripts/rtmw_wrist_gate_analyse.py parity --subset <R>/data/subset.json --rtmw <R>/parity_cuda/values_rtmw.npz --rtmw-other <R>/parity_trt/values_rtmw.npz --blazepose <R>/pilot_bp_pad1.25/values_blazepose.npz --out <R>/parity
uv run --group benchmark python notes/decisions/scripts/rtmw_wrist_gate_measure.py --provider tensorrt_rtx --models m_fp32,m_fp16,l-256_fp32,l-256_fp16,x-256_fp32,x-256_fp16,l-384_fp32,x-384_fp32,x-384_fp16 --cache-root <R>/cache ... --out <R>/rtmw_trt
uv run --group benchmark python notes/decisions/scripts/rtmw_wrist_gate_measure.py --provider cuda --models l-384_fp16 ... --out <R>/rtmw_cuda
<V>/Scripts/python.exe -I notes/decisions/scripts/rtmw_wrist_gate_blazepose.py --pad 1.25 --control ... --out <R>/blazepose
<V>/Scripts/python.exe -I notes/decisions/scripts/rtmw_wrist_gate_handedness.py pose --subset <R>/data/subset.json --coco-root <D>/coco_data/coco_val2017 --mpx <X> --out <R>/handedness
uv run python notes/decisions/scripts/rtmw_wrist_gate_handedness.py hands --rois <R>/handedness/handedness_rois.npz --coco-root <D>/coco_data/coco_val2017 --mpx <X> --out <R>/handedness
uv run python notes/decisions/scripts/rtmw_wrist_gate_analyse.py full --subset <R>/data/subset.json --rtmw <R>/rtmw_trt/values_rtmw.npz <R>/rtmw_cuda/values_rtmw.npz --blazepose <R>/blazepose/values_blazepose.npz --handedness <R>/handedness/handedness.json --out <R>/analysis
```

### Files

| File | Bytes | SHA-256 |
|---|---|---|
| `rtmw-wholebody-m_b3_fp32.onnx` | 129051450 | `9deb3b12b3e7ec09a4e6714e81c9b1c4add84915bd9cc08e7ef896e2be27c766` |
| `rtmw-wholebody-m_b3_fp16.onnx` | 64615487 | `5649dab9dde4c7a5c5075155e5440806baac6cc75df21af82f9c2b38ac45b8e2` |
| `rtmw-wholebody-l-256_b3_fp32.onnx` | 228797829 | `55142772c3eaf7e92d1e4c0751abb68421c222b0654f145411a4af9347d78b74` |
| `rtmw-wholebody-l-256_b3_fp16.onnx` | 114504650 | `5ba5a47098c5c3eb704b283028f9732ac6042c2be498f9f853139243e8385c49` |
| `rtmw-wholebody-x-256_b3_fp32.onnx` | 368126818 | `84b270f7931f7f2fb29853bb216ff56c1b2388743a28d65e50f70249b113fd92` |
| `rtmw-wholebody-x-256_b3_fp16.onnx` | 184184987 | `23f7fbf53352271f479d632e6008be5da9e2a3a625c450a5157dacd3362b1835` |
| `rtmw-wholebody-l-384_b3_fp32.onnx` | 229410181 | `7fe2674a61dc865e97c9ce735d8d501e3a94ad4190d1951378d83561a34daf7a` |
| `rtmw-wholebody-l-384_b3_fp16.onnx` | 114810837 | `7a660f482840a5434438d6a5215767634501fcc771515118dd59465a3b5cdd7e` |
| `rtmw-wholebody-x-384_b3_fp32.onnx` | 368739170 | `10effcbe6135659f9b79452e8beafe542178dfb298acedeb7276dd2d54d3f1b7` |
| `rtmw-wholebody-x-384_b3_fp16.onnx` | 184491174 | `876073544208e117abbf9560151adda89564e2abde8b007c64cf41344ffb7838` |
| `values_rtmw.npz` (TensorRT RTX) | | `3d104cc0d72d8e4a03d48ab7938c3965f20ae7a1e38f91c0de4725dc3bc433e4` |
| `values_rtmw.npz` (CUDA) | | `ec2757b2ca09a2841c5e81d551afbc8401dfef65544bd25588911025b27d23d8` |
| `values_blazepose.npz` | | `ca8da97c8368cc6cb18967ed8751459d40e000656e77a2c446996928e4027f45` |
| `handedness.json` | | `d3675780edac2fbe1512105a73ba444fdb6ea404fd8ce5a212c08e2a45a6ee9a` |
| `results.json` | | `f12004b393637c6d7ae67a90397d8fd4e4cb649b099026d533f09219a3d7dc43` |

The H3 script read these MediaPipe-Exporter files (no git history there; `handedness.json` records
the full SHA-256 and the time of each): `notes/decisions/scripts/hand_roi_reference.py`
(`855c4d548f332c5a…`, 2026-10-23 11:12), `plans/sidecar-reference-pre_resize_rotated_roi_crop.py`
(`3f9d477b6ea5040d…`, 2026-10-24 11:00), `plans/sidecar-reference-post_roi_refiner.py`
(`1548ebbda2a25aa5…`, 2026-10-24 14:27), `model_cache/onnx/hand_roi_refinement.onnx`
(`1e6f0cb8d2101bbe…`), `model_cache/onnx/hand_landmark_full.onnx` (`5c7c9fcbba12039e…`).

## Not repeated

- Do not use the first persons by annotation id as a sample of COCO-WholeBody val. They are easier
  than the whole set (54 % against 36.7 % matched Holistic poses).
- Do not expect Holistic to track most COCO persons from a GT box crop. A larger crop does not help
  (pad 2.0 is worse than 1.25).
- Do not copy the Holistic gate recall to set a threshold and then read it as a selective gate. At
  0.1, the Holistic wrist gate opens almost every hand of a tracked person.
- Do not run the MediaPipe hand ONNX models in the `mediapipe` scratch environment for an
  evaluation. Its `onnxruntime` is the CPU build. Run them with `uv run` on CUDA.
- Do not count CPU nodes from `session.disable_cpu_ep_fallback` alone. Also read the ONNX Runtime
  profile: under TensorRT RTX, each RTMW graph is one fused node.
