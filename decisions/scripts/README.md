# Evidence scripts

The one-off scripts that produced the measurements in the decision log, kept so each result
can be checked or reproduced. They are **not** part of the exporter and are not tested. They ran
on 2026-10-20 (Windows, RTX 3070, exporter image `4047fecb9ebf`) against the COCO val2017 cache.

Most host-side scripts ran in an isolated uv environment, before `onnxruntime-gpu` and CUDA
torch became project dependencies:

```text
uv run --no-project --python 3.14 --with "onnxruntime-gpu[cuda,cudnn]" --with opencv-python-headless \
    --with pycocotools --with numpy --with torch --with torchvision python <script> ...
```

## Which scripts run now

The schema-3 migration removed the legacy `exporter/` modules (`export_onnx`, `quantize`,
`validation`, `onnx_eval`, `nms_cut` and others). Three scripts imported them. They are retired
([0036](../entries/0036-retire-legacy-evidence-scripts.md)):

- `make_variants.py` (used in [0013](../entries/0013-fp16-and-batch-parity.md))
- `run_baselines.py` (used in [0002](../entries/0002-published-ap-gate.md))
- `bench_ingraph_nms.py` (used in [0016](../entries/0016-ingraph-nms-at-runtime-thresholds.md))

Their results stay in those entries. The scripts and the legacy modules are in commit `38ed76f`,
the last legacy state in the history of this branch.

`color_order.py` is ported to the family adapters. It reads the identities of `rtmdet_person`,
`rtmw` and `rtmo`, and it runs in the container.

A script that imports only torch, torchvision or pycocotools (plus numpy, onnxruntime and OpenCV)
runs in the project environment with the `evidence` dependency group:

```text
uv run --group evidence python decisions/scripts/<script>.py ...
```

This applies to `onnx_coco_eval.py`, `onnx_coco_eval_dense.py` and `bench_capped_vs_dense.py`. The
host pipeline itself has no torch (D13): never add the `evidence` group to a pipeline run.

| Script | Used for | Runs |
|---|---|---|
| `gt_scorer_check.py` | Scorer gives AP 1.000 on ground-truth predictions ([0001](../entries/0001-coco-scorer-category-mapping.md)) | in the container, repo at `/repo`, COCO at `/repo/coco_cache` |
| `color_order.py` | Resolved `data_preprocessor` channel order of every family config ([0004](../entries/0004-channel-order-per-family.md)) | in the container, repo at `/repo` |
| `onnx_coco_eval.py` | AP of the old capped graphs (`dets` + `labels`) ([0008](../entries/0008-cut-nms-tail.md)) | host GPU |
| `cut_nms_prototype.py` | Prototype NMS cut. Unlike `onnx_convert/nms_cut.py`, it emits `scores [N, A, C]` for both families | host |
| `onnx_coco_eval_dense.py` | AP of prototype dense graphs; decode modes `mmdet`, `spec_multilabel`, `spec_single`; batching ([0008](../entries/0008-cut-nms-tail.md), [0009](../entries/0009-detector-output-layout-and-decode.md), [0013](../entries/0013-fp16-and-batch-parity.md)) | host GPU |
| `bench_capped_vs_dense.py` | Inference and decode timing, capped vs dense ([0008](../entries/0008-cut-nms-tail.md)) | host GPU |
| `ort_placement.py` | onnxruntime CUDA profile: per-op time and provider placement ([0008](../entries/0008-cut-nms-tail.md)) | host GPU |
| `compare_variants.py`, `batch_tf32_check.py` | Output agreement across batch and precision; TF32 isolation ([0012](../entries/0012-tf32-left-on.md)) | host GPU / CPU |
| `rtmw_wrist_gate_data.py` | COCO-WholeBody val checks and the person subset ([0041](../entries/0041-rtmw-wrist-gate.md)) | host, `uv run python -I` |
| `rtmw_wrist_gate_measure.py` | RTMW score and visibility at every point; the TensorRT RTX placement probe ([0041](../entries/0041-rtmw-wrist-gate.md)) | host GPU, `uv run --group benchmark` |
| `rtmw_wrist_gate_blazepose.py` | BlazePose wrist visibility of MediaPipe Holistic for each person ([0041](../entries/0041-rtmw-wrist-gate.md)) | host CPU, an isolated environment with `mediapipe` 1.1.1 |
| `rtmw_wrist_gate_handedness.py` | H3: the hand landmark label `Right` against COCO-WholeBody ([0041](../entries/0041-rtmw-wrist-gate.md)) | part `pose` in the `mediapipe` environment; part `hands` on the host GPU with `uv run` |
| `rtmw_wrist_gate_analyse.py` | AUC, thresholds, fp16 checks and the verdicts ([0041](../entries/0041-rtmw-wrist-gate.md)) | host, `uv run`, numpy only |
| `hand_handedness_upstream.py` | H3 with the upstream MediaPipe `HandLandmarker`; the two hand model files compared ([0052](../entries/0052-hand-handedness-upstream.md)) | `uv run --script` (inline `mediapipe` 1.1.1 and `tflite`), host CPU |
| `rtmdet_nms_clamp_parity.py` | Parity of the nms-clamp-order sidecar proposal on rtmdet-person (gates a to e, the host-decoder control, the export error and the preprocessed input; plan T28 N5) | host GPU, `uv run python` from the repo root; starts the worker |
| `rtmdet_nms_clamp_parity_worker.py` | The mmdet 3.3.0 test pipeline, the preprocessed tensor and the PyTorch pre-NMS rows for each image | in the container, repo read-only at `/repo`, COCO and the output folder mounted |
| `interim_vitpose_export.py` | Interim fp32 ONNX exports of `vitpose-coco25` and `vitposepp-wholebody133` (s, b, l), only for sidecar parity: strict key load, two exports with equal graph SHA-256, batch fix on the host | host, `uv run python`; starts the worker |
| `interim_vitpose_export_worker.py` | ViTAE model build, strict `.pth` load and `torch.onnx.export` (opset 11) | in the scratch ViTAE image (Python 3.8, torch 1.9 CPU), repo read-only at `/repo`, weights mounted |
| `interim_mmpose_export.py` | Interim fp32 batch-1 ONNX exports of `rtmpose-halpe26` and `dwpose-wholebody133-ubody`, only for sidecar parity: key check, two exports with equal graph SHA-256, batch fix on the host, manifest ([0056](../entries/0056-rtmpose-dwpose-export-checks.md)) | host, `uv run python` from the repo root; starts the containers |
| `interim_mmpose_keycheck_worker.py` | Strict state-dict load, backbone file search, network check and upstream pair check ([0056](../entries/0056-rtmpose-dwpose-export-checks.md)) | in the exporter image (Python 3.8), repo read-only at `/repo`, weights read-only at `/weights`, `--network none` |
| `interim_yolox_export.py` | Phase 0 probe of `yolox-person`: clone compare, strict key load, two exports with equal graph SHA-256, the NMS cut, the class-0 Gather, the batch fix at 1, 2 and 3, and an ORT CPU row check ([0058](../entries/0058-yolox-person-export-only.md)) | host, `uv run python` from the repo root; starts the containers |
| `interim_yolox_keycheck_worker.py` | Config load, `init_cfg` search, strict state-dict load, export-path load, clone hashes and network check ([0058](../entries/0058-yolox-person-export-only.md)) | in the exporter image (Python 3.8), repo read-only at `/repo`, weights read-only at `/weights`, `--network none` |
| `yolox_onnx_sdk_parity.py` | `inspect`: the six `onnx_sdk` zips of rtmlib and skellytracker (hashes, members, graph facts, NMS constants, class bias) and the weight identity against our exports ([0058](../entries/0058-yolox-person-export-only.md)). `parity`: our 36 artifacts against those graphs on 12 COCO val2017 images, with the TF32 noise floor, the NMS boxes and the class-0 evidence ([0059](../entries/0059-yolox-person-onnx-sdk-parity.md)) | host GPU, `uv run python` from the repo root |
| `pose_parity_common.py`, `pose_parity.py` | The shared parity harness of the five pose proposals: box sets, reference-file load by path, the GPU lock, the host path, the container runs ([0053](../entries/0053-pose-sidecar-parity-runs.md)) | host, `uv run python` from the repo root |
| `pose_parity_boxes.py`, `pose_parity_boxes.json` | The recorded 318-person box set and the full set rule ([0053](../entries/0053-pose-sidecar-parity-runs.md)) | host |
| `pose_parity_mmpose_worker.py`, `pose_parity_vitae_worker.py` | The upstream dumps: mmpose v1.3.2 `inference_topdown` hooks; ViTAE `c050ed2` `inference_top_down_pose_model` hooks ([0053](../entries/0053-pose-sidecar-parity-runs.md)) | in the container (exporter image; scratch ViTAE image), repo read-only at `/repo` |
| `affine_crop_arithmetic_parity.py` | Parity of `affine-crop-arithmetic`: geometry, crop, tensor, Inverse and G5 gates ([0053](../entries/0053-pose-sidecar-parity-runs.md)) | host GPU; starts the workers |
| `normalize_arithmetic_parity.py`, `normalize_arithmetic_ap_worker.py`, `normalize_arithmetic_easy_vitpose_worker.py` | Parity of `normalize-arithmetic`: the byte sweep, the crop tensors, AP ([0053](../entries/0053-pose-sidecar-parity-runs.md)) | host GPU; workers in the containers |
| `simcc_score_rule_parity.py`, `simcc_score_rule_worker.py`, `simcc_score_rule_ap_worker.py`, `simcc_score_rule_echeck.py` | Parity of `simcc-score-rule`: full-set dumps, the decode-only check, gates 1 to 7, AP, the CPU export-error check ([0053](../entries/0053-pose-sidecar-parity-runs.md)) | host GPU; workers in the exporter image |
| `simcc_score_rule_bundle_rerun.py` | Rerun of the `simcc-score-rule` parity with the reference file of the skellytracker proposal bundle `proposal-simcc-score-rule@openmmlab-exporter` (2D only). It runs the unchanged harness of [ADR-0053](../entries/0053-pose-sidecar-parity-runs.md) with an adapter of the bundle file, the other four reference files of the 0053 run (`--references-dir`) and the same gates, dump command and box set ([ADR-VB67](../entries/VB67-simcc-score-rule-bundle-rerun.md)) | host GPU, `uv run python` from the repo root; the dump worker in the exporter image |
| `affine_crop_matrix_check.py` | Part 5 of the skellytracker proposal bundle `proposal-affine-crop-matrix@openmmlab-exporter`: the float32 crop matrix `M` of the bundle reference file against the upstream mmpose v1.3.2 `M` (G1, bit for bit), with the exact-math `M` of the current text and its crop as controls (G2, G3). It reads existing upstream dumps of `pose_parity_mmpose_worker.py` and runs no container ([ADR-6A8S](../entries/6A8S-affine-crop-matrix-evidence.md)) | host CPU, `uv run python` from the repo root; writes to `--out` only |
| `affine_crop_rotated_check.py` | Part 5 of the skellytracker proposal bundle `proposal-affine-crop-rotated-roi@openmmlab-exporter`: the rotated ROI crop of the bundle reference file. G1: rotation 0 against the landed reference file on the 6352 COCO persons and 18 synthetic boxes. G2: the rotated `M` against mmpose v1.3.2 `get_warp_matrix` in the container. G3: the crop against `TopdownAffine` with `bbox_rotation`. G4 (control): the RTMW keypoints of the rotated crops, path B ([ADR-WRM2](../entries/WRM2-affine-crop-rotated-evidence.md)) | host GPU, `uv run python` from the repo root; starts the worker; writes to `--out` only |
| `affine_crop_rotated_worker.py` | The upstream side of `affine_crop_rotated_check.py`: the mmpose `M` of each G2 ROI, the `TopdownAffine` crops with `bbox_rotation`, the bundle crops, the model tensor, the raw SimCC rows and mmpose's decode of each rotated crop | in the exporter image, repo read-only at `/repo`, COCO read-only at `/coco`, the bundle reference folder at `/bundle` and the skellytracker reference folder at `/landed`, output folder at `/out`, `--network none` |
| `pose_decode_flip_test_parity.py`, `pose_decode_flip_test_parity_worker.py` | Parity of `pose-decode-flip-test`: chunked dumps, merge, evaluate, score, report ([0053](../entries/0053-pose-sidecar-parity-runs.md)) | host GPU; workers in the containers |
| `heatmap_decode_refinement_parity.py`, `heatmap_decode_refinement_parity_scorer.py` | Parity of `heatmap-decode-refinement`: the selection pass, gated runs, repeats, AP ([0053](../entries/0053-pose-sidecar-parity-runs.md)) | host GPU; ViTAE worker in the scratch image |
| `rtmo_sidecar_probe.py` | RTMO graph shapes, candidate-sidecar checks and `BottomupResize` vs spec letterbox/`fit` ([0020](../entries/0020-rtmo-sidecar-contract.md)) | in the container, repo at `/repo`, COCO images mounted |
| `rtmo_masked_score_check.py` | The RTMO export steps with and without `onnx_convert.masked_score` from the cached raw exports; the contract, batch 2 and 3 against batch 1, the pad row and the batch defect on COCO val2017 ([0060](../entries/0060-rtmo-masked-score.md)) | host CPU, `uv run python` from the repo root, writes to `--work` only |
| `rtmo_masked_score_bench.py` | The run time of the RTMO graphs with and without the masked-score step ([0060](../entries/0060-rtmo-masked-score.md)) | host GPU, `uv run python` from the repo root, writes to `--work` only |
| `fp16_value_info_probe.py` | `batch`: `static-batch-v1` on each b3 artifact with and without `value_info`; `parity`: the fp16 files without `value_info` against the published files (bitwise, CPU and CUDA); `rtmo-load`: the RTMO load failure of ORT 1.27.0; `new`: one conversion with `onnx_convert.fp16` against the published fp16 ([36VX](../entries/36VX-fp16-no-value-info.md)) | `batch` and `rtmo-load` in the skellytracker environment (CPU); `parity` and `new` on the host GPU with `uv run python` from the repo root |
| `batch_conversion_n_variant.py` | V3 and V5 of the skellytracker batch-conversion check (`static-batch-v1`, `S` = 3) for a set of target batches N, for example 1, 2 and 6 against 1, 2 and 4, on each size and precision of `yolox-person` and `rtmw-wholebody133`. `inputs`: input B with 6 COCO val2017 images from the hand-over functions; `check`: the `_Runner` of `tools/intake_bundle.py` and a compare with the hand-over `report.json` (skellytracker proposal bundle `proposal-verification-batches@openmmlab-exporter`; [ADR-TB5R](../entries/TB5R-verification-batches-1-2-6-evidence.md)) | `inputs` on the host with `uv run python` from the repo root; `check` in the skellytracker environment (CPU), writes to `--out` only |
| `yolox_argmax_score_check.py` | The `yolox-person` argmax-score step on the raw b1 graphs: anchors with another top class, the NumPy upstream reference, the old graph, the fp16 mask and the contract, on 3 random inputs and COCO val2017 ([Y7JK](../entries/Y7JK-yolox-person-argmax-score.md)) | host CPU, `uv run python` from the repo root, writes to `--out` only |
| `yolox_person_parity.py` | Parity of the `yolox-person` sidecar (skellytracker model addition workflow, phase 1 step 5): the sidecar path (`onnx_runtime.preprocess`, the published b3 fp32 and fp16 files of each size on CUDA, `onnx_runtime.decode_nms.NmsDecoder`, the values of the sidecar YAML) against mmdet 3.3.0 on 12 COCO val2017 images and 6 synthetic images. Gates G1 to G6 (the preprocessed input, the branch coverage, the export error, the decode alone, the final outputs, the batch-conversion report) and their negative controls are in the docstring | host GPU, `uv run python` from the repo root; starts the worker; writes to `--out` only |
| `yolox_person_parity_worker.py` | The upstream side of `yolox_person_parity.py`: the mmdet test pipeline, the decoded image, the preprocessed tensor, the anchor rows and the final detections of `YOLOXHead.predict_by_feat`, with TF32 on and off | in the exporter image, repo read-only at `/repo`, COCO read-only at `/coco`, output folder at `/out`, `--network none` |
| `rtmw_parity.py` | Parity of the `rtmw-wholebody133` sidecar (skellytracker model addition workflow, phase 1 step 5): the sidecar path (`onnx_runtime.preprocess` float32 affine crop and normalizer, the published b3 fp32 and fp16 files of each size on CUDA, `onnx_runtime.simcc.decode_simcc`, `onnx_runtime.unprojection`, the values of the sidecar YAML) against mmpose 1.3.2 `inference_topdown` with the flip test off, on COCO val2017 ground-truth person boxes, synthetic boxes and synthetic images. Path A uses the host crop (G1a, G7). Path B uses the upstream crop, so that the OpenCV warp difference of two builds is not in G5. Gates G1a to G7 and their negative controls are in the docstring | host GPU, `uv run python` from the repo root; starts the worker; writes to `--out` only |
| `rtmw_parity_worker.py` | The upstream side of `rtmw_parity.py`: the decoded image, the upstream crop and its `M`, the preprocessed tensor, the raw `simcc_x` and `simcc_y`, mmpose's own decode and the final keypoints of `inference_topdown`, the row count of each image, the upstream decode of crafted rows (scores <= 0, ties, NaN), the container re-warp check and the TF32-off forward pass | in the exporter image, repo read-only at `/repo`, COCO read-only at `/coco`, output folder at `/out`, `--network none` |
| `rtmw_parity_vocabulary.py`, `yolox_person_parity_vocabulary.py` | Copies of `rtmw_parity.py` and `yolox_person_parity.py` that read the sidecar names of skellytracker ADR-88WQ, ADR-GKD1 and ADR-G3FA. The gates and the workers do not change. The yolox copy checks the verification batches 1, 2 and 6 in G6 ([ADR-P94S](../entries/P94S-vocabulary-parity-runs.md)) | host GPU, `uv run python` from the repo root; starts the decided worker; writes to `--out` only |
| `yolox_person_reference_swap.py` | Step 3 of the skellytracker reference-implementation step for `yolox-person`: it runs the unchanged `yolox_person_parity.py` with the reference modules of the model bundle in place of the host letterbox, normalizer and `NmsDecoder` (in memory only), on the container output of an earlier run, and checks that the gates, the gate data and the sidecar-path rows do not change ([ADR-3NNK](../entries/3NNK-yolox-reference-swap.md)) | host GPU, `uv run python` from the repo root; no container run; writes to `--out` only |
| `rtmw_normalize_reference_check.py` | The RTMW branch (`imagenet`, `rgb`) of the `pre_normalize.py` reference module of the proposal bundle `proposal-normalize-input-dtype` against the host normalizer `make_normalizer("imagenet_rgb", "rgb")`: all 768 channel and value pairs, and the RTMW crops of the non-synthetic persons of `pose_parity_boxes.json` at each RTMW input size; gate set before the run: an absolute difference of at most 5e-7 ([ADR-21VF](../entries/21VF-rtmw-normalize-reference-check.md)) | CPU, `uv run python -B` from the repo root; COCO val2017; `--reference-dir` with `pre_normalize.py` and `pre_resize_interpolation.py`; writes to `--out` only |
| `host_decoder_regression_check.py` | Bit identity of the `onnx_runtime` `NmsDecoder` and `make_normalizer` of a base commit (`--base`, default `344fd8f`, read with `git show`) against the working tree: the rtmdet-person `decode_params()` at 320 and 640, the yolox-person decode block, `pipeline.decoders.build_decoder` and the normalizer, on synthetic inputs; the `[B, Q, C]` tie-order change is reported only ([ADR-H1EF](../entries/H1EF-host-code-passes-all-section-vectors.md)) | host CPU and GPU, `uv run python` from the repo root, writes to a temporary folder only |

Command-line arguments are documented in each script's docstring. Paths passed at the time
pointed at a temporary scratch directory, and the dense scripts expect the prototype's output
names (`boxes`, `scores`).
