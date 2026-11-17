# Decision log: historical entries

These entries are `rejected`, `superseded by XXXX`, `absorbed into <path>#<anchor>`,
`evidence; used by XXXX` or `done`. They are not in the read path. Read an entry here only to find
the reason for a decision. The [index](README.md) has the Active and Proposed entries and the
[Rules](README.md#rules).

### Historical

| # | Decision | Status |
|---|----------|--------|
| [0002](entries/0002-published-ap-gate.md) | PyTorch baselines must reproduce published AP within 0.01; all 7 detectors do | superseded by 04Q8 |
| [0003](entries/0003-rtmw-height-width.md) | RTMW sizes: configs write (w, h); ONNX input `[N, 3, 256, 192]` | superseded by 5MH4 |
| [0004](entries/0004-channel-order-per-family.md) | Channel order is a family property (RTMDet BGR, RTMW RGB) | superseded by 5MH4 |
| [0006](entries/0006-docker-image-dockerfile-stamp.md) | Exporter image stamped with its Dockerfile hash; stale images rebuilt | superseded by F5VE |
| [0007](entries/0007-upstream-configs-only.md) | Export from upstream configs unchanged; `_no-nms` configs removed | absorbed into [`AGENTS.md#export-and-accuracy-rules`](../AGENTS.md#export-and-accuracy-rules) |
| [0008](entries/0008-cut-nms-tail.md) | Cut mmdeploy's NMS tail off detector graphs (AP parity, up to 5× faster) | superseded by T05Z |
| [0009](entries/0009-detector-output-layout-and-decode.md) | RTMDet-person `boxes` + `scores`; sidecar `selection: nms` with upstream `test_cfg`; no `nms_pre` | superseded by CT0V |
| [0010](entries/0010-validation-split.md) | PyTorch eval in the container; all ONNX eval on the host GPU from the sidecar | absorbed into [`AGENTS.md#export-and-accuracy-rules`](../AGENTS.md#export-and-accuracy-rules) |
| [0011](entries/0011-ap-only-comparison.md) | Compare by whole-run AP only (fp32 ≤ 0.005, fp16 ≤ 0.01); no per-image matching | superseded by 04Q8 |
| [0012](entries/0012-tf32-left-on.md) | TF32 left on; batch differences on CUDA are TF32 noise | absorbed into [`AGENTS.md#export-and-accuracy-rules`](../AGENTS.md#export-and-accuracy-rules) |
| [0013](entries/0013-fp16-and-batch-parity.md) | fp16 and batch 1/2/4 keep AP within 0.0004 of PyTorch | evidence; used by 04Q8 |
| [0014](entries/0014-dependencies-onnxruntime-gpu-torch.md) | `onnxruntime-gpu` + cu130 torch/torchvision; lock limited to Windows/Linux | superseded by TXP5 |
| [0016](entries/0016-ingraph-nms-at-runtime-thresholds.md) | In-graph NMS at runtime thresholds: +9–11 ms for 80 classes on CUDA, negligible for person or CPU | evidence; used by T05Z |
| [0017](entries/0017-person-detectors-only.md) | Only the person-only RTMDet detectors are exported; COCO-80 `rtmdet` family removed | superseded by T05Z |
| [0018](entries/0018-end-to-end-fps-with-onnx-nms.md) | FPS is end to end (preprocess + inference + ONNX NMS decode at the sidecar default), comparable with YOLO26 | superseded by W9RE |
| [0019](entries/0019-rtmw-real-export-sidecar-contract.md) | Real RTMW M export confirms the ONNX input/output contract and generated sidecar | evidence; used by 5MH4 |
| [0020](entries/0020-rtmo-sidecar-contract.md) | RTMO fits the vNEXT bottom-up contract; sidecar writer emits `fit` | superseded by 5MH4 |
| [0021](entries/0021-adopt-schema3-architecture.md) | Adopt the schema-3 architecture: adapters, `pipeline/`, generic packages, Docker bridge only | superseded by 8RJP |
| [0024](entries/0024-comparison-gate.md) | Comparison gate: fp32 against the source (0.005), fp16 against its fp32 parent (0.01), no warn band, failure blocks the sidecar | superseded by 04Q8 |
| [0025](entries/0025-pose-export-only-and-rtmo.md) | RTMW and RTMO are export only; RTMO joins the matrix with a dynamic-row contract | superseded by 5MH4 |
| [0026](entries/0026-cli-changes.md) | CLI: batch 3, fp16 default, size keys across families, Docker flags `--rebuild-docker` and `--no-docker-build`, `--force` meaning | superseded by M4HF |
| [0027](entries/0027-one-decoder-no-torch-on-host.md) | One ONNX `NonMaxSuppression` decoder; no torch, torchvision or pycocotools on the host; `preload_dlls()` before every session | superseded by TXP5 |
| [0028](entries/0028-raw-export-and-source-pass-reuse.md) | Raw exports and source passes are reused by key (`build/raw/<stem>.creation.json`, `protocol.params.source_key`); the AP gate also checks a reused pass | superseded by 04Q8 |
| [0029](entries/0029-scorer-parity.md) | pycocotools and faster-coco-eval give the same AP to 6 decimals on the same detections | evidence; used by 0023 |
| [0030](entries/0030-published-image-workflow.md) | Published image workflow: `df-<sha>` tags, weights label, manifest-only baking, recovery from the image, per-checkpoint layers | superseded by F5VE |
| [0031](entries/0031-per-checkpoint-layers-evidence.md) | First real build: per-checkpoint layers are byte-reproducible across contexts; two Docker bugs fixed | evidence; used by F5VE |
| [0033](entries/0033-partial-p8-cutover.md) | Partial P8 cutover: legacy modules removed, docs rewritten in ASD-STE100; `exports/` keeps pre-schema-3 reports until the full re-export | superseded by 8RJP |
| [0034](entries/0034-stage-timings-and-dataset.md) | Stage timings: Ultralytics boundaries, device upload in preprocess, stage providers, excluded letterbox, null source stages, `dataset()` (skellybench 0.4.0) | superseded by W9RE |
| [0035](entries/0035-published-artifact-reuse-and-p8-reexport.md) | A published fp32 is reused only when its creation record has the current export key; the P8 `--force` re-export of 66 artifacts | superseded by 04Q8 |
| [0036](entries/0036-retire-legacy-evidence-scripts.md) | Delete the tag `pre-schema3`; retire `make_variants.py`, `run_baselines.py` and `bench_ingraph_nms.py`; commit `38ed76f` keeps the last legacy state | superseded by 8RJP |
| [0038](entries/0038-plans-local-only.md) | `plans/` is a local working folder; D1 to D32 move to `migration-decisions.md`; `AGENTS.md` is the single agent instructions file | superseded by 29WB |
| [0040](entries/0040-rtmo-model-only-sidecar-switch.md) | RTMO exports the model only: the adapter capability `sidecar` is False for RTMO while its spec is pending; the run never removes an earlier sidecar | superseded by 0050 |
| [0056](entries/0056-rtmpose-dwpose-export-checks.md) | The 12 new pose checkpoints pass the 0032 checks (strict load, equal graph hashes, no backbone read, no network); interim, batch 1, fp32 only | evidence; used by 0054 |
| [0057](entries/0057-model-selection.md) | `--sizes m` also selects `m-<suffix>`; `--models` takes size ids and `fnmatchcase` patterns, with no role flag; no match exits 2; T17 rename deferred | superseded by M4HF |
| [0042](entries/0042-sidecar-source-and-artifact-hashes.md) | The sidecar has a top-level `source` (written by the pipeline) and the `sha256` of each artifact; the pipeline checks each hash before it writes the file | superseded by 9JQK |
| [0058](entries/0058-yolox-person-export-only.md) | `yolox-person` (HumanArt YOLOX n to x, `--detectors`) is export only; `nms_cut(score_class=0)` keeps the person score; `SCORE_CLASS_VERSION` | superseded by Y7JK |
| [9JQK](entries/9JQK-sidecar-spec-2-0-0-writers.md) | Spec 2.0.0 sidecar writers for `yolox-person` and `rtmw-wholebody133` (`sidecar_writer`); b3 only, with `batch_conversion`; four draft writers; 0042 rules kept | superseded by W2Y4 |
| [W2Y4](entries/W2Y4-intake-rulings-yolox-rtmw.md) | Intake rulings: rtmw F1/L1 `exact` (0039 id is a departure); yolox `>=`, rtmw flip test, visibility `out of scope`; rtmw T4b `near-miss`; supersedes 9JQK | superseded by N19R |
| [3Y2Y](entries/3Y2Y-verification-batches-and-handover.md) | Verification batches b1 to b4 in the family folder; `--handover` writes `plans/handover/`; pack in skellytracker `intakes/` only for yolox and rtmw | superseded by Z6J3 |
| [N19R](entries/N19R-rebuild-writers-after-rtmw.md) | rtmdet-person and rtmo-coco17-body7 get 2.0.0 writers and rebuild bundles after the rtmw `describes`; W2Y4 intake rulings kept; supersedes W2Y4 | superseded by 8QD0 |
| [0053](entries/0053-pose-sidecar-parity-runs.md) | Parity runs of five pose sidecar proposals: SimCC and normalize pass; affine, flip test and heatmap fail only on ViTPose (ORT CUDA is not deterministic) | evidence; used by HJF1 |
| [6A8S](entries/6A8S-affine-crop-matrix-evidence.md) | The float32 crop matrix of the affine-crop-matrix proposal equals the mmpose `M` bit for bit on 38220 persons; the exact-math `M` differs by up to 3.6e-3 | evidence; used by HJF1 |
| [VB67](entries/VB67-simcc-score-rule-bundle-rerun.md) | The simcc-score-rule parity passes with the 2D reference file of the bundle on 6 runs: decode-only 0 of 11160240 values differ; AP within 7.9e-4 | evidence; used by HJF1 |
| [21VF](entries/21VF-rtmw-normalize-reference-check.md) | The normalize-dtype `pre_normalize.py` gives the RTMW host normalizer (`imagenet`, `rgb`) within 2.38e-7 on all 768 pixel values and 600 crops | evidence; used by HJF1 |
| [YR3X](entries/YR3X-normalize-reference-swap.md) | yolox-person parity with the normalize-dtype `pre_normalize.py` and landed modules: gates, G1, tensors and decode equal 3NNK; only `preprocess.py` differs | evidence; used by HJF1 |
| [3NNK](entries/3NNK-yolox-reference-swap.md) | The yolox-person parity with the bundle reference modules in place of the host code: same gates, rows, scores and classes; boxes within 1.22e-4 px | evidence; used by HJF1 |
| [H1EF](entries/H1EF-host-code-passes-all-section-vectors.md) | The `onnx_runtime` host code passes every numeric vector case of the sidecar sections of yolox and rtmw, also unused modes; rtmdet decode bit-identical | superseded by HJF1 |
| [0059](entries/0059-yolox-person-onnx-sdk-parity.md) | The 36 `yolox-person` artifacts match the rtmlib and skellytracker `onnx_sdk` graphs: fp32 within 6e-6 score and 0.0022 px; fp16 within one anchor per image | evidence; used by Y7JK |
| [TB5R](entries/TB5R-verification-batches-1-2-6-evidence.md) | `static-batch-v1` passes V3 and V5 at N = 1, 2 and 6 on all yolox and rtmw sizes (66/66, diff 0.0); evidence of the 1, 2, 3, 6 proposal | evidence; used by Z6J3 |
| [457V](entries/457V-package-version-0-2-0.md) | Package version `0.2.0`, so each sidecar writes `source.version: 0.2.0`; first for the opset 17 rtmw sidecar | superseded by D8V6 |
| [D8V6](entries/D8V6-package-version-0-3-0.md) | Package version `0.3.0`; a sidecar with new bytes needs a new version, minor for new content; supersedes 457V | superseded by C102 |
| [Q7GS](entries/Q7GS-simcc-score-map-fit.md) | Logistic SimCC score map of each rtmw size (`score-map-fit-v1`): check ECE 0.006 to 0.023, body and feet pairs, fp16 passes; l-384 body stays 0.048 | evidence; used by 557Y |
