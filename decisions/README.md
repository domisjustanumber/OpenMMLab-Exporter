# Decision log

Technical decisions for OpenMMLab-Exporter, with the evidence behind them. Read the relevant
entries before changing export, evaluation, sidecar or Docker code, so settled questions and
completed measurements aren't repeated.

Each entry gives the decision, its context, the measured evidence (with the script that
produced it, in [`scripts/`](scripts/)), the alternatives rejected, and a "Not repeated"
section for pitfalls already hit. When a decision changes, add a new entry and mark the old one
superseded rather than rewriting history.

| # | Decision | Status |
|---|----------|--------|
| [0001](entries/0001-coco-scorer-category-mapping.md) | COCO scorer maps labels through sorted category ids; standard person AP | accepted |
| [0002](entries/0002-published-ap-gate.md) | PyTorch baselines must reproduce published AP within 0.01; all 7 detectors do | accepted |
| [0003](entries/0003-rtmw-height-width.md) | RTMW sizes: configs write (w, h); ONNX input `[N, 3, 256, 192]` | accepted; verified on a real RTMW export ([0019](entries/0019-rtmw-real-export-sidecar-contract.md)) |
| [0004](entries/0004-channel-order-per-family.md) | Channel order is a family property (RTMDet BGR, RTMW RGB) | accepted; RTMW family name superseded by [0039](entries/0039-keypoint-model-id-format.md) |
| [0005](entries/0005-dropped-models-unobtainable-weights.md) | X-P6, ConvNeXt-B, Swin-B, Swin-B-P6 dropped: weights 404, `mim` fails silently | accepted |
| [0006](entries/0006-docker-image-dockerfile-stamp.md) | Exporter image stamped with its Dockerfile hash; stale images rebuilt | accepted; reconciliation table superseded by [0030](entries/0030-published-image-workflow.md), flags by [0026](entries/0026-cli-changes.md) |
| [0007](entries/0007-upstream-configs-only.md) | Export from upstream configs unchanged; `_no-nms` configs removed | accepted |
| [0008](entries/0008-cut-nms-tail.md) | Cut mmdeploy's NMS tail off detector graphs (AP parity, up to 5× faster) | accepted; scores wording and graph-version rule superseded in part by [0058](entries/0058-yolox-person-export-only.md) |
| [0009](entries/0009-detector-output-layout-and-decode.md) | RTMDet-person `boxes` + `scores`; sidecar `selection: nms` with upstream `test_cfg`; no `nms_pre` | accepted; matches skellytracker vNEXT spec |
| [0010](entries/0010-validation-split.md) | PyTorch eval in the container; all ONNX eval on the host GPU from the sidecar | accepted |
| [0011](entries/0011-ap-only-comparison.md) | Compare by whole-run AP only (fp32 ≤ 0.005, fp16 ≤ 0.01); no per-image matching | accepted; fp16 parent and enforcement superseded by [0024](entries/0024-comparison-gate.md) |
| [0012](entries/0012-tf32-left-on.md) | TF32 left on; batch differences on CUDA are TF32 noise | accepted |
| [0013](entries/0013-fp16-and-batch-parity.md) | fp16 and batch 1/2/4 keep AP within 0.0004 of PyTorch | evidence |
| [0014](entries/0014-dependencies-onnxruntime-gpu-torch.md) | `onnxruntime-gpu` + cu130 torch/torchvision; lock limited to Windows/Linux | accepted; torch, torchvision and pycocotools parts superseded by [0027](entries/0027-one-decoder-no-torch-on-host.md) |
| [0015](entries/0015-representative-reexport-2026-10-20.md) | Representative re-export through `export_all`: 10 artifacts, all within 0.0003 AP of PyTorch | evidence |
| [0016](entries/0016-ingraph-nms-at-runtime-thresholds.md) | In-graph NMS at runtime thresholds: +9–11 ms for 80 classes on CUDA, negligible for person or CPU | evidence |
| [0017](entries/0017-person-detectors-only.md) | Only the person-only RTMDet detectors are exported; COCO-80 `rtmdet` family removed | accepted; detector list superseded in part by [0058](entries/0058-yolox-person-export-only.md) |
| [0018](entries/0018-end-to-end-fps-with-onnx-nms.md) | FPS is end to end (preprocess + inference + ONNX NMS decode at the sidecar default), comparable with YOLO26 | accepted; report fields and device-mode stage boundaries superseded by [0034](entries/0034-stage-timings-and-dataset.md) |
| [0019](entries/0019-rtmw-real-export-sidecar-contract.md) | Real RTMW M export confirms the ONNX input/output contract and generated sidecar | evidence; RTMW sidecar name and stem superseded by [0039](entries/0039-keypoint-model-id-format.md) |
| [0020](entries/0020-rtmo-sidecar-contract.md) | RTMO fits the vNEXT bottom-up contract; sidecar writer emits `fit` | accepted; sidecar-only; family id, sidecar name and folder superseded by [0039](entries/0039-keypoint-model-id-format.md) |
| [0021](entries/0021-adopt-schema3-architecture.md) | Adopt the schema-3 architecture: adapters, `pipeline/`, generic packages, Docker bridge only | accepted |
| [0022](entries/0022-skellybench-exporter-split.md) | skellybench probes and scores the ONNX side; the exporter validates the source model and collects the container environment | accepted |
| [0023](entries/0023-source-pass-and-notes.md) | The source model is scored with the source library's own tool (`tools/test.py`); model reports carry `accuracy_notes` and `performance_notes` | accepted; extends [0010](entries/0010-validation-split.md) |
| [0024](entries/0024-comparison-gate.md) | Comparison gate: fp32 against the source (0.005), fp16 against its fp32 parent (0.01), no warn band, failure blocks the sidecar | accepted; supersedes parts of [0011](entries/0011-ap-only-comparison.md) |
| [0025](entries/0025-pose-export-only-and-rtmo.md) | RTMW and RTMO are export only; RTMO joins the matrix with a dynamic-row contract | accepted; extends [0020](entries/0020-rtmo-sidecar-contract.md); RTMW and RTMO family ids superseded by [0039](entries/0039-keypoint-model-id-format.md); the RTMO sidecar superseded by [0040](entries/0040-rtmo-model-only-sidecar-switch.md); open items 1 and 3 answered by [0060](entries/0060-rtmo-masked-score.md) |
| [0026](entries/0026-cli-changes.md) | CLI: batch 3, fp16 default, size keys across families, Docker flags `--rebuild-docker` and `--no-docker-build`, `--force` meaning | accepted |
| [0027](entries/0027-one-decoder-no-torch-on-host.md) | One ONNX `NonMaxSuppression` decoder; no torch, torchvision or pycocotools on the host; `preload_dlls()` before every session | accepted; supersedes parts of [0014](entries/0014-dependencies-onnxruntime-gpu-torch.md) |
| [0028](entries/0028-raw-export-and-source-pass-reuse.md) | Raw exports and source passes are reused by key (`build/raw/<stem>.creation.json`, `protocol.params.source_key`); the AP gate also checks a reused pass | accepted; amends [0002](entries/0002-published-ap-gate.md); published-artifact reuse rule superseded by [0035](entries/0035-published-artifact-reuse-and-p8-reexport.md) |
| [0029](entries/0029-scorer-parity.md) | pycocotools and faster-coco-eval give the same AP to 6 decimals on the same detections | evidence |
| [0030](entries/0030-published-image-workflow.md) | Published image workflow: `df-<sha>` tags, weights label, manifest-only baking, recovery from the image, per-checkpoint layers | accepted; supersedes the reconciliation table of [0006](entries/0006-docker-image-dockerfile-stamp.md) |
| [0031](entries/0031-per-checkpoint-layers-evidence.md) | First real build: per-checkpoint layers are byte-reproducible across contexts; two Docker bugs fixed | evidence |
| [0032](entries/0032-rtmw-l-config-pairing-and-backbones.md) | RTMW-L checkpoints need the `rtmw-l` configs (the legacy X pairing left weights random); the four `init_cfg` backbone checkpoints are never read | accepted; fixes a pre-migration bug |
| [0033](entries/0033-partial-p8-cutover.md) | Partial P8 cutover: legacy modules removed, docs rewritten in ASD-STE100; `exports/` keeps pre-schema-3 reports until the full re-export | accepted |
| [0034](entries/0034-stage-timings-and-dataset.md) | Stage timings (Ultralytics boundaries, explicit device upload in preprocess), stage providers, excluded letterbox time, null source stages, adapter `dataset()` and the dataset blocks (skellybench 0.4.0) | accepted; amends [0018](entries/0018-end-to-end-fps-with-onnx-nms.md) |
| [0035](entries/0035-published-artifact-reuse-and-p8-reexport.md) | A published fp32 is reused only when its creation record has the current export key; the P8 `--force` re-export (66 artifacts, AP and throughput tables, a transient mmdeploy failure) | accepted; supersedes a rule of [0028](entries/0028-raw-export-and-source-pass-reuse.md) |
| [0036](entries/0036-retire-legacy-evidence-scripts.md) | Delete the tag `pre-schema3`; retire `make_variants.py`, `run_baselines.py` and `bench_ingraph_nms.py`; commit `38ed76f` keeps the last legacy state | accepted |
| [0037](entries/0037-openvino-gpu-device-only.md) | Pass only the OpenVINO GPU device to the session (removes two ORT warnings and a silent CPU risk); the iGPU speed has two states, so fp16 is not slower than fp32 | accepted; corrects the fp16 reading of [0034](entries/0034-stage-timings-and-dataset.md) and [0035](entries/0035-published-artifact-reuse-and-p8-reexport.md) |
| [0038](entries/0038-plans-local-only.md) | `plans/` is a local working folder; the migration decisions D1 to D32 move to [migration-decisions.md](migration-decisions.md); `AGENTS.md` is the single agent instructions file | accepted |
| [0039](entries/0039-keypoint-model-id-format.md) | Keypoint model ids are `{family}-{keypoints}[-{training}]` in `{family}/{keypoints}/`: RTMW is `rtmw-wholebody133`, RTMO body7 is `rtmo-coco17-body7`; skellytracker has not accepted the format | accepted; supersedes the RTMW and RTMO ids and folders of [0004](entries/0004-channel-order-per-family.md), [0019](entries/0019-rtmw-real-export-sidecar-contract.md), [0020](entries/0020-rtmo-sidecar-contract.md) and [0025](entries/0025-pose-export-only-and-rtmo.md) and the family names of D6 and D26 |
| [0040](entries/0040-rtmo-model-only-sidecar-switch.md) | RTMO exports the model only: the adapter capability `sidecar` (optional, default True) is False for RTMO, so the run writes no RTMO sidecar while its spec is pending; the run never removes an earlier sidecar | superseded by [0050](entries/0050-no-sidecar-while-spec-pending.md) |
| [0041](entries/0041-rtmw-wrist-gate.md) | The RTMW raw wrist score is a suitable `score_gate` value for the hand ROI refiner at every size, fp32 and fp16, with one threshold for each size; the decoded RTMW visibility is dropped for all sizes; H3 confirmed on COCO-WholeBody | evidence; only for persons that Holistic can track (36.6 % of the hands) |
| [0042](entries/0042-sidecar-source-and-artifact-hashes.md) | The sidecar has a top-level `source` (written by the pipeline) and the `sha256` of each artifact; the pipeline checks each hash before it writes the file | accepted; amends the "Sidecar" section of `pipeline/ARTIFACT_CONTRACT.md` |
| [0050](entries/0050-no-sidecar-while-spec-pending.md) | No family writes a sidecar while its sidecar intake is not `describes`: `rtmdet-person`, RTMW and RTMO set `capabilities["sidecar"]` to False | accepted; supersedes [0040](entries/0040-rtmo-model-only-sidecar-switch.md) in full; amends the "Sidecar" section of `pipeline/ARTIFACT_CONTRACT.md` |
| [0052](entries/0052-hand-handedness-upstream.md) | The MediaPipe hand label `Right` names the right hand of the person in an image that is not mirrored: upstream `HandLandmarker` +0.861 / −0.862; the legacy and Tasks label maps are opposite, so the legacy "mirrored" sentence agrees | evidence; extends [0041](entries/0041-rtmw-wrist-gate.md) (H3) |
| [0053](entries/0053-pose-sidecar-parity-runs.md) | Parity runs of five pose sidecar proposals: SimCC and normalize pass; affine, flip test and heatmap fail only on the ViTPose families, because ONNX Runtime CUDA is not run-to-run deterministic on the ViT graphs (`use_deterministic_compute` fixes it) | evidence |
| [0054](entries/0054-rtmpose-halpe26-export-only.md) | `rtmpose-halpe26` (7 sizes, `--pose`) is export only; no sidecar; configs change only on line 1; the `m-384` config keeps `petrel` | accepted; extends D6 |
| [0055](entries/0055-dwpose-wholebody133-ubody-export-only.md) | `dwpose-wholebody133-ubody` (5 sizes, `--pose`) is export only; no sidecar; display name `DWPose WholeBody` | accepted; extends D6 |
| [0056](entries/0056-rtmpose-dwpose-export-checks.md) | The 12 new pose checkpoints pass the 0032 checks (strict load, equal graph hashes, no backbone read, no network); interim, batch 1, fp32 only | evidence |
| [0057](entries/0057-model-selection.md) | `--sizes m` also selects `m-<suffix>`; `--models` takes size ids and `fnmatchcase` patterns, with no role flag; no match exits 2; T17 rename deferred | accepted; extends D17 |
| [0058](entries/0058-yolox-person-export-only.md) | `yolox-person` (HumanArt YOLOX n to x, `--detectors`) is export only; `nms_cut(score_class=0)` keeps the person score of the 80-class head; `SCORE_CLASS_VERSION`; phase 0 probe passes; the rtmlib and skellytracker `onnx_sdk` files are the same files and the same weights | accepted; extends D6 and D17; supersedes D9 in part |
| [0059](entries/0059-yolox-person-onnx-sdk-parity.md) | The 36 `yolox-person` artifacts match the rtmlib and skellytracker `onnx_sdk` graphs: fp32 within 6e-6 score and 0.0022 px (TF32 off), equal NMS boxes; fp16 within one anchor per image; class 0 is the top class of every scored anchor | evidence |
| [0060](entries/0060-rtmo-masked-score.md) | RTMO keeps the in-graph NMS; the host step `onnx_convert.masked_score` puts the masked `/TopK_1` score in `dets`, which fixes the rows at batch > 1 and the pad row; the host NMS cut (1.9 to 3.9 times slower) and a capped cut (loses rows) are rejected; the mmdeploy caps do not change the top 20 rows | accepted; extends [0020](entries/0020-rtmo-sidecar-contract.md), [0025](entries/0025-pose-export-only-and-rtmo.md) and D9 |

## Open work

The schema-3 migration (decisions D1 to D32 in [migration-decisions.md](migration-decisions.md))
resolves the ΔAP enforcement, the torch dependency and the cache hygiene items below. It also
adds RTMO to the export matrix. Its decisions are recorded in 0021 to 0037. New entries start at 0061. Parallel branches hold 0040 to 0051: check every
branch before you take a number.

Still open after the migration:

- **Pose accuracy:** skellybench needs a keypoint predictions format and OKS AP. Then RTMW
  (COCO-WholeBody vs COCO-17, person-box source) and RTMO (dynamic rows, the spec's `fit` text,
  [0025](entries/0025-pose-export-only-and-rtmo.md); the caps for crowded scenes, the upstream
  `RTMOHead.predict`, [0060](entries/0060-rtmo-masked-score.md)).

The bullets below were written before the migration. Several are resolved: the ΔAP limits are
enforced (D5), torch left the host (D13), `exporter/sidecar.py` and `models.FAMILY_NMS` no longer
exist (the adapters hold those values), and RTMO is in the export matrix.

- **ΔAP limits are reported, not enforced.** `validate_onnx_artifact` should fail a variant
  beyond fp32 0.005 / fp16 0.01 ([0011](entries/0011-ap-only-comparison.md)).
- **RTMW host-side ONNX eval** (top-down: person boxes, affine crop, SimCC decode) is not
  implemented. RTMW ONNX AP is reported as not evaluated ([0010](entries/0010-validation-split.md)).
- **RTMO is a sidecar-only family.** The exporter writes `rtmo-body7.yaml` with `fit`, but
  RTMO is not in the export matrix and has no host-side AP path. The spec's detailed
  `input.resize` section still needs `fit` ([0020](entries/0020-rtmo-sidecar-contract.md)).
- **Preprocessing and NMS settings from the config:** `sidecar.DETECTOR_RESIZE` and
  `models.FAMILY_NMS` are hand-checked constants. The export worker should resolve the upstream
  config and write `<stem>.preprocess.json` ([0009](entries/0009-detector-output-layout-and-decode.md)).
- **Sidecar `schema_version: vNEXT`** awaits a released skellytracker version string; the
  updated spec now documents the person-only `boxes` + `scores` layout, host `selection: nms`,
  and per-size row counts ([0009](entries/0009-detector-output-layout-and-decode.md),
  [0017](entries/0017-person-detectors-only.md)). The spec's RTMW example also has the correct sizes.
- **Pose FPS** times only preprocess and inference; the SimCC decode is not timed yet
  ([0018](entries/0018-end-to-end-fps-with-onnx-nms.md)).
- **Torch may no longer be needed.** With only person detectors, a torch-free host NMS would
  do ([0017](entries/0017-person-detectors-only.md)); dropping torch saves about 3 GB.
- **Cache hygiene:** `build/upstream_probe/` and the pre-cut dynamic graphs in `build/dynamic/`
  are disposable.
