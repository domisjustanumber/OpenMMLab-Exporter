# OpenMMLab-Exporter

Export RTMDet (COCO detection) and RTMW (Halpe-133 wholebody pose) models to
ONNX at fp32/fp16/int8 precisions and fixed batch sizes, with per-variant
COCO val2017 validation reports (PyTorch vs converted ONNX) and skellytracker
family sidecars. Feature-matched to the
[Ultralytics-Exporter](https://github.com/domisjustanumber/Ultralytics-Exporter)
pipeline; batch conversion is intentionally out of scope.

## Setup

```bash
uv sync --extra dev
```

Requires Python >= 3.14 (pinned in `.python-version`; see `pyproject.toml` for
`numpy` / `onnx` / `onnxruntime` / `pyyaml` / `pillow` / `onnxconverter-common`).
Conversion and AP/AR validation run inside Docker (`mmdeploy-convert/Dockerfile.exporter`,
image `openmmlab-exporter`, built automatically on first use):

```bash
docker build -f mmdeploy-convert/Dockerfile.exporter -t openmmlab-exporter .
```

The build is fully pinned — base image by digest, every pip requirement to an
exact version, and each clone asserted against the commit its release tag
resolved to — so a rebuild is reproducible rather than a fresh resolution of
whatever upstream happens to serve that day.

PyTorch checkpoints live in `mmdeploy-convert/pth/` (gitignored) and are baked
into the image — see [Model weights](#model-weights).

## Model weights

The upstream checkpoints may not stay downloadable, so the image is the durable
copy: `Dockerfile.exporter` bakes `mmdeploy-convert/pth/` in at `/data/pth`, and
**every worker reads weights from there**. The checkout copy is a build input,
never a source for exports — otherwise a single export mixes two vintages, since
the mmdeploy configs pull backbone checkpoints (CSPNeXt, RTMPose) in via
`init_cfg` while `--weights` names the main checkpoint.

Fetch them once with the repo's own downloader, which verifies each file against
the sha256 prefix OpenMMLab embeds in its filename:

```bash
python mmdeploy-convert/download_files.py            # fetch anything missing
python mmdeploy-convert/download_files.py --verify   # report only; downloads nothing
```

So each run first compares the two sets by name and sha256, and either proceeds,
rebuilds, or stops:

| checkout vs image | result |
|---|---|
| identical | proceed |
| checkout has weights the image lacks | **auto-rebuild** — that rebuild cannot lose anything |
| image has weights the checkout lacks | **stop** — the image is their only copy |
| same name, different bytes | **stop** — a rebuild would overwrite the baked bytes |
| `mmdeploy-convert/pth/` empty | proceed on the baked weights (restored-image case) |

```
error: the openmmlab-exporter image and .../mmdeploy-convert/pth disagree about weights.
  baked into the image only (1): a rebuild would drop them
    rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth

    rebuild anyway       --rebuild-image --force
    use the baked ones   --use-image-weights
    refetch checkpoints  python mmdeploy-convert/download_files.py
```

- `--rebuild-image` rebuilds the image (verifying first), and refuses when the
  checkout is missing weights the image holds.
- `--force` allows that rebuild anyway, dropping or replacing the baked weights.
- `--use-image-weights` skips the comparison and uses the baked weights as-is.
- `--no-build` fails instead of building when the image is absent.

Weights also decide the dynamic-graph cache key in `build/dynamic/`, together
with both mmdeploy config hashes and the image ID, so swapping a checkpoint
re-exports instead of silently reusing a graph traced from the old one. The same
composite fingerprint keys the cached PyTorch baseline, and reports record the
checkpoint sha256 they were produced from.

## Publishing the image

The image is the durable copy of the weights *and* of the pinned mmdet/mmpose
stack, so it belongs in a registry rather than only on the build machine:

```bash
docker build -f mmdeploy-convert/Dockerfile.exporter -t openmmlab-exporter .
docker tag openmmlab-exporter domscott/openmmlab-exporter:latest
docker push domscott/openmmlab-exporter:latest
```

A fresh machine can then `docker pull domscott/openmmlab-exporter` instead of
re-running the build. Record the pushed digest when you publish, so a later build
can be checked against the archive:

```bash
docker buildx imagetools inspect domscott/openmmlab-exporter:latest --format '{{.Manifest.Digest}}'
```

Published `2026-10-16`, under tags `latest` and `2026-10-16`:

```
sha256:50682efb3aa8226660641624c984f77c308ce66f6608539de3de93c77680b070
```

The base layers are mounted from `openmmlab/mmdeploy` on Docker Hub rather than
re-uploaded, so a re-publish only transfers this repo's own layers — the
mmdet/mmpose install and the baked weights.

`tzdata` is the one deliberately unpinned input: pinning it to an exact Ubuntu
point release breaks the build as soon as the archive drops that version, and it
contributes nothing but the timezone database. Everything that affects the
exported graph is pinned.

## COCO val2017

Validation and INT8 calibration read a shared COCO val2017 copy that lives
outside both checkouts, so this repo and `Ultralytics-Exporter` use the same
images and annotations — nothing is downloaded:

```
..\_coco_data\coco_val2017         (not a git repo; shared dataset root)
├── coco\images\val2017\*.jpg
├── coco\annotations\{instances,person_keypoints}_val2017.json
└── downloads\*.zip              (kept for offline re-extract)
```

Override with `--coco-cache PATH` or `OPENMMLAB_EXPORTER_COCO_CACHE`.

## Usage

Export the full matrix (all models, batch 2, fp16) with validation:

```bash
uv run python -m exporter.export_all
```

Select roles, sizes, batch sizes, and precision variants:

```bash
uv run python -m exporter.export_all --detectors --pose --sizes=nano,medium,large --batch=1,2 --fp32 --fp16 --int8
```

Export every detector and pose model at batch sizes 1, 2, and 3 for all three
precisions, calibrating int8 on person-containing images only:

```bash
uv run python -m exporter.export_all --detectors --pose --batch=1,2,3 --fp32 --fp16 --int8 --calib-person-only
```

Flags:

- `--detectors` exports RTMDet models. COCO 80-class and person-only detectors are written to separate `rtmdet/` and `rtmdet-person/` families with independent sidecars. `--pose` exports RTMW wholebody models. If neither is set, both are exported.
- `--sizes` accepts a comma/list value: detectors `nano,tiny,small,medium,large,xlarge,x-p6,l-convnext-b,l-swin-b,l-swin-b-p6`; pose `m,l-256,x-256,l-384,x-384`. `medium` selects both the 80-class `rtmdet-medium` and person-only `rtmdet-person-medium`, which are emitted to separate families.
- `--batch` / `--batches` accepts one or more fixed batch sizes (>= 1).
- `--fp32`, `--fp16`, `--int8` can be combined. If none is set, `fp16` is exported.
- `--calib-person-only` restricts INT8 calibration to COCO val2017 images that contain at least one person annotation (the `person` category in `instances_val2017.json`). Suits the person-only detectors and the pose models; may hurt AP for the 80-class detectors. Validation always uses the full val2017 set.
- `--skip-validation` exports artifacts + reports without running COCO val2017 eval (metrics are null).
- `--no-build` fails instead of building the Docker image when it is missing.
- `--rebuild-image`, `--force`, and `--use-image-weights` reconcile the image's baked weights with `mmdeploy-convert/pth/` — see [Model weights](#model-weights).
- `--dry-run` prints the export matrix without doing work.

## Output

Split by lifetime, so cleaning the scratch and publishing are different commands:

```
build/       disposable   dynamic-graph cache (build/dynamic) + eval metrics (build/metrics)
exports/     publishable  per-family .onnx + .report.{json,html} + .pipeline/.env.json + sidecar
                          YAML, plus timestamped report-overview-*.{json,html}
eval_cache/  disposable   cached PyTorch baseline AP/AR JSON, keyed by weights fingerprint
```

`rm -rf build/` is always safe; it only costs one re-export per model. Relocate the
first two with `--build-root` and `--exports-root`.

Each variant is exported, validated, and reported sequentially. If both
`*.report.json` and `*.report.html` already exist beside an ONNX artifact (and
the JSON parses), that variant is skipped, so interrupted runs resume. The
family sidecar is rewritten after every variant (and every skip), so it always
converges on the complete on-disk catalog.

Precision mechanics: fp32 ONNX is exported via mmdeploy (dynamic batch graph
cached per model under `build/dynamic/`, then pinned to the fixed batch).
fp16 keeps fp32 model I/O and converts the graph internally (like Ultralytics
`quantize=16`, with a topological re-sort of cast nodes). int8 is ONNX Runtime
QDQ quantization calibrated on up to 500 COCO val2017 images (MinMax,
per-channel weights; `--calib-person-only` restricts the pool to images
containing a person); the graph is upgraded to ONNX opset 13 first when needed,
and keeps float32 model I/O (per-precision input dtypes in the sidecar are read
from the actual graphs).

Output:

```
exports/
├── report-overview-<UTCstamp>.json
├── report-overview-<UTCstamp>.html
├── detectors/
│   ├── object_detectors/rtmdet/                 # COCO 80-class
│   │   ├── rtmdet.yaml                          # family sidecar
│   │   ├── rtmdet-medium_b2_fp16.onnx
│   │   ├── rtmdet-tiny_b2_fp16.onnx
│   │   ├── rtmdet-x-p6_b2_fp16.onnx
│   │   ├── rtmdet-l-convnext-b_b2_fp16.onnx
│   │   ├── rtmdet-l-swin-b_b2_fp16.onnx
│   │   ├── rtmdet-l-swin-b-p6_b2_fp16.onnx
│   │   └── ...
│   ├── object_detectors/rtmdet-person/          # person-only
│   │   ├── rtmdet-person.yaml                   # family sidecar
│   │   ├── rtmdet-person-nano_b2_fp16.onnx
│   │   └── ...
│   └── keypoint_detectors/rtmw/wholebody/
│       ├── rtmw-wholebody.yaml                  # family sidecar
│       ├── rtmw-wholebody-m_b2_fp16.onnx
│       └── ...
```

All artifacts include the batch size and end with the precision suffix, e.g.
`rtmdet-person-medium_b2_fp16.onnx` or `rtmw-wholebody-m_b1_fp32.onnx`. Raw-head
exports carry no in-graph NMS; the sidecar `decode` block describes the
consumer-side contract.

### Validation reports

Every exported ONNX gets adjacent `*.report.json` / `*.report.html` comparing
the PyTorch fp32 baseline with the converted ONNX on COCO val2017:

- **Performance table:** AP and AR for PyTorch vs converted ONNX, FPS measured
  with CPU ONNX Runtime in fixed-batch drop-last mode, ONNX file size, sha256.
  Person-only models (rtmdet-person nano/medium) are headline-reported on the COCO
  person category — standard COCOeval AP averages over all 80 categories, which
  would divide a person model's AP by ~80; the full-dataset AP/AR are kept in
  `metrics_detail` for transparency.
- **Validation detail:** batching policy, static batch size, full/evaluated/
  dropped image counts (the remainder dropped by drop-last is reported).
- **Export environment:** GPU name, CUDA and driver versions, ONNX Runtime
  providers, run date, project version, and package versions (host packages
  merged with the in-container mmdeploy/mmdet/mmpose versions).

PyTorch baselines are cached per (weights, batch) with a sha256 fingerprint
under `eval_cache/` and shared across precisions. Pose models are evaluated
on the 17 COCO body keypoints (indices 0-16 of the Halpe-133 output).
ONNX artifacts are raw-head exports, so validation applies the consumer-side
decoding the sidecar declares (score >= 0.05, class-wise NMS IoU 0.6, top 100 —
mirroring the PyTorch test config) before COCOeval, exactly as Ultralytics
validates its un-NMS'd ONNX exports through its predictor postprocess.

### Accuracy & benchmarking caveats

Both caveats below are surfaced in every generated report — the JSON `notes`
block and a **Notes & Caveats** section in the HTML — so the numbers are not
read in isolation.

- **NMS is applied outside the ONNX graph.** Detector exports use the raw-head
  (`_no-nms`) config: the graph's `NonMaxSuppression` is neutralized
  (IoU threshold 1.0, no score filter, no top-k cap) so the artifact emits the
  full dense detection set, and NMS/decoding is left to the consumer (see the
  sidecar `decode` block). Measured AP/AR therefore depend on the consumer's
  decode settings and **may differ from an export that bakes NMS into the
  graph**. Pose models contain no NMS.
- **FPS depends on batch size.** Throughput is measured at each artifact's
  fixed batch size (CPU ONNX Runtime, drop-last) and the PyTorch baseline is
  evaluated at the same batch size. FPS / ms-per-image scale strongly with
  batch size, so they are only comparable between runs at the **same** batch
  size; a fixed batch also drops the trailing dataset remainder (reported as
  the drop-last counts).

After a run, `exports/report-overview-<UTCstamp>.{json,html}` aggregates all
variants into sortable detector/pose tables with two rows per variant
(PyTorch + ONNX).

### Skellytracker sidecars

Each role exports one YAML sidecar per family following the skellytracker
[sidecar spec](https://github.com/freemocap/skellytracker/blob/philip/sidecar_implementation/specs/sidecar-spec.md):
`rtmdet.yaml`, `rtmdet-person.yaml`, and `rtmw-wholebody.yaml`.

- **Detectors** (`role: [object_detector]`) declare one `detections` output
  (`shape`/`rank`, `fields: [x1, y1, x2, y2, score]`, xyxy) and a top-level
  `decode` with `requires_nms: true`. The class-id tensor has no spec semantic,
  so it is not declared; `max_detections` is omitted when the graph's box count
  is dynamic.
- **Pose** (`role: [pose_estimator]`) declares `simcc_x`/`simcc_y` outputs and,
  under `pose`: `estimator_type: top_down_single_person`,
  `requires_object_detector: true`, `input.resize.method: affine_person_crop`
  (with `crop_policy`), `decode.method: simcc`, `tracked_points` (133
  COCO-WholeBody names) and a named `wholebody` skeleton of name-pair edges —
  plus an `overlay` whose groups select edge subsets.
- `input` carries a per-precision `dtype` map and a **named** `normalization`
  mode (`imagenet_bgr` / `imagenet_rgb`); per-size input `shape` and
  `resize.target_size` live under each `sizes.<size>` entry.
- `sizes.<size>.onnx.batch_artifacts` lists each precision artifact, adding a
  per-batch `output_shapes` array (parallel to `outputs`) when a size ships more
  than one batch.

Batch size conversion is not part of the contract: `batching` is just
`{batch_axis: 0}` and nothing in the YAML describes how to rewrite a graph to a
different batch size.

## Tests

```bash
uv run --extra dev pytest
```

Host-side unit tests cover the registry/naming, batch specialization, fp16
conversion (synthetic ONNX), CPU benchmark + drop-last statistics, report and
overview payloads/HTML, sidecar schemas (synthetic families), and the CLI matrix
(including resume/skip). Docker-based export/eval is exercised by running the
CLI against the built image.

## Source checkpoints

The `rtmdet/` family covers all nine full-COCO entries in the upstream
MMDetection RTMDet table, including the medium, P6, ConvNeXt-B and Swin-B
variants. Person-only nano and medium remain exclusively in `rtmdet-person/`.
The standard checkpoints come from the OpenMMLab model zoo; P6 and Swin /
ConvNeXt detector checkpoints come from the URLs recorded in
`mmdeploy-convert/download_files.py`. Person-tuned checkpoints originate from
<https://platform.openmmlab.com/deploee/onnx-detail?search=rtmdet%20person%20static>.
