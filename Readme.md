# OpenMMLab-Exporter

This document uses ASD-STE100 Simplified Technical English.

OpenMMLab-Exporter converts OpenMMLab models to ONNX.
It writes fp32 and fp16 artifacts with a static batch size.
It writes one skellytracker sidecar beside the artifacts for each model family that declares one.
No family writes a sidecar for now, because no sidecar intake has the verdict `describes` (decision 0050).
`yolox-person` and `rtmw-wholebody133` have sidecar writers for the sidecar spec 2.0.0. The other four
families have draft writers ([ADR-9JQK](decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)). See
[Skellytracker sidecars](#skellytracker-sidecars).

| Family | Models | What the exporter does | Sidecar writer |
|---|---|---|---|
| `rtmdet-person` | nano (320x320), medium (640x640) | Export, accuracy on COCO val2017, performance, model reports | Draft |
| `yolox-person` | n, t (416x416), s, m, l, x (640x640) | Export only | Spec 2.0.0 |
| `rtmw-wholebody133` | m, l-256, x-256 (256x192), l-384, x-384 (384x288) | Export only | Spec 2.0.0 |
| `rtmo-coco17-body7` | t (416x416), s, m, l (640x640) | Export only | Draft |
| `rtmpose-halpe26` | t, s, m-256, l-256 (256x192), m-384, l-384, x (384x288) | Export only | Draft |
| `dwpose-wholebody133-ubody` | t, s, m, l-256 (256x192), l-384 (384x288) | Export only | Draft |

Pose families are export only until skellybench supports pose scoring (decision D6).
`yolox-person` is the second person detector family. It is also export only (D6 and [ADR-Y7JK](decisions/entries/Y7JK-yolox-person-argmax-score.md)).
The export-only families get artifacts only (decision 0050).
They get no accuracy report, no performance report and no model report. The run summary tells why.

> **Legacy reports.** `exports/` still holds reports and artifacts from before schema 3.
> They stay until the full re-export with `--force`. skellybench does not read them.
> Do not treat them as schema-3 reports. See [Migration status](#migration-status).

## Measured results

The values below come from the decision log.

| Model | Source AP | Published AP | fp32 AP | fp16 AP |
|---|---|---|---|---|
| `rtmdet-person-nano`, batch 3 | 0.4033 | 0.403 | 0.4036 | 0.4036 |
| `rtmdet-person-medium`, batch 1 (before schema 3) | 0.6255 | 0.625 | 0.6255 | 0.6254 |

Sources: [0029](decisions/entries/0029-scorer-parity.md) and
[0034](decisions/entries/0034-stage-timings-and-dataset.md) for nano and
[0017](decisions/entries/0017-person-detectors-only.md) for medium. The limits are 0.005 for fp32 and
0.01 for fp16 (see [Accuracy comparison](#accuracy-comparison)).
Performance on `rtmdet-person-nano`, batch 3, fp32, 120 images, in the full run of
[0034](decisions/entries/0034-stage-timings-and-dataset.md): 325 images/s with TensorRT RTX, 260 with
CUDA, 238 with CPU and 196 with the OpenVINO iGPU (`device` mode). The `host` mode gives 329, 259, 246
and 197. The time is end to end (see [Performance](#performance)).

## Modules

- `export_all.py` is the thin CLI.
- `pipeline/` runs the export, accuracy, benchmark, report and sidecar flow. It has no family rules.
- `rtmdet_person/`, `yolox_person/`, `rtmw/`, `rtmo/`, `rtmpose/` and `dwpose/` are the family
  adapters: identity, export, artifact contract, preprocessing, sidecar and report data.
- `onnx_runtime/` has ONNX Runtime sessions, providers, preprocessing, inference, decode and throughput.
- `onnx_convert/` has the NMS cut, batch specialization and fp16 conversion.
- `report_core/` has atomic I/O, hashing, timestamps and formatting.
- `exporter/` is the Docker bridge: `docker_runner.py`, `models.py` (shared constants) and `worker/`
  (scripts that run inside the container).
- `mmdeploy-convert/` has the upstream configs, `download_files.py` and `Dockerfile.exporter`.
- `skellybench` is an external dependency. It scores runs, writes and renders reports, and probes the
  host.

## Setup

Requirements:

- Python 3.14 or later and the `uv` package manager.
- Windows or Linux x86_64.
- Docker, for the export and the source pass.
- An NVIDIA GPU and a compatible driver, for accuracy.
- COCO val2017, for accuracy and benchmark runs (see [Dataset](#dataset)).

Install the project and run the tests:

```bash
uv sync
uv run pytest
```

Use `uv run` for project commands. The tests need no network, no weights, no COCO data and no Docker.

The host has no torch, no torchvision and no pycocotools (D13). Every ONNX Runtime session calls
`ort.preload_dlls()` first. `onnxruntime-gpu[cuda,cudnn]` supplies the CUDA runtime.

Dependency groups:

```bash
uv sync --group benchmark   # OpenVINO and TensorRT RTX execution providers, for --benchmark-providers
uv sync --group evidence    # torch, torchvision, pycocotools, for decisions/scripts/ only
```

Run a command with a group through `uv run --group benchmark python export_all.py ...`.
Never add the `evidence` group to an export run.

`skellybench` 0.4.0 comes from GitHub, pinned to one commit in `pyproject.toml`
(`domisjustanumber/skellybench`). `uv sync` installs it. You do not need a local clone.

## Docker image

The export and the source pass run in a Docker image. The published image is the only source of
weights at run time.

- Image: `domscott/openmmlab-exporter:df-<sha>`. `<sha>` is the first 12 characters of the SHA-256 of
  `mmdeploy-convert/Dockerfile.exporter`. Every publish also sets the tag `latest`.
- The image holds one layer for each checkpoint in `/data/pth`. The labels
  `openmmlab-exporter.dockerfile-sha256` and `openmmlab-exporter.weights-sha256` (a JSON index of
  `{filename: sha256}`) tell what the image holds.
- `mmdeploy-convert/pth/` is only a build input. Only files from the `download_files.py` manifest
  whose SHA-256 starts with the hash in the filename are baked. Other files are ignored with a warning.
- The checkpoints that the configs name in `init_cfg` (the backbone files `cspnext-m_…` and
  `rtmpose-{m,x}_simcc-ucoco_…`) are not needed (decision 0032). They are not in the manifest. The
  current `df-dcab32049439` image does not hold them (see the last row of the table below).
- The manifest also lists the 12 checkpoints of `rtmpose-halpe26` and `dwpose-wholebody133-ubody`,
  and the 6 checkpoints of `yolox-person`. The image of 2026-10-28 holds them (see the last row of the
  table below).
- The backbone files that the rtmpose and dwpose configs name in `init_cfg` are not in the manifest.
  The export checks of decision 0056 pass (interim, batch 1, fp32). The YOLOX configs name no
  checkpoint in `init_cfg`. The probe checks of decision 0058 pass (the n, t and m exports).

A machine that only runs exports needs no setup. The run pulls the tag of its own `Dockerfile.exporter`.

### When the image workflow runs

The workflow runs only when the container is needed (D31): for an export, for a source pass that the
run cannot reuse, or with `--rebuild-docker`. `--dry-run` and `--render-reports` never change Docker
state. `--benchmark-only` leaves Docker alone unless you also pass `--rebuild-docker`.

1. Look for the tag locally. If it is absent, pull it.
2. Compare the manifest files in `pth/` with the weights label of the image, by name and SHA-256.
   A file with the same name and other bytes stops the run.
3. If `pth/` has a manifest weight that the image lacks, pull the tag again (another machine may have
   published it). Then rebuild if the weight is still missing.
4. **A run needs a checkpoint that the image lacks.** If a model that the run exports has a manifest
   checkpoint that the image label does not list, the run rebuilds the image. This happens even when
   `pth/` does not have the file. The rebuild first copies each missing weight out of the existing
   image (the local tag, else `latest`), then downloads what is still missing. A weight that is found
   nowhere stops the run before the build.
5. Build the base image and one reproducible `COPY --link` layer for each checkpoint, then publish
   `df-<sha>` and `latest`. A failed push gives a warning. A later run retries it.

The image is rebuilt and published only in these cases: the tag does not exist in the registry, `pth/`
has a manifest weight that the image lacks, the run needs a checkpoint that the image lacks, or you
pass `--rebuild-docker`. If the local image is not in the registry, the run only retries the push.
A publish needs the approval of the repository owner.

Flags:

- `--rebuild-docker` always rebuilds and publishes. It cannot combine with `--no-docker-build`,
  `--dry-run` or `--render-reports` (exit code 2).
- `--no-docker-build` allows a pull, but stops where the workflow would build.

A machine that builds and publishes the image must use the containerd image store of Docker (Docker
Desktop: Settings, General, "Use containerd for pulling and storing images"; Docker Engine:
`{"features": {"containerd-snapshotter": true}}` in `/etc/docker/daemon.json`). With the classic
store, a build stops with these instructions. A machine that only pulls needs no change.

Fetch or check checkpoints by hand:

```bash
python mmdeploy-convert/download_files.py            # fetch what is missing
python mmdeploy-convert/download_files.py --verify   # report only; downloads nothing
```

Check a published tag without a pull:

```bash
docker buildx imagetools inspect domscott/openmmlab-exporter:latest --format '{{json .Image.Config.Labels}}'
```

Published images:

| Date | Tag | Manifest digest | Weights |
|---|---|---|---|
| 2026-10-21 | `df-dcab32049439` | `sha256:fbe2844725c7d8767180323df2559cfa371c3c0f4caaf72d619c2c031d49e03f` | 11 checkpoints (with the 4 backbones, without RTMO), one layer each |
| 2026-10-21 | `df-dcab32049439` | `sha256:dd6caa8d1b471043ce7e8cced38d161e74d79c073c3c99cf9cd4d8fa87a674c1` | 15 checkpoints (the 4 RTMO checkpoints added) |
| 2026-10-21 | `df-dcab32049439` (also `latest`) | `sha256:fe297e9fa18dd31738994209217f124f9f27357e89414aa432c607e3f08807bc` | 11 checkpoints (the 4 backbones dropped, 0032). No layer uploaded: every layer already existed. |
| 2026-10-28 | `df-dcab32049439` (also `latest`) | `sha256:57e012d2575d44134380cfb41e9e367b1d4d74920cc2d6020193c109ef702456` | 29 checkpoints (the 12 `rtmpose-halpe26` and `dwpose-wholebody133-ubody` and the 6 `yolox-person` checkpoints added) |

The layers are reproducible: a rebuild from the same Dockerfile and weights on any machine gives the
same digest ([0031](decisions/entries/0031-per-checkpoint-layers-evidence.md)).
The workflow is in [ADR-F5VE](decisions/entries/F5VE-docker-image.md).

## Dataset

Accuracy and benchmark runs need COCO val2017. The program finds the dataset in this order:

1. The `--coco-root` option.
2. The `OPENMMLAB_EXPORTER_DATA_ROOT` environment variable.
3. The `../_datasets/coco_data/coco_val2017` directory beside the checkout.

The dataset root must contain:

```text
coco/images/val2017/*.jpg
coco/annotations/instances_val2017.json
```

Do not commit dataset files.

## Usage

Use `uv run python export_all.py --help` to list all options.

```powershell
# Preview the matrix and what the image workflow would do. Nothing changes.
uv run python export_all.py --detectors --sizes nano --dry-run

# Export only, no accuracy
uv run python export_all.py --detectors --sizes nano --batch 1 --fp32 --skip-validation

# The person detectors (default: batch 3, fp16 and fp32). rtmdet-person gets export, accuracy and
# model reports. yolox-person gets export only.
uv run python export_all.py --detectors

# Export the YOLOX person detectors at batch 1, 2 and 3 (export only)
uv run python export_all.py --models "yolox-person-*" --batch 1,2,3

# Export the pose families (export only)
uv run python export_all.py --pose

# Export one model, selected by its size id
uv run python export_all.py --models rtmpose-halpe26-m-256

# Export the m size of RTMW and RTMO. Quote a list with *: Git Bash expands an unquoted *.
uv run python export_all.py --models "rtmw-*-m,rtmo-*-m"

# The full person matrix: rtmdet-person and yolox-person at batch 1, 2 and 3
uv run python export_all.py --detectors --batch 1,2,3 --fp32 --fp16

# The verification batches 1, 2, 3 and 6 of the two families with a spec 2.0.0 sidecar writer
uv run python export_all.py --models "yolox-person-*,rtmw-wholebody133-*" --batch 1,2,3,6

# The local hand-over folders of the same two families. It exports nothing.
uv run python export_all.py --models "yolox-person-*,rtmw-wholebody133-*" --handover

# Add benchmark reports. Only rtmdet-person has performance passes.
uv run --group benchmark python export_all.py --models "rtmdet-person-*" --benchmark-providers all
```

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--detectors`, `--pose` | both | Select the roles. `--detectors` is `rtmdet-person` and `yolox-person`. `--pose` is `rtmw-wholebody133`, `rtmo-coco17-body7`, `rtmpose-halpe26` and `dwpose-wholebody133-ubody`. |
| `--sizes` | all | Comma-separated size keys. A key selects that size and each size `<key>-<suffix>` in every selected family. |
| `--models` | all | Comma-separated size ids (`<model_id>-<size>`) or patterns with `*` and `?`. The match is case-sensitive. A `*` also matches `-`. Quote the list. It cannot combine with `--sizes`, `--detectors` or `--pose`. |
| `--batch`, `--batches` | `3` | Comma-separated static batch sizes (at least 1) |
| `--fp32`, `--fp16` | `--fp16` | Precisions to create. `--fp16` also creates fp32, its parent. |
| `--coco-root` | see [Dataset](#dataset) | COCO val2017 root |
| `--exports-root` | `exports/` | Published artifacts and reports |
| `--build-root` | `build/` | Raw exports, container work files and image build files. It must be inside the repository. |
| `--cache-root` | `build/cache/` | Execution provider caches |
| `--skip-validation` | off | Export without accuracy. Writes no model report for new artifacts. |
| `--limit N` | none | Debug option: a stride sample of N images. No source-pass reuse, no model report. |
| `--force` | off | Make a fresh raw export and a fresh source pass, publish again and supersede the old reports |
| `--rebuild-docker` | off | Always rebuild and publish the image |
| `--no-docker-build` | off | Allow a pull, but stop where a build would start |
| `--benchmark-providers` | none | Comma-separated `cpu`, `openvino_gpu`, `cuda`, `tensorrt_rtx`, or `all` |
| `--benchmark-modes` | `both` | `device`, `host` or `both` |
| `--benchmark-images` | `120` | Size of the stride-sampled subset |
| `--benchmark-warmup-passes` | `1` | Untimed passes |
| `--benchmark-passes` | `5` | Timed passes |
| `--benchmark-min-pass-seconds` | `1.0` | Minimum time of a timed pass |
| `--benchmark-max-pass-seconds` | `30.0` | Maximum time of a timed pass |
| `--benchmark-cpu-threads` | `0` | ORT threads. `0` keeps the ORT default. |
| `--benchmark-ep-plugin NAME=PATH` | none | Plugin library for `openvino_gpu` or `tensorrt_rtx`. You can repeat it. |
| `--benchmark-only` | off | Benchmark published artifacts after a contract check. No export, no accuracy. It needs `--benchmark-providers`. |
| `--render-reports` | off | Render every HTML page again from the JSON reports, then exit. Writes no JSON. |
| `--dry-run` | off | Print the plan. Change nothing. |
| `--handover [ROOT]` | off | Write the local hand-over folder of each selected family with a spec 2.0.0 sidecar writer. Export nothing. `ROOT` replaces `plans/handover/`. See [Hand-over](#hand-over). |
| `--handover-vectors SECTION=PATH` | none | With `--handover`: run the vector cases of `SECTION` from `PATH` (repeatable). See [Hand-over](#hand-over). |

Rules:

- The default precision is fp16. fp16 is made from the published fp32, so `--fp16` also exports fp32.
  `--benchmark-only` is the exception: it benchmarks only the precisions that you request.
- The default batch is 3.
- A size key selects that size and each size `<key>-<suffix>` in every selected family.
  `--pose --sizes m` selects RTMW `m`, RTMO `m`, Halpe26 `m-256` and `m-384`, and DWPose `m`.
  `--sizes l` selects RTMO `l`, YOLOX `l` and each `l-256` and `l-384` size. A full key such as
  `m-256` selects only that size. `m` does not select `medium`, because the next character must be
  `-`. The sizes are: `rtmdet-person` `nano`, `medium`; `yolox-person` `n`, `t`, `s`, `m`, `l`, `x`;
  `rtmw-wholebody133` `m`, `l-256`, `x-256`, `l-384`, `x-384`; `rtmo-coco17-body7` `t`, `s`, `m`,
  `l`; `rtmpose-halpe26` `t`, `s`, `m-256`, `l-256`, `m-384`, `l-384`, `x`;
  `dwpose-wholebody133-ubody` `t`, `s`, `m`, `l-256`, `l-384`. A key that no selected family has
  exits with 2.
- `yolox-person` uses the size codes `n` (nano) and `t` (tiny). The upstream file names keep `nano`
  and `tiny` ([ADR-Y7JK](decisions/entries/Y7JK-yolox-person-argmax-score.md)). Thus `--sizes t`, `s`, `m`, `l` and `x` select sizes in more than one
  family. `--sizes n` selects only `yolox-person-n`. `--sizes nano` selects only `rtmdet-person-nano`.
  `--sizes tiny` matches no size and exits with 2 (D17).
- `--models` selects models by size id. A size id is `<model_id>-<size>`, for example
  `rtmpose-halpe26-m-256`: the artifact stem without `_b<batch>_<precision>`. An item can also be a
  pattern with `*` and `?`. The match is case-sensitive, also on Windows. A `*` also matches `-`, so
  one pattern can match more than one part of an id: `"*-m,*-m-*"` selects each `m` size of each
  family. Quote the list, because Git Bash expands an unquoted `*` against the files. Each size id
  names its family, so `--models` needs no role flag. It finds its models in all families. An id or a
  pattern with no match exits with 2 and lists the known ids.
- An invalid argument exits with code 2 before any work. These combinations are invalid:
  `--benchmark-only` without `--benchmark-providers`, `--benchmark-only` with `--render-reports`,
  `--render-reports` with `--benchmark-providers`, `--models` with `--sizes`, `--detectors` or `--pose`,
  and `--rebuild-docker`
  with `--no-docker-build`, `--dry-run` or `--render-reports`. `--handover` cannot combine with
  `--dry-run`, `--render-reports`, `--benchmark-only`, `--rebuild-docker` or `--benchmark-providers`.
- `--handover` uses the family of each selected model and covers all sizes of that family. `--batch`
  and the precision flags have no effect on it. It exits with 2 when no selected family has a spec
  2.0.0 sidecar writer.
- Exit code 1 means a failed accuracy comparison, a lineage error, a claimed run ID or another stop
  condition.

### Re-export

`--force` makes a fresh raw export and a fresh source pass, publishes the fp32 file again and converts
fp16 again. It moves the old model reports to `superseded/<created_run_id>/`. It never overwrites a
report. `--force` on fp32 also makes again the fp16 child that is on disk.

Without `--force`, a run converts a published fp16 again when it has an old fp16 conversion version.
The fp32 file stays. Version 2 removes `value_info`, so each fp16 file of version 1 is converted again
on its next fp16 run ([ADR-36VX](decisions/entries/36VX-fp16-no-value-info.md)).

## Output layout

```text
exports/
├── detectors/object_detectors/rtmdet-person/
│   ├── rtmdet-person.yaml                          sidecar (none for now, decision 0050)
│   ├── rtmdet-person.overview.html                 family overview
│   ├── rtmdet-person-nano_b3_fp32.onnx
│   ├── rtmdet-person-nano_b3_fp32.model.json/.html
│   ├── rtmdet-person-nano_source.model.json/.html  source checkpoint report
│   ├── benchmarks/<subject>/
│   │   ├── <subject>.accuracy.cuda.<run_id>.json/.html
│   │   ├── <subject>.accuracy.cuda.<run_id>.predictions.json
│   │   └── <subject>.performance.<slug>.<run_id>.json/.html
│   └── superseded/<created_run_id>/                (only after --force)
├── detectors/object_detectors/yolox-person/        ONNX files b1, b2, b3, b6 only (no sidecar for now, decision 0050)
├── detectors/keypoint_detectors/rtmw/wholebody133/ ONNX files b1, b2, b3, b6 only (no sidecar for now, decision 0050)
├── detectors/keypoint_detectors/rtmo/coco17/       ONNX files only (no sidecar for now, decision 0050)
├── detectors/keypoint_detectors/rtmpose/halpe26/   ONNX files only (no sidecar for now, decision 0050)
├── detectors/keypoint_detectors/dwpose/wholebody133/ ONNX files only (no sidecar for now, decision 0050)
└── runs/<run_id>.html                              run summary

build/                                              disposable
├── raw/<stem>.onnx and <stem>.creation.json        raw exports and their creation records
├── raw/work/<stem>/                                container work files of an export
├── source/<model_id>_b<batch>/                     container work files of a source pass
├── docker/                                         image build files (layers.json)
└── cache/                                          execution provider caches

plans/handover/                                     local, git ignores it (only --handover writes it)
└── model-<model_id>@openmmlab-exporter/            one hand-over folder for each family
```

- Artifacts are named `<model_id>_b<batch>_<precision>.onnx`, for example
  `rtmdet-person-medium_b3_fp16.onnx`.
- The family folders of `yolox-person` and `rtmw-wholebody133` hold each size and precision at the
  verification batches 1, 2, 3 and 6. A sidecar lists only b3. See
  [Verification batches](#verification-batches).
- The `<slug>` in a report name is the provider slug: `cpu`, `cuda`, `openvino-gpu` or `tensorrt-rtx`
  (a hyphen, where the CLI key has an underscore).
- The source checkpoint subject is `<model_id>_source`. Its accuracy reports use the slug `torch-cuda`
  and a `.b<batch>` part, for example `rtmdet-person-nano_source.accuracy.torch-cuda.b3.<run_id>.json`.
- `skellybench` writes and renders all reports. The JSON reports are write-once. HTML pages are
  rendered from the JSON. The run summary and the family overview are HTML only.
- Every path in a JSON report is relative to the family directory.
- Export-only families (the pose families and `yolox-person`) get no benchmark reports, no model
  reports and no overview.
- `rm -rf build/` is always safe. It costs one new export for each model.

The report data format is in the skellybench report contract. The pipeline rules are in
[`pipeline/REPORT_CONTRACT.md`](pipeline/REPORT_CONTRACT.md) and
[`pipeline/ARTIFACT_CONTRACT.md`](pipeline/ARTIFACT_CONTRACT.md).

### Stage timings and datasets (skellybench 0.4.0, decision 0034)

Each performance record gives images/s, the end-to-end ms per image, and the ms per image of three
stages. The protocol records the text of each stage (`protocol.stage_definitions`).

| Mode | preprocess | inference | postprocess |
|---|---|---|---|
| `device` | Normalize, stack, IO binding set-up, input copy to the device | `run_with_iobinding` only | Output copy to the host, then the sidecar decode |
| `host` | Normalize, stack | `session.run` only (with its internal copies) | The sidecar decode |

- The boundaries follow the Ultralytics validator, so the figures stay comparable with YOLO26 ([ADR-W9RE](decisions/entries/W9RE-fps-and-stage-timings.md)).
- `timing.stage_providers` names the provider of each stage. A TensorRT RTX pass decodes on CUDA. An
  OpenVINO pass decodes on CPU.
- The letterbox is not in the time. `timing.excluded_ms_per_image.letterbox` gives its time.
- The pages show the rest of the time as "other". It must stay below about 10% of the ms per image.
- The source pass (`tools/test.py`) gives one wall time. Its stages are `null`.
- An accuracy report names the dataset, the split, the annotation file and the categories, for example
  `coco-val2017`, `val2017`, `instances_val2017.json`, `[1] person`. A model report has the same
  `dataset` block, taken from its own accuracy pass.
- A performance report reads no annotations. Its dataset block gives the images only. The annotation
  file, the categories and the annotation hash are `null`.

### Run IDs

One invocation has one run ID: `<UTC YYYYMMDDTHHMMSSZ>-<hostname>`. The run claims it at the start by
creating `exports/runs/<run_id>.html`. A claimed ID stops the run. A failed run writes a
"run failed" summary. `--dry-run` and `--render-reports` claim no ID.

## Export

The raw export is made in the container with mmdeploy from the upstream OpenMMLab configs, unchanged
(decision 0007). The host then does these steps:

1. For `rtmdet-person` and `yolox-person`: cut the NMS tail of the mmdeploy graph
   ([ADR-T05Z](decisions/entries/T05Z-person-detectors-and-nms-cut.md) and [ADR-Y7JK](decisions/entries/Y7JK-yolox-person-argmax-score.md)). The graph outputs `boxes` and `scores`. The YOLOX head has 80 classes. The cut keeps
   only the class-0 (person) score of each anchor. Then a host step sets the score to 0 when class 0
   is not the argmax of the 80 class scores, as the upstream `YOLOXHead` does
   (`onnx_convert.argmax_score`, [ADR-Y7JK](decisions/entries/Y7JK-yolox-person-argmax-score.md)). RTMO keeps its in-graph NMS
   ([ADR-5MH4](decisions/entries/5MH4-pose-family-contracts.md), item 5, and decision 0060). For RTMO, put the masked score of each row in `dets`
   (`onnx_convert.masked_score`, decision 0060). Without this step, the rows are wrong at batch > 1.
   RTMW, RTMPose Halpe26 and DWPose have no NMS.
2. Fix the batch dimension (`specialize_batch`).
3. Write the result to `build/raw/<stem>.onnx` with a creation record.
4. Publish fp32 as a byte-identical copy of the raw file.
5. Convert fp16 from the published fp32 file, with float32 inputs and outputs.

Each family checks every new and reused artifact against its artifact contract. See the module
docstrings of `rtmdet_person/contract.py`, `yolox_person/contract.py`, `rtmw/contract.py`,
`rtmo/contract.py`, `rtmpose/contract.py` and `dwpose/contract.py`, and
[`onnx_convert/FP16_CONTRACT.md`](onnx_convert/FP16_CONTRACT.md).

### Reuse (D10, D11)

- A run reuses a **raw export** when its export key is equal: the checkpoint, the configs, the
  Dockerfile, the export worker, the graph version, the host `onnx` version, the size and the batch.
- A run reuses a **source pass** when its source key is equal: the checkpoint, the Dockerfile, the
  worker files, the model config, the dataset, the batch, the evaluation settings and the physical GPU.
  The gate for the published AP also checks a reused source pass.
- A changed key or `--force` makes the work again. `--limit` never reuses a source pass.
- There is no `eval_cache/`. The lookup reads the stored schema-3 reports.
- Any edit to `Dockerfile.exporter` changes both keys.

## Accuracy

Only `rtmdet-person` has accuracy passes. The rules are in
[`rtmdet_person/ACCURACY_CONTRACT.md`](rtmdet_person/ACCURACY_CONTRACT.md) and
[`rtmdet_person/DECODE_RULES.md`](rtmdet_person/DECODE_RULES.md).

For each size and batch, the passes run in this order over the same images:

1. The source checkpoint, in the container with mmdet `tools/test.py` on `cuda:0`, scored with
   pycocotools (D4). The source pass uses the mmdet decode.
2. The fp32 artifact, host-side in ONNX Runtime with `CUDAExecutionProvider`.
3. The fp16 artifact, the same way.

The ONNX passes use the decode that the sidecar declares. skellybench scores the stored predictions
with faster-coco-eval. The metric is the AP of the person category. A fixed batch drops the incomplete
last batch (4,998 of 5,000 images at batch 3).

If the host has no CUDA device, accuracy reports have the status `unavailable`, and the run writes no
model report.

### Accuracy comparison

Each artifact is compared with its parent. The lineage is checkpoint, then fp32, then fp16 (D5).

| Pair | Fails when |
|---|---|
| fp32 against the source checkpoint | `abs(ΔAP) > 0.005` |
| fp16 against its fp32 parent | `abs(ΔAP) > 0.01` |

There is no warn band. A failed comparison leaves the artifact and every artifact made from it out of
the sidecar. The run exits with code 1 after it writes all reports.

The source pass must also reproduce the published model-zoo AP within 0.01 ([ADR-04Q8](decisions/entries/04Q8-accuracy-gates-and-reuse.md)). A source
AP that is farther away stops the run.

### Notes (D23)

A model report holds two notes. `accuracy_notes` tells why the AP can differ from the parent, for
example the two decoders and the two scorers. `performance_notes` tells what the time includes. The
notes use ASD-STE100 and give measured values from the decision log.

### Model reports

A model report covers one artifact or one source checkpoint. It records how the model was made: the
source URL and SHA-256, the parent, and every creation step. It holds copies of the accuracy reports
of the model and its parent. A run writes a model report only for an artifact that it published, and
only with measured accuracy. It writes none for `--limit` or `--skip-validation`.

## Performance

`--benchmark-providers` adds performance reports for `rtmdet-person`. A provider that is not
available, or that fails, writes a report with the status `unavailable` or `error`.

- The timing scope is `end_to_end`: preprocessing, inference and the sidecar NMS decode at the
  run-time threshold ([ADR-W9RE](decisions/entries/W9RE-fps-and-stage-timings.md)). The letterbox is not in the time. The protocol records this as
  `excluded_stages: ["letterbox"]`.
- The default protocol uses 120 stride-sampled images, one warmup pass and five timed passes.
- Throughput depends on the batch size. Compare runs at the same batch size only.
- `device` mode uses `io_binding`. `host` mode uses `session.run`.

| Key | Provider | Package |
|---|---|---|
| `cpu` | `CPUExecutionProvider` | built in |
| `cuda` | `CUDAExecutionProvider` | `onnxruntime-gpu` |
| `openvino_gpu` | `OpenVINOExecutionProvider` (plugin EP) | `--group benchmark` |
| `tensorrt_rtx` | `nv_tensorrt_rtx` (plugin EP, TensorRT for RTX) | `--group benchmark` (`onnxruntime-ep-nv-tensorrt-rtx-cu13` 0.4.0) |

The OpenVINO plugin (`onnxruntime-ep-openvino`) is pinned to 1.6.1 in `pyproject.toml`. A requested provider that does not load
fails the pass. The program does not time a CPU fallback.

## Skellytracker sidecars

The sidecars follow the skellytracker sidecar spec 2.0.0. The spec is `specs/model-sidecar/` of the
skellytracker checkout beside this repository (`../freemocap/skellytracker`). It is normative.
The pipeline writes `schema_version: "2.0.0"` in quotes
([ADR-9JQK](decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)).
[Artifact contract, Sidecar](pipeline/ARTIFACT_CONTRACT.md#sidecar) has the full rules.

### When a family gets a sidecar

A run writes the sidecar of a family after the model reports only when all three conditions are true:

1. The adapter sets `capabilities["sidecar"]` to True. Every family sets it to False for now, because
   no sidecar intake has the verdict `describes` (decision
   [0050](decisions/entries/0050-no-sidecar-while-spec-pending.md)).
2. The adapter sets `capabilities["sidecar_writer"]` to True: its writer follows spec 2.0.0. Only
   `yolox-person` and `rtmw-wholebody133` do this.
3. The batch-conversion check of the hand-over folder gave the verdict `converts`. See
   [Hand-over](#hand-over).

Else the run writes no sidecar, and the run summary tells why. The run does not remove a sidecar of an
earlier run.

`rtmdet-person`, `rtmo-coco17-body7`, `rtmpose-halpe26` and `dwpose-wholebody133-ubody` have draft
writers. A draft writer has the pre-2.0.0 form (`schema_version: vNEXT`), and the pipeline never calls
it. These four families get no further sidecar work until `yolox-person` and `rtmw-wholebody133`
complete the export and `describes` process
([ADR-9JQK](decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)).

### Sidecar content

The run scans the family directory. It checks each artifact against the artifact contract. The sidecar
lists only the valid artifacts of batch 3. It leaves out an artifact whose accuracy comparison failed,
and every artifact made from it. Do not edit a sidecar by hand.

The `model_id` of a pose family is `{family}-{keypoints}` or `{family}-{keypoints}-{training}`
(decision [0039](decisions/entries/0039-keypoint-model-id-format.md)). `{keypoints}` is the keypoint
output with its point count, for example `coco17` or `wholebody133`. `{training}` is the training
dataset. It is present only when the family has more than one model with the same keypoint output. In
that case, the model trained only on the reference dataset gets the bare id, and every other model gets
`{training}`. The sidecar folder is `{family}/{keypoints}/`. RTMW has one model with the `wholebody133`
output, so it is `rtmw-wholebody133` in `rtmw/wholebody133/`. RTMO body7 is `rtmo-coco17-body7` in
`rtmo/coco17/`, because the COCO-only RTMO model gets the bare id `rtmo-coco17`. skellytracker accepted
this format (skellytracker ADR-52NQ), but its spec text has not landed yet. The sidecar and the intake
use these ids and folders as their values
([ADR-8QD0](decisions/entries/8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)).

A family shares one input contract. The channel order is a property of the family
([ADR-5MH4](decisions/entries/5MH4-pose-family-contracts.md)): `rtmdet-person` BGR, `yolox-person` BGR, `rtmw-wholebody133` RGB,
`rtmo-coco17-body7` BGR, `rtmpose-halpe26` RGB, `dwpose-wholebody133-ubody` RGB.

- The pipeline writes `schema_version`, `source` (`name` and `version` of this package) and
  `batching: {batch: 3, batch_conversion: {profile_id: static-batch-v1}}` directly after `input`.
  The adapter writes the other keys.
- `input` has a map of the dtype for each precision and a named `normalization`. The shape and
  `resize.target_size` of each size are under `sizes.<size>.input`.
- `sizes.<size>.onnx.precision_artifacts.<precision>` has the `filename` and the `sha256` of each b3
  artifact. `sizes.<size>.onnx.output_shapes` has the graph output shapes, with -1 for a symbolic dim.
- **`yolox-person.yaml`** (`role: [object_detector]`) declares the NMS-free outputs `boxes`
  (`[-1, -1, 4]`, xyxy in model-input pixels) and `scores` (`[-1, -1]`). The `object` block declares
  `classes: [person]` and a `decode` with `selection: nms`, the upstream `test_cfg` (score 0.01,
  IoU 0.65, per class), `clamp_boxes: false` and `min_score: 0.7`. The input declares the mmdet
  letterbox (`top_left`, `half_up`, pad 114, `linear`), `normalization: none` and BGR.
- **`rtmw-wholebody133.yaml`** (`role: [keypoint_detector]`) declares `simcc_x` and `simcc_y`. The input
  declares `affine_crop` (expand ratio 1.25, aspect ratio kept, pad 0, `linear`),
  `normalization: imagenet` and RGB. Under `keypoint` it declares `top_down`,
  `geometry: 2d`, the SimCC decode, 133 `point_names`, a `wholebody` skeleton and an `overlay` with
  four parts (body, face and the two hands).
- The two writers use the names of the skellytracker sidecar vocabulary (skellytracker ADR-88WQ,
  ADR-GKD1 and ADR-G3FA; [ADR-V0K7](decisions/entries/V0K7-sidecar-vocabulary-in-writers-and-host.md)).
- The draft writers: `rtmdet-person.yaml` declares `boxes` and `scores` with `selection: nms` (see
  [ADR-CT0V](decisions/entries/CT0V-detector-output-and-decode.md)). `rtmo-coco17-body7.yaml`
  declares `dets` and `keypoints` with the NMS in the graph (`selection: none`) and `fit` (see
  [ADR-5MH4](decisions/entries/5MH4-pose-family-contracts.md) and
  [0060](decisions/entries/0060-rtmo-masked-score.md)).

### Verification batches

The batch-conversion check of the spec needs each size and precision at the batches 1, 2, 3 and 6. Thus
`yolox-person` and `rtmw-wholebody133` export these four batches into their family folders:

```powershell
uv run python export_all.py --models "yolox-person-*,rtmw-wholebody133-*" --batch 1,2,3,6
```

The sidecar lists only b3. The b1, b2 and b6 files stay in the family folder, because they are
benchmarked later. They are removed before the bundle is published
([ADR-Z6J3](decisions/entries/Z6J3-verification-batches-1-2-3-6.md)). The default batch stays 3.

### Hand-over

`--handover` writes the local draft of a skellytracker `model` bundle for each selected family with a
spec 2.0.0 writer. It exports nothing. It writes
`plans/handover/model-<model_id>@openmmlab-exporter/`:

- `fields.json`: the manifest fields. `external` lists each valid b1, b2, b3 and b6 file, with a path from the
  skellytracker root. Only b3 has `published: true`. `verdict` is `pending` and `batch_conversion` is
  `to run` until the intake sets them.
- `payload/batch/inputs/<size>.npy`: input B, 6 different COCO val2017 images with a person, made by
  the host preprocessing of the family.
- `payload/batch/`: the output of the batch-conversion check. The tool runs
  `tools/intake_bundle.py batch` of the skellytracker checkout as a subprocess. The tool first removes
  the batch files of an earlier run. It reads the verdict only when the check of this run exits with
  code 0.
- `payload/vector-runs.yaml`: the result of each spec section with numeric vector cases, run through
  the host functions of `onnx_runtime`. A section has one run for each host function of its cases.
  A case of a mode that the family does not use, for example `pad_position: center` for a
  `top_left` letterbox, does not run. Its value is `not used`, and `summary.txt` gives the reason
  ([ADR-RVA4](decisions/entries/RVA4-exporter-guide-block-and-not-used-cases.md)).
  `--handover-vectors SECTION=PATH` runs the cases of `SECTION` from `PATH` in place of the vector
  file of the spec checkout, for example the vector file of a proposal bundle that is not landed yet
  ([ADR-557Y](decisions/entries/557Y-rtmw-score-map-writer.md)). `summary.txt` names the file.
- `sidecar/<family folder>/<model_id>.yaml`: the draft sidecar, only for the verdict `converts`.
- `summary.txt`: the lines that the tool prints.

The tool never runs `pack`. Pack is a manual step. Each pack into
`../freemocap/skellytracker/intakes/` needs the approval of the user. The allowed bundles are the
`model` bundles of `yolox-person` and `rtmw-wholebody133` and the proposal bundles of this exporter
([ADR-Z6J3](decisions/entries/Z6J3-verification-batches-1-2-3-6.md)).

## Migration status

The repository moved to the skellybench schema-3 architecture ([ADR-8RJP](decisions/entries/8RJP-architecture-and-legacy-cutover.md), decisions D1 to D32 in [migration-decisions.md](decisions/migration-decisions.md)).
The legacy code is removed. The cutover (plan P8) is done
([ADR-8RJP](decisions/entries/8RJP-architecture-and-legacy-cutover.md), [ADR-04Q8](decisions/entries/04Q8-accuracy-gates-and-reuse.md); the re-export figures are in
[0035](decisions/entries/0035-published-artifact-reuse-and-p8-reexport.md)):

- The legacy `exporter/` modules are removed, and the documentation is new.
- The full re-export with `--force` of 2026-10-21 made all 66 artifacts again: `rtmdet-person` nano
  and medium, RTMW and RTMO, at batch 1, 2 and 3, in fp32 and fp16.
- The pre-schema-3 reports and overviews are removed from `exports/`, and `eval_cache/` is removed.
  A backup of the old `exports/` is outside the repository.
- The three evidence scripts that needed the removed modules are retired
  ([ADR-8RJP](decisions/entries/8RJP-architecture-and-legacy-cutover.md)). Commit `38ed76f` holds the last
  legacy state.

## Decision log and contracts

- [`decisions/README.md`](decisions/README.md) records each decision with its evidence.
  Read it before you change export, accuracy, sidecar or Docker code.
- [`AGENTS.md`](AGENTS.md) is the entry point for coding agents.
- Contracts: [`pipeline/ARTIFACT_CONTRACT.md`](pipeline/ARTIFACT_CONTRACT.md),
  [`pipeline/REPORT_CONTRACT.md`](pipeline/REPORT_CONTRACT.md),
  [`onnx_convert/FP16_CONTRACT.md`](onnx_convert/FP16_CONTRACT.md),
  [`rtmdet_person/ACCURACY_CONTRACT.md`](rtmdet_person/ACCURACY_CONTRACT.md),
  [`rtmdet_person/DECODE_RULES.md`](rtmdet_person/DECODE_RULES.md).
- Family notes: [`yolox_person/README.md`](yolox_person/README.md), [`rtmw/README.md`](rtmw/README.md),
  [`rtmo/README.md`](rtmo/README.md), [`rtmpose/README.md`](rtmpose/README.md),
  [`dwpose/README.md`](dwpose/README.md).
- [`notes/rtm-export-overview.md`](notes/rtm-export-overview.md) describes the code before schema 3.

## Source checkpoints

The person detectors are the person-only RTMDet nano and medium, and the six mmpose HumanArt YOLOX
sizes `n` to `x` ([ADR-Y7JK](decisions/entries/Y7JK-yolox-person-argmax-score.md)). The COCO 80-class RTMDet
models are not exported ([ADR-T05Z](decisions/entries/T05Z-person-detectors-and-nms-cut.md)). The YOLOX head has 80
classes, but only class 0 (person) is trained. The export keeps only the class-0 score, and only
where class 0 is the top class. Checkpoints
come from the OpenMMLab
model zoo at the URLs in `mmdeploy-convert/download_files.py`. The configs and their sources are in
`mmdeploy-convert/CONFIG_SOURCES.md`.
