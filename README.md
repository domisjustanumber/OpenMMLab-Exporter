# OpenMMLab-Exporter

This repository exports four [OpenMMLab](https://github.com/open-mmlab) model families to ONNX for
[skellytracker](https://github.com/domisjustanumber/skellytracker), the tracking backend of FreeMoCap:

- **`yolox-person`**: a YOLOX person detector from mmdetection;
- **`rtmw-wholebody133`**: the RTMW whole-body model from mmpose. It finds 133 keypoints of one person;
- **`rtmpose-coco17-body7`**: the RTMPose body model from mmpose with the 17 COCO keypoints;
- **`rtmpose-halpe26`**: the RTMPose body model from mmpose with 26 keypoints. It adds the head, the neck, the hip
  and the feet.

It also writes a **sidecar** for each family. A sidecar is a YAML file that describes the input, the
output and the licence of a model. skellytracker reads it to run the model.

The ONNX files are not in git. Hugging Face has the files of four sizes, in
[domscott/freemocap](https://huggingface.co/domscott/freemocap): `yolox-person` `m`, and
`rtmw-wholebody133` `m`, `l-256` and `l-384`. skellytracker can download them. The other sizes are not
published yet. To get them, [export the models](#export-the-models).

## Models

| Model | Sizes | Input (width x height) |
|---|---|---|
| `yolox-person` | `nano`, `tiny` | 416 x 416 |
| `yolox-person` | `s`, `m`, `l`, `x` | 640 x 640 |
| `rtmw-wholebody133` | `m`, `l-256`, `x-256` | 192 x 256 |
| `rtmw-wholebody133` | `l-384`, `x-384` | 288 x 384 |
| `rtmpose-coco17-body7`, `rtmpose-halpe26` | `t`, `s`, `m-256`, `l-256` | 192 x 256 |
| `rtmpose-coco17-body7`, `rtmpose-halpe26` | `m-384`, `l-384`, `x` | 288 x 384 |

Each size has an fp32 file and an fp16 file. The published form has batch size 3. skellytracker converts
it to the batch size that it needs.

## Pipelines

A **pipeline** is a YAML file that tells skellytracker how to run models together. The two files in
[`exports/pipelines/`](exports/pipelines) find one person with YOLOX, then the keypoints with RTMPose:

| Pipeline | Detector | Keypoint model |
|---|---|---|
| [`yolox-rtmpose-coco17`](exports/pipelines/yolox-rtmpose-coco17.pipeline.yaml) | `yolox-person` `m` | `rtmpose-coco17-body7` `m-256` |
| [`yolox-rtmpose-halpe26`](exports/pipelines/yolox-rtmpose-halpe26.pipeline.yaml) | `yolox-person` `m` | `rtmpose-halpe26` `m-256` |

## Export the models

You need [uv](https://docs.astral.sh/uv/) and Docker. The export runs in a container with the old OpenMMLab
packages. The other steps run on your system.

1. Build the image. [`docker/Dockerfile`](docker/Dockerfile) gives the command and the tag.
2. Download the checkpoints into `weights/`. The entries
   [ADR-00EC](decisions/entries/00EC-scope-of-the-more-models-pass.md),
   [ADR-T1VK](decisions/entries/T1VK-source-of-yolox-person.md) and
   [ADR-4Y72](decisions/entries/4Y72-checkpoints-of-the-more-models-sizes.md) give their sources.
3. Export the ONNX files. The command makes them two times in the scratch folder, and moves them into `exports/` only
   when the two exports are equal. The scratch folder must not exist:

   ```
   uv run python -m openmmlab_exporter.export.chain exports temp/export-scratch
   ```

4. Write the sidecars for the batch 3 files:

   ```
   uv run python -m openmmlab_exporter.sidecar.writer exports 3
   ```

5. Write the pipelines. Do this again after each change of a sidecar:

   ```
   uv run python -m openmmlab_exporter.pipelines exports
   ```

Do not edit a sidecar or a pipeline by hand. The sidecar writer needs a clone of
[skellyspecs](https://github.com/domisjustanumber/skellyspecs) at `temp/pins/skellyspecs`. Check out the commit
that `[tool.skellyspecs]` of [`pyproject.toml`](pyproject.toml) gives.

## Check a model before the hand-over

skellytracker takes a model with a hand-over payload: the proof that the ONNX files give the results of the
original library. These commands make the parts of the payload that this repository owns. `<coco>` is a folder
with COCO val2017 (`images/val2017` and `annotations`). Commit your changes first, because the payload names
the commit of the code. The docstring of each module gives its limits and all its arguments.

| Command (`uv run python -m openmmlab_exporter.…`) | What it does |
|---|---|
| `sidecar.inputs exports <coco> handover` | Writes the test inputs of the batch check |
| `parity.run <family> exports <coco> <work folder> handover` | Compares each size with the original library in the container |
| `checks.fp16 overflow <family> exports <coco>` | Finds a value that is too large for an fp16 file |
| `checks.fp16 gpu <family> exports <coco> cuda,trt-rtx 601` | Compares fp16 with fp32 on a GPU, and counts the inputs that fp16 loses |
| `checks.fp16 fp32 <family> exports <coco> trt-rtx,cuda,directml 100` | Compares each fp32 file on a GPU with the same file on the CPU |
| `checks.score_map fit <family> exports <images> <labels> cuda` | Fits the score maps of the keypoint models |
| `checks.score_map check <family> exports <images> <labels> cuda` | Compares the published score maps on fp16 and fp32 |
| `checks.graph exports <family> <size>` | Compares the graph of each size with one size |
| `sidecar.fields exports handover <verdict> <batch verdict> <skellytracker>` | Writes the fields files of the payload |

The scripts in [`decisions/scripts/`](decisions/scripts) made the evidence of the decided entries. They do not
change, and no step runs them.

## Convert your own model for FreeMoCap

[`plugin/`](plugin) is a plugin for FreeMoCap. It converts a `.pth` file of RTMPose, RTMW or YOLOX that you
trained with MMPose 1 or MMDetection 3. It is tested on Windows and on Linux, not on a Mac: see the
[open work](decisions/open-work.md).

## Licence

This repository has the licence [AGPL-3.0-or-later](LICENSE), the same as skellytracker. If you distribute a
changed copy, or let people use it over a network, you must give them its source code. The licence does
not cover:

- the agent files and tools from [freemocap/project](https://github.com/freemocap/project), which has no licence
  file. [`kit.toml`](kit.toml) lists them;
- the model weights;
- the images of the COCO dataset in old commits. They keep their own licences.

The weights have the licence Apache-2.0. Some of their training datasets do not permit commercial use, and
some have no clear licence. Read the `license` block of each sidecar in [`exports/`](exports/detectors) before
you use a model commercially.

## Development

```
uv sync
uv run pre-commit install
uv run pytest
```

[`AGENTS.md`](AGENTS.md) gives the rules of this repository and the role of each folder.
[`decisions/`](decisions/README.md) gives the reason for each decision. The branch `main-pre-v2` holds the
history of the first version of the exporter. The formats of a sidecar and of a pipeline are in
[skellyspecs](https://github.com/domisjustanumber/skellyspecs).
