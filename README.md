# OpenMMLab-Exporter

This repository exports two [OpenMMLab](https://github.com/open-mmlab) model families to ONNX for
[skellytracker](https://github.com/domisjustanumber/skellytracker), the tracking backend of FreeMoCap:

- **`yolox-person`**: a YOLOX person detector from mmdetection;
- **`rtmw-wholebody133`**: the RTMW whole-body model from mmpose. It finds 133 keypoints of one person.

It also writes a **sidecar** for each family. A sidecar is a YAML file that describes the input, the
output and the licence of a model. skellytracker reads it to run the model.

The ONNX files are not in git. Get them from
[domscott/freemocap](https://huggingface.co/domscott/freemocap) on Hugging Face. skellytracker can
download them.

## Models

| Model | Size | Input (width x height) |
|---|---|---|
| `yolox-person` | `m` | 640 x 640 |
| `rtmw-wholebody133` | `m` | 192 x 256 |
| `rtmw-wholebody133` | `l-256` | 192 x 256 |
| `rtmw-wholebody133` | `l-384` | 288 x 384 |

Each size has an fp32 file and an fp16 file. The published files have batch size 3. skellytracker converts
them to the batch size that it needs.

## Export the models

You need [uv](https://docs.astral.sh/uv/) and Docker. The export runs in a container with the old OpenMMLab
packages. The other steps run on your system.

1. Build the image. [`docker/Dockerfile`](docker/Dockerfile) gives the command and the tag.
2. Download the checkpoints into `weights/`. The entries
   [ADR-00EC](decisions/entries/00EC-scope-of-the-more-models-pass.md),
   [ADR-T1VK](decisions/entries/T1VK-source-of-yolox-person.md) and
   [ADR-4Y72](decisions/entries/4Y72-checkpoints-of-the-more-models-sizes.md) give their sources.
3. Export the ONNX files. The scratch folder must not exist:

   ```
   uv run python -m openmmlab_exporter.export.chain exports temp/export-scratch
   ```

4. Write the sidecars for the batch 3 files:

   ```
   uv run python -m openmmlab_exporter.sidecar.writer exports 3
   ```

Do not edit a sidecar by hand. The writer needs a checkout of
[skellyspecs](https://github.com/domisjustanumber/skellyspecs) at `../freemocap-project/repos/skellyspecs`.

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
history of the first version of the exporter. The sidecar format is in
[skellyspecs](https://github.com/domisjustanumber/skellyspecs).
