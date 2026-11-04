# 0026 — CLI changes

**Status:** accepted, 2026-10-21 (plan D7, D15 to D17, D27, D31; D28 to D30 for the image); superseded by [M4HF](M4HF-cli-and-model-selection.md), 2026-11-04 (main).
Code: `export_all.py`, `pipeline/orchestrator.py`, `pipeline/coco_dataset.py`,
`exporter/docker_runner.py`. The CLI text is in `uv run python export_all.py --help` and in
[`Readme.md`](../../Readme.md).

## Decision

### Defaults (D15)

- The default batch is **3** (`DEFAULT_BATCH_SIZE`). `--batch` takes a comma list.
- The default precision is **fp16**. It also exports fp32, its parent
  ([0024](0024-comparison-gate.md)). `--benchmark-only` is the exception: it benchmarks only the
  precisions that the user requests.
- There are no default benchmark providers. `--benchmark-providers` selects them.

### Dataset lookup (D16)

`--coco-root`, then the environment variable `OPENMMLAB_EXPORTER_DATA_ROOT`, then
`../_datasets/coco_data/coco_val2017` beside the checkout (`pipeline/coco_dataset.py`).

### Family and size selection (D17)

- `--detectors` selects `rtmdet-person`. `--pose` selects RTMW and RTMO. Without either flag, all
  families are selected.
- A size key selects that size in every selected family. `--pose --sizes m` gives RTMW-M and RTMO-M,
  as the legacy CLI did for `medium` ([0015](0015-representative-reexport-2026-10-20.md)). Size keys
  need not be unique across families.
- A size key that no selected family has exits with code 2.

### Docker flags (D7)

- Only `--rebuild-docker` and `--no-docker-build` control Docker. `--no-build` is renamed to
  `--no-docker-build`. `--rebuild-image`, `--use-image-weights` and the Docker meaning of `--force` are
  removed.
- `--rebuild-docker` always rebuilds and publishes the image. `--no-docker-build` allows a pull, but
  stops where the image workflow would build.
- `--rebuild-docker` with `--no-docker-build`, `--dry-run` or `--render-reports` exits with code 2
  before any work.
- Publishing needs the approval of the user (`AGENTS.md`).

### When the image workflow runs (D31)

- It runs at most once for a run, and only when the container is needed: an export, or a source pass
  that the run cannot reuse. `--rebuild-docker` is the one explicit exception.
- `--dry-run` reports what the workflow would do and changes nothing. `--render-reports` and
  `--benchmark-only` never run it.
- A build or publish happens after the argument checks and after the run claim, so a failure writes a
  "run failed" summary.

### `--force` (D27)

`--force` makes a fresh raw export and a fresh source pass, publishes again and supersedes the old
reports. It ignores both reuse caches ([0028](0028-raw-export-and-source-pass-reuse.md)). It has no
Docker meaning any more.

### Other checks of the parser

`--benchmark-only` needs `--benchmark-providers` and excludes `--render-reports`.
`--render-reports` does not accept `--benchmark-providers`. Invalid arguments exit with code 2. Exit
code 1 means a failed comparison, a lineage error, a claimed run ID or another stop condition
(`export_all.py`).

## Reason

- The flags `--rebuild-image` and `--use-image-weights` belonged to the reconciliation table of
  [0006](0006-docker-image-dockerfile-stamp.md). The published image workflow
  ([0030](0030-published-image-workflow.md)) replaces that table, so the flags go away. `--force`
  now means only "make fresh results".
- A command that only reads (`--dry-run`, `--render-reports`, `--benchmark-only`) must not change a
  published image, so these commands never run the workflow.
- The defaults follow the prompt (section 15) and the choice of the user: batch 3 and fp16.

## Not repeated

- Do not read weights from `mmdeploy-convert/pth/` for an export. The image is the only source of
  weights at run time (D24, [0030](0030-published-image-workflow.md)).
- Do not publish without the approval of the user.
