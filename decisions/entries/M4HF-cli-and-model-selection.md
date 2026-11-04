# M4HF — CLI and model selection

**Status:** accepted, 2026-11-04 (user: full consolidation in the kit migration, [ADR-29WB](29WB-kit-migration.md)).

## Decision

This entry supersedes [ADR-0026](0026-cli-changes.md) and [ADR-0057](0057-model-selection.md) in
full. It changes no decision.

1. **Defaults (D15).** The default batch is 3 (`DEFAULT_BATCH_SIZE`). `--batch` takes a comma list.
   The default precision is fp16. fp16 also exports fp32, its parent. `--benchmark-only` benchmarks
   only the precisions that the user requests. There are no default benchmark providers. The
   [Flags](../../Readme.md#flags) table and its rules state these defaults.
2. **Dataset lookup (D16).** The order is `--coco-root`, then `OPENMMLAB_EXPORTER_DATA_ROOT`, then
   `../_datasets/coco_data/coco_val2017` beside the checkout. [Dataset](../../Readme.md#dataset)
   states the order.
3. **Roles (D17).** `--detectors` selects `rtmdet-person` and `yolox-person`. `--pose` selects
   `rtmw-wholebody133`, `rtmo-coco17-body7`, `rtmpose-halpe26` and `dwpose-wholebody133-ubody`.
   Without a role flag, all families are selected. `FAMILY_PACKAGES` in `export_all.py` holds the
   adapter packages of each role (`rtmdet_person`, `yolox_person`; `rtmw`, `rtmo`, `rtmpose`,
   `dwpose`). [ADR-0054](0054-rtmpose-halpe26-export-only.md),
   [ADR-0055](0055-dwpose-wholebody133-ubody-export-only.md) and
   [ADR-0058](0058-yolox-person-export-only.md) add their families to the lists.
4. **`--sizes`.** A size key selects the size with that key and each size `<key>-<suffix>` in every
   selected family. A full key such as `m-256` selects only that size. `m` does not select `medium`,
   because the next character must be `-`. Size keys need not be unique across families. A key that
   no selected family has exits with code 2. The rules of [Flags](../../Readme.md#flags) state this
   and list the sizes of each family.
5. **`--models`.** It takes a comma list of size ids `<model_id>-<size>` or patterns with `*` and
   `?`. The match uses `fnmatch.fnmatchcase`, so it is case-sensitive on every platform. A `*` also
   matches `-`. Each size id names its family, so `--models` searches all families of
   `FAMILY_PACKAGES` and needs no role flag. An id or a pattern with no match exits with code 2 and
   lists the known ids. The rules of [Flags](../../Readme.md#flags) and
   [Commands](../../.claude/skills/run-exports/SKILL.md#commands) state this.
6. **Order.** The selected pairs are in family order, then in size-rank order, with no duplicates.
7. **Size codes (T17 deferred).** `rtmdet-person` keeps the keys `nano` and `medium`. The rename
   `nano` to `n` and `medium` to `m` is deferred. The size-code table and its test are not added.
   `yolox-person` uses the T17 codes `n` and `t` ([ADR-0058](0058-yolox-person-export-only.md)).
8. **Argument checks.** These combinations exit with code 2 before any work: `--models` with
   `--sizes`, `--detectors` or `--pose`; `--benchmark-only` without `--benchmark-providers`;
   `--benchmark-only` with `--render-reports`; `--render-reports` with `--benchmark-providers`;
   `--rebuild-docker` with `--no-docker-build`, `--dry-run` or `--render-reports`. Exit code 1 means
   a failed comparison, a lineage error, a claimed run ID or another stop condition. The rules of
   [Flags](../../Readme.md#flags) and [Exit codes](../../pipeline/REPORT_CONTRACT.md#exit-codes)
   state this. `--models` must not ignore a role flag. The CLI has no separate family filter:
   patterns in `--models` do that work.
9. **Docker flags (D7).** Only `--rebuild-docker` and `--no-docker-build` control Docker.
   `--rebuild-docker` always rebuilds and publishes the image. `--no-docker-build` allows a pull, but
   stops where a build would start. [When the image workflow
   runs](../../Readme.md#when-the-image-workflow-runs) states this. `--no-build` is now
   `--no-docker-build`. The flags `--rebuild-image` and `--use-image-weights` are gone. `--force` has
   no Docker meaning.
10. **When the image workflow runs (D31).** [ADR-F5VE](F5VE-docker-image.md), items 4 and 7,
    give this rule and the publish approval.
11. **`--force` (D27).** `--force` makes a fresh raw export and a fresh source pass, publishes again
    and supersedes the old reports. [Re-export](../../Readme.md#re-export) states this. It skips
    the raw-export reuse and the source-pass reuse ([ADR-04Q8](04Q8-accuracy-gates-and-reuse.md)).

## Reason

[ADR-0026](0026-cli-changes.md) restated D17 with two pose families and the old size rule.
[ADR-0057](0057-model-selection.md), [ADR-0054](0054-rtmpose-halpe26-export-only.md),
[ADR-0055](0055-dwpose-wholebody133-ubody-export-only.md) and
[ADR-0058](0058-yolox-person-export-only.md) changed these rules but did not mark it. Thus it gave
old role lists and an old size rule. [ADR-0054](0054-rtmpose-halpe26-export-only.md),
[ADR-0055](0055-dwpose-wholebody133-ubody-export-only.md) and
[ADR-0058](0058-yolox-person-export-only.md) stay accepted for their own rules. This entry gives
the current CLI rules in one place. The reasons for each rule stay in the superseded entries.

## Not repeated

- Do not read weights from `mmdeploy-convert/pth/` for an export. The image is the only source of
  weights at run time ([Export and accuracy rules](../../AGENTS.md#export-and-accuracy-rules)).
- Quote a `--models` list with `*`. Git Bash expands an unquoted `*` against the files.
- Do not use the pattern `rtmw-*-m-*` for the RTMW `m` size. It matches nothing. Use
  `"rtmw-*-m,rtmo-*-m"`.
