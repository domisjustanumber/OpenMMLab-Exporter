# 3Y2Y — Verification batches and the hand-over tool

**Status:** accepted, 2026-11-04 (user); superseded by [Z6J3](Z6J3-verification-batches-1-2-3-6.md), 2026-11-06 (main).

## Decision

1. **Verification batches.** Each size and precision of `yolox-person` and `rtmw-wholebody133` is
   exported at the batches 1, 2, 3 and 4 into its family folder in `exports/`
   (`--batch 1,2,3,4`). The default batch stays 3. The sidecar lists only b3
   ([ADR-9JQK](9JQK-sidecar-spec-2-0-0-writers.md)). The b1, b2 and b4 files stay in the family
   folder, because they are benchmarked later (user). They are removed before the bundle is
   published (user).
2. **The hand-over tool.** `export_all.py --handover [ROOT]` calls `pipeline.handover.run_handover`.
   It exports nothing. It runs only for a selected family with `capabilities["sidecar_writer"]` True,
   and it covers all sizes of that family. It writes
   `plans/handover/model-<model_id>@openmmlab-exporter/` (`pipeline.sidecar.handover_dir`). ROOT
   replaces `plans/handover/`. The outputs are:
   - `fields.json`, outside `payload/`: each manifest key except `files`, `version`, `created` and
     `spec_version`. `external` lists each valid b1 to b4 file, with a path from the skellytracker
     root and no `sha256`. Only b3 has `published: true`. `source_commit` is the repo HEAD and
     `spec_commit` is the checkout HEAD. `verdict` is `pending` and `batch_conversion` is `to run`
     until the intake sets them.
   - `payload/batch/inputs/<size>.npy`: input B. It holds the 4 COCO val2017 images with the lowest
     ids that have a person box (not crowd, positive size). Each image uses its largest person box.
     The host preprocessing that the adapter declares makes the tensor: the letterbox for yolox,
     `affine_person_crop` and `imagenet` for rtmw. The shape is `[4] + input.shape[1:]`.
   - The batch check, as a subprocess from the repo root:
     `uv run --project ../freemocap/skellytracker --no-sync python -B ../freemocap/skellytracker/tools/intake_bundle.py batch --fields <fields.json> --out <folder>/payload/batch`.
     Its output gives the verdict that ADR-9JQK reads. The tool first removes the batch files of an
     earlier run, and reads a verdict only from a check of this run that exits with code 0.
   - `payload/vector-runs.yaml`: each numeric vector case of each section in
     `adapter.sidecar_sections()`, run through the host functions and compared as
     `tools/vector_form.py` of skellytracker compares. A section has one run for each host
     function that ran its cases. Each run gets `pass`, `fail` or `no vectors`.
   - `sidecar/<family folder relative to exports/>/<model_id>.yaml`: the draft sidecar of
     `render_family_sidecar`, only for the verdict `converts`. Else `summary.txt` gives the reason.
   - `summary.txt`, with the same lines as stdout.

   The tool never runs `pack`. Pack is a manual stop point.
3. **Pack permission.** The user permits (2026-11-04) packing hand-over bundles in
   `../freemocap/skellytracker/intakes/` for `yolox-person` and `rtmw-wholebody133` only. That is the
   only write into the skellytracker checkout.
4. **Proposal.** A proposal bundle will ask skellytracker to change the verification batches from 1,
   2, 3 and 4 to 1, 2, 3 and 6 (user: end-user batch sizes that also serve as benchmark values).

## Reason

- The batch-conversion check of the spec needs each size and precision at the batches 1, 2, 3 and 4
  (`model-addition-workflow/batch-conversion-check.md`, row V0). Batch 4 is never published
  (`common/batch-conversion.md`).
- The verification files in the family folder are the `external` files of the bundle, and the later
  benchmark uses the same files.
- One tool makes the bundle input the same way each time. `plans/` is local, and git ignores it.
- The permission is narrow, because the skellytracker checkout belongs to another repository.

## Consequences

- `exports/` holds b1, b2 and b4 files that no sidecar lists. No tool removes them yet. The project
  rule stays: do not delete files in `exports/` by hand.
- `pack` refuses `fields.json` while `batch_conversion` is `to run` with no reason. The intake sets
  the value.
- The vector runs give `fail` for `pre.normalize`, `post.det.selection.nms` and `post.unprojection`.
  The host has no runner for some of their cases, also for cases that the family does not use. The
  intake must explain each `fail`.

## Evidence

- Code: `pipeline/handover.py`, `export_all.py` (`--handover`), `onnx_runtime/preprocess.py`
  (`affine_person_crop`, `unproject_affine`). Tests: `tests/test_handover.py`,
  `tests/test_export_all_cli.py`, `tests/test_onnx_runtime.py`.
- A read-only run against `exports/` of the main checkout and the real vector files, with a fake
  batch subprocess and the output in a scratch folder (2026-11-04):
  - `external`: 48 yolox files and 40 rtmw files. Each path resolves from the skellytracker root.
  - Input B: yolox `(4, 3, 416 or 640, ...)`, rtmw `(4, 3, 256, 192)` and `(4, 3, 384, 288)`, float32,
    4 different items.
  - Vector cases that pass: `pre.resize.letterbox` 52 of 52, `pre.resize.affine_person_crop` 15 of 15,
    `pre.normalize` 5 of 12, `post.det.selection.nms` 13 of 24, `post.unprojection` 21 of 30.

## Alternatives rejected

1. Put the verification batches in `build/`. The bundle and the later benchmark need them beside the
   published files.
2. Let the tool run `pack`. Pack is a manual stop point of the hand-over process.
3. Pack bundles for all six families. The other four have draft writers (ADR-9JQK).

## Not repeated

- Do not commit `plans/handover/`. It is local.
- Do not import skellytracker in the tool. Run its `batch` sub-command as a subprocess.
