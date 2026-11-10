# RVA4 — The exporter guide block in AGENTS.md; `not used` vector cases

**Status:** accepted, 2026-11-10 (user).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

1. **The block.** [`AGENTS.md`](../../AGENTS.md#sidecars) holds the section "Sidecars": the block of
   the skellytracker exporter guide (`specs/draft/exporter-guide/sidecars/README.md`, heading "The
   block for the exporter `AGENTS.md`"). It is after section 4. It is a copy with no change. Only
   the source line has the skellytracker commit, `42358a3e8e45ed7251b1410fc256abb3d3268b40`. When
   the block changes in the guide, copy it again with the new commit. The block does not change the
   pack rules of [ADR-Z6J3](Z6J3-verification-batches-1-2-3-6.md) item 3.
2. **`not used` cases.** `export_all.py --handover` writes `not used` in `vector-runs.yaml` for each
   numeric case of a mode that the family does not use, as skellytracker `hand-over.md` (Payload)
   says. Such a case does not run. `summary.txt` gives the reason of each one. The code is
   `pipeline/handover.py` (`family_modes`, `unused_modes`, `run_vectors`):
   - The mode values come from the family block of the adapter (`adapter.sidecar` of the batch 3
     artifacts). That block is the content of the draft sidecar. It needs no batch verdict.
   - A mode parameter of a case has an enum or a bool value. `SECTION_MODES` names the mode
     parameters of each section, for example `pad_position`, `rounding`, `normalization`,
     `color_format`, `dtype` and `resize.method`. A number, for example a threshold or a target size,
     is case data and not a mode.
   - A key that the block omits gets its spec default: `compute_dtype` `uint8`, `clamp_boxes`
     `true`. For `score_field`, `class_field` and `normalization_by_precision`, the presence of the
     key is the mode, so an omitted key is not used. Each other omitted key is unknown, and each
     case value of that key counts as used.
   - A run is `pass` when each case that ran passes. A run with only `not used` cases is `pass`.
   - When the tool cannot read the family block, each case runs and the tool gives an error.

## Reason

- User, 2026-11-10: "the sidecar-spec has been updated, ensure you follow the latest guide", then
  "yes do 1&2" for these two items.
- The guide says that an exporter overhaul copies the block with no change, and fills in only the
  commit. The block makes each agent read the "Sidecars" section and the model addition workflow
  before each sidecar task.
- skellytracker `hand-over.md` (Payload, skellytracker ADR-Q6P7): "Write `not used` for each case
  of a mode that the model does not use." A `not used` case does not block the verdict, and it does
  not close the Gate item `vectors`.

## Consequences

- The landed yolox and rtmw examples do not change. The next version of a `model` bundle has the
  new form.
- Fewer cases are verified for each family. yolox `post.unprojection` has no case that runs: each
  case uses `center`, `half_even` or a scale other than `pixel`.
- The OpenMMLab-Exporter row of the guide file `known-open-items.md` is out of date. skellytracker
  owns that file.

## Evidence

`run_vectors` with `model_modes` on the local exports, at commit `e8d5104` of this repository and
skellytracker commit `42358a3`. No case failed. Cases that ran / `not used`:

| Family | Section (host function) | Ran | `not used` |
|---|---|---|---|
| yolox-person | `pre.resize.letterbox` (`letterbox`, `inverse_points`) | 4 + 4 | 22 + 22 |
| yolox-person | `pre.normalize` | 1 | 16 |
| yolox-person | `post.det.selection.nms` | 14 | 10 |
| yolox-person | `post.unprojection` (3 functions) | 0 | 30 |
| rtmw-wholebody133 | `pre.resize.affine_person_crop` (3 functions) | 20 | 4 |
| rtmw-wholebody133 | `pre.normalize` | 1 | 16 |
| rtmw-wholebody133 | `post.pose.decode.simcc` | 15 | 0 |
| rtmw-wholebody133 | `post.unprojection` (3 functions) | 2 | 28 |

## Alternatives rejected

- **Run each case and record `pass`.** The text says to write `not used`. A `pass` would claim a
  verified mode that the model does not use.
- **A number is also a mode.** Then a target size or a threshold that differs from the model makes
  almost each case `not used`. The text gives "a method or a parameter value" as examples, so this
  entry uses the enum and bool parameters.
- **An omitted key is not used.** For a key with a spec default, this would hide a mode that the
  model uses.
