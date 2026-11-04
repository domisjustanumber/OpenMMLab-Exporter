# 0039 — Keypoint model ids are `{family}-{keypoints}[-{training}]`: `rtmw-wholebody133` and `rtmo-coco17-body7`

**Status:** accepted, 2026-10-23 (user, T14).

## Decision

The `model_id` of a keypoint detector has this form:

```text
model_id = {family}-{keypoints}              the only model, or the default model, of a keypoint output
         | {family}-{keypoints}-{training}   every other model with the same keypoint output
```

1. `{keypoints}` is the keypoint output. It is a set name followed by its point count, for example
   `coco17`, `coco25`, `halpe26`, `wholebody133`, `crowdpose14`, `hand21` or `face68`.
2. `{training}` is the training dataset token. It comes from the upstream config or config-folder name,
   for example `body7`, `ubody`, `cocktail14` or `body8`.
3. `{training}` is present only when the family has more than one upstream model with the same keypoint
   output. If the family has only one model with that output, the id has no `{training}`. This is true
   also when the model does not train on the reference dataset.
4. When the family has more than one model with the same keypoint output, the default model is the
   model trained only on the reference dataset of that keypoint set (COCO for `coco17`, COCO-WholeBody
   for `wholebody133`). It gets the bare `{family}-{keypoints}`. Every other model of that output gets
   `{training}`. In such a family, a different training set alone is a reason for the third token.
5. The sidecar folder is `detectors/keypoint_detectors/{family}/{keypoints}/`. The id starts with that
   folder pair.

The two current pose families change:

| Family | Old id and folder | New id and folder | Why |
|---|---|---|---|
| RTMW | `rtmw-wholebody` in `rtmw/wholebody/` | `rtmw-wholebody133` in `rtmw/wholebody133/` | RTMW has one model line upstream with the `wholebody133` output. Rule 3 applies, so the id has no training token. RTMW trains on `cocktail14`, not on COCO-WholeBody only. |
| RTMO body7 | `rtmo-body7` in `rtmo/body7/` | `rtmo-coco17-body7` in `rtmo/coco17/` | RTMO has a COCO-only COCO-17 model (`rtmo-coco17`, not exported). That is the default model of `coco17` (rule 4). The body7 models have a different training set, so they get `body7`. |

- The sidecars are `rtmw-wholebody133.yaml` and `rtmo-coco17-body7.yaml`.
- The size identities are `rtmw-wholebody133-<size>` and `rtmo-coco17-body7-<size>`. The artifacts are
  `<identity>_b<batch>_<precision>.onnx`.
- The display names do not change (`RTMW WholeBody`, `RTMO Body7`, `RTMO Body7 M`).
- The committed example of the RTMO sidecar is [`rtmo-coco17-body7.yaml`](../rtmo-coco17-body7.yaml).
  `tests/test_rtmo.py` compares the writer output with it. The old example `rtmo-body7.yaml` stays
  unchanged as the evidence of [0020](0020-rtmo-sidecar-contract.md).
- `tests/test_rtmw.py` and `tests/test_rtmo.py` check that each id starts with its folder pair, that
  the keypoint token ends in its point count, and that only RTMO has the training token.

Ids that this decision reserves for planned models:

| Model | Id |
|---|---|
| RTMPose Halpe26 | `rtmpose-halpe26` in `rtmpose/halpe26/` |
| DWPose ubody students | `dwpose-wholebody133-ubody`. The mmpose `dwpose/coco-wholebody` config set is the default model `dwpose-wholebody133`, also without published weights (user, 2026-10-23). |
| ViTPose 25 points | `vitpose-coco25` in `vitpose/coco25/` |
| ViTPose++ whole body | `vitposepp-wholebody133` in `vitposepp/wholebody133/` |
| RTMO CrowdPose (not exported) | `rtmo-crowdpose14` |
| Out of scope | `vitpose-coco17`, `vitpose-aic14`, `vitpose-mpii16` |

### What this decision supersedes in part

- [0004](0004-channel-order-per-family.md): the family name `rtmw-wholebody` in its table.
- [0019](0019-rtmw-real-export-sidecar-contract.md): the RTMW sidecar name `rtmw-wholebody.yaml` and the
  artifact stem `rtmw-wholebody-m_…`.
- [0020](0020-rtmo-sidecar-contract.md): the RTMO family id and the sidecar path
  `rtmo/body7/rtmo-body7.yaml`.
- [0025](0025-pose-export-only-and-rtmo.md): the family ids `rtmw-wholebody` and `rtmo-body7`.
- D6 and D26 in [migration-decisions.md](../migration-decisions.md): the family names `rtmw-wholebody` and
  `rtmo-body7`.

The bodies of these entries and the rows of the D table do not change. The measurements and the
contracts in them stay valid.

## Reason

- The user decided the format on 2026-10-23 (user decision T14). This entry holds the full grammar and
  the reserved ids. It replaces the earlier form `{family}-{part}-{variant}` (`rtmo-body-body7` in
  `rtmo/body/`). That form was never committed.
- The skellytracker spec says that the `model_id` of a keypoint detector is `{family}-{part}`, with the
  part folders `hand`, `face`, `body` and `wholebody`. A part does not tell the keypoint output. Two
  body models of one family (for example RTMPose with COCO-17 and with Halpe-26) get the same id. The
  keypoint token with its point count makes the id unique and tells the consumer the output.
- The format follows the local proposal `plans/sidecar-proposal-model-id-suffix.md`. Git does not track
  that file (decision [0038](0038-plans-local-only.md)), so this entry is the tracked record. The
  proposal builds on skellytracker decision 0025 (`notes/decisions/0025-model-id-suffix.md` in
  skellytracker, a gap record). 0025 still proposes a suffix after the part (`{family}-{part}`). The T14
  ids have no part. **skellytracker has not accepted this format.** If skellytracker accepts a different
  grammar, change the ids again with a new entry.

## Effects on existing outputs

- The RTMW and RTMO artifact stems change. The raw exports in `build/raw/` use the old stems. The next
  run of each family does not find a raw export with the new stem. It makes fresh raw exports and
  publishes to `rtmw/wholebody133/` and `rtmo/coco17/`.
- The old folders `exports/detectors/keypoint_detectors/rtmw/wholebody/` and
  `exports/detectors/keypoint_detectors/rtmo/body7/` stay. Do not delete them by hand (AGENTS.md
  section 6). The user decides what to do with them.
- The pose families have no accuracy, performance or model reports (D6). Earlier run summaries name the
  old ids in the export-only warning (for example `exports/runs/20261021T225921Z-gerald.html`). Run
  summaries are written once, so they keep the old ids. Do not edit them by hand (AGENTS.md section 6).
- skellytracker ships its own sidecars with part folders (`rtmpose-body`, `rtmw-wholebody` and others).
  Those ids stay as legacy ids. The change of the skellytracker file layout is part of the proposal.

## Open

- The format has no slot for a pipeline stage. The planned MediaPipe hand re-crop model (earlier id
  `mediapipe-hand-recrop`) has no id yet. The landmark model is `mediapipe-hand21`. The MediaPipe and
  Qualcomm exporter plans must decide this.

## Not repeated

- Do not change `notes/decisions/rtmo-body7.yaml`. It is the evidence of 0020, and the skellytracker
  inventory cites it at commit `38ed76f`.
- Do not use a part folder (`body`, `wholebody`) for a new keypoint sidecar.

_Edited 2026-11-04 (main): link repair._
