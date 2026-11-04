# T05Z — Person detectors and the host NMS cut

**Status:** accepted, 2026-11-04 (user: full consolidation in the kit migration, [ADR-29WB](29WB-kit-migration.md)).

## Decision

This entry supersedes [ADR-0008](0008-cut-nms-tail.md) and [ADR-0017](0017-person-detectors-only.md) in
full. It changes no decision.

1. **Detector families.** The exporter exports only person detectors. The detector families are
   `rtmdet-person` (`rtmdet-person-nano` at 320, `rtmdet-person-medium` at 640) and `yolox-person`.
   [ADR-0058](0058-yolox-person-export-only.md) gives the sizes and the rules of `yolox-person`. The
   COCO-80 `rtmdet` family (tiny, s, m, l, x) is not exported. Its registry entries, config shims,
   checkpoints, artifacts and sidecar are removed. `mmdeploy-convert/CONFIG_SOURCES.md` lists the
   shims under "Removed".
2. **Where the cut runs.** The container exports the detector with mmdeploy, with a dynamic batch.
   Then the host cuts the `multiclass_nms` tail with `onnx_convert.nms_cut.cut_nms`, just before the
   first `TopK` of that tail. Batch specialization follows the cut. The result is the raw export.
   [Readme.md, Export](../../Readme.md#export) states the full chain. RTMO keeps its in-graph NMS
   ([ADR-5MH4](5MH4-pose-family-contracts.md), item 5).
3. **Cut points.** The cut finds the cut points by the graph structure, not by the tensor names:
   - The scores tensor is the input of the `ReduceMax` that feeds the first `TopK`. It holds the
     activated class scores: a `Sigmoid` output for RTMDet, a `Mul` output (class x objectness) for
     YOLOX.
   - The boxes tensor is the one rank-3 float32 tensor with a last dim of 4 that a node makes before
     that `TopK` and a node uses after it.
   - The cut runs the graph once on a zero input (CPU) to read the dynamic shapes.
4. **Outputs of the default call.** `cut_nms(src, dst)` without keywords gives `boxes [N, A, 4]`
   float32, xyxy in model-input pixels. With one class it gives `scores [N, A]`. With more than one
   class it gives `class_logits [N, A, C]`, already activated. The batch dim stays as in the input
   graph. The `score_class` and `head_classes` keywords are rules of [ADR-0058](0058-yolox-person-export-only.md).
   [DECODE_RULES.md, Sidecar NMS decode](../../rtmdet_person/DECODE_RULES.md#sidecar-nms-decode-onnx-passes)
   states the `rtmdet-person` outputs and row counts.
5. **Errors.** `cut_nms` raises `nms_cut.NmsCutError` in these cases:
   - The graph has no `TopK`, or `ReduceMax` does not feed the first `TopK`.
   - The scores tensor is not `[N, A, C]`.
   - Not exactly one boxes tensor crosses the cut, or boxes and scores do not agree on `A`.
   - An internal tensor already uses an output name.
   - The cut graph still contains `TopK` or `NonMaxSuppression`.

   [ADR-0058](0058-yolox-person-export-only.md) adds the error cases of its keywords.
6. **Graph version.** `nms_cut.DETECTOR_GRAPH_VERSION` (`"nmscut1"`) is part of the raw-export key of
   each detector family (D10). `rtmdet_person.export.GRAPH_VERSION` must equal it. `export_raw` stops
   when the two values differ. [ADR-0058](0058-yolox-person-export-only.md) gives the rule for a bump
   and `SCORE_CLASS_VERSION`.
7. **Generic multi-class paths.** These paths stay, so that a later decision can add a multi-class
   family:
   - The default path of `cut_nms` gives `class_logits` for a graph with more than one class.
     Synthetic-graph tests in `tests/test_onnx_convert_nms_cut.py` cover it.
   - `onnx_runtime/decode_nms.py` reads `class_logits_output` or `scores_output`.
8. **Scorer.** The COCO-80 category-mapping fix of the scorer and its tests stay
   ([ADR-0001](0001-coco-scorer-category-mapping.md)), because the scorer is generic.
9. **Old COCO-80 measurements.** The COCO-80 measurements of
   [ADR-0009](0009-detector-output-layout-and-decode.md) and [ADR-0012](0012-tf32-left-on.md) to
   [ADR-0016](0016-ingraph-nms-at-runtime-thresholds.md) stay valid evidence.
   The NMS-cut, decode and TF32 decisions of the person families use them.

The follow-up of [ADR-0017](0017-person-detectors-only.md) (a torch-free host NMS) is done:
[ADR-TXP5](TXP5-dependencies-and-host-decoder.md) keeps torch off the host. The module names
`exporter/nms_cut.py`, `export_onnx` and `onnx_eval.SidecarDecoder` of the old entries are removed
([ADR-8RJP](8RJP-architecture-and-legacy-cutover.md), item 8).

## Reason

[ADR-0058](0058-yolox-person-export-only.md) superseded [ADR-0008](0008-cut-nms-tail.md) and
[ADR-0017](0017-person-detectors-only.md) in part: the scores wording, the graph-version rule and the
detector list. The kit process does not allow a partial supersession. The old entries also name
removed modules. This entry states each rule that stays in its current form.

The reasons of each rule stay in the superseded entries. In short: the capped in-graph NMS of
mmdeploy loses AP against PyTorch. skellytracker needs person boxes for the top-down pose models.

## Evidence

- The evidence stays in [ADR-0008](0008-cut-nms-tail.md): the AP of the capped and the cut graphs,
  the runtime profile and the checks on the cut graphs.
- [ADR-0016](0016-ingraph-nms-at-runtime-thresholds.md) measures the in-graph NMS at runtime
  thresholds. It qualifies the time reason of [ADR-0008](0008-cut-nms-tail.md): for one class the cost is negligible, so the
  AP loss is the reason that stays for the person families.
- [ADR-0017](0017-person-detectors-only.md) holds the person AP of the artifacts after the change.

## Not repeated

- `onnx.utils.extract_model` fails its own checker on untyped cut outputs. Add `value_info` and use
  `utils.Extractor`.
- mmdeploy has no config switch for an NMS-free RTMDet end2end export. The `with_nms` flag exists only
  on the head rewrite.
- The removed in-container ONNX eval reported AP 0.005 for tiny
  ([ADR-0010](0010-validation-split.md)). Nobody traced it. Do not chase it.
