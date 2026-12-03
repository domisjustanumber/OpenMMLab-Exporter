# CD9M — `yolox-person`: `scores` is the person score of the upstream class rule

**Status:** accepted, 2026-12-02 (user, graph review finding F2).

## Decision

1. The output `scores` has the shape `[B, A]`, not `[B, A, 80]`. `A` is the number of priors.
2. For each prior, `scores` is `sigmoid(cls)[0] * sigmoid(obj)` when class 0 (`person`) is the
   `argmax` of the 80 sigmoid class scores. Else it is 0.
3. The wrapper computes it with `argmax`, so the export writes an `ArgMax` node with
   `select_last_index=0`. A tie of class 0 with another class keeps the person score.
4. The 0 of rule 2 is a scalar (`person.new_zeros(())`), so the export writes a `Where` whose third
   input has the shape `[]`. A zero tensor of the batch shape is not allowed: the export folds it
   into a float constant `[B, A]`, and the skellytracker `static-batch-v1` conversion cannot change
   its batch (user, 2026-12-03, after the comparison with the shipped files).
5. `boxes` does not change.

## Reason

- The checkpoint has the 80-class COCO head (config `yolox_s_8xb8-300e_humanart.py`
  `num_classes=80`, the base of size `m`). The family is the class `person` only.
- Upstream `YOLOXHead.predict_by_feat` takes `torch.max` over the classes, then keeps a box with the
  score `max_scores * sigmoid(obj)` and the argmax label
  ([yolox_head.py#L307-L313](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/mmdet/models/dense_heads/yolox_head.py#L307-L313)).
  A person box is a box with the label 0. Rule 2 gives its score, and 0 for each other box.
- A score of 0 is below the upstream `score_thr=0.01`, so the NMS of the host drops the box, as
  upstream drops a box of another label.
- The old exporter on `main` used the same rule, and the old intake of skellytracker accepted it
  with the verdict `exact` (row G10 of `intakes/model-yolox-person@openmmlab-exporter/v4/intake.md`).

## Consequences

- A tie of class 0 with another class: `torch.max` does not promise the first index, so the
  upstream label can be the other class. The score value is the same in both cases.

## Evidence

[`yolox_graph_decisions.py`](../scripts/yolox_graph_decisions.py), the run of
[ADR-NE8G](NE8G-yolox-constant-priors.md). The reference applies rule 2 in NumPy to the 80-class
`scores` of the raw export of commit `d29fbc1`.

| Measurement | Value |
|---|---|
| `scores` shape, batch 3 | `[3, 8400]` |
| `scores`, new fp32 against the reference, CPU EP, max abs diff | 0.0 |
| Priors with a nonzero score | 21973 of 25200 |

Rule 4: the final files of [ADR-1MZ7](1MZ7-final-files-fp16-and-lineage.md) convert with
`static-batch-v1` to b1, b2 and b6 (max abs diff against b3 0.0, `final_files_check.py`). With a
zero tensor of the batch shape, the conversion failed at `/Where` for each target batch. The scalar
zero does not change an output: b3 fp32 and fp16 before and after, max abs diff 0.0 on the CPU EP
and on `cuda` (one random input, scratch check).

## Alternatives rejected

- **Keep the 80 classes.** The graph is then the upstream math, but the sidecar must describe the
  class rule. The intake would likely need a spec change proposal.
- **Slice class 0.** A box whose best class is not `person` keeps its person score. That is not the
  upstream output.
