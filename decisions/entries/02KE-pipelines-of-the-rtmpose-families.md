# 02KE — One pipeline for each RTMPose family, written by code from the built-in pipeline

**Status:** accepted, 2026-12-25 (user, through the coordinating skellytracker session: the pipelines and their sizes; the exporter: the other values).

## Decision

1. **Files.** `exports/pipelines/` holds `yolox-rtmpose-coco17.pipeline.yaml` and
   `yolox-rtmpose-halpe26.pipeline.yaml`. [`pipelines.py`](../../openmmlab_exporter/pipelines.py) writes them. Never
   write them by hand. Run it again after each change of a sidecar: a file names each sidecar by its SHA-256.
2. **Base.** Each file is the built-in `yolox-rtmw-wholebody` of the pinned skellytracker with another keypoint
   model. The trigger, the filter, the score limits and the size floors do not change.
3. **Sizes.** The detector is `yolox-person` `m`. The keypoint model is `m-256`.
4. **Sidecars.** The hashes are those of the sidecars in `exports/`, not of the sidecars in the skellytracker package.
5. **`expand_ratio`** of `points_box`: 1.33 for `rtmpose-coco17-body7`, and the 1.21 of the built-in for
   `rtmpose-halpe26`.
6. **Names.** The output key is `wholebody`. The id of the keypoint node is `body`. `source` is the source of the
   sidecars, `openmmlab-exporter` and its version.

## Reason

- Item 5: the box of the next frame comes from the points. The 17 points have no foot, hand or face outline, so their
  box is smaller than the box of the 133 points of the built-in. The value 1.33 gives the crop of the built-in. The
  measured value of the 26 points is near 1.21, so the value of the built-in stays.
- Item 6: the pipeline spec permits only the output keys `wholebody`, `holistic`, `hands` and `boxes`
  (`V-pipeline.outputs-1`). `wholebody` needs a group `body` (`V-pipeline.outputs-4`). A landmark schema with one group
  takes the node id as the group name. The spec tells a contributor to use its own repo name as `source.name`.

## Evidence

- [`points_box_ratio.py`](../scripts/points_box_ratio.py), numpy, one run, 2000 bootstrap samples with seed 0. The
  value is 1.21 multiplied by the geometric mean of the median width and height ratios of the two boxes. "Missing" is the
  largest number of the 133 points with no label for a person. The interval is 95%.

| Points | Labels | Missing | Persons | Value | Interval |
|---|---|---|---|---|---|
| 17 | COCO-WholeBody val | 0 | 69 | 1.326 | 1.304 to 1.368 |
| 17 | COCO-WholeBody val | 20 | 127 | 1.308 | 1.286 to 1.337 |
| 17 | Halpe val | 20 | 77 | 1.328 | 1.312 to 1.371 |
| 17 | Halpe val | 40 | 168 | 1.322 | 1.306 to 1.346 |
| 26 | Halpe val | 20 | 39 | 1.189 | 1.178 to 1.219 |
| 26 | Halpe val | 40 | 83 | 1.179 | 1.177 to 1.201 |

- `python -m skellytracker validate --user-root exports <file>` at `e204e796`: each file is valid. A copy with a wrong
  hash fails with `V-node.onnx_model-1`.
- No pipeline ran for this entry. The labels are points of still images, not model output of a video.

## Alternatives rejected

- 1.21 for the 17 points: the crop is then about 9% smaller in each direction than the crop of the built-in.
- 1.18 for the 26 points: it changes the built-in by 2 to 3%, on 39 to 83 persons.
