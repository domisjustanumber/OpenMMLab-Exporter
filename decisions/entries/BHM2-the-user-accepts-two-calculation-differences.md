# BHM2 — The user accepts two calculation differences: the unprojection of the four families, and the NMS of `yolox-person`

**Status:** accepted, 2026-12-26 (user, relayed by the coordinating session; no PR).

## Decision

1. The user accepts the difference of row D11 (unprojection to the source image) for `rtmpose-coco17-body7`,
   `rtmpose-halpe26`, `rtmw-wholebody133` and `yolox-person`, in each size. The upstream library gives float32 results. The
   host gives float64 results.
2. The user accepts the difference of row D4a (NMS) for `yolox-person`, in each size. The upstream runs the NMS in float32 on
   boxes in source pixels. The host runs it in float64 on boxes in model-input pixels.
3. The two rows have the verdict `near-miss`, accepted. The upstream chain of each one is the upstream library, which is also
   the parity reference. The acceptance covers no other model and no other property.
4. Row D8 of `yolox-person` stays `out of scope` ([ADR-EJF8](EJF8-sidecar-writer-and-a-fields-file-name-with-no-at-sign.md)
   item 7).

The question of the coordinating session, "Accept two tiny calculation differences" (Q83), gave the values of Evidence for each
family. Its two parts:

> Mapping points and boxes back onto the image. The original libraries give the result as 32-bit numbers, and SkellyTracker
> keeps 64-bit. That's the only cause of these differences

> YOLOX only: removing duplicate boxes for the same person. If two boxes overlap by more than 65%, one is dropped. The original
> does this in 32-bit on the full image, and SkellyTracker does it in 64-bit on the resized one. They can only disagree when the
> overlap is almost exactly 65%, and then you'd get one person box more or fewer. It never happened on the 17 test images. We
> had to construct a case to trigger it.

"Do you accept both differences for these models?" The user on 2026-12-26: "Yes, accept both".

## Reason

skellyspecs ADR-1DGM: a difference of arithmetic precision is a `near-miss`, not `exact`, and only the user accepts it.

## Evidence

[`float32_postprocess_effect.py`](../scripts/float32_postprocess_effect.py) at skellytracker `1334066d`, one run on the CPU. It
gives the saved raw outputs of the upstream library to the decode of the package, and compares the result with the saved final
output of the upstream library. The arrays are those of the parity run of
[ADR-BF7B](BF7B-final-runs-with-the-gpu-limits-of-an-fp16-file.md). The calculation has no random part.

Row D11. An input counts when one coordinate or more differs:

| Family | Sizes | Inputs with a difference | Largest, source px | Largest, model-input px |
|---|---|---|---|---|
| `rtmpose-coco17-body7` | 7 | 52 or 53 of 53 persons | 0.000063 | 0.0018 |
| `rtmpose-halpe26` | 7 | 52 or 53 of 53 persons | 0.000063 | 0.0018 |
| `rtmw-wholebody133` | 5 | 52 or 53 of 53 persons | 0.000061 | 0.0018 |
| `yolox-person` | 6 | 3 to 9 of 17 images | 0.000071 | 0.000045 |

- The YOLOX images are those with a difference in a row above `min_score` 0.7. Its largest values are over all rows above 0.01.
- The keypoint scores and the box scores are equal.
- mmpose calculates in float64 and stores float32. A copy of its formula in float64, stored as float32, gives the bytes of the
  upstream for 53 of 53 persons in each size. A copy in float32 does so for 4 to 8 persons.
- The difference is about one float32 step of the coordinate, so it grows with the image size. The images are small COCO
  images. No large image was measured.

Row D4a. The two sides keep the same rows on 17 of 17 images in each size. The script then constructs two boxes with an IoU of
exactly 0.65, at 100 places in 3 image sizes. The upstream side of this case is a numpy copy of the steps of mmdet and mmcv, not
a run of mmcv. The copy gives the bytes of the saved upstream boxes on 17 of 17 images. In `nano` and `tiny`, 105 of 300 cases
give another number of rows, for example an image of 500 x 375 with the model-input boxes `[0, 7, 100, 107]` (score 0.9) and
`[0, 7, 65, 107]` (score 0.8): the host gives 2 rows and the copy gives 1. In `s`, `m`, `l` and `x`, 0 of 300 cases differ. This
does not prove that no case exists.

Row T4b has no such difference: the top-down matrix of the package equals a copy of the mmpose steps for 53 of 53 persons.

## Not repeated

The earlier D11 rows of the three top-down intakes said that mmpose calculates in float32. That was wrong.
