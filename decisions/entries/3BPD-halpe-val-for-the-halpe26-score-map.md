# 3BPD — Halpe val as the labelled set of the rtmpose-halpe26 score maps

**Status:** accepted, 2026-12-25 (user: use the Halpe validation set, and match upstream Halpe).

## Decision

1. **Labelled set.** The score-map fit of `rtmpose-halpe26` uses `halpe_val_v1.json` of
   [Halpe-FullBody](https://github.com/Fang-Haoshu/Halpe-FullBody/blob/70d6014c007c765adc65f5f0145d3f0999ab1135/README.md),
   SHA-256 `334f780522edfe36f752ab2b8a0d26e47d3f24f63e93d1f34233cd70108f5503`, with the images of COCO
   val2017. It uses the first 26 of the 136 points.
2. **Points with no label.** `neck` and `hip` have no label in the file. The fit does not use them. Each
   takes the pair of the group `body`, or the size pair.
3. **Sigmas.** The fit uses the first 26 sigmas of the evaluation tool of the Halpe authors
   ([`cocoeval.py` L245](https://github.com/HaoyiZhu/HalpeCOCOAPI/blob/228f425466dc6b0700c86601f8e075c45bdd1ad4/PythonAPI/halpecocotools/cocoeval.py#L245)),
   not the sigmas of mmpose `halpe26.py`.
4. **Parts.** The file has no validity flag. The part `body` has the points 0 to 17, and the part `feet`
   has the points 20 to 25. A part is labelled for a person when one or more of its points have `v > 0`.

## Reason

- Item 1: the user chose the set.
- Item 2: each person record has a position field for the two points, with `v` 0. Read literally,
  "Fit procedure" of skellyspecs makes each such point negative. Then the map of `body` is wrong.
- Item 3: the procedure asks for the sigmas of the source dataset of the landmark schema. The two
  sources agree on the 17 COCO points. They do not agree on the others: `head` and `neck` 0.08 (Halpe)
  and 0.026 (mmpose), `hip` 0.08 and 0.066, each foot point 0.089 and 0.079.

## Consequences

- The confidence of `neck` and `hip` has no check of its own. The canonical mapping does not use
  `head`, `neck` or `hip`.
- Item 2 needs a change of the text of skellyspecs. Until then row K12 of the intake is `near-miss`.

## Evidence

- Command, one run on 2026-12-25 (the script has no random part):
  `uv run python decisions/scripts/halpe26_labels_check.py <halpe_val_v1.json>
  <coco_wholebody_val_v1.0.json>`, Python 3.13.18.
- The two files have the same 11004 persons, with the same image, box and area.
- Labelled persons: `head` 4954, `neck` 0, `hip` 0, each foot point 1579 to 1795.
- The 17 COCO points: 65189 are labelled in the two files, with a largest distance of 0 px. Halpe has
  no label for 3026 points that COCO labels.
- The foot points are other labels: the median distance to COCO-WholeBody is 0.029 to 0.042 of the
  square root of the area.
- The point order and the point names of mmpose `halpe26.py` equal the list in the Halpe README.
- The fit set has 5855 persons, and 2293 of them have a labelled foot point.
