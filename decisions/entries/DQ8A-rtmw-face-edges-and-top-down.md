# DQ8A — The rtmw sidecar has face edges and writes estimator_type top_down

**Status:** accepted, 2026-11-16 (the request of the skellytracker supervisor session, on the user's
decision of 2026-11-16).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

1. The `wholebody` skeleton of the `rtmw-wholebody133` sidecar has 130 edges. The first 65 edges
   are the links of mmpose v1.3.2 `coco_wholebody.py` `skeleton_info`, in their order. The last 65
   edges are face edges (`rtmw/keypoints.py`, `FACE_EDGES`).
2. The face edges are an exporter choice. They are the iBUG 300-W 68-point polylines of dlib v19.24
   `render_face_detections.h`, on `face-0` to `face-67` (indexes 23 to 90):
   - jaw 0 to 16, open: 16 edges;
   - two brows, 17 to 21 and 22 to 26, open: 4 + 4 edges;
   - nose bridge 27 to 30, open: 3 edges;
   - lower nose 30 to 35, closed (30-35): 6 edges;
   - two eyes, 36 to 41 and 42 to 47, closed: 6 + 6 edges;
   - outer lips 48 to 59, closed: 12 edges;
   - inner lips 60 to 67, closed: 8 edges.
3. `keypoint.overlay.parts` has four parts, each with explicit `edges` and `edge_color`, in this
   order: `body` (25 edges), `face` (65), `left_hand` (20) and `right_hand` (20). There is no
   `prefix` part and no default part. The `face` color is `[255, 255, 255]`.
4. `keypoint.estimator_type` is `top_down` (skellytracker ADR-KY2J, `V-post.keypoint.schema-3`).
   The value `top_down_single_person` is not in the spec any more.
5. The dwpose writer does not change. Its edge list stays the 65 mmpose links (deferred family,
   [ADR-8QD0](8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)).

## Reason

- The user wants face lines in the overlay (the request of 2026-11-16).
- mmpose gives no face link, so no upstream source exists. The dlib drawing is the common
  drawing of the 68-point face. The edge list is a value that the exporter chooses, and the spec
  allows each edge whose ends are in `keypoint.point_names` (`V-post.keypoint.schema-5`).
- Explicit `edges` keep the parts the same as before. A `prefix` part `face-` would also work,
  but the other three parts use explicit lists.
- The face points have the color `[255, 255, 255]` in the mmpose metainfo.

## Evidence

- mmpose v1.3.2 (`5408bc76f5b848cf925a0d1857899011d8c5b497`)
  [`configs/_base_/datasets/coco_wholebody.py:891-1135`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L891-L1135):
  `skeleton_info` has 65 links, and no link has a face point (a text read, 2026-11-16). The face
  points have `color=[255, 255, 255]`
  ([`coco_wholebody.py:170-176`](https://github.com/open-mmlab/mmpose/blob/5408bc76f5b848cf925a0d1857899011d8c5b497/configs/_base_/datasets/coco_wholebody.py#L170-L176)).
- dlib v19.24 (`6097093ab329fcd19aed03a8fe67949f6971a65d`)
  [`dlib/image_processing/render_face_detections.h:38-76`](https://github.com/davisking/dlib/blob/6097093ab329fcd19aed03a8fe67949f6971a65d/dlib/image_processing/render_face_detections.h#L38-L76):
  the 65 face lines of item 2.
- `tests/test_rtmw.py`: 130 edges, 65 unique face edges on all 68 face points, the open jaw, the
  five closing edges, the four parts and their edge counts, `V-post.keypoint.overlay-2` and `-4`.
- The hand-over draft differs from the example of bundle version 4 only in `estimator_type`, the 65
  face edges of the skeleton, the `face` part and `source.version`
  ([ADR-D8V6](D8V6-package-version-0-3-0.md)).

## Not repeated

- Parity is not run again for this change. The ONNX files and their SHA-256 do not change. The parity
  script [`rtmw_parity_vocabulary.py`](../scripts/rtmw_parity_vocabulary.py) reads no
  `estimator_type`, `skeletons` or `overlay` value, so no gate value can change. The last run is
  [ADR-DG2G](DG2G-rtmw-opset-17-placement-and-parity.md).
