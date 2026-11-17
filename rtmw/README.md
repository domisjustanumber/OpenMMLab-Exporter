# rtmw: the RTMW-wholebody adapter

This package uses ASD-STE100 Simplified Technical English.

The package is the adapter of the family `rtmw-wholebody133`. It has five sizes: `m`, `l-256`, `x-256`
(input 256x192) and `l-384`, `x-384` (input 384x288). A size name `HxW` is height then width. The
configs write the pair as (w, h) ([ADR-5MH4](../decisions/entries/5MH4-pose-family-contracts.md)).

It is export only (D6). It exports fp32 and fp16 artifacts at the verification batches 1, 2, 3 and 6
(`--batch 1,2,3,6`, [ADR-Z6J3](../decisions/entries/Z6J3-verification-batches-1-2-3-6.md)). The
default batch stays 3. It has no accuracy pass, no performance pass and no model report.

`rtmw/sidecar.py` builds `rtmw-wholebody133.yaml` in the form of the sidecar spec 2.0.0
([ADR-9JQK](../decisions/entries/9JQK-sidecar-spec-2-0-0-writers.md)). The run still writes no sidecar
file: the sidecar intake of the family does not have the verdict `describes` yet (decision 0050).
`capabilities` is `{"accuracy": False, "performance": False, "sidecar": False, "sidecar_writer": True}`.
`--handover` makes the local hand-over folder and the draft sidecar.

The id has the form `{family}-{keypoints}` (decision 0039): family `rtmw`, keypoint output
`wholebody133`. RTMW has one model line upstream, so the id has no training token. The sidecar folder
is `exports/detectors/keypoint_detectors/rtmw/wholebody133/`. The id and the folder stay (user). They
are the values of the sidecar and of the intake rows F1, F5 and L1, with the verdict `exact` and no
exporter departure. skellytracker accepted the proposal `proposal-model-id-suffix@openmmlab-exporter`
(skellytracker ADR-52NQ). Its spec text has not landed yet
([ADR-8QD0](../decisions/entries/8QD0-yolox-and-rtmw-only-0039-ids-in-sidecar.md)).

## Modules

| Module | Role |
|---|---|
| `identity.py` | The five identities: files, input size, channel order `rgb` ([ADR-5MH4](../decisions/entries/5MH4-pose-family-contracts.md)), 133 keypoints |
| `export.py` | Dynamic export in the container with mmdeploy, then `specialize_batch` on the host |
| `contract.py` | The artifact contract |
| `preprocess.py` | The host `input` values: `imagenet_rgb`, `affine_crop`, expand ratio 1.25. The sidecar writes `imagenet` |
| `keypoints.py` | The 133 COCO-WholeBody names, the skeleton edges and the overlay groups |
| `sidecar.py` | The spec 2.0.0 sidecar document without `schema_version`, `source` and `batching` (the pipeline adds them) |
| `license.py` | The `license` block of the sidecar (skellytracker ADR-SE3Y, [License and training data](#license-and-training-data)) |
| `score_map.py` | The fitted `sizes.<size>.score_map` of each size ([ADR-Q7GS](../decisions/entries/Q7GS-simcc-score-map-fit.md), [ADR-557Y](../decisions/entries/557Y-rtmw-score-map-writer.md)) |
| `model_report.py` | Plain data for subject and model blocks |

## Artifact contract

- Input `input`: float32, `[B, 3, H, W]`, static, with `H` and `W` of the identity. `B` is the batch
  of the artifact: 1, 2, 3 or 4.
- Outputs `simcc_x` and `simcc_y`: float32, rank 3, static batch.
- The keypoint axis of the real export is symbolic (decision 0019). A static keypoint axis must be 133.
- The bin axis is static: 2 x W bins for `simcc_x` and 2 x H bins for `simcc_y`.
- `onnx.checker` with `full_check` accepts the model.
- The default ONNX domain is at opset 17. The deploy configs `pose-detection_rtmw_onnxruntime_dynamic-*.py`
  set `opset_version=17`. At opset 11, the ONNX Runtime CUDA EP puts the three fp16 `Clip` nodes on
  the CPU EP ([ADR-69KK](../decisions/entries/69KK-rtmw-opset-17.md)).

## Sidecar

The sidecar has no `object` block. The `keypoint` block declares `top_down` and the
SimCC decode. `top_down` also says that the model needs a crop (skellytracker ADR-GKD1 and
ADR-KY2J, [ADR-DQ8A](../decisions/entries/DQ8A-rtmw-face-edges-and-top-down.md)). The decode of the keypoints is the work of the consumer of the sidecar. This package does
not decode them. The writer uses the names of skellytracker ADR-88WQ, ADR-GKD1 and ADR-G3FA
([ADR-V0K7](../decisions/entries/V0K7-sidecar-vocabulary-in-writers-and-host.md)).

`sidecar.build_sidecar` gets the b3 entries and returns the document. The pipeline adds
`schema_version`, `source` and `batching` (ADR-9JQK). The values:

- `model_id: rtmw-wholebody133`, `role: [keypoint_detector]`.
- `license`: the constant of `license.py`, directly after `role` ([ADR-EC75](../decisions/entries/EC75-sidecar-license-block.md)). See
  [License and training data](#license-and-training-data).
- `input`: name and dtype from the graph, `color_format: rgb`, `normalization: imagenet` and `resize`
  `{method: affine_crop, interpolation: linear, crop_policy: {expand_ratio: 1.25,
  maintain_aspect_ratio: true, pad_value: 0}}`. `spec_normalization()` maps the host `imagenet_rgb`
  to `imagenet` in the writer only. It stops when the host mean and standard deviation are not the
  spec values.
- `outputs`: `simcc_x` and `simcc_y`, with `keypoint_axis: 1` and `keypoint_count: 133`.
- `keypoint`: `estimator_type: top_down`, `geometry: 2d`,
  `landmark_schema: COCO_WholeBody`, the 133 inline `point_names`, one `wholebody` entry in
  `skeletons`, `decode: {method: simcc}` and `overlay`. There is no visibility field (decision 0041).
- `keypoint.skeletons`: `wholebody` has 130 edges. The first 65 are the links of mmpose v1.3.2
  `coco_wholebody.py` `skeleton_info`. No link has a face point. The last 65 are face edges that
  the exporter chooses: the iBUG 300-W 68-point polylines of dlib v19.24
  `render_face_detections.h` (jaw, brows, nose, eyes, lips)
  ([ADR-DQ8A](../decisions/entries/DQ8A-rtmw-face-edges-and-top-down.md)).
- `keypoint.overlay`: the `wholebody` skeleton and the parts `body` (25 edges), `face` (65),
  `left_hand` (20) and `right_hand` (20), each with `edges` and `edge_color`. The `face` color is
  `[255, 255, 255]`, the color of the face points in the mmpose metainfo.
- `sizes`: `m`, `l-256`, `x-256`, `l-384` and `x-384`, in the size-rank order. A symbolic keypoint axis
  is -1 in `onnx.output_shapes`. Each size has `score_map`: the logistic map of the raw SimCC score
  to `[0, 1]`, with the fp32 pairs of [ADR-Q7GS](../decisions/entries/Q7GS-simcc-score-map-fit.md)
  (`score_map.py`, [ADR-557Y](../decisions/entries/557Y-rtmw-score-map-writer.md)). At l-384 the
  `body` group keeps an ECE of 0.048 with its own pair.

The crop values come from mmpose 1.3.2: `GetBBoxCenterScale(padding=1.25)` and `TopdownAffine` with
`cv2.INTER_LINEAR` and a constant 0 border. `SIDECAR_SECTIONS` of `adapter.py` names the spec sections
of the sidecar for the vector runs of `--handover`.

## License and training data

The sidecar `license` block follows skellytracker ADR-SE3Y item 2 ([ADR-EC75](../decisions/entries/EC75-sidecar-license-block.md)). The values come from the
license research of 2026-11-06 and the rulings of the user on that date. All five sizes share the
block.

- **Model.** `Apache-2.0`, url `https://github.com/open-mmlab/mmpose/blob/v1.3.2/LICENSE`.
  OpenMMLab gives no separate license for the weights. The mmpose repository license covers the model
  zoo.
- **Training data.** The five configs have the same 14 Cocktail14 datasets (`train_dataloader`, a
  `CombinedDataset` of `dataset_wb`, `dataset_body`, `dataset_face` and `dataset_hand`). The upstream
  `rtmw_cocktail14.md` lists the same 14 datasets.
- **Start checkpoints.** RTMW-x starts from RTMPose-x UBody+COCO-WholeBody. RTMW-l and RTMW-m start
  from DWPose-l and DWPose-m. Their chains go back through CSPNeXt UDP body7 or AIC+COCO to CSPNeXt
  ImageNet-1k. These chains add COCO 2017 person keypoints and ImageNet-1k as `pretraining`. The
  other body7 datasets are already in the list as `training`.
- **Rulings.** A distillation teacher counts as a start checkpoint (Q4). Where a checkpoint name and
  its config disagree, the list holds the union of both dataset sets (Q5). Neither rule adds a
  dataset. CSPNeXt-x also starts from ImageNet-1k. mmdetection v3.3.0 publishes its ImageNet-1k
  config
  ([`cspnext-x_8xb256-rsb-a1-600e_in1k.py`](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/configs/rtmdet/classification/cspnext-x_8xb256-rsb-a1-600e_in1k.py#L1-L5)).
  The config in the released CSPNeXt-x body7 checkpoint names the ImageNet-1k checkpoint
  `cspnext-x_8xb256-rsb-a1-600e_in1k-b3f78edd.pth` as its start. Row LC4 of the rtmw hand-over
  intake (version 2) gives each link of the chain.

| Dataset | Use | License id | License url | Note |
|---|---|---|---|---|
| COCO-WholeBody | training | `CC-BY-NC-4.0 AND LicenseRef-COCO-Images` | https://github.com/jin-s13/COCO-WholeBody#terms-of-use | The terms say research and non-commercial use only. The text says CC BY 4.0, but the link is CC BY-NC 4.0 (user ruling Q2). |
| AI Challenger (human keypoint) | training | `unknown` | - | The download agreement has no copy. `AI_CHALLENGER_REASON` |
| CrowdPose | training | `unknown` | - | No license in the repository or the paper. `CROWDPOSE_REASON` |
| MPII Human Pose | training | `BSD-2-Clause AND LicenseRef-MPII-Images` | https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset/download | Research only. No commercial use, also for the annotations. |
| sub-JHMDB | training | `unknown` | - | "PS:License 1.0" has no published text (user ruling Q6). The dataset url is the MPI-IS page, because `jhmdb.is.tue.mpg.de` does not answer. `SUB_JHMDB_REASON` |
| Halpe-FullBody | training | `unknown` | - | No license in the repository. The HICO-DET images have an unversioned CC note. `HALPE_REASON` |
| PoseTrack18 | training | `CC-BY-NC-4.0` | https://creativecommons.org/licenses/by-nc/4.0/ | `posetrack.net` does not answer on 2026-11-06. The license comes from its About page, archived 2021-01-21. The dataset url stays the site of the dataset. |
| Human-Art | training | `CC-BY-NC-SA-4.0` | the "Data license" document of the download form | Non-commercial research only. |
| UBody | training | `CC-BY-NC-SA-4.0 AND LicenseRef-UBody-Media` | the "Data license" document of the download form | The annotations are CC BY-NC-SA 4.0. The video clips stay proprietary. |
| WFLW | training | `unknown` | - | No dataset license. The WIDER FACE images are "cc by-nc-nd" with no version. `WFLW_REASON` |
| 300W | training | `LicenseRef-300W-Research-Only` | https://ibug.doc.ic.ac.uk/resources/300-W/ | Research only. No training of commercial algorithms. |
| COFW | training | `CC-BY-4.0 AND LicenseRef-COFW-LFPW-Images` | https://data.caltech.edu/records/bc0bf-nc666 | The training split holds 845 LFPW faces and 500 COFW faces (user ruling Q11). |
| LaPa | training | `LicenseRef-LaPa-NonCommercial` | https://github.com/JDAI-CV/lapa-dataset#license | The README term. The repository `LICENSE` file is Apache-2.0 (open item Q7). |
| InterHand2.6M | training | `CC-BY-NC-4.0` | https://github.com/facebookresearch/InterHand2.6M/blob/main/LICENSE | |
| COCO 2017 (person keypoints) | pretraining | `CC-BY-4.0 AND LicenseRef-COCO-Images` | https://cocodataset.org/#termsofuse | CSPNeXt UDP AIC+COCO and body7. |
| ImageNet-1k (ILSVRC 2012) | pretraining | `LicenseRef-ImageNet-Terms-of-Access` | https://image-net.org/download.php | CSPNeXt ImageNet-1k. Non-commercial research and education only. |

The full reason of each `unknown` is a constant of `license.py` (the name in the Note column). Each
reason names each source checked on 2026-11-06.

| LicenseRef | Meaning |
|---|---|
| `LicenseRef-COCO-Images` | COCO images keep their Flickr licenses (CC BY-NC-SA 2.0, CC BY-NC 2.0, CC BY-NC-ND 2.0, CC BY 2.0, CC BY-SA 2.0, CC BY-ND 2.0, "No known copyright restrictions", "United States Government Work"). It also applies to the COCO-WholeBody images. |
| `LicenseRef-MPII-Images` | The annotations and the images are for research only. Commercial use is not allowed, because the authors do not have the copyright of the images. |
| `LicenseRef-UBody-Media` | All material of the dataset, also the video clips, stays the proprietary property of the authors or the copyright holders. Only non-commercial research. |
| `LicenseRef-300W-Research-Only` | Research only. No commercial use, also no training of commercial algorithms. |
| `LicenseRef-COFW-LFPW-Images` | The 845 LFPW faces of the training split are web images that LFPW publishes only as URLs. Secondary sources say that their terms are research only. The `CC-BY-4.0` of the record does not cover them. |
| `LicenseRef-LaPa-NonCommercial` | Non-commercial use only: academic research, teaching, scientific publications and personal experimentation. |
| `LicenseRef-ImageNet-Terms-of-Access` | "Researcher shall use the Database only for non-commercial research and educational purposes." |

The `LicenseRef-` names are proposals. They wait for agreement with skellytracker (open item Q8).
No dataset of the list is fully permissive. Thus the training data does not clear the model for
commercial use, although the weights are `Apache-2.0`.

## Open items

- The upstream test configs set `flip_test=True`. Spec 2.0.0 has no flip-test field, so the sidecar
  has none. The intake gives the flip test the verdict `out of scope`
  ([ADR-W2Y4](../decisions/entries/W2Y4-intake-rulings-yolox-rtmw.md)).
- The 384x288 configs set `decode_visibility=True`. Spec 2.0.0 has no field for it (decision 0041).
  The intake gives the visibility the verdict `out of scope` (ADR-W2Y4).

- Accuracy and performance passes need pose support in skellybench (OKS AP, a keypoint predictions
  format, the person-box source).
- The backbone checkpoints that the configs name in `init_cfg` (`rtmpose-m_…`, `rtmpose-x_…`) are no
  longer needed. Decision 0032 shows that the export never reads them. They are not in the manifest.
  The published image still holds them until its next rebuild, which drops them.
