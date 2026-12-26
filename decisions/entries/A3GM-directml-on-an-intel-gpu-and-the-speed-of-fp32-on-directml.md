# A3GM — `directml` on an Intel GPU, and the speed of fp32 on `directml`

**Status:** evidence, 2026-12-26 (asked by the coordinating skellytracker session after [ADR-G0WY](G0WY-the-fp16-files-on-directml-on-an-rtx-3070.md)).

## Decision

- The persons that the fp16 file of `rtmw-wholebody133` `x-384` loses on `directml` are not a fault of the RTX 3070 only.
  An Intel UHD Graphics 770 loses 77 persons, and each of them is one of the 79 that the RTX 3070 loses.
- On the Intel GPU, the fp32 files of the two tested models are also wrong. Only the first person of each batch of 3 is correct.
  So fp32 on `directml` is not a safe replacement on that GPU.
- On the RTX 3070, fp32 on `directml` takes 1.66 to 2.10 times the time of fp16.
- On `trt-rtx`, `x-256` and `x-384` lose no person.

No exported file and no sidecar changed. This entry makes no decision about `directml`.

## Evidence

Tools: ONNX Runtime 1.30.0, DirectML 1.15.4, skellytracker `6b0d709c`, the published b3 files. The GPUs are an NVIDIA GeForce RTX 3070
with driver 610.88 and an Intel UHD Graphics 770 with driver 32.0.101.7088.

- **Two GPUs:** [`directml_gpus_and_speed.py`](../scripts/directml_gpus_and_speed.py) `gpus`, 102 persons: the 79 persons that `x-384`
  fp16 loses on the RTX 3070, and 23 others. The reference is the fp32 file on the RTX 3070. A person is lost when an output is
  not finite or no point has a score. A person is wrong when more than half of the keypoints fail the limit of skellyspecs
  ADR-V59Y. "Equal runs" tells whether two runs of one session give the same bytes.

| GPU | Model | Precision | Lost | Wrong, not lost | Keypoints that fail | Equal runs |
|---|---|---|---|---|---|---|
| RTX 3070 | `rtmw-wholebody133` `x-384` | fp32 | 0 | 0 | 0.0% | yes |
| RTX 3070 | `rtmw-wholebody133` `x-384` | fp16 | 79 | 0 | 77.6% | yes |
| UHD 770 | `rtmw-wholebody133` `x-384` | fp32 | 62 | 6 | 66.7% | no |
| UHD 770 | `rtmw-wholebody133` `x-384` | fp16 | 77 | 0 | 76.4% | yes |
| RTX 3070 | `rtmpose-halpe26` `m-256` | fp32 | 0 | 0 | 0.0% | yes |
| RTX 3070 | `rtmpose-halpe26` `m-256` | fp16 | 0 | 0 | 3.6% | yes |
| UHD 770 | `rtmpose-halpe26` `m-256` | fp32 | 60 | 8 | 66.7% | no |
| UHD 770 | `rtmpose-halpe26` `m-256` | fp16 | 0 | 0 | 7.2% | yes |

- **fp32 on the Intel GPU:** for each of the two models, the 68 persons that are lost or wrong are the second and the third person of
  each of the 34 batches. The cause is not known. No b1 file, no other driver and no other Intel GPU ran.
- **Speed**, RTX 3070, `directml`: the same script, `speed`, 300 runs of `session.run` for each file after 20 warm-up runs. The two
  files run in turn on one batch of 3 real inputs. The time is the median in ms, with the quartiles:

| Model | fp32 | fp16 | fp32 / fp16 |
|---|---|---|---|
| `rtmw-wholebody133` `m` | 6.44 (6.19 to 6.74) | 3.17 (2.89 to 3.47) | 2.03 |
| `rtmpose-coco17-body7` `m-256` | 3.13 (2.94 to 3.24) | 1.88 (1.69 to 2.02) | 1.66 |
| `yolox-person` `m` | 25.34 (24.58 to 26.16) | 12.04 (11.18 to 12.83) | 2.10 |

- **`trt-rtx`:** [`fp16_missing_crops.py`](../scripts/fp16_missing_crops.py), `x-256` and `x-384`, 654 persons: 0 persons with an output that
  is not finite, in fp32 and in fp16, and two equal fp16 runs.
