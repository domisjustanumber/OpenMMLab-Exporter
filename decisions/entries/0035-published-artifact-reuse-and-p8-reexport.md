# 0035 — Published artifact reuse by export key; the P8 re-export

**Status:** accepted, 2026-10-21; superseded by [04Q8](04Q8-accuracy-gates-and-reuse.md), 2026-11-04 (main). **Code:** `pipeline/orchestrator.py`, `pipeline/artifacts.py`
(commit `226b1f5`). Supersedes the rule "Do not reuse a published fp32 by its export key" of
[0028](0028-raw-export-and-source-pass-reuse.md). Completes the re-export that
[0033](0033-partial-p8-cutover.md) left open.

## Decision

### Published artifact reuse

- A published fp32 is reused only when the creation record of its raw export has the current export
  key. When the key differs, the run exports the fp32 again (a raw export with a matching key is
  reused) and converts its fp16 child again, also when the run requests only fp32.
- When no creation record exists, the run reuses the file and warns. `--force` makes it again.
- A published file that differs from its recorded raw export stops the run through the lineage
  checks. `--force` replaces it.

Reason: 0028 reused every published artifact that existed and met its contract, and checked the
export key only for a missing file. The config change of [0032](0032-rtmw-l-config-pairing-and-backbones.md)
therefore left the wrong RTMW-L artifacts in place. Export-only families (RTMW, RTMO) have no model
report that could find this.

### The P8 re-export

All artifacts in `exports/` were made again with `--force`, after the stage timing change
([0034](0034-stage-timings-and-dataset.md)) and the config clean-up of 0032 ("Follow-up").

| Run | Command | Result |
|---|---|---|
| `20261021T225739Z-gerald` | detectors, nano and medium, batch 1, 2, 3, `--fp16 --force --benchmark-providers all` | exit 1, see "Transient export failure" |
| `20261021T225921Z-gerald` | `--pose --batch 1,2,3 --fp16 --force` | exit 0, 54 artifacts, 10 min |
| `20261021T231118Z-gerald` | the detector command again | exit 0, 12 artifacts, 18 accuracy passes, 48 performance reports, 65 min |

All runs used `--no-docker-build` and the published image `df-dcab32049439`.

## Evidence

### Accuracy (full COCO val2017, person category)

| Model | Batch | Source AP | fp32 AP | ΔAP fp32 vs source | fp16 AP | ΔAP fp16 vs fp32 |
|---|---|---|---|---|---|---|
| nano | 1 | 0.40329 | 0.40359 | +0.000295 | 0.40350 | −0.000082 |
| nano | 2 | 0.40325 | 0.40364 | +0.000391 | 0.40358 | −0.000067 |
| nano | 3 | 0.40326 | 0.40365 | +0.000391 | 0.40358 | −0.000067 |
| medium | 1 | 0.62547 | 0.62549 | +0.000023 | 0.62535 | −0.000138 |
| medium | 2 | 0.62543 | 0.62553 | +0.000095 | 0.62534 | −0.000187 |
| medium | 3 | 0.62544 | 0.62555 | +0.000119 | 0.62536 | −0.000190 |

The source AP equals the expected values of the resume plan (0.4033 and 0.6255, see
[0017](0017-person-detectors-only.md)), and the published-AP gate ([0002](0002-published-ap-gate.md))
passes for each source pass. Every comparison is `ok` (limits 0.005 and 0.01, [0024](0024-comparison-gate.md)).

### Performance

fp32, device mode, images/s (120 images, ms per image in brackets):

| Model | Batch | CPU | CUDA | OpenVINO iGPU | TensorRT RTX |
|---|---|---|---|---|---|
| nano | 1 | 203.9 (4.91) | 190.6 (5.25) | 103.6 (9.65) | 296.4 (3.37) |
| nano | 2 | 247.4 (4.04) | 260.2 (3.84) | 118.0 (8.48) | 255.7 (3.91) |
| nano | 3 | 271.1 (3.69) | 286.8 (3.49) | 129.1 (7.74) | 343.9 (2.91) |
| medium | 1 | 14.7 (68.00) | 52.8 (18.96) | 11.6 (86.08) | 64.9 (15.40) |
| medium | 2 | 14.7 (67.83) | 54.6 (18.31) | 10.9 (91.91) | 68.1 (14.68) |
| medium | 3 | 14.4 (69.22) | 55.9 (17.88) | 11.0 (90.84) | 66.2 (15.10) |

The largest "other" share over all 96 records (2 sizes, 3 batches, 2 precisions, 4 providers,
2 modes) is 1.93% of `ms_per_image`. The 10% bound of 0034 holds.

### Artifacts

`exports/` holds 66 ONNX files: 12 `rtmdet-person` (nano and medium), 30 `rtmw-wholebody` (m, l-256,
x-256, l-384, x-384) and 24 `rtmo-body7` (t, s, m, l), each at batch 1, 2 and 3, in fp32 and fp16.
Each file is listed in its family sidecar. These are the first real exports of RTMO t, s and l, and
the first RTMW-L exports with the `rtmw-l` configs (0032).

### Transient export failure

In run `20261021T225739Z-gerald`, the mmdeploy `torch2onnx` subprocess for
`rtmdet-person-medium_b2_fp32` stopped after about 19 s with "Call id: 0 failed. exit." and no Python
error. The export of `medium_b1` one minute earlier passed. The run stopped with exit 1 before any
accuracy pass, so it wrote no reports. Two separate exports of `medium_b2` (scratch roots, same image)
passed and gave the same SHA-256 at each step (`mmdeploy_export` `172bad2101b7e4ee`, `nms_cut`
`eb0a25ad5a0e7ddd`, `specialize_batch` `1a75d0d52a229f40`). Docker had 33.5 GB of memory. The cause is
not known. The full rerun passed.

### Observations for later work

- **TensorRT RTX, device mode.** At batch 1 and 2, device mode is slower than host mode for nano
  (fp32 b2: 3.91 against 3.26 ms per image). Inference is equal (1.33 against 1.27 ms). The
  difference is in preprocess (2.15 against 1.67 ms) and postprocess (0.38 against 0.27 ms): the
  explicit upload makes a new device `OrtValue` for each batch. A preallocated input value that is
  updated in place can remove this cost. The stage boundaries of 0034 do not change.
- **OpenVINO iGPU, fp16.** fp16 is slower than fp32 for nano (0034).
- **OpenVINO warnings.** Each OpenVINO session still logs two ONNX Runtime warnings: a
  `load_config` key that already exists, and "2 OpenVINO devices were specified". They are not part
  of stage B2.

## Not repeated

- Keep `--force` for a re-export over artifacts without creation records. Without it, the run reuses
  them and only warns.
- Select legacy files by their file type. Do not select them by "no schema-3 model report": the
  export-only families never have model reports.
- A stopped export run that wrote no reports can run again with the same command.
