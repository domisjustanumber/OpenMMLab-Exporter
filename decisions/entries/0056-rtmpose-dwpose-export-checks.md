# 0056 — Export checks of `rtmpose-halpe26` and `dwpose-wholebody133-ubody` (interim, batch 1, fp32)

**Status:** evidence, 2026-10-25 (recorded 2026-10-28); used by [0054](0054-rtmpose-halpe26-export-only.md), 2026-11-04 (main) · **Scripts:**
`scripts/interim_mmpose_export.py`, `scripts/interim_mmpose_keycheck_worker.py` · **Data:** the 12
checkpoints of [0054](0054-rtmpose-halpe26-export-only.md) and
[0055](0055-dwpose-wholebody133-ubody-export-only.md), interim ONNX files outside `exports/` and `build/`.

This entry uses ASD-STE100 Simplified Technical English.

## Question

Do the two new families pass the container checks of [0032](0032-rtmw-l-config-pairing-and-backbones.md)?
The checks are: a strict state-dict load, two exports with equal graph hashes, and no read of the
backbone `init_cfg` checkpoints.

## Method

- `interim_mmpose_export.py all` ran on 2026-10-25 (19:39Z) for both families. The repository state was
  commit `8b3df4c` plus the uncommitted adapter work. The recorded SHA-256 values equal the files of
  the commit that adds this entry (checked 2026-10-28): `interim_mmpose_export.py` `10aed85d`,
  `interim_mmpose_keycheck_worker.py` `8d74caa0`, `rtmpose/identity.py` `e3caf52c`,
  `rtmpose/contract.py` `5575d590`, `dwpose/identity.py` `c2f1c351`, `dwpose/contract.py` `fc22d3cf`,
  `mmdeploy-convert/download_files.py` `63eeea35`.
- Image: `domscott/openmmlab-exporter:df-dcab32049439` (id `fe297e9f`). Container packages: mmdeploy
  1.3.1, mmdet 3.3.0, mmpose 1.3.2, mmengine 0.10.3, mmcv 2.1.0, onnx 1.13.1, torch 2.0.0+cu118,
  Python 3.8.10.
- Each container ran with `--rm --pull never --network none`, the repository read-only, and the weights
  from a read-only mount. The image does not hold the new weights, so no worker read `/data/pth`.
- The export used the unchanged worker `exporter/worker/export_fp32.py` (dynamic batch, CPU), two runs
  for each size. The host fixed the batch to 1 with `onnx_convert.batch.specialize_batch`.

## Result

| Check | `rtmpose-halpe26` (7 sizes) | `dwpose-wholebody133-ubody` (5 sizes) |
|---|---|---|
| Strict load: no missing, unexpected or wrong-shape key | pass, all sizes | pass, all sizes |
| Two exports with equal graph SHA-256 | equal, all sizes | equal, all sizes |
| Backbone `init_cfg` files in the container (138,620 files scanned) and in the torch hub | absent (7 names) | absent (4 names) |
| Negative control: `init_weights()` with no network | fails for all | fails for all |
| Container network | none (`lo` only; DNS and HTTPS fail) | none |
| Config and checkpoint pairs equal the upstream metafile or README of the image clone | yes | yes |
| Contract of the b1 file; keypoint count 26 or 133 | valid; matches | valid; matches |

Thus the export reads no backbone checkpoint, and the configs pair each checkpoint correctly. The
`m-384` config keeps `petrel` in `backend_args`. The export does not read `backend_args`: mmdeploy
`PoseDetection.create_input` reads the image with `mmcv.imread`, so `LoadImage` uses no file backend.

## Limits

- The checks ran in the published image with a weights mount, not in a scratch image built from the
  manifest (plan step 2.2 (a)).
- Only batch 1 and fp32. The real export must check fp16 and the batches 2 and 3.
- The interim files are only for the sidecar parity runs of [0053](0053-pose-sidecar-parity-runs.md).
  Do not publish them.

## Not repeated

- Do not add the backbone `init_cfg` checkpoints to the manifest. The export does not read them.
