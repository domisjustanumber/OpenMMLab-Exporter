# DG2G — The opset 17 rtmw-wholebody133 artifacts run fully on the GPU EPs and pass parity

**Status:** evidence, 2026-11-12 (the request of the skellytracker hardware and EP session).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

This entry records a measurement. It is the evidence of version 4 of the bundle
`model-rtmw-wholebody133@openmmlab-exporter`: the 40 artifacts at opset 17
([ADR-69KK](69KK-rtmw-opset-17.md)) and the sidecar with `source.version: 0.2.0`
([ADR-457V](457V-package-version-0-2-0.md)). No artifact puts a node on the CPU EP of the CUDA or
the TensorRT RTX plugin. Parity passes each gate, and each value of its summary equals the run of
[ADR-P94S](P94S-vocabulary-parity-runs.md) on the opset 11 artifacts.

## Evidence

- Export: `uv run python export_all.py --models "rtmw-wholebody133-*" --batch 1,2,3,6` at commit
  `402a630`, in the image `df-dcab32049439`. 40 artifacts (5 sizes, batches 1, 2, 3 and 6, fp32 and
  fp16), each at opset 17. The changed deploy config changed the raw export key, so no `--force` was
  necessary.
- Hand-over: `--handover` at commit `d1b6fb2`. The batch check gives `converts` (30 tuples). Each
  vector run passes, as in version 3. The draft sidecar (SHA-256 prefix `5a0919af`) differs from the
  draft of version 3 only in `source.version` and the 10 b3 `sha256` values.
- Placement: [`rtmw_ep_placement.py`](../scripts/rtmw_ep_placement.py) at commit `d1b6fb2`, with no
  tracked change, `onnxruntime` 1.31.0, on an RTX 3070.
  - `onnxruntime-ep-cuda13` 0.3.0 (EP `CUDAExecutionProvider`): 40 of 40 files pass, 0 CPU nodes.
    The node count of each file: m 394 (fp32) and 401 (fp16), l-256 and l-384 453 and 460, x-256
    and x-384 512 and 519, at each batch. Results SHA-256 prefix `7c079a68`.
  - `onnxruntime-ep-nv-tensorrt-rtx-cu13` 0.5.0: 40 of 40 files pass, 0 CPU nodes, the same counts.
    Results SHA-256 prefix `581821fd`.
  - Before the change, the CUDA plugin put the 3 `Clip` nodes of each fp16 file on the CPU EP
    ([ADR-69KK](69KK-rtmw-opset-17.md)).
- Parity: the decided script [`rtmw_parity_vocabulary.py`](../scripts/rtmw_parity_vocabulary.py)
  and its worker, unchanged, with `--out` set to a new folder, at commit `d1b6fb2`
  (2026-11-12T20:04:52Z, 40 s), with no tracked change. `gates_pass`, `controls_all_fail`,
  `all_pass` and `scripts_committed_unchanged` are true. G6 passes on the new batch report (SHA-256
  prefix `36204d2f`). Each value of the summary equals the run of ADR-P94S: for example, the G3
  maximum is 4.7e-3 (m fp32) to 0.45 (x-384 fp16), with the same digits. Results SHA-256 prefix
  `1055e980`.
- The result files are in the local hand-over folder, which git ignores.

## Not repeated

- The opset change does not change the outputs: the parity summary is equal to the last digit.
  It is not necessary to look for a numeric cause of a later difference in the opset.
