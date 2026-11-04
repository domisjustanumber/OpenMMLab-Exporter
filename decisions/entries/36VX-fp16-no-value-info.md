# 36VX — fp16 artifacts carry no value_info

**Status:** accepted, 2026-11-04 (user).

## Decision

1. The last step of `onnx_convert.fp16` removes every `graph.value_info` entry, after the graph
   repairs, which read it. Graph inputs and outputs do not change
   ([Value info](../../onnx_convert/FP16_CONTRACT.md#value-info)).
2. `FP16_CONVERSION_VERSION` is 2. Each fp16 artifact holds it in `metadata_props`
   (`openmmlab_exporter.fp16_conversion_version`), and `FP16_CONVERSION_PARAMS` records it. An fp16
   of version 1 has no version.
3. A run that requests the fp16 converts again a published fp16 whose version is not the current
   version, from the published fp32 (`_published_is_stale` in `pipeline/orchestrator.py`). The fp32
   does not change. An fp32-only run does not convert it.
   Increase the version when a conversion step changes the fp16 bytes.

## Reason

`convert_float_to_float16` runs shape inference and writes 424 to 873 `value_info` entries. Two of
them are 1-D shape vectors of length 3. The skellytracker batch conversion (`static-batch-v1`)
rewrites dim 0 of such a vector from 3 to N, and its strict shape check (V3) then fails at a
`Concat`. So no family could get the verdict `converts` ([ADR-9JQK](9JQK-sidecar-spec-2-0-0-writers.md)).
The fp32 files have 0 to 3 entries and pass. A runtime infers the shapes again, so the
computation does not change.

## Consequences

- Every published fp16 changes its bytes and is converted again on its next fp16 run (host only,
  no container). For `rtmdet-person`, the new fp16 also gets new model reports.

## Evidence

`scripts/fp16_value_info_probe.py`, on the published b3 files of 2026-11-04:

- `batch` (skellytracker env, ORT 1.27.0, CPU): 13 fp16 models of `rtmdet-person` (2),
  `yolox-person` (6) and `rtmw-wholebody133` (5) fail V3 at every native batch on disk (b1, b2, and
  b4 where it exists). Without `value_info`, all pass with max abs diff 0.0 against the native file.
  All fp32 files pass as published.
- `parity` (repo env, ORT 1.31.0): 17 fp16 models (the 13 above and 4 RTMO) without `value_info`
  give bitwise-equal outputs against the published file on CPU and CUDA. `full_check` passes.
- `new` (the code of this entry): `yolox-person-n_b3` and `rtmdet-person-nano_b3`. The new fp16 has
  0 `value_info` entries and version 2. Nodes, initializers and graph I/O are equal to the published
  fp16, and the outputs are bitwise equal on CPU and CUDA. `static-batch-v1` of the new
  `yolox-person-n_b3_fp16` to b1, b2 and b4 passes with max abs diff 0 against the native files.

Separate finding, not caused by this change (`rtmo-load`): ORT 1.27.0 on CPU cannot load the
published RTMO fp16 files (`SimplifiedLayerNormFusion`, `InsertedPrecisionFreeCast`). They load
with the graph optimizations off, and the fp32 files load. ORT 1.31.0 loads them. It is parked,
because RTMO is a draft family.

## Alternatives rejected

- Keep `value_info` and remove only the shape vectors of length 3. Other entries can have the same
  problem at another batch, and a runtime does not need them.
- Ask skellytracker to remove `value_info` before its batch conversion. The defect is in our files,
  and each other reader of the files keeps it.
- Detect a stale fp16 by the presence of `value_info`. A version also covers later changes.

## Not repeated

- Do not remove `value_info` before the repairs: `_repair_input_consumers` and
  `_align_cast_output_types` read the declared types.
- Do not touch the fp32 files. They have almost no `value_info` and pass.
