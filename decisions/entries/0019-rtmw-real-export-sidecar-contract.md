# 0019 — Real RTMW export confirms the sidecar tensor contract

**Status:** evidence, 2026-10-21; used by [5MH4](5MH4-pose-family-contracts.md), 2026-11-04 (main) · **Artifact:** `rtmw-wholebody-m_b1_fp32.onnx`

## Decision

The current sidecar spec can describe the exported RTMW M 256x192 graph. The generated
sidecar declares RGB ImageNet preprocessing, `affine_person_crop`, top-down single-person
pose, and the 133 COCO-WholeBody keypoints with SIMCC x/y outputs. This is a real export,
not only a synthetic graph used by sidecar unit tests.

## Evidence

Exported with:

```text
uv run python -m exporter.export_all --pose --sizes=m --batch=1 --fp32 \
  --skip-validation --no-build --use-image-weights
```

The export used the registry's upstream RTMW M config and checkpoint. ONNX checker passed.
The graph declares:

| Tensor | Shape |
|---|---|
| input | `[1, 3, 256, 192]` |
| `simcc_x` | `[1, symbolic, 384]` |
| `simcc_y` | `[1, symbolic, 512]` |

An ONNX Runtime smoke inference produced `simcc_x (1, 133, 384)` and
`simcc_y (1, 133, 512)`, both `float32`. The host CUDA provider could not initialize
because `cublasLt64_13.dll` was unavailable, so this smoke inference ran on CPU; it was not
a GPU evaluation.

The generated `rtmw-wholebody.yaml` declares `input.shape: [-1, 3, 256, 192]`,
`target_size: [256, 192]`, `simcc_x`/`simcc_y`, and `keypoint_count: 133`. It omits the
family-level SimCC `shape`, as the spec prescribes because bin counts are size-dependent
and read from the output tensors. The crop policy omits `pad_value`, whose spec default is
zero.

## Scope

This verifies one real model size and precision, including its graph's concrete input
dimensions and runtime output dimensions. COCO/AP validation was skipped; RTMW ONNX
host-side evaluation remains unimplemented ([0010](0010-validation-split.md)). It does not
verify RTMW3D or other RTMW variants.
