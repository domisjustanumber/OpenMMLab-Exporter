# 58GP — The plugin has ONNX Runtime, and the exporter does not

**Status:** accepted, 2026-12-30 (user).

## Decision

1. `plugin/pyproject.toml` has `onnxruntime==1.30.0`. It is an exception to the rule "Do not add `onnxruntime`" in
   [`AGENTS.md`](../../AGENTS.md#4-project-rules). The rule stays for the exporter environment.
2. The plugin uses it only for the comparison of [ADR-QJM4](QJM4-the-converter-plugin.md) item 9, on the CPU.
3. `plugin/pyproject.toml` overrides `protobuf` with `==3.20.3`.

## Reason

The plugin has its own environment, and skellytracker is not in it. So nothing else brings ONNX Runtime there.

ONNX Runtime 1.30.0 asks for `protobuf>=4.25.8`, and `onnx` 1.13.1 asks for `protobuf<4`. In the wheel, only the
folders `backend`, `quantization`, `tools` and `transformers` import `protobuf` or `onnx`. An `InferenceSession` does
not use them. Another `onnx` version can change the files, so the plugin keeps the version of the export environment.

## Evidence

On Windows, after a new install from `plugin/uv.lock`, the 6 imports of ADR-QJM4 passed in the test host of
`freemocap-plugin`. The comparison refused a file after a change of 1% in the weights of one layer.

## Alternatives rejected

- No comparison in the plugin: a bad conversion then goes to the user with no message.
