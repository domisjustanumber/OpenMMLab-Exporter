# Evidence scripts

The one-off scripts that produced the measurements in the decision log, kept so each result
can be checked or reproduced. They are **not** part of the exporter and are not tested. They ran
on 2026-10-20 (Windows, RTX 3070, exporter image `4047fecb9ebf`) against the COCO val2017 cache.

Most host-side scripts ran in an isolated uv environment, before `onnxruntime-gpu` and CUDA
torch became project dependencies:

```text
uv run --no-project --python 3.14 --with "onnxruntime-gpu[cuda,cudnn]" --with opencv-python-headless \
    --with pycocotools --with numpy --with torch --with torchvision python <script> ...
```

They should now also run in the project environment (`uv run python <script>`).

| Script | Used for | Runs |
|---|---|---|
| `gt_scorer_check.py` | Scorer gives AP 1.000 on ground-truth predictions ([0001](../0001-coco-scorer-category-mapping.md)) | in the container, repo at `/repo`, COCO at `/repo/coco_cache` |
| `run_baselines.py` | PyTorch baselines through `validation.get_or_create_source_baseline` ([0002](../0002-published-ap-gate.md)) | host, project env |
| `color_order.py` | Resolved `data_preprocessor` channel order ([0004](../0004-channel-order-per-family.md)) | in the container |
| `onnx_coco_eval.py` | AP of the old capped graphs (`dets` + `labels`) ([0008](../0008-cut-nms-tail.md)) | host GPU |
| `cut_nms_prototype.py` | Prototype NMS cut. Unlike `exporter/nms_cut.py`, it emits `scores [N, A, C]` for both families | host |
| `onnx_coco_eval_dense.py` | AP of prototype dense graphs; decode modes `mmdet`, `spec_multilabel`, `spec_single`; batching ([0008](../0008-cut-nms-tail.md), [0009](../0009-detector-output-layout-and-decode.md), [0013](../0013-fp16-and-batch-parity.md)) | host GPU |
| `make_variants.py` | Built the dense fp16 and batch variants in pipeline order ([0013](../0013-fp16-and-batch-parity.md)). Hardcodes the image id in the cache stem | host, project env, repo root |
| `bench_capped_vs_dense.py` | Inference and decode timing, capped vs dense ([0008](../0008-cut-nms-tail.md)) | host GPU |
| `ort_placement.py` | onnxruntime CUDA profile: per-op time and provider placement ([0008](../0008-cut-nms-tail.md)) | host GPU |
| `bench_ingraph_nms.py` | In-graph NMS at fixed thresholds vs dense + host decode ([0016](../0016-ingraph-nms-at-runtime-thresholds.md)); run on the real exported artifacts | host, project env, repo root |
| `compare_variants.py`, `batch_tf32_check.py` | Output agreement across batch and precision; TF32 isolation ([0012](../0012-tf32-left-on.md)) | host GPU / CPU |
| `rtmo_sidecar_probe.py` | RTMO graph shapes, candidate-sidecar checks and `BottomupResize` vs spec letterbox/`fit` ([0020](../0020-rtmo-sidecar-contract.md)) | in the container, repo at `/repo`, COCO images mounted |

Command-line arguments are documented in each script's docstring. Paths passed at the time
pointed at a temporary scratch directory, and the dense scripts expect the prototype's output
names (`boxes`, `scores`).
