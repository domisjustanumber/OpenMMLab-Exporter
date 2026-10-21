"""Build dense (NMS-cut) test variants the way the exporter pipeline would.

dynamic fp32 graph (build/dynamic cache) -> cut NMS tail -> specialize batch -> fp16 (repo quantize).
usage: make_variants.py <out_dir>   (run from the repo root with the project venv)
"""

import subprocess
import sys
from pathlib import Path

from exporter import export_onnx, quantize

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
cut_script = Path(__file__).with_name("cut_nms_prototype.py")
dynamic = Path("build/dynamic")
IMAGE = "4047fecb9ebf"  # current openmmlab-exporter image, part of the cache stem

VARIANTS = {
    "rtmdet-tiny": [("fp32", 1), ("fp16", 1), ("fp32", 2)],
    "rtmdet-xlarge": [("fp16", 1), ("fp16", 2)],
    "rtmdet-person-medium": [("fp16", 1), ("fp16", 4)],
}

for model_id, wanted in VARIANTS.items():
    (src,) = dynamic.glob(f"{model_id}_*_{IMAGE}_fp32_dynamic.onnx")
    dense_dynamic = out_dir / f"{model_id}_dense_fp32_dynamic.onnx"
    subprocess.run([sys.executable, str(cut_script), str(src), str(dense_dynamic)], check=True)
    for precision, batch in wanted:
        fp32_path = out_dir / f"{model_id}_b{batch}_fp32_dense.onnx"
        if not fp32_path.is_file():
            export_onnx.specialize_batch(dense_dynamic, fp32_path, batch)
        if precision == "fp16":
            quantize.export_fp16(fp32_path, out_dir / f"{model_id}_b{batch}_fp16_dense.onnx")
        print("VARIANT", model_id, precision, batch)
