import sys
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort
ort.preload_dlls()
vdir, coco = Path(sys.argv[1]), Path(sys.argv[2])
MEAN = np.array([103.53, 116.28, 123.675], np.float32); STD = np.array([57.375, 57.12, 58.395], np.float32)
xs = []
for p in sorted((coco / "coco/images/val2017").glob("*.jpg"))[:40]:
    img = cv2.imread(str(p)); h, w = img.shape[:2]; s = 640 / max(h, w)
    nw, nh = int(w * s + .5), int(h * s + .5)
    c = np.full((640, 640, 3), 114, np.uint8); c[:nh, :nw] = cv2.resize(img, (nw, nh))
    xs.append(((c.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1))
def run(path, providers):
    s = ort.InferenceSession(str(path), providers=providers); b = s.get_inputs()[0].shape[0]
    outs = [s.run(None, {"input": np.stack(xs[i:i+b])}) for i in range(0, len(xs), b)]
    return np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])
for label, providers in [
    ("CUDA tf32=on ", [("CUDAExecutionProvider", {"use_tf32": 1})]),
    ("CUDA tf32=off", [("CUDAExecutionProvider", {"use_tf32": 0})]),
    ("CPU          ", ["CPUExecutionProvider"]),
]:
    b1, s1 = run(vdir / "rtmdet-tiny_b1_fp32_dense.onnx", providers)
    b2, s2 = run(vdir / "rtmdet-tiny_b2_fp32_dense.onnx", providers)
    conf = np.maximum(s1, s2).max(-1) > 0.3
    print(f"TF32CHECK {label} b2 vs b1: max|dscore|={np.abs(s1 - s2).max():.2e}  "
          f"max|dbox| (score>0.3)={np.abs(b1 - b2)[conf].max():.4f}px  "
          f"max|dbox| (all anchors)={np.abs(b1 - b2).max():.3f}px")
