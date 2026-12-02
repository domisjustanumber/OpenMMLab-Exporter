"""Trial export in the container (Python 3.8). CPU only. Writes /trial/out/ (ADR-A6P2).

Run from a copy in temp/trial/ (git ignores it), with the checkpoints in temp/trial/pth/:
    docker run --rm --shm-size 2g -v <repo>/temp/trial:/trial openmmlab-exporter-trial:local python3 /trial/export_trial.py
"""
import json
import sys

import numpy as np
import onnx
import torch
from mmengine.dataset import Compose, pseudo_collate
from mmengine.runner import load_checkpoint

OUT = "/trial/out"
MMPOSE = "/root/workspace/mmpose"
IMAGES = [MMPOSE + "/tests/data/coco/" + n for n in ("000000000785.jpg", "000000040083.jpg", "000000196141.jpg")]
OPSET = 17
record = {"torch": torch.__version__, "onnx": onnx.__version__, "python": sys.version.split()[0]}


def strict_load(model, ckpt):
    # strict=True raises on a missing or an unexpected key.
    load_checkpoint(model, ckpt, map_location="cpu", strict=True)
    model.eval()


def export(net, x, path, outputs):
    torch.onnx.export(
        net, x, path, opset_version=OPSET, input_names=["input"], output_names=outputs,
        dynamic_axes={n: {0: "batch"} for n in ["input"] + outputs}, do_constant_folding=True,
    )
    m = onnx.load(path)
    onnx.checker.check_model(m)
    return {"ir_version": m.ir_version, "ops": sorted({n.op_type for n in m.graph.node})}


def pose():
    import mmpose
    from mmpose.apis import init_model
    record["mmpose"] = mmpose.__version__
    cfg = MMPOSE + "/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py"
    model = init_model(cfg, None, device="cpu")
    strict_load(model, "/trial/pth/rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth")
    pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)
    items = []
    for img in IMAGES:
        import cv2
        h, w = cv2.imread(img).shape[:2]
        info = dict(img_path=img, bbox=np.array([[0, 0, w, h]], dtype=np.float32), bbox_score=np.ones(1, np.float32))
        info.update(model.dataset_meta)
        items.append(pipeline(info))
    x = model.data_preprocessor(pseudo_collate(items), False)["inputs"]

    class Net(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, t):
            return self.m.head(self.m.extract_feat(t))

    net = Net(model).eval()
    with torch.no_grad():
        sx, sy = net(x)
    np.save(OUT + "/rtmw_input.npy", x.numpy())
    np.save(OUT + "/rtmw_simcc_x.npy", sx.numpy())
    np.save(OUT + "/rtmw_simcc_y.npy", sy.numpy())
    record["rtmw"] = export(net, x, OUT + "/rtmw.onnx", ["simcc_x", "simcc_y"])
    record["rtmw"]["input_shape"] = list(x.shape)


def detector():
    import mmdet
    from mmdet.apis import init_detector
    from mmdet.utils import get_test_pipeline_cfg
    record["mmdet"] = mmdet.__version__
    cfg = MMPOSE + "/projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py"
    model = init_detector(cfg, None, device="cpu")
    strict_load(model, "/trial/pth/yolox_m_8xb8-300e_humanart-c2c7a14a.pth")
    pipeline = Compose(get_test_pipeline_cfg(model.cfg))
    items = [pipeline(dict(img_path=img, img_id=i)) for i, img in enumerate(IMAGES)]
    x = model.data_preprocessor(pseudo_collate(items), False)["inputs"]

    class Net(torch.nn.Module):
        """Box decode and scores of YOLOXHead.predict_by_feat, before the NMS."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, t):
            h = self.m.bbox_head
            cls, reg, obj = h(self.m.extract_feat(t))
            n = t.shape[0]
            priors = torch.cat(h.prior_generator.grid_priors(
                [c.shape[2:] for c in cls], dtype=t.dtype, device=t.device, with_stride=True))
            fc = torch.cat([c.permute(0, 2, 3, 1).reshape(n, -1, h.cls_out_channels) for c in cls], 1).sigmoid()
            fr = torch.cat([r.permute(0, 2, 3, 1).reshape(n, -1, 4) for r in reg], 1)
            fo = torch.cat([o.permute(0, 2, 3, 1).reshape(n, -1) for o in obj], 1).sigmoid()
            return h._bbox_decode(priors, fr), fc * fo.unsqueeze(-1)

    net = Net(model).eval()
    with torch.no_grad():
        boxes, scores = net(x)
    np.save(OUT + "/yolox_input.npy", x.numpy())
    np.save(OUT + "/yolox_boxes.npy", boxes.numpy())
    np.save(OUT + "/yolox_scores.npy", scores.numpy())
    record["yolox"] = export(net, x, OUT + "/yolox.onnx", ["boxes", "scores"])
    record["yolox"]["input_shape"] = list(x.shape)


if __name__ == "__main__":
    pose()
    detector()
    with open(OUT + "/record.json", "w") as f:
        json.dump(record, f, indent=2)
    print(json.dumps(record, indent=2))
