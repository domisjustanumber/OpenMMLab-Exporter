"""The upstream side of the parity run, in the export container (Python 3.8; ADR-0XHV).

    python3 /repo/decisions/scripts/parity_upstream.py <work folder> infer
    python3 /repo/decisions/scripts/parity_upstream.py <work folder> decode <precision> ...

``parity_reference.py`` calls this script. It reads ``<work>/items.json`` and the host frames
``<work>/frames/<key>.npy`` (uint8, BGR, (H, W, 3)), so both sides use the same pixels. For each item
it writes to ``<work>/upstream.npz``: the tensor of the upstream preprocessing, the raw outputs of the
upstream model on that tensor (the export wrapper of the adapter), and the final outputs of the
upstream library. ``yolox-person``: mmdet test pipeline and ``model.predict``, all rows. 
``rtmw-wholebody133``: mmpose top-down pipeline and ``model.predict`` with ``flip_test=False`` (the
flip test is out of scope, ADR-R6J9 of skellyspecs).

``decode`` measures the export error of ``yolox-person`` in the final boxes: it reads the ONNX
outputs on the upstream tensors (``<work>/onnx_<precision>.npz``) and gives them to the upstream
decode of ``YOLOXHead.predict_by_feat``: the score filter of yolox_head.py L308-L314 and
``_bbox_post_process`` (rescale and ``batched_nms``). It writes ``<work>/decoded_<precision>.npz``.
"""
import json
import sys

import cv2
import numpy as np
import torch
from mmengine.dataset import Compose, pseudo_collate

sys.path.insert(0, "/repo")
from openmmlab_exporter.families.rtmw_wholebody133 import model as rtmw_model  # noqa: E402
from openmmlab_exporter.families.yolox_person import model as yolox_model  # noqa: E402

work, mode = sys.argv[1], sys.argv[2]
items = json.load(open(work + "/items.json"))
out = {}
torch.set_grad_enabled(False)

if mode == "decode":
    from mmengine.structures import InstanceData

    net, _ = yolox_model.build(items["yolox_size"])
    head = net.model.bbox_head
    scale_factors = np.load(work + "/upstream.npz")
    for precision in sys.argv[3:]:
        onnx_out, decoded = np.load(work + "/onnx_" + precision + ".npz"), {}
        for item in items["yolox"]:
            k = "y/" + item["key"] + "/"
            boxes, scores = torch.from_numpy(onnx_out[k + "boxes"]), torch.from_numpy(onnx_out[k + "scores"])
            valid = scores >= head.test_cfg.score_thr  # yolox_head.py L308-L309; every kept row has the label person (0)
            results = InstanceData(bboxes=boxes[valid], scores=scores[valid], labels=torch.zeros(int(valid.sum()), dtype=torch.long))
            meta = {"scale_factor": tuple(scale_factors[k + "scale_factor"].tolist())}
            results = head._bbox_post_process(results, head.test_cfg, rescale=True, with_nms=True, img_meta=meta)
            decoded[k + "final_boxes"] = results.bboxes.numpy().astype(np.float32)
            decoded[k + "final_scores"] = results.scores.numpy().astype(np.float32)
        np.savez(work + "/decoded_" + precision + ".npz", **decoded)
    sys.exit(0)


def frame(key):
    return np.load(work + "/frames/" + key + ".npy")


# yolox-person
net, _ = yolox_model.build(items["yolox_size"])
detector = net.model
cfg = detector.cfg.copy()
cfg.test_dataloader.dataset.pipeline[0].type = "mmdet.LoadImageFromNDArray"
pipeline = Compose(cfg.test_dataloader.dataset.pipeline)
for item in items["yolox"]:
    data = pipeline(dict(img=frame(item["frame"]), img_id=0))
    batch = detector.data_preprocessor({"inputs": [data["inputs"]], "data_samples": [data["data_samples"]]}, False)
    result = detector(**batch, mode="predict")[0].pred_instances
    boxes, scores = net(batch["inputs"])
    k = "y/" + item["key"] + "/"
    out[k + "tensor"] = batch["inputs"][0].numpy().astype(np.float32)
    out[k + "raw_boxes"], out[k + "raw_scores"] = boxes[0].numpy(), scores[0].numpy()
    out[k + "final_boxes"] = result.bboxes.numpy().astype(np.float32)
    out[k + "final_scores"] = result.scores.numpy().astype(np.float32)
    out[k + "final_labels"] = result.labels.numpy().astype(np.int32)
    out[k + "scale_factor"] = np.array(data["data_samples"].metainfo["scale_factor"], np.float64)

# rtmw-wholebody133
net, _ = rtmw_model.build(items["rtmw_size"])
pose = net.model
pose.test_cfg["flip_test"] = False
pipeline = Compose(pose.cfg.test_dataloader.dataset.pipeline)
for item in items["rtmw"]:
    info = dict(img=frame(item["frame"]), bbox=np.array([item["box"]], np.float32), bbox_score=np.ones(1, np.float32))
    info.update(pose.dataset_meta)
    data = pipeline(info)
    batch = pose.data_preprocessor(pseudo_collate([data]), False)
    result = pose(**batch, mode="predict")[0].pred_instances
    simcc_x, simcc_y = net(batch["inputs"])
    k = "r/" + item["key"] + "/"
    out[k + "tensor"] = batch["inputs"][0].numpy().astype(np.float32)
    out[k + "raw_simcc_x"], out[k + "raw_simcc_y"] = simcc_x[0].numpy(), simcc_y[0].numpy()
    out[k + "final_keypoints"] = result.keypoints[0].astype(np.float32)
    out[k + "final_scores"] = result.keypoint_scores[0].astype(np.float32)
    # The crop of the upstream pipeline (uint8, BGR), and the crop of the package matrix with the OpenCV of this container.
    out[k + "crop_upstream"] = data["inputs"].numpy().transpose(1, 2, 0)
    size = tuple(pose.cfg.codec.input_size)
    out[k + "crop_package_matrix"] = cv2.warpAffine(frame(item["frame"]), np.array(item["matrix"]), size, flags=cv2.INTER_LINEAR)

np.savez(work + "/upstream.npz", **out)
print("items:", len(items["yolox"]), len(items["rtmw"]))
