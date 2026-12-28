"""The upstream side of the parity run, in the export container (Python 3.8).

    python3 -m openmmlab_exporter.parity.upstream detector|topdown|decode <frames folder> <work folder>

It reads ``<work>/items.json`` and the host frames ``<frames>/<key>.npy`` (uint8, BGR, (H, W, 3)), so both
sides use the same pixels. ``detector`` and ``topdown`` write ``<work>/upstream.npz``. It has for each item
the tensor of the upstream preprocessing, the raw outputs of the export wrapper on that tensor, and the
final outputs of the upstream library. ``detector`` is the mmdet test pipeline and ``model.predict``, all
rows. ``topdown`` is the mmpose top-down pipeline and ``model.predict`` with ``flip_test=False`` (the flip
test is out of scope, ADR-R6J9 of skellyspecs).

``decode`` measures the export error of a detector in the final boxes. It reads the ONNX outputs on the
upstream tensors (``<work>/onnx.npz``) and gives them to the upstream decode of
``YOLOXHead.predict_by_feat``: the score filter of yolox_head.py L308-L314 and ``_bbox_post_process``
(rescale and ``batched_nms``). It writes ``<work>/decoded.npz``.
"""

import importlib
import json
import sys

import cv2
import numpy as np
import torch
from mmengine.dataset import Compose, pseudo_collate
from mmengine.structures import InstanceData

from openmmlab_exporter.families import package_name


def detector(net, items, frame, work):
    model = net.model
    steps = model.cfg.copy().test_dataloader.dataset.pipeline
    steps[0].type = "mmdet.LoadImageFromNDArray"
    pipeline, out = Compose(steps), {}
    for item in items:
        data = pipeline(dict(img=frame(item), img_id=0))
        batch = model.data_preprocessor({"inputs": [data["inputs"]], "data_samples": [data["data_samples"]]}, False)
        result = model(**batch, mode="predict")[0].pred_instances
        boxes, scores = net(batch["inputs"])
        k = item["key"] + "/"
        out[k + "tensor"] = batch["inputs"][0].numpy().astype(np.float32)
        out[k + "raw_boxes"], out[k + "raw_scores"] = boxes[0].numpy(), scores[0].numpy()
        out[k + "final_boxes"] = result.bboxes.numpy().astype(np.float32)
        out[k + "final_scores"] = result.scores.numpy().astype(np.float32)
        out[k + "final_labels"] = result.labels.numpy().astype(np.int32)
        out[k + "scale_factor"] = np.array(data["data_samples"].metainfo["scale_factor"], np.float64)
    np.savez(work + "/upstream.npz", **out)


def topdown(net, items, frame, work):
    model = net.model
    model.test_cfg["flip_test"] = False
    pipeline, out = Compose(model.cfg.test_dataloader.dataset.pipeline), {}
    size = tuple(model.cfg.codec.input_size)
    for item in items:
        info = dict(img=frame(item), bbox=np.array([item["box"]], np.float32), bbox_score=np.ones(1, np.float32))
        info.update(model.dataset_meta)
        data = pipeline(info)
        batch = model.data_preprocessor(pseudo_collate([data]), False)
        result = model(**batch, mode="predict")[0].pred_instances
        simcc_x, simcc_y = net(batch["inputs"])
        k = item["key"] + "/"
        out[k + "tensor"] = batch["inputs"][0].numpy().astype(np.float32)
        out[k + "raw_simcc_x"], out[k + "raw_simcc_y"] = simcc_x[0].numpy(), simcc_y[0].numpy()
        out[k + "final_keypoints"] = result.keypoints[0].astype(np.float32)
        out[k + "final_scores"] = result.keypoint_scores[0].astype(np.float32)
        # The crop of the upstream pipeline (uint8, BGR), and the crop of the package matrix with the OpenCV of this container.
        out[k + "crop_upstream"] = data["inputs"].numpy().transpose(1, 2, 0)
        out[k + "crop_package_matrix"] = cv2.warpAffine(frame(item), np.array(item["matrix"]), size, flags=cv2.INTER_LINEAR)
    np.savez(work + "/upstream.npz", **out)


def decode(net, items, frame, work):
    head, onnx, up, out = net.model.bbox_head, np.load(work + "/onnx.npz"), np.load(work + "/upstream.npz"), {}
    for item in items:
        meta = {"scale_factor": tuple(up[item["key"] + "/scale_factor"].tolist())}
        for precision in ("fp32", "fp16"):
            k = precision + "/" + item["key"] + "/"
            boxes, scores = torch.from_numpy(onnx[k + "boxes"]), torch.from_numpy(onnx[k + "scores"])
            valid = scores >= head.test_cfg.score_thr  # yolox_head.py L308-L309; each kept row has the label person (0)
            rows = InstanceData(bboxes=boxes[valid], scores=scores[valid], labels=torch.zeros(int(valid.sum()), dtype=torch.long))
            rows = head._bbox_post_process(rows, head.test_cfg, rescale=True, with_nms=True, img_meta=meta)
            out[k + "final_boxes"] = rows.bboxes.numpy().astype(np.float32)
            out[k + "final_scores"] = rows.scores.numpy().astype(np.float32)
    np.savez(work + "/decoded.npz", **out)


if __name__ == "__main__":
    mode, frames, work = sys.argv[1:]
    torch.set_grad_enabled(False)
    with open(work + "/items.json") as file:
        job = json.load(file)
    net, _ = importlib.import_module(package_name(job["family"]) + ".model").build(job["size"])
    {"detector": detector, "topdown": topdown, "decode": decode}[mode](
        net, job["items"], lambda item: np.load(frames + "/" + item["frame"] + ".npy"), work)
