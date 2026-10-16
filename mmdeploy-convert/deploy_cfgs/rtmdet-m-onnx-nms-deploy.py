# ONNX export for RTMDet-m person detector with standard in-graph ONNX NMS.

_base_ = [
    '/root/workspace/mmdeploy/configs/mmdet/_base_/base_static.py',
]

backend_config = dict(type='onnxruntime')

post_processing = dict(
    score_threshold=0.05,
    iou_threshold=0.6,
    pre_top_k=1000,
    keep_top_k=100,
    max_output_boxes_per_class=200,
)

onnx_config = dict(
    input_shape=(640, 640),
    save_file='rtmdet_m_640-8xb32_coco-person.onnx',
    dynamic_axes={
        'input': {0: 'batch'},
        'dets': {0: 'batch', 1: 'num_boxes'},
        'labels': {0: 'batch', 1: 'num_boxes'},
    })
