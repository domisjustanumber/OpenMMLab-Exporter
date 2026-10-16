# ONNX export for RTMDet-m person detector without in-graph NMS filtering.
# Matches detection_onnxruntime_dynamic-640x640.py used by the main convert pipeline.

_base_ = [
    '/root/workspace/mmdeploy/configs/mmdet/_base_/base_static.py',
]

backend_config = dict(type='onnxruntime')

post_processing = dict(
    max_output_boxes_per_class=100000,
    pre_top_k=-1)

onnx_config = dict(
    input_shape=(640, 640),
    save_file='rtmdet_m_640-8xb32_coco-person_no-nms.onnx',
    dynamic_axes={
        'input': {0: 'batch'},
        'dets': {0: 'batch', 1: 'num_boxes'},
        'labels': {0: 'batch', 1: 'num_boxes'},
    })
