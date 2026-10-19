_base_ = [
    '/root/workspace/mmdeploy/configs/mmdet/_base_/base_static.py',
]
post_processing = dict(
    max_output_boxes_per_class=100000,
    pre_top_k=-1)
onnx_config = dict(
    input_shape=(1280, 1280),
    dynamic_axes={
        'input': {0: 'batch_size'},
        'dets': {0: 'batch_size'},
        'labels': {0: 'batch_size'},
    })
