_base_ = [
    '/root/workspace/mmdeploy/configs/mmdet/_base_/base_static.py',
]
onnx_config = dict(
    input_shape=(640, 640),
    dynamic_axes={
        'input': {0: 'batch_size'},
        'dets': {0: 'batch_size'},
        'labels': {0: 'batch_size'},
    })
