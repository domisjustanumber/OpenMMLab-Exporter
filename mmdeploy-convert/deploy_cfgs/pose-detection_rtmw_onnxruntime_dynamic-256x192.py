_base_ = [
    '/root/workspace/mmdeploy/configs/mmpose/pose-detection_static.py',
]
onnx_config = dict(
    opset_version=17,
    input_shape=[192, 256],
    output_names=['simcc_x', 'simcc_y'],
    dynamic_axes={
        'input': {0: 'batch_size'},
        'simcc_x': {0: 'batch_size'},
        'simcc_y': {0: 'batch_size'},
    })
