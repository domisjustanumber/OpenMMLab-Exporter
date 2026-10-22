_base_ = [
    '/root/workspace/mmdeploy/configs/mmpose/pose-detection_rtmo_onnxruntime_dynamic.py',
]
onnx_config = dict(input_shape=(640, 640))
