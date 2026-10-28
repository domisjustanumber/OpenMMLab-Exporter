# ONNX Model Sources

This document lists all ONNX models that skellytracker downloads at runtime, along with their source URLs. Most downloads are handled by `skellytracker/utilities/gpu_utils/model_registry.py`.

## OpenMMLab CDN (`.zip` archives)

Each `.zip` contains an extracted `.onnx` file and optional config. Downloaded via `_resolve_from_url()` in `model_registry.py`.

| Key | Source URL |
|-----|------------|
| `rtmo-s` | `https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip` |
| `rtmo-m` | `https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip` |
| `rtmo-l` | `https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip` |
| `rtmpose-hand` | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip` |
| `rtmpose-face` | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-face6_pt-in1k_120e-256x256-72a37400_20230529.zip` |
| `yolox-tiny` | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip` |
| `yolox-m` | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip` |
| `rtmpose-s` | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip` |
| `rtmpose-m` | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip` |
| `rtmw-l-m_256x192` | `https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip` |
| `rtmw-x-l_256x192` | `https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip` |
| `rtmw-x-l_384x288` | `https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip` |

The skellytracker keys `yolox-tiny` and `yolox-m` are the `onnx_sdk` graphs of the exporter sizes `yolox-person-t` and `yolox-person-m` (decision 0058). The exporter artifacts are not direct replacements: the output names differ, the batch is static, and the graph has no NMS. See `yolox_person/README.md`.

## Direct `.onnx` files

Downloaded directly (no zip extraction) via `_resolve_from_url()`.

| Key | Source URL |
|-----|------------|
| `mediapipe-hand-landmark` | `https://raw.githubusercontent.com/PINTO0309/hand-gesture-recognition-using-onnx/main/model/hand_landmark/hand_landmark_sparse_Nx3x224x224.onnx` |
| `mediapipe-pose-landmark` | `https://huggingface.co/opencv/pose_estimation_mediapipe/resolve/main/pose_estimation_mediapipe_2023mar.onnx` |
| `mediapipe-palm-detector` | `https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx` |
| `mediapipe-face-detector-short` | `https://huggingface.co/qualcomm/MediaPipe-Face-Detection/resolve/main/MediaPipeFaceDetector.onnx` |
| `mediapipe-face-landmark` | `https://huggingface.co/qualcomm/MediaPipe-Face-Detection/resolve/main/MediaPipeFaceLandmarkDetector.onnx` |

## Usage in trackers

| Tracker | Models |
|---------|--------|
| **CompositeGPU** | `rtmo-m` (body), `mediapipe-hand-landmark` (hands), `rtmpose-face` (face) |
| **RTMPose** | `yolox-tiny` or `yolox-m` (detector), `rtmw-*` or `rtmpose-*` (pose) |
| **MediaPipe (ONNX path)** | `mediapipe-pose-landmark`, `mediapipe-palm-detector`, `mediapipe-face-detector-short`, `mediapipe-face-landmark` |

## Cache location

Downloaded models are cached under `~/.cache/skellytracker/models/`. HuggingFace-sourced models also cache under `~/.cache/huggingface/`.

## Non-ONNX models

Other models used by the project but not in ONNX format:

- **MediaPipe `.task` models** — downloaded from `https://storage.googleapis.com/mediapipe-models/` (see `mediapipe_model_manager.py`)
- **ViT/YOLO PyTorch `.pt` checkpoints** — downloaded via `huggingface_hub` from `JunkyByte/easy_ViTPose` and `ultralytics/YOLOv8` (see `vitpose_detector.py`)
