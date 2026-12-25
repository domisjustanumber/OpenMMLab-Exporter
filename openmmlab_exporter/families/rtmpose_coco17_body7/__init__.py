"""Plain values of the family ``rtmpose-coco17-body7``."""

MODEL_ID = "rtmpose-coco17-body7"
# The sidecar folder under the export root (storage layout of the spec).
FOLDER = "detectors/keypoint_detectors/rtmpose/coco17"
GRAPH_CHANGES = {}
OUTPUTS = ["simcc_x", "simcc_y"]
LIBRARY = {"name": "mmpose", "version": "1.3.2", "commit": "5408bc76f5b848cf925a0d1857899011d8c5b497", "tag": "v1.3.2"}
SIZES = {
    "t": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-t_8xb256-420e_body8-256x192.py",
        "checkpoint": "rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.pth",
    },
    "s": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-s_8xb256-420e_body8-256x192.py",
        "checkpoint": "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.pth",
    },
    "m-256": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py",
        "checkpoint": "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth",
    },
    "l-256": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb256-420e_body8-256x192.py",
        "checkpoint": "rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.pth",
    },
    "m-384": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-384x288.py",
        "checkpoint": "rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.pth",
    },
    "l-384": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb256-420e_body8-384x288.py",
        "checkpoint": "rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.pth",
    },
    "x": {
        "config": "projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-x_8xb256-700e_coco-384x288.py",
        "checkpoint": "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.pth",
    },
}
