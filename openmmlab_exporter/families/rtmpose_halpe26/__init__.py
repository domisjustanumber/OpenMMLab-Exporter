"""Plain values of the family ``rtmpose-halpe26`` (source: ADR-4Y72)."""

from openmmlab_exporter.families.rtmpose_coco17_body7 import FP16_NODE_BLOCK_LIST  # noqa: F401

MODEL_ID = "rtmpose-halpe26"
# The sidecar folder under the export root (storage layout of the spec).
FOLDER = "detectors/keypoint_detectors/rtmpose/halpe26"
GRAPH_CHANGES = {}
# As in rtmpose-coco17-body7 (ADR-CQ20 item 2).
FP16_SIZE_BLOCK_LIST = {
    "t": ["/backbone/stage1/stage1.1/blocks/blocks.0/conv1/activate/Sigmoid"],
    "x": ["/backbone/stage2/stage2.1/blocks/blocks.0/conv1/activate/Sigmoid"],
}
OUTPUTS = ["simcc_x", "simcc_y"]
LIBRARY = {"name": "mmpose", "version": "1.3.2", "commit": "5408bc76f5b848cf925a0d1857899011d8c5b497", "tag": "v1.3.2"}
SIZES = {
    "t": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-t_8xb1024-700e_body8-halpe26-256x192.py",
        "checkpoint": "rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192-6020f8a6_20230605.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192-6020f8a6_20230605.pth",
        "sha256": "6020f8a6746639c0144eb979df0be0baa707af428d0e20a2db8991cf7452e5d6",
    },
    "s": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-s_8xb1024-700e_body8-halpe26-256x192.py",
        "checkpoint": "rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.pth",
        "sha256": "7f1341650e9360d737dc7cb29193296625f2e93f9fba40850b13407b0d1e817c",
    },
    "m-256": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-256x192.py",
        "checkpoint": "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.pth",
        "sha256": "4d3e73ddd31222b7b0db36caeda396af1d7630c3b5a60451bdfa99a79e8dbb90",
    },
    "l-256": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb512-700e_body8-halpe26-256x192.py",
        "checkpoint": "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605.pth",
        "sha256": "2abb7558f5bf2e7684f8d1a44bc3a515af52bd60e3b91410aa9684947b5c2a80",
    },
    "m-384": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb512-700e_body8-halpe26-384x288.py",
        "checkpoint": "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605.pth",
        "sha256": "89e6428b38901b5003d0f753619e94d269999e1f5a922349f9068430387863f2",
    },
    "l-384": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb512-700e_body8-halpe26-384x288.py",
        "checkpoint": "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605.pth",
        "sha256": "734182ce2409ba84e96ea2a6361aedb0eb40722f7ab52bb69331c73477d6a650",
    },
    "x": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-x_8xb256-700e_body8-halpe26-384x288.py",
        "checkpoint": "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth",
        "sha256": "7fb6e239601082a06ca8442feb7a9774b8d77a1c37911b2ad0f27c1e84be4d21",
    },
}
