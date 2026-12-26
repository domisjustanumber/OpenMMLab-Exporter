"""Plain values of the family ``rtmpose-coco17-body7`` (source: ADR-4Y72)."""

MODEL_ID = "rtmpose-coco17-body7"
# The sidecar folder under the export root (storage layout of the spec).
FOLDER = "detectors/keypoint_detectors/rtmpose/coco17"
GRAPH_CHANGES = {}
# The two ScaleNorm layers sum squares, and the sum passes the fp16 limit in most sizes (ADR-CQ20 item 2).
FP16_NODE_BLOCK_LIST = [f"/head/{layer}/{op}" for layer in ("mlp/mlp.0", "gau/ln") for op in ("Pow", "ReduceSum", "Pow_1")]
# On the CUDA EP, the fp16 error of this node moves the confidence more than score-map-fit-v1 allows (ADR-CQ20 item 2).
FP16_SIZE_BLOCK_LIST = {"t": ["/backbone/stage1/stage1.1/blocks/blocks.0/conv1/activate/Sigmoid"]}
OUTPUTS = ["simcc_x", "simcc_y"]
LIBRARY = {"name": "mmpose", "version": "1.3.2", "commit": "5408bc76f5b848cf925a0d1857899011d8c5b497", "tag": "v1.3.2"}
SIZES = {
    "t": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-t_8xb256-420e_body8-256x192.py",
        "checkpoint": "rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.pth",
        "sha256": "026a1439c5695f74f2e6e744427fc8190b57d630923eb772c1e9b4409a036f2f",
    },
    "s": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-s_8xb256-420e_body8-256x192.py",
        "checkpoint": "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.pth",
        "sha256": "acd4a1efd8f01669cadd699ce0cceeebfc0f57a008074858e0d3063110c73c94",
    },
    "m-256": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-256x192.py",
        "checkpoint": "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth",
        "sha256": "e48f03d0cfe1285ee8b6d3457ac3ce33a4594a92b080053ab1ec4a7e300975f2",
    },
    "l-256": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb256-420e_body8-256x192.py",
        "checkpoint": "rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.pth",
        "sha256": "4dba18fc4632f9a2abe11469c31b626311b7cc266170e21008d7c5bd2933e414",
    },
    "m-384": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-m_8xb256-420e_body8-384x288.py",
        "checkpoint": "rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.pth",
        "sha256": "65e718c4ccb6af9b7b62168e2a63b6450a060192b3b04b5706d3c7b466245be3",
    },
    "l-384": {
        "config": "configs/body_2d_keypoint/rtmpose/body8/rtmpose-l_8xb256-420e_body8-384x288.py",
        "checkpoint": "rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.pth",
        "sha256": "3f5a14373b1937149765719f02a3033ad904782baf022e83559a077273e3c584",
    },
    "x": {
        "config": "projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-x_8xb256-700e_coco-384x288.py",
        "checkpoint": "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.pth",
        "sha256": "71d7b7e957646a52c504bdaff511dfa37813f99b7725378c5530ba6eeaaab200",
    },
}
