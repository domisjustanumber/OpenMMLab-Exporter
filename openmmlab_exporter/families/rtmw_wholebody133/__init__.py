"""Plain values of the family ``rtmw-wholebody133`` (sources: ADR-00EC, ADR-4Y72)."""

MODEL_ID = "rtmw-wholebody133"
# The sidecar folder under the export root (storage layout of the spec).
FOLDER = "detectors/keypoint_detectors/rtmw/wholebody133"
# The graph review had no findings.
GRAPH_CHANGES = {}
OUTPUTS = ["simcc_x", "simcc_y"]
LIBRARY = {"name": "mmpose", "version": "1.3.2", "commit": "5408bc76f5b848cf925a0d1857899011d8c5b497", "tag": "v1.3.2"}
SIZES = {
    "m": {
        "config": "configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-m_8xb1024-270e_cocktail14-256x192.py",
        "checkpoint": "rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-l-m_simcc-cocktail14_270e-256x192-20231122.pth",
        "sha256": "6c481e4f9d3bed228984cf274289378151332ac7932812ad16de77749ae2cfaf",
    },
    "l-256": {
        "config": "configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py",
        "checkpoint": "rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
        "sha256": "ae6459e54e52e7d43d82531728165379cac4d05803944a8af3e69dec0b6af792",
    },
    "l-384": {
        "config": "configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py",
        "checkpoint": "rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth",
        "sha256": "afa589fa16bf8b9bab0807c806538a43bead39ed0151b79f41adcf551e3bcfb0",
    },
    "x-256": {
        "config": "configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-x_8xb704-270e_cocktail14-256x192.py",
        "checkpoint": "rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth",
        "sha256": "13a2546d597895f58f98c77d701af936e0f808593b8f217517faba20abcc945a",
    },
    "x-384": {
        "config": "configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-x_8xb320-270e_cocktail14-384x288.py",
        "checkpoint": "rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth",
        "sha256": "f840f2044fe46cb3821b7cea86be83e1f6cba406ccd28f5475ac010412dcda95",
    },
}
