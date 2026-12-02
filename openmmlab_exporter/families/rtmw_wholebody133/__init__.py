"""Plain values of the family ``rtmw-wholebody133`` (source: ADR-JS1A)."""

MODEL_ID = "rtmw-wholebody133"
# The sidecar folder under the export root (storage layout of the spec).
FOLDER = "detectors/keypoint_detectors/rtmw/wholebody133"
# The graph review had no findings.
GRAPH_CHANGES = {}
OUTPUTS = ["simcc_x", "simcc_y"]
LIBRARY = {"name": "mmpose", "version": "1.3.2", "commit": "5408bc76f5b848cf925a0d1857899011d8c5b497", "tag": "v1.3.2"}
SIZES = {
    "l-256": {
        "config": "configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb1024-270e_cocktail14-256x192.py",
        "checkpoint": "rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/rtmw-dw-x-l_simcc-cocktail14_270e-256x192-20231122.pth",
        "sha256": "ae6459e54e52e7d43d82531728165379cac4d05803944a8af3e69dec0b6af792",
    },
}
