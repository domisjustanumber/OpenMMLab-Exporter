"""Plain values of the family ``yolox-person`` (source: ADR-T1VK)."""

MODEL_ID = "yolox-person"
# The sidecar folder under the export root (storage layout of the spec).
FOLDER = "detectors/object_detectors/yolox-person"
# The graph changes that the user approved in the graph review: entry ID, change.
GRAPH_CHANGES = {
    "NE8G": "the prior grid is a constant of the static input size",
    "CD9M": "scores is the person score where person is the argmax class, else 0",
}
OUTPUTS = ["boxes", "scores"]
LIBRARY = {"name": "mmdet", "version": "3.3.0", "commit": "44ebd17b145c2372c4b700bfb9cb20dbd28ab64a", "tag": "v3.3.0"}
CONFIG_LIBRARY = {"name": "mmpose", "version": "1.3.2", "commit": "5408bc76f5b848cf925a0d1857899011d8c5b497", "tag": "v1.3.2"}
SIZES = {
    "m": {
        "config": "projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py",
        "checkpoint": "yolox_m_8xb8-300e_humanart-c2c7a14a.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/yolox_m_8xb8-300e_humanart-c2c7a14a.pth",
        "sha256": "c2c7a14a6ab8bf4d843996c446e0aedba775f89c55be6d641ff9d209d2027bd4",
    },
}
