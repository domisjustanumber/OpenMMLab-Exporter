"""Plain values of the family ``yolox-person`` (sources: ADR-T1VK, ADR-4Y72)."""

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
    "nano": {
        "config": "projects/rtmpose/yolox/humanart/yolox_nano_8xb8-300e_humanart.py",
        "checkpoint": "yolox_nano_8xb8-300e_humanart-40f6f0d0.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/yolox_nano_8xb8-300e_humanart-40f6f0d0.pth",
        "sha256": "40f6f0d0845b5e27c2235cbea7d47e585bac99147ebd627e4bf60295da361e7c",
    },
    "tiny": {
        "config": "projects/rtmpose/yolox/humanart/yolox_tiny_8xb8-300e_humanart.py",
        "checkpoint": "yolox_tiny_8xb8-300e_humanart-6f3252f9.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/yolox_tiny_8xb8-300e_humanart-6f3252f9.pth",
        "sha256": "6f3252f99ed04e36ff53ad080672e057a0737b12932f5abf656bc1f837fd094a",
    },
    "s": {
        "config": "projects/rtmpose/yolox/humanart/yolox_s_8xb8-300e_humanart.py",
        "checkpoint": "yolox_s_8xb8-300e_humanart-3ef259a7.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/yolox_s_8xb8-300e_humanart-3ef259a7.pth",
        "sha256": "3ef259a7eecc303c128b597822db4877952c262233f3e757614c8c87ab46ff0d",
    },
    "m": {
        "config": "projects/rtmpose/yolox/humanart/yolox_m_8xb8-300e_humanart.py",
        "checkpoint": "yolox_m_8xb8-300e_humanart-c2c7a14a.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/yolox_m_8xb8-300e_humanart-c2c7a14a.pth",
        "sha256": "c2c7a14a6ab8bf4d843996c446e0aedba775f89c55be6d641ff9d209d2027bd4",
    },
    "l": {
        "config": "projects/rtmpose/yolox/humanart/yolox_l_8xb8-300e_humanart.py",
        "checkpoint": "yolox_l_8xb8-300e_humanart-ce1d7a62.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/yolox_l_8xb8-300e_humanart-ce1d7a62.pth",
        "sha256": "ce1d7a6206412626347e14c74a7bcd90aa0f82594e627c02622820ce8503464d",
    },
    "x": {
        "config": "projects/rtmpose/yolox/humanart/yolox_x_8xb8-300e_humanart.py",
        "checkpoint": "yolox_x_8xb8-300e_humanart-a39d44ed.pth",
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/yolox_x_8xb8-300e_humanart-a39d44ed.pth",
        "sha256": "a39d44ed1e9cfb429e675d85c400fdb2bdcb05ca411c6c7bee37297975735d30",
    },
}
