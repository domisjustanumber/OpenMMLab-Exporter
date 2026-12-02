# syntax=docker/dockerfile:1.7
# The export environment of this repo (ADR-DBC7): the old OpenMMLab stack, isolated from the
# host. It holds no weights: run it with the repo at /repo and the checkpoints read-only at
# /weights. Build context: this folder.
#   docker build -t openmmlab-exporter-v2:df-<first 12 of the sha256 of this file> docker
# Each clone asserts the commit that its release tag resolved to, so a moved tag fails the build.
FROM openmmlab/mmdeploy:ubuntu20.04-cuda11.8-mmdeploy@sha256:76033cd5b774153ae3f251f7a97f50f5b5bbbe6db130874fa836421ec4b5641a

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*
ENV TZ=UTC

RUN pip3 install --no-cache-dir \
        mmdet==3.3.0 \
        mmpose==1.3.2 \
        mmpretrain==1.2.0 \
        onnx==1.13.1 \
        onnxruntime==1.19.2 \
        pyyaml==6.0.1 \
    && mmdet_ver=$(python3 -c "import mmdet; print(mmdet.__version__)") \
    && git clone --depth 1 --branch "v${mmdet_ver}" https://github.com/open-mmlab/mmdetection.git /root/workspace/mmdet \
    && test "$(git -C /root/workspace/mmdet rev-parse HEAD)" = "44ebd17b145c2372c4b700bfb9cb20dbd28ab64a" \
    && mmpose_ver=$(python3 -c "import mmpose; print(mmpose.__version__)") \
    && git clone --depth 1 --branch "v${mmpose_ver}" https://github.com/open-mmlab/mmpose.git /root/workspace/mmpose \
    && test "$(git -C /root/workspace/mmpose rev-parse HEAD)" = "5408bc76f5b848cf925a0d1857899011d8c5b497"

WORKDIR /repo
