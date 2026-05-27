FROM openmmlab/mmdeploy:ubuntu20.04-cuda11.8-mmdeploy

# Timezone data — overridden at runtime via -e TZ=<IANA> (see docker-tz.ps1 / full_run.ps1)
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*
ENV TZ=UTC

# Layer 1: COCO dataset (least-changing)
COPY data/coco/val2017.zip /tmp/
RUN mkdir -p /data/data/coco && unzip -q /tmp/val2017.zip -d /data/data/coco/ && rm /tmp/val2017.zip
COPY data/coco/annotations /data/data/coco/annotations
COPY data/coco/person_detection_results /data/data/coco/person_detection_results

# Layer 2: Checkpoints
COPY pth /data/pth

# Layer 3: Python packages (pip) + source checkouts (for tools/test.py entrypoints)
RUN pip3 install --no-cache-dir mmdet>=3.3.0 mmpose>=1.3.0 && \
    mmdet_ver=$(python3 -c "import mmdet; print(mmdet.__version__)") && \
    git clone --depth 1 --branch "v${mmdet_ver}" https://github.com/open-mmlab/mmdetection.git /root/workspace/mmdet && \
    mmpose_ver=$(python3 -c "import mmpose; print(mmpose.__version__)") && \
    git clone --depth 1 --branch "v${mmpose_ver}" https://github.com/open-mmlab/mmpose.git /root/workspace/mmpose

# Layer 4: Comparison samples + model configs
COPY data/comparison_samples /data/data/comparison_samples
COPY model_cfgs /data/model_cfgs

# Layer 5: Deploy configs
COPY deploy_cfgs /data/deploy_cfgs

# Layer 6: Model registry
COPY models.json /data/models.json

# Layer 7: Scripts (most-changing)
COPY *.py /data/

WORKDIR /data
ENTRYPOINT ["python3", "/data/run.py"]
