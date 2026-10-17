"""In-container worker entry points (run inside the openmmlab-exporter Docker image).

Every script here is invoked as `python3 /repo/exporter/worker/<script>.py ...`
with the repository mounted at /repo. They may import exporter.* and
mmdeploy/mmdet/mmpose/mmengine, and must communicate results by writing JSON
files to paths passed via CLI args (host paths mapped into the container).
"""
