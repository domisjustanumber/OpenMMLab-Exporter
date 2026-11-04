# 0005 — Drop RTMDet X-P6, L-ConvNeXt-B, L-Swin-B and L-Swin-B-P6

**Status:** accepted, 2026-10-20 · **Commit:** `cc216e8`

## Decision

These four models are not exported. Their registry entries, configs, the 1280×1280 deploy
config, their downloader entries and the ConvNeXt-B / Swin-B backbone weights were removed.
`mmdeploy-convert/CONFIG_SOURCES.md` ("Removed") records why.

## Context

- Their checkpoints were only ever hosted on the third-party GitHub releases
  `orange0-jp/orange-weights`, which is mmdet's `metafile.yml` `Weights:` URL. The whole
  repository now returns 404, and `download.openmmlab.com` never hosted them.
- **`mim download` fails silently:** for `rtmdet_x_p6_4xb8-300e_coco` it printed "Successfully
  downloaded" and saved a **9-byte file** (GitHub's "Not Found" body) as the `.pth`. Use
  `mmdeploy-convert/download_files.py`, which checks each file's sha256 against the hash in
  its filename.
- No mirror with a matching hash was found (Hugging Face, vendored metafiles in other
  projects).
- Even with the weights, these models are beaten on accuracy at equal latency by YOLO26 and
  RF-DETR (published COCO AP: YOLO26-x 57.5 at 11.8 ms; RF-DETR-L 56.5 at 6.8 ms; best of the
  four, Swin-B-P6, 56.4 on a Swin-B backbone at 1280×1280).

## To restore one

Find a copy whose sha256 starts with the filename hash (`bf32be58`, `d4731b3d`, `0828ce5d`,
`a1486b6f`), put it in `mmdeploy-convert/pth/`, and restore the registry entry and configs
from `cc216e8^`. An RGB model also needs its own family ([0004](0004-channel-order-per-family.md)).
`ensure_image` bakes the new weights in on the next run.
