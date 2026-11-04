# 0004 — Channel order is a family property

**Status:** accepted, 2026-10-20; superseded by [5MH4](5MH4-pose-family-contracts.md), 2026-11-04 (main) · **Commits:** `87a0d2e` (introduced), `cc216e8` (RGB family removed)

## Decision

`models.FAMILY_CHANNEL_ORDER` declares the channel order every model in a family consumes,
and `identity.channel_order` reads it. A family shares one sidecar input contract, so a model
trained on the other order needs a family of its own.

| Family | Channel order | Config evidence |
|---|---|---|
| `rtmdet` | BGR | `bgr_to_rgb=False`, mean (103.53, 116.28, 123.675) |
| `rtmdet-person` | BGR | same |
| `rtmw-wholebody` | RGB | `bgr_to_rgb=True`, mean (123.675, 116.28, 103.53) |

The values were resolved from the configs in the exporter image (`scripts/color_order.py`).
The ConvNeXt-B and Swin-B RTMDet variants were RGB and briefly had a `rtmdet-rgb` family. They
were dropped with their weights ([0005](0005-dropped-models-unobtainable-weights.md)).

## Guards

- `tests/test_models.py::test_family_channel_order_matches_configs` follows each model
  config's local `_base_` chain and checks the declared `bgr_to_rgb`.
- `sidecar.build_sidecar` refuses an artifact whose preprocessing disagrees with its
  family's channel order.
- The missing-`pipeline.json` fallback (`preprocess.fallback_preprocessing`) follows the
  family's order instead of always assuming RGB.

## Not repeated

- `Config.fromfile` on a config that imports `mmpretrain` needs
  `import_custom_modules=False` when you only want to read values.
