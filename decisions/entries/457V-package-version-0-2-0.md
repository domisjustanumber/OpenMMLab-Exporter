# 457V — openmmlab-exporter 0.2.0 for the opset 17 rtmw-wholebody133 artifacts

**Status:** accepted, 2026-11-12 (the request of the skellytracker hardware and EP session for a new sidecar version); superseded by [D8V6](D8V6-package-version-0-3-0.md), 2026-11-16 (main).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

1. The package version of OpenMMLab-Exporter changes from `0.1.0` to `0.2.0`: `version` in
   `pyproject.toml`, `__version__` in `exporter/__init__.py` and the project entry of `uv.lock`.
2. Each sidecar of this exporter writes `source.version: 0.2.0` from now on
   (`pipeline.sidecar.sidecar_source`). The first sidecar with this value is the
   `rtmw-wholebody133` sidecar of the opset 17 artifacts
   ([ADR-69KK](69KK-rtmw-opset-17.md)).
3. The `yolox-person` sidecar also writes `0.2.0` at its next hand-over. Its landed bundle version
   (v4, `0.1.0`) does not change.
4. The 40 opset 17 rtmw artifacts were made at commit `402a630` with the version `0.1.0`. Their
   creation records keep `0.1.0`. The ONNX bytes do not depend on the version, so they are not made
   again.

## Reason

- The sidecar of the opset 17 artifacts has new `sha256` values, so its bytes change. The spec says
  that two sidecars with the same key `<model_id>@<source.name>` and the same `source.version` but
  different bytes make the catalog entry unavailable (skellytracker
  `specs/model-sidecar/common/identity.md`, "Implementer guidance"). The newest `source.version` in
  PEP 440 order wins.
- `source.version` is the released version of the writer library (`common.identity`). Thus a new
  sidecar version is a new package version. A version of each family is not in the spec.
- The change of the artifacts is larger than a fix of the writer. Thus the minor part changes, not the
  patch part.

## Alternatives rejected

- **`0.1.1`.** The artifacts of a family change. A patch version says that only a defect is fixed.
- **A version for each family.** `source.version` names the library, not the model.
