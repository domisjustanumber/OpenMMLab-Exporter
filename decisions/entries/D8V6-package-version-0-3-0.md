# D8V6 — openmmlab-exporter 0.3.0 for the rtmw-wholebody133 sidecar with face edges

**Status:** accepted, 2026-11-16 (the new rtmw sidecar of [ADR-DQ8A](DQ8A-rtmw-face-edges-and-top-down.md)); superseded by [C102](C102-package-version-0-4-0.md), 2026-11-16 (main).

This entry uses ASD-STE100 Simplified Technical English.

## Decision

1. The package version of OpenMMLab-Exporter changes from `0.2.0` to `0.3.0`: `version` in
   `pyproject.toml`, `__version__` in `exporter/__init__.py` and the project entry of `uv.lock`.
2. Each sidecar of this exporter writes the package version as `source.version`
   (`pipeline.sidecar.sidecar_source`). From now on, the value is `0.3.0`. The first sidecar with
   this value is the `rtmw-wholebody133` sidecar with face edges.
3. Each new sidecar whose bytes differ from a released sidecar of the same key needs a new package
   version.
4. A writer change that adds or changes sidecar content changes the minor part. Only a defect fix
   changes the patch part.
5. The `yolox-person` sidecar writes the package version at its next hand-over. Its landed bundle
   version (v4, `0.1.0`) does not change.
6. The creation record of an artifact keeps the package version of the run that made it. The ONNX
   bytes do not depend on the version, so a version change does not make the artifacts again.

This entry supersedes [ADR-457V](457V-package-version-0-2-0.md). Items 2, 5 and 6 restate its items
2, 3 and 4 with the new value. Item 3 restates its reason as a rule.

## Reason

- The new sidecar has different bytes from the landed example of version 4, which has
  `source.version: 0.2.0`. Two sidecars with the same key `<model_id>@<source.name>` and the same
  `source.version` but different bytes make the catalog entry unavailable (skellytracker
  `specs/model-sidecar/common/identity.md`, "Implementer guidance"). The newest `source.version` in
  PEP 440 order wins.
- The face edges add content to the sidecar. They do not fix a defect. Thus the minor part changes.

## Alternatives rejected

- **`0.2.1`.** A patch version says that only a defect is fixed.
- **A version for each family.** `source.version` names the library, not the model.
